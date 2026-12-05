"""Task-generic transformer built from the UNCHANGED blocks of ../transformer/vit.py.

  block='vit'  : vit.Block, i.e. exactly the hardware head shape (d_qk = 8, d_v = 7, 8 heads) with its modes
                 softmax | linear | linear_q (+ hw_exact). Used for every rank-8 run, so a softmax checkpoint
                 from the sweep can be the teacher of the attention-transfer + 4-bit QAT pipeline.
  block='flex' : same block, but the linear-attention feature dimension r (= d_qk) is a parameter. For linear
                 attention the N x N attention matrix phi(Q) phi(K)^T has rank <= r per head, so r is the rank
                 of the low-rank approximation of softmax attention. d_v stays 7 (+ the constant-1 lane).
                 On the 8x8 array a rank-r head is r/8 tiles of the rank-8 core (see cost_model.py).

Mixers: softmax, linear (phi = ReLU), none (attention branch removed, as in ../transformer/ablate_attention.py).
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'transformer'))
import vit  # noqa: E402
from hw_attn import D_V  # noqa: E402


class FlexAttention(nn.Module):
    def __init__(self, dim, heads=8, d_qk=8, d_v=D_V, mode='linear'):
        super().__init__()
        self.h, self.dq, self.dv, self.mode = heads, d_qk, d_v, mode
        self.q = nn.Linear(dim, heads * d_qk)
        self.k = nn.Linear(dim, heads * d_qk)
        self.v = nn.Linear(dim, heads * d_v)
        self.proj = nn.Linear(heads * d_v, dim)

    def core(self, x):
        B, N, _ = x.shape
        q = self.q(x).view(B, N, self.h, self.dq).transpose(1, 2)
        k = self.k(x).view(B, N, self.h, self.dq).transpose(1, 2)
        v = self.v(x).view(B, N, self.h, self.dv).transpose(1, 2)
        if self.mode == 'softmax':
            # pad V to d_qk lanes with zeros so the fused (flash / mem-efficient) kernels apply; exact
            vp = F.pad(v, (0, max(0, self.dq - self.dv)))
            return F.scaled_dot_product_attention(q, k, vp)[..., :self.dv]
        qf, kf = F.relu(q), F.relu(k)
        v1 = torch.cat([v, torch.ones_like(v[..., :1])], -1)
        with torch.autocast('cuda', enabled=False):   # state sums over N: keep fp32
            P = qf.float() @ (kf.float().transpose(-1, -2) @ v1.float())
        return P[..., :self.dv] / (P[..., self.dv:] + 1e-6)

    def forward(self, x):
        o = self.core(x)
        B, H, N, _ = o.shape
        return self.proj(o.transpose(1, 2).reshape(B, N, H * self.dv))


class FlexBlock(nn.Module):
    def __init__(self, dim, heads, mlp, d_qk, mode):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = FlexAttention(dim, heads, d_qk, mode=mode)
        self.n2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp)
        self.fc2 = nn.Linear(mlp, dim)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class NoMixer(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class TaskModel(nn.Module):
    def __init__(self, task, mixer='softmax', rank=8, block='vit', dim=128, depth=6, heads=8, mlp=256, patch=4):
        super().__init__()
        self.kind = task.kind
        if task.kind == 'image':
            patch = getattr(task, 'patch', patch)
            self.embed = nn.Conv2d(task.in_ch, dim, patch, patch)
        else:
            nk, nv = task.n_vocab
            self.ek, self.ev = nn.Embedding(nk, dim), nn.Embedding(nv, dim)
        self.pos = nn.Parameter(torch.randn(1, task.n_tok, dim) * 0.02)
        if block == 'vit':
            assert rank == 8, 'vit.Block is the rank-8 hardware head'
            self.blocks = nn.ModuleList([vit.Block(dim, heads, mlp) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([FlexBlock(dim, heads, mlp, rank, mixer if mixer != 'none' else 'linear')
                                         for _ in range(depth)])
        if mixer == 'none':
            for b in self.blocks:
                b.attn = NoMixer()
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, task.n_cls)
        self.set_mode(mixer if mixer != 'none' else 'softmax')

    def forward(self, x):
        if self.kind == 'image':
            x = self.embed(x).flatten(2).transpose(1, 2)
        else:
            x = self.ek(x[..., 0]) + self.ev(x[..., 1])
        x = x + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return self.head(x.mean(1) if self.kind == 'image' else x)

    def attns(self):
        return [b.attn for b in self.blocks if not isinstance(b.attn, NoMixer)]

    def set_mode(self, mode, hw_exact=False):
        for a in self.attns():
            a.mode = mode
            if isinstance(a, vit.Attention):
                a.hw_exact = hw_exact
        for m in self.modules():
            if isinstance(m, vit.QuantLinear):
                m.quant = (mode == 'linear_q')
