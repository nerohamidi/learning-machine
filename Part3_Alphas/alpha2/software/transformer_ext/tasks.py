"""Tasks where a bag-of-tokens model (no attention) cannot do well, so attention has to earn its keep.

The CIFAR-10 ViT in ../transformer gets 81.9% with its attention branch removed and 83.3% with softmax attention:
per-patch features + mean-pool already solve most of CIFAR-10. Each task here needs tokens to interact:

  mqar        multi-query associative recall (Zoology / LoLA's "memory collision" test). N = 64 tokens:
              P key-value pair tokens followed by 64 - P query tokens; each query must output the value
              stored under its key. Chance = 1/64. Fresh random sequences every epoch.
  pathfinder  32x32 grayscale, 1-px smooth curves (one target + distractors), two 3x3 dots. Label: are the dots
              the two ends of the same curve? Negative dots are distance-matched to positives, so dot distance
              is no shortcut. 4x4 patches -> N = 64 (same token count as the hardware core). Generated here.
  cifarpair   two CIFAR-10 images side by side (32x64), label: same class? 4x4 patches -> N = 128. Pairs are
              re-sampled every epoch (train split); the test set is 10,000 fixed pairs from the test split.
  scifar      LRA 'Image': grayscale CIFAR-10 as a sequence of 1024 pixel tokens (patch 1). Without token mixing
              a model only sees a bag of pixel intensities (+ positions), so attention has to do the work.
              scifar16 = the same at 16x16 (N = 256); N = 1024 spills GPU memory on this machine.
  cifarpair64 the same with 4x8 patches -> N = 64, so its heads run on the unchanged RTL testbench (rtl_check.py).
  cifar10     the original task (reference; same data pipeline as ../transformer/train_vit.py).

Every task exposes: make(dev) -> Task with .n_tok, .n_cls, .kind ('image' | 'tokens'), .in_ch, .hw (image size),
.train_batches(bs) (one epoch of (x, y) batches, already augmented and normalised), .test_batches(bs).
For token tasks y has -100 at positions that are not scored.
"""

import multiprocessing as mp
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'transformer'))
import train_vit  # noqa: E402  (reused: CIFAR loader, normalisation, crop+flip augmentation)

DATA = os.path.join(HERE, '..', 'data', 'ext')


class Task:
    pass


# ------------------------------------------------------------------------------------------------ MQAR

class MQAR(Task):
    """x: int64 [B, N, 2] = (key, value); query tokens have value = V (the 'query' marker).
    y: int64 [B, N], the value for query tokens, -100 elsewhere."""

    def __init__(self, dev, pairs=16, n_tok=64, keys=64, vals=64, n_train=100_000, n_test=10_000):
        self.dev, self.P, self.n_tok, self.K, self.V = dev, pairs, n_tok, keys, vals
        self.kind, self.n_cls, self.n_vocab = 'tokens', vals, (keys, vals + 1)
        self.n_train = n_train
        g = torch.Generator(device='cpu').manual_seed(1234)
        self.test = self._gen(n_test, g)

    def _gen(self, B, g):
        P, N = self.P, self.n_tok
        keys = torch.argsort(torch.rand(B, self.K, generator=g), 1)[:, :P]          # P distinct keys
        vals = torch.randint(0, self.V, (B, P), generator=g)
        qi = torch.randint(0, P, (B, N - P), generator=g)                           # which pair each query asks
        qk = keys.gather(1, qi)
        x = torch.stack([torch.cat([keys, qk], 1),
                         torch.cat([vals, torch.full_like(qk, self.V)], 1)], -1)
        y = torch.cat([torch.full((B, P), -100), vals.gather(1, qi)], 1)
        return x.to(self.dev), y.to(self.dev)

    def train_batches(self, bs):
        x, y = self._gen(self.n_train, None)
        for i in range(self.n_train // bs):
            yield x[i * bs:(i + 1) * bs], y[i * bs:(i + 1) * bs]

    def test_batches(self, bs):
        x, y = self.test
        for i in range(0, len(x), bs):
            yield x[i:i + bs], y[i:i + bs]


# ------------------------------------------------------------------------------------------------ Pathfinder

def _curve(rng, L, kappa=0.15, lo=1.0, hi=30.0):
    x, y = rng.uniform(4, 28, 2)
    th = rng.uniform(0, 2 * np.pi)
    pts = [(int(round(x)), int(round(y)))]
    for _ in range(L):
        th += rng.normal(0, kappa)
        x, y = x + np.cos(th), y + np.sin(th)
        if x < lo or x > hi:
            th = np.pi - th; x = min(max(x, lo), hi)
        if y < lo or y > hi:
            th = -th; y = min(max(y, lo), hi)
        p = (int(round(x)), int(round(y)))
        if p != pts[-1]:
            pts.append(p)
    return pts


def _pf_one(seed, n_paths=4, bins=np.arange(4, 29, 4)):
    """one Pathfinder image: returns (img uint8 [32, 32], label). Distance band of the dots is drawn first,
    then images are generated until the configuration matches label and band (no distance shortcut)."""
    rng = np.random.default_rng(seed)
    label = int(rng.integers(0, 2))
    b = int(rng.integers(0, len(bins) - 1))
    while True:
        paths = [_curve(rng, int(rng.integers(20, 34))) for _ in range(n_paths)]
        if label:
            a, c = paths[0][0], paths[0][-1]
        else:
            a, c = paths[0][rng.integers(0, 2) * -1], paths[1][rng.integers(0, 2) * -1]
        d = np.hypot(a[0] - c[0], a[1] - c[1])
        if bins[b] <= d < bins[b + 1]:
            break
    img = np.zeros((32, 32), np.uint8)
    for p in paths:
        for (x, y) in p:
            img[y, x] = 255
    for (x, y) in (a, c):
        img[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 255
    return img, label


def _pf_seeded(args):
    return _pf_one(*args)


def pathfinder_arrays(n_paths=4, n_train=100_000, n_test=10_000):
    tag = '' if n_paths == 4 else f'_p{n_paths}'
    path = os.path.join(DATA, f'pathfinder32{tag}_{n_train}_{n_test}.npz')
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        with mp.Pool(max(1, os.cpu_count() - 2)) as pool:
            out = pool.map(_pf_seeded, [(s, n_paths) for s in range(n_train + n_test)], chunksize=500)
        x = np.stack([o[0] for o in out]); y = np.array([o[1] for o in out])
        np.savez_compressed(path, xtr=x[:n_train], ytr=y[:n_train], xte=x[n_train:], yte=y[n_train:])
    d = np.load(path)
    return d['xtr'], d['ytr'], d['xte'], d['yte']


class Pathfinder(Task):
    def __init__(self, dev, n_paths=4):
        self.dev, self.kind, self.n_cls, self.in_ch, self.hw, self.n_tok = dev, 'image', 2, 1, (32, 32), 64
        xtr, ytr, xte, yte = pathfinder_arrays(n_paths)
        t = lambda a: torch.from_numpy(a).to(dev)
        self.x, self.y, self.xt, self.yt = t(xtr)[:, None], t(ytr).long(), t(xte)[:, None], t(yte).long()

    @staticmethod
    def _norm(x):
        return (x.float() / 255 - 0.1) / 0.3

    def train_batches(self, bs):
        perm = torch.randperm(len(self.x), device=self.dev)
        for i in range(len(self.x) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            xb = self.x[idx]
            # label-preserving symmetries: flips and transpose
            if torch.rand(()) < 0.5: xb = xb.flip(3)
            if torch.rand(()) < 0.5: xb = xb.flip(2)
            if torch.rand(()) < 0.5: xb = xb.transpose(2, 3)
            yield self._norm(xb), self.y[idx]

    def test_batches(self, bs):
        for i in range(0, len(self.xt), bs):
            yield self._norm(self.xt[i:i + bs]), self.yt[i:i + bs]


# ------------------------------------------------------------------------------------------------ CIFAR

class CIFAR10(Task):
    def __init__(self, dev):
        self.dev, self.kind, self.n_cls, self.in_ch, self.hw, self.n_tok = dev, 'image', 10, 3, (32, 32), 64
        self.x, self.y, self.xt, self.yt = train_vit.load_cifar()

    def train_batches(self, bs):
        perm = torch.randperm(len(self.x), device=self.dev)
        for i in range(len(self.x) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            yield train_vit.norm(train_vit.augment(self.x[idx])), self.y[idx]

    def test_batches(self, bs):
        for i in range(0, len(self.xt), bs):
            yield train_vit.norm(self.xt[i:i + bs]), self.yt[i:i + bs]


class CIFARPair(Task):
    def __init__(self, dev, n_test=10_000, patch=4):
        self.dev, self.kind, self.n_cls, self.in_ch, self.hw = dev, 'image', 2, 3, (32, 64)
        self.patch = patch                                   # 4 -> N = 128; (4, 8) -> N = 64 (fits the RTL core)
        ph, pw = (patch, patch) if isinstance(patch, int) else patch
        self.n_tok = (32 // ph) * (64 // pw)
        self.x, self.y, self.xt, self.yt = train_vit.load_cifar()
        g = torch.Generator(device='cpu').manual_seed(4321)
        self.test = self._pairs(self.yt, n_test, g)

    def _pairs(self, y, n, g):
        """balanced: half same-class, half different-class (partner drawn uniformly from the other 9 classes)."""
        yc = y.cpu()
        by_cls = [torch.nonzero(yc == c).flatten() for c in range(10)]
        i = torch.randint(0, len(yc), (n,), generator=g)
        same = torch.rand(n, generator=g) < 0.5
        cj = torch.where(same, yc[i], (yc[i] + torch.randint(1, 10, (n,), generator=g)) % 10)
        cnt = torch.tensor([len(b) for b in by_cls])
        table = torch.stack([torch.cat([b, b[:cnt.max() - len(b)]]) for b in by_cls])    # [10, max count]
        j = table[cj, (torch.rand(n, generator=g) * cnt[cj]).long()]
        return i.to(self.dev), j.to(self.dev), same.long().to(self.dev)

    def train_batches(self, bs):
        n = len(self.x)
        i, j, lab = self._pairs(self.y, n, None)
        for b in range(n // bs):
            s = slice(b * bs, (b + 1) * bs)
            xa = train_vit.augment(self.x[i[s]]); xb = train_vit.augment(self.x[j[s]])
            if torch.rand(()) < 0.5:   # order of the two images is irrelevant to the label
                xa, xb = xb, xa
            yield train_vit.norm(torch.cat([xa, xb], 3)), lab[s]

    def test_batches(self, bs):
        i, j, lab = self.test
        for b in range(0, len(i), bs):
            s = slice(b, b + bs)
            yield train_vit.norm(torch.cat([self.xt[i[s]], self.xt[j[s]]], 3)), lab[s]


class SCIFAR(Task):
    """LRA 'Image': grayscale CIFAR-10, one pixel per token (N = 1024), no augmentation except horizontal flip."""

    def __init__(self, dev, side=32):
        self.dev, self.kind, self.n_cls, self.in_ch, self.patch = dev, 'image', 10, 1, 1
        self.hw, self.n_tok = (side, side), side * side
        x, self.y, xt, self.yt = train_vit.load_cifar()
        w = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)
        g = lambda a: F.adaptive_avg_pool2d((a.float() * w).sum(1, keepdim=True), side).round().to(torch.uint8)
        self.x, self.xt = g(x), g(xt)

    @staticmethod
    def _norm(x):
        return (x.float() / 255 - 0.48) / 0.24

    def train_batches(self, bs):
        perm = torch.randperm(len(self.x), device=self.dev)
        for i in range(len(self.x) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            xb = self.x[idx]
            flip = torch.rand(len(idx), device=self.dev) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            yield self._norm(xb), self.y[idx]

    def test_batches(self, bs):
        for i in range(0, len(self.xt), bs):
            yield self._norm(self.xt[i:i + bs]), self.yt[i:i + bs]


def make(name, dev='cuda'):
    if name.startswith('mqar'):          # mqar<P>[n<N>][k<K>]: P pairs, N tokens (64), K keys (64), e.g. mqar64n128k256
        m = re.fullmatch(r'mqar(\d+)(?:n(\d+))?(?:k(\d+))?', name)
        P, N, K = int(m[1]), int(m[2] or 64), int(m[3] or 64)
        return MQAR(dev, pairs=P, n_tok=N, keys=K, vals=64)
    if name == 'cifarpair64':             # 4x8 patches -> N = 64 = the RTL core's L0/IFIFO depth
        return CIFARPair(dev, patch=(4, 8))
    if name == 'scifar16':                # 16x16 grayscale, N = 256 pixel tokens
        return SCIFAR(dev, side=16)
    if name.startswith('pathfinder') and name != 'pathfinder':   # pathfinder<n>: n curves (default 4)
        return Pathfinder(dev, n_paths=int(name[10:]))
    return {'pathfinder': Pathfinder, 'cifarpair': CIFARPair, 'cifar10': CIFAR10, 'scifar': SCIFAR}[name](dev)
