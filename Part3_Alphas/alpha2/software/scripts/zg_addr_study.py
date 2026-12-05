"""Extension of +alpha C (zero-guard gating): does *addressing* the memories differently make zero skipping pay off?

Background (ALPHA.md section C): PE-level zero gating saves 13-46% of the array's energy, but the array is only 3-6% of
on-chip energy, so the chip saves 0.4-2.4%. The guarded SRAM fetch (one guard bit per 32b word) saved ~5% in WS, but
93-100% of the gated words were the 6x6 border padding of the 4x4 test layers, not ReLU zeros. This study asks whether a
different addressing scheme gets the same or more benefit, on all 12 hardware-mapped VGG16 conv layers and real
4-bit activations of many CIFAR-10 test images (not one image of one tiny layer).

Nothing in the existing design is changed: this script only reads the trained checkpoint and CIFAR-10.

Access counts follow software/scripts/dataflow_model.py (calibrated on the RTL):
  WS pass (one input tile it, one output tile ot, one kernel offset kij): stream all P*P padded positions of tile it,
     8 kernel words, L + 58 cycles, stream accumulation = pmem read + write per valid output (H*H) per pass.
  OS tile (8 output pixels x 8 output channels): K = C_in*9 steps, each reads one activation word (8 pixels of one
     im2col column) and one weight word (8 output channels), K + 29 cycles, 8 pmem writes.
Energy units = one 16b MAC (Eyeriss-normalised, as dataflow_model.py / zg_energy_model.py): 32b SRAM access 12,
128b pmem access 48, array 64 PEs x 1/16 = 4 per streamed cycle (ungated, so that the array term is the same
for every scheme that streams the same cycles; PE gating comes on top). Guard/flag bit read or write = FLAG x a
32b access (nominal 1/8, swept 1/32..1/4, same as zg_energy_model.py). DRAM excluded.

Schemes (WS):
  W0 baseline          padded map stored, every pass streams P^2 positions (today's RTL, zg = 0)
  W1 word guard        W0 + guard bit per word, all-zero words not read (today's RTL, zg = 1)
  W2 implicit pad      only the H x H interior stored; the address generator injects 0 for border positions (no read,
                       no flag; a pair of comparators on the row/column counters). Same cycles as W0.
  W3 implicit + guard  W2 + guard bit for interior all-zero words
  W4 window            per kij stream only the H x H window that feeds the outputs (output o reads input o + d);
                       positions outside the map are injected 0. Output order = o, so no acc_address table.
  W5 window, pad skip  W4 but positions outside the map are not streamed at all (affine, known at compile time):
                       fewer cycles and fewer pmem read-modify-writes. No flags.
  W6 window, zero skip W5 + guard bits: positions whose word is all-zero are skipped too (cycle, read and pmem RMW).
                       pmem must then be cleared once per output tile (+H*H writes per ot).
  W7 = W6 with input channels regrouped into 8-channel words by a static permutation profiled on training images
       (weights are permuted the same way offline, so results are unchanged), to make all-zero words more frequent.
Schemes (OS):
  O0 baseline          im2col words of 8 output pixels (row-major order)
  O1 word guard        guard bit per activation word and per weight word (today's RTL, zg = 1)
  O2 step skip         a step whose activation word or weight word is all-zero adds 0 to all 64 accumulators:
                       skip the cycle and both reads. Weight-zero steps are known offline (compacted weight list,
                       12b step index per kept step); activation-zero steps need the guard bit.
  O3 = O2 with the 8 pixels of a tile taken as a 2x4 / 4x2 spatial block instead of 8 consecutive row-major pixels.

Usage (from Part3_Alphas/alpha2/software/; Part 1 checkpoint and model code in Part1_Vanilla/software, CPU, ~1 min):
    python scripts/zg_addr_study.py --n-test 1000 --n-train 256
  -> results/zg_addr/{stats.npz, zg_addr_study.md}   (stats.npz is not in git)
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.join(HERE, '..', '..', '..', '..', 'Part1_Vanilla', 'software')   # model code, checkpoint, data
sys.path.insert(0, SW)
from net.vgg_quant_squeeze import VGG16_quant_squeeze  # noqa: E402
from models.quant_layer import QuantConv2d, act_quantization  # noqa: E402

OUT = os.path.join(HERE, '..', 'results', 'zg_addr')
OVH_WS, OVH_OS, ARR = 58, 29, 8
E32, E128, E_CYC = 12.0, 48.0, 64 / 16
FLAG0, FLAGS = 1 / 8, (1 / 32, 1 / 8, 1 / 4)
IDX_BITS = 12                                         # OS compacted-weight step index (K <= 4608 < 2^13; 12b is enough
                                                      # per 8-channel tile since steps are counted inside a tile run)
OFFS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
# EDP picks from Part3_Alphas/alpha1 dataflow_model.md (conv1 = 3->64 is not 4-bit unsigned: excluded)
PICK = {'conv2': 'WS', 'conv3': 'WS', 'conv4': 'WS', 'conv5': 'WS', 'conv6': 'OS', 'conv7': 'OS', 'f24': 'OS',
        'f27': 'OS', 'f29': 'OS', 'conv11': 'OS', 'conv12': 'OS', 'conv13': 'OS'}


def load(device):
    model = VGG16_quant_squeeze()
    ck = os.path.join(SW, 'result', 'vgg16_quant_4bit_squeeze8', 'model_best.pth.tar')
    model.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
    model.to(device).eval()
    convs = [(i, m) for i, m in enumerate(model.features) if isinstance(m, QuantConv2d)]
    names = ['conv%d' % (k + 1) for k in range(len(convs))]
    names = [{24: 'f24', 27: 'f27', 29: 'f29'}.get(i, n) for (i, _), n in zip(convs, names)]
    return model, [(n, i, m) for n, (i, m) in zip(names, convs)][1:]    # drop conv1 (image input, signed)


def weights_int(m):
    wq = m.weight_quant(m.weight).detach().cpu()
    return (wq / (m.weight_quant.wgt_alpha.detach().cpu() / 7)).round().to(torch.int8)


def collect(model, layers, loader, device, max_imgs):
    """yield {layer: uint8 [B, C, H, W] integer activations} per batch."""
    seen = 0
    for x, _ in loader:
        if seen >= max_imgs:
            return
        x = x[:max_imgs - seen]
        saved, hooks = {}, []
        for n, _, m in layers:
            def hk(mod, inp, n=n):
                a = mod.act_alpha.detach()
                saved[n] = (act_quantization(4)(inp[0].detach(), a) / (a / 15)).round().to(torch.uint8).cpu()
            hooks.append(m.register_forward_pre_hook(hk))
        with torch.no_grad():
            model(x.to(device))
        for h in hooks:
            h.remove()
        seen += x.shape[0]
        yield saved


def words_nz(x, perm):
    """WS words: 8 channels of one pixel. x uint8 [B,C,H,W] -> bool [B, C/8, H, W] word is non-zero."""
    B, C, H, W = x.shape
    return (x[:, perm] != 0).view(B, C // ARR, ARR, H, W).any(2)


def ws_stats(x, perm):
    nz = words_nz(x, perm)
    H = x.shape[-1]
    nz_int = nz.sum((0, 2, 3)).double()                        # per input tile, summed over images
    nz_win = torch.zeros_like(nz_int)                          # sum over kij of non-zero words inside the window
    for dy, dx in OFFS:
        ys, xs = slice(max(0, dy), min(H, H + dy)), slice(max(0, dx), min(H, H + dx))
        nz_win += nz[:, :, ys, xs].sum((0, 2, 3)).double()
    return dict(nz_int=nz_int.numpy(), nz_win=nz_win.numpy())


def tile_order(H, shape):
    """output-pixel order so that consecutive groups of 8 form a tile: 'row' (1x8 run) or 'RxC' blocks."""
    if shape == 'row' or H * H <= ARR:
        return torch.arange(H * H)
    r, c = map(int, shape.split('x'))
    if H % r or H % c:
        return None
    idx = torch.arange(H * H).view(H // r, r, H // c, c).permute(0, 2, 1, 3)
    return idx.reshape(-1)


def os_stats(x, shape):
    """im2col activation words: for each (c, kij) and tile, word non-zero. -> A[c, kij] = # non-zero tile words."""
    B, C, H, W = x.shape
    order = tile_order(H, shape)
    if order is None:
        return None
    xp = F.pad((x != 0).to(torch.uint8), (1, 1, 1, 1))
    npt = -(-H * H // ARR)
    A = torch.zeros(C, 9, dtype=torch.float64)
    for k, (dy, dx) in enumerate(OFFS):
        s = xp[:, :, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W].reshape(B, C, H * H)[:, :, order]
        s = F.pad(s, (0, npt * ARR - H * H))
        A[:, k] = s.view(B, C, npt, ARR).any(-1).sum((0, 2)).double()
    return A.numpy()


def regroup(zero_frac_samples, C):
    """greedy static permutation: build 8-channel groups that are all-zero together as often as possible.
    zero_frac_samples: bool [C, S] (True = activation is zero at sample s)."""
    z = zero_frac_samples
    left = list(np.argsort(-z.mean(1)))
    perm = []
    while left:
        g = [left.pop(0)]
        joint = z[g[0]].copy()
        while len(g) < ARR:
            cand = np.array(left)
            score = (z[cand] & joint).sum(1)
            j = int(cand[np.argmax(score)])
            g.append(j)
            left.remove(j)
            joint &= z[j]
        perm += g
    return np.array(perm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-test', type=int, default=500)
    p.add_argument('--n-train', type=int, default=128)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(OUT, exist_ok=True)
    norm = transforms.Normalize(mean=[0.491, 0.482, 0.447], std=[0.247, 0.243, 0.262])
    tf = transforms.Compose([transforms.ToTensor(), norm])
    data = os.path.join(SW, 'data')
    train = torchvision.datasets.CIFAR10(root=data, train=True, download=True, transform=tf)
    test = torchvision.datasets.CIFAR10(root=data, train=False, download=True, transform=tf)
    model, layers = load(a.device)

    # 1) profile channel co-zeros on training images -> static permutation per layer
    g = torch.Generator().manual_seed(0)
    sub = torch.utils.data.Subset(train, torch.randperm(len(train), generator=g)[:a.n_train].tolist())
    zs = {n: [] for n, _, _ in layers}
    for saved in collect(model, layers, torch.utils.data.DataLoader(sub, batch_size=64), a.device, a.n_train):
        for n, t in saved.items():
            zs[n].append((t == 0).permute(1, 0, 2, 3).reshape(t.shape[1], -1).numpy())
    perms = {}
    for n, _, m in layers:
        z = np.concatenate(zs[n], 1)
        if z.shape[1] > 65536:                       # cap samples for the 32x32 / 16x16 layers
            z = z[:, np.random.default_rng(0).choice(z.shape[1], 65536, replace=False)]
        perms[n] = regroup(z, m.in_channels) if m.in_channels > ARR else np.arange(m.in_channels)
    del zs

    # 2) weight words (static)
    wst = {}
    for n, _, m in layers:
        w = weights_int(m)                                           # [Co, Ci, 3, 3]
        Co, Ci = w.shape[:2]
        not_ = -(-Co // ARR)
        wp = F.pad(w, (0, 0, 0, 0, 0, 0, 0, not_ * ARR - Co))
        wnz = (wp.view(not_, ARR, Ci, 9) != 0).any(1).double()        # [ot, ci, kij] OS weight word non-zero
        wst[n] = dict(wnz=wnz.numpy(), wzero_frac=float((w == 0).double().mean()))

    # 3) test-set statistics
    acc = {n: dict(ws=None, ws_perm=None, os={}, zero_frac=0.0, n=0) for n, _, _ in layers}
    shapes = ('row', '2x4', '4x2')
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(test, list(range(a.n_test))), batch_size=50)
    for saved in collect(model, layers, loader, a.device, a.n_test):
        for n, t in saved.items():
            r = acc[n]
            C = t.shape[1]
            for key, perm in (('ws', np.arange(C)), ('ws_perm', perms[n])):
                s = ws_stats(t, torch.as_tensor(perm))
                r[key] = s if r[key] is None else {k: r[key][k] + s[k] for k in s}
            for sh in shapes:
                A = os_stats(t, sh)
                if A is not None:
                    r['os'][sh] = A if sh not in r['os'] else r['os'][sh] + A
            r['zero_frac'] += float((t == 0).double().sum())
            r['n'] += t.shape[0]
        print('images', acc[layers[0][0]]['n'], flush=True)

    meta = {n: dict(cin=m.in_channels, cout=m.out_channels, h=None) for n, _, m in layers}
    for n, t in saved.items():
        meta[n]['h'] = t.shape[-1]
    np.savez(os.path.join(OUT, 'stats.npz'), acc=np.array([acc], dtype=object), wst=np.array([wst], dtype=object),
             perms=np.array([perms], dtype=object), meta=json.dumps(meta))
    report(acc, wst, meta)


# ------------------------------------------------------------------------------------------------------------------
def ws_model(r, m, flag, perm=False):
    """per-image counts and energy for W0..W7 (one image). returns {scheme: dict(rd, flag, pmem, wr, cyc, E)}."""
    cin, cout, h, n = m['cin'], m['cout'], m['h'], r['n']
    p, nit, not_ = h + 2, cin // ARR, -(-cout // ARR)
    passes = nit * not_ * 9
    st = r['ws_perm'] if perm else r['ws']
    nz_int, nz_win = st['nz_int'].sum() / n, st['nz_win'].sum() / n     # per image, summed over input tiles
    inmap = sum((h - abs(dy)) * (h - abs(dx)) for dy, dx in OFFS)       # per input tile
    kw = passes * ARR                                                   # kernel words
    out = {}

    def put(k, rd, fl, pm, wr, cyc, arr_cyc):
        out[k] = dict(rd=rd + kw, flag=fl, pmem=pm, wr=wr, cyc=cyc,
                      E=E32 * (rd + kw + wr) + flag * E32 * fl + E128 * pm + E_CYC * arr_cyc)
    full = passes * p * p
    put('W0 baseline', full, 0, 2 * passes * h * h, nit * p * p, passes * (p * p + OVH_WS), full)
    put('W1 word guard', not_ * 9 * nz_int, full + nit * p * p, 2 * passes * h * h, nz_int,
        passes * (p * p + OVH_WS), full)
    put('W2 implicit pad', passes * h * h, 0, 2 * passes * h * h, nit * h * h, passes * (p * p + OVH_WS), full)
    put('W3 implicit pad + guard', not_ * 9 * nz_int, passes * h * h + nit * h * h, 2 * passes * h * h, nz_int,
        passes * (p * p + OVH_WS), full)
    put('W4 window', not_ * nit * inmap, 0, 2 * passes * h * h, nit * h * h, passes * (h * h + OVH_WS), passes * h * h)
    put('W5 window, pad skip', not_ * nit * inmap, 0, 2 * not_ * nit * inmap, nit * h * h,
        not_ * nit * inmap + passes * OVH_WS, not_ * nit * inmap)
    put('W6 window, zero skip', not_ * nz_win, not_ * nit * inmap + nit * h * h,
        2 * not_ * nz_win + not_ * h * h, nz_int, not_ * nz_win + passes * OVH_WS, not_ * nz_win)
    return out


def os_model(r, m, w, flag, shape='row'):
    cin, cout, h, n = m['cin'], m['cout'], m['h'], r['n']
    K, npt, not_ = cin * 9, -(-h * h // ARR), -(-cout // ARR)
    tiles = npt * not_
    A = r['os'][shape] / n                          # [cin, 9] non-zero activation words per image, summed over tiles
    W = w['wnz']                                    # [not, cin, 9]
    anz, wnz = A.sum(), W.sum()
    steps = (W * A[None]).sum()                     # steps with both words non-zero
    wkeep = wnz                                     # kept weight steps (all ot)
    out = {}

    def put(k, xr, wr_, fl, pm, wr, cyc, arr_cyc, idx=0):
        out[k] = dict(rd=xr + wr_, flag=fl, pmem=pm, wr=wr, cyc=cyc,
                      E=E32 * (xr + wr_ + wr) + flag * E32 * fl + (IDX_BITS / 32) * E32 * idx + E128 * pm
                      + E_CYC * arr_cyc)
    full = tiles * K
    put('O0 baseline', full, full, 0, tiles * ARR, npt * K, tiles * (K + OVH_OS), full)
    put('O1 word guard', not_ * anz, npt * wnz, 2 * full + npt * K, tiles * ARR, anz, tiles * (K + OVH_OS), full)
    # O2: weight list compacted offline (index read per kept step); activation flag read per kept weight step
    put('O2 step skip', steps, steps, npt * wkeep + npt * K, tiles * ARR, anz, steps + tiles * OVH_OS, steps,
        idx=npt * wkeep)
    return out, dict(act_zero_words=1 - anz / (npt * K), w_zero_words=1 - wnz / (not_ * K), steps_kept=steps / full)


def report(acc, wst, meta):
    L = []
    pr = L.append
    pr('## Zero skipping with different addressing: all VGG16 4-bit conv layers, real CIFAR-10 activations\n')
    any_n = next(iter(acc.values()))['n']
    pr(f'{any_n} test images; channel regrouping profiled on separate training images. Per-image counts; energy in '
       f'16b-MAC units (32b SRAM access 12, 128b pmem access 48, array 4 per streamed cycle, guard bit = '
       f'{FLAG0:.3f} x a 32b access; range = guard bit {FLAGS[0]:.3f}..{FLAGS[-1]:.3f}). DRAM excluded. '
       'Generated by Part3_Alphas/alpha2/software/scripts/zg_addr_study.py.\n')
    pr('### Where the zeros are\n')
    pr('| layer | C_in→C_out, H×W | zero activations | WS: all-zero interior words | WS, regrouped | padding share of '
       'padded words | OS: all-zero im2col words (row / 2x4 / 4x2) | OS: all-zero weight words | zero weights |')
    pr('|---|---|---|---|---|---|---|---|---|')
    for n, r in acc.items():
        m = meta[n]
        h, nit = m['h'], m['cin'] // ARR
        z_int = 1 - r['ws']['nz_int'].sum() / (r['n'] * nit * h * h)
        z_perm = 1 - r['ws_perm']['nz_int'].sum() / (r['n'] * nit * h * h)
        padsh = ((h + 2) ** 2 - h * h) / (h + 2) ** 2
        osz = []
        for sh in ('row', '2x4', '4x2'):
            if sh in r['os']:
                osz.append(f"{100 * os_model(r, m, wst[n], FLAG0, sh)[1]['act_zero_words']:.1f}")
            else:
                osz.append('–')
        st = os_model(r, m, wst[n], FLAG0)[1]
        zf = r['zero_frac'] / (r['n'] * m['cin'] * h * h)
        pr(f"| {n} | {m['cin']}→{m['cout']}, {h}×{h} | {100 * zf:.1f}% | {100 * z_int:.1f}% | {100 * z_perm:.1f}% | "
           f"{100 * padsh:.0f}% | {' / '.join(osz)}% | {100 * st['w_zero_words']:.2f}% | "
           f"{100 * wst[n]['wzero_frac']:.1f}% |")

    def tables(flow):
        pr(f'\n### {flow}: every layer mapped {flow} — change vs baseline\n')
        names = None
        rows = []
        tot = {}
        for n, r in acc.items():
            m = meta[n]
            if flow == 'WS':
                res = ws_model(r, m, FLAG0)
                res['W7 = W6 + channel regroup'] = ws_model(r, m, FLAG0, perm=True)['W6 window, zero skip']
                rng = [ws_model(r, m, f) for f in FLAGS]
                rngp = [ws_model(r, m, f, True)['W6 window, zero skip'] for f in FLAGS]
                for x, y in zip(rng, rngp):
                    x['W7 = W6 + channel regroup'] = y
            else:
                res = os_model(r, m, wst[n], FLAG0)[0]
                for sh in ('2x4', '4x2'):
                    if sh in r['os']:
                        res[f'O3 = O2, {sh} tiles'] = os_model(r, m, wst[n], FLAG0, sh)[0]['O2 step skip']
                    else:
                        res[f'O3 = O2, {sh} tiles'] = res['O2 step skip']
                rng = []
                for f in FLAGS:
                    x = os_model(r, m, wst[n], f)[0]
                    for sh in ('2x4', '4x2'):
                        x[f'O3 = O2, {sh} tiles'] = (os_model(r, m, wst[n], f, sh)[0]['O2 step skip'] if sh in r['os']
                                                     else x['O2 step skip'])
                    rng.append(x)
            names = list(res)
            b = res[names[0]]
            rows.append((n, {k: (100 * (v['E'] / b['E'] - 1), 100 * (v['cyc'] / b['cyc'] - 1),
                                 min(100 * (x[k]['E'] / b['E'] - 1) for x in rng),
                                 max(100 * (x[k]['E'] / b['E'] - 1) for x in rng)) for k, v in res.items()}))
            for k, v in res.items():
                t = tot.setdefault(k, [0, 0, [0] * 3])
                t[0] += v['E']; t[1] += v['cyc']
                for i, x in enumerate(rng):
                    t[2][i] += x[k]['E']
        pr('Each cell: on-chip energy change / cycle change (energy range over the guard-bit cost).\n')
        pr('| layer | ' + ' | '.join(names[1:]) + ' |')
        pr('|---|' + '---|' * (len(names) - 1))
        for n, d in rows:
            pr(f'| {n} | ' + ' | '.join(f'{d[k][0]:+.1f}% / {d[k][1]:+.1f}% [{d[k][2]:+.1f}, {d[k][3]:+.1f}]'
                                         for k in names[1:]) + ' |')
        b = tot[names[0]]
        pr('| **all layers** | ' + ' | '.join(
            f'**{100 * (tot[k][0] / b[0] - 1):+.1f}% / {100 * (tot[k][1] / b[1] - 1):+.1f}%** '
            f'[{min(100 * (tot[k][2][i] / b[2][i] - 1) for i in range(3)):+.1f}, '
            f'{max(100 * (tot[k][2][i] / b[2][i] - 1) for i in range(3)):+.1f}]' for k in names[1:]) + ' |')
        return tot

    tws = tables('WS')
    tos = tables('OS')

    # switcher (per-layer EDP pick): best WS scheme on WS layers, best OS scheme on OS layers
    pr('\n### Switcher (per-layer pick as in dataflow_model.md), whole network, per image\n')
    pr('| policy | on-chip energy (10³ MAC₁₆) | cycles | vs today (zg = 0) |')
    pr('|---|---|---|---|')
    combos = [('today, zg = 0', 'W0 baseline', 'O0 baseline'), ('today, zg = 1 (word guard)', 'W1 word guard',
              'O1 word guard'), ('WS window pad skip only (OS layers unchanged)', 'W5 window, pad skip', 'O0 baseline'),
              ('OS step skip only (WS layers unchanged)', 'W0 baseline', 'O2 step skip'),
              ('implicit pad + guard / step skip', 'W3 implicit pad + guard', 'O2 step skip'),
              ('window pad skip / step skip (no WS flags)', 'W5 window, pad skip', 'O2 step skip'),
              ('window zero skip / step skip', 'W6 window, zero skip', 'O2 step skip'),
              ('regrouped window zero skip / step skip', 'W7 = W6 + channel regroup', 'O2 step skip')]
    base = None
    for lab, kw, ko in combos:
        E = C = 0
        for n, r in acc.items():
            m = meta[n]
            if PICK[n] == 'WS':
                res = ws_model(r, m, FLAG0)
                res['W7 = W6 + channel regroup'] = ws_model(r, m, FLAG0, True)['W6 window, zero skip']
                v = res[kw]
            else:
                v = os_model(r, m, wst[n], FLAG0)[0][ko]
            E += v['E']; C += v['cyc']
        base = base or (E, C)
        pr(f'| {lab} | {E / 1e3:,.0f} | {C:,.0f} | energy {100 * (E / base[0] - 1):+.1f}%, cycles '
           f'{100 * (C / base[1] - 1):+.1f}% |')
    txt = '\n'.join(L)
    with open(os.path.join(OUT, 'zg_addr_study.md'), 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--report':
        d = np.load(os.path.join(OUT, 'stats.npz'), allow_pickle=True)
        report(d['acc'][0], d['wst'][0], json.loads(str(d['meta'])))
    else:
        main()
