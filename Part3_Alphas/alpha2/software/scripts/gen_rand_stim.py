"""Alpha 2, zero skipping by addressing: random-data 3x3 conv layers for the corner-case / stress runs of
hardware/sim_zg_addr (core_tb_win_rtl.v, core_tb_os_rtl.v). Same file formats as
scripts/gen_tiled_stimulus.py (WS) and scripts/gen_os_stimulus.py (OS); expected outputs = integer conv (+ReLU).

Zero patterns of the activations (4b unsigned):
  e0, e50, e90, e100   each value zero with probability 0 / 0.5 / 0.9 / 1 (e100: every pass / tile fully skipped)
  px70                 whole 8-channel words zero with probability 0.7 (what the word guard / zero skip sees)
Weights (4b signed, |w| <= 7) are zero with probability wz; OS layers additionally get all-zero weight words at
the reduction steps around tile and chunk edges (0, 1, K-2, K-1, 1022..1025, 2046..2049 when they exist), which
is where the OS testbench splits a K > 2048 reduction into 1024-step chunks.
Layers with C_in = 256 use small values (acts 0..3, |w| <= 2) so that 16-bit partial sums cannot overflow.

Usage (no GPU, numpy only; run_zg_addr.sh calls it):  python3 gen_rand_stim.py --out ../../hardware/sim_zg_addr/stim_rand
Writes ws_<name>/ and os_<name>/ per case and cases.txt (one line per case: name H C_in C_out zero_pattern).
"""
import argparse
import os

import numpy as np

ARRAY, BW, PSUM_BW = 8, 4, 16


def twos(v, bits):
    return format(int(v) & ((1 << bits) - 1), '0{}b'.format(bits))


def pack(values, bits, signed):
    """values[0] goes to the LSBs (row 0 / column 0)."""
    if signed:
        return ''.join(twos(v, bits) for v in reversed(values))
    return ''.join(format(int(v), '0{}b'.format(bits)) for v in reversed(values))


def write(path, header, lines):
    with open(path, 'w') as f:
        for h in header:
            f.write(h + '\n')
        for ln in lines:
            f.write(ln + '\n')


def conv3x3(x, w):
    """x [C_in, H, H] int, w [C_out, C_in, 3, 3] int -> [C_out, H*H] (padding 1)."""
    c_in, h, _ = x.shape
    xp = np.zeros((c_in, h + 2, h + 2), dtype=np.int64)
    xp[:, 1:h + 1, 1:h + 1] = x
    out = np.zeros((w.shape[0], h, h), dtype=np.int64)
    for ky in range(3):
        for kx in range(3):
            out += np.einsum('oc,cyx->oyx', w[:, :, ky, kx], xp[:, ky:ky + h, kx:kx + h])
    return out.reshape(w.shape[0], h * h), xp


def make_case(rng, h, c_in, c_out, pat, wz):
    amax, wmax = (3, 2) if c_in > 64 else (15, 7)
    x = rng.integers(0, amax + 1, size=(c_in, h, h))
    if pat.startswith('e'):
        x[rng.random(x.shape) < int(pat[1:]) / 100] = 0
    elif pat == 'px70':
        for it in range(c_in // ARRAY):
            m = rng.random((h, h)) < 0.7
            x[ARRAY * it:ARRAY * (it + 1), m] = 0
    w = rng.integers(-wmax, wmax + 1, size=(c_out, c_in, 3, 3))
    w[rng.random(w.shape) < wz] = 0
    return x, w


def force_zero_weight_steps(w, k_steps):
    """all-zero weight words (8 output channels) at reduction steps around tile / chunk edges (OS)."""
    steps = {0, 1, k_steps - 2, k_steps - 1}
    for e in (1024, 2048):
        steps |= {e - 2, e - 1, e, e + 1}
    for s in sorted(t for t in steps if 0 <= t < k_steps):
        ic, kij = divmod(s, 9)
        ky, kx = divmod(kij, 3)
        w[:, ic, ky, kx] = 0


def write_ws(d, x, w, relu):
    os.makedirs(d, exist_ok=True)
    c_out, c_in = w.shape[:2]
    h = x.shape[1]
    out, xp = conv3x3(x, w)
    p = h + 2
    a = xp.reshape(c_in, -1)
    n_it, n_ot = c_in // ARRAY, c_out // ARRAY
    for it in range(n_it):
        write(os.path.join(d, 'activation_tile{}.txt'.format(it)), ['#row7[msb]...row0[lsb]#', '#line=nij#', '#rand#'],
              [pack(a[ARRAY * it:ARRAY * (it + 1), n].tolist(), BW, False) for n in range(p * p)])
    for ot in range(n_ot):
        for it in range(n_it):
            for kij in range(9):
                ky, kx = divmod(kij, 3)
                wt = w[ARRAY * ot:ARRAY * (ot + 1), ARRAY * it:ARRAY * (it + 1), ky, kx]
                write(os.path.join(d, 'weight_itile{}_otile{}_kij{}.txt'.format(it, ot, kij)),
                      ['#col_t=oc#', '#ic7[msb]...ic0[lsb]#', '#4b_signed#'], [pack(wt[t].tolist(), BW, True) for t in range(ARRAY)])
    # 16-bit headroom of every raw psum and every partial over ic tiles
    for ot in range(n_ot):
        part = np.zeros((h * h, ARRAY), dtype=np.int64)
        for it in range(n_it):
            o_part, _ = conv3x3(x[ARRAY * it:ARRAY * (it + 1)], w[ARRAY * ot:ARRAY * (ot + 1), ARRAY * it:ARRAY * (it + 1)])
            part += o_part.T
            assert np.abs(part).max() < 2 ** (PSUM_BW - 1)
    final = np.maximum(out, 0) if relu else out
    assert np.abs(out).max() < 2 ** (PSUM_BW - 1)
    for ot in range(n_ot):
        write(os.path.join(d, 'out_otile{}.txt'.format(ot)), ['#relu={}#'.format(relu), '#col7[msb]...col0[lsb]#', '#line=o_nij#'],
              [pack(final[ARRAY * ot:ARRAY * (ot + 1), o].tolist(), PSUM_BW, True) for o in range(h * h)])
    addr = []
    for o in range(h * h):
        oy, ox = divmod(o, h)
        for kij in range(9):
            ky, kx = divmod(kij, 3)
            addr.append(format(kij * p * p + (oy + ky) * p + (ox + kx), '011b'))
    write(os.path.join(d, 'acc_address.txt'), ['#9_lines_per_o_nij#', '#addr#', '#11b#'], addr)
    with open(os.path.join(d, 'config.txt'), 'w') as f:
        f.write('{} {} {} {} {}\n'.format(n_it, n_ot, relu, p * p, h * h))


def write_os(d, x, w, relu):
    os.makedirs(d, exist_ok=True)
    c_out, c_in = w.shape[:2]
    h = x.shape[1]
    out, xp = conv3x3(x, w)
    n_pt, n_ot, k_steps = (h * h + ARRAY - 1) // ARRAY, c_out // ARRAY, c_in * 9
    steps = [(ic, kij) for ic in range(c_in) for kij in range(9)]
    for pt in range(n_pt):
        lines = []
        for ic, kij in steps:
            ky, kx = divmod(kij, 3)
            v = []
            for r in range(ARRAY):
                o = ARRAY * pt + r
                v.append(xp[ic, o // h + ky, o % h + kx] if o < h * h else 0)
            lines.append(pack(v, BW, False))
        write(os.path.join(d, 'os_act_p{}.txt'.format(pt)), ['#row7[msb]...row0[lsb]=pixel#', '#line=step#', '#rand#'], lines)
    for ot in range(n_ot):
        lines = []
        for ic, kij in steps:
            ky, kx = divmod(kij, 3)
            lines.append(pack(w[ARRAY * ot:ARRAY * (ot + 1), ic, ky, kx].tolist(), BW, True))
        write(os.path.join(d, 'os_wgt_o{}.txt'.format(ot)), ['#col7[msb]...col0[lsb]=oc#', '#line=step#', '#rand#'], lines)
    final = np.maximum(out, 0) if relu else out
    for ot in range(n_ot):
        write(os.path.join(d, 'out_otile{}.txt'.format(ot)), ['#relu={}#'.format(relu), '#col7[msb]...col0[lsb]#', '#line=o_nij#'],
              [pack(final[ARRAY * ot:ARRAY * (ot + 1), o].tolist(), PSUM_BW, True) for o in range(h * h)])
    with open(os.path.join(d, 'config.txt'), 'w') as f:
        f.write('{} {} {} {} {}\n'.format(n_pt, n_ot, k_steps, relu, h * h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = []
    for h in (2, 4, 6):
        for c_in, c_out in ((8, 8), (16, 16)):
            for pat in ('e0', 'e50', 'e90', 'e100', 'px70'):
                cases.append((h, c_in, c_out, pat))
    for pat in ('e50', 'px70', 'e100'):
        cases.append((4, 256, 8, pat))
    lines = []
    for n, (h, c_in, c_out, pat) in enumerate(cases):
        name = 'h{}_c{}x{}_{}'.format(h, c_in, c_out, pat)
        x, w = make_case(rng, h, c_in, c_out, pat, wz=0.3 if n % 2 else 0.0)
        relu = int(rng.integers(0, 2))
        write_ws(os.path.join(args.out, 'ws_' + name), x, w, relu)
        force_zero_weight_steps(w, c_in * 9)
        write_os(os.path.join(args.out, 'os_' + name), x, w, relu)
        zw = np.mean(np.all(x.reshape(c_in // ARRAY, ARRAY, -1) == 0, axis=1))
        lines.append('{} {} {} {} {} relu={} zero_words={:.2f}'.format(name, h, c_in, c_out, pat, relu, zw))
    with open(os.path.join(args.out, 'cases.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
