"""Generic matrix-product stimulus for measuring cycle counts in RTL (validates the cycle model).

Y[M x N] = A[M x K] @ B[K x N], A unsigned 4-bit (activations), B signed 4-bit (weights), random integers.
Writes the same file formats as the conv flows, so the unchanged testbenches run it:
  --mode os : core_tb.v (OS)  (os_act_p*, os_wgt_o*, out_otile*, config.txt)
              PE row = output row (M), PE column = output column (N), reduction over K inside each PE.
  --mode ws : core_tb_tiled.v compiled with -Pcore_tb_tiled.len_kij=1 (a 1x1 conv: nij = M, ic = K, oc = N)
              (activation_tile*, weight_itile*_otile*_kij0, acc_address, out_otile*, config.txt)
pmem holds at most 1024 output rows, so wide products are split into column chunks (--out gets _c0, _c1, ...).

Usage (from Part3_Alphas/alpha1/software/; hardware/sim/run_gemm.sh runs every case):
    python scripts/gen_gemm_stimulus.py --M 64 --K 8 --N 64 --mode ws --out ../hardware/sim/stim_gemm/qkT_n64_ws
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


def ceil8(x):
    return (x + ARRAY - 1) // ARRAY


def gen_os(A, B, Y, out):
    M, K = A.shape
    N = B.shape[1]
    n_pt, n_ot = ceil8(M), ceil8(N)
    os.makedirs(out, exist_ok=True)
    for pt in range(n_pt):
        lines = []
        for s in range(K):
            v = [A[ARRAY * pt + r, s] if ARRAY * pt + r < M else 0 for r in range(ARRAY)]
            lines.append(pack(v, BW, False))
        write(os.path.join(out, 'os_act_p{}.txt'.format(pt)), ['#row7..row0=M#', '#line=k#', '#ptile{}#'.format(pt)],
              lines)
    for ot in range(n_ot):
        lines = []
        for s in range(K):
            v = [B[s, ARRAY * ot + c] if ARRAY * ot + c < N else 0 for c in range(ARRAY)]
            lines.append(pack(v, BW, True))
        write(os.path.join(out, 'os_wgt_o{}.txt'.format(ot)), ['#col7..col0=N#', '#line=k#', '#otile{}#'.format(ot)],
              lines)
    write_out(Y, out, n_ot)
    with open(os.path.join(out, 'config.txt'), 'w') as f:
        f.write('{} {} {} {} {}\n'.format(n_pt, n_ot, K, 0, M))


def gen_ws(A, B, Y, out):
    M, K = A.shape
    N = B.shape[1]
    n_it, n_ot = ceil8(K), ceil8(N)
    assert n_it * M <= 2032, 'activations must fit below the weight buffers in xmem'
    os.makedirs(out, exist_ok=True)
    for it in range(n_it):
        lines = [pack([A[m, ARRAY * it + i] if ARRAY * it + i < K else 0 for i in range(ARRAY)], BW, False)
                 for m in range(M)]
        write(os.path.join(out, 'activation_tile{}.txt'.format(it)), ['#ic7..ic0#', '#line=nij#', '#tile#'], lines)
        for ot in range(n_ot):
            lines = []
            for c in range(ARRAY):
                n = ARRAY * ot + c
                lines.append(pack([B[ARRAY * it + i, n] if (n < N and ARRAY * it + i < K) else 0
                                   for i in range(ARRAY)], BW, True))
            write(os.path.join(out, 'weight_itile{}_otile{}_kij0.txt'.format(it, ot)),
                  ['#col_t=oc#', '#ic7..ic0#', '#4b_signed#'], lines)
    write_out(Y, out, n_ot)
    write(os.path.join(out, 'acc_address.txt'), ['#1_line_per_o#', '#addr=nij#', '#11b#'],
          [format(m, '011b') for m in range(M)])
    with open(os.path.join(out, 'config.txt'), 'w') as f:
        f.write('{} {} {} {} {}\n'.format(n_it, n_ot, 0, M, M))


def write_out(Y, out, n_ot):
    M, N = Y.shape
    for ot in range(n_ot):
        lines = [pack([Y[m, ARRAY * ot + c] if ARRAY * ot + c < N else 0 for c in range(ARRAY)], PSUM_BW, True)
                 for m in range(M)]
        write(os.path.join(out, 'out_otile{}.txt'.format(ot)), ['#relu=0#', '#col7..col0#', '#line=o#'], lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--M', type=int, required=True)
    p.add_argument('--K', type=int, required=True)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--mode', choices=('os', 'ws'), required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    A = rng.integers(0, 16, size=(a.M, a.K))
    B = rng.integers(-8, 8, size=(a.K, a.N))
    Y = A @ B
    assert np.abs(Y).max() < 2 ** (PSUM_BW - 1)
    max_cols = (1024 // a.M) * ARRAY          # pmem output region: 1024 rows
    chunks = [(c, min(c + max_cols, a.N)) for c in range(0, a.N, max_cols)]
    for i, (c0, c1) in enumerate(chunks):
        out = a.out if len(chunks) == 1 else '{}_c{}'.format(a.out, i)
        (gen_os if a.mode == 'os' else gen_ws)(A, B[:, c0:c1], Y[:, c0:c1], out)
        print('{}: M={} K={} N={} ({} of {} column chunks) mode={}'.format(out, a.M, a.K, c1 - c0, i + 1,
                                                                       len(chunks), a.mode))


if __name__ == '__main__':
    main()
