"""Apply a static input-channel permutation (W7 'channel regrouping') to a tiled stimulus directory.

New input channel j (tile j // 8, row j % 8) = old channel perm[j]. Activations and weights are permuted the same way,
so every output (out_otile*.txt) is unchanged; config.txt, acc_address.txt and out_otile*.txt are copied as they are.
The permutation comes from zg_addr_study.py (profiled on training images, stats.npz).

Usage (from Part3_Alphas/alpha2/software/; run zg_addr_study.py first for results/zg_addr/stats.npz):
    python scripts/permute_stim.py ../hardware/sim/stim_f24 ../hardware/sim_zg_addr/stim_f24_perm f24
"""
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARR, BW = 8, 4


def read(path):
    lines = open(path).read().split('\n')
    return lines[:3], [ln for ln in lines[3:] if ln.strip()]


def write(path, head, body):
    open(path, 'w').write('\n'.join(head + body) + '\n')


def lanes(word):            # 32b string, row 7 ... row 0  ->  list [row0 .. row7] of 4b strings
    return [word[32 - BW * (r + 1):32 - BW * r] for r in range(ARR)]


def unlanes(ls):
    return ''.join(reversed(ls))


def main(src, dst, layer):
    perm = np.load(os.path.join(HERE, '..', 'results', 'zg_addr', 'stats.npz'), allow_pickle=True)['perms'][0][layer]
    n_it, n_ot, _, len_nij, _ = map(int, open(os.path.join(src, 'config.txt')).read().split())
    assert len(perm) == n_it * ARR and sorted(perm) == list(range(n_it * ARR))
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f == 'config.txt' or f.startswith('acc_address') or f.startswith('out_'):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    # activations: [it][nij] -> lanes
    acts = [read(os.path.join(src, f'activation_tile{it}.txt')) for it in range(n_it)]
    for it in range(n_it):
        head = acts[it][0]
        body = []
        for q in range(len_nij):
            body.append(unlanes([lanes(acts[perm[it * ARR + r] // ARR][1][q])[perm[it * ARR + r] % ARR]
                                 for r in range(ARR)]))
        write(os.path.join(dst, f'activation_tile{it}.txt'), head, body)
    # weights: file (it, ot, kij), line t = output channel, lanes = input channels of tile it
    for ot in range(n_ot):
        for k in range(9):
            w = [read(os.path.join(src, f'weight_itile{it}_otile{ot}_kij{k}.txt')) for it in range(n_it)]
            for it in range(n_it):
                body = [unlanes([lanes(w[perm[it * ARR + r] // ARR][1][t])[perm[it * ARR + r] % ARR] for r in range(ARR)])
                        for t in range(ARR)]
                write(os.path.join(dst, f'weight_itile{it}_otile{ot}_kij{k}.txt'), w[it][0], body)


if __name__ == '__main__':
    main(*sys.argv[1:4])
