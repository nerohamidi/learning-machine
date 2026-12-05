"""Cycle / memory cost of a rank-r linear-attention head on the 8x8 array (MODEL, extrapolated from the measured
rank-8 core: A = N + 32, R = 20, B = 2 (N + 59) + 2 -> 364 cycles at N = 64, core_tb_attn.v), vs softmax on the
same array (dataflow_model.smx_head). Imports Part3_Alphas/alpha1/software/scripts/dataflow_model.py unchanged.

A rank-r head (d_qk = r, d_v = 7 + the ones lane) is tiled into r/8 rank-8 tiles:
  phase A  (OS)  S^T = [V|1]^T phi(K): 8 value rows x r key features -> r/8 output tiles, each N + 32 cycles
  requant  (SFU) one OR-reduction exponent per head; 20 cycles per drained tile
  phase B  (WS)  P = phi(Q) S8: reduction over r -> r/8 kernel tiles x 2 nibble passes, accumulated in pmem
                 (the existing OFIFO + pmem path); the divider runs on the last pass only (+2 latency once)
Usage: python cost_model.py  -> markdown table on stdout
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'alpha1', 'software', 'scripts'))
from dataflow_model import OVH_WS, lin_head, smx_head  # noqa: E402


def lin_head_r(N, r):
    t = r // 8
    return t * (N + 32) + t * 20 + t * 2 * (N + OVH_WS + 1) + 2


def table(Ns=(64, 128, 256, 1024), ranks=(8, 16, 32, 64)):
    assert lin_head_r(64, 8) == lin_head(64) == 364
    rows = ['| N | ' + ' | '.join(f'linear r={r}' for r in ranks) + ' | softmax | state r=8..64 vs score buffer |',
            '|---|' + '---|' * (len(ranks) + 2)]
    for N in Ns:
        s = smx_head(N)
        cells = [f'{lin_head_r(N, r):,} ({s / lin_head_r(N, r):.1f}x)' for r in ranks]
        rows.append(f'| {N} | ' + ' | '.join(cells) + f' | {s:,} | {8 * 8 * 2}..{64 * 8 * 2} B vs {N * N * 2 / 1024:,.0f} kB |')
    return '\n'.join(rows)


if __name__ == '__main__':
    print('Cycles per head (speed-up vs softmax in brackets); MACs per head: linear 2*N*r*8, softmax 2*N^2*8\n')
    print(table())
