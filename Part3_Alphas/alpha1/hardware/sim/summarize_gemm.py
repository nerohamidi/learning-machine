"""Summarize run_gemm.sh: measured RTL cycles of every matrix product vs the cycle model (dataflow_model.py),
and the per-head / per-block attention comparison built only from measured numbers.
Usage (from hardware/sim): python3 summarize_gemm.py > gemm_logs/summary.md"""
import glob
import os
import re
from collections import defaultdict

OVH_WS, OVH_OS = 58, 29
LIN_HEAD_N64 = 364            # measured: core_tb_attn.v (phase A 96 + requant 20 + phase B 248), 144/144 heads exact
SHAPES = {'qkT': lambda N: (N, 8, N, 'WS'), 'pv': lambda N: (N, N, 8, 'OS'), 'qkv': lambda N: (N, 128, 184, 'OS'),
          'proj': lambda N: (N, 56, 128, 'OS'), 'fc1': lambda N: (N, 128, 256, 'OS'),
          'fc2': lambda N: (N, 256, 128, 'OS')}


def c8(x):
    return (x + 7) // 8


def model(M, K, N, mode):
    if mode == 'WS':
        return c8(K) * c8(N) * (M + OVH_WS)
    return c8(M) * c8(N) * (K + OVH_OS)


meas, l1, ok = defaultdict(int), defaultdict(int), defaultdict(lambda: True)
for f in sorted(glob.glob('gemm_logs/*.log')):
    name = re.sub(r'_c\d+$', '', os.path.basename(f)[:-4])
    s = open(f).read()
    m = re.search(r'compute \([^)]*\) (\d+)', s)
    meas[name] += int(m.group(1))
    l1[name] += int(re.search(r'L1 load (\d+)', s).group(1))
    ok[name] &= 'RESULT: PASS' in s

print('## Matrix products measured in RTL vs the cycle model\n')
print('Compute cycles (stream, drain and write-back; DRAM-to-L1 loads listed separately). Random 4-bit operands; '
      'every output checked.\n')
print('| product | M×K×N | dataflow | measured | model | error | DRAM→L1 cycles | outputs |')
print('|---|---|---|---|---|---|---|---|')
for N in (64, 256):
    for op, shp in SHAPES.items():
        n = f'{op}_n{N}'
        if n not in meas:
            continue
        M, K, Nn, mode = shp(N)
        mo = model(M, K, Nn, mode)
        print(f'| {n} | {M}×{K}×{Nn} | {mode} | {meas[n]:,} | {mo:,} | {100 * (meas[n] - mo) / mo:+.1f}% | '
              f'{l1[n]:,} | {"PASS" if ok[n] else "FAIL"} |')

print('\n## Attention per head and per ViT block (8 heads), from measured cycles\n')
print('Softmax is charged only its two matrix products (QKᵀ, PV): its exp/max/sum/divide passes are not built, so '
      'the softmax numbers are lower bounds. The model adds 3·N·N/8 cycles for those passes.\n')
print('| N | linear head | softmax head ≥ (QKᵀ + PV) | head ratio ≥ | block GEMMs | block, linear | '
      'block, softmax ≥ | block ratio ≥ |')
print('|---|---|---|---|---|---|---|---|')
for N in (64, 256):
    need = [f'{o}_n{N}' for o in SHAPES]
    if not all(n in meas for n in need):
        continue
    lin = LIN_HEAD_N64 if N == 64 else (N + 32) + 20 + 2 * (N + OVH_WS + 1) + 2
    src = 'measured' if N == 64 else 'model'
    smx = meas[f'qkT_n{N}'] + meas[f'pv_n{N}']
    g = sum(meas[f'{o}_n{N}'] for o in ('qkv', 'proj', 'fc1', 'fc2'))
    bl, bs = g + 8 * lin, g + 8 * smx
    print(f'| {N} | {lin:,} ({src}) | {smx:,} | {smx / lin:.1f}× | {g:,} | {bl:,} | {bs:,} | {bs / bl:.2f}× |')
