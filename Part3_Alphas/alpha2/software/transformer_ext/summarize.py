"""Collect ../result/vit_ext/<task>/*.json into ../result/vit_ext/summary.md (accuracy tables + cost model).
Usage: python summarize.py
"""

import glob
import json
import os
import statistics as st

from cost_model import lin_head_r, smx_head

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'result', 'vit_ext')
TASKS = [('cifarpair64', 64), ('cifarpair', 128), ('scifar16', 256), ('mqar64n128k256', 128), ('mqar128n256k512', 256)]
REF = os.path.join(HERE, '..', 'result', 'vit', 'ablation')   # original CIFAR-10 ablation (one seed)


def cell(v):
    if not v:
        return '–'
    if len(v) == 1:
        return f'{v[0]:.2f}'
    return f'{st.mean(v):.2f} ± {st.stdev(v):.2f} (n={len(v)})'


def main():
    lines = ['# Attention-needing tasks: softmax vs low-rank linear attention vs no attention\n',
             'Best test accuracy (%) over training; mean ± std over seeds where n > 1. '
             '`linear r=8` is the hardware head (vit.Block, d_qk = 8, d_v = 7, 8 heads); r = 16/32/64 are the same '
             'block with a wider ReLU feature map (rank of each head\'s N×N attention matrix ≤ r). Chance: '
             'CIFAR-pair / Pathfinder 50%, sCIFAR-16 10%, MQAR 1.6%.\n']
    cfgs = [('softmax', 8), ('linear', 8), ('linear_flex', 16), ('linear_flex', 32), ('linear_flex', 64), ('none', 8)]
    head = ['softmax', 'linear r=8 (HW)', 'linear r=16', 'linear r=32', 'linear r=64', 'no attention']
    lines.append('| task (N) | ' + ' | '.join(head) + ' |')
    lines.append('|---|' + '---|' * len(head))
    ref = {m: json.load(open(os.path.join(REF, f'{m}.json')))['best_test']
           for m in ('softmax', 'none') if os.path.exists(os.path.join(REF, f'{m}.json'))}
    if ref:
        lines.append(f'| cifar10 (64), from ../transformer ablation | {ref.get("softmax", "–")} | (82.93 via transfer) '
                     f'| – | – | – | {ref.get("none", "–")} |')
    for t, N in TASKS:
        row = []
        for m, r in cfgs:
            v = [json.load(open(f))['best_test'] for f in sorted(glob.glob(os.path.join(OUT, t, f'{m}_r{r}_s*.json')))]
            row.append(cell(v))
        lines.append(f'| {t} ({N}) | ' + ' | '.join(row) + ' |')
    lines.append('| pathfinder (64), dropped | ≈50 (chance, 50 of 100 ep) | – | – | – | – | – |')

    lines.append('\n## Hardware recipe on the new tasks (rank 8, seed 0)\n')
    lines.append('softmax teacher → swap → attention transfer (W_q, W_k) → finetune (CE+KD) → 4-bit QAT → bit-exact core '
                 '(`hw_attn.attn_core`, the RTL reference model).\n')
    keys = ['teacher_softmax', 'swap_to_linear_no_training', 'after_attention_transfer', 'linear_float_finetuned',
            'linear_4bit_fakequant', 'linear_4bit_hw_exact']
    lines.append('| task | ' + ' | '.join(keys) + ' | mean cos (transfer) |')
    lines.append('|---|' + '---|' * (len(keys) + 1))
    for t, _ in TASKS:
        f = os.path.join(OUT, t, 'hw_s0.json')
        if os.path.exists(f):
            h = json.load(open(f))
            cos = st.mean(h['transfer_cos']) if 'transfer_cos' in h else float('nan')
            lines.append(f'| {t} | ' + ' | '.join(f'{h[k]:.2f}' if k in h else '–' for k in keys) + f' | {cos:.3f} |')

    rl = os.path.join(OUT, 'cifarpair64', 'rtl_check.log')
    if os.path.exists(rl):
        last = open(rl).read().strip().splitlines()[-1]
        lines.append(f'\nRTL (unchanged core_tb_attn, cifarpair64 4-bit model, rtl_check.py): **{last}** '
                     '(S, S8 words, outputs + normaliser checked per head).')

    lines.append('\n## Cost per head on the 8x8 array (cycles; model extrapolated from the measured rank-8 core)\n')
    lines.append('| N | linear r=8 | r=16 | r=32 | r=64 | softmax |')
    lines.append('|---|---|---|---|---|---|')
    for N in (64, 128, 256):
        lines.append(f'| {N} | ' + ' | '.join(f'{lin_head_r(N, r):,}' for r in (8, 16, 32, 64)) + f' | {smx_head(N):,} |')
    txt = '\n'.join(lines) + '\n'
    open(os.path.join(OUT, 'summary.md'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
