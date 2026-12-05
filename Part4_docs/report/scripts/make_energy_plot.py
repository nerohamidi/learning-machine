"""Report figure: core dynamic energy of the post-fit FPGA netlist per workload, as shares by block (total printed), gating off / on.
Data: Part3_Alphas/alpha1/hardware/sim_gl/reports/energy.csv (summarize_gl.py: gate-level simulation + Quartus power analyzer).
Run from report/ (env ml):  python scripts/make_energy_plot.py  -> figs/gl_energy.pdf"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
rows = {r['name']: r for r in csv.DictReader(open(os.path.join(HERE, '..', '..', '..', 'Part3_Alphas', 'alpha1', 'hardware', 'sim_gl', 'reports',
                                                                 'energy.csv')))}
BLOCKS = [('mac_array', 'array', '#2a78d6'), ('L0', 'L0', '#7fb2e5'), ('IFIFO', 'IFIFO', '#d08a1e'),
          ('OFIFO', 'OFIFO', '#9aa5b1'), ('SFU', 'SFU', '#5c6b77'),
          ('corelet (top level: clock tree, glue)', 'clock, glue', '#d9d9d9')]
GROUPS = [('VGG f27, WS', 'ws_f27'), ('VGG f27, OS', 'os_f27'), ('VGG f24, WS', 'ws_f24'), ('VGG f24, OS', 'os_f24'),
          ('ViT attention, 8 heads', 'attn_l0'), ('Part 2, conventional', 'p2_conv'), ('Part 2, differential', 'p2_diff'),
          ('dense random, OS', 'os_rand')]

fig, ax = plt.subplots(figsize=(3.45, 1.75))
labels, y = [], 0
for title, key in GROUPS:
    for z, tag in (('zg0', 'off'),):      # gating off only; the change with gating on is in the energy table
        name = key if key == 'p2_conv' else f'{key}_{z}'
        r = rows.get(name)
        if r is None:
            continue
        parts = [float(r.get(col + '_nJ') or 0) for col, _, _ in BLOCKS]
        left = 0.0
        for v, (_, _, colr) in zip(parts, BLOCKS):
            ax.barh(y, 100 * v / sum(parts), left=left, color=colr, height=0.75, edgecolor='white', linewidth=0.3)
            left += 100 * v / sum(parts)
        tot = float(r['core_dyn_nJ']) / 1000
        ax.text(101.5, y, f'{tot:.2f} µJ', va='center', fontsize=6.5, color='#333')
        labels.append((y, title))
        y += 1
ax.set_yticks([p for p, _ in labels])
ax.set_yticklabels([t for _, t in labels], fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel('share of core dynamic energy (%)', fontsize=7)
ax.tick_params(axis='x', labelsize=6.5)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in BLOCKS]
ax.legend(handles, [l for _, l, _ in BLOCKS], fontsize=6.5, ncol=3, loc='lower center', bbox_to_anchor=(0.38, 1.0),
          frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, '..', 'figs', 'gl_energy.pdf'))
fig.savefig(os.path.join(HERE, '..', 'figs', 'gl_energy.png'), dpi=150)
