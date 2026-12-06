"""+alpha C figure: modelled energy of zero-guard gating (software/scripts/zg_energy_model.py).
(a) array energy change, gating on vs off, per workload: bar = nominal, whisker = assumption sweep, open marker = incl. guard flops.
(b) on-chip energy (SRAM + array) for VGG f24 in WS and OS, gating off vs on, normalized to WS gating off.
Run from report/ (env ml):  python scripts/make_zg_plot.py  -> figs/zg_energy.pdf"""
import os
import sys
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'Part3_Alphas', 'alpha2', 'software', 'scripts'))
import zg_energy_model as m

FIGS = os.path.join(os.path.dirname(__file__), '..', 'figs')
ws, os_c, sram_c, ink = '#2E5C8A', '#D08A1E', '#c9c9c9', '#555'


def style(ax):
    ax.tick_params(labelsize=6, colors=ink)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


res = [r for r in m.results()]
fig, (a, b) = plt.subplots(1, 2, figsize=(5.4, 1.75), gridspec_kw=dict(width_ratios=[1.35, 1]))

# (a) array energy change
labels, y = [], 0
for r in res:
    col = ws if r['flow'] == 'WS' else (os_c if r['flow'] == 'OS' else '#7a5c99')
    n, g = r['nom'], r['rng']
    a.barh(y, n['arr'], color=col, height=0.62)
    a.plot(g['arr'], [y, y], color=ink, lw=0.8)
    a.plot([n['arr_g']], [y], 'o', mfc='white', mec=ink, ms=3.2, mew=0.8)
    labels.append(f"{r['label'].replace(' (control)', '').replace(', layer 0', ' L0').replace('Part 2 delta frames', 'Part 2 deltas')} "
                  f"{r['flow']}")
    y += 1
a.set_yticks(range(len(labels)))
a.set_yticklabels(labels, fontsize=6)
a.invert_yaxis()
a.axvline(0, color=ink, lw=0.6)
a.set_xlim(-65, 15)
a.set_xlabel('array energy change, gating on vs. off (%)', fontsize=7)
a.set_title('bar: nominal · line: assumption range · o: incl. guard flops', fontsize=5.5, color=ink, loc='right')
style(a)

# (b) on-chip split, VGG f24
def split(prefix, zg):
    d = m.read(prefix, zg)
    u = (m.read(m.CAL, 0)['mac'] / 16) / m.activity(m.read(m.CAL, 0), m.BETA0, m.GAMMA0)
    return d['sram'], u * m.activity(d, m.BETA0, m.GAMMA0)

bars = [('WS off', 'ws_f24_fast', 0), ('WS on', 'ws_f24_fast', 1), ('OS off', 'os_f24', 0), ('OS on', 'os_f24', 1)]
base = sum(split('ws_f24_fast', 0))
for i, (lab, p, z) in enumerate(bars):
    s, e = split(p, z)
    col = ws if lab.startswith('WS') else os_c
    b.bar(i, s / base, color=sram_c, width=0.62)
    b.bar(i, e / base, bottom=s / base, color=col, width=0.62)
    b.text(i, (s + e) / base + 0.015, f'array\n{100 * e / (s + e):.0f}%', ha='center', fontsize=5.5, color=ink)
b.set_xticks(range(4))
b.set_xticklabels([l for l, _, _ in bars], fontsize=6)
b.set_ylim(0, 1.25)
b.set_ylabel('on-chip energy (WS off = 1)', fontsize=6.5)
b.set_title('VGG f24: SRAM (grey) + array', fontsize=6, color=ink)
style(b)

fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(FIGS, 'zg_energy.pdf'))
fig.savefig(os.path.join(FIGS, 'zg_energy.png'), dpi=150)
