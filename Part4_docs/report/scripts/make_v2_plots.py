"""Report v2 figures that replace two tables of report.tex with plots (numbers copied from those tables).
(1) v2_wsos.pdf : WS vs OS on the three VGG layers -- (a) compute cycles (RTL), (b) core energy (post-fit netlist).
(2) v2_zskip.pdf: zero skipping by addressing vs the word guard, change against no skipping, WS and OS panels.
(4) v2_part2_delta.pdf: histogram of the Part 2 frame differences, computed from the provided X0-X3.
(5) v2_zskip_sweep.pdf: WS zero skip vs pad skip on the 33 random layers (Part3_Alphas/alpha2/hardware/sim_zg_addr/logs_rtl).
(3) v2_part2_cycles.pdf: Part 2 cycle breakdown sized for one IEEE column (Table p2 numbers).
Sources: report.tex Tables wsos, energy, zskip (RTL cycle counts; gate-level energy; zskip energy is the access-count model).
Run from report/ (env ml):  python scripts/make_v2_plots.py"""
import os
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), '..', 'figs')
c1, c2, cg, ink = '#2a78d6', '#eb6834', '#b9b9b9', '#555'   # same palette as make_alpha_plots.py (validated)
W, H, FS = 1.71, 1.45, 7.5


def style(ax):
    ax.tick_params(labelsize=FS - 0.5, colors=ink, length=2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#999')


def save(fig, name):
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(FIGS, name + '.pdf'))
    fig.savefig(os.path.join(FIGS, name + '.png'), dpi=150)


# ---------- (1) WS vs OS ----------
def pair_bars(name, layers, ws, os_, ylabel, ratio_fmt):
    fig, ax = plt.subplots(figsize=(W, H))
    x = np.arange(len(layers)); w = 0.36
    ax.bar(x - w / 2 - 0.01, ws, w, color=c1, label='WS')
    ax.bar(x + w / 2 + 0.01, os_, w, color=c2, label='OS')
    for i in range(len(layers)):
        ax.text(x[i], ws[i] * 1.3, ratio_fmt.format(ws[i] / os_[i]), ha='center', va='bottom',
                fontsize=FS - 0.5, color=ink, fontweight='bold')
    ax.set_yscale('log')
    ax.set_xticks(x); ax.set_xticklabels(layers, fontsize=FS - 0.5)
    ax.set_ylabel(ylabel, fontsize=FS, labelpad=1)
    ax.set_ylim(min(os_) / 2.5, max(ws) * 12)
    ax.grid(True, axis='y', which='major', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
    ax.legend(fontsize=FS - 0.5, frameon=False, loc='upper left', ncol=2, handlelength=1, columnspacing=0.8,
              borderaxespad=0.1)
    style(ax)
    save(fig, name)


pair_bars('v2_wsos_cycles', ['f27', 'f24', 'f29'], [1055, 34256, 67520], [202, 4678, 12928],
          'compute cycles (RTL)', '{:.1f}×')
pair_bars('v2_wsos_energy', ['f27', 'f24'], [2398, 78067], [654, 27104],
          'core energy, nJ (netlist)', '{:.1f}×')

# ---------- (2) zero skipping ----------
zs = {  # layer: (guard energy, skip cycles, skip energy), % change vs no skipping
    'WS': {'f27': (-5.5, -22.8, -52.1), 'f24': (-6.1, -26.3, -54.7), 'f29': (-5.4, -25.4, -51.7)},
    'OS': {'f27': (+0.9, -5.9, -6.4), 'f24': (-8.3, -11.9, -8.5), 'f29': (-2.8, -14.1, -13.5)},
}
series = [('guard: energy', cg), ('skip: cycles', c1), ('skip: energy', c2)]
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.5), sharey=True)
for ax, mode in zip(axes, ('WS', 'OS')):
    layers = list(zs[mode])
    x = np.arange(len(layers)); w = 0.26
    for k, (lab, col) in enumerate(series):
        vals = [zs[mode][l][k] for l in layers]
        ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=col, label=lab)
    ax.axhline(0, color='#999', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(layers, fontsize=FS - 0.5)
    ax.set_title(mode, fontsize=FS, color=ink, pad=2)
    ax.set_ylim(-60, 5)
    ax.grid(True, axis='y', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
    style(ax)
axes[0].set_ylabel('change vs. no skipping (%)', fontsize=FS, labelpad=1)
axes[1].legend(fontsize=FS - 1, frameon=False, loc='lower right', handlelength=1, borderaxespad=0.1)
save(fig, 'v2_zskip')

# ---------- (3) Part 2 cycles, column-width version of make_plots.py's part2_cycles ----------
c3 = '#1baf7a'   # same three colors as make_plots.py
rows = [('conventional', 2681, 25384, 0, 28081), ('differential', 1706, 15094, 1026, 17842)]
labs = ['DRAM→xmem', 'compute', 'reconstruction']
fig, ax = plt.subplots(figsize=(3.45, 1.2))
for k, (name, *segs, tot) in enumerate(rows):
    left = 0
    for v, col, lab in zip(segs, (c1, c2, c3), labs):
        if v:
            ax.barh(k, v, left=left, height=0.55, color=col, edgecolor='white', linewidth=1.2,
                    label=lab if k == 1 else None)
        left += v
    ax.text(tot + 400, k, f'{tot:,}' + ('  (1.57× fewer)' if k else ''), va='center', fontsize=FS - 0.5, color=ink,
            fontweight='bold' if k else None)
ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows], fontsize=FS - 0.5); ax.invert_yaxis()
ax.set_xlim(0, 33000); ax.set_xticks([0, 10000, 20000, 30000]); ax.set_xticklabels(['0', '10k', '20k', '30k'])
ax.set_xlabel('clock cycles for four frames (simulated)', fontsize=FS, labelpad=1)
ax.grid(True, axis='x', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=FS - 1, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1,
          borderaxespad=0.1)
style(ax)
save(fig, 'v2_part2_cycles')

# ---------- (4) Part 2 frame differences: histogram of dX_i = X_i - X0 (all three frames pooled) ----------
FR = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Part1_Vanilla', 'software', 'part2_input_frames')
X = [np.loadtxt(os.path.join(FR, f'X{i}.txt'), dtype=int) for i in range(4)]
d = np.concatenate([X[i] - X[0] for i in (1, 2, 3)])
vals = np.arange(-8, 8)
cnt = np.array([(d == v).sum() for v in vals]) / len(d) * 100
fig, ax = plt.subplots(figsize=(3.45, 1.35))
ax.axvspan(-8.5, 7.5, color='#f1f1f1', lw=0)
ax.bar(vals, cnt, 0.75, color=c1)
ax.text(0.5, cnt[vals == 0][0] - 2, f'{cnt[vals == 0][0]:.0f}% zero', ha='left', va='top', fontsize=FS - 0.5, color=ink)
ax.text(-8.3, 31, 'signed 4-bit range\n$[-8, 7]$', ha='left', va='top', fontsize=FS - 1, color=ink)
ax.text(7.3, 31, f'outside: {(np.abs(d) > 7).sum()} of {len(d):,}', ha='right', va='top', fontsize=FS - 1,
        color=ink)
ax.set_ylim(0, 32); ax.set_xlim(-9, 8); ax.set_xticks([-8, -4, 0, 4, 7])
ax.set_xlabel(r'frame difference $\Delta X_i = X_i - X_0$ (frames 1–3)', fontsize=FS, labelpad=1)
ax.set_ylabel('% of values', fontsize=FS, labelpad=1)
style(ax)
save(fig, 'v2_part2_delta')

# ---------- (5) zero skip vs how the zeros are arranged: 33 random WS layers (RTL, address generator W = 8) ----------
import glob, re
ZL = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Part3_Alphas', 'alpha2', 'hardware', 'sim_zg_addr', 'logs_rtl')
def total(f):
    return int(re.findall(r'total (\d+)', open(f).read())[-1])
pts = []   # (fraction of zero values, % cycles saved by zero skip over pad skip, grouped?)
nominal = {'e0': 0.0, 'e50': 0.5, 'e90': 0.9, 'e100': 1.0, 'px70': 0.7}
for f2 in sorted(glob.glob(os.path.join(ZL, 'rand_h*_a2_w8.log'))):
    pat = re.search(r'_(e\d+|px70)_a2', f2)[1]
    saved = 100 * (1 - total(f2) / total(f2.replace('_a2_', '_a1_')))
    pts.append((nominal[pat], saved, pat == 'px70'))
fig, ax = plt.subplots(figsize=(3.45, 1.55))
rng = np.random.default_rng(0)
for grouped, col, lab in ((False, c1, 'zeros scattered over values'), (True, c2, 'zeros in whole 8-channel words')):
    xs = [x + rng.uniform(-0.015, 0.015) for x, _, g in pts if g == grouped]
    ys = [y for _, y, g in pts if g == grouped]
    ax.scatter(xs, ys, s=16, color=col, edgecolor='white', linewidth=0.6, label=lab, zorder=3)
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-4, 85)
ax.set_xticks([0, 0.5, 0.7, 0.9, 1.0]); ax.set_xticklabels(['0', '50', '70', '90', '100'])
ax.set_xlabel('zero values in the layer (%)', fontsize=FS, labelpad=1)
ax.set_ylabel('cycles saved (%)', fontsize=FS, labelpad=1)
ax.grid(True, axis='y', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=FS - 1, frameon=False, loc='upper left', handletextpad=0.2, borderaxespad=0.1)
style(ax)
save(fig, 'v2_zskip_sweep')
print('sweep points', len(pts))
print('ok')
