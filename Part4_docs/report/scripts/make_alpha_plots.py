"""+alpha figure: (a) attention-core cycles per head vs sequence length N (model lines; RTL measurements as open markers);
(b) one ViT block, cycles split into GEMMs and attention, softmax vs linear attention.
Run from report/ (env ml):  python scripts/make_alpha_plots.py  -> figs/alpha_attn_scaling.pdf, figs/alpha_attn_block.pdf"""
import math, os, sys
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType (embedded), not Type 3: NeurIPS font rule
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Part3_Alphas', 'alpha1', 'software', 'scripts'))
from dataflow_model import ws, os_, lin_head, smx_head

FIGS = os.path.join(os.path.dirname(__file__), '..', 'figs')
c1, c2, cg, ink = '#2a78d6', '#eb6834', '#b9b9b9', '#555'


W, H, FS = 1.71, 1.55, 7.5     # true print size in the IEEE column (0.49 columnwidth), 7 pt text


def style(ax):
    ax.tick_params(labelsize=FS - 0.5, colors=ink)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


# (a) per head vs N
Ns = [64, 128, 256, 512, 1024, 2048, 4096]
lin = [lin_head(N) for N in Ns]
smx = [smx_head(N) for N in Ns]
fig, ax = plt.subplots(figsize=(W, H))
ax.plot(Ns, smx, color=c2, lw=1.5, marker='o', ms=2.5)
ax.plot(Ns, lin, color=c1, lw=1.5, marker='o', ms=2.5)
# RTL measurements (Part3_Alphas/alpha1/hardware/sim/gemm_logs/summary.md): linear head (circle); softmax's QK^T + PV only (squares, lower bound)
ax.plot([64], [364], 'o', ms=7, mfc='none', mec=ink, mew=1.2)
ax.plot([64, 256], [1720, 19168], 's', ms=6, mfc='none', mec=ink, mew=1.2)
ax.set_ylim(100, 3e7)
ax.text(90, 1.2e7, 'softmax', color=c2, fontsize=FS, ha='left', va='top')
ax.text(4096, 1.6e3, 'linear', color=c1, fontsize=FS, ha='right', va='top')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xlabel('tokens N', fontsize=FS, labelpad=1); ax.set_ylabel('cycles per head', fontsize=FS, labelpad=1)
style(ax)
ax.grid(True, which='major', color='#e5e5e5', lw=0.6)
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(FIGS, 'alpha_attn_scaling.pdf'))
fig.savefig(os.path.join(FIGS, 'alpha_attn_scaling.png'), dpi=150)

# (b) one ViT block: GEMM vs attention cycles, normalized to the linear-attention block at each N
Nb = [64, 256, 1024]
fig, ax = plt.subplots(figsize=(W, H))
labels, y = [], 0
for N in Nb:
    h = math.isqrt(N)
    g = sum(min(ws(ci, co, h, 1)[0], os_(ci, co, h, 1)[0])
            for ci, co in ((128, 184), (56, 128), (128, 256), (256, 128)))
    L, S = g + 8 * lin_head(N), g + 8 * smx_head(N)
    for tot, att, col, name in ((L, 8 * lin_head(N), c1, 'linear'), (S, 8 * smx_head(N), c2, 'softmax')):
        ax.barh(y, g / L, color=cg, height=0.7)
        ax.barh(y, att / L, left=g / L, color=col, height=0.7)
        lab = f'{tot / L:.2f}×' if name == 'softmax' else '1.00'
        ax.text(tot / L + 0.08, y, lab, va='center', fontsize=FS - 0.5, color=ink,
                fontweight='bold' if name == 'softmax' else None)
        labels.append((y, f'{N} {"lin." if name == "linear" else "soft."}'))
        y += 0.8
    y += 0.5
# measured lower bounds (RTL): matrix products measured, softmax counted as QK^T + PV only (gemm_logs/summary.md)
meas = {64: 1.09, 256: 1.31}
for (yy, t) in labels:
    N, kind = int(t.split()[0]), t.split()[1]
    if kind == 'soft.' and N in meas:
        ax.plot([meas[N]] * 2, [yy - 0.42, yy + 0.42], color='black', lw=1.3)
ax.set_yticks([p for p, _ in labels]); ax.set_yticklabels([t for _, t in labels], fontsize=FS - 0.5)
ax.invert_yaxis()
ax.set_xlim(0, 6.2)
ax.set_xticks([0, 2, 4, 6])
ax.set_xlabel('block cycles (lin. = 1)', fontsize=FS, labelpad=1)
style(ax)
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(FIGS, 'alpha_attn_block.pdf'))
fig.savefig(os.path.join(FIGS, 'alpha_attn_block.png'), dpi=150)
