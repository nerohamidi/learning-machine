"""+alpha figure: (a) attention-core cycles per head vs sequence length N (measured point at N = 64, model elsewhere);
(b) one ViT block, cycles split into GEMMs and attention, softmax vs linear attention.
Run from report/ (env ml):  python scripts/make_alpha_plots.py  -> figs/alpha_attn_scaling.pdf, figs/alpha_attn_block.pdf"""
import math, os, sys
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType (embedded), not Type 3: NeurIPS font rule
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'Part3_Alphas', 'alpha1', 'software', 'scripts'))
from dataflow_model import ws, os_, lin_head, smx_head

FIGS = os.path.join(os.path.dirname(__file__), '..', 'figs')
c1, c2, cg, ink = '#2a78d6', '#eb6834', '#b9b9b9', '#555'


def style(ax):
    ax.tick_params(labelsize=6, colors=ink)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)


# (a) per head vs N
Ns = [64, 128, 256, 512, 1024, 2048, 4096]
lin = [lin_head(N) for N in Ns]
smx = [smx_head(N) for N in Ns]
fig, ax = plt.subplots(figsize=(1.85, 1.4))  # printed at ~1.85 in (half of a 0.67-linewidth minipage): true size
ax.plot(Ns, smx, color=c2, lw=1.6, marker='o', ms=3, label='softmax (model)')
ax.plot(Ns, lin, color=c1, lw=1.6, marker='o', ms=3, label='linear (ours)')
ax.plot([64], [364], 'o', ms=9, mfc='none', mec=ink, mew=1.5)
ax.annotate('RTL: 364', (64, 364), xytext=(100, 150), fontsize=6, color=ink)
ax.set_ylim(bottom=120)
ax.text(4096, lin[-1] * 1.3, "linear (ours)\nO(N)", color=c1, fontsize=6, ha="right", va="bottom")
ax.text(80, smx[-3] * 2, "softmax\n(model), O(N²)", color=c2, fontsize=6.5, ha='left')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xlabel('tokens N', fontsize=7); ax.set_ylabel('cycles per head', fontsize=7)
style(ax)
ax.grid(True, which='major', color='#e5e5e5', lw=0.6)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'alpha_attn_scaling.pdf'))
fig.savefig(os.path.join(FIGS, 'alpha_attn_scaling.png'), dpi=150)

# (b) one ViT block: GEMM vs attention cycles, normalized to the linear-attention block at each N
Nb = [64, 256, 1024]
fig, ax = plt.subplots(figsize=(1.85, 1.4))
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
        ax.text(tot / L + 0.08, y, lab, va='center', fontsize=6, color=ink, fontweight='bold' if name == 'softmax' else None)
        labels.append((y, f'{N} {"lin" if name == "linear" else "smx"}'))
        y += 0.8
    y += 0.5
ax.set_yticks([p for p, _ in labels]); ax.set_yticklabels([t for _, t in labels], fontsize=6)
ax.invert_yaxis()
ax.set_xlim(0, 5.2)
ax.set_xlabel('block cycles (linear = 1)', fontsize=7)
style(ax)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'alpha_attn_block.pdf'))
fig.savefig(os.path.join(FIGS, 'alpha_attn_block.png'), dpi=150)
