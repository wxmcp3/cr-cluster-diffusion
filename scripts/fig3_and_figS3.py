"""Regenerate two figures from audited data, matching the embedded-image
aspect ratios in the user's documents so the PNG bytes can be swapped in
place.

fig3_bfgs   -> main-text Figure 3, 1x3 (distribution / convergence / scaling)
               4446 x 1200 px (aspect 3.705, matches embedded 1430x386)
figS3_fixed -> SI Figure S3, 1x2, with audited training-GM relaxed values
               3552 x 1536 px (aspect 2.3125, matches embedded 3552x1536)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json, csv, ast, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 12,
    'axes.labelsize': 13, 'axes.titlesize': 14,
    'legend.fontsize': 10, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'savefig.bbox': None,  # fixed canvas: keep exact pixel dims
    'axes.spines.top': False, 'axes.spines.right': False,
})

C_MODEL, C_RAND = '#2196F3', '#FF5722'
C_NAVY, C_DKRED = '#1A237E', '#B71C1C'

SIZES = [13, 17, 20, 23]
# Table 1 summary values (audited; model column = converged-only statistics)
M_MEAN = [75, 82, 101, 121];  M_STD = [36, 21, 33, 31]
R_MEAN = [140, 146, 169, 167]; R_STD = [34, 33, 20, 19]
SAVE   = [47, 44, 40, 28]
CONV_M = [100, 85, 100, 100]; CONV_R = [58, 25, 15, 15]

# ── panel (a) raw step lists ──
ddim = json.load(open(f'{BASE}/data/relaxed_xyz_N13_DDIM.json'))
m_steps = np.array([x['steps'] for x in ddim if x.get('conv')], float)
rows = list(csv.reader(open(f'{BASE}/supplementary/figures/fig3_bfgs_source/data.csv')))
r_steps = None
for r in rows:
    if r[0] == 'a' and 'random' in r[1].lower():
        r_steps = np.array(ast.literal_eval(r[2]), float)
if r_steps is None:
    for r in rows:
        if r[0] == 'a':
            print('panel a row:', r[1], str(r[2])[:60])
    raise SystemExit('random list not found')
print(f'model steps: n={len(m_steps)} mean={m_steps.mean():.1f}; '
      f'random: n={len(r_steps)} mean={r_steps.mean():.1f}')

# ════════════════ Figure 3 (main text) ════════════════
fig, axes = plt.subplots(1, 3, figsize=(14.82, 4.00), dpi=300)
plt.subplots_adjust(left=0.05, right=0.985, top=0.88, bottom=0.16, wspace=0.27)

ax = axes[0]
bins = np.arange(0, 210, 10)
ax.hist(m_steps, bins=bins, alpha=0.72, color=C_MODEL, edgecolor=C_NAVY,
        linewidth=0.9, label=f'Model  (n = {len(m_steps)})', zorder=3)
ax.hist(r_steps, bins=bins, alpha=0.62, color=C_RAND, edgecolor=C_DKRED,
        linewidth=0.9, label=f'Random (n = {len(r_steps)})', zorder=2)
ax.axvline(M_MEAN[0], color=C_NAVY, linestyle='--', linewidth=2.0, zorder=4)
ax.axvline(R_MEAN[0], color=C_DKRED, linestyle='--', linewidth=2.0, zorder=4)
ax.text(M_MEAN[0] - 4, ax.get_ylim()[1] * 0.0 + 5.6, f'Mean = {M_MEAN[0]}',
        ha='right', fontsize=10, color=C_NAVY, fontweight='bold')
ax.text(R_MEAN[0] + 4, 6.6, f'Mean = {R_MEAN[0]}',
        ha='left', fontsize=10, color=C_DKRED, fontweight='bold')
ax.set_xlabel('BFGS Steps', fontweight='bold')
ax.set_ylabel('Count', fontweight='bold')
ax.set_title('(a) Steps Distribution  (N = 13)', fontweight='bold')
ax.legend(loc='upper right', framealpha=0.92)
ax.set_xlim(0, 205)

ax = axes[1]
x = np.arange(4); w = 0.36
ax.bar(x - w/2, CONV_M, w, color=C_MODEL, edgecolor=C_NAVY, linewidth=1.1,
       label='Model', zorder=3)
ax.bar(x + w/2, CONV_R, w, color=C_RAND, edgecolor=C_DKRED, linewidth=1.1,
       label='Random', zorder=3)
for xi, v in zip(x - w/2, CONV_M):
    ax.text(xi, v + 1.5, f'{v}%', ha='center', fontsize=9.5,
            fontweight='bold', color=C_NAVY)
for xi, v in zip(x + w/2, CONV_R):
    ax.text(xi, v + 1.5, f'{v}%', ha='center', fontsize=9.5,
            fontweight='bold', color=C_DKRED)
ax.set_xticks(x); ax.set_xticklabels([f'N = {n}' for n in SIZES])
ax.set_ylabel('BFGS Convergence Rate (%)', fontweight='bold')
ax.set_title('(b) Convergence Rate by Size', fontweight='bold')
ax.set_ylim(0, 130)
ax.legend(loc='upper center', ncol=2, framealpha=0.92,
          bbox_to_anchor=(0.5, 1.02))

ax = axes[2]
ax.errorbar(SIZES, M_MEAN, yerr=M_STD, fmt='o-', color=C_MODEL,
            markeredgecolor=C_NAVY, linewidth=2.0, markersize=8,
            capsize=4, label='Model', zorder=3)
ax.errorbar(SIZES, R_MEAN, yerr=R_STD, fmt='s-', color=C_RAND,
            markeredgecolor=C_DKRED, linewidth=2.0, markersize=8,
            capsize=4, label='Random', zorder=3)
ax.fill_between(SIZES, M_MEAN, R_MEAN, alpha=0.16, color='#4CAF50',
                label='Step savings', zorder=1)
for xi, m_, r_, s_ in zip(SIZES, M_MEAN, R_MEAN, SAVE):
    ax.text(xi, (m_ + r_) / 2, f'\u2212{s_}%', ha='center', va='center',
            fontsize=9.5, fontweight='bold', color='#2E7D32')
ax.set_xticks(SIZES)
ax.set_xlabel('Cluster Size N', fontweight='bold')
ax.set_ylabel('BFGS Steps to Convergence', fontweight='bold')
ax.set_title('(c) Steps Scaling with Size', fontweight='bold')
ax.text(0.97, 0.04, 'Error bars: \u00b11\u03c3', transform=ax.transAxes,
        ha='right', fontsize=8.5, color='#777')
ax.legend(loc='upper left', framealpha=0.92, fontsize=9)

out = os.path.join(BASE, 'output', 'fig3_bfgs_efficiency')
fig.savefig(out + '.png', dpi=300)
fig.savefig(out + '.pdf')
plt.close(fig)
from PIL import Image
print('fig3:', Image.open(out + '.png').size)

# ════════════════ Figure S3 (SI, corrected) ════════════════
# audited values
GM = {13: -1.7968, 17: -1.8372, 20: -1.6710, 23: -1.8216}
gen_rlx = {}
for N in SIZES:
    d = json.load(open(f'{BASE}/data/relaxed_xyz_N{N}.json'))
    g = np.array([x['ef'] for x in d if x.get('class') == 'good'])
    gen_rlx[N] = g.mean()
GEN_SP   = {13: -0.56, 17: -0.58, 20: -0.81, 23: -1.03}   # team estimates
TRAIN_SP = {13: -0.60, 17: -0.81, 20: -1.04, 23: -1.21}   # team estimates

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.8, 6.4), dpi=240,
                              gridspec_kw={'width_ratios': [1, 1.25]})
plt.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.13, wspace=0.22)

# (a) N=13 before/after, generated mean vs training GM
labels = ['Gen\nPre-relax', 'Gen\nPost-relax', 'Train GM\nPre-relax', 'Train GM\nPost-relax']
vals = [-0.58, gen_rlx[13], -0.60, GM[13]]
cols = ['#BBDEFB', '#1E88E5', '#FFE0B2', '#E65100']
bars = a1.bar(np.arange(4), vals, 0.62, color=cols,
              edgecolor=['#1565C0', '#0D47A1', '#E65100', '#BF360C'],
              linewidth=1.2, zorder=3)
for xi, v in enumerate(vals):
    a1.text(xi, v - 0.045, f'{v:.2f}', ha='center', va='top', fontsize=10,
            fontweight='bold',
            color='#0D47A1' if xi < 2 else '#BF360C', zorder=4)
for x0, x1, c, cdark in [(0, 1, '#1E88E5', '#0D47A1'), (2, 3, '#E65100', '#BF360C')]:
    xg = (x0 + x1) / 2.0                   # empty gap between the pre/post pair
    y_pre, y_post = vals[x0], vals[x1]      # single-point (shallow) -> relaxed (deep)
    # thin extension lines from each bar edge in to the dimension line
    a1.plot([x0 + 0.31, xg], [y_pre, y_pre],   color=c, lw=1.0,
            ls=(0, (4, 2)), zorder=2)
    a1.plot([xg, x1 - 0.31], [y_post, y_post], color=c, lw=1.0,
            ls=(0, (4, 2)), zorder=2)
    # vertical double-headed dimension arrow sitting in the gap (clears the bars)
    a1.annotate('', xy=(xg, y_post), xytext=(xg, y_pre),
                arrowprops=dict(arrowstyle='<->', lw=1.8, color=c,
                                shrinkA=0, shrinkB=0), zorder=5)
    # horizontal label in a white box, shifted left off the arrow into open space
    a1.text(xg - 0.30, (y_pre + y_post) / 2.0, f'$\\Delta$ = {y_post - y_pre:+.2f}',
            ha='center', va='center', fontsize=10, fontweight='bold',
            color=cdark, zorder=6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor=c, linewidth=1.3, alpha=0.97))
a1.axhline(0, color='#444', linewidth=0.9)
a1.set_xticks(np.arange(4)); a1.set_xticklabels(labels, fontsize=10)
a1.set_ylabel('E$_{\\mathrm{form}}$ (eV/atom)', fontweight='bold')
a1.set_title('(a) Relaxation Energy Shift (N = 13)', fontweight='bold')
a1.set_ylim(-2.0, 0.12)

# (b) per-size SP/relaxed, model mean vs training GM
x = np.arange(4); w = 0.2
a2.bar(x - 1.5 * w, [GEN_SP[N] for N in SIZES], w, color='#BBDEFB',
       edgecolor='#1565C0', linewidth=1.0, label='Gen SP (est.)', zorder=3)
a2.bar(x - 0.5 * w, [gen_rlx[N] for N in SIZES], w, color='#1E88E5',
       edgecolor='#0D47A1', linewidth=1.0, label='Gen relaxed (mean)', zorder=3)
a2.bar(x + 0.5 * w, [TRAIN_SP[N] for N in SIZES], w, color='#FFE0B2',
       edgecolor='#E65100', linewidth=1.0, label='Train GM SP (est.)', zorder=3)
a2.bar(x + 1.5 * w, [GM[N] for N in SIZES], w, color='#E65100',
       edgecolor='#BF360C', linewidth=1.0, label='Train GM relaxed', zorder=3)
for xi, N in zip(x, SIZES):
    a2.text(xi + 1.5 * w, GM[N] - 0.04, f'{GM[N]:.3f}', ha='center', va='top',
            fontsize=8, fontweight='bold', color='#BF360C')
a2.axhline(0, color='#444', linewidth=0.9)
a2.set_xticks(x); a2.set_xticklabels([f'N = {N}' for N in SIZES])
a2.set_ylabel('E$_{\\mathrm{form}}$ (eV/atom)', fontweight='bold')
a2.set_title('(b) Pre/Post-Relax Across Sizes', fontweight='bold')
a2.set_ylim(-2.05, 0.34)
a2.legend(loc='upper center', fontsize=8.5, framealpha=0.95, ncol=4,
          bbox_to_anchor=(0.5, 1.0), columnspacing=1.1, handlelength=1.4)

out2 = os.path.join(BASE, 'output', 'figS3_relaxation_shift')
fig.savefig(out2 + '.png', dpi=240)
fig.savefig(out2 + '.pdf')
plt.close(fig)
print('figS3:', Image.open(out2 + '.png').size)
print('gen relaxed means:', {N: round(gen_rlx[N], 4) for N in SIZES})
