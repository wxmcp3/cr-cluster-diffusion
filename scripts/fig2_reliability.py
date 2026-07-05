"""Figure 2: reliability of model vs random across sizes.
Data: figures_final/fig2_reliability/data.csv (strict-OK %, ratios, collapse %).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, csv, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = {}
with open(os.path.join(ROOT, 'figures_final', 'fig2_reliability', 'data.csv')) as fh:
    for row in csv.reader(fh):
        row = [c for c in row if c != '']
        if row:
            d[row[0]] = [float(x) for x in row[1:]]
SIZES = [int(x) for x in d['size']]
MG, RG = d['model_good_pct'], d['random_good_pct']
RATIO = d['good_ratio']
MC, RC = d['model_collapse'], d['random_collapse']

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 12,
    'axes.labelsize': 14, 'axes.titlesize': 15, 'legend.fontsize': 11,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False})
C_M, C_R, C_NAVY, C_DKRED = '#2196F3', '#FF5722', '#1A237E', '#B71C1C'

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.3))
x = np.arange(4); w = 0.36
a1.bar(x - w/2, MG, w, color=C_M, edgecolor=C_NAVY, linewidth=1.6, label='Model')
a1.bar(x + w/2, RG, w, color=C_R, edgecolor=C_DKRED, linewidth=1.6, label='Random')
for xi, m, r, q in zip(x, MG, RG, RATIO):
    a1.text(xi - w/2, m + 1.5, f'{m:.0f}%', ha='center', fontsize=10, fontweight='bold')
    a1.text(xi + w/2, r + 1.5, f'{r:.0f}%', ha='center', fontsize=10)
    a1.text(xi, max(m, r) + 8, f'{q:.1f}\u00d7', ha='center', fontsize=12,
            fontweight='bold', color='#D32F2F')
a1.set_xticks(x); a1.set_xticklabels([f'N={s}' for s in SIZES])
a1.set_ylabel('Strict-OK Rate (%)', fontweight='bold')
a1.set_title('(a) Reliability vs Cluster Size', fontweight='bold')
a1.set_ylim(0, 118); a1.legend(loc='center right', framealpha=0.92)

a2.bar(x - w/2, MC, w, color=C_M, edgecolor=C_NAVY, linewidth=1.6, label='Model')
a2.bar(x + w/2, RC, w, color=C_R, edgecolor=C_DKRED, linewidth=1.6, label='Random')
for xi, m, r in zip(x, MC, RC):
    if m > 0:
        a2.text(xi - w/2, m + 1, f'{m:.0f}%', ha='center', fontsize=10, fontweight='bold')
    a2.text(xi + w/2, r + 1, f'{r:.0f}%', ha='center', fontsize=10)
a2.set_xticks(x); a2.set_xticklabels([f'N={s}' for s in SIZES])
a2.set_ylabel('Collapse Rate (%)', fontweight='bold')
a2.set_title('(b) Collapse Rate', fontweight='bold')
a2.set_ylim(0, 60); a2.legend(loc='upper left', framealpha=0.92)

plt.tight_layout(pad=1.5)
out = os.path.join(ROOT, 'output', 'fig2_reliability')
fig.savefig(out + '.png'); fig.savefig(out + '.pdf')
print('saved', out)
