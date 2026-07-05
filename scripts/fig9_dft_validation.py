"""Figure 9 (final): DFT consistency check, redesigned.

Two-panel layout:
  (a) Model minus training-GM E_form on MACE and DFT scales, side-by-side,
      with N=23 highlighted as the sign-flip case.
  (b) Mean reference-scale offset (DFT minus MACE E_form) versus cluster
      size, monotone decreasing trend.

Data: data/dft_batch_results.json (8 structures: train+model at N=13/17/20/23).
Output: output/fig9_dft_validation.{png,pdf}
        (the figure file name keeps the upstream convention; the manuscript
         refers to this as Figure 9.)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import json, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(BASE, 'data', 'dft_batch_results.json')))

SIZES = [13, 17, 20, 23]
data = {}
for r in d['results']:
    N = r['n_atoms']
    tag = r['label'].split('_')[1]
    data.setdefault(N, {})[tag] = {
        'dft': r['e_form_dft'],
        'mace': r['mace_e_form'],
        'delta': r['delta_dft_vs_mace'],
        'full_conv': r['converged'],
    }

plt.rcParams.update({
    'font.family':      'sans-serif',
    'font.size':         12,
    'axes.labelsize':    12,
    'axes.titlesize':    13,
    'legend.fontsize':   10,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':     'tight',
    'axes.spines.top':  False,
    'axes.spines.right': False,
})

C_MACE = '#42A5F5'   # blue
C_DFT  = '#E65100'   # orange-red
C_HL   = '#FCE4EC'   # very light pink for sign-flip highlight
C_HL_EDGE = '#D81B60'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8),
                                gridspec_kw={'width_ratios': [1.15, 1]})

# ── (a) Model minus training-GM E_form, MACE and DFT side by side ──
deltas_mace = np.array([data[N]['model']['mace'] - data[N]['train']['mace']
                        for N in SIZES])
deltas_dft  = np.array([data[N]['model']['dft']  - data[N]['train']['dft']
                        for N in SIZES])
x = np.arange(len(SIZES))
w = 0.35

# Highlight columns where signs disagree AND both deltas are non-trivial.
# A 0.006 eV/atom MACE difference sits within relaxation scatter, so a sign
# flip there is not physically meaningful and should not be flagged.
FLIP_THRESHOLD = 0.03  # eV/atom; both scales must exceed this in magnitude
for i, N in enumerate(SIZES):
    if (np.sign(deltas_mace[i]) != np.sign(deltas_dft[i])
            and abs(deltas_mace[i]) > FLIP_THRESHOLD
            and abs(deltas_dft[i]) > FLIP_THRESHOLD):
        ax1.axvspan(i - 0.48, i + 0.48, color=C_HL, alpha=0.85, zorder=0)

ax1.bar(x - w/2, deltas_mace, w, color=C_MACE, edgecolor='#1565C0',
        linewidth=1.2, label='MACE (atomic ref.)', zorder=3)
ax1.bar(x + w/2, deltas_dft, w, color=C_DFT, edgecolor='#BF360C',
        linewidth=1.2, label='DFT/PBE (bulk-Cr ref.)', zorder=3)
ax1.axhline(0, color='#333', linewidth=1.0, zorder=2)

# Bar value labels, placed so they never overlap a neighbour bar
for xi, v in zip(x - w/2, deltas_mace):
    ax1.text(xi, v + (0.013 if v >= 0 else -0.013), f'{v:+.3f}',
             ha='center', va='bottom' if v >= 0 else 'top',
             fontsize=9, fontweight='bold', color='#0D47A1')
for xi, v in zip(x + w/2, deltas_dft):
    ax1.text(xi, v + (0.013 if v >= 0 else -0.013), f'{v:+.3f}',
             ha='center', va='bottom' if v >= 0 else 'top',
             fontsize=9, fontweight='bold', color='#BF360C')

# Annotate the disagree column explicitly (same threshold as the band)
for i, N in enumerate(SIZES):
    if (np.sign(deltas_mace[i]) != np.sign(deltas_dft[i])
            and abs(deltas_mace[i]) > FLIP_THRESHOLD
            and abs(deltas_dft[i]) > FLIP_THRESHOLD):
        ax1.text(i, 0.36, 'sign\nflip',
                 ha='center', va='top', fontsize=9,
                 color=C_HL_EDGE, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                           edgecolor=C_HL_EDGE, linewidth=1.0, alpha=0.95))

ax1.set_xticks(x)
ax1.set_xticklabels([f'N = {N}' for N in SIZES], fontsize=11)
ax1.set_ylabel('Model minus training-GM $E_{\\mathrm{form}}$ (eV/atom)',
               fontweight='bold')
ax1.set_title('(a) Relative energy: best model versus training GM',
              fontweight='bold')
ax1.set_ylim(-0.36, 0.42)
ax1.legend(loc='lower left', bbox_to_anchor=(0.01, 0.01),
           fontsize=10, framealpha=0.95, ncol=1)

# ── (b) Mean DFT-MACE offset by size ──
mean_offsets = np.array([
    (data[N]['train']['delta'] + data[N]['model']['delta']) / 2
    for N in SIZES])
tr_offsets = np.array([data[N]['train']['delta'] for N in SIZES])
mo_offsets = np.array([data[N]['model']['delta'] for N in SIZES])

# Connecting vertical lines + per-structure markers
for xi, t, m in zip(SIZES, tr_offsets, mo_offsets):
    ax2.plot([xi, xi], [t, m], color='#cccccc', linewidth=1.5, zorder=1)
ax2.scatter(SIZES, tr_offsets, s=85, marker='o', c='#FFA726',
            edgecolors='#E65100', linewidths=1.4, zorder=3,
            label='Training GM')
ax2.scatter(SIZES, mo_offsets, s=85, marker='s', c='#42A5F5',
            edgecolors='#1565C0', linewidths=1.4, zorder=3,
            label='Best model')
ax2.plot(SIZES, mean_offsets, '-', color='#37474F', linewidth=2.4,
         zorder=2, label='Mean')
ax2.scatter(SIZES, mean_offsets, s=140, marker='D', c='#37474F',
            edgecolors='white', linewidths=1.5, zorder=4)

for xi, y_, t_, m_ in zip(SIZES, mean_offsets, tr_offsets, mo_offsets):
    # Place the label on whichever side of the mean diamond is clear of the
    # train (circle) and model (square) markers, which cluster near the mean.
    top_marker = max(t_, m_)
    bot_marker = min(t_, m_)
    gap_above = top_marker - y_   # how close the higher marker sits above mean
    if gap_above > 0.05:
        # a marker sits just above the mean -> drop the label below
        ax2.text(xi, bot_marker - 0.13, f'{y_:.2f}', ha='center', va='top',
                 fontsize=10, fontweight='bold', color='#37474F')
    else:
        ax2.text(xi, top_marker + 0.13, f'{y_:.2f}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#37474F')

ax2.set_xticks(SIZES)
ax2.set_xlabel('Cluster size N', fontweight='bold')
ax2.set_ylabel('DFT minus MACE $E_{\\mathrm{form}}$ (eV/atom)',
               fontweight='bold')
ax2.set_title('(b) Reference-scale offset by size', fontweight='bold')
ax2.set_ylim(3.2, 6.3)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
ax2.legend(loc='upper right', fontsize=9.5, framealpha=0.95)

plt.tight_layout(pad=1.5)

outdir = os.path.join(BASE, 'output')
os.makedirs(outdir, exist_ok=True)
for ext in ('png', 'pdf'):
    p = os.path.join(outdir, f'fig9_dft_validation.{ext}')
    fig.savefig(p, dpi=300)
    print('saved', p)
plt.close(fig)
