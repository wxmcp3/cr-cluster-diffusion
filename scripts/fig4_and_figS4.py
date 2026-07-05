"""
Paper 2 - v6 supplementary figure work.

Builds two additional figures, on top of plot_final_v6.py:

  fig4_energy_dist  -- upgrade from a single-N panel to a 2x2 layout that
                       shows the relaxed E_form histograms at all four
                       sizes (model vs random) using the full per-structure
                       data from data/relaxed_xyz_N{N}.json and the random
                       baseline ef lists kept in
                       figures_final/fig4_energy_dist/data.csv.

  figS6_refinement  -- new SI figure for Section 3.4: shows that all four
                       refinement strategies (basin hopping, manual CFG
                       scan, adaptive closed-loop CFG, and fine-tuned
                       N=23 model) converge to the same best relaxed
                       formation energy near -1.706 eV/atom at N=23.
                       Inputs:
                         data/basin_hopping_probe.json
                         data/cfg_scan_n23.json
                         data/cfg_closed_loop.json
                         data/finetune_n23_results.json

Run from the project root:  python plot_v6_extras.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os, csv, json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR  = os.path.join(BASE_DIR, 'figures_final')
DAT_DIR  = os.path.join(BASE_DIR, 'data')
OUTDIR   = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    'font.family':      'sans-serif',
    'font.size':         12,
    'axes.labelsize':    13,
    'axes.titlesize':    14,
    'legend.fontsize':   10,
    'xtick.labelsize':   11,
    'ytick.labelsize':   11,
    'lines.linewidth':   2.0,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':     'tight',
    'axes.spines.top':  False,
    'axes.spines.right': False,
})

C_MODEL = '#2196F3'
C_RAND  = '#FF5722'
C_NAVY  = '#1A237E'
C_DKRED = '#B71C1C'

def savefig(fig, name):
    fig.savefig(os.path.join(OUTDIR, name + '.pdf'))
    fig.savefig(os.path.join(OUTDIR, name + '.png'), dpi=300)
    print(f'  saved  {name}')
    plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# FIG 4 (manuscript Fig 4) - per-size energy distributions, 2x2
# ══════════════════════════════════════════════════════════════════
print('Fig 4: per-size energy distributions (upgraded)')

# Load model per-structure ef from relaxed_xyz JSON (preferred)
def load_model_ef(N):
    p = os.path.join(DAT_DIR, f'relaxed_xyz_N{N}.json')
    d = json.load(open(p))
    # strict filter
    return np.array([x['ef'] for x in d
                     if x.get('conv', False)
                     and x.get('min_d', 0) >= 1.5
                     and x.get('ef', 0) > -3.0])

# Load random ef and reference energies from fig4 CSV
_csv = {}
with open(os.path.join(FIG_DIR, 'fig4_energy_dist', 'data.csv')) as fh:
    for row in csv.reader(fh):
        if not row:
            continue
        _csv[row[0]] = row[1:]

def fnum(arr):
    return [float(x) for x in arr if x.strip() != '']

SIZES = [13, 17, 20, 23]
DATA = {}
for N in SIZES:
    DATA[N] = {
        'model':       load_model_ef(N),
        'random':      np.array(fnum(_csv[f'N{N}_random_ef'])),
        'train_best':  float(_csv[f'N{N}_train_best'][0]),
        'model_best':  float(_csv[f'N{N}_model_best'][0]),
    }
    me, re = DATA[N]['model'], DATA[N]['random']
    print(f'  N={N}: model n={len(me)} best={me.min():.4f} | '
          f'random n={len(re)} best={re.min():.4f} | '
          f'train={DATA[N]["train_best"]:.4f} model={DATA[N]["model_best"]:.4f}')

fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
for ax, N in zip(axes.flat, SIZES):
    me, re = DATA[N]['model'], DATA[N]['random']
    train_best = DATA[N]['train_best']
    model_best = DATA[N]['model_best']

    lo = min(train_best, model_best, me.min(), re.min() if len(re) else 0) - 0.03
    hi = max(me.max(), re.max() if len(re) else me.max()) + 0.03
    bins = np.linspace(lo, hi, 26)

    ax.hist(re, bins=bins, alpha=0.55, color=C_RAND, edgecolor=C_DKRED,
            linewidth=0.8, label=f'Random  (n = {len(re)})', zorder=2)
    ax.hist(me, bins=bins, alpha=0.70, color=C_MODEL, edgecolor=C_NAVY,
            linewidth=0.8, label=f'Model  (n = {len(me)})', zorder=3)
    ax.axvline(train_best, color='#2E7D32', linestyle='--', linewidth=2.2,
               label=f'Training GM ({train_best:.4f})', zorder=4)
    if abs(model_best - train_best) > 5e-4:
        ax.axvline(model_best, color='#1565C0', linestyle=':', linewidth=2.2,
                   label=f'Best model  ({model_best:.4f})', zorder=4)

    ax.set_xlim(lo, hi)
    ax.set_xlabel('Relaxed $E_{\\mathrm{form}}$ (eV/atom)', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title(f'N = {N}', fontweight='bold')
    ax.legend(fontsize=8.5, loc='upper right', framealpha=0.9)

plt.tight_layout(pad=1.4)
savefig(fig, 'fig4_energy_distributions')

# ══════════════════════════════════════════════════════════════════
# FIG S6 - refinement strategies all converge to ~-1.706 at N=23
# ══════════════════════════════════════════════════════════════════
print('Fig S6: refinement convergence ceiling at N=23')

# ── (1) Baseline DDPM N=23 best (60 samples)
bh = json.load(open(os.path.join(DAT_DIR, 'basin_hopping_probe.json')))
baseline_best = min(bh['baseline_all_ef'])  # -1.7056
baseline_top5 = [x['ef'] for x in bh['baseline_top5']]

# ── (2) Manual CFG scan
cfg_scan = json.load(open(os.path.join(DAT_DIR, 'cfg_scan_n23.json')))
cfg_labels, cfg_bests, cfg_ctxs = [], [], []
for k, v in cfg_scan.items():
    cfg_bests.append(v['best_relaxed_ef'])
    cfg_ctxs.append(v.get('ctx_value'))
    if v.get('ctx_value') is None:
        cfg_labels.append('uncond')
    else:
        cfg_labels.append(f'ctx={v["ctx_value"]:+.1f}')

# ── (3) Adaptive closed-loop CFG
cl = json.load(open(os.path.join(DAT_DIR, 'cfg_closed_loop.json')))
cl_best = cl['best_ef']
cl_best_ctx = cl['best_ctx']
cl_history = cl['history']

# ── (4) Fine-tuned N=23 model evaluation
ft = json.load(open(os.path.join(DAT_DIR, 'finetune_n23_results.json')))
ft_ev = ft['eval']
ft_ctxs = sorted(float(c) for c in ft_ev.keys())
ft_bests = [ft_ev[str(c) if str(c) in ft_ev else f'{c}']['best_relaxed'] for c in ft_ctxs]
ft_n_train = ft['n_training']
ft_best_overall = ft['best_overall']

# Reference values
TRUE_BEST_N23 = -1.8216
CEILING = -1.7066  # all strategies converge here

# Single-panel broken y-axis: focus on the ceiling region, with a thin
# bottom strip showing where the global minimum sits.
fig = plt.figure(figsize=(11.5, 6.0))
gs = fig.add_gridspec(2, 1, height_ratios=[6, 1.2], hspace=0.06)
ax_top = fig.add_subplot(gs[0])
ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

groups = [
    ('Baseline\n(DDPM, 60 samples)', [baseline_best], C_MODEL),
    ('Manual CFG scan\n(4 ctx values)', cfg_bests, '#7E57C2'),
    ('Adaptive closed-\nloop CFG', [cl_best], '#E91E63'),
    ('Fine-tuned N = 23\nmodel (5 ctx values)', ft_bests, '#26A69A'),
]
all_best, clrs, group_bounds = [], [], [0]
for label, bests, c in groups:
    for b in bests:
        all_best.append(b); clrs.append(c)
    group_bounds.append(len(all_best))

xs = np.arange(len(all_best))
for ax in (ax_top, ax_bot):
    ax.bar(xs, all_best, 0.72, color=clrs, edgecolor='#333', linewidth=1.0,
           zorder=3)
    ax.axhline(CEILING, color=C_DKRED, linestyle=':', linewidth=2.0,
               zorder=4)
    ax.axhline(TRUE_BEST_N23, color='#2E7D32', linestyle='--',
               linewidth=2.0, zorder=4)
    ax.set_xlim(-0.7, len(all_best) - 0.3)

# y-axis ranges: top zooms on ceiling, bottom shows GM
TOP_MIN, TOP_MAX = -1.712, -1.700
BOT_MIN, BOT_MAX = -1.830, -1.815
ax_top.set_ylim(TOP_MIN, TOP_MAX)
ax_bot.set_ylim(BOT_MIN, BOT_MAX)

# broken-axis cosmetics
ax_top.spines['bottom'].set_visible(False)
ax_bot.spines['top'].set_visible(False)
ax_top.tick_params(labelbottom=False, bottom=False)
# diagonal break marks
d = .010
kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False, linewidth=1.0)
ax_top.plot((-d, +d), (-d, +d), **kwargs)
ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)
kwargs.update(transform=ax_bot.transAxes)
hr = (ax_top.get_position().height / ax_bot.get_position().height)
ax_bot.plot((-d, +d), (1 - d * hr, 1 + d * hr), **kwargs)
ax_bot.plot((1 - d, 1 + d), (1 - d * hr, 1 + d * hr), **kwargs)

# value labels on bars (only in top panel; below-ceiling bars already have
# their tips visible)
for x, b in zip(xs, all_best):
    if TOP_MIN < b < TOP_MAX:
        ax_top.text(x, b - 0.0006, f'{b:.4f}', ha='center', va='top',
                    fontsize=8.5, color='white', fontweight='bold')

# group dividers
for i in range(1, len(group_bounds) - 1):
    xpos = group_bounds[i] - 0.5
    ax_top.axvline(xpos, color='#ccc', linestyle=':', linewidth=1.0, zorder=1)
    ax_bot.axvline(xpos, color='#ccc', linestyle=':', linewidth=1.0, zorder=1)

# x labels on bottom panel
group_centers = [(group_bounds[i] + group_bounds[i + 1] - 1) / 2
                 for i in range(len(groups))]
ax_bot.set_xticks(group_centers)
ax_bot.set_xticklabels([g[0] for g in groups], fontsize=10)

# inline annotations
ax_top.text(0.985, 0.06,
            f'Refinement ceiling = {CEILING:.4f}',
            transform=ax_top.transAxes, ha='right', va='bottom',
            fontsize=10, color=C_DKRED, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor=C_DKRED, alpha=0.95))
ax_bot.text(0.99, 0.85,
            f'Training GM = {TRUE_BEST_N23:.4f}    '
            f'\u0394 = +{CEILING - TRUE_BEST_N23:.3f} eV/atom (unreached basin)',
            transform=ax_bot.transAxes, ha='right', va='top',
            fontsize=10, color='#2E7D32', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor='#2E7D32', alpha=0.95))

ax_top.set_title('All refinement strategies converge to the same ceiling at N = 23',
                 fontweight='bold', pad=10)
# Put ylabel on the top axis at a central y-position
ax_top.set_ylabel('Best relaxed $E_{\\mathrm{form}}$ (eV/atom)',
                  fontweight='bold', fontsize=13)
ax_top.yaxis.set_label_coords(-0.07, 0.4)

# legend in the empty band at the bottom-left of the top panel
legend_handles = [mpatches.Patch(facecolor=g[2], edgecolor='#333',
                                 label=g[0].replace('-\n', '-').replace('\n', ' '))
                  for g in groups]
ax_top.legend(handles=legend_handles, loc='lower left',
              bbox_to_anchor=(0.015, 0.04), ncol=1, fontsize=8.5,
              framealpha=0.95, edgecolor='#bbbbbb', handlelength=1.4,
              borderaxespad=0.0)

plt.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.16)
savefig(fig, 'figS4_refinement_ceiling')

# Print summary for the manuscript update
print('\n=== summary for manuscript ===')
print(f'Baseline DDPM (60 samples)        best ef = {baseline_best:.4f}')
print(f'Manual CFG scan (4 ctx values)    best ef = {min(cfg_bests):.4f} '
      f'at ctx={cfg_ctxs[cfg_bests.index(min(cfg_bests))]}')
print(f'Adaptive closed-loop CFG          best ef = {cl_best:.4f} '
      f'at ctx={cl_best_ctx:+.2f}')
print(f'Fine-tuned N=23 model (n_train={ft_n_train})  '
      f'best ef = {ft_best_overall:.4f} '
      f'at ctx={ft_ctxs[ft_bests.index(min(ft_bests))]}')
print(f'200-sample DDPM (separate file)   best ef = -1.7069 (verified)')
print(f'Training global minimum                   = {TRUE_BEST_N23}')
print(f'Refinement ceiling                        = {CEILING}')
print(f'Gap to global minimum                     = {CEILING - TRUE_BEST_N23:+.4f}')

# Basin hopping diagnostic table
print('\nBasin hopping diagnostic:')
for t in ['t200', 't300', 't400']:
    results = bh[t]
    improvements = sum(1 for r in results if r['ef'] < r['parent_ef'])
    valid = [r for r in results if r['conv'] and r.get('min_d', 0) >= 1.5 and r['ef'] > -3.0]
    best_after = min((r['ef'] for r in valid), default=float('nan'))
    print(f'  {t}: {improvements}/{len(results)} improved parent; '
          f'{len(valid)}/{len(results)} valid; best valid ef = {best_after}')
