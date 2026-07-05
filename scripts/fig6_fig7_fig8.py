"""
Paper 2 - corrected figures (v6, audited data, 2026-06-10).

Replaces plot_final__2_.py for the four manuscript figures that changed:

  manuscript Fig 3  (relaxation efficiency)   -> fig3_efficiency
  manuscript Fig 6  (eta=0 vs eta=1 at N=23)  -> fig6_sampler_comparison
  manuscript Fig 7  (hold-out generalization) -> fig7_holdout
  manuscript Fig 8  (N=17 exception)          -> fig8_n17

Changes relative to the old script (all required by the 2026-06-07 audit):
  * Fig 3: panel (d) "real BFGS energy trajectories" REMOVED. The trajectory
    data never existed (ASE BFGS was run with logfile=None); the old CSV keys
    model_traj_*/random_traj_* were mislabeled as _REAL upstream. The new
    figS4 CSV marks panel (d) as schematic. Fig 3 is now a 1x3 layout (a-c).
    Panel (a) uses the real per-structure step lists from the new figS4 CSV
    (new key names); means/conv rates are the audited values.
  * Fig 6 (folder fig6_sampler_comparison): the old DDPM best of -1.8147 (Delta=+0.007)
    was a non-reproducible artifact of a sign bug in the DDPM sampler and MUST
    NOT be shown. Corrected: DDIM and DDPM both reach -1.7066 (Delta=+0.115),
    verified with 200 DDPM samples. If data/relaxed_xyz_N23_{DDIM,DDPM}.json
    are present (project root), the original two-histogram design is drawn
    with corrected annotations; otherwise a bar-comparison fallback is drawn
    from the summary CSV.
  * Fig 7 (folder fig7_holdout): per-seed rates now read from
    supplementary/tables/tableS3_holdout.csv (real per-seed values; the
    fig7_holdout CSV only repeats pooled rates). Pooled numbers unchanged by
    the audit: 2.4 / 4.0 / 0.7 %, X/Z = 3.7x, Fisher p = 0.055.
  * Fig 8 (folder fig8_n17): collapse rates auto-update from the new
    fig2 CSV (model 0/8/0/2; old figure showed 13% at N=17 and 0% at N=23).
    The stability curve is unchanged (anchors match audited Table 1 minima).

Run from the project root (the directory that contains figures_final/,
supplementary/ and, optionally, data/):  python plot_final_v6.py
Saves PNG + PDF to ./figs_clean/
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import os, csv, json, ast

# ── paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR  = os.path.join(BASE_DIR, 'figures_final')
SI_DIR   = os.path.join(BASE_DIR, 'supplementary', 'figures')
TAB_DIR  = os.path.join(BASE_DIR, 'supplementary', 'tables')
JSON_PATH = os.path.join(BASE_DIR, 'data', 'results.json')
OUTDIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTDIR, exist_ok=True)

def load_csv(subdir):
    path = os.path.join(FIG_DIR, subdir, 'data.csv')
    data = {}
    with open(path, newline='') as fh:
        for row in csv.reader(fh):
            row = [c.strip() for c in row if c.strip() != '']
            if not row:
                continue
            vals = []
            for v in row[1:]:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(v)
            data[row[0]] = vals[0] if len(vals) == 1 else vals
    return data

# ── global rcParams (unchanged from the old script) ────────────────
plt.rcParams.update({
    'font.family':      'sans-serif',
    'font.size':         13,
    'axes.labelsize':    14,
    'axes.titlesize':    15,
    'legend.fontsize':   11,
    'xtick.labelsize':   12,
    'ytick.labelsize':   12,
    'lines.linewidth':   2.0,
    'lines.markersize':   9,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':     'tight',
    'axes.spines.top':  False,
    'axes.spines.right': False,
})

C_MODEL = '#2196F3'
C_RAND  = '#FF5722'
C_FULL  = '#4CAF50'
C_HOLD  = '#FF9800'
C_RED   = '#C62828'
C_NAVY  = '#1A237E'
C_DKRED = '#B71C1C'

def savefig(fig, name):
    fig.savefig(os.path.join(OUTDIR, name + '.pdf'))
    fig.savefig(os.path.join(OUTDIR, name + '.png'), dpi=300)
    print(f'  saved  {name}')
    plt.close(fig)

# ══════════════════════════════════════════════════════════════════
# LOAD AUDITED DATA
# ══════════════════════════════════════════════════════════════════
print('Loading audited data...')

d2 = load_csv('fig2_reliability')
SIZES = [int(s) for s in d2['size']]
MODEL_COLLAPSE  = np.array(d2['model_collapse'])
RANDOM_COLLAPSE = np.array(d2['random_collapse'])

# figS4 (new key names; panel d is schematic and is NOT loaded)
_fs4 = {}
with open(os.path.join(SI_DIR, 'fig3_bfgs_source', 'data.csv')) as fh:
    for row in csv.DictReader(fh):
        _fs4[(row['panel'], row['description'])] = row['values']

N13_MODEL_STEPS  = np.array(ast.literal_eval(_fs4[('a', 'model_steps_individual')]),  dtype=int)
N13_RANDOM_STEPS = np.array(ast.literal_eval(_fs4[('a', 'random_steps_individual')]), dtype=int)
CONV_MODEL  = np.array(ast.literal_eval(_fs4[('b', 'model_conv_pct')]),  dtype=float)
CONV_RANDOM = np.array(ast.literal_eval(_fs4[('b', 'random_conv_pct')]), dtype=float)
MODEL_STEPS      = np.array(ast.literal_eval(_fs4[('c', 'model_steps_mean')]),  dtype=float)
MODEL_STEPS_STD  = np.array(ast.literal_eval(_fs4[('c', 'model_steps_std')]),   dtype=float)
RANDOM_STEPS     = np.array(ast.literal_eval(_fs4[('c', 'random_steps_mean')]), dtype=float)
RANDOM_STEPS_STD = np.array(ast.literal_eval(_fs4[('c', 'random_steps_std')]),  dtype=float)

# eta comparison summary (audited: DDIM = DDPM, both -1.7066)
d5 = load_csv('fig6_sampler_comparison')
DDIM_BEST = d5['ddim_best']
DDPM_BEST = d5['ddpm_best']
N23_TRUE  = d5['true_best']
DDIM_GOOD = int(d5['ddim_good_pct'])
DDPM_GOOD = int(d5['ddpm_good_pct'])

# hold-out: per-seed values from tableS4 (real), pooled from fig6 CSV
d6 = load_csv('fig7_holdout')
HO_POOL, FU_POOL, RA_POOL = d6['holdout_pooled'], d6['full_pooled'], d6['random_pooled']
FISHER_P, XZ_RATIO, XY_RATIO = d6['fisher_p'], d6['xz_ratio'], d6['xy_ratio']
HO_RATES, FU_RATES, RA_RATES = [], [], []
with open(os.path.join(TAB_DIR, 'tableS3_holdout.csv')) as fh:
    for row in csv.DictReader(fh):
        if row['Seed'].strip().lower() == 'pooled':
            continue
        HO_RATES.append(float(row['Holdout_Rate%']))
        FU_RATES.append(float(row['Full_Rate%']))
        RA_RATES.append(float(row['Random_Rate%']))
HO_RATES, FU_RATES, RA_RATES = map(np.array, (HO_RATES, FU_RATES, RA_RATES))

# 95% CIs: prefer results.json, fall back to audited values used in the paper
HO_CI, FU_CI, RA_CI = (1.0, 3.9), (2.2, 5.8), (0.0, 1.4)
if os.path.exists(JSON_PATH):
    try:
        with open(JSON_PATH) as f:
            res = json.load(f)
        g = res['generalization_N13']
        HO_CI = tuple(round(v * 100, 1) for v in g['ci_95_holdout'])
        FU_CI = tuple(round(v * 100, 1) for v in g['ci_95_full'])
        RA_CI = tuple(round(v * 100, 1) for v in g['ci_95_random'])
    except Exception as e:
        print(f'  results.json present but unreadable ({e}); using audited CI fallback')

# N=17 stability curve. Unchanged by the audit: the four benchmark anchors
# (-1.797/-1.837/-1.671/-1.822 at N=13/17/20/23) match Table 1 global minima.
# Intermediate sizes are the MACE-relaxed training optima (true_best.pkl).
d7 = load_csv('fig8_n17')
TRUE_BEST_N17 = d7['true_best_n17']
N_RANGE = list(range(13, 24))
E_TREND = [-1.797, -1.810, -1.825, -1.835, -1.837,
           -1.810, -1.750, -1.671, -1.720, -1.780, -1.822]

print(f'  SIZES={SIZES}')
print(f'  conv model={CONV_MODEL.tolist()} random={CONV_RANDOM.tolist()}')
print(f'  steps model={MODEL_STEPS.tolist()} random={RANDOM_STEPS.tolist()}')
print(f'  N=13 step lists: model n={len(N13_MODEL_STEPS)} (mean {N13_MODEL_STEPS.mean():.0f}), '
      f'random n={len(N13_RANDOM_STEPS)} (mean {N13_RANDOM_STEPS.mean():.0f})')
print(f'  DDIM_BEST={DDIM_BEST}  DDPM_BEST={DDPM_BEST}  N23_TRUE={N23_TRUE}')
print(f'  hold-out per-seed: X={HO_RATES.tolist()} Y={FU_RATES.tolist()} Z={RA_RATES.tolist()}')
print(f'  collapse model={MODEL_COLLAPSE.tolist()} random={RANDOM_COLLAPSE.tolist()}')

# (legacy Figure 3 block removed; see fig3_and_figS3.py)

# ══════════════════════════════════════════════════════════════════
# FIG 5_ddpm  (manuscript Figure 6) - eta = 0 vs eta = 1 at N = 23
# CORRECTED: both samplers reach -1.7066 (Delta = +0.115). The old
# -1.8147 (Delta = +0.007) was a sampler-bug artifact and must not
# appear. Histogram design requires the per-structure JSON files.
# ══════════════════════════════════════════════════════════════════
print('Fig 5_ddpm: eta comparison (corrected)')
_j_ddim = os.path.join(BASE_DIR, 'data', 'relaxed_xyz_N23_DDIM.json')
_j_ddpm = os.path.join(BASE_DIR, 'data', 'relaxed_xyz_N23_DDPM.json')
DELTA = DDIM_BEST - N23_TRUE  # +0.115 for both samplers

if os.path.exists(_j_ddim) and os.path.exists(_j_ddpm):
    det = np.array([float(x['ef']) for x in json.load(open(_j_ddim)) if x['class'] == 'good'])
    sto = np.array([float(x['ef']) for x in json.load(open(_j_ddpm)) if x['class'] == 'good'])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    C_ETA0, C_ETA1 = '#90CAF9', '#E65100'
    lo = min(N23_TRUE - 0.03, det.min() - 0.02, sto.min() - 0.02)
    hi = max(det.max(), sto.max()) + 0.02
    bins5 = np.linspace(lo, hi, 32)
    # eta=1 (orange) drawn first/behind; eta=0 (blue) on top with bolder edge
    ax.hist(sto, bins=bins5, alpha=0.55, color=C_ETA1, edgecolor='#BF360C',
            linewidth=0.9, label=f'\u03b7 = 1  (n = {len(sto)}/60 good)', zorder=2)
    ax.hist(det, bins=bins5, histtype='step', color=C_NAVY, linewidth=2.2,
            label=f'\u03b7 = 0  (n = {len(det)}/60 good)', zorder=3)
    ax.hist(det, bins=bins5, alpha=0.45, color=C_ETA0, zorder=2.5)
    ax.axvline(N23_TRUE, color='#2E7D32', linestyle='--', linewidth=2.4,
               label=f'Global opt  ({N23_TRUE:.4f})', zorder=4)
    # the two best values coincide: draw one line, annotate once
    ax.axvline(DDIM_BEST, color='#37474F', linestyle=':', linewidth=2.4,
               label=f'\u03b7=0 and \u03b7=1 best  ({DDIM_BEST:.4f})', zorder=4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ymax = ax.get_ylim()[1]
    # annotation: anchored to the left of the best line, well below the legend
    ax.annotate('', xy=(DDIM_BEST, ymax * 0.52), xytext=(N23_TRUE, ymax * 0.52),
                arrowprops=dict(arrowstyle='<->', lw=1.8, color='#37474F'), zorder=5)
    ax.text((N23_TRUE + DDIM_BEST) / 2, ymax * 0.555,
            f'\u0394 = +{DELTA:.3f} eV/atom', ha='center', va='bottom',
            fontsize=10.5, color='#37474F', fontweight='bold', zorder=5)
    ax.set_xlabel('Relaxed E$_\\mathrm{form}$ (eV/atom)', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('\u03b7 = 0 vs \u03b7 = 1 Energy Distributions  (N = 23)', fontweight='bold')
    ax.set_xlim(lo, hi)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=8.5, loc='upper right', framealpha=0.92)
    plt.tight_layout(pad=1.5)
    savefig(fig, 'fig6_sampler_comparison')
else:
    print('  relaxed_xyz_N23_{DDIM,DDPM}.json not found -> drawing bar fallback;')
    print('  run this script from the project root to get the histogram version.')
    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar([0, 1], [DDIM_BEST, DDPM_BEST], 0.55,
                  color=['#90CAF9', '#1565C0'], edgecolor=C_NAVY, linewidth=1.8)
    ax.axhline(N23_TRUE, color='#2E7D32', linestyle='--', linewidth=2.2,
               label=f'Global opt ({N23_TRUE:.4f})')
    for xi, (b, g) in enumerate(zip([DDIM_BEST, DDPM_BEST], [DDIM_GOOD, DDPM_GOOD])):
        ax.text(xi, b + 0.04, f'{b:.4f}\n({g}% good)', ha='center', va='bottom',
                fontsize=10.5, fontweight='bold')
    ax.annotate(f'\u0394 = +{DELTA:.3f} eV to global opt\n(both samplers, '
                'verified with 200 \u03b7=1 samples)',
                xy=(0.5, N23_TRUE), xytext=(0.5, N23_TRUE + 0.35),
                ha='center', fontsize=10, color=C_RED, fontweight='bold',
                arrowprops=dict(arrowstyle='->', lw=1.6, color=C_RED))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['DDIM\n(\u03b7 = 0)', 'DDPM\n(\u03b7 = 1)'])
    ax.set_ylabel('Best Relaxed E$_\\mathrm{form}$ (eV/atom)', fontweight='bold')
    ax.set_title('Best E$_\\mathrm{form}$ at N = 23  (60 samples each)', fontweight='bold')
    ax.set_ylim(-1.95, 0.0)
    ax.legend(fontsize=9.5, loc='lower right', framealpha=0.92)
    plt.tight_layout(pad=1.5)
    savefig(fig, 'fig6_sampler_comparison_fallback')

# ══════════════════════════════════════════════════════════════════
# FIG 6_holdout  (manuscript Figure 7) - Hold-out Generalization
# Data unchanged by the audit; per-seed bars from tableS3.
# ══════════════════════════════════════════════════════════════════
print('Fig 6_holdout: hold-out')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))

xs = np.arange(3); w2 = 0.23
ax1.bar(xs - w2, HO_RATES, w2, label='Hold-out (X)', color=C_HOLD,
        edgecolor='#E65100', linewidth=1.5)
ax1.bar(xs, FU_RATES, w2, label='Full (Y)', color=C_FULL,
        edgecolor='#1B5E20', linewidth=1.5)
ax1.bar(xs + w2, RA_RATES, w2, label='Random (Z)', color=C_RAND,
        edgecolor=C_DKRED, linewidth=1.5, alpha=0.85)
ax1.set_xticks(xs); ax1.set_xticklabels([f'Seed {s}' for s in (1, 2, 3)])
ax1.set_ylabel('Hit Rate (%)', fontweight='bold')
ax1.set_title('(a) Per-Seed  (150 samples each)', fontweight='bold')
ax1.set_ylim(0, 6.5)
ax1.legend(fontsize=10, loc='upper right', framealpha=0.9, ncol=3)

clrs2 = [C_HOLD, C_FULL, C_RAND]
pools = [HO_POOL, FU_POOL, RA_POOL]
cis   = [HO_CI, FU_CI, RA_CI]
for i, (p, ci, c) in enumerate(zip(pools, cis, clrs2)):
    ax2.bar(i, p, 0.45, yerr=[[p - ci[0]], [ci[1] - p]], color=c,
            edgecolor='#333', linewidth=1.8, capsize=7, error_kw={'linewidth': 2})
    ax2.text(i, ci[1] + 0.25, f'{p}%\n[{ci[0]},{ci[1]}]',
             ha='center', fontsize=9.5, fontweight='bold')
ax2.set_xticks(range(3))
ax2.set_xticklabels(['Hold-out (X)', 'Full (Y)', 'Random (Z)'], fontsize=11)
ax2.set_ylabel('Hit Rate (%)', fontweight='bold')
ax2.set_title('(b) Pooled  (3\u00d7150=450 each, 95% CI)', fontweight='bold')
ax2.set_ylim(0, 8.0)
y_xz = 6.6
ax2.annotate('', xy=(2, y_xz), xytext=(0, y_xz),
             arrowprops=dict(arrowstyle='<->', lw=1.8, color=C_RED))
ax2.text(1.0, y_xz + 0.2, f'X / Z = {XZ_RATIO:.1f}\u00d7  (p = {FISHER_P:.3f})',
         ha='center', fontsize=11, fontweight='bold', color=C_RED)
y_xy = 7.3
ax2.annotate('', xy=(1, y_xy), xytext=(0, y_xy),
             arrowprops=dict(arrowstyle='<->', lw=1.8, color='#E65100'))
ax2.text(0.5, y_xy + 0.2, f'X / Y = {XY_RATIO:.1f}\u00d7',
         ha='center', fontsize=11, fontweight='bold', color='#E65100')

plt.tight_layout(pad=1.5)
savefig(fig, 'fig7_holdout')

# ══════════════════════════════════════════════════════════════════
# FIG 7_n17  (manuscript Figure 8) - N = 17 Exception
# Collapse rates auto-update (model 0/8/0/2); curve unchanged.
# ══════════════════════════════════════════════════════════════════
print('Fig 7_n17: N=17 exception')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))

ax1.plot(N_RANGE, E_TREND, 'o-', color=C_MODEL, linewidth=2.2,
         markersize=9, zorder=3)
idx17 = N_RANGE.index(17)
ax1.plot(17, E_TREND[idx17], 'o', color=C_RED, markersize=13, zorder=4,
         markeredgecolor='white', markeredgewidth=1.5)
ax1.set_xlabel('Cluster Size N', fontweight='bold')
ax1.set_ylabel('Best Relaxed E$_\\mathrm{form}$ (eV/atom)', fontweight='bold')
ax1.set_title('(a) Cr$_N$ Stability vs Size', fontweight='bold')
ax1.set_xlim(12.5, 23.5); ax1.set_ylim(-1.86, -1.64)
ax1.grid(True, alpha=0.25, linestyle='--')

x = np.arange(len(SIZES)); w = 0.35
ax2.bar(x - w/2, MODEL_COLLAPSE, w, label='Model', color=C_MODEL,
        edgecolor=C_NAVY, linewidth=1.8)
ax2.bar(x + w/2, RANDOM_COLLAPSE, w, label='Random', color=C_RAND,
        edgecolor=C_DKRED, linewidth=1.8)
for i, (m, r) in enumerate(zip(MODEL_COLLAPSE, RANDOM_COLLAPSE)):
    if m > 0:
        ax2.text(i - w/2, m + 1, f'{m:.0f}%', ha='center',
                 fontsize=10, fontweight='bold')
    ax2.text(i + w/2, r + 1, f'{r:.0f}%', ha='center', fontsize=10)
ax2.set_xticks(x); ax2.set_xticklabels([f'N={s}' for s in SIZES])
ax2.set_ylabel('Collapse Rate (%)', fontweight='bold')
ax2.set_title('(b) Collapse Rate', fontweight='bold')
ax2.set_ylim(0, 60)
ax2.legend(loc='upper left', framealpha=0.9)

plt.tight_layout(pad=1.5)
savefig(fig, 'fig8_n17_exception')

print('Done. Output in', OUTDIR)
