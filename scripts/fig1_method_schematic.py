"""Figure 1 (pictorial): generation-and-refinement pipeline, illustrated.

Top row, main flow:
  training clusters -> equivariant diffusion (noise/denoise strip + EGNN stack)
  -> eta sampling (slider) -> SP funnel + relax -> ranked candidates
Bottom row, two refinement-loop panels:
  adaptive guidance search (scan + hill-climb mini-plot)
  diffusion basin hopping (noise -> denoise -> relax sequence)
Real Cr cluster coordinates are used for all cluster drawings.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Polygon,
                                 Circle, Rectangle)
import numpy as np
import os

rng = np.random.default_rng(7)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# ── load real cluster coordinates, project to 2D by PCA ─────────────
def load2d(path):
    L = open(path).read().strip().splitlines()
    n = int(L[0])
    X = np.array([[float(x) for x in l.split()[1:4]] for l in L[2:2 + n]])
    X -= X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    P /= np.abs(P).max()
    return P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDIR = os.path.join(ROOT, 'supplementary', 'structures')
C13 = load2d(f'{SDIR}/Cr13_train_best.xyz')
C17 = load2d(f'{SDIR}/Cr17_train_best.xyz')
C20 = load2d(f'{SDIR}/Cr20_DDPM_best_1.xyz')
C23 = load2d(f'{SDIR}/Cr23_DDPM_best_1.xyz')

fig, ax = plt.subplots(figsize=(14.6, 8.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.set_axis_off()

# ── palette ─────────────────────────────────────────────────────────
C1f, C1e = '#ECEFF1', '#546E7A'
C2f, C2e = '#E3F2FD', '#1565C0'
C3f, C3e = '#EDE7F6', '#5E35B1'
C4f, C4e = '#E0F2F1', '#00695C'
C5f, C5e = '#E8F5E9', '#2E7D32'
C_CFG = '#D81B60'
C_BH = '#E65100'
ATOM = '#5C9BD6'
ATOM_E = '#1A4E7E'

# ── drawing helpers ─────────────────────────────────────────────────
def panel(x, y, w, h, fill, edge, title, title_fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle='round,pad=0.4,rounding_size=0.8',
                 facecolor=fill, edgecolor=edge, linewidth=1.7, zorder=1))
    ax.text(x + w / 2, y + h - 1.1, title, ha='center', va='top',
            fontsize=title_fs, fontweight='bold', color=edge, zorder=3)

def cluster(P, cx, cy, s, color=ATOM, edge=ATOM_E, r=0.52, bonds=True,
            cut=0.62, alpha=1.0, lw=0.7, z=4, jitter=0.0):
    Q = P * s
    if jitter > 0:
        Q = Q + rng.normal(0, jitter * s, Q.shape)
    if bonds:
        for i in range(len(Q)):
            for j in range(i + 1, len(Q)):
                d = np.hypot(*(Q[i] - Q[j]))
                if d < cut * s:
                    ax.plot([cx + Q[i, 0], cx + Q[j, 0]],
                            [cy + Q[i, 1], cy + Q[j, 1]],
                            color=edge, linewidth=lw, alpha=0.45 * alpha, zorder=z)
    order = np.argsort(Q[:, 1])
    for i in order:
        ax.add_patch(Circle((cx + Q[i, 0], cy + Q[i, 1]), r * s / 3.2,
                     facecolor=color, edgecolor=edge, linewidth=0.8,
                     alpha=alpha, zorder=z + 1))

def arrow(p0, p1, color='#455A64', lw=2.4, style='-|>', ms=17, z=6,
          conn='arc3,rad=0.0', ls='-'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                 linewidth=lw, color=color, zorder=z,
                 connectionstyle=conn, linestyle=ls))

def label(x, y, s, fs=8.2, color='#37474F', ha='center', va='center',
          bold=False, z=6):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va,
            fontweight='bold' if bold else 'normal', zorder=z,
            linespacing=1.35)

# ════════════════════════════════════════════════════════════════════
# TOP ROW: main pipeline, y 30..54
# ════════════════════════════════════════════════════════════════════
TY, TH = 30.5, 23.5

# ── (1) training data ───────────────────────────────────────────────
panel(1.0, TY, 14.5, TH, C1f, C1e, 'Training data')
cluster(C13, 4.9, TY + 17.0, 2.9)
cluster(C17, 11.6, TY + 17.0, 2.9)
cluster(C20, 4.9, TY + 10.4, 3.0)
cluster(C23, 11.6, TY + 10.4, 3.0)
label(8.2, TY + 3.6, 'QCD Cr clusters\n2097 structures, N = 3\u201325\nE$_{\\mathrm{form}}$ labels', fs=7.6)

arrow((16.2, TY + TH / 2), (18.6, TY + TH / 2))

# ── (2) equivariant diffusion model ─────────────────────────────────
panel(19.2, TY, 26.5, TH, C2f, C2e, 'Equivariant diffusion model')
# noise strip: x0 -> z_t -> noise, four snapshots
strip_y = TY + 15.4
xs_strip = [22.4, 28.0, 33.6, 39.2]
sig = [0.0, 0.10, 0.22, 0.40]
for k, (sx, sg) in enumerate(zip(xs_strip, sig)):
    cluster(C13, sx, strip_y, 2.4, alpha=1.0 - 0.13 * k,
            bonds=(k == 0), jitter=sg)
label(22.4, strip_y - 3.5, 'x\u2080', fs=9, bold=True)
label(39.2, strip_y - 3.5, 'z$_T$', fs=9, bold=True)
arrow((24.9, strip_y + 3.6), (36.5, strip_y + 3.6), color='#90A4AE', lw=1.6, ms=12)
label(30.7, strip_y + 4.5, 'forward diffusion (training)', fs=7.5, color='#78909C')
arrow((36.5, strip_y - 5.3), (24.9, strip_y - 5.3), color=C2e, lw=2.0, ms=14)
label(30.7, strip_y - 6.6, 'learned reverse denoising  $\\hat{\\epsilon}_\\theta$(z$_t$, t, c)', fs=7.7, color=C2e)
# EGNN stack
for k in range(3):
    ax.add_patch(FancyBboxPatch((23.2 + 0.9 * k, TY + 1.9 + 0.7 * k), 7.4, 3.3,
                 boxstyle='round,pad=0.18,rounding_size=0.35',
                 facecolor='white', edgecolor=C2e, linewidth=1.2, zorder=5 + k))
label(23.2 + 1.8 + 3.7, TY + 1.9 + 1.4 + 1.65, 'EGNN \u00d7 6', fs=8.4, color=C2e, bold=True, z=9)
label(39.4, TY + 4.4, 'E(3)-equivariant;\ncondition: E$_{\\mathrm{form}}$ (CFG)', fs=7.4)

arrow((46.4, TY + TH / 2), (48.8, TY + TH / 2))

# ── (3) eta sampling ────────────────────────────────────────────────
panel(49.4, TY, 17.5, TH, C3f, C3e, '\u03b7-parameterized sampling', title_fs=9.6)
# slider
sl_y = TY + 15.2
ax.plot([52.2, 64.2], [sl_y, sl_y], color='#9575CD', linewidth=3.4,
        solid_capstyle='round', zorder=4)
ax.add_patch(Circle((52.2, sl_y), 0.55, facecolor='white', edgecolor=C3e,
             linewidth=1.6, zorder=5))
ax.add_patch(Circle((64.2, sl_y), 0.72, facecolor=C3e, edgecolor='white',
             linewidth=1.6, zorder=5))
label(52.2, sl_y + 1.7, '\u03b7 = 0\nDDIM', fs=7.6, color=C3e)
label(64.2, sl_y + 1.7, '\u03b7 = 1\nDDPM (default)', fs=7.6, color=C3e, bold=True)
# two reverse trajectories: smooth vs stochastic
t = np.linspace(0, 1, 120)
base = TY + 6.0 + 6.2 * (1 - t) ** 1.5
xtr = 52.2 + 10.6 * t
ax.plot(xtr, base, color='#B39DDB', linewidth=2.0, zorder=4)
noise_tr = base + np.convolve(rng.normal(0, 1.1, 120), np.ones(5) / 5, 'same') * (1 - t)
ax.plot(xtr, noise_tr, color=C3e, linewidth=1.8, zorder=5)
label(53.6, TY + 9.0, '\u03b7 = 0', fs=7.2, color='#9575CD')
label(56.6, TY + 12.6, '\u03b7 = 1', fs=7.2, color=C3e)
cluster(C13, 64.4, TY + 6.0, 1.9)
label(58.1, TY + 2.0, '250 reverse steps, per-step CoM projection', fs=7.2)

arrow((67.6, TY + TH / 2), (70.0, TY + TH / 2))

# ── (4) screening + relaxation ──────────────────────────────────────
panel(70.6, TY, 14.8, TH, C4f, C4e, 'Screen + relax')
# funnel
fx, fy = 72.8, TY + 9.8
ax.add_patch(Polygon([[fx, fy + 6.4], [fx + 6.2, fy + 6.4],
                       [fx + 4.0, fy + 2.2], [fx + 2.2, fy + 2.2]],
                      closed=True, facecolor='white', edgecolor=C4e,
                      linewidth=1.5, zorder=4))
for _ in range(13):
    ax.add_patch(Circle((fx + 0.7 + rng.random() * 4.8,
                          fy + 7.2 + rng.random() * 2.6), 0.30,
                 facecolor=ATOM, edgecolor=ATOM_E, linewidth=0.5, zorder=5))
for k in range(3):
    ax.add_patch(Circle((fx + 3.1, fy - 0.1 - 1.0 * k), 0.30,
                 facecolor=ATOM, edgecolor=ATOM_E, linewidth=0.5, zorder=5))
label(fx + 3.1, fy - 3.0, 'SP pre-screen\n(\u224870% saved)', fs=7.2)
# relax: cluster with force arrows -> relaxed
rx, ry = 82.6, TY + 15.6
cluster(C17, rx, ry, 2.6, jitter=0.06)
for ang in (0.6, 2.2, 3.9, 5.3):
    arrow((rx + 1.5 * np.cos(ang), ry + 1.5 * np.sin(ang)),
          (rx + 2.4 * np.cos(ang), ry + 2.4 * np.sin(ang)),
          color=C4e, lw=1.1, ms=8)
arrow((rx, ry - 2.9), (rx, ry - 4.7), color=C4e, lw=1.6, ms=11)
cluster(C17, rx, ry - 7.2, 2.4)
label(rx, ry + 3.3, 'BFGS (MACE)', fs=7.2)
label(78.0, TY + 1.9, 'strict filter: converged, d$_{min}$, E$_{\\mathrm{form}}$', fs=7.0)

arrow((86.0, TY + TH / 2), (88.4, TY + TH / 2))

# ── (5) ranked candidates ───────────────────────────────────────────
panel(89.0, TY, 10.0, TH, C5f, C5e, 'Ranked\ncandidates')
for k, (cl, blen) in enumerate(zip([C13, C20, C23], [6.0, 4.6, 3.4])):
    yy = TY + 14.2 - 4.6 * k
    cluster(cl, 91.6, yy, 2.0)
    ax.add_patch(Rectangle((93.4, yy - 0.55), blen * 0.78, 1.1,
                 facecolor=C5e, alpha=0.75 - 0.18 * k, edgecolor='none',
                 zorder=4))
label(94.0, TY + 2.0, 'lowest E$_{\\mathrm{form}}$ first', fs=7.2)

# ════════════════════════════════════════════════════════════════════
# BOTTOM ROW: refinement loops, y 1..24
# ════════════════════════════════════════════════════════════════════
BY2, BH2 = 1.2, 22.0

# ── adaptive guidance search panel ──────────────────────────────────
panel(8.0, BY2, 38.0, BH2, '#FCE4EC', C_CFG, 'Adaptive guidance search')
# mini plot: best E_form vs conditioning target
px, py, pw, ph = 12.5, BY2 + 4.0, 22.0, 12.0
ax.add_patch(Rectangle((px, py), pw, ph, facecolor='white',
             edgecolor='#B0BEC5', linewidth=1.0, zorder=3))
xx = np.linspace(0, 1, 100)
curve = py + 2.4 + 7.6 * (0.55 * (xx - 0.62) ** 2 / 0.25 + 0.45 * (1 - np.exp(-((xx - 0.62) / 0.5) ** 2)))
curve = np.clip(curve, py + 1.6, py + ph - 0.8)
ax.plot(px + xx * pw, curve, color='#F48FB1', linewidth=1.8, zorder=4)
scan_x = [0.08, 0.35, 0.80, 0.95]
for sxx in scan_x:
    yy = np.interp(sxx, xx, curve)
    ax.plot(px + sxx * pw, yy, 'o', color='#AD1457', markersize=5.5, zorder=5)
# hill-climb arrows toward optimum
hc = [0.80, 0.70, 0.645, 0.62]
for a, b in zip(hc[:-1], hc[1:]):
    ya = np.interp(a, xx, curve); yb = np.interp(b, xx, curve)
    arrow((px + a * pw, ya), (px + b * pw, yb), color=C_CFG, lw=1.5, ms=9,
          conn='arc3,rad=-0.35')
yopt = np.interp(0.62, xx, curve)
ax.plot(px + 0.62 * pw, yopt, '*', color=C_CFG, markersize=14, zorder=6,
        markeredgecolor='white', markeredgewidth=0.6)
label(px + pw / 2, py - 1.5, 'conditioning target c', fs=7.6)
label(px - 1.3, py + ph / 2, 'best relaxed E$_{\\mathrm{form}}$', fs=7.6, ha='center')
ax.texts[-1].set_rotation(90)
label(38.5, BY2 + 12.5, 'coarse scan (\u25cf)\nthen hill-climb\nwith adaptive\nstep size (\u2605)', fs=7.8, color=C_CFG)

# ── basin hopping panel ─────────────────────────────────────────────
panel(50.0, BY2, 41.0, BH2, '#FFF3E0', C_BH, 'Diffusion basin hopping')
bh_y = BY2 + 10.6
seqx = [54.5, 63.0, 71.5, 80.0]
cluster(C23, seqx[0], bh_y, 3.0)
cluster(C23, seqx[1], bh_y, 3.0, jitter=0.22, bonds=False, alpha=0.85)
cluster(C23, seqx[2], bh_y, 3.0, jitter=0.05, bonds=False)
cluster(C23, seqx[3], bh_y, 3.0)
for a, b, txt in [(0, 1, 'forward noise\nt \u2208 {200, 300, 400}'),
                  (1, 2, 'stochastic\ndenoise'),
                  (2, 3, 'relax')]:
    arrow((seqx[a] + 3.4, bh_y), (seqx[b] - 3.4, bh_y), color=C_BH, lw=1.8, ms=12)
    label((seqx[a] + seqx[b]) / 2, bh_y + 3.3, txt, fs=7.4, color=C_BH)
label(seqx[0], bh_y - 4.4, 'best relaxed\nstructure', fs=7.4)
label(seqx[3], bh_y - 4.4, 'accept if\nE$_{\\mathrm{form}}$ improves', fs=7.4)
# loop-back arrow
arrow((seqx[3], bh_y - 6.6), (seqx[0], bh_y - 6.6), color=C_BH, lw=1.5, ms=11,
      conn='arc3,rad=0.0', ls='--')
label((seqx[0] + seqx[3]) / 2, bh_y - 7.8, 'iterate', fs=7.2, color=C_BH)

# ── connecting arrows between rows ──────────────────────────────────
# relaxed energies feed guidance search; search sets conditioning target
arrow((74.0, TY - 0.6), (43.5, BY2 + BH2 + 0.6), color=C_CFG, lw=1.8, ms=13,
      conn='arc3,rad=0.10', ls='-')
label(67.0, 27.6, 'relaxed E$_{\\mathrm{form}}$', fs=7.5, color=C_CFG, ha='left')
arrow((22.0, BY2 + BH2 + 0.6), (52.5, TY - 0.6), color=C_CFG, lw=1.8, ms=13,
      conn='arc3,rad=0.10')
label(26.5, 27.6, 'optimized target c', fs=7.5, color=C_CFG, ha='center')
# best structures feed basin hopping; new trajectories return to sampler
arrow((95.0, TY - 0.6), (87.5, BY2 + BH2 + 0.6), color=C_BH, lw=1.8, ms=13,
      conn='arc3,rad=0.12')
label(95.6, 26.8, 'best\nstructures', fs=7.3, color=C_BH)
arrow((56.0, BY2 + BH2 + 0.6), (62.0, TY - 0.6), color=C_BH, lw=1.8, ms=13,
      conn='arc3,rad=-0.10')
label(63.6, 25.0, 'new noised\ntrajectories', fs=7.3, color=C_BH, ha='left')

out = os.path.join(ROOT, 'output', 'fig1_method_schematic')
fig.savefig(out + '.png', dpi=300)
fig.savefig(out + '.pdf')
print('saved', out)
