"""Figure 5: representative model-generated (DDPM best) vs training global-minimum Cr structures."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "supplementary", "structures")
SIZES = [13, 17, 20, 23]
MODEL_E = {13: -1.803, 17: -1.796, 20: -1.671, 23: -1.707}
TRAIN_E = {13: -1.797, 17: -1.837, 20: -1.671, 23: -1.822}
CUTOFF = 3.2  # same fixed cutoff as CN convention in the paper


def read_xyz(path):
    with open(path) as f:
        lines = f.read().strip().splitlines()
    n = int(lines[0].strip())
    coords = []
    for ln in lines[2:2 + n]:
        p = ln.split()
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    x = np.array(coords)
    return x - x.mean(axis=0)


def draw_cluster(ax, X, color_atom, color_bond, lim=None):
    # bonds below cutoff
    segs, depths = [], []
    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(X[i] - X[j])
            if d < CUTOFF:
                segs.append([X[i], X[j]])
                depths.append((X[i][2] + X[j][2]) / 2)
    lc = Line3DCollection(segs, colors=color_bond, linewidths=1.4, alpha=0.55, zorder=1)
    ax.add_collection3d(lc)
    # atoms, depth-shaded
    z = X[:, 2]
    zn = (z - z.min()) / (np.ptp(z) + 1e-9)
    sizes = 150 + 130 * zn
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=sizes, c=color_atom,
               edgecolors="k", linewidths=0.8, alpha=0.95, depthshade=True, zorder=3)
    if lim is None:
        lim = np.abs(X).max() * 1.18
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=14, azim=-55)


fig = plt.figure(figsize=(13.2, 6.2), dpi=300)
for col, N in enumerate(SIZES):
    Xm = read_xyz(f"{BASE}/Cr{N}_DDPM_best_1.xyz")
    Xt = read_xyz(f"{BASE}/Cr{N}_train_best.xyz")
    lim = max(np.abs(Xm).max(), np.abs(Xt).max()) * 1.15
    axm = fig.add_subplot(2, 4, col + 1, projection="3d")
    draw_cluster(axm, Xm, "#4C9BE8", "#2B5E91", lim)
    axm.set_title(f"N = {N}", fontsize=15, fontweight="bold", pad=2)
    axm.text2D(0.5, -0.04, f"$E_\\mathrm{{form}}$ = {MODEL_E[N]:.3f} eV/atom",
               transform=axm.transAxes, ha="center", fontsize=10.5)
    axt = fig.add_subplot(2, 4, col + 5, projection="3d")
    draw_cluster(axt, Xt, "#F0A95C", "#A86A2A", lim)
    axt.text2D(0.5, -0.04, f"$E_\\mathrm{{form}}$ = {TRAIN_E[N]:.3f} eV/atom",
               transform=axt.transAxes, ha="center", fontsize=10.5)

fig.text(0.022, 0.74, "Model-generated\n(best, DDPM)", rotation=90, va="center",
         ha="center", fontsize=13, fontweight="bold")
fig.text(0.022, 0.27, "Training global\nminimum", rotation=90, va="center",
         ha="center", fontsize=13, fontweight="bold")
plt.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.05, wspace=0.02, hspace=0.16)
plt.savefig(os.path.join(ROOT, "output", "fig5_structures.png"), dpi=300)
plt.savefig(os.path.join(ROOT, "output", "fig5_structures.pdf"))
print("done")
