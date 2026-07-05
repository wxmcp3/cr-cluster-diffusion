"""Clean 1x3 redraw of Fig S1 (training curves) from raw data.csv.
Drops the original panel (d): intermediate generation-quality checkpoints
were never computed (sample_cn column is all zeros), so that panel showed
placeholder zeros and is removed rather than captioned around."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.reader(open(f'{BASE}/supplementary/figures/figS1_training/data.csv')))
hdr = rows[0]
epochs, loss = [], []
val_e, val_nll = [], []
for r in rows[1:]:
    epochs.append(int(r[0])); loss.append(float(r[1]))
    if r[2] != '' and r[3] != '':
        ve, vn = int(r[2]), float(r[3])
        if (ve, vn) not in zip(val_e, val_nll):
            val_e.append(ve); val_nll.append(vn)
# de-duplicate validation series (repeated in every row block)
seen = set(); ve2, vn2 = [], []
for e, v in zip(val_e, val_nll):
    if e not in seen:
        seen.add(e); ve2.append(e); vn2.append(v)
val_e, val_nll = ve2, vn2

epochs = np.array(epochs); loss = np.array(loss)
ma20 = np.convolve(loss, np.ones(20) / 20, mode='valid')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 12,
    'axes.labelsize': 13, 'axes.titlesize': 14,
    'legend.fontsize': 10, 'figure.dpi': 150,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False,
})

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

ax = axes[0]
ax.plot(epochs, loss, color='#90CAF9', linewidth=0.7, alpha=0.6, label='Per-epoch')
ax.plot(epochs[19:], ma20, color='#1565C0', linewidth=2.0, label='20-epoch MA')
ax.set_yscale('log')
ax.set_xlabel('Epoch', fontweight='bold')
ax.set_ylabel('Training loss (NLL)', fontweight='bold')
ax.set_title('(a) Training loss', fontweight='bold')
ax.legend(loc='upper right', framealpha=0.92)

ax = axes[1]
ax.plot(val_e, val_nll, 'o-', color='#E65100', linewidth=2.0, markersize=6)
ax.axhline(0, color='#999', linewidth=0.8, linestyle='--')
ax.set_xlabel('Epoch', fontweight='bold')
ax.set_ylabel('Validation NLL', fontweight='bold')
ax.set_title('(b) Validation NLL', fontweight='bold')

ax = axes[2]
ax.plot(epochs[10:], loss[10:], color='#1565C0', linewidth=1.6)
ax.set_xlabel('Epoch', fontweight='bold')
ax.set_ylabel('Training loss (NLL)', fontweight='bold')
ax.set_title('(c) Training loss after initial transient', fontweight='bold')
ax.set_ylim(2.9, 4.2)

plt.tight_layout(pad=1.4)
out = os.path.join(BASE, 'output', 'figS1_training_curves')
fig.savefig(out + '.png', dpi=300)
fig.savefig(out + '.pdf')
print('saved', out, '| val points:', len(val_e), '| final loss MA20: %.2f' % ma20[-1])
