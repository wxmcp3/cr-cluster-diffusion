"""Figure S2: training-set statistics (2097 Cr structures, N = 3-25).
Data: supplementary/figures/figS2_training_data/data.csv.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, csv, ast, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = {}
with open(os.path.join(ROOT, 'supplementary', 'figures',
                       'figS2_training_data', 'data.csv')) as fh:
    for r in csv.reader(fh):
        if r and r[0] in 'abcd':
            rows[(r[0], r[1])] = r[2]
L = lambda k: np.array([float(x) for x in ast.literal_eval(rows[k])])
size = L(('a', 'size')); count = L(('a', 'count'))
mean = L(('b', 'E_form_mean')); std = L(('b', 'E_form_std'))
n13 = L(('c', 'N13_E_form_individual'))
alle = L(('d', 'all_E_form_individual'))

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11,
    'axes.labelsize': 12, 'axes.titlesize': 12.5,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False})

fig, ax = plt.subplots(2, 2, figsize=(12.4, 9.0))
a = ax[0, 0]
small = size <= 13
a.bar(size[small], count[small], color='#A5D6A7', edgecolor='#2E7D32',
      label=f'N\u226413 ({int(count[small].sum())} struct.)')
a.bar(size[~small], count[~small], color='#90CAF9', edgecolor='#1565C0',
      label=f'N\u226514 ({int(count[~small].sum())} struct.)')
a.set_xlabel('Cluster Size N', fontweight='bold')
a.set_ylabel('Number of Structures', fontweight='bold')
a.set_title('(a) Training Data Size Distribution', fontweight='bold')
a.legend(fontsize=9, framealpha=0.92)

b = ax[0, 1]
b.plot(size, mean, 'o-', color='#1565C0', markersize=5, linewidth=1.8)
b.fill_between(size, mean - std, mean + std, alpha=0.25, color='#64B5F6')
b.axhline(0, color='#999', linewidth=0.8, linestyle='--')
b.set_xlabel('Cluster Size N', fontweight='bold')
b.set_ylabel('E$_{form}$ (eV/atom)', fontweight='bold')
b.set_title('(b) Formation Energy by Size (mean \u00b1 \u03c3)', fontweight='bold')

c = ax[1, 0]
c.hist(n13, bins=18, color='#90CAF9', edgecolor='#1565C0')
c.axvline(n13.min(), color='#2E7D32', linestyle=':', linewidth=1.6)
c.axvline(n13.max(), color='#2E7D32', linestyle=':', linewidth=1.6)
c.set_xlabel('E$_{form}$ (eV/atom)', fontweight='bold')
c.set_ylabel('Count', fontweight='bold')
c.set_title(f'(c) N=13 E$_{{form}}$ Distribution ({len(n13)} structures)',
            fontweight='bold')

d = ax[1, 1]
d.hist(alle, bins=40, color='#FFCC80', edgecolor='#E65100')
d.axvline(alle.mean(), color='#B71C1C', linestyle='--', linewidth=1.8,
          label=f'Mean = {alle.mean():.3f}')
d.set_xlabel('E$_{form}$ (eV/atom)', fontweight='bold')
d.set_ylabel('Count', fontweight='bold')
d.set_title(f'(d) All-Size E$_{{form}}$ Distribution ({len(alle)} structures)',
            fontweight='bold')
d.legend(fontsize=9, framealpha=0.92)

plt.tight_layout(pad=1.6)
out = os.path.join(ROOT, 'output', 'figS2_training_data')
fig.savefig(out + '.png'); fig.savefig(out + '.pdf')
print('saved', out)
