"""Figure S5: recorded hold-out fine-tuning loss (single panel).
Source: fig7_holdout_source/data.csv, row 'ft_loss_REAL_500epochs'
(fresh June-2026 run; panel (b) of the team figure is intentionally
omitted because it duplicates main-text Figure 7b)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, csv, ast, os
rows = list(csv.reader(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'supplementary', 'figures', 'fig7_holdout_source', 'data.csv'))))
loss = next(np.array([float(x) for x in ast.literal_eval(r[2])])
            for r in rows if r[0]=='a' and 'ft_loss_REAL' in r[1])
plt.rcParams.update({'font.family':'sans-serif','font.size':12,
    'axes.labelsize':13,'legend.fontsize':10,'savefig.bbox':None,
    'axes.spines.top':False,'axes.spines.right':False})
fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=300)
plt.subplots_adjust(left=0.085, right=0.975, top=0.93, bottom=0.155)
ep = np.arange(1, len(loss)+1)
ax.plot(ep, loss, color='#FFCC80', linewidth=0.8, alpha=0.85, label='Per-epoch')
ma = np.convolve(loss, np.ones(20)/20, mode='valid')
ax.plot(ep[19:], ma, color='#E65100', linewidth=2.2, label='20-epoch moving average')
ax.set_xlabel('Fine-tuning epoch', fontweight='bold')
ax.set_ylabel('Loss', fontweight='bold')
ax.set_xlim(0, len(loss)+4)
ax.legend(loc='upper right', framealpha=0.93)
_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'figS5_finetuning_loss')
fig.savefig(_out + '.png', dpi=300)
fig.savefig(_out + '.pdf')
