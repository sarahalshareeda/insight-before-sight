"""Training of the constrained PPO runs (supplementary): multiplier, collision rate of the training episodes, and
validation time to pass, every 40 updates. Dotted lines: the limit of 0.30% in (b), and
the time of the calibrated rule on the validation scenarios (7.53 s; return 9.70, 4 collisions) in (c). Output: figs/figS23_training.pdf. Usage: python s23_figure_training.py
"""
import json, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stix', 'font.size': 7,
                     'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
RED, PINK, DGRAY = '#d62728', '#ed9e9e', '#555555'
PER_UPDATE = 2048            # decisions per update (8 environments x 256 steps)

fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9))
for f in sorted(glob.glob('out/S23_*_run[0-9].json')):
    r = json.load(open(f)); c = r['curve']; x = [p['update'] * PER_UPDATE / 1e5 for p in c]
    col, ls = (RED, '-') if r['arm'] == 'imit' else (PINK, '--')
    lab = ('From the imitation network (5 runs)' if r['arm'] == 'imit' else 'From random weights (2 runs)') if r['run'] == 0 else None
    axs[0].plot(x, [p['lam'] for p in c], color=col, ls=ls, lw=0.8, marker='o', ms=1.8, label=lab)
    axs[1].plot(x, [p['train_coll_pct'] for p in c], color=col, ls=ls, lw=0.8, marker='o', ms=1.8)
    axs[2].plot(x, [p['time'] for p in c], color=col, ls=ls, lw=0.8, marker='o', ms=1.8)
axs[0].set_yscale('log'); axs[0].set_ylabel(r'Multiplier $\lambda$ (sec per collision)')
axs[1].axhline(0.30, color=DGRAY, ls=':', lw=0.8)
axs[1].set_ylabel('Training collisions (%)')
axs[2].axhline(7.53, color=DGRAY, ls=':', lw=0.8)
axs[2].set_ylabel('Validation time to pass (sec)')
for a, t in zip(axs, 'abc'):
    a.set_xlabel(r'Decisions ($\times 10^5$)'); a.grid(color='0.9', lw=0.5); a.set_axisbelow(True)
    a.set_title(f'({t})', fontsize=7, loc='left')
axs[0].legend(loc='lower right', frameon=False, handlelength=1.6)
fig.tight_layout(w_pad=1.0)
fig.savefig('figs/figS23_training.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig('figs/figS23_training.png', bbox_inches='tight', pad_inches=0.02, dpi=200)
print('saved figs/figS23_training.pdf')
