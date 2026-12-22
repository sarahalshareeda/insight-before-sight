"""Training of the constrained PPO runs (supplementary, Fig. S5): multiplier, collision rate of the training episodes,
and validation time to pass, every 40 updates. Top row: the five runs from the imitation network, with their mean.
Bottom row: the two runs from random weights. Circled numbers on the mean mark the four steps of the cycle:
1 the agent drives faster and collides above the limit, 2 the multiplier rises, 3 the agent slows down and collides
below the limit, 4 the multiplier falls. Dotted lines: the start of the multiplier (500), the limit of 0.30%, and the
calibrated rule on the validation scenarios (7.53 sec). Output: figs/figS23_training.pdf.
Usage: python s23_figure_training.py
"""
import json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stix', 'font.size': 7,
                     'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
BLUE, RED, BLACK = '#0000FF', '#FF0000', '#000000'
PER_UPDATE = 2048            # decisions per update (8 environments x 256 steps)
LIMIT, RULE, LAM0 = 0.30, 7.53, 500

runs = {'imit': [], 'scratch': []}
for f in sorted(glob.glob('out/S23_*_run[0-9].json')):
    r = json.load(open(f))
    c = r['curve']
    runs[r['arm']].append({'run': r['run'],
                           'x': np.array([p['update'] * PER_UPDATE / 1e5 for p in c]),
                           'lam': np.array([p['lam'] for p in c]),
                           'coll': np.array([p['train_coll_pct'] for p in c]),
                           'time': np.array([p['time'] for p in c])})

KEYS = ['lam', 'coll', 'time']
YLAB = [r'Multiplier $\lambda$', 'Training collisions (%)', 'Validation time to pass (sec)']
TITLE = [r'Multiplier $\lambda$', 'Training collisions', 'Validation time to pass']
YLIM = [(300, 1.6e4), (0, 1.25), (5.3, 12.4)]

fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.15), gridspec_kw={'hspace': 1.2, 'wspace': 0.32})


def references(ax, k, xt, ha='right', rule_label='Calibrated rule, 7.53 sec'):
    """Dotted reference line with a direct label at x = xt."""
    if k == 'lam':
        ax.axhline(LAM0, color=BLACK, ls=':', lw=0.8)
        ax.text(xt, LAM0 * 0.82, 'Start, 500', ha=ha, va='top', fontsize=6)
    elif k == 'coll':
        ax.axhline(LIMIT, color=BLACK, ls=':', lw=0.8)
        ax.text(xt, LIMIT + 0.03, 'Limit, 0.30%', ha=ha, va='bottom', fontsize=6)
    else:
        ax.axhline(RULE, color=BLACK, ls=':', lw=0.8)
        ax.text(xt, RULE - 0.15, rule_label, ha=ha, va='top', fontsize=6)


def step(ax, x, y, n, dx, dy):
    ax.annotate(str(n), xy=(x, y), xytext=(dx, dy), textcoords='offset points', ha='center', va='center',
                fontsize=6.5, fontweight='bold', color=BLACK,
                bbox=dict(boxstyle='circle,pad=0.18', fc='white', ec=BLACK, lw=0.6),
                arrowprops=dict(arrowstyle='-', color=BLACK, lw=0.5, shrinkA=0, shrinkB=1.5))


# Top row: from the imitation network
imit = runs['imit']
x = imit[0]['x']
mean = {k: np.mean([r[k] for r in imit], axis=0) for k in KEYS}
for j, k in enumerate(KEYS):
    ax = axs[0, j]
    for i, r in enumerate(imit):
        ax.plot(r['x'], r[k], color=BLUE, lw=0.5, label='One run' if i == 0 else None)
    ax.plot(x, mean[k], color=BLUE, lw=1.8, marker='o', ms=3, label='Mean of the five runs')
    references(ax, k, 6.95, rule_label='Calibrated rule,\n7.53 sec')
    ax.set_xlim(0, 7.1)
    ax.set_xticks([0, 2, 4, 6])
# steps of the cycle, placed on the mean curves
i1 = int(np.argmax(mean['coll']))                      # 1: highest collision rate
i2 = int(np.argmax(mean['lam']))                       # 2: highest multiplier
i3 = len(x) - 1                                        # 3: slow and below the limit at the end
step(axs[0, 1], x[i1], mean['coll'][i1], 1, 0, 13)
step(axs[0, 2], x[i1], mean['time'][i1], 1, 0, -10)
step(axs[0, 0], x[i2], mean['lam'][i2], 2, 0, 11)
step(axs[0, 1], x[i3], mean['coll'][i3], 3, 12, 0)
step(axs[0, 2], x[i3], mean['time'][i3], 3, 12, 0)
step(axs[0, 0], x[i3], mean['lam'][i3], 4, 12, 0)

# Bottom row: from random weights
for j, k in enumerate(KEYS):
    ax = axs[1, j]
    for r in runs['scratch']:
        col, ls, mk = (BLACK, '-', 'o') if r['run'] == 0 else (RED, '--', 's')
        ax.plot(r['x'], r[k], color=col, ls=ls, lw=1.0, marker=mk, ms=2.6, label=f"Run {r['run']}")
    if k == 'time':
        references(ax, k, 4.3, ha='center')
    elif k == 'coll':
        references(ax, k, 4.8, ha='center')
    else:
        references(ax, k, 12.3)
    ax.set_xlim(0, 12.4)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])

for row, letters in ((0, 'abc'), (1, 'def')):
    for j in range(3):
        ax = axs[row, j]
        ax.set_ylim(*YLIM[j])
        ax.set_ylabel(YLAB[j])
        ax.set_xlabel(r'Training decisions ($\times 10^5$)')
        ax.set_title(f'({letters[j]}) {TITLE[j]}', fontsize=7, loc='left')
        ax.grid(color='0.9', lw=0.5)
        ax.set_axisbelow(True)
axs[0, 0].set_yscale('log')
axs[1, 0].set_yscale('log')
axs[0, 0].set_ylim(*YLIM[0])
axs[1, 0].set_ylim(*YLIM[0])

# row headings
for row, text in ((0, 'From the imitation network (five runs)'), (1, 'From random weights (two runs)')):
    y = axs[row, 0].get_position().y1 + 0.075
    fig.text(0.015, y, text, fontsize=7.5, fontweight='bold', ha='left', va='bottom')

# one framed legend per row, on the line of the row heading, aligned with the right edge of the panels
for row in (0, 1):
    h, l = axs[row, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=BLACK, ls=':', lw=0.8))
    l.append('Reference value')
    y = axs[row, 0].get_position().y1 + 0.068
    leg = fig.legend(h, l, loc='lower right', bbox_to_anchor=(axs[row, 2].get_position().x1, y), ncol=len(h),
                     frameon=True, fancybox=False, framealpha=1, edgecolor=BLACK, handlelength=2.6,
                     columnspacing=1.6, borderpad=0.4, borderaxespad=0)
    leg.get_frame().set_linewidth(0.6)

# key to the circled numbers: a framed box centered under the top row
STEPS = ['Faster, more collisions', r'$\lambda$ at its highest', 'Slower, fewer collisions',
         r'$\lambda$ falls']
renderer = fig.canvas.get_renderer()
W, H = fig.get_window_extent(renderer).width, fig.get_window_extent(renderer).height
y_key = axs[0, 0].get_position().y0 - 0.118
items = [fig.text(0, y_key, 'Steps of one cycle, on the mean:', fontsize=6.5, ha='left', va='center')]
for n, label in enumerate(STEPS, start=1):
    items.append(fig.text(0, y_key, str(n), fontsize=6.5, fontweight='bold', ha='left', va='center',
                          bbox=dict(boxstyle='circle,pad=0.18', fc='white', ec=BLACK, lw=0.6)))
    items.append(fig.text(0, y_key, label, fontsize=6.5, ha='left', va='center'))
gaps = [0.014] + [0.008, 0.024] * len(STEPS)
widths = [it.get_window_extent(renderer).width / W for it in items]
total = sum(widths) + sum(gaps[:-1])
left, right = axs[0, 0].get_position().x0, axs[0, 2].get_position().x1
xk = (left + right) / 2 - total / 2
for it, w, g in zip(items, widths, gaps):
    it.set_x(xk)
    xk += w + g
pad_x, half_h = 0.008, 0.026
fig.add_artist(plt.Rectangle(((left + right) / 2 - total / 2 - pad_x, y_key - half_h), total + 2 * pad_x, 2 * half_h,
                             transform=fig.transFigure, fill=False, ec=BLACK, lw=0.6))

fig.savefig('figs/figS23_training.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig('figs/figS23_training.png', bbox_inches='tight', pad_inches=0.02, dpi=200)
print('saved figs/figS23_training.pdf')
