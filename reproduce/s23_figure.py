"""Trade-off of time to pass against collision rate on the 2,000 test scenarios (h = 0.2): the rule at several
thresholds, the oracle rule, the floor alone, the paper's RL + V2X runs (imitation networks), and the constrained PPO
networks that validation selected (the paper's rule: the higher validation return of the start and the best
constrained checkpoint). Output: figs/figS23_tradeoff.pdf. Usage: python s23_figure.py
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'Liberation Sans', 'mathtext.fontset': 'stix', 'font.size': 7,
                     'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
RED, PINK, BLUE, ORANGE, DGRAY, LGRAY = '#d62728', '#ed9e9e', '#1f5fbf', '#f28e00', '#555555', '#a6a6a6'

fr = pd.read_csv('out/S23_rule_frontier.csv'); summ = pd.read_csv('out/S23_test_summary.csv')
t0 = pd.read_csv('out/T0_nominal_check_summary.csv')
rules = fr[fr.policy.str.startswith('rule')].copy(); rules['tau'] = rules.policy.str.split('=').str[1].astype(float)
orc = fr[fr.policy == 'oracle rule'].iloc[0]
floor = t0[t0.policy == 'Car alone (safety floor)'].iloc[0]
start = summ[(summ.arm == 'imit') & (summ.net == 'start')].sort_values('run')
keep = summ[(summ.arm == 'imit') & (summ.net == 'selected')].set_index('run')['mode']
best = pd.concat([summ[(summ.arm == 'imit') & (summ.run == r) & (summ.net == keep[r])] for r in sorted(keep.index)])
scr = summ[(summ.arm == 'scratch') & (summ.net == 'best')]

fig, ax = plt.subplots(figsize=(3.5, 1.85))
ax.plot(rules.collision_pct, rules.time_to_pass_s, '-o', color=DGRAY, ms=2.5, lw=0.8, zorder=2, label=r'Rule, $\tau$ = 0 to 0.3')
for _, r in rules.iterrows():
    off = {0.0: (4, 1), 0.3: (4, -5)}
    if r.tau in off:
        ax.annotate(rf'$\tau$ = {r.tau:g}', (r.collision_pct, r.time_to_pass_s), xytext=off[r.tau], textcoords='offset points', fontsize=5.5, color=DGRAY)
c = rules[rules.tau == 0.05].iloc[0]
ax.scatter(c.collision_pct, c.time_to_pass_s, s=22, facecolor='none', edgecolor='k', lw=0.9, zorder=4, label=r'Calibrated rule ($\tau^{*}$ = 0.05)')
for (_, a), (_, b) in zip(start.iterrows(), best.iterrows()):
    if b.net == 'start':
        continue
    ax.annotate('', (b.collision_pct, b.time_to_pass_s), (a.collision_pct, a.time_to_pass_s),
                arrowprops=dict(arrowstyle='->', color=PINK, lw=0.6, shrinkA=2.5, shrinkB=2.5), zorder=1)
ax.scatter(start.collision_pct, start.time_to_pass_s, s=12, facecolor='white', edgecolor=RED, lw=0.8, zorder=3, label='RL + V2X, imitation network (5 runs)')
ax.scatter(best.collision_pct, best.time_to_pass_s, s=12, color=RED, zorder=3, label='RL + V2X, after constrained PPO (5 runs)')
ax.scatter(scr.collision_pct, scr.time_to_pass_s, s=14, marker='^', color=PINK, edgecolor=RED, lw=0.5, zorder=3, label='Constrained PPO, random weights (2 runs)')
ax.scatter(orc.collision_pct, orc.time_to_pass_s, s=40, marker='*', color=BLUE, zorder=4, label='Oracle rule')
ax.scatter(floor.collision_pct, floor.time_to_pass_s, s=12, marker='s', color=LGRAY, zorder=3, label='Floor alone')
ax.set_xlabel('Collision rate (%)'); ax.set_ylabel('Mean time to pass (sec)')
ax.set_xlim(-0.05, 1.55); ax.set_ylim(5.8, 10.6)
ax.grid(color='0.9', lw=0.5, zorder=0); ax.set_axisbelow(True)
ax.legend(loc='upper right', frameon=False, handlelength=1.2, borderaxespad=0.2)
fig.savefig('figs/figS23_tradeoff.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig('figs/figS23_tradeoff.png', bbox_inches='tight', pad_inches=0.02, dpi=300)
print('saved figs/figS23_tradeoff.pdf')
