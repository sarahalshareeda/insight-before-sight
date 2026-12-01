"""Constrained PPO (S23): pooled test results and paired statistics against the rule and the imitation start.

Reads out/S23_test_*_run*_{episodes,summary}.csv (s23_test.py) and out/T0_nominal_check_episodes.csv (the paper's
nominal test, h = 0.2). Tests follow the paper: exact McNemar per run, sign-flip test on the per-scenario mean of the
runs (2e5 flips), 95% bootstrap intervals for time differences (2,000 resamples over scenarios).
Writes out/S23_test_summary.csv, out/S23_test_episodes.csv and out/S23_stats.csv. Usage: python s23_analyze.py
"""
import sys, glob
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from v6core import mcnemar_exact, clopper_pearson

RNG = np.random.default_rng(0)
RULE, RULE0, START = 'Rule: V2X intention > 0.05', 'Rule: brake for every approaching pedestrian', 'PPO + V2X intention'


def sign_flip(d, flips=200_000):
    """Two-sided sign-flip test of mean(d) = 0, d = per-scenario differences."""
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum()); hits = 0
    for _ in range(flips // 10_000):
        s = RNG.choice([-1.0, 1.0], size=(10_000, len(d)))
        hits += int((np.abs(s @ d) >= obs - 1e-12).sum())
    return (hits + 1) / (flips + 1)


def time_diff(ta, pa, tb, pb, n_boot=2_000):
    """Mean time to pass of A minus B (passed episodes only), with a 95% bootstrap interval over scenarios.
    ta, tb: (runs, scenarios) times; pa, pb: same-shape passed masks."""
    def stat(idx):
        a = np.nanmean(np.where(pa[:, idx], ta[:, idx], np.nan)); b = np.nanmean(np.where(pb[:, idx], tb[:, idx], np.nan))
        return a - b
    n = ta.shape[1]; obs = stat(np.arange(n))
    boots = [stat(RNG.integers(0, n, n)) for _ in range(n_boot)]
    return obs, *np.percentile(boots, [2.5, 97.5])


def matrix(df, col):
    """(runs, scenarios) array of a column, scenarios sorted by ep."""
    return np.stack([g.sort_values('ep')[col].to_numpy() for _, g in df.groupby('run')])


if __name__ == '__main__':
    summ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('out/S23_test_*_run*_summary.csv'))], ignore_index=True)
    if 'update' not in summ:  # older summaries: take the checkpoint numbers from the training records
        import json
        rec = {(r['arm'], r['run']): r for r in (json.load(open(f)) for f in glob.glob('out/S23_*_run[0-9].json'))}
        summ.insert(3, 'update', [{'best': rec[(a, r)]['best']['update'], 'last': rec[(a, r)]['final']['update'], 'start': 0}.get(n)
                                  for a, r, n in zip(summ.arm, summ.run, summ.net)])
    eps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('out/S23_test_*_run*_episodes.csv'))], ignore_index=True)
    t0 = pd.read_csv('out/T0_nominal_check_episodes.csv')

    # Check: the start network reproduces the paper's nominal test of PPO + V2X intention.
    for run in range(5):
        a = eps[(eps.arm == 'imit') & (eps.run == run) & (eps.net == 'start')].sort_values('ep')
        b = t0[(t0.policy == START) & (t0.run == run)].sort_values('ep')
        if len(a):
            same = (a.collision.to_numpy() == b.collision.to_numpy()).all() and np.allclose(a.time.to_numpy(), b.time.to_numpy())
            print(f"start run {run} reproduces T0: {same}")

    # The paper's selection: start or best, whichever has the higher validation return.
    sel = summ[summ.net == 'selected'][['run', 'mode']].rename(columns={'mode': 'keep'})
    picked = []
    for _, s in sel.iterrows():
        e = eps[(eps.arm == 'imit') & (eps.run == s.run) & (eps.net == s.keep)].copy(); e['net'] = 'selected'; picked.append(e)
    eps = pd.concat([eps] + picked, ignore_index=True)
    eps.to_csv('out/S23_test_episodes.csv', index=False); summ.to_csv('out/S23_test_summary.csv', index=False)

    rule = t0[t0.policy == RULE].sort_values('ep'); rule0 = t0[t0.policy == RULE0].sort_values('ep')
    start = t0[t0.policy == START]
    groups = [('imit', 'start'), ('imit', 'selected'), ('imit', 'best'), ('imit', 'last'), ('scratch', 'best'), ('scratch', 'last')]
    rows = []
    for arm, name in groups:
        g = eps[(eps.arm == arm) & (eps.net == name)]
        if g.run.nunique() == 0:
            continue
        C, T, P = matrix(g, 'collision').astype(float), matrix(g, 'time'), matrix(g, 'passed')
        per_run = C.mean(1) * 100; times = [np.nanmean(np.where(P[r], T[r], np.nan)) for r in range(len(T))]
        k, n = int(C.sum()), C.size; lo, hi = clopper_pearson(k, n)
        row = dict(arm=arm, net=name, runs=len(C), coll_pct_mean=per_run.mean(), coll_pct_sd=per_run.std(ddof=1) if len(C) > 1 else 0,
                   coll_per_run=' '.join(f'{x:.2f}' for x in per_run), pooled=f'{k}/{n}', pooled_ci=f'{100*lo:.2f}-{100*hi:.2f}',
                   time_mean=np.mean(times), time_sd=np.std(times, ddof=1) if len(C) > 1 else 0,
                   brake_pct=100 * g.brake_share.mean())
        for ref_name, ref in (('rule', rule), ('rule0', rule0)):
            rc = ref.collision.to_numpy().astype(float)
            row[f'p_signflip_vs_{ref_name}'] = sign_flip(C.mean(0) - rc)
            d, l, h = time_diff(T, P, ref.time.to_numpy()[None], ref.passed.to_numpy()[None])
            row[f'dtime_vs_{ref_name}'] = f'{d:+.2f} [{l:+.2f}, {h:+.2f}]'
        if arm == 'imit' and name != 'start':
            S = np.stack([start[start.run == r].sort_values('ep').collision.to_numpy() for r in sorted(g.run.unique())]).astype(float)
            ST = np.stack([start[start.run == r].sort_values('ep').time.to_numpy() for r in sorted(g.run.unique())])
            SP = np.stack([start[start.run == r].sort_values('ep').passed.to_numpy() for r in sorted(g.run.unique())])
            row['p_signflip_vs_start'] = sign_flip((C - S).mean(0))
            row['mcnemar_vs_start'] = ' '.join(f'{a}/{b}:{p:.2g}' for a, b, p in (mcnemar_exact(C[r], S[r]) for r in range(len(C))))
            d, l, h = time_diff(T, P, ST, SP); row['dtime_vs_start'] = f'{d:+.2f} [{l:+.2f}, {h:+.2f}]'
        rows.append(row)
    st = pd.DataFrame(rows); st.to_csv('out/S23_stats.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(st.drop(columns=['coll_per_run']).to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    print(st[['arm', 'net', 'coll_per_run']].to_string(index=False))
    print('\nPer run:')
    print(summ[summ.net != 'selected'][['arm', 'run', 'net', 'update', 'mode', 'val_return', 'collisions', 'collision_pct',
                                        'time_to_pass_s', 'brake_share_pct']].to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print(summ[summ.net == 'selected'][['arm', 'run', 'mode']].rename(columns={'mode': 'kept'}).to_string(index=False))

    # Each network against the rule and the oracle rule (exact McNemar, time difference with a bootstrap interval).
    orc = pd.read_csv('out/T6_defensive_episodes.csv'); orc = orc[orc.policy.str.contains('oracle')].sort_values('ep')
    print('\nEach network against the rule and the oracle rule:')
    sel_eps = eps[eps.net == 'selected']
    for (arm, run, name), g in eps[eps.net.isin(['best', 'selected'])].groupby(['arm', 'run', 'net']):
        g = g.sort_values('ep'); out = f'{arm} run {run} {name:8s}: {int(g.collision.sum())} collisions, {g[g.passed].time.mean():.2f} s'
        for ref_name, ref in (('rule', rule), ('oracle', orc)):
            n10, n01, p = mcnemar_exact(g.collision.to_numpy(), ref.collision.to_numpy())
            d, l, h = time_diff(g.time.to_numpy()[None], g.passed.to_numpy()[None], ref.time.to_numpy()[None], ref.passed.to_numpy()[None])
            out += f' | vs {ref_name} {n10}/{n01} p={p:.2f}, {d:+.2f} s [{l:+.2f}, {h:+.2f}]'
        print(out)
