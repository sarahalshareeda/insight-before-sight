"""Constrained PPO under the paper's other tests: hesitation, channel faults, bursty loss, weaker cue, second set.

The constrained agent is the network that validation selected in each run: the constrained network in runs 0, 1, 3
and 4 (out/S23_faults_run*.csv, out/S23_test_episodes.csv) and the imitation network in run 2 (the paper's results).
It is compared with the paper's RL agent (imitation networks), the rule, and the RL agent without V2X. Tests: sign-flip
on the per-scenario mean over the runs (2e5 flips), 95% bootstrap intervals for time differences.
Writes out/S23_faults_stats.csv. Usage: python s23_faults_analyze.py
"""
import sys, glob
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from s23_analyze import sign_flip, time_diff

AG, RULE, NOV2X, FLOOR = 'PPO + V2X intention', 'Rule: V2X intention > 0.05', 'PPO, no V2X', 'Car alone (safety floor)'


def mat(df, col):
    return np.stack([g.sort_values('ep')[col].to_numpy() for _, g in df.groupby('run')]).astype(float)


def load():
    """Episodes of the paper's agent, the rule, and the constrained agent, keyed by (part, condition)."""
    v6 = pd.read_csv('data/episodes_v6.csv')
    paper = {}
    for h in (0.0, 0.2, 0.4, 0.6, 0.8):
        e = v6[v6.h == h]
        paper[('hesitation', f'h = {h}')] = {k: e[e.policy == p] for k, p in (('imit', AG), ('rule', RULE), ('nov2x', NOV2X), ('floor', FLOOR))}
    for part, f in (('T1', 'T1_faults'), ('T2', 'T2_bursty'), ('T3', 'T3_cue'), ('T4', 'T4_second_set')):
        e = pd.read_csv(f'out/{f}_episodes.csv')
        for c in e.condition.unique():
            if 'retrained' in c:
                continue
            g = e[e.condition == c]
            paper[(part, c)] = {'imit': g[g.policy == AG], 'rule': g[g.policy == RULE], 'floor': g[g.policy == FLOOR]}
    new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('out/S23_faults_run*_episodes.csv'))], ignore_index=True)
    nom = pd.read_csv('out/S23_test_episodes.csv'); nom = nom[(nom.arm == 'imit') & (nom.net == 'selected') & (nom.run != 2)]
    cons = {}
    for key, d in paper.items():
        part, cond = key
        c = nom if key == ('hesitation', 'h = 0.2') else new[(new.part == part) & (new.condition == cond)]
        run2 = d['imit'][d['imit'].run == 2]
        cons[key] = pd.concat([c[[x for x in c.columns if x in run2.columns]], run2], ignore_index=True)
    return paper, cons


if __name__ == '__main__':
    paper, cons = load()
    nominal = cons[('hesitation', 'h = 0.2')]
    rows = []
    for key, d in paper.items():
        part, cond = key
        C, Pc, Tc = mat(cons[key], 'collision'), mat(cons[key], 'passed').astype(bool), mat(cons[key], 'time')
        I, Pi, Ti = mat(d['imit'], 'collision'), mat(d['imit'], 'passed').astype(bool), mat(d['imit'], 'time')
        if C.shape[0] != 5:
            print('missing runs for', key, C.shape); continue
        tc = [Tc[r][Pc[r]].mean() for r in range(5)]; ti = [Ti[r][Pi[r]].mean() for r in range(5)]
        row = dict(part=part, condition=cond,
                   cons_coll=100 * C.mean(), cons_sd=100 * C.mean(1).std(ddof=1), cons_runs=' '.join(f'{100*x:.2f}' for x in C.mean(1)),
                   cons_time=np.mean(tc), cons_brake=100 * cons[key].brake_share.mean(),
                   imit_coll=100 * I.mean(), imit_sd=100 * I.mean(1).std(ddof=1), imit_time=np.mean(ti),
                   imit_brake=100 * d['imit'].brake_share.mean(),
                   p_cons_vs_imit=sign_flip((C - I).mean(0)))
        d_, l, h = time_diff(Tc, Pc, Ti, Pi); row['dtime_cons_vs_imit'] = f'{d_:+.2f} [{l:+.2f}, {h:+.2f}]'
        if len(d.get('rule', [])):
            R = d['rule'].sort_values('ep')
            row.update(rule_coll=100 * R.collision.mean(), rule_time=R[R.passed].time.mean(),
                       p_cons_vs_rule=sign_flip(C.mean(0) - R.collision.to_numpy()),
                       p_imit_vs_rule=sign_flip(I.mean(0) - R.collision.to_numpy()))
            d_, l, h = time_diff(Tc, Pc, R.time.to_numpy()[None], R.passed.to_numpy()[None]); row['dtime_cons_vs_rule'] = f'{d_:+.2f} [{l:+.2f}, {h:+.2f}]'
        if part in ('T1', 'T2', 'T3'):        # against the same agent on the nominal channel
            N_ = mat(nominal, 'collision'); row['p_cons_vs_nominal'] = sign_flip((C - N_).mean(0))
        rows.append(row)
    st = pd.DataFrame(rows); st.to_csv('out/S23_faults_stats.csv', index=False)
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30)
    print(st.drop(columns=['cons_runs']).to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    print(st[['part', 'condition', 'cons_runs']].to_string(index=False))

    # RSU failure: the constrained agent against the agent without V2X, the rule, and the floor, over both scenario sets.
    v6 = pd.read_csv('data/episodes_v6.csv'); nov = v6[(v6.h == 0.2) & (v6.policy == NOV2X)]
    C1 = mat(cons[('T1', 'RSU down')], 'collision'); I1 = mat(paper[('T1', 'RSU down')]['imit'], 'collision')
    print(f"\nRSU down, set 1: constrained {100*C1.mean():.2f}%, imitation {100*I1.mean():.2f}%, no V2X {100*nov.collision.mean():.2f}% "
          f"(constrained vs no V2X p = {sign_flip(C1.mean(0) - mat(nov, 'collision').mean(0)):.3g})")
    C2 = mat(cons[('T4', 'RSU down')], 'collision')
    R1 = paper[('T1', 'RSU down')]['rule'].sort_values('ep').collision.to_numpy().astype(float)
    R2 = paper[('T4', 'RSU down')]['rule'].sort_values('ep').collision.to_numpy().astype(float)
    F1 = v6[(v6.h == 0.2) & (v6.policy == FLOOR)].sort_values('ep').collision.to_numpy().astype(float)
    F2 = paper[('T4', 'RSU down')]['floor'].sort_values('ep').collision.to_numpy().astype(float)
    Cb, Rb, Fb = np.concatenate([C1.mean(0), C2.mean(0)]), np.concatenate([R1, R2]), np.concatenate([F1, F2])
    Ib = np.concatenate([I1.mean(0), mat(paper[('T4', 'RSU down')]['imit'], 'collision').mean(0)])
    print(f"RSU down, both sets: constrained {100*Cb.mean():.2f}%, imitation {100*Ib.mean():.2f}%, rule {100*Rb.mean():.2f}%, floor {100*Fb.mean():.2f}%")
    print(f"  constrained vs rule p = {sign_flip(Cb - Rb):.3g}, vs floor p = {sign_flip(Cb - Fb):.3g}, vs imitation p = {sign_flip(Cb - Ib):.3g}")
