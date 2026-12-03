"""Constrained PPO: the paper's other tests for the networks that validation selected after fine-tuning under the
collision limit (runs 0, 1, 3 and 4; validation kept the imitation network in run 2, whose results are already in
T1 to T4 and data/episodes_v6.csv).

For one run it tests, on 2,000 scenarios each: the hesitation levels h = 0, 0.4, 0.6 and 0.8 (seeds 10,000+, nominal
channel); the channel faults of T1; the bursty loss of T2; the weaker cue of T3 with the trained predictor; and the
second scenario set of T4 (seeds 40,000+, nominal and RSU down). It also writes the decision log of T7 and, for run 4,
the replay of scenario 10,798 of T5. Each evaluation is cached in out/s23_cache, so a stopped run resumes.
Writes out/S23_faults_run{r}_{episodes,summary}.csv, out/S23_T7_decisions_run{r}.csv and out/S23_T5_trace_run4.csv.
Usage: python s23_faults.py 0
"""
import sys, json, os, time
sys.path.insert(0, '.')
from rerun_tests import (V6Env, BurstyEnv, run_env, trace, _conflict_est, predictor, FAULTS, BURSTS, VC, H, N, TAU_STAR,
                         RiskRule, SampledPolicy, LSTMActorCritic, policy_for, summarize, device, replace, torch, pd)

CACHE = 'out/s23_cache'
os.makedirs(CACHE, exist_ok=True)


def selected_network(run):
    """The network that validation kept after constrained fine-tuning, in its better mode."""
    r = json.load(open(f'out/S23_imit_run{run}.json'))
    summ = pd.read_csv('out/S23_test_summary.csv')
    keep = summ[(summ.arm == 'imit') & (summ.run == run) & (summ.net == 'selected')]['mode'].iloc[0]
    if keep != 'best':
        return None, None
    ck = torch.load(f'models_s23/imit_run{run}.pt', map_location='cpu', weights_only=False)
    m = LSTMActorCritic(11, 128, 3).to(device); m.load_state_dict(ck['ckpts'][r['best']['update']]); m.eval()
    mode = 'sampled' if r['best']['ret'] >= r['best_greedy']['ret'] else 'greedy'
    return m, mode


def conditions():
    for h in (0.0, 0.4, 0.6, 0.8):
        yield 'hesitation', f'h = {h}', h, lambda h=h: (V6Env(h, v2x=True, predictor=predictor), 10_000)
    for lab, kw in FAULTS:
        yield 'T1', lab, H, lambda kw=kw: (V6Env(H, v2x=True, predictor=predictor, vcfg=replace(VC, **kw)), 10_000)
    for L, B in BURSTS:
        yield 'T2', f'bursty {int(L*100)}% loss, {B} s bursts', H, \
            lambda L=L, B=B: (BurstyEnv(H, L, B, v2x=True, predictor=predictor, vcfg=VC), 10_000)
    for beta in (0.85, 1.0):
        yield 'T3', f'beta = {beta}, trained predictor', H, \
            lambda beta=beta: (V6Env(H, v2x=True, predictor=predictor, vcfg=replace(VC, appraise_factor=beta)), 10_000)
    for lab, kw in (('nominal', {}), ('RSU down', dict(v2x_loss=1.0))):
        yield 'T4', lab, H, lambda kw=kw: (V6Env(H, v2x=True, predictor=predictor, vcfg=replace(VC, **kw)), 40_000)


def decisions(run, pol):
    """T7: the decision log at h = 0.2, with the same fields as the paper's log."""
    rows, ref = [], RiskRule(TAU_STAR)
    env = V6Env(H, v2x=True, predictor=predictor)
    for ep in range(N):
        obs, _ = env.reset(seed=10_000 + ep)
        pol.reset(10_000 + ep) if isinstance(pol, SampledPolicy) else pol.reset()
        done = False
        while not done:
            a = pol(env, obs)
            if env.est is not None and env.est[0] >= env.cfg.xc - env.cfg.road_half:
                x, vx = env.est
                rows.append(dict(agent='RL + V2X, collision limit', run=run, ep=10_000 + ep, t=round(env.t * env.cfg.dt, 1),
                                 gap=env._front_gap(), speed=env.sv, ped_from_road=x - (env.cfg.xc + env.cfg.road_half),
                                 ped_vx=vx, p_used=env.p_used, visible=bool(env._visible()), conflict=bool(_conflict_est(env)),
                                 distracted=bool(env.distracted), action=a, rule_action=ref(env, None)))
            obs, r, te, tr, info = env.step(a); done = te or tr
    pd.DataFrame(rows).to_csv(f'out/S23_T7_decisions_run{run}.csv', index=False)


if __name__ == '__main__':
    run = int(sys.argv[1])
    m, mode = selected_network(run)
    if m is None:
        sys.exit(f'run {run}: validation kept the imitation network; its results are in T1 to T4')
    eps, rows = [], []
    for part, cond, h, make in conditions():
        path = f"{CACHE}/run{run}__{part}__{''.join(c if c.isalnum() else '_' for c in cond)}.csv"
        t0 = time.time()
        if os.path.exists(path):
            df = pd.read_csv(path)
        else:
            env, seed0 = make(); df = run_env(env, policy_for(m, mode), N, seed0)
            df.to_csv(path + '.tmp', index=False); os.replace(path + '.tmp', path)
        s = summarize(df); d = df.copy(); d['part'], d['condition'], d['h'], d['run'] = part, cond, h, run; eps.append(d)
        rows.append(dict(part=part, condition=cond, h=h, run=run, mode=mode, **s))
        print(f"run {run} | {part} | {cond:28s} | {s['collision_pct']:.2f}% | {s['time_to_pass_s']:.2f} s | "
              f"brake {s['brake_share_pct']:.1f}% ({time.time() - t0:.0f} s)", flush=True)
    pd.concat(eps).to_csv(f'out/S23_faults_run{run}_episodes.csv', index=False)
    pd.DataFrame(rows).to_csv(f'out/S23_faults_run{run}_summary.csv', index=False)
    if not os.path.exists(f'out/S23_T7_decisions_run{run}.csv'):
        t0 = time.time(); decisions(run, policy_for(m, mode)); print(f'run {run} | T7 decision log ({time.time() - t0:.0f} s)', flush=True)
    if run == 4:
        seed = 10_798; pol = policy_for(m, mode); pol.reset(seed) if isinstance(pol, SampledPolicy) else pol.reset()
        tr, info = trace(V6Env(H, v2x=True, predictor=predictor), lambda e, o: pol(e, o), seed)
        tr['agent'] = 'RL + V2X, collision limit, run 4'; tr.to_csv('out/S23_T5_trace_run4.csv', index=False)
        print(f"run 4 | T5 replay of scenario {seed}: collision {info['collision']}, passed {info['passed']}, t {info['t']}", flush=True)
