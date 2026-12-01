"""Constrained PPO (s23_constrained_ppo.py): test on the paper's 2,000 test scenarios (seeds 10,000+), h = 0.2.

For each run it tests the start network (imitation), the constrained network with the best validation return (in its
better mode), and the last constrained network (sampled). It also applies the paper's selection rule: the run keeps
whichever of the start and the constrained network has the higher validation return, in its better mode.
Writes out/S23_test_episodes.csv and out/S23_test_summary.csv. Usage: python s23_test.py
"""
import sys, json, glob, time
sys.path.insert(0, '.')
from v6core import *

torch.set_num_threads(1)
ck = torch.load('models/predictor_env4480df20_v6e447b6bc.pt', map_location='cpu', weights_only=False)
predictor = IntentPredictor(ck['state'], ck['temp'], ck['win'])
H, N = 0.2, 2000


def net(state):
    m = LSTMActorCritic(11, 128, 3).to(device); m.load_state_dict(state); m.eval(); return m


def test(model, mode):
    return evaluate6(policy_for(model, mode), H, True, predictor, N, 10_000)


if __name__ == '__main__':
    rows, eps = [], []
    for f in sorted(glob.glob('out/S23_*_run[0-9].json')):
        r = json.load(open(f)); arm, run = r['arm'], r['run']
        ck23 = torch.load(f"models_s23/{arm}_run{run}.pt", map_location='cpu', weights_only=False)
        best_u, last_u = r['best']['update'], r['final']['update']
        best_mode = 'sampled' if r['best']['ret'] >= r['best_greedy']['ret'] else 'greedy'
        best_val = max(r['best']['ret'], r['best_greedy']['ret'])
        cands = {'best': (net(ck23['ckpts'][best_u]), best_mode, best_val), 'last': (net(ck23['ckpts'][last_u]), 'sampled', r['final']['ret'])}
        if arm == 'imit':
            m0, c0 = load_v6(f'models/PPOV2Xintention_run{run}.pt')
            sv = r['start_val']; smode = 'sampled' if sv['sampled']['ret'] >= sv['greedy']['ret'] else 'greedy'
            cands['start'] = (m0, c0['extra']['mode'], max(sv['sampled']['ret'], sv['greedy']['ret']))
        for name, (m, mode, vret) in cands.items():
            t0 = time.time(); df = test(m, mode); df['arm'], df['run'], df['net'] = arm, run, name; eps.append(df)
            s = summarize(df); rows.append(dict(arm=arm, run=run, net=name, mode=mode, val_return=vret, **s))
            print(f"{arm} run {run} {name:5s} ({mode}): {s['collision_pct']:.2f}% collisions, {s['time_to_pass_s']:.2f} s, "
                  f"braking {s['brake_share_pct']:.1f}%, val {vret:.2f}  ({time.time()-t0:.0f} s)", flush=True)
        if arm == 'imit':
            keep = 'best' if cands['best'][2] > cands['start'][2] else 'start'
            rows.append(dict(arm=arm, run=run, net='selected', mode=keep))
            print(f"  paper's selection keeps: {keep}", flush=True)
        pd.concat(eps).to_csv('out/S23_test_episodes.csv', index=False); pd.DataFrame(rows).to_csv('out/S23_test_summary.csv', index=False)
