"""Does a constrained agent use the intention, or only the shared track? Test its best network with the intention input
held at its prior value, while the track and all other inputs stay as they are (2,000 test scenarios, h = 0.2).
Appends to out/S23_no_intention.csv. Usage: python s23_no_intention.py imit 4
"""
import sys, json, os
sys.path.insert(0, '.')
from v6core import *
torch.set_num_threads(1)
ck = torch.load('models/predictor_env4480df20_v6e447b6bc.pt', map_location='cpu', weights_only=False)
predictor = IntentPredictor(ck['state'], ck['temp'], ck['win'])


class PriorIntention(V6Env):
    def _obs(self):
        o = super()._obs(); o[7] = self.prior; return o


def run(policy, episodes=2000, seed0=10_000):
    env, rows = PriorIntention(0.2, v2x=True, predictor=predictor), []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        policy.reset(seed0 + ep) if isinstance(policy, SampledPolicy) else policy.reset()
        done = False; nb = na = 0
        while not done:
            a = policy(env, obs); nb += int(a == 2); na += 1
            obs, r, te, tr, info = env.step(a); done = te or tr
        rows.append(dict(ep=seed0 + ep, collision=bool(info["collision"]), passed=bool(info["passed"]), timeout=bool(info["time_limit"]),
                         near_miss=bool(info["near_miss"]), time=info["t"], min_dist=info["min_dist"], brake_share=nb / na,
                         distracted=bool(env.distracted)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    arm, r_ = sys.argv[1], int(sys.argv[2])
    r = json.load(open(f'out/S23_{arm}_run{r_}.json')); ck23 = torch.load(f'models_s23/{arm}_run{r_}.pt', map_location='cpu', weights_only=False)
    mode = 'sampled' if r['best']['ret'] >= r['best_greedy']['ret'] else 'greedy'
    m = LSTMActorCritic(11, 128, 3).to(device); m.load_state_dict(ck23['ckpts'][r['best']['update']]); m.eval()
    s = summarize(run(policy_for(m, mode)))
    print(f"{arm} run {r_} best ({mode}), intention at prior: {s['collision_pct']:.2f}% collisions, {s['time_to_pass_s']:.2f} s, "
          f"braking {s['brake_share_pct']:.1f}%", flush=True)
    f = 'out/S23_no_intention.csv'
    pd.DataFrame([dict(arm=arm, run=r_, net='best', mode=mode, intention='prior', **s)]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
