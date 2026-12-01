"""Does the constrained agent from random weights use the intention? Test its selected networks with V2X switched off
(no message reaches the car) on the 2,000 test scenarios, h = 0.2. Writes out/S23_v2x_off.csv.
Usage: python s23_v2x_off.py scratch 0
"""
import sys, json
sys.path.insert(0, '.')
from v6core import *
torch.set_num_threads(1)
ck = torch.load('models/predictor_env4480df20_v6e447b6bc.pt', map_location='cpu', weights_only=False)
predictor = IntentPredictor(ck['state'], ck['temp'], ck['win'])
arm, run = sys.argv[1], int(sys.argv[2])
r = json.load(open(f'out/S23_{arm}_run{run}.json')); ck23 = torch.load(f'models_s23/{arm}_run{run}.pt', map_location='cpu', weights_only=False)
mode = 'sampled' if r['best']['ret'] >= r['best_greedy']['ret'] else 'greedy'
m = LSTMActorCritic(11, 128, 3).to(device); m.load_state_dict(ck23['ckpts'][r['best']['update']]); m.eval()
s = summarize(evaluate6(policy_for(m, mode), 0.2, False, predictor, 2000, 10_000))
row = dict(arm=arm, run=run, net='best', mode=mode, v2x=False, **s)
print(f"{arm} run {run} best ({mode}), V2X off: {s['collision_pct']:.2f}% collisions, {s['time_to_pass_s']:.2f} s, braking {s['brake_share_pct']:.1f}%", flush=True)
import os
f = 'out/S23_v2x_off.csv'; pd.DataFrame([row]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
