"""The rule's trade-off on the 2,000 test scenarios at h = 0.2: RiskRule(tau) for several thresholds, and the oracle rule.
Descriptive only: tau* = 0.05 was fixed on the calibration scenarios, not here. Writes out/S23_rule_frontier.csv.
Usage: python s23_rule_frontier.py
"""
import sys
sys.path.insert(0, '.')
from v6core import *

torch.set_num_threads(1)
ck = torch.load('models/predictor_env4480df20_v6e447b6bc.pt', map_location='cpu', weights_only=False)
predictor = IntentPredictor(ck['state'], ck['temp'], ck['win'])

if __name__ == '__main__':
    rows = []
    for tau in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
        s = summarize(evaluate6(RiskRule(tau), 0.2, True, predictor, 2000, 10_000))
        rows.append(dict(policy=f'rule tau={tau}', **s)); print(rows[-1]['policy'], f"{s['collision_pct']:.2f}%", f"{s['time_to_pass_s']:.2f} s", flush=True)
    s = summarize(evaluate6(RiskRule(0.05, oracle=True), 0.2, True, predictor, 2000, 10_000))
    rows.append(dict(policy='oracle rule', **s)); print('oracle', f"{s['collision_pct']:.2f}%", f"{s['time_to_pass_s']:.2f} s")
    pd.DataFrame(rows).to_csv('out/S23_rule_frontier.csv', index=False)
