"""Constrained PPO (PPO-Lagrangian) for the RL + V2X agent.

The reward keeps every term of the paper except the collision penalty. A collision instead gives a cost of 1, and the
policy maximizes the advantage A_r - lam * A_c. The multiplier lam is updated by dual ascent in log space so that the
collision rate of the training episodes (moving average over about 2,500 episodes) stays at the limit d. lam starts at
500, the weight of the paper, so the first update optimizes the paper's reward. Two critics (reward and cost) receive
the 11 inputs of the agent plus the true pedestrian state, as in S2.2; the actor keeps its 11 inputs.

Arms:
  imit     start from the selected network of run r (the imitation network), 600,000 decisions, lr 1e-4,
           entropy 0.01 to 0.001, as in the fine-tuning of the paper.
  scratch  random weights (seed r), 1,200,000 decisions, lr 3e-4, entropy 0.05 to 0.005, as in the paper's PPO.
Limit d = 0.3%, the collision rate of the imitation network in its first 2 x 10^4 fine-tuning decisions (paper, III-B).
Validation every 40 updates on the 1,000 validation scenarios: paper return (500 per collision), collisions, time.

Usage: python s23_constrained_ppo.py imit 2      python s23_constrained_ppo.py scratch 0      [--smoke]
"""
import sys, copy, time, json
sys.path.insert(0, '.')
from v6core import *

torch.set_num_threads(1)
ck = torch.load('models/predictor_env4480df20_v6e447b6bc.pt', map_location='cpu', weights_only=False)
predictor = IntentPredictor(ck['state'], ck['temp'], ck['win'])
H, LIMIT, C_COLL = 0.2, 0.003, 500.0
assert ENV6.r_collision == -C_COLL
base = PPOConfig(reward_scale=0.02, val_episodes=1000, val_every=40, total_frames=1_200_000)
ARMS = {'imit': replace(base, lr=1e-4, ent_start=0.01, ent_end=0.001, total_frames=600_000),
        'scratch': replace(base, lr=3e-4, ent_start=0.05, ent_end=0.005, total_frames=1_200_000)}
STATES = ['approach', 'cross', 'wait', 'back', 'hes_stop', 'hes_step', 'done']
DUAL_LR, EMA = 0.02, 0.97                      # log-space step per update; decay of the collision counts
LAM_MIN, LAM_MAX = 25.0, 10_000.0              # seconds of delay per collision


def priv(env):
    """True pedestrian state, scaled like the agent inputs (7 values), as in S2.2."""
    st = STATES.index(env.ped_state) / (len(STATES) - 1) if env.ped_state in STATES else 1.0
    return np.array([float(env.distracted), (env.xp - env._curb()) / 10.0, env.sp / 1.5, st,
                     getattr(env, 'ped_timer', 0.0) / 2.0, float(env._conflict(perceived=False)), float(env._visible())], np.float32)


def validate(model, mode, episodes=1000, seed0=50_000):
    """Paper return (with the 500 collision penalty), collisions, and mean time to pass on the validation scenarios."""
    env = V6Env(H, v2x=True, predictor=predictor); pol = policy_for(model, mode); total, coll, times = 0.0, 0, []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed0 + ep); done = False
        pol.reset(seed0 + ep) if isinstance(pol, SampledPolicy) else pol.reset()
        while not done:
            o, r, te, tr, info = env.step(pol(env, o)); total += r; done = te or tr
        coll += int(info['collision'])
        if info['passed']:
            times.append(info['t'])
    return dict(ret=total / episodes, collisions=coll, time=float(np.mean(times)))


def train(arm, run, smoke=False):
    pc = ARMS[arm]
    if smoke:
        pc = replace(pc, total_frames=2048 * 6, val_every=3, val_episodes=50)
    torch.manual_seed(run); np.random.seed(run)
    if arm == 'imit':
        m0, c0 = load_v6(f'models/PPOV2Xintention_run{run}.pt'); mode0 = c0['extra']['mode']
        actor = copy.deepcopy(m0)
    else:
        m0, mode0 = None, None
        actor = LSTMActorCritic(11, pc.hidden, 3).to(device)
    actor.train()
    crit_r = LSTMActorCritic(11 + 7, pc.hidden, 3).to(device)
    crit_c = LSTMActorCritic(11 + 7, pc.hidden, 3).to(device)
    opt_a = torch.optim.Adam(actor.parameters(), lr=pc.lr)
    opt_c = torch.optim.Adam(list(crit_r.parameters()) + list(crit_c.parameters()), lr=pc.lr)
    N, T, L, Hd = pc.num_envs, pc.rollout, pc.seq_len, pc.hidden
    envs = [V6Env(H, v2x=True, predictor=predictor) for _ in range(N)]
    obs = np.stack([e.reset(seed=run * 1000 + i)[0] for i, e in enumerate(envs)])
    pv = np.stack([priv(e) for e in envs])
    ha, hr, hc = actor.init_hidden(N), crit_r.init_hidden(N), crit_c.init_hidden(N)
    start = torch.ones(N); n_updates = pc.total_frames // (N * T)
    vep = pc.val_episodes
    start_val = {md: validate(m0, md, vep) for md in ('greedy', 'sampled')} if m0 is not None else None
    log_lam = math.log(C_COLL); ne, nc = 0.0, 0.0
    best = dict(ret=-1e9); ckpts, curve = {}, []
    t0 = time.time()
    print(f'{arm} run {run}: start {mode0} validation {start_val}', flush=True)
    for u in range(n_updates):
        frac = max(1.0 - u / n_updates, 0.05)
        for g in opt_a.param_groups + opt_c.param_groups:
            g['lr'] = pc.lr * frac
        lam = math.exp(log_lam); lam_s = lam * pc.reward_scale
        B = {k: torch.zeros(T, N) for k in ('lp', 'r', 'c', 'd', 's')}
        B['o'], B['p'], B['a'] = torch.zeros(T, N, 11), torch.zeros(T, N, 7), torch.zeros(T, N, dtype=torch.long)
        B['vr'], B['vc'] = torch.zeros(T + 1, N), torch.zeros(T + 1, N)
        for k in ('ha', 'ca', 'hr', 'cr', 'hc', 'cc'):
            B[k] = torch.zeros(T, N, Hd)
        n_eps = n_coll = 0
        with torch.no_grad():
            for t in range(T):
                x = torch.as_tensor(obs); xp = torch.as_tensor(np.concatenate([obs, pv], 1), dtype=torch.float32)
                B['o'][t], B['p'][t], B['s'][t] = x, torch.as_tensor(pv), start
                B['ha'][t], B['ca'][t] = ha[0][0], ha[1][0]; B['hr'][t], B['cr'][t] = hr[0][0], hr[1][0]
                B['hc'][t], B['cc'][t] = hc[0][0], hc[1][0]
                lg, _, ha = actor(x.view(N, 1, 11), ha, start.view(N, 1))
                _, vr, hr = crit_r(xp.view(N, 1, 18), hr, start.view(N, 1))
                _, vc, hc = crit_c(xp.view(N, 1, 18), hc, start.view(N, 1))
                dist = Categorical(logits=lg[:, 0]); a = dist.sample()
                B['a'][t], B['lp'][t], B['vr'][t], B['vc'][t] = a, dist.log_prob(a), vr[:, 0], vc[:, 0]
                for i, e in enumerate(envs):
                    o, r, te, tr, info = e.step(int(a[i])); col = float(info['collision'])
                    B['r'][t, i] = (r + C_COLL * col) * pc.reward_scale; B['c'][t, i] = col
                    dn = te or tr; B['d'][t, i] = float(dn)
                    if dn:
                        n_eps += 1; n_coll += int(col); o, _ = e.reset()
                    start[i] = float(dn); obs[i] = o; pv[i] = priv(e)
            xp = torch.as_tensor(np.concatenate([obs, pv], 1), dtype=torch.float32)
            _, vr, _ = crit_r(xp.view(N, 1, 18), hr, start.view(N, 1)); B['vr'][T] = vr[:, 0]
            _, vc, _ = crit_c(xp.view(N, 1, 18), hc, start.view(N, 1)); B['vc'][T] = vc[:, 0]

        def gae(rew, val):
            adv = torch.zeros(T, N); last = torch.zeros(N)
            for t in reversed(range(T)):
                nt = 1.0 - B['d'][t]; delta = rew[t] + pc.gamma * val[t + 1] * nt - val[t]
                last = delta + pc.gamma * pc.lam * nt * last; adv[t] = last
            return adv, adv + val[:T]
        adv_r, ret_r = gae(B['r'], B['vr']); adv_c, ret_c = gae(B['c'], B['vc'])
        adv = adv_r - lam_s * adv_c
        S = T // L
        sq = lambda z: z[:S * L].transpose(0, 1).reshape(N * S, L, *z.shape[2:])
        h0s = lambda z: z[:S * L:L].transpose(0, 1).reshape(N * S, Hd)
        so, sp_, sa, slp, srr, src, sad, ss = map(sq, (B['o'], B['p'], B['a'], B['lp'], ret_r, ret_c, adv, B['s']))
        Ha, Ca, Hr, Cr, Hc, Cc = map(h0s, (B['ha'], B['ca'], B['hr'], B['cr'], B['hc'], B['cc']))
        ent = pc.ent_start + (pc.ent_end - pc.ent_start) * u / max(n_updates - 1, 1)
        critic_only = u < (30 if not smoke else 1)
        for _ in range(pc.epochs):
            perm = torch.randperm(N * S)
            for k in range(0, N * S, pc.batch_seqs):
                idx = perm[k:k + pc.batch_seqs]; xin = torch.cat([so[idx], sp_[idx]], -1)
                _, v1, _ = crit_r(xin, (Hr[idx].unsqueeze(0), Cr[idx].unsqueeze(0)), ss[idx])
                _, v2, _ = crit_c(xin, (Hc[idx].unsqueeze(0), Cc[idx].unsqueeze(0)), ss[idx])
                vf = (srr[idx] - v1).pow(2).mean() + (src[idx] - v2).pow(2).mean()
                opt_c.zero_grad(); (pc.vf_coef * vf).backward()
                nn.utils.clip_grad_norm_(list(crit_r.parameters()) + list(crit_c.parameters()), pc.max_grad); opt_c.step()
                if critic_only:
                    continue
                lg, _, _ = actor(so[idx], (Ha[idx].unsqueeze(0), Ca[idx].unsqueeze(0)), ss[idx])
                dist = Categorical(logits=lg); lp = dist.log_prob(sa[idx])
                am = sad[idx]; am = (am - am.mean()) / (am.std() + 1e-8)
                ratio = torch.exp(lp - slp[idx])
                pg = -torch.min(ratio * am, torch.clamp(ratio, 1 - pc.clip, 1 + pc.clip) * am).mean()
                loss = pg - ent * dist.entropy().mean()
                opt_a.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), pc.max_grad); opt_a.step()
        # dual ascent on the moving collision rate of the training episodes
        ne, nc = EMA * ne + n_eps, EMA * nc + n_coll
        rate = nc / max(ne, 1.0)
        if not critic_only:
            log_lam = min(max(log_lam + DUAL_LR * (rate - LIMIT) / LIMIT, math.log(LAM_MIN)), math.log(LAM_MAX))
        if (u + 1) % pc.val_every == 0 or u == n_updates - 1:
            v = validate(actor, 'sampled', vep)
            rec = dict(update=u + 1, lam=math.exp(log_lam), train_coll_pct=100 * rate, **v)
            curve.append(rec); ckpts[u + 1] = {k: w.detach().clone() for k, w in actor.state_dict().items()}
            print(f"  update {u+1}/{n_updates}: val return {v['ret']:.2f}, collisions {v['collisions']}, time {v['time']:.2f} s, "
                  f"lambda {math.exp(log_lam):.0f}, train collisions {100*rate:.2f}%  ({time.time()-t0:.0f} s)", flush=True)
            if v['ret'] > best['ret']:
                best = dict(rec)
    actor.load_state_dict(ckpts[best['update']])
    best_greedy = validate(actor, 'greedy', vep)
    res = dict(arm=arm, run=run, limit_pct=100 * LIMIT, start_mode=mode0, start_val=start_val, best=best,
               best_greedy=best_greedy, final=curve[-1], curve=curve, minutes=(time.time() - t0) / 60)
    tag = f'{arm}_run{run}' + ('_smoke' if smoke else '')
    torch.save(dict(ckpts=ckpts, hidden=pc.hidden, num_actions=3, extra=res), f'models_s23/{tag}.pt')
    json.dump(res, open(f'out/S23_{tag}.json', 'w'), indent=1)
    print('RESULT', json.dumps({k: v for k, v in res.items() if k != 'curve'}), flush=True)


if __name__ == '__main__':
    os.makedirs('models_s23', exist_ok=True)
    arm, run = sys.argv[1], int(sys.argv[2]); smoke = '--smoke' in sys.argv
    tag = f'{arm}_run{run}' + ('_smoke' if smoke else '')
    if not os.path.exists(f'out/S23_{tag}.json'):
        train(arm, run, smoke)
