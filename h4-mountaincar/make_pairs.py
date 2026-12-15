"""Step 2: sample segments, compute G, dV, regret score; print pair-type distribution; write test set."""
import numpy as np, json, itertools, random, sys
from mc_env import *
rng = random.Random(0)
nxt, goal = build(); V, Q = solve(nxt, goal)
K = 4  # segment length
def rollout_policy(kind, s, eps):
    if kind == "rand" or rng.random() < eps: return rng.randrange(3)
    return int(Q[s].argmax())
segs = []
for ep in range(1500):
    kind, eps = rng.choice([("opt", 0.0), ("opt", 0.2), ("opt", 0.5), ("rand", 1.0)])
    p0 = rng.uniform(-0.7, -0.3); s = np.ravel_multi_index(to_bin(p0, 0.0), (NP, NV))
    traj = [s]; acts = []; rew = []; done = False
    for t in range(120):
        a = rollout_policy(kind, s, eps); acts.append(a)
        rew.append(-1); 
        if goal[s, a]: done = True; break
        s = nxt[s, a]; traj.append(s)
    for st in range(0, len(acts) - K + 1, 3):
        a_ = acts[st:st + K]; ss = traj[st:st + K + 1]
        if len(ss) < K + 1: continue
        G = -K; dV = V[ss[-1]] - V[ss[0]]
        segs.append(dict(states=[int(x) for x in ss], acts=a_, G=G, dV=float(dV), R=G + float(dV), kind=kind, eps=eps))
print("segments:", len(segs))
# dedupe
seen = set(); u = []
for s in segs:
    k = (tuple(s["states"]), tuple(s["acts"]))
    if k not in seen: seen.add(k); u.append(s)
segs = u; print("unique:", len(segs))
pairs = []
idx = list(range(len(segs)))
for _ in range(60000):
    i, j = rng.sample(idx, 2); pairs.append((i, j))
TH = 2.0  # regret decisive: |dR| >= 2 steps-worth of progress
cnt = dict(pr_decisive=0, reg_decisive=0, both_opposite=0, both_tie=0, reg_dec_pr_tie=0)
test = []
for i, j in pairs:
    a, b = segs[i], segs[j]
    dG = a["G"] - b["G"]; dR = a["R"] - b["R"]
    prd = abs(dG) > 1e-9; rgd = abs(dR) >= TH
    cnt["pr_decisive"] += prd; cnt["reg_decisive"] += rgd
    cnt["both_tie"] += (not prd and not rgd)
    if prd and rgd and dG * dR < 0: cnt["both_opposite"] += 1
    if rgd and not prd:
        cnt["reg_dec_pr_tie"] += 1; test.append(dict(a=i, b=j, dR=float(dR), regret_winner="A" if dR > 0 else "B"))
print(json.dumps(cnt, indent=1), "of", len(pairs))
rng.shuffle(test)
# balance: cap |dR| bins roughly and A/B balance
print("test pool:", len(test), " median |dR|:", float(np.median([abs(t['dR']) for t in test])))
json.dump(dict(segs=segs, test=test[:600], NP=NP, NV=NV), open("mc_pairs.json", "w"))
