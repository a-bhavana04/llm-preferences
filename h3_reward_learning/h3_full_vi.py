"""H3 (canonical): do LLM-judge labels give worse reward functions and policies than human labels,
and does anchoring with a few human labels fix it?
Usage (from the repo root): python h3_reward_learning/h3_full_vi.py DATA_DIR [--out FILE] [--noise_control]
(default --out h3_reward_learning/h3_canonical.txt; refuses to overwrite)
DATA_DIR holds b/human_prefs/ and a/llm_labels/ (see common.py).

Pipeline (Anjali's full-VI version, extended):
  * Exact planning: policy iteration on the full 10x10 gridworld rebuilt from the board (not the
    69 shipped successor-feature policies). Checked against the released reward table and V*.
  * Reward (6 weights: step, goal, sheep, coin, roadblock, mud) fitted to each label set with
    Adam on the Bradley-Terry likelihood, under the partial-return model (sigmoid of dG.w) or the
    regret model (sigmoid of [dG + dV_w].w, V_w from exact planning at the current w).
  * Every cell = 15 fits: 5 seeds x 3 L2 strengths (1e-4, 1e-3, 1e-2); we report the median fit.
    2000 Adam steps (300 left regret fits on regret-like labels unconverged, e.g. human+regret
    coin:step 0.36 at 300 vs 0.93 at 1000+).
  * Reported per cell: scaled return of the induced policy under the true reward
    (1 = optimal, 0 = uniform-random policy) AND the learned coin:step ratio |w_coin / w_step|
    (truth 1.0), the loop test 2*w_step + w_coin, where the policy ends up from all 92 start
    cells, the loss at the returned weights, and whether the fits converged.
  * Convergence: a fit converged if its objective varied < 1e-3 over the last 10% of steps and
    the loss at the returned weights is within 1e-3 of the minimum seen. A cell with fewer than
    12/15 converged fits is reported as "breaks down", not as a number (the regret model fitted
    to partial-return-like labels oscillates between policies and never settles).

Coin loop: coins never deplete, so a policy can step onto a coin, off it, and back forever.
That pays when 2*w_step + w_coin > 0 (a loop must step off the coin AND back on: one coin
entry, which also pays the step cost, plus one plain step). Under the true reward this is
2*(-1) + 1 = -1 < 0 (no loop). A looping policy scores avg return -0.5/(1-gamma) ~ -500,
scaled ~ -3.8, whatever else the reward gets right -- hence coin:step is reported beside it.

Coin on mud, cell (7,7): handled identically in every row. The released reward table and the
shipped segment features treat entering it as coin + mud (-1 = +1 - 2), and so does this
pipeline (asserted below). The repo's grid_world.get_reward_feature has a duplicate
`elif Entity.MUD_COIN` that gives that cell zero features; this pipeline does not use that code,
so the documented repo bug does not enter these results.

Mitigation (anchoring): replace a random fraction (0, 5, 10, 20, 50%) of the LLM's labels with
human labels (or perfect regret labels, an upper bound) and refit. The anchored pairs are
resampled with each seed.

"dV given" note: the capability condition stored as `regret_given` (query_llm.py flag and file
names) supplies dV only, never G + dV; it is displayed as "dV given".

The environment pickle is read with an allow-list unpickler: only numpy objects are reconstructed."""
import pickle, collections, os
from common import *

class _Stub:
    def __setstate__(self, s): self.__dict__.update(s)
class _Safe(pickle.Unpickler):
    def find_class(self, m, n):
        if m.startswith("numpy") and n in ("ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"):
            return super().find_class(m, n)
        if (m, n) == ("grid_world", "GridWorldEnv"): return _Stub
        raise pickle.UnpicklingError(f"refused {m}.{n}")

env = _Safe(open(H + "env.pickle", "rb")).load()
B = np.array(env.board, int).ravel(); R = np.array(env.reward_function, float).reshape(100, 4)
GAMMA, MOVES = .999, [(-1, 0), (1, 0), (0, -1), (0, 1)]
TERM, HOUSE = np.isin(B, [3, 7]), B == 2                      # sheep, destination; house
ENTER = {0: [0], 3: [2], 4: [0, 3], 5: [0, 4], 6: [5], 7: [1], 10: [3, 5]}   # cell code -> features
nxt = np.zeros((100, 4), int); PHI = np.zeros((100, 4, 6))
for s in range(100):
    for a, (dx, dy) in enumerate(MOVES):
        x, y = s//10 + dx, s % 10 + dy
        wall = not (0 <= x < 10 and 0 <= y < 10); house = not wall and B[10*x + y] == 2
        nxt[s, a] = s if (wall or house) else 10*x + y
        if TERM[s] or HOUSE[s]: continue
        if wall: f = [5] if B[s] in (6, 10) else [0]      # wall bump pays the current surface
        elif house: f = [0]                                # house bump pays -1 on any surface (as in the data)
        else: f = ENTER[B[10*x + y]]
        PHI[s, a, f] = 1
LIVE = ~(TERM | HOUSE); starts = np.where(LIVE)[0]
assert np.allclose((PHI @ gt)[LIVE], R[LIVE]), "rebuilt rewards do not match the released reward table"
assert R[10*7 + 6, 3] == -1 and B[77] == 10, "coin-on-mud (7,7) should be coin + mud = -1 in the released table"
I = np.arange(100)
COIN_CELLS = np.isin(B, [4, 10])

def evaluate(pi, rew):
    """Exact value of policy pi for per-(s,a) reward array rew of shape (100,4,k)."""
    P = np.zeros((100, 100)); P[I, nxt[I, pi]] = 1; P[~LIVE] = 0
    b = rew[I, pi]; b[~LIVE] = 0
    return np.linalg.solve(np.eye(100) - GAMMA * P, b)

def solve(r, pi=None):
    """Policy iteration. Returns optimal policy and its successor features under reward weights r."""
    pi = np.zeros(100, int) if pi is None else pi
    rsa = PHI @ r
    for _ in range(200):
        sf = evaluate(pi, PHI); v = sf @ r
        q = rsa + GAMMA * np.where(LIVE[nxt], v[nxt], 0)
        better = q.max(1) > q[I, pi] + 1e-9
        if not better.any(): break
        pi = np.where(better, q.argmax(1), pi)
    return pi, sf

pi_star, sf_star = solve(gt); Vstar = sf_star @ gt
assert np.abs(Vstar - V.ravel())[LIVE].max() < 1e-6, "value iteration disagrees with the released V*"

# Uniform-random policy baseline (for scaled return).
P_rand = np.zeros((100, 100))
for a in range(4): P_rand[I, nxt[:, a]] += .25
P_rand[~LIVE] = 0; b_rand = R.mean(1); b_rand[~LIVE] = 0
V_rand = np.linalg.solve(np.eye(100) - GAMMA * P_rand, b_rand)
OPT, RAND = Vstar[starts].mean(), V_rand[starts].mean()

idx = lambda x, y: 10*x + y
s0, s1 = idx(c[:, :, 0], c[:, :, 1]), idx(c[:, :, 2], c[:, :, 3]); dF = PR[:, 0] - PR[:, 1]
STEPS, L2S, SEEDS = 2000, (1e-4, 1e-3, 1e-2), range(5)

def design(r, rows, model, pi=None):
    x = dF[rows].copy()
    if model == "regret":
        pi, sf = solve(r, pi)
        e = sf[s1[rows]] - sf[s0[rows]]; x += e[:, 0] - e[:, 1]
    return x, pi

def objective(r, x, y, l2, prior=0.0):
    z = np.clip(x @ r, -30, 30)
    data = np.mean(np.logaddexp(0, z) - y * z)               # Bradley-Terry cross-entropy
    d = r - prior
    return data, data + .5 * l2 * d @ d

def cap_coin(r):
    """Mitigation: project so the coin is worth at most one step cost (coin:step <= 1)."""
    r = r.copy(); r[3] = min(r[3], -r[0]) if r[0] < 0 else min(r[3], 0.0)
    return r

def fit(y, model, steps=STEPS, lr=.05, l2=1e-3, seed=0, prior=0.0, cap=False):
    """Returns weights and a diagnostics dict (loss at the returned weights, min loss, convergence).
    prior: L2 pulls toward this weight vector instead of 0. cap: project with cap_coin after each step."""
    rows = np.where(~np.isnan(y))[0]; yy = y[rows]
    r = np.random.default_rng(seed).normal(0, .1, 6); m = v = 0; pi = None; trace = []
    for t in range(1, steps + 1):
        x, pi = design(r, rows, model, pi)
        trace.append(objective(r, x, yy, l2, prior)[1])
        p = 1 / (1 + np.exp(-np.clip(x @ r, -30, 30)))
        g = x.T @ (p - yy) / len(rows) + l2 * (r - prior)
        m = .9*m + .1*g; v = .99*v + .01*g*g
        r = r - lr * (m/(1-.9**t)) / (np.sqrt(v/(1-.99**t)) + 1e-8)
        if cap: r = cap_coin(r)
    trace = np.array(trace); x, _ = design(r, rows, model)
    data_at_w, obj_at_w = objective(r, x, yy, l2, prior)
    k = steps // 10
    conv = bool(np.ptp(trace[-k:]) < 1e-3 and obj_at_w - min(trace.min(), obj_at_w) < 1e-3)
    return r, dict(loss_at_w=data_at_w, obj_at_w=obj_at_w, obj_min=float(min(trace.min(), obj_at_w)),
                   obj_range_last10=float(np.ptp(trace[-k:])), converged=conv)

def destinations(pi):
    """Follow deterministic policy pi from every start: goal / sheep / coin loop / other loop."""
    out = collections.Counter()
    for s in starts:
        pos = s
        for _ in range(100):
            if not LIVE[pos]: break
            pos = nxt[pos, pi[pos]]
        if not LIVE[pos]:
            out["goal" if B[pos] == 7 else "sheep"] += 1; continue
        cyc, q = [], pos                                      # 100 steps > |S|: now inside the cycle
        while True:
            q = nxt[q, pi[q]]; cyc.append(q)
            if q == pos: break
        out["coin loop" if COIN_CELLS[cyc].any() else "other loop"] += 1
    return out

def score(r):
    pi, _ = solve(r)
    ret = evaluate(pi, R[:, :, None])[:, 0][starts].mean()
    return dict(scaled=(ret - RAND) / (OPT - RAND), ret=ret, dest=destinations(pi),
                coin_step=abs(r[3] / r[0]), loop_test=2 * r[0] + r[3], w_norm=r / np.abs(r).max())

def cell(ys, model, prior_fn=None, cap=False):
    """15 fits (5 seeds x 3 L2); ys(seed) gives the label vector for that seed;
    prior_fn(seed) the vector the L2 term pulls toward (default 0)."""
    fits = []
    for l2 in L2S:
        for sd in SEEDS:
            r, diag = fit(ys(sd), model, l2=l2, seed=sd, prior=prior_fn(sd) if prior_fn else 0.0, cap=cap)
            fits.append({**score(r), **diag, "l2": l2, "seed": sd})
    fits.sort(key=lambda f: f["scaled"]); med = fits[len(fits) // 2]
    nconv = sum(f["converged"] for f in fits)
    return dict(med=med, lo=fits[0]["scaled"], hi=fits[-1]["scaled"], nconv=nconv, n=len(fits),
                coin_step=float(np.median([f["coin_step"] for f in fits])), ok=nconv >= 12,
                loops=[f["l2"] for f in fits if f["dest"].get("coin loop", 0) > len(starts) // 2])

def llm(name):
    y = np.full(len(G), np.nan)
    for i, (a, b) in labels(name).items(): y[i] = (a + b) / 2
    return y
sig = lambda d: (d > 1e-9) * 1.0 + (np.abs(d) <= 1e-9) * 0.5
SETS = {"perfect regret": sig(dR), "perfect partial return": sig(dG), "human": human.astype(float),
        "llama3.1-8b": llm("llama3.1-8b_full"), "qwen2.5-7b": llm("qwen2.5-7b_full")}
MODEL_NAME = {"partial": "partial return", "regret": "regret"}

def anchored(judge, anchor, frac):
    def ys(seed):
        y = SETS[judge].copy()
        k = int(round(frac * len(y)))
        pick = np.random.default_rng(1000 + seed).choice(len(y), k, replace=False)
        y[pick] = SETS[anchor][pick]
        return y
    return ys

def anchored_only(frac):
    def ys(seed):
        y = np.full(len(G), np.nan); k = int(round(frac * len(y)))
        pick = np.random.default_rng(1000 + seed).choice(len(y), k, replace=False)
        y[pick] = SETS["human"][pick]
        return y
    return ys

def human_subset_prior(frac):
    """Mitigation: reward fitted (partial-return model, L2 1e-3) on the same random human subset that
    anchoring at `frac` would use; the LLM fit is then L2-pulled toward it instead of toward 0."""
    cache = {}
    def prior(seed):
        if seed not in cache:
            y = np.full(len(G), np.nan); k = int(round(frac * len(y)))
            pick = np.random.default_rng(1000 + seed).choice(len(y), k, replace=False)
            y[pick] = SETS["human"][pick]
            cache[seed] = fit(y, "partial", l2=1e-3, seed=seed)[0]
        return cache[seed]
    return prior

def noisy(oracle, judge, rng):
    """Oracle labels corrupted like the judge (same confusion table), but independently per pair."""
    out = oracle.copy(); have = ~np.isnan(judge)
    for val in np.unique(oracle):
        pool = judge[have & (oracle == val)]; at = oracle == val
        out[at] = rng.choice(pool, at.sum())
    return out

HDR = (f"{'block':<11}{'labels':<34}{'assumed':<15}{'scaled return: median [min, max]':<34}{'coin:step':>9}  "
       f"{'2ws+wc':>7}  {'policy ends up (92 starts)':<30}{'loss@w':>7}{'conv':>7}  coin-loop fits [at L2]")
def row(block, name, model, c):
    m = c["med"]
    sc = (f"{m['scaled']:+.3f} [{c['lo']:+.2f}, {c['hi']:+.2f}]" if c["ok"]
          else f"breaks down ({c['nconv']}/{c['n']} conv)")
    dest = ", ".join(f"{k} {v}" for k, v in sorted(m["dest"].items(), key=lambda kv: -kv[1]))
    return (f"{block:<11}{name:<34}{MODEL_NAME[model]:<15}{sc:<34}{c['coin_step']:>9.2f}  {m['loop_test']:>+7.2f}  "
            f"{dest:<30}{m['loss_at_w']:>7.4f}{str(c['nconv']) + '/' + str(c['n']):>7}  "
            f"{len(c['loops'])}/{c['n']}" + (f" [{', '.join(f'{l:g}' for l in sorted(set(c['loops'])))}]" if c["loops"] else ""))

if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3_canonical.txt")
    if os.path.exists(out): sys.exit(f"{out} exists; refusing to overwrite")
    lines = []
    def p(s=""): print(s, flush=True); lines.append(s)
    p(f"H3 canonical (full policy iteration). start states={len(starts)}  optimal mean return={OPT:.2f}  "
      f"uniform-random={RAND:.2f}")
    t = score(gt)
    p(f"true reward: scaled {t['scaled']:+.3f}, coin:step {t['coin_step']:.2f}, 2ws+wc {t['loop_test']:+.0f}, "
      f"ends up: {dict(t['dest'])}")
    p(f"each cell: median of 15 fits (seeds 0-4 x L2 {L2S}), {STEPS} Adam steps, lr 0.05")
    p("\nSANITY CELLS")
    sanity = [("human", "regret"), ("perfect partial return", "partial"), ("llama3.1-8b", "partial"),
              ("qwen2.5-7b", "partial")]
    p(HDR)
    done = {}
    for name, model in sanity:
        done[name, model] = cell(lambda sd, y=SETS[name]: y, model)
        p(row("sanity", name, model, done[name, model]))
    if "--sanity" in sys.argv: sys.exit()

    p("\nUNREGULARISED REFERENCE (L2 = 0, seed 0, partial-return model): learned coin:step")
    for name in SETS:
        r, _ = fit(SETS[name], "partial", l2=0.0, seed=0); s = score(r)
        p(f"  {name:<24} coin:step {s['coin_step']:6.2f}  2ws+wc {s['loop_test']:+.2f}  scaled {s['scaled']:+.3f}  "
          f"ends up: {', '.join(f'{k} {v}' for k, v in s['dest'].items())}")

    p("\nTABLE (diagnostic rows, then the anchoring sweep)")
    p(HDR)
    for name in SETS:
        for model in ("partial", "regret"):
            c = done.get((name, model)) or cell(lambda sd, y=SETS[name]: y, model)
            p(row("diagnostic", name, model, c))
    for judge in ("llama3.1-8b", "qwen2.5-7b"):
        for anchor, tag in (("human", "human"), ("perfect regret", "perfect")):
            for model in ("partial", "regret"):
                for frac in (0, .05, .10, .20, .50):
                    p(row("anchoring", f"{judge} + {frac:.0%} {tag}", model, cell(anchored(judge, anchor, frac), model)))
    # Anchoring alone needs ~50% human labels, so two fallbacks (partial-return model, where the failure is):
    for judge in ("llama3.1-8b", "qwen2.5-7b"):
        p(row("mitigate", f"{judge} coin cap (coin:step<=1)", "partial", cell(lambda sd, y=SETS[judge]: y, "partial", cap=True)))
        for frac in (.05, .10, .20):
            p(row("mitigate", f"{judge} L2->{frac:.0%}-human fit", "partial",
                  cell(lambda sd, y=SETS[judge]: y, "partial", prior_fn=human_subset_prior(frac))))
    for frac in (.05, .10, .20):   # reference: the human-subset reward alone, without any LLM labels
        p(row("mitigate", f"{frac:.0%} human labels only", "partial", cell(anchored_only(frac), "partial")))

    if "--noise_control" in sys.argv:   # Anjali's control: oracle corrupted at each judge's error pattern
        p("\nNOISE CONTROL (oracle labels corrupted at each judge's error pattern; 10 corruptions, L2 1e-3, seed 0)")
        p(HDR)
        for judge in ("llama3.1-8b", "qwen2.5-7b"):
            for oracle, model in (("perfect partial return", "partial"), ("perfect regret", "regret")):
                rng = np.random.default_rng(0); corr = [noisy(SETS[oracle], SETS[judge], rng) for _ in range(10)]
                p(row("noise", f"{oracle} + {judge} noise", model, cell(lambda sd: corr[sd], model)))

    p("""
NOTES
- scaled return: 1 = optimal, 0 = uniform-random policy; ~-3.8 = coin loop (avg return -0.5/(1-gamma)).
- coin:step = |w_coin / w_step|, median over the 15 fits (truth 1.0). 2ws+wc = 2*w_step + w_coin of the median
  fit; > 0 means stepping off a coin and back pays, i.e. a coin loop (truth -1).
- coin-loop fits: how many of the 15 fits coin-loop from most starts, and at which L2. The strongest L2 (1e-2)
  shrinks the step weight toward 0 and makes even PERFECT labels coin-loop under the partial-return model, so
  loops seen only at L2 1e-2 are a regularisation artifact, not evidence about the labels. Partial-return fits
  are convex, so the 5 seeds give identical fits; their spread comes from L2 alone.
- policy ends up / loss@w: from the median fit. loss@w = Bradley-Terry cross-entropy at the returned weights
  (ln 2 = 0.693 is chance). conv = fits whose objective settled (range < 1e-3 over the last 10% of steps, and
  loss at returned weights within 1e-3 of the minimum). Fewer than 12/15 -> "breaks down", no number reported.
- anchoring: that fraction of pairs gets the anchor's label instead of the LLM's (pairs resampled per seed).
  "perfect" = perfect regret labels (upper bound; not available in practice).
- mitigate: "coin cap" projects the coin weight to coin:step <= 1 after every step (uses the prior knowledge that
  a coin is worth no more than a step costs). "L2->x%-human fit" pulls the LLM fit toward the reward fitted on
  the same x% human subset anchoring would use (instead of toward 0); "x% human labels only" is that subset
  alone, the reference the LLM labels have to beat.
- coin-on-mud (7,7) = coin + mud in every row (matches the released reward table and segment features).
- "dV given" (stored as regret_given) supplies dV, not regret; not used in H3.
CAVEATS: one 10x10 gridworld, 1,793 labelled pairs, 6-feature linear reward. The size of the failure is
amplified by non-depleting coins (a reward that slightly overvalues coins loops forever); the coin:step ratio is
the evidence that does not depend on that cliff.""")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
