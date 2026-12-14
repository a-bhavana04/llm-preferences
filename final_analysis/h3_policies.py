"""H3: fit a reward (6 weights) to each label set, under each assumed preference model,
then score the induced policy on the true reward.
Approximation: the policy class is the 69 policies whose successor features ship with the data
(best one per start state), not full value iteration."""
from common import *
starts = np.where(np.abs(SF).sum((0, 3)).ravel() > 0)[0]
S = SF.reshape(69, 100, 6)
idx = lambda x, y: x*10 + y
s0, s1 = idx(c[:, :, 0], c[:, :, 1]), idx(c[:, :, 2], c[:, :, 3])   # (N,2)
dF = PR[:, 0] - PR[:, 1]

def fit(y, rows, model, steps=600, lr=0.05, l2=1e-3, seed=0):
    r = np.random.default_rng(seed).normal(0, .1, 6); m = v = 0
    U = np.concatenate([s0[rows].ravel(), s1[rows].ravel()])
    for t in range(1, steps + 1):
        x = dF[rows].copy()
        if model == "regret":
            q = S @ r; best = q.argmax(0)                      # V_r(s) and the policy attaining it
            phi = S[best, np.arange(100)]                      # (100,6) subgradient of V_r
            e = phi[s1[rows]] - phi[s0[rows]]; x += e[:, 0] - e[:, 1]
        p = 1 / (1 + np.exp(-np.clip(x @ r, -30, 30)))
        g = x.T @ (p - y[rows]) / len(rows) + l2 * r
        m = .9*m + .1*g; v = .99*v + .01*g*g
        r -= lr * (m/(1-.9**t)) / (np.sqrt(v/(1-.99**t)) + 1e-8)
    return r

Q = S[:, starts] @ gt                                          # true return of each policy
Vstar, Vmean = Q.max(0), Q.mean(0)
def score(r):
    pick = (S[:, starts] @ r).argmax(0)
    got = Q[pick, np.arange(len(starts))]
    return got.mean(), np.mean(got > Vstar - 0.5)

def llm(name):
    L = labels(name); y = np.full(len(G), np.nan)
    for i, (a, b) in L.items(): y[i] = (a + b) / 2
    return y
sig = lambda d: (d > 1e-9) * 1.0 + (np.abs(d) <= 1e-9) * 0.5
sets = {"oracle_regret": sig(dR), "oracle_partial_return": sig(dG), "human": human.astype(float),
        "llama3.1-8b": llm("llama3.1-8b_full"), "qwen2.5-7b": llm("qwen2.5-7b_full")}
print(f"start states={len(starts)}  optimal mean return={Vstar.mean():.2f}  average-policy return={Vmean.mean():.0f}")
print(f"{'labels':22s} {'assumed':8s} {'return':>9s} {'[95% boot]':>20s} {'optimal starts':>15s}")
rng = np.random.default_rng(1)
for name, y in sets.items():
    rows = np.where(~np.isnan(y))[0]
    for model in ("partial", "regret"):
        r = fit(y, rows, model); ret, opt = score(r)
        bs = [score(fit(y, rng.choice(rows, len(rows)), model, seed=b))[0] for b in range(100)]
        print(f"{name:22s} {model:8s} {ret:9.2f} [{np.percentile(bs,2.5):8.2f},{np.percentile(bs,97.5):8.2f}] {opt:15.2f}   r={np.round(r/np.abs(r).max(),2)}")
