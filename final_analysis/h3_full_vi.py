"""H3 with exact planning (policy iteration on the full gridworld) instead of the 69 shipped policies,
plus a noise control.  Usage: python h3_full_vi.py data
The environment pickle is read with an allow-list unpickler: only numpy objects are reconstructed."""
import pickle, collections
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
I = np.arange(100)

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

idx = lambda x, y: 10*x + y
s0, s1 = idx(c[:, :, 0], c[:, :, 1]), idx(c[:, :, 2], c[:, :, 3]); dF = PR[:, 0] - PR[:, 1]

def fit(y, model, steps=300, lr=.05, l2=1e-3, seed=0):
    rows = np.where(~np.isnan(y))[0]
    r = np.random.default_rng(seed).normal(0, .1, 6); m = v = 0; pi = None
    for t in range(1, steps + 1):
        x = dF[rows].copy()
        if model == "regret":
            pi, sf = solve(r, pi)
            e = sf[s1[rows]] - sf[s0[rows]]; x += e[:, 0] - e[:, 1]
        p = 1 / (1 + np.exp(-np.clip(x @ r, -30, 30)))
        g = x.T @ (p - y[rows]) / len(rows) + l2 * r
        m = .9*m + .1*g; v = .99*v + .01*g*g
        r = r - lr * (m/(1-.9**t)) / (np.sqrt(v/(1-.99**t)) + 1e-8)
    return r

def score(r):
    pi, _ = solve(r)
    got = evaluate(pi, R[:, :, None])[:, 0]
    s = pi.copy(); pos = I.copy()
    for _ in range(200):                                       # follow the policy from every start
        pos = np.where(LIVE[pos], nxt[pos, s[pos]], pos)
    return got[starts].mean(), LIVE[pos][starts].mean()        # mean return, share that never terminates

def llm(name):
    y = np.full(len(G), np.nan)
    for i, (a, b) in labels(name).items(): y[i] = (a + b) / 2
    return y
sig = lambda d: (d > 1e-9) * 1.0 + (np.abs(d) <= 1e-9) * 0.5
SETS = {"oracle_regret": sig(dR), "oracle_partial": sig(dG), "human": human.astype(float),
        "llama3.1-8b": llm("llama3.1-8b_full"), "qwen2.5-7b": llm("qwen2.5-7b_full")}

def noisy(oracle, judge, rng):
    """Oracle labels corrupted like the judge (same confusion table), but independently per pair."""
    out = oracle.copy(); have = ~np.isnan(judge)
    for val in np.unique(oracle):
        pool = judge[have & (oracle == val)]; at = oracle == val
        out[at] = rng.choice(pool, at.sum())
    return out

if __name__ == "__main__":
    print(f"start states={len(starts)}  optimal mean return={Vstar[starts].mean():.2f}")
    print("median [min, max] over 3 seeds x 3 regularisation strengths")
    def report(name, ys, model, grid):
        res = [score(fit(y, model, l2=l2, seed=sd)) for y in ys for l2, sd in grid]
        ret = [a for a, _ in res]
        print(f"{name:34s} {model:8s} {np.median(ret):9.1f} [{min(ret):9.1f}, {max(ret):7.1f}]  never-terminates={np.median([b for _, b in res]):.2f}", flush=True)
    grid = [(l2, sd) for l2 in (1e-4, 1e-3, 1e-2) for sd in range(3)]
    for name, y in SETS.items():
        for model in ("partial", "regret"): report(name, [y], model, grid)
    print("\nnoise control: 10 random corruptions of the oracle at each judge's error pattern")
    for judge in ("llama3.1-8b", "qwen2.5-7b"):
        for oracle, model in (("oracle_partial", "partial"), ("oracle_regret", "regret")):
            rng = np.random.default_rng(0)
            report(f"{oracle} + {judge} noise", [noisy(SETS[oracle], SETS[judge], rng) for _ in range(10)], model, [(1e-3, 0)])
