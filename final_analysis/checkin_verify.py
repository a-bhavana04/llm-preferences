"""Re-derive the check-in's model fits and test the three claimed problems.  Usage: python checkin_verify.py data"""
from common import *
import re
def fit(X, y):
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1/(1+np.exp(-np.clip(X@w, -30, 30))); H_ = (X*(p*(1-p))[:, None]).T @ X + 1e-9*np.eye(len(w))
        step = np.linalg.solve(H_, X.T@(y-p)); w += step * min(1, 1/(np.abs(step).max()+1e-12))
    p = np.clip(1/(1+np.exp(-np.clip(X@w, -30, 30))), 1e-12, 1-1e-12)
    return w, 2*len(w) - 2*np.sum(y*np.log(p) + (1-y)*np.log(1-p))
def soft(n):
    y = np.full(len(G), np.nan)
    for i, (a, b) in labels(n).items(): y[i] = (a+b)/2
    return y
print("model fits on all pairs (check-in: dAIC 176 Llama, 111 Qwen, 166 humans; b/a -0.585, -0.795, +0.874)")
for name, y in (("llama", soft("llama3.1-8b_full")), ("qwen", soft("qwen2.5-7b_full")), ("human", human)):
    _, pr = fit(dG[:, None], y); _, rg = fit(dR[:, None], y); w, fr = fit(np.c_[dG, dDV], y)
    print(f"  {name:6s} AIC partial={pr:8.1f} regret={rg:8.1f} free={fr:8.1f}  |partial-regret|={abs(pr-rg):6.1f}  b/a={w[1]/w[0]:+.3f}")
print("confound: discriminating pairs where sign(regret) == sign(dV):", int((np.sign(dR[disc]) == np.sign(dDV[disc])).sum()), "of", int(disc.sum()))
print("regret-given replies, wording:")
for f in ("llama3.1-8b_regret_given_disc60", "qwen2.5-7b_regret_given_disc60", "llama3.1-8b_regret_given_sep_full", "qwen2.5-7b_regret_given_sep_full", "qwen2.5-14b_regret_given_screen"):
    T = [json.loads(l)["raw_response"].lower() for l in open(f"{D}/a/llm_labels/{f}.jsonl")]
    print(f"  {f:36s} n={len(T)}  mention 'change in (optimal) value'={sum(bool(re.search(r'change in (the )?(optimal )?value', t)) for t in T)}  mention 'regret'={sum('regret' in t for t in T)}")
