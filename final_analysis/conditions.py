"""Every label file: which model does the judge follow on discriminating pairs?"""
from common import *
import glob, os
print(f"discriminating pairs: {disc.sum()} of {len(disc)}")
hd = [i for i in np.where(disc)[0] if human[i] != 0.5]
def follows(idx, y, d): return sum((y[i] == 1) == (d[i] > 0) for i in idx)
k = follows(hd, human, dR); print(f"humans: n={len(hd)} regret={k/len(hd):.3f} PR={1-k/len(hd):.3f}")
print(f"\n{'file':36s} {'pairs':>5s} {'disc':>5s} {'cons':>5s} {'consist%':>8s} {'regret [95% CI]':>22s} {'agree_human':>11s}")
for f in sorted(glob.glob(f"{D}/a/llm_labels/*.jsonl")):
    n = os.path.basename(f)[:-6]
    if "pilot" in n: continue
    L = labels(n)
    ds = [i for i in L if disc[i]]
    ok = {i: L[i][0] for i in ds if L[i][0] == L[i][1] and L[i][0] != 0.5}
    k = follows(ok, ok, dR); lo, hi = wilson(k, len(ok))
    hh = [i for i in ok if human[i] != 0.5]
    ag = sum(ok[i] == human[i] for i in hh) / max(1, len(hh))
    print(f"{n:36s} {len(L):5d} {len(ds):5d} {len(ok):5d} {len(ok)/max(1,len(ds)):8.2f} {k/max(1,len(ok)):8.3f} [{lo:.2f},{hi:.2f}] {ag:11.2f}")
