"""Does dropping order-inconsistent pairs matter? Score ALL discriminating pairs (orders averaged),
and compare each judge with humans on exactly the same pairs."""
from common import *
for n in ("llama3.1-8b_full", "qwen2.5-7b_full"):
    L = labels(n); ids = [i for i in L if disc[i]]
    soft = np.array([np.mean(L[i]) if dR[i] > 0 else 1 - np.mean(L[i]) for i in ids])
    ok = [i for i in ids if L[i][0] == L[i][1] and L[i][0] != .5 and human[i] != .5]
    hk = np.mean([(human[i] == 1) == (dR[i] > 0) for i in ok])
    print(f"{n}: all {len(ids)} disc pairs, soft regret share {soft.mean():.3f}; humans on the judge's consistent subset (n={len(ok)}) regret share {hk:.3f}")
