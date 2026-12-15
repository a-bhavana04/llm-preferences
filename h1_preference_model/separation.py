"""Control set where regret and partial return agree but outcome-only (dV alone) says the opposite.
A judge given V* that really combines G + dV should still pick the regret winner here."""
from common import *
import glob, os
print(f"{'file':36s} {'pairs':>5s} {'cons':>5s} {'follows G+dV':>16s}   (the rest follow dV alone)")
for f in sorted(glob.glob(f"{D}/a/llm_labels/*.jsonl")):
    n = os.path.basename(f)[:-6]
    if not ("_sep_full" in n or n.endswith("_screen")): continue
    L = labels(n)
    ids = [i for i in L if np.sign(dG[i]) == np.sign(dR[i]) and np.sign(dDV[i]) == -np.sign(dR[i])]
    if not ids: continue
    ok = [i for i in ids if L[i][0] == L[i][1] and L[i][0] != 0.5]
    k = sum((L[i][0] == 1) == (dR[i] > 0) for i in ok); lo, hi = wilson(k, len(ok))
    print(f"{n:36s} {len(ids):5d} {len(ok):5d} {k/max(1,len(ok)):7.2f} [{lo:.2f},{hi:.2f}]")
