"""Shared loading for the delivery-domain analyses. Usage: python -I script.py DATA_DIR
DATA_DIR holds human_prefs/ and llm_labels/ (the two unzipped archives)."""
import sys, json, math, numpy as np
D = sys.argv[1]
H = f"{D}/b/human_prefs/DELIVERY_MDP_"
gt = np.load(H + "gt_rew_vec.npy").astype(float)
human = 1.0 - np.load(H + "human_prefs.npy")   # file stores preference for clip 1; flip to clip 0
PR = np.load(H + "segment_pair_features_pr_form.npy")        # (N,2,6)
RG = np.load(H + "segment_pair_features_regret_form.npy")    # (N,2,10): features + start,end cells
SF = np.load(H + "succ_feats.npy")                           # (69 policies,10,10,6)
V = (SF @ gt).max(0)
G = PR @ gt
c = RG[:, :, 6:10].astype(int)
dV = V[c[:, :, 2], c[:, :, 3]] - V[c[:, :, 0], c[:, :, 1]]
dG, dDV = G[:, 0] - G[:, 1], dV[:, 0] - dV[:, 1]
dR = dG + dDV
disc = (np.sign(dG) * np.sign(dR) < 0) & (np.abs(dG) > 1e-6) & (np.abs(dR) > 1e-6)

def labels(name):
    """pair_idx -> (y for AB order, y for BA order), y = preference for clip 0."""
    out = {}
    for l in open(f"{D}/a/llm_labels/{name}.jsonl"):
        r = json.loads(l)
        out.setdefault(r["pair_idx"], {})[r["order"]] = r["y_A"]
    return {k: (v["AB"], v["BA"]) for k, v in out.items() if v.get("AB") is not None and v.get("BA") is not None}

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z*z/n; m = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (m - h, m + h)
