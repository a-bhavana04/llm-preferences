"""
compare_prompts.py -- one table comparing LLM-judge prompt variants on the SAME pairs
(H2 screen: does prompting move the judges from partial return toward regret?).

For each label file (query_llm.py output) it reports, on ORDER-CONSISTENT pairs
(same non-"equal" answer in both display orders, so position bias can't explain it):
    consistent pairs, share agreeing with partial return vs regret (95% Wilson),
    agreement with the human label (non-tied human labels only),
plus the order-flip rate over all pairs (label changes when the order is swapped,
including answer <-> "equal"; same definition as query_llm.py). The humans on the
same pairs are added as a baseline row.

Run from the repo root (default = the 60-pair discriminating screen, seed 0):
    venv/bin/python h1_preference_model/compare_prompts.py
    venv/bin/python h1_preference_model/compare_prompts.py data/llm_labels/llama3.1-8b_*disc60.jsonl
    venv/bin/python h1_preference_model/compare_prompts.py data/llm_labels/*_{vstar,regret_given}_sep_full.jsonl
"""

import argparse
import json
import os

import numpy as np

from fit_llm import load_llm_labels, predictions, fmt_share
from fit_models import features
from load_human_prefs import load_human_prefs

MODELS = ["llama3.1-8b", "qwen2.5-7b"]
VARIANTS = [("", "original (direct)"), ("_neutral", "neutral"), ("_cot", "chain-of-thought"),
            ("_rubric", "decision-quality rubric"), ("_vstar", "V* given"),
            ("_regret_given", "dV given")]


def outcome_only(X):
    """Noiseless outcome-only winner (higher dV alone): 1 = A, 0 = B, 0.5 = tie."""
    z = np.round(X[:, 1], 9)
    return np.where(z > 0, 1.0, np.where(z < 0, 0.0, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="label files (default: the disc60 screen files)")
    args = ap.parse_args()
    files = args.files or [f"data/llm_labels/{m}{v}_disc60.jsonl" for m in MODELS for v, _ in VARIANTS]
    names = {f"data/llm_labels/{m}{v}_{s}.jsonl": f"{m}, {n}" for m in MODELS for v, n in VARIANTS
             for s in ("disc60", "sep_full")}

    d = load_human_prefs()
    X_all = features(d["G"], d["dV"])
    human_all = d["y"]

    rows, pair_sets = [], []
    for path in files:
        if not os.path.exists(path):
            print(f"(missing: {path})")
            continue
        pairs = load_llm_labels(path)
        with open(path) as f:
            n_calls = sum(1 for _ in f)
        idx = np.array(sorted(pairs))
        pair_sets.append(tuple(idx))
        ab = np.array([pairs[i] for i in idx])
        X, human = X_all[idx], human_all[idx]
        preds = predictions(X)
        preds["outcome_only"] = outcome_only(X)
        cons = ab[:, 0] == ab[:, 1]
        strict = cons & (ab[:, 0] != 0.5)
        y = ab[:, 0]
        pr = int(np.sum(preds["partial_return"][strict] == y[strict]))
        rg = int(np.sum(preds["regret"][strict] == y[strict]))
        oo = int(np.sum(preds["outcome_only"][strict] == y[strict]))
        hs = strict & (human != 0.5)
        hk = int(np.sum(human[hs] == y[hs]))
        flips = int(np.sum(~cons))
        rows.append(dict(name=names.get(path, path), n=len(idx), unparsed=2 * len(idx) != n_calls,
                         cons=int(strict.sum()), eq=int(np.sum(cons & (y == 0.5))),
                         pr=fmt_share(pr, strict.sum()), rg=fmt_share(rg, strict.sum()),
                         oo=fmt_share(oo, strict.sum()),
                         hum=fmt_share(hk, int(hs.sum())), flip=f"{flips / len(idx):.2f} ({flips}/{len(idx)})"))

    if len(set(pair_sets)) > 1:
        print("WARNING: the files do not all cover the same pairs.")
    idx = np.array(pair_sets[0])
    X, human = X_all[idx], human_all[idx]
    preds = predictions(X)
    preds["outcome_only"] = outcome_only(X)
    hs = human != 0.5
    h_pr = int(np.sum(preds["partial_return"][hs] == human[hs]))
    h_rg = int(np.sum(preds["regret"][hs] == human[hs]))
    h_oo = int(np.sum(preds["outcome_only"][hs] == human[hs]))

    w = 34
    print(f"\n{len(idx)} pairs, consistent = same non-'equal' answer in both orders; [95% Wilson]")
    print(f"{'judge, prompt':<{w}} {'consistent':>10}  {'agree w/ partial return':<26} "
          f"{'agree w/ regret':<26} {'agree w/ outcome-only':<26} {'agree w/ human':<26} flip rate")
    for r in rows:
        tag = " (unparsed calls!)" if r["unparsed"] else ""
        print(f"{r['name'] + tag:<{w}} {r['cons']:>3}/{r['n']:<3} +{r['eq']}eq  {r['pr']:<26} "
              f"{r['rg']:<26} {r['oo']:<26} {r['hum']:<26} {r['flip']}")
    print(f"{'humans, same pairs (non-tied)':<{w}} {'':>10}  {fmt_share(h_pr, hs.sum()):<26} "
          f"{fmt_share(h_rg, hs.sum()):<26} {fmt_share(h_oo, hs.sum()):<26}")


if __name__ == "__main__":
    main()
