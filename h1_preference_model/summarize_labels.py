"""
summarize_labels.py -- order-consistent agreement shares, with 95% Wilson intervals, for
any query_llm.py label files.

For each file: a pair counts if the judge gave the same decisive answer (not 'equal') in
both display orders. Reports the share of those pairs whose pick matches each preference
model's noiseless winner:
    partial_return  G
    regret          G + dV   (dV = V*(end) - V*(start))
    outcome_only    dV alone ("bigger change in optimal value")
On the separating pairs regret and outcome_only pick opposite winners (and partial return
always sides with regret), so regret vs outcome_only is the capability read-out there.

    venv/bin/python h1_preference_model/summarize_labels.py data/llm_labels/gpt-4.1-mini_*.jsonl
    venv/bin/python h1_preference_model/summarize_labels.py FILE --show 3    # also print 3 raw responses
"""

import argparse
import json

import numpy as np

from load_human_prefs import load_human_prefs, HUMAN_DIR


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, min(max(c - h, 0.0), p), max(min(c + h, 1.0), p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--show", type=int, default=0, help="print this many raw responses per file")
    args = ap.parse_args()

    d = load_human_prefs()
    G, dV = d["G"], d["dV"]
    sg = lambda x: np.sign(np.round(x, 6))
    winners = {"partial_return": sg(G[:, 0] - G[:, 1]),
               "regret": sg((G + dV)[:, 0] - (G + dV)[:, 1]),
               "outcome_only": sg(dV[:, 0] - dV[:, 1])}
    human_y = 1.0 - np.load(HUMAN_DIR + "DELIVERY_MDP_human_prefs.npy", allow_pickle=False)

    for f in args.files:
        recs = [json.loads(line) for line in open(f)]
        by = {}
        for r in recs:
            by.setdefault(r["pair_idx"], {})[r["order"]] = r
        n_pairs = len(by)
        complete = {i: v for i, v in by.items() if "AB" in v and "BA" in v}
        cons = {i: v["AB"]["y_A"] for i, v in complete.items()
                if v["AB"]["y_A"] is not None and v["AB"]["y_A"] == v["BA"]["y_A"]}
        decided = {i: y for i, y in cons.items() if y != 0.5}
        parsed = sum(r["parsed_from"] == "answer_line" for r in recs)
        cut = sum(r.get("finish_reason") == "length" for r in recs)
        print(f"\n{f}  [{recs[0]['model']}, {recs[0]['prompt_variant']}]")
        print(f"  pairs {n_pairs} ({len(complete)} with both orders); order-consistent {len(cons)}, "
              f"of which decisive {len(decided)}; answer-line parsed {parsed}/{len(recs)}, cut off {cut}")
        for name, w in winners.items():
            usable = [i for i in decided if w[i] != 0]
            k = sum((decided[i] == 1.0) == (w[i] > 0) for i in usable)
            p, lo, hi = wilson(k, len(usable))
            print(f"  agree with {name:15s} {k:>3}/{len(usable):<3} = {p:.3f} [{lo:.2f}, {hi:.2f}]")
        hk = [i for i in decided if human_y[i] != 0.5]
        k = sum((decided[i] == 1.0) == (human_y[i] == 1.0) for i in hk)
        print(f"  agree with human label     {k:>3}/{len(hk):<3} = {k / max(len(hk), 1):.3f}")
        for r in recs[:args.show]:
            print(f"  --- pair {r['pair_idx']} {r['order']} -> {r['choice']}\n  " +
                  r["raw_response"].strip().replace("\n", "\n  "))


if __name__ == "__main__":
    main()
