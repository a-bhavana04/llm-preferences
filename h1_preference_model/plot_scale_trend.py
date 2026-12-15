"""
plot_scale_trend.py -- H1 scale trend: does a bigger LLM judge move away from partial return?

x = judge size (billions of parameters, log scale); y = share of ORDER-CONSISTENT, decisive
pairs on which the judge's pick matches the partial-return winner, on the 60 discriminating
pairs (partial return and regret pick opposite winners; seed 0, as in query_llm.py), with
standard ("rewards") prompt. Error bars: 95% Wilson intervals. Dashed line: humans on the
same pairs (share of human labels matching partial return; band = Wilson interval).
Every number is recomputed from the label files.

    venv/bin/python h1_preference_model/plot_scale_trend.py            # writes h1_preference_model/figures/scale_trend.pdf (+ .png)
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_human_prefs import load_human_prefs, HUMAN_DIR

# (label file, display name, size in B params, family)
JUDGES = [
    ("qwen2.5-7b_disc60.jsonl", "Qwen-2.5-7B", 7, "Qwen"),
    ("llama3.1-8b_disc60.jsonl", "Llama-3.1-8B", 8, "Llama"),
    ("qwen2.5-14b_rewards_screen.jsonl", "Qwen-2.5-14B", 14, "Qwen"),
    ("gemma-3-27b-fp8_disc60.jsonl", "Gemma-3-27B (FP8)", 27, "Gemma"),
    ("qwen2.5-32b-fp8_disc60.jsonl", "Qwen-2.5-32B (FP8)", 32, "Qwen"),
]
# Categorical slots 1-3 (fixed order), validated light-mode; marker shape is a second cue.
FAMILY_STYLE = {"Qwen": ("#257de0", "o"), "Llama": ("#f47230", "s"), "Gemma": ("#00b894", "D")}
TEXT, TEXT2, GRID, HUMAN = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#7a7a7a"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, min(max(c - h, 0.0), p), max(min(c + h, 1.0), p)  # guard float error at p=0/1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_dir", default="data/llm_labels")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "scale_trend.pdf"))
    args = ap.parse_args()

    d = load_human_prefs()
    G, dV = d["G"], d["dV"]
    sg = lambda x: np.sign(np.round(x, 6))
    pr = sg(G[:, 0] - G[:, 1])
    rg = sg((G + dV)[:, 0] - (G + dV)[:, 1])
    disc = np.where((pr != 0) & (rg != 0) & (pr != rg))[0]
    test = np.sort(np.random.default_rng(0).choice(disc, 60, replace=False))

    # Humans on the same pairs: decisive labels only (y_A = P(A preferred)).
    human_y = 1.0 - np.load(HUMAN_DIR + "DELIVERY_MDP_human_prefs.npy", allow_pickle=False)
    hy = human_y[test]
    dec = hy != 0.5
    h_k, h_n = int(((hy == 1.0) == (pr[test] > 0))[dec].sum()), int(dec.sum())
    h = wilson(h_k, h_n)

    rows = []
    for fname, name, size, fam in JUDGES:
        by = {}
        for line in open(os.path.join(args.labels_dir, fname)):
            r = json.loads(line)
            by.setdefault(r["pair_idx"], {})[r["order"]] = r["y_A"]
        assert set(by) == set(test.tolist()), f"{fname} is not the 60 discriminating pairs"
        cons = {i: v["AB"] for i, v in by.items() if v.get("AB") is not None and v.get("AB") == v.get("BA")}
        decided = {i: y for i, y in cons.items() if y != 0.5}
        k = sum((y == 1.0) == (pr[i] > 0) for i, y in decided.items())
        p, lo, hi = wilson(k, len(decided))
        rows.append((name, size, fam, k, len(decided), len(cons), p, lo, hi))
        print(f"{name:20s} {size:>3}B  PR {k}/{len(decided)} = {p:.3f} [{lo:.2f}, {hi:.2f}]  "
              f"(order-consistent {len(cons)}/60)")
    print(f"{'Humans':20s}       PR {h_k}/{h_n} = {h[0]:.3f} [{h[1]:.2f}, {h[2]:.2f}]")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.axhspan(h[1], h[2], color=HUMAN, alpha=0.12, lw=0)
    ax.axhline(h[0], color=HUMAN, lw=1.5, ls=(0, (5, 3)))
    ax.text(6.2, h[0] + 0.025, f"Humans, same pairs: {h[0]:.2f} ({h_k}/{h_n})", color=TEXT2,
            va="bottom", ha="left", fontsize=8.5)
    ax.axhline(0.5, color=GRID, lw=1, zorder=0)

    # Gemma (27B) and Qwen-32B sit close on a log axis: nudge their labels apart.
    label_pos = {"Qwen-2.5-7B": (0, -16, "center", "top"), "Llama-3.1-8B": (5, -16, "left", "top"),
                 "Qwen-2.5-14B": (0, -16, "center", "top"), "Gemma-3-27B (FP8)": (-6, -16, "right", "top"),
                 "Qwen-2.5-32B (FP8)": (6, -16, "left", "top")}
    for name, size, fam, k, n, nc, p, lo, hi in rows:
        col, mk = FAMILY_STYLE[fam]
        ax.errorbar(size, p, yerr=[[p - lo], [hi - p]], fmt=mk, color=col, ms=7, mew=1.5,
                    mec="white", elinewidth=1.5, capsize=3, zorder=3)
        dx, dy, ha, va = label_pos[name]
        ax.annotate(f"{name.split(' ')[0]}\n{p:.2f} ({k}/{n})", (size, lo if dy < 0 else hi),
                    xytext=(dx, dy * 0.4), textcoords="offset points", ha=ha, va=va,
                    fontsize=7.5, color=TEXT)

    ax.set_xscale("log")
    ax.set_xticks([7, 8, 14, 27, 32])
    ax.set_xticklabels(["7", "8", "14", "27", "32"])
    ax.minorticks_off()
    ax.set_xlim(5.8, 40)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Judge size (billions of parameters, log scale)")
    ax.set_ylabel("Share agreeing with partial return")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], marker=FAMILY_STYLE[f][1], color=FAMILY_STYLE[f][0], ls="",
                          ms=6, mec="white", label=f) for f in FAMILY_STYLE]
    handles.append(plt.Line2D([], [], color=HUMAN, ls=(0, (5, 3)), lw=1.5, label="Humans"))
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=4, fontsize=8, labelcolor=TEXT)
    ax.set_title("LLM judges follow partial return at every size; humans do not\n"
                 "(60 discriminating pairs, order-consistent picks, 95% Wilson CIs)",
                 fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
