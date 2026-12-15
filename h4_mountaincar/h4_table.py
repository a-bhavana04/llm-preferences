"""Writes H4_SUMMARY.md: fixed text plus one table computed from every H4 result file."""
import json, glob, numpy as np
from serialize_and_query import wilson
from h4_extended import logit_b, parse

def first_share(rows, v2, cot):
    ans = [parse_(r[k], v2, cot) for r in rows for k in ("raw_ab", "raw_ba")]
    return sum(a == "A" for a in ans) / len(ans)
def parse_(t, v2, cot):
    if v2:
        import h4_extended_v2 as h2
        return h2.parse(t, cot)
    return parse(t, cot)

def line(fn):
    rows = [json.loads(l) for l in open(fn)]
    v2 = fn.startswith("v2_"); disc = fn.startswith("disc_"); screen = fn.startswith("mountaincar_")
    model = rows[0].get("model") or ("qwen2.5:7b" if "qwen" in fn else "llama3.1:8b")
    cond = rows[0].get("cond", "direct"); cot = cond.startswith("cot")
    out = []
    groups = [("unequal, disc", [r for r in rows if r["kind"] == "disc"]), ("unequal, control", [r for r in rows if r["kind"] == "sep"])] if disc \
             else [("equal, 1/2 labels" if v2 else "equal, first screen" if screen else "equal, A/B labels", rows)]
    for name, g in groups:
        if disc:
            ok = [r for r in g if r["pick"]]; k = sum((r["pick"] == "short") == (r["dR"] > 0) for r in ok); b = "n/a"
        else:
            ok = [r for r in g if r["ab"] and r["ba"] and (r["ab"] == "A") == (r["ba"] == "B")]
            k = sum(r["ab"] == r["regret_winner"] for r in ok)
            x = np.array([r["dR"] / 5 for r in g])
            y = np.array([((1 if r["ab"] == "A" else 0 if r["ab"] == "B" else .5) + (1 if r["ba"] == "B" else 0 if r["ba"] == "A" else .5)) / 2 for r in g])
            rng = np.random.default_rng(0)
            bs = [logit_b(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(500))]
            b = f"{logit_b(x, y):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        lo, hi = wilson(k, len(ok))
        out.append(f"| {name} | {model} | {cond} | {len(g)} | {len(ok)} | {k/max(1,len(ok)):.2f} [{lo:.2f}, {hi:.2f}] | {first_share(g, v2, cot):.2f} | {b} |")
    return out

files = ["mountaincar_qwen_screen.jsonl", "mountaincar_llama_screen.jsonl"] + sorted(glob.glob("ext_*.jsonl")) + sorted(glob.glob("v2_*.jsonl")) + sorted(glob.glob("disc_*.jsonl"))
TABLE = "\n".join(l for f in files for l in line(f))

TEXT = f"""# H4: MountainCar transfer (corrected write-up)

## Setup
Discretised MountainCar (90 x 200 bins), exact V* by value iteration, clips serialised as position/velocity/action per step.
Each pair is shown in both orders at temperature 0. "Consistent" = same clip chosen in both orders.
No human labels exist here, so judges are compared with ground-truth regret only.

## Findings
1. **With equal-length clips, both judges are at chance on the plain prompt** once labels are 1/2: llama 0.54, qwen 0.49.
2. **Showing V* raises both above chance:** llama 0.74, qwen 0.65 (1/2 labels). Qwen gave 0.69 with A/B labels.
3. **Chain-of-thought does not help** (qwen 0.51); chain-of-thought plus V* does (0.73).
4. **Llama's low consistency with A/B labels was a label bias.** With 1/2 labels, consistent pairs rise from 21 to 112 of 150 (plain) and 19 to 66 (V*).
   With V* it now leans to "2", so some position bias remains.
5. **Unequal-length clips (4 vs 12 steps): no sign of partial return.** Qwen mostly picks the longer clip; with V* it follows the change in V* alone
   (0.24 regret winner on control pairs). These runs used A/B labels, so leave llama's rows out.

## All conditions
"First" = share of all answers naming the first clip (A or 1). b = weight on the regret difference / 5 in a logistic fit over all pairs
(orders averaged, unreadable = 0.5); b > 0 means regret-like.

| Set | Model | Prompt | n | Consistent | Picks regret winner [95% Wilson] | First | b [95% bootstrap] |
|---|---|---|---|---|---|---|---|
{TABLE}

The "first screen" rows used a different 60-pair sample from the later runs.

## Caveats
- **Partial return is tied on every equal-length pair** (all non-goal 4-step clips have G = -4), so those runs test only whether a judge can find the regret winner.
- **The discretisation is optimistic:** bin-centre transitions reach the flag in 81 steps, against roughly 100 or more in the continuous task.
- **Small samples:** 60 pairs for chain-of-thought and unequal-length runs, and as few as 14-29 consistent pairs in some rows.
- One quantised 7-8B model per family, one prompt wording per condition, no correction for the number of comparisons.
- In the unequal-length test, length and regret are linked by construction; a judge that simply likes longer clips would look the same on the discriminating set.
"""
open("H4_SUMMARY.md", "w").write(TEXT); print(TABLE)
