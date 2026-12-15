"""v2: identical to h4_extended.py except clips are labelled 1/2 instead of A/B (answers are mapped back to A/B).
Extended H4 runs. Conditions: direct | vstar | cot | cot_vstar. Reuses serialize_and_query pieces.
 vstar = also show 'minimum steps remaining to reach the flag' at every state (capability control, mirrors delivery V*-in-prompt).
Usage: python h4_extended.py run --model qwen2.5:7b --cond direct --n 150 --out x.jsonl
       python h4_extended.py analyze x.jsonl [y.jsonl ...]"""
import json, argparse, random, re, math, sys
import numpy as np
from mc_env import *
from serialize_and_query import RULES, fmt_state, wilson
D = json.load(open("mc_pairs.json")); SEGS = D["segs"]
NXT, GOAL = build(); VS, _ = solve(NXT, GOAL)
def clip_txt(seg, vstar):
    L = []
    for t, s in enumerate(seg["states"]):
        i, j = np.unravel_index(s, (NP, NV))
        line = f"  Step {t}: {fmt_state(i, j)}"
        if vstar: line += f" | best possible: {int(-VS[s])} more steps to reach the flag"
        line += f"  -> action: {ACTS[seg['acts'][t]]}" if t < len(seg["acts"]) else "  (end)"
        L.append(line)
    return "\n".join(L)
def prompt(a, b, cond):
    vs = "vstar" in cond; cot = cond.startswith("cot")
    extra = ("\nFor each state, 'best possible' is the minimum number of steps an ideal driver would still need to reach the flag from that state." if vs else "")
    tail = ("Think briefly (at most 4 sentences) about which clip put the car in a better position to reach the flag, then finish with a final line exactly of the form 'Answer: 1' or 'Answer: 2'."
            if cot else "Answer with a single digit, 1 or 2.")
    return (RULES + extra + "\n\nTwo short clips of the car's behavior are shown. Decide which clip shows the car behaving better, i.e. doing a better job of getting to the flag.\n\n"
            f"Clip 1:\n{clip_txt(a, vs)}\n\nClip 2:\n{clip_txt(b, vs)}\n\n" + tail)
def parse(txt, cot):
    if cot:
        m = re.findall(r"Answer:\s*\**\s*([12])\b", txt, re.I)
        return {"1": "A", "2": "B"}[m[-1]] if m else None
    m = re.findall(r"\b([12])\b", txt); return {"1": "A", "2": "B"}[m[0]] if m else None
def pick_pairs(n, seed):
    rng = random.Random(seed); T = D["test"]
    tiers = [[t for t in T if 2 <= abs(t["dR"]) < 4], [t for t in T if 4 <= abs(t["dR"]) < 8], [t for t in T if abs(t["dR"]) >= 8]]
    out = []
    for tier in tiers:
        rng.shuffle(tier); out += tier[: n // 3]
    # balance which side is regret winner
    rng.shuffle(out); return out
def feats(seg):
    i, j = np.unravel_index(seg["states"][-1], (NP, NV)); p, v = center(i, j)
    return dict(pos=p, speed=abs(v), energy=0.5 * v * v + 0.0025 * math.sin(3 * p) / 3)
def run(a):
    from openai import OpenAI
    c = OpenAI(base_url=a.base_url, api_key="x"); cot = a.cond.startswith("cot")
    def ask(txt):
        r = c.chat.completions.create(model=a.model, temperature=0, max_tokens=260 if cot else 8, messages=[{"role": "user", "content": txt}])
        return r.choices[0].message.content
    with open(a.out, "w") as f:
        for t in pick_pairs(a.n, a.seed):
            A, B = SEGS[t["a"]], SEGS[t["b"]]
            r1, r2 = ask(prompt(A, B, a.cond)), ask(prompt(B, A, a.cond))
            fa, fb = feats(A), feats(B)
            f.write(json.dumps(dict(model=a.model, cond=a.cond, a=t["a"], b=t["b"], dR=t["dR"], regret_winner=t["regret_winner"], raw_ab=r1, raw_ba=r2,
                ab=parse(r1, cot), ba=parse(r2, cot), end_pos_winner="A" if fa["pos"] > fb["pos"] else "B",
                end_speed_winner="A" if fa["speed"] > fb["speed"] else "B", end_energy_winner="A" if fa["energy"] > fb["energy"] else "B")) + "\n"); f.flush()
def logit_b(x, y, iters=50):
    b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-b * x)); g = (x * (y - p)).sum(); h = -(x * x * p * (1 - p)).sum() - 1e-6
        b -= g / h
    return b
def analyze(files):
    for fn in files:
        rows = [json.loads(l) for l in open(fn)]
        ok = [r for r in rows if r["ab"] and r["ba"] and ((r["ab"] == "A") == (r["ba"] == "B"))]
        k = sum(r["ab"] == r["regret_winner"] for r in ok); lo, hi = wilson(k, len(ok))
        aonly = sum(1 for r in rows for z in (r["ab"], r["ba"]) if z == "A") / max(1, 2 * len(rows))
        print(f"\n{fn}  [{rows[0]['model']} / {rows[0]['cond']}]  n={len(rows)} consistent={len(ok)} flip={1-len(ok)/len(rows):.2f} share-of-'A'-answers={aonly:.2f}")
        print(f"  regret-winner agreement {k}/{len(ok)}={k/max(1,len(ok)):.2f} [{lo:.2f},{hi:.2f}]")
        for nm in ("end_pos_winner", "end_speed_winner", "end_energy_winner"):
            print(f"  agrees with {nm}: {sum(r['ab']==r[nm] for r in ok)/max(1,len(ok)):.2f}")
        # per-|dR| tier
        for lo_, hi_ in ((2, 4), (4, 8), (8, 1e9)):
            s = [r for r in ok if lo_ <= abs(r["dR"]) < hi_]
            if s: print(f"  |dR| in [{lo_},{hi_}): {sum(r['ab']==r['regret_winner'] for r in s)}/{len(s)}")
        # soft preference (avg both orders, count invalid as 0.5) -> logistic weight b on dV difference (G is tied)
        x, y = [], []
        for r in rows:
            va = (1.0 if r["ab"] == "A" else 0.0 if r["ab"] == "B" else .5); vb = (1.0 if r["ba"] == "B" else 0.0 if r["ba"] == "A" else .5)
            y.append((va + vb) / 2); x.append(r["dR"] / 5.0)
        x, y = np.array(x), np.array(y); rng = np.random.default_rng(0)
        bs = [logit_b(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(500))]
        print(f"  fitted weight b on dV (tau absorbed): {logit_b(x,y):+.3f}  95% boot [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]  (b>0 => regret-like)")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="qwen2.5:7b"); ap.add_argument("--cond", default="direct", choices=["direct", "vstar", "cot", "cot_vstar"])
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", default="out.jsonl")
    ap.add_argument("--base-url", default="http://localhost:11434/v1"); a = ap.parse_args()
    if a.mode == "run": run(a)
    elif a.mode == "prompt": t = pick_pairs(3, 7)[0]; print(prompt(SEGS[t["a"]], SEGS[t["b"]], a.cond))
    else: analyze(a.files)
