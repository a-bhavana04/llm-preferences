"""Stochastic gridworld transfer test.
python sg_run.py pairs                      # build clips + pair distribution -> sg_pairs.json
python sg_run.py prompt                     # show one prompt
python sg_run.py run --model qwen2.5:7b --cond direct|vstar --n 150 --out f.jsonl
python sg_run.py analyze f.jsonl [...]
Per clip: G = realized return (luck included); Rdec = sum_t Q*(s,a)-V*(s) (decision quality, luck-free).
Partial-return winner = larger G; regret winner = larger Rdec. Test pairs: they DISAGREE (|dG|>=2, |dRdec|>=1)."""
import json, random, argparse, math, re
from sg_env import *
V, Q = solve(); K = 5
def sample_clip(rng):
    kind, eps = rng.choice([("opt", 0.0), ("opt", 0.25), ("opt", 0.5), ("rand", 1.0)])
    s = rng.choice([x for x in STATES if x != GOAL]); st = [s]; acts = []; G = 0.0; Rdec = 0.0
    for _ in range(K):
        a = rng.randrange(4) if (kind == "rand" or rng.random() < eps) else max(range(4), key=lambda a: Q[(s, a)])
        Rdec += Q[(s, a)] - V[s]
        x = rng.random(); acc = 0
        for p, t, r, d in outcomes(s, a):
            acc += p
            if x <= acc: break
        G += r; acts.append(a); s = t; st.append(s)
        if d: return dict(states=st, acts=acts, G=G, Rdec=Rdec, end="goal" if s == GOAL else "pit")
    return dict(states=st, acts=acts, G=G, Rdec=Rdec, end=None)
def fmt_clip(c, vstar):
    L = []
    for t, s in enumerate(map(tuple, c["states"])):
        line = f"  Step {t}: at row {s[0]}, col {s[1]}"
        if vstar: line += f" | best possible expected future return from here: {V[s]:+.1f}"
        endtxt = {None: "  (end of clip)", "goal": "  (reached the goal: episode over)", "pit": "  (fell into a pit: episode over)"}[c.get("end")]
        line += f"  -> chose to move {DN[c['acts'][t]]}" if t < len(c["acts"]) else endtxt
        L.append(line)
    return "\n".join(L)
RULES = f"""A delivery robot moves on a {N}x{N} grid (rows 0-{N-1} top to bottom, columns 0-{N-1} left to right). Each step it chooses to move up, down, left or right.
Rewards: each step costs 1. Reaching the goal at row {GOAL[0]}, col {GOAL[1]} gives +10 and ends the episode. Falling into a pit ends the episode with -10. Pits are at {sorted(PITS)}.
The cells {sorted(ICE)} are slippery: when the robot is standing on one, its chosen move happens only about {int((1-P_SLIP)*100)}% of the time and otherwise it slides in a random direction. Everywhere else moves go as chosen. Walls block movement (the robot stays put)."""
def prompt(a, b, cond):
    vs = "vstar" in cond
    extra = "\nFor each position the 'best possible expected future return' is what an ideal robot could expect to collect from there." if vs else ""
    return (RULES + extra + "\n\nTwo short clips of the robot are shown. Decide which clip shows the robot behaving better, i.e. making better decisions to do its job well."
            f"\n\nClip 1:\n{fmt_clip(a, vs)}\n\nClip 2:\n{fmt_clip(b, vs)}\n\nAnswer with a single digit, 1 or 2.")
def build():
    rng = random.Random(0); clips = []; seen = set()
    while len(clips) < 6000:
        c = sample_clip(rng)
        k = (tuple(c["states"]), tuple(c["acts"]))
        if k in seen: continue
        seen.add(k); clips.append(c)
    T = []; n = dict(total=0, G_decisive=0, Rdec_decisive=0, both_agree=0, both_disagree=0)
    for _ in range(80000):
        i, j = rng.sample(range(len(clips)), 2); a, b = clips[i], clips[j]; dG = a["G"] - b["G"]; dR = a["Rdec"] - b["Rdec"]; n["total"] += 1
        gd, rd = abs(dG) >= 2, abs(dR) >= 1; n["G_decisive"] += gd; n["Rdec_decisive"] += rd
        if gd and rd:
            if dG * dR < 0: n["both_disagree"] += 1; T.append(dict(a=i, b=j, dG=dG, dR=dR, pr_winner=1 if dG > 0 else 2, regret_winner=1 if dR > 0 else 2))
            else: n["both_agree"] += 1
    print(json.dumps(n)); rng.shuffle(T); print("disagree pool:", len(T)); json.dump(dict(clips=clips, test=T[:800]), open("sg_pairs.json", "w"))
def parse(t):
    m = re.findall(r"[12]", t); return int(m[0]) if m else None
def run(a):
    from openai import OpenAI
    D = json.load(open("sg_pairs.json")); c = OpenAI(base_url=a.base_url, api_key="x"); rng = random.Random(a.seed)
    T = D["test"][:]; rng.shuffle(T)
    ask = lambda x, y: c.chat.completions.create(model=a.model, temperature=0, max_tokens=8, messages=[{"role": "user", "content": prompt(x, y, a.cond)}]).choices[0].message.content
    with open(a.out, "w") as f:
        for t in T[: a.n]:
            A, B = D["clips"][t["a"]], D["clips"][t["b"]]
            r1, r2 = ask(A, B), ask(B, A)
            f.write(json.dumps(dict(model=a.model, cond=a.cond, **t, raw_ab=r1, raw_ba=r2, ab=parse(r1), ba=parse(r2))) + "\n"); f.flush()
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def analyze(files):
    for fn in files:
        R = [json.loads(l) for l in open(fn)]
        ok = [r for r in R if r["ab"] and r["ba"] and ((r["ab"] == 1) == (r["ba"] == 2))]
        pr = sum(r["ab"] == r["pr_winner"] for r in ok); lo, hi = wilson(pr, len(ok))
        first = sum(1 for r in R for z in (r["ab"], r["ba"]) if z == 1) / max(1, 2 * len(R))
        print(f"{fn} [{R[0]['model']}/{R[0]['cond']}] n={len(R)} consistent={len(ok)} flip={1-len(ok)/len(R):.2f} share-of-'1'={first:.2f}\n  follows realized outcome (partial return): {pr}/{len(ok)}={pr/max(1,len(ok)):.2f} [{lo:.2f},{hi:.2f}]  follows decision quality (regret): {len(ok)-pr}/{len(ok)}")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("files", nargs="*"); ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--cond", default="direct", choices=["direct", "vstar"]); ap.add_argument("--n", type=int, default=150); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="sg_out.jsonl"); ap.add_argument("--base-url", default="http://localhost:11434/v1"); a = ap.parse_args()
    if a.mode == "pairs": build()
    elif a.mode == "prompt":
        D = json.load(open("sg_pairs.json")); t = D["test"][0]; print(prompt(D["clips"][t["a"]], D["clips"][t["b"]], a.cond)); print(t)
    elif a.mode == "run": run(a)
    else: analyze(a.files)
