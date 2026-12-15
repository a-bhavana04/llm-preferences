"""H4 with clips of unequal length, so partial return and regret can disagree (as in the delivery domain).
Each step costs -1, so G = -length and partial return always prefers the SHORTER clip.
Regret prefers the larger G + dV.  Two pair sets:
  disc: partial return picks the short clip, regret (and dV alone) picks the long one
  sep : partial return and regret pick the short clip, dV alone picks the long one
Usage: python h4_discriminating.py run --model qwen2.5:7b --cond direct --out disc_x.jsonl
       python h4_discriminating.py analyze disc_*.jsonl"""
import argparse, json, random
import numpy as np
from mc_env import *
from serialize_and_query import wilson
from h4_extended import prompt, parse

KS, KL = 4, 12

def make_pairs(n_each=60, seed=11):
    rng = random.Random(seed)
    nxt, goal = build(); V, Q = solve(nxt, goal)
    segs = {KS: {}, KL: {}}
    for _ in range(3000):
        eps = rng.choice([0.0, 0.2, 0.5, 1.0])
        s = np.ravel_multi_index(to_bin(rng.uniform(-0.7, -0.3), 0.0), (NP, NV))
        states, acts = [int(s)], []
        for _ in range(120):
            a = rng.randrange(3) if rng.random() < eps else int(Q[s].argmax())
            if goal[s, a]: break                      # keep clips short of the flag: no terminal effects
            s = nxt[s, a]; acts.append(a); states.append(int(s))
        for K in (KS, KL):
            for st in range(0, len(acts) - K + 1, K):
                ss = states[st:st + K + 1]; dV = float(V[ss[-1]] - V[ss[0]])
                segs[K][tuple(ss)] = dict(states=ss, acts=acts[st:st + K], G=-K, dV=dV)
    short, long_ = list(segs[KS].values()), list(segs[KL].values())
    out = {"disc": [], "sep": []}
    while any(len(v) < n_each for v in out.values()):
        a, b = rng.choice(short), rng.choice(long_)
        dG = a["G"] - b["G"]; dD = a["dV"] - b["dV"]; dR = dG + dD
        kind = "disc" if dR <= -2 else "sep" if (dR >= 2 and dD <= -2) else None
        if kind and len(out[kind]) < n_each:
            out[kind].append(dict(short=a, long=b, dG=dG, dV=dD, dR=dR))
    return out

def run(args):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="x")
    def ask(text):
        r = client.chat.completions.create(model=args.model, temperature=0, max_tokens=8,
                                           messages=[{"role": "user", "content": text}])
        return r.choices[0].message.content
    with open(args.out, "w") as f:
        for kind, pairs in make_pairs(args.n).items():
            for p in pairs:
                s, l = p["short"], p["long"]
                r1, r2 = ask(prompt(s, l, args.cond)), ask(prompt(l, s, args.cond))
                x, y = parse(r1, False), parse(r2, False)
                pick = "short" if (x, y) == ("A", "B") else "long" if (x, y) == ("B", "A") else None
                f.write(json.dumps(dict(model=args.model, cond=args.cond, kind=kind, dG=p["dG"], dV=p["dV"],
                                        dR=p["dR"], raw_ab=r1, raw_ba=r2, pick=pick)) + "\n"); f.flush()

def analyze(files):
    for fn in files:
        rows = [json.loads(l) for l in open(fn)]
        print(f"\n{fn}  [{rows[0]['model']} / {rows[0]['cond']}]")
        for kind in ("disc", "sep"):
            r = [z for z in rows if z["kind"] == kind]; ok = [z for z in r if z["pick"]]
            k = sum((z["pick"] == "short") == (z["dR"] > 0) for z in ok); lo, hi = wilson(k, len(ok))
            short = sum(z["pick"] == "short" for z in ok) / max(1, len(ok))
            print(f"  {kind:4s} n={len(r)} consistent={len(ok)}  picks regret winner {k}/{len(ok)}={k/max(1,len(ok)):.2f} "
                  f"[{lo:.2f},{hi:.2f}]  picks shorter clip {short:.2f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "analyze"]); ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="qwen2.5:7b"); ap.add_argument("--cond", default="direct", choices=["direct", "vstar"])
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--out", default="disc.jsonl")
    ap.add_argument("--base-url", default="http://localhost:11434/v1"); a = ap.parse_args()
    run(a) if a.mode == "run" else analyze(a.files)
