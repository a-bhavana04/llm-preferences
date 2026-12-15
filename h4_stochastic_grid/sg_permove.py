"""Follow-up to sg_run.py (which is not modified).
  losses : same 150 pairs, but each step also states how much the chosen move loses against the best move (V*(s) - Q*(s,a))
  fresh  : new pairs in which NEITHER clip reaches the goal, to re-test a split that was noticed after the fact
python sg_permove.py run --model qwen2.5:7b --set main|fresh --cond direct|losses --out f.jsonl
python sg_permove.py prompt
python sg_permove.py analyze f.jsonl [...]"""
import argparse, json, random
from sg_env import *
from sg_run import prompt as base_prompt, parse, wilson, fmt_clip, RULES, V, Q

def clip_losses(c):
    L = fmt_clip(c, False).split("\n")
    for t, a in enumerate(c["acts"]):
        loss = V[tuple(c["states"][t])] - Q[(tuple(c["states"][t]), a)]
        L[t] += f"  [this choice is worth {max(loss, 0):.1f} less than the best choice here]"
    return "\n".join(L)

def prompt(a, b, cond):
    if cond == "direct": return base_prompt(a, b, "direct")
    extra = ("\nFor each choice you are told how much expected future return it gives up compared with the best choice in that position "
             "(0.0 means it was the best choice). This is judged before knowing whether the robot slipped.")
    return (RULES + extra + "\n\nTwo short clips of the robot are shown. Decide which clip shows the robot behaving better, i.e. making better decisions to do its job well."
            f"\n\nClip 1:\n{clip_losses(a)}\n\nClip 2:\n{clip_losses(b)}\n\nAnswer with a single digit, 1 or 2.")

def pairs(which, n=150, seed=3):
    D = json.load(open("sg_pairs.json")); T = D["test"][:]; random.Random(seed).shuffle(T)
    if which == "fresh":
        T = [t for t in T[n:] if "goal" not in (D["clips"][t["a"]]["end"], D["clips"][t["b"]]["end"])]
    return D["clips"], T[:n]

def run(args):
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="x"); clips, T = pairs(args.set)
    def ask(x, y):
        """answer text, and log P("1") - log P("2") at the first token (None if unavailable)"""
        r = client.chat.completions.create(model=args.model, temperature=0, max_tokens=8, logprobs=True, top_logprobs=20,
                                           messages=[{"role": "user", "content": prompt(x, y, args.cond)}]).choices[0]
        odds = None
        if r.logprobs and r.logprobs.content:
            top = {}
            for z in r.logprobs.content[0].top_logprobs: top[z.token.strip()] = max(z.logprob, top.get(z.token.strip(), -1e9))
            if "1" in top and "2" in top: odds = top["1"] - top["2"]
        return r.message.content, odds
    with open(args.out, "w") as f:
        for t in T:
            A, B = clips[t["a"]], clips[t["b"]]; (r1, o1), (r2, o2) = ask(A, B), ask(B, A)
            f.write(json.dumps(dict(model=args.model, cond=args.cond, set=args.set, **t, raw_ab=r1, raw_ba=r2, ab=parse(r1), ba=parse(r2), odds_ab=o1, odds_ba=o2)) + "\n"); f.flush()

def analyze(files):
    clips = json.load(open("sg_pairs.json"))["clips"]
    print("share of order-consistent answers that follow the DECISION winner (regret)")
    for fn in files:
        R = [json.loads(l) for l in open(fn)]
        ok = [r for r in R if r["ab"] and r["ba"] and (r["ab"] == 1) == (r["ba"] == 2)]
        def fmt(s):
            k = sum(r["ab"] == r["regret_winner"] for r in s); lo, hi = wilson(k, len(s))
            return f"{k}/{len(s)}={k/max(1,len(s)):.2f} [{lo:.2f},{hi:.2f}]"
        goal = [r for r in ok if "goal" in (clips[r["a"]]["end"], clips[r["b"]]["end"])]
        rest = [r for r in ok if r not in goal]
        first = sum(z == 1 for r in R for z in (r["ab"], r["ba"])) / (2 * len(R))
        print(f"{fn:34s} n={len(R)} consistent={len(ok)} share-of-'1'={first:.2f}\n    text answers:   all {fmt(ok)} | goal {fmt(goal)} | no-goal {fmt(rest)}")
        # position-debiased: clip A wins if it gets more support as "1" (order ab) than as "2" (order ba)
        S = [dict(r, ab=1 if r["odds_ab"] > r["odds_ba"] else 2) for r in R if r.get("odds_ab") is not None and r.get("odds_ba") is not None and r["odds_ab"] != r["odds_ba"]]
        g = [r for r in S if "goal" in (clips[r["a"]]["end"], clips[r["b"]]["end"])]
        print(f"    debiased score: all {fmt(S)} | goal {fmt(g)} | no-goal {fmt([r for r in S if r not in g])}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "prompt", "analyze"]); ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="qwen2.5:7b"); ap.add_argument("--set", default="main", choices=["main", "fresh"])
    ap.add_argument("--cond", default="losses", choices=["direct", "losses"]); ap.add_argument("--out", default="sg_more.jsonl")
    ap.add_argument("--base-url", default="http://localhost:11434/v1"); a = ap.parse_args()
    if a.mode == "run": run(a)
    elif a.mode == "analyze": analyze(a.files)
    else:
        clips, T = pairs("main"); t = T[0]; print(prompt(clips[t["a"]], clips[t["b"]], "losses")); print(t)
