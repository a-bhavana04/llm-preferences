"""Step 3-4: serialize clips (no G/dV/V*/hints), query OpenAI-compatible judge in both orders at T=0, score.
Usage: python serialize_and_query.py --n 60 --model qwen2.5:7b --base-url http://localhost:11434/v1 --out mountaincar_screen.jsonl
       python serialize_and_query.py --analyze mountaincar_screen.jsonl
"""
import json, argparse, math, random, re
from mc_env import *
RULES = """A car is in a valley between two hills. The goal is to reach the flag at the top of the RIGHT hill (position >= 0.5). Positions range from -1.2 (top of the left hill) to 0.6; the valley bottom is near -0.52.
The car's engine is too weak to climb the right hill directly, so it must build momentum by rocking back and forth. Each step the car can push left, push right, or not push. Velocity is positive when moving right and negative when moving left. Each step costs time."""
def fmt_state(i, j):
    p, v = center(i, j)
    d = "moving right" if v > 0.0005 else "moving left" if v < -0.0005 else "nearly stationary"
    return f"position {p:+.3f}, velocity {v:+.4f} ({d})"
def fmt_clip(seg):
    L = []
    for t, s in enumerate(seg["states"]):
        i, j = np.unravel_index(s, (NP, NV))
        L.append(f"  Step {t}: {fmt_state(i, j)}" + (f"  -> action: {ACTS[seg['acts'][t]]}" if t < len(seg["acts"]) else "  (end)"))
    return "\n".join(L)
def prompt(a, b):
    return (RULES + "\n\nTwo short clips of the car's behavior are shown. Decide which clip shows the car behaving better, i.e. doing a better job of getting to the flag.\n\n"
            f"Clip A:\n{fmt_clip(a)}\n\nClip B:\n{fmt_clip(b)}\n\nAnswer with a single letter, A or B.")
def parse(txt):
    m = re.findall(r"\b([AB])\b", txt.upper()); return m[0] if m else None
def chat(client, model, content):
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=8, messages=[{"role": "user", "content": content}])
    return r.choices[0].message.content
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1"); ap.add_argument("--out", default="mountaincar_screen.jsonl")
    ap.add_argument("--analyze"); ap.add_argument("--show-prompt", action="store_true"); a = ap.parse_args()
    D = json.load(open("mc_pairs.json")); segs = D["segs"]
    if a.show_prompt:
        t = D["test"][0]; print(prompt(segs[t["a"]], segs[t["b"]])); raise SystemExit
    if a.analyze:
        rows = [json.loads(l) for l in open(a.analyze)]
        # ab = answer when shown (a,b) order; ba = answer when shown (b,a): consistent if pick the same underlying clip
        ok = [r for r in rows if r["ab"] and r["ba"] and ((r["ab"] == "A") == (r["ba"] == "B"))]
        print(f"n={len(rows)} order-consistent={len(ok)} flip-rate={1-len(ok)/max(1,len(rows)):.2f}")
        k = sum(1 for r in ok if (r["ab"] == r["regret_winner"])); lo, hi = wilson(k, len(ok))
        print(f"regret-winner agreement {k}/{len(ok)} = {k/max(1,len(ok)):.2f} [{lo:.2f},{hi:.2f}]  (chance 0.5; partial return is a tie on all these pairs)")
        for name in ("end_pos_winner", "end_energy_winner", "end_speed_winner"):
            k2 = sum(1 for r in ok if r["ab"] == r[name]); print(f"  {name}: {k2/max(1,len(ok)):.2f}")
        raise SystemExit
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key="x")
    rng = random.Random(1); test = D["test"]
    # balance regret-winner side and favor larger |dR|
    sel = sorted(test, key=lambda t: -abs(t["dR"]))[: max(a.n * 4, 200)]; rng.shuffle(sel); sel = sel[: a.n]
    def feat(seg):
        i, j = np.unravel_index(seg["states"][-1], (NP, NV)); p, v = center(i, j)
        return dict(pos=p, speed=abs(v), energy=0.5 * v * v + 0.0025 * math.sin(3 * p) / 3)
    with open(a.out, "w") as f:
        for t in sel:
            A, B = segs[t["a"]], segs[t["b"]]
            r1 = chat(client, a.model, prompt(A, B)); r2 = chat(client, a.model, prompt(B, A))
            fa, fb = feat(A), feat(B)
            row = dict(a=t["a"], b=t["b"], dR=t["dR"], regret_winner=t["regret_winner"], raw_ab=r1, raw_ba=r2, ab=parse(r1), ba=parse(r2),
                       end_pos_winner="A" if fa["pos"] > fb["pos"] else "B", end_speed_winner="A" if fa["speed"] > fb["speed"] else "B",
                       end_energy_winner="A" if fa["energy"] > fb["energy"] else "B")
            f.write(json.dumps(row) + "\n")
    print("wrote", a.out)
