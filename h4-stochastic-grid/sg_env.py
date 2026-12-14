"""Stochastic delivery-style gridworld. Exact solve; clips with LUCKY/UNLUCKY realized outcomes.
Grid 6x6, start (0,0), goal (5,5) reward +10 terminal, step -1, 'ice' cells where move slips. Slip prob p: action replaced by random.
Risky shortcut: path along cells adjacent to a pit (-10 terminal) where slips may fall in."""
import numpy as np, random, itertools
N = 6; START = (0, 0); GOAL = (5, 5)
PITS = {(2, 3), (3, 3), (4, 3)}      # fall in = -10 terminal
ICE = {(1, 3), (5, 3), (2, 2), (3, 2), (4, 2), (2, 4), (3, 4), (4, 4)}  # slip cells (neighbors of pits)
P_SLIP = 0.4
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]; DN = ["up", "down", "left", "right"]
def move(s, d):
    r, c = s[0] + DIRS[d][0], s[1] + DIRS[d][1]
    return (r, c) if 0 <= r < N and 0 <= c < N else s
def outcomes(s, a):
    """list of (prob, next_state, reward, done)"""
    acts = [(1.0, a)] if s not in ICE else [(1 - P_SLIP + P_SLIP / 4, a)] + [(P_SLIP / 4, b) for b in range(4) if b != a]
    out = []
    for p, b in acts:
        t = move(s, b)
        if t in PITS: out.append((p, t, -10.0, True))
        elif t == GOAL: out.append((p, t, 10.0, True))
        else: out.append((p, t, -1.0, False))
    return out
STATES = [(r, c) for r in range(N) for c in range(N) if (r, c) not in PITS]
def solve(iters=500):
    V = {s: 0.0 for s in STATES}
    for _ in range(iters):
        for s in STATES:
            if s == GOAL: continue
            V[s] = max(sum(p * (r + (0 if d else V[t])) for p, t, r, d in outcomes(s, a)) for a in range(4))
    for p_ in PITS: V[p_] = 0.0
    Q = {(s, a): sum(p * (r + (0 if d else V[t])) for p, t, r, d in outcomes(s, a)) for s in STATES if s != GOAL for a in range(4)}
    return V, Q
if __name__ == "__main__":
    V, Q = solve(); print("V*(start)=", round(V[START], 2))
    s = START; path = [s]
    for _ in range(30):
        a = max(range(4), key=lambda a: Q[(s, a)]); s = move(s, a); path.append(s)
        if s == GOAL: break
    print("greedy (no-slip) path:", path)
