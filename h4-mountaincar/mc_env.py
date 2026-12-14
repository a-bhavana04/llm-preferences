"""Discretized MountainCar: build exact MDP, solve V*/Q* by value iteration."""
import numpy as np, math
POS_LO, POS_HI, VEL_LO, VEL_HI, GOAL = -1.2, 0.6, -0.07, 0.07, 0.5
NP, NV = 90, 200
ACTS = {0: "push left", 1: "no push", 2: "push right"}

def step_cont(p, v, a):
    v = v + (a - 1) * 0.001 + math.cos(3 * p) * (-0.0025)
    v = min(max(v, VEL_LO), VEL_HI)
    p = p + v
    if p < POS_LO: p, v = POS_LO, 0.0
    return min(p, POS_HI), v

def to_bin(p, v):
    i = min(NP - 1, max(0, int((p - POS_LO) / (POS_HI - POS_LO) * NP)))
    j = min(NV - 1, max(0, int((v - VEL_LO) / (VEL_HI - VEL_LO) * NV)))
    return i, j

def center(i, j):
    return (POS_LO + (i + .5) * (POS_HI - POS_LO) / NP, VEL_LO + (j + .5) * (VEL_HI - VEL_LO) / NV)

def build():
    S = NP * NV
    nxt = np.zeros((S, 3), dtype=int); goal = np.zeros((S, 3), dtype=bool)
    for i in range(NP):
        for j in range(NV):
            p, v = center(i, j)
            for a in range(3):
                p2, v2 = step_cont(p, v, a)
                nxt[i * NV + j, a] = np.ravel_multi_index(to_bin(p2, v2), (NP, NV))
                goal[i * NV + j, a] = p2 >= GOAL
    return nxt, goal

def solve(nxt, goal, iters=2000):
    V = np.zeros(nxt.shape[0])
    for _ in range(iters):
        Q = -1 + np.where(goal, 0.0, V[nxt])
        Vn = Q.max(1)
        if np.abs(Vn - V).max() < 1e-9: V = Vn; break
        V = Vn
    return V, -1 + np.where(goal, 0.0, V[nxt])

if __name__ == "__main__":
    nxt, goal = build(); V, Q = solve(nxt, goal)
    s = np.ravel_multi_index(to_bin(-0.5, 0.0), (NP, NV))
    print("V*(start)=", V[s], " min V", V.min(), " states with V<-300:", (V < -300).sum())
    # greedy rollout from start
    t = 0
    while t < 500:
        a = Q[s].argmax()
        if goal[s, a]: break
        s = nxt[s, a]; t += 1
    print("greedy steps to goal:", t + 1)
