"""
h3_reward_learning.py -- H3: does assuming the wrong preference model when learning a reward
hurt the resulting policy, and do LLM-judge labels (which follow partial return) give worse
policies under the true reward R* than human labels (which follow regret)?

For each label source (human, Llama-3.1-8B, Qwen2.5-7B; same 1,793 delivery-task pairs) and
each assumed preference model, learn a 6-dim reward vector with the repo's training code
(learn_advantage.algorithms.advantage_learning.train, which uses RewardFunctionPR /
RewardFunctionRegret), derive the optimal policy for the learned reward by value iteration,
and score it under R* with the repo's scaled-return formula
    scaled = (avg_return - random_avg_return) / (optimal_avg_return - random_avg_return)
(1 = optimal, 0 = uniform random, < 0 worse than random). This mirrors get_scaled_return in
learn_advantage/analysis/get_scaled_returns.py, which can't be imported (it parses CLI args
at import time); it uses the same rl_algos functions.

Corrected V*: RewardFunctionRegret estimates V*_w(s) as a (soft) max over a policy library's
successor features. We use the library shipped with the human dataset
(DELIVERY_MDP_succ_feats.npy, 69 policies), which reproduces V* from value_iteration exactly
under R* (checked below: max error 0.000, V* = 0 at terminal cells). We do NOT use the repo's
learn_successor_feature_iter, which drops the reward of entering a terminal state.

Labels are P(A preferred): human ties = 0.5; LLM labels average the two display orders
(inconsistent -> 0.5, etc.), as in fit_llm.py.

Training is deterministic (train() calls torch.manual_seed(0), full-batch Adam), so seeds
would give identical runs. Variability is estimated by a pair bootstrap instead: resample the
training pairs with replacement, retrain, rescore.

Run from the repo root:
    venv/bin/python h3_reward_learning.py --sanity            # human + regret only
    venv/bin/python h3_reward_learning.py --n_boot 20         # full table
Outputs: results/h3_reward_learning.{txt,json} (refuses to overwrite).
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from learn_advantage.algorithms.advantage_learning import train
from learn_advantage.algorithms.rl_algos import (
    value_iteration, build_pi, iterative_policy_evaluation, get_gt_avg_return, build_random_policy)
from fit_llm import load_llm_labels
from load_human_prefs import load_human_prefs, HUMAN_DIR

GAMMA = 0.999
LLM_FILES = {"llama3.1-8b": "data/llm_labels/llama3.1-8b_full.jsonl",
             "qwen2.5-7b": "data/llm_labels/qwen2.5-7b_full.jsonl"}


def make_args(assum, succ_feats, lr, n_iters):
    return SimpleNamespace(
        gamma=GAMMA, LR=lr, N_ITERS=n_iters, preference_assum=assum, device=torch.device("cpu"),
        use_extended_SF=False, generalize_SF=False, include_actions=False, learn_oaf=False,
        succ_feats=succ_feats if assum == "regret" else None, succ_q_feats=None,
        extra_details="", preference_model="", mode="")


class Scorer:
    """Scaled return under R*, cached optimal and random baselines."""

    def __init__(self, env, gt):
        self.env, self.gt = env, np.array(gt, dtype=float)
        self.opt = get_gt_avg_return(gt_rew_vec=self.gt, env=env)
        V_rand = iterative_policy_evaluation(build_random_policy(env=env), rew_vec=self.gt, env=env)
        self.rand = np.sum(V_rand) / env.n_starts

    def __call__(self, w):
        _, Q = value_iteration(rew_vec=np.array(w, dtype=float), gamma=GAMMA, env=self.env)
        V = iterative_policy_evaluation(build_pi(Q, env=self.env), rew_vec=self.gt, env=self.env)
        return float((np.sum(V) / self.env.n_starts - self.rand) / (self.opt - self.rand))


def learn(X, y, assum, succ_feats, lr, n_iters):
    labels = np.stack([y, 1.0 - y], axis=1)  # repo convention: [P(first), P(second)]
    Xin = X if assum == "regret" else X[:, :, :6]
    w, _, final_loss, _ = train(aX=Xin, ay=labels, args=make_args(assum, succ_feats, lr, n_iters),
                                plot_loss=False)
    return np.array(w, dtype=float), float(final_loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="only human labels + regret assumption")
    ap.add_argument("--n_boot", type=int, default=20, help="pair-bootstrap retrains per cell")
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--n_iters", type=int, default=5000)
    ap.add_argument("--out", default="results/h3_reward_learning")
    a = ap.parse_args()
    if not a.sanity:
        for ext in (".txt", ".json"):
            if os.path.exists(a.out + ext):
                sys.exit(f"{a.out + ext} exists; refusing to overwrite")

    d = load_human_prefs()
    env, gt, V = d["env"], d["gt_rew_vec"], d["V"]
    X = np.load(HUMAN_DIR + "DELIVERY_MDP_segment_pair_features_regret_form.npy", allow_pickle=False)
    succ = np.load(HUMAN_DIR + "DELIVERY_MDP_succ_feats.npy", allow_pickle=False)

    # Corrected-V* check for the regret learner's policy library.
    lib_V = np.einsum("pxyf,f->pxy", succ, gt).max(0)
    nonterm = np.array([[not (env.is_terminal(i, j) or env.is_blocked(i, j)) for j in range(env.width)]
                        for i in range(env.height)])
    vstar_err = float(np.abs(lib_V - V)[nonterm].max())

    score = Scorer(env, gt)
    lines = [f"Corrected V* check: max |max_pi psi.w* - V*_value_iteration| on non-terminal cells = {vstar_err:.4f}",
             f"Baselines under R*: optimal avg return {score.opt:.3f}, uniform-random {score.rand:.3f}",
             f"R* itself -> scaled return {score(gt):.3f} (should be 1)"]
    print("\n".join(lines), flush=True)

    sources = {"human": d["y"]}
    for name, path in LLM_FILES.items():
        lab = load_llm_labels(path)
        assert len(lab) == len(X), f"{path}: only {len(lab)} pairs fully parsed"
        sources[name] = np.array([np.mean(lab[i]) for i in range(len(X))])

    G, dV = d["G"], d["dV"]
    def sgn(s): return np.sign(np.round(s, 6))
    pr, rg = sgn(G[:, 0] - G[:, 1]), sgn((G + dV)[:, 0] - (G + dV)[:, 1])
    disc = np.where((pr != 0) & (rg != 0) & (pr != rg))[0]
    subsets = {"all 1793 pairs": np.arange(len(X)), f"{len(disc)} discriminating pairs": disc}

    if a.sanity:
        t0 = time.time()
        w, loss = learn(X, sources["human"], "regret", succ, a.lr, a.n_iters)
        print(f"\nSANITY human labels + regret assumption (all pairs): scaled return = {score(w):.3f}"
              f"   learned w = {np.round(w / np.abs(w).max(), 3).tolist()} (normalised)  "
              f"loss {loss:.4f}  [{time.time() - t0:.0f}s]")
        print(f"R* normalised = {np.round(np.array(gt) / np.abs(gt).max(), 3).tolist()}")
        return

    rng = np.random.default_rng(0)
    results = []
    for sub_name, idx in subsets.items():
        boots = [rng.choice(idx, len(idx), replace=True) for _ in range(a.n_boot)]
        for src, y in sources.items():
            for assum in ("regret", "pr"):
                t0 = time.time()
                w, loss = learn(X[idx], y[idx], assum, succ, a.lr, a.n_iters)
                point = score(w)
                bs = [score(learn(X[b], y[b], assum, succ, a.lr, a.n_iters)[0]) for b in boots]
                r = dict(subset=sub_name, source=src, assumption=assum, scaled_return=point,
                         boot_mean=float(np.mean(bs)) if bs else None,
                         boot_sd=float(np.std(bs, ddof=1)) if len(bs) > 1 else None,
                         boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
                         boot_frac_near_opt=float(np.mean(np.array(bs) > 0.9)) if bs else None,
                         boot=bs, w=w.tolist(), final_loss=loss, seconds=round(time.time() - t0, 1))
                results.append(r)
                print(f"{sub_name:<26} {src:<12} {assum:<7} scaled {point:+.3f}  boot mean {r['boot_mean']:+.3f} "
                      f"sd {r['boot_sd']:.3f} CI [{r['boot_ci'][0]:+.3f}, {r['boot_ci'][1]:+.3f}]  "
                      f"[{r['seconds']:.0f}s]", flush=True)

    hdr = (f"{'subset':<26} {'labels':<12} {'assumed':<8} {'scaled return':>13}  "
           f"{'bootstrap mean ± sd':>20}  {'95% bootstrap CI':>18}  {'boot >0.9':>9}")
    table = [hdr] + [f"{r['subset']:<26} {r['source']:<12} {r['assumption']:<8} {r['scaled_return']:>+13.3f}  "
                     f"{r['boot_mean']:>+12.3f} ± {r['boot_sd']:.3f}  "
                     f"[{r['boot_ci'][0]:+.3f}, {r['boot_ci'][1]:+.3f}]  {r['boot_frac_near_opt']:>9.2f}"
                     for r in results]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines + [f"lr={a.lr} n_iters={a.n_iters} n_boot={a.n_boot}", ""] + table) + "\n")
    with open(a.out + ".json", "w") as f:
        json.dump(dict(config=vars(a), vstar_check=vstar_err, opt=score.opt, rand=score.rand,
                       results=results), f, indent=1)
    print("\n" + "\n".join(table))


if __name__ == "__main__":
    main()
