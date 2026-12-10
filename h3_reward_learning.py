"""
h3_reward_learning.py -- H3: does assuming the wrong preference model when learning a reward
hurt the resulting policy, and do LLM-judge labels (which follow partial return) give worse
policies under the true reward R* than human labels (which follow regret)?

For each label source and each assumed preference model, learn a 6-dim reward vector with the
repo's training code (learn_advantage.algorithms.advantage_learning.train, which uses
RewardFunctionPR / RewardFunctionRegret), derive the optimal policy for the learned reward by
value iteration, and evaluate it under R*.

Label sources (all on the same 1,793 delivery-task pairs):
    perfect_partial_return, perfect_regret -- CONTROLS: noiseless labels computed from R*
        (1 / 0 by the sign of the G or G+dV difference, 0.5 on exact ties). If perfect
        partial-return labels also break the policy, the failure is the learner + environment,
        not the LLMs.
    human -- recorded human labels (ties = 0.5).
    llama3.1-8b, qwen2.5-7b -- LLM-judge labels averaged over the two display orders
        (inconsistent -> 0.5, etc.), as in fit_llm.py.

Reported per cell (v2, after a code audit):
    * scaled return under R* = (avg - random) / (optimal - random), as in the repo's
      get_scaled_return (1 = optimal, 0 = uniform random). WARNING: this metric has a cliff.
      Coins never deplete in this env and a coin step nets exactly 0 under R* (step -1, coin +1),
      so any learned reward with a positive coin-cell reward (w_step + w_coin > 0) yields a
      policy that loops on a coin forever, which scores a fixed ~-3.817 (avg return -0.5/(1-gamma))
      however good the rest of the reward is. Read it together with:
    * the learned reward normalised by its max-abs (vs R* normalised), and the coin:step ratio
      |w_coin / w_step| (true value 1.0);
    * where the greedy policy ends up from each start cell: goal / sheep / coin loop / other loop;
    * training loss: train() returns the BEST-epoch weights for the regret assumption but the
      FINAL-epoch weights for pr, and in both cases returns losses[-1] (the last epoch's loss,
      which for regret does not belong to the returned weights). We therefore report the loss
      recomputed AT THE RETURNED WEIGHTS, plus min(losses) and losses[-1], and a convergence check.

The 651-pair "discriminating" subset of v1 is dropped as a policy test: on it one feature separates
the labels, the sheep weight diverges (+-hundreds/thousands) and the reward is unidentified, so its
scaled returns were meaningless. Only all-1793-pair results are reported.

Corrected V*: RewardFunctionRegret estimates V*_w(s) as a (soft) max over a policy library's
successor features. We use the library shipped with the human dataset
(DELIVERY_MDP_succ_feats.npy, 69 policies), which reproduces V* from value_iteration exactly
under R* (checked below: max error 0.000, V* = 0 at terminal cells). We do NOT use the repo's
learn_successor_feature_iter, which drops the reward of entering a terminal state.

Known env bug (Knox code, not fixed here): grid_world.get_reward_feature has a duplicate
`elif obj == Entity.MUD_COIN`, so MUD_COIN cells (one, at (7,7)) yield all-zero features; this
affects R* and every learned reward identically, so it does not bias the comparison.

Training is deterministic (train() calls torch.manual_seed(0), full-batch Adam), so seeds
would give identical runs. Variability is estimated by a pair bootstrap instead: resample the
training pairs with replacement, retrain, rescore.

Run from the repo root:
    venv/bin/python h3_reward_learning.py --sanity            # pipeline check: human + regret
    venv/bin/python h3_reward_learning.py --n_boot 20         # full table
Outputs: results/h3_reward_learning_v2.{txt,json} (refuses to overwrite).
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from learn_advantage.algorithms.advantage_learning import train, reward_pred_loss
from learn_advantage.algorithms.models import RewardFunctionPR, RewardFunctionRegret
from learn_advantage.algorithms.rl_algos import (
    value_iteration, build_pi, iterative_policy_evaluation, get_gt_avg_return, build_random_policy)
from learn_advantage.utils.segment_feats_utils import format_X
from fit_llm import load_llm_labels
from load_human_prefs import load_human_prefs, HUMAN_DIR

GAMMA = 0.999
# H3 training is tiny (6 parameters, 1,793 pairs); CPU is fine. CUDA is only for later cluster use.
# (learn_advantage.algorithms.models picks its own device with the same rule, so they agree.)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LLM_FILES = {"llama3.1-8b": "data/llm_labels/llama3.1-8b_full.jsonl",
             "qwen2.5-7b": "data/llm_labels/qwen2.5-7b_full.jsonl"}
FEATS = ["step", "goal", "sheep", "coin", "roadblock", "mud"]


def make_args(assum, succ_feats, lr, n_iters):
    return SimpleNamespace(
        gamma=GAMMA, LR=lr, N_ITERS=n_iters, preference_assum=assum, device=DEVICE,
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


def destinations(w, env, max_steps=300):
    """Follow the greedy policy for w from every start cell. Ties: lowest action index (the
    scored policy splits ties uniformly; exact ties are rare with learned real-valued w)."""
    _, Q = value_iteration(rew_vec=np.array(w, dtype=float), gamma=GAMMA, env=env)
    pi = build_pi(Q, env=env)
    out = {"goal": 0, "sheep": 0, "coin loop": 0, "other loop": 0}
    for s in env.positions():
        if env.is_terminal(*s) or env.is_blocked(*s):
            continue
        cur, visited, phis = s, [], []
        for _ in range(max_steps):
            a = max(range(len(pi[cur])), key=lambda k: (pi[cur][k][0], -k))
            visited.append(cur)
            cur, _, done, phi = env.get_next_state(cur, a)
            phis.append(np.asarray(phi))
            if done:
                out["goal" if env.is_goal(*cur) else "sheep"] += 1
                break
            if cur in visited:  # deterministic policy revisited a state -> cycle
                cyc = phis[visited.index(cur):]
                out["coin loop" if any(p[3] > 0 for p in cyc) else "other loop"] += 1
                break
        else:
            out["other loop"] += 1
    return out


def fmt_dest(dst):
    n = sum(dst.values())
    return ", ".join(f"{k} {v}/{n}" for k, v in dst.items() if v)


def loss_at(w, Xin, labels, assum, args):
    """Cross-entropy (same as train's loss) evaluated at the given weights."""
    if assum == "pr":
        model = RewardFunctionPR(GAMMA, n_features=6)
        dtype = torch.float
    else:
        model = RewardFunctionRegret(args, None, n_features=6)
        dtype = torch.double
    with torch.no_grad():
        model.linear1.weight.copy_(torch.tensor(np.asarray(w)[None, :], dtype=dtype))
        model.to(DEVICE)
        pred = torch.clamp(model(format_X(Xin).to(DEVICE)), min=1e-35)
        y = torch.tensor(labels, dtype=torch.float).to(DEVICE)
        return float(reward_pred_loss(pred, y) / pred.size()[0])


def learn(X, y, assum, succ_feats, lr, n_iters, diagnostics=False):
    labels = np.stack([y, 1.0 - y], axis=1)  # repo convention: [P(first), P(second)]
    Xin = X if assum == "regret" else X[:, :, :6]
    args = make_args(assum, succ_feats, lr, n_iters)
    w, losses, _, _ = train(aX=Xin, ay=labels, args=args, plot_loss=False)
    w = np.array(w, dtype=float)
    if not diagnostics:
        return w, None
    losses = np.asarray(losses, dtype=float)
    k = max(1, len(losses) // 10)
    diag = dict(loss_at_returned_w=loss_at(w, Xin, labels, assum, args),
                loss_min=float(losses.min()), loss_min_epoch=int(losses.argmin()) + 1,
                loss_last_epoch=float(losses[-1]),
                # convergence: loss change over the last 10% of epochs
                loss_change_last10pct=float(losses[-1] - losses[-k - 1]),
                returned_weights="best epoch (min loss)" if assum == "regret" else "final epoch")
    return w, diag


def norm(w):
    w = np.asarray(w, dtype=float)
    return np.round(w / np.abs(w).max(), 3).tolist()


def perfect_labels(score_pair):
    z = np.round(score_pair[:, 0] - score_pair[:, 1], 6)
    return np.where(z > 0, 1.0, np.where(z < 0, 0.0, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true", help="only human labels + regret assumption")
    ap.add_argument("--n_boot", type=int, default=20, help="pair-bootstrap retrains per cell")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n_iters", type=int, default=5000)
    ap.add_argument("--out", default="results/h3_reward_learning_v2")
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
             f"R* itself -> scaled return {score(gt):.3f} (should be 1); destinations: {fmt_dest(destinations(gt, env))}",
             f"R* normalised = {norm(gt)}   (coin:step ratio 1.0; coin-cell net reward w_step+w_coin = 0)",
             f"device={DEVICE}  lr={a.lr}  n_iters={a.n_iters}  n_boot={a.n_boot}"]
    print("\n".join(lines), flush=True)

    G, dV = d["G"], d["dV"]
    sources = {"perfect_partial_return": perfect_labels(G),
               "perfect_regret": perfect_labels(G + dV),
               "human": d["y"]}
    for name, path in LLM_FILES.items():
        lab = load_llm_labels(path)
        assert len(lab) == len(X), f"{path}: only {len(lab)} pairs fully parsed"
        sources[name] = np.array([np.mean(lab[i]) for i in range(len(X))])

    def cell(src, assum, boots):
        t0 = time.time()
        w, diag = learn(X, sources[src], assum, succ, a.lr, a.n_iters, diagnostics=True)
        bs = [score(learn(X[b], sources[src][b], assum, succ, a.lr, a.n_iters)[0]) for b in boots]
        return dict(source=src, assumption=assum, scaled_return=score(w),
                    boot_mean=float(np.mean(bs)) if bs else None,
                    boot_sd=float(np.std(bs, ddof=1)) if len(bs) > 1 else None,
                    boot_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
                    boot_frac_near_opt=float(np.mean(np.array(bs) > 0.9)) if bs else None, boot=bs,
                    w=w.tolist(), w_norm=norm(w), coin_step_ratio=float(abs(w[3] / w[0])),
                    coin_cell_net=float(w[0] + w[3]), destinations=destinations(w, env),
                    **diag, seconds=round(time.time() - t0, 1))

    def describe(r):
        return (f"scaled {r['scaled_return']:+.3f}  w_norm {r['w_norm']}  coin:step {r['coin_step_ratio']:.2f}  "
                f"dest: {fmt_dest(r['destinations'])}\n    loss at returned w ({r['returned_weights']}) "
                f"{r['loss_at_returned_w']:.4f}, min {r['loss_min']:.4f} @epoch {r['loss_min_epoch']}, "
                f"last epoch {r['loss_last_epoch']:.4f}, change over last 10% {r['loss_change_last10pct']:+.2e}")

    # Pipeline check (always first): human labels + regret assumption should be near-optimal.
    print("\nPIPELINE CHECK human + regret (all 1793 pairs):", flush=True)
    check = cell("human", "regret", [])
    check_line = f"PIPELINE CHECK human + regret: {describe(check)}  [{check['seconds']:.0f}s]"
    print(check_line, flush=True)
    if a.sanity:
        return

    rng = np.random.default_rng(0)
    idx = np.arange(len(X))
    boots = [rng.choice(idx, len(idx), replace=True) for _ in range(a.n_boot)]
    results = []
    for src in sources:
        for assum in ("regret", "pr"):
            r = cell(src, assum, boots)
            results.append(r)
            print(f"{src:<23} {assum:<7} {describe(r)}\n    boot mean {r['boot_mean']:+.3f} sd {r['boot_sd']:.3f} "
                  f"CI [{r['boot_ci'][0]:+.3f}, {r['boot_ci'][1]:+.3f}]  [{r['seconds']:.0f}s]", flush=True)

    hdr = (f"{'labels':<23} {'assumed':<7} {'scaled':>7}  {'boot mean ± sd':>16}  {'95% boot CI':>17}  "
           f"{'coin:step':>9}  {'learned w / max|w|  [' + ', '.join(FEATS) + ']':<60}  "
           f"{'policy destinations (start cells)':<40}  {'loss@w':>7}  {'min loss':>8}  {'last-ep':>8}")
    table = [hdr]
    for r in results:
        table.append(
            f"{r['source']:<23} {r['assumption']:<7} {r['scaled_return']:>+7.3f}  "
            f"{r['boot_mean']:>+7.3f} ± {r['boot_sd']:.3f}  [{r['boot_ci'][0]:+.3f}, {r['boot_ci'][1]:+.3f}]  "
            f"{r['coin_step_ratio']:>9.2f}  {str(r['w_norm']):<60}  {fmt_dest(r['destinations']):<40}  "
            f"{r['loss_at_returned_w']:>7.4f}  {r['loss_min']:>8.4f}  {r['loss_last_epoch']:>8.4f}")
    table.append(f"{'R* (truth)':<23} {'':<7} {1:>+7.3f}  {'':>16}  {'':>17}  {1:>9.2f}  {str(norm(gt)):<60}  "
                 f"{fmt_dest(destinations(gt, env)):<40}")
    notes = ["",
             "loss@w = cross-entropy at the returned weights (regret: best epoch; pr: final epoch); "
             "min loss = min over epochs; last-ep = losses[-1] (what train() returns). ln 2 = 0.693 is chance.",
             "scaled = -3.817 is the coin-loop floor (avg return -0.5/(1-gamma)), not a graded score.",
             "The 651-pair discriminating subset is not reported: the reward is unidentified on it "
             "(sheep weight diverges), so it is not a valid policy comparison."]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines + ["", check_line, ""] + table + notes) + "\n")
    with open(a.out + ".json", "w") as f:
        json.dump(dict(config=vars(a), device=str(DEVICE), vstar_check=vstar_err, opt=score.opt,
                       rand=score.rand, gt_norm=norm(gt), pipeline_check=check, results=results), f, indent=1)
    print("\n" + "\n".join(table + notes))


if __name__ == "__main__":
    main()
