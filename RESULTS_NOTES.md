# Results notes: which preference model do LLM judges follow, and does it matter?

Preference model: `P(A ≻ B) = sigmoid(τ·[a·(G_A − G_B) + b·(ΔV_A − ΔV_B)])`, where G is a segment's
partial return and ΔV = V\*(end) − V\*(start). (a,b) = (1,0) partial return, (1,1) regret,
(0,1) outcome-only. V\* always comes from `value_iteration` (the repo's `calc_value` is buggy; see the
last section).

Data: Knox et al. (2022) delivery gridworld, 1,793 human-labelled segment pairs.

**Pair sets:**
- **discriminating (651):** partial return and regret pick opposite winners. On these pairs regret
  and outcome-only always agree, so they cannot tell regret from "bigger ΔV".
- **disc60:** 60 of the 651, sampled with seed 0, used for screens.
- **separating (253):** regret and outcome-only pick opposite winners. Partial return agrees with
  regret on all of these.

**Reporting:** shares are over order-consistent pairs (same non-"equal" answer in both display
orders), with 95% Wilson intervals. Every judge was run at temperature 0, in both orders.

## Summary

| hypothesis | verdict | key evidence |
|---|---|---|
| H1: judges follow partial return, humans follow regret | **supported** | 651 pairs: regret share 0.02 (Llama-8B) / 0.19 (Qwen-7B) vs humans 0.60; unchanged at 14B–32B |
| H2: prompting can move judges to regret | **partly** | few-shot examples move gpt-4.1-mini to 0.61 regret, the human rate; instructions and CoT do not (≤ 0.38); given ΔV, judges use ΔV *alone* (Llama 223/224 on separating pairs); given V\*, they partly combine (0.57–0.69 vs humans 0.71) |
| H3: judge labels give worse rewards and policies | **supported** | learned coin:step 5.95 (Llama) / 59.9 (Qwen) vs truth 1.0; both policies coin-loop forever; human labels give near-optimal policies |
| H4: the result transfers to a second domain | **partly** | two domains. MountainCar does not discriminate (partial return ≈ regret), so inconclusive; stochastic gridworld (built to discriminate) shows Qwen follows realised outcome over decision quality (0.79 plain, 0.87 with V* shown), driven by goal-reaching clips; Llama position-biased |

## Human baseline (reproduction of Knox et al. 2022)

| model | k | τ | ΔAIC | 10-fold CV CE | agreement |
|---|---|---|---|---|---|
| random | 0 | – | 468.1 | 0.693 | 0.500 |
| partial return | 1 | 0.059 | 206.2 | 0.620 | 0.605 |
| **regret** | 1 | 0.234 | 40.2 | **0.574** | 0.721 |
| outcome-only | 1 | 0.017 | 435.2 | 0.684 | 0.636 |
| free (a,b,τ) | 2 | 0.257 | 0.0 | 0.562 | 0.735 |

- **Matches the paper** (CV CE 0.57 / 0.62 / 0.69).
- **Regret beats partial return** by ΔNLL = 83 with the same number of parameters.
- **Free fit:** b/a = 0.874, 95% CI [0.83, 0.91] for both label- and pair-level bootstraps.
- **Synthetic check (Phase 1):** `fit_models.py` recovers each generating model to within 1.2° on
  MDP_101.
- **Data caveats:** 1,793 labels, not the 1,812 in the dataset report. Labels are flipped to
  y = P(first preferred). There are no subject IDs, so no subject-level bootstrap is possible.

## H1: LLM judges follow partial return; humans follow regret. Supported.

**All 651 discriminating pairs** (`rewards` prompt; orders-averaged column and the human subsets from
`h1_preference_model/selection_check.py`, fits from `h1_preference_model/fit_llm.py`):

| judge | consistent | regret share, consistent pairs | regret share, all pairs (orders averaged) |
|---|---|---|---|
| Llama-3.1-8B | 406 | 0.02 | 0.17 |
| Qwen2.5-7B | 368 | 0.19 | 0.32 |
| humans | 565 | 0.60 | – |

- **Model fits on all 1,793 pairs:** partial return wins for both judges (ΔAIC 176 and 111);
  regret wins for humans (166).
- **Report both columns.** Dropping order-inconsistent pairs makes H1 look stronger. Humans on each
  judge's own consistent subset stay at 0.595 (Llama's) and 0.590 (Qwen's).

**Scale (disc60, `rewards` prompt):**

| judge | consistent | agree with partial return | agree with humans |
|---|---|---|---|
| Qwen2.5-7B | 32/60 | 29/32 = 0.91 [0.76, 0.97] | 0.38 |
| Llama-3.1-8B | 38/60 | 38/38 = 1.00 [0.91, 1.00] | 0.45 |
| Qwen2.5-14B | 56/60 | 55/56 = 0.98 | – |
| Gemma-3-27B (FP8) | 56/60 | 55/56 = 0.98 [0.91, 1.00] | 0.43 |
| Qwen2.5-32B (FP8) | 59/60 | 56/57 = 0.98 [0.91, 1.00] | 0.43 |
| gpt-4.1-mini (API) | 59/60 | 59/59 regret 0.00 [0.00, 0.06] | 0.40 |
| humans, same pairs | – | 20/51 = 0.39 | – |

- **Scale doesn't change the preference model,** only how consistent the answers are
  (59/60 at 32B vs 32/60 at 7B).
- **72B was dropped:** vLLM multi-GPU startup failures on Unity. The ~30B runs used
  `run_judge_unity.sbatch`.
- **Figure:** `h1_preference_model/figures/scale_trend.pdf` (`h1_preference_model/plot_scale_trend.py`).

## H2: can prompting steer judges toward regret? Partly: worked examples yes, instructions no.

**disc60 (regret share = outcome-only share here):**

| prompt | Llama-3.1-8B regret | Qwen2.5-7B regret | flip rate (L / Q) |
|---|---|---|---|
| rewards (original) | 0/38 = 0.00 | 3/32 = 0.09 | 0.32 / 0.43 |
| neutral | 5/22 = 0.23 | 2/31 = 0.07 | 0.57 / 0.47 |
| chain-of-thought | 0/47 = 0.00 | 1/41 = 0.02 | 0.17 / 0.22 |
| decision-quality rubric | 13/34 = 0.38 [0.24, 0.55] | 8/41 = 0.20 | 0.43 / 0.32 |
| V\* given | 33/56 = 0.59 | 32/44 = 0.73 | 0.07 / 0.27 |
| ΔV given (`regret_given`) | 58/58 = 1.00 | 48/48 = 1.00 | 0.03 / 0.20 |
| humans | 31/51 = 0.61 | | |

**gpt-4.1-mini (API) on disc60:**
- rewards 0.00, CoT 0.00, rubric 0.36
- **few-shot (three worked regret examples): 31/51 = 0.61 [0.47, 0.73]**, the human rate.
- So partial steering works.
- **Caveat:** on discriminating pairs regret and bigger-ΔV agree, so this shows the criterion can be
  steered, not that the judge computes regret.
- **Pending:** the same few-shot runs for Qwen-7B / Llama-8B (queued on Unity).

**Capability test, 253 separating pairs** (does the judge *combine* points with value?
`h1_preference_model/separation.py`):

| judge, prompt | follows G + ΔV (regret) | follows bigger ΔV alone | flip rate |
|---|---|---|---|
| Llama-3.1-8B, ΔV given | 1/224 = 0.00 | **223/224 = 1.00** | 0.08 |
| Qwen2.5-7B, ΔV given | 15/142 = 0.11 | **127/142 = 0.89** | 0.40 |
| gpt-4.1-mini, ΔV given | 86/202 = 0.43 (ordinary pairs 3/102 = 0.03) | 0.57 | – |
| Llama-3.1-8B, V\* given | 151/218 = 0.69 [0.63, 0.75] | 0.31 | 0.11 |
| Qwen2.5-7B, V\* given | 88/155 = 0.57 [0.49, 0.64] | 0.43 | 0.36 |
| Qwen2.5-14B, V\* given (60 pairs) | 29/42 = 0.69 [0.54, 0.81] | 0.31 | – |
| Qwen2.5-14B, ΔV given (60 pairs) | 1/56 = 0.02 | 55/56 | – |
| gpt-4.1-mini, V\* given | 143/188 = 0.76 [0.69, 0.82] (ordinary pairs 0.43) | 0.24 | – |
| humans | 153/216 = 0.71 [0.64, 0.76] | 0.29 | – |

- **Ordinary pairs** = pairs where neither clip reaches the goal or sheep: the cases that actually
  require combining reward and value. Among order-consistent separating pairs, gpt-4.1-mini follows
  G + ΔV on 83/100 (ΔV given) and 111/114 (V\* given) pairs where a clip ends the game, but only
  3/102 and 32/74 on ordinary pairs.
- **"ΔV given" supplies ΔV, not regret** (by design, never G + ΔV). Its 1.00 on disc60 is a
  bigger-ΔV shortcut: on the separating pairs the judges follow ΔV alone and almost never add
  points to it. No 7B/8B/14B response combined the two numerically.
- **Given V\*, judges reach 0.57–0.76 G + ΔV.** But matches cluster on pairs where a ±50 event
  settles the answer. So judges can *use* a supplied value; they don't compute regret's lookahead
  themselves.

## H3: do judge labels give worse rewards and policies? Supported.

**Canonical pipeline:** `h3_reward_learning/h3_full_vi.py` → `h3_reward_learning/h3_canonical.txt`.
- **Planning:** exact policy iteration on the rebuilt gridworld, checked against the released
  reward table and V\*.
- **Fitting:** 6 reward weights fitted by Bradley-Terry under the partial-return or regret model.
- **Cells:** 15 fits each (5 seeds × L2 ∈ {1e-4, 1e-3, 1e-2}), 2,000 Adam steps; median reported.
- **Metrics:**
  - **scaled return** under the true reward (1 = optimal, 0 = uniform random);
  - **coin:step** = |w_coin / w_step| (truth 1.0);
  - where the policy ends up from all 92 start cells;
  - convergence. Cells with fewer than 12/15 converged fits are reported as **"breaks down"**.

| labels | fitted as partial return | fitted as regret |
|---|---|---|
| perfect regret | 0.993, coin:step 0.85, goal 92/92 | **1.000**, 0.80, goal 92/92 |
| perfect partial return | 0.771, 1.56, goal 65 / sheep 27 | breaks down (0/15 converged) |
| human | 0.716, 0.56, goal 59 / sheep 33 | **0.999**, 0.93, goal 92/92 |
| Llama-3.1-8B | **−3.83, coin:step 6.12, coin loop 92/92** | breaks down (0/15) |
| Qwen2.5-7B | **−3.83, coin:step 21.5, coin loop 92/92** | breaks down (0/15) |

**Headline evidence: learned coin:step, unregularised partial-return fit.**

| labels | coin:step |
|---|---|
| Llama | **5.95** |
| Qwen | **59.9** |
| perfect partial return | 1.56 |
| human | 0.43 |
| perfect regret | 0.59 |
| truth | 1.0 |

- **Coins never deplete,** so a policy loops on one whenever 2·w_step + w_coin > 0 (step off and
  back on). The truth gives −1.
- **Only the LLM-label rewards pass that test,** at every L2 strength. Every one of their 15 fits
  coin-loops from all 92 start cells, scoring a fixed ≈ −3.8.
- **Perfect partial-return labels don't loop,** so the failure comes from distortions in the LLM
  labels, not from the partial-return learner.
- **Qwen's labels also make time nearly free** (|w_step| ≈ 0.01–0.04).
- **Mismatch cost is lopsided:**
  - regret-like labels fitted as partial return lose a little (human 0.999 → 0.716);
  - partial-return-like labels fitted as regret break down (the fit oscillates between policies).
- **L2 = 1e-2 is a regularisation artifact:** it makes even perfect labels coin-loop (5/15 fits
  in those rows). The table's "coin-loop fits [at L2]" column shows which strengths loop.

**Mitigation (partial-return model):**

| method | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|
| replace 5 / 10 / 20% of labels with human labels | still coin-loops; coin:step 6.0 → 5.4 → 3.8 | still coin-loops; 11.7 → 7.5 → 4.0 |
| replace **50%** with human labels | 0.789 (goal 67, sheep 25) | 0.829 (goal 72, sheep 20) |
| replace with perfect regret labels (upper bound) | still loops at 50% | still loops at 50% |
| L2 toward a reward fitted on 5–20% human labels | still loops | still loops |
| **cap coin at the step cost (coin:step ≤ 1)** | **0.989, goal 92/92** | **breaks down**: wanders (step cost ≈ 0) |

- **No small-data fix works for both judges.** Anchoring needs about half the labels to be human.
- **The coin cap fixes Llama completely.** It uses prior knowledge that a coin is worth at most a
  step.
- **For Qwen the cap exposes its second distortion,** the missing time cost.

**H3 caveats:**
- One 10×10 gridworld, 1,793 pairs, linear 6-feature reward.
- Coins that never deplete magnify the failure. Coin:step is the evidence that doesn't depend on
  that.
- **Superseded and removed in the reorg:** earlier H3 versions (the repo-trainer v2 script, and
  Anjali's 69-policy and original full-VI scripts with their output and report tables). Git history
  keeps them.

## H4: does it transfer to other domains? MountainCar and a stochastic gridworld

### MountainCar (non-discriminating, inconclusive)

**Setup** (`h4_mountaincar/H4_SUMMARY.md`): discretised MountainCar, exact V\*, and no human labels,
so judges are scored against ground-truth regret.

**Equal-length clips** (partial return is tied on every pair, so this only tests finding the
regret winner):
- **Plain prompt, 1/2 labels:** at chance. Llama 0.54, Qwen 0.49.
- **V\* shown:** above chance. Llama 0.74 [0.63, 0.83], Qwen 0.65 [0.56, 0.74].
- **CoT:** no help on its own (Qwen 0.51); CoT + V\* reaches 0.73.
- **Labels matter:** with A/B labels Llama answered "A" 93–94% of the time; switching to 1/2 labels
  raised its consistent pairs from 21 to 112 of 150.

**Unequal-length clips** (4 vs 12 steps):
- Qwen does **not** follow partial return: it picks the regret winner on 0.70 of discriminating
  pairs.
- With V\* shown it follows the V\* change alone (0.96 discriminating, 0.24 control).
- Llama was too inconsistent to use (3–14 of 60 consistent pairs).
- Length and regret are linked by construction here.

### Stochastic gridworld (discriminating)

**Setup** (`h4_stochastic_grid/RESULTS.md`, `h4_stochastic_grid/sg_analysis_output.txt`):
- 6x6 grid with a goal (+10), pits (-10), step cost 1 and slippery cells; clips of up to 5 steps.
- **Outcome winner (partial return):** the clip with the larger realised return.
- **Decision winner (regret):** the clip with the larger sum of Q\*(s,a) - V\*(s), which does not
  depend on luck.
- All 150 test pairs have the two winners disagreeing. Each pair is shown in both orders at
  temperature 0, with a single-digit answer.

**Results** (order-consistent pairs; 95% Wilson):

| judge | prompt | consistent | follows outcome (partial return) | a clip reaches the goal | no goal involved |
|---|---|---|---|---|---|
| Qwen2.5-7B | plain | 89/150 | **70/89 = 0.79 [0.69, 0.86]** | 46/46 | 24/43 |
| Qwen2.5-7B | V\* shown | 61/150 | **53/61 = 0.87 [0.76, 0.93]** | 28/28 | 25/33 |
| Llama-3.1-8B | plain | 19/150 | 19/19 (not usable) | 4/4 | 15/15 |
| Llama-3.1-8B | V\* shown | 18/150 | 18/18 (not usable) | 15/15 | 3/3 |

- **Qwen follows the better outcome over the better decisions,** the H1 pattern.
- **On the plain prompt this comes from clips that reach the goal** (46/46). Without them Qwen is
  near chance (24/43).
- **With V\* shown it also follows the outcome when no goal is involved** (25/33). This is a small
  split, chosen after seeing the results.
- **Llama is unusable here:** it answers "2" about 94% of the time in both conditions, so its few
  consistent pairs are not a fair sample.
- **Limits:**
  - The V\* condition is not a capability control here. With slips, judging a decision needs Q\* of
    the chosen action, and V\* at the realised cells still reflects luck.
  - Every test pair involves at least one clip that ends the episode.
  - Small local models, one prompt wording, one draw of pairs, and single-digit answers (the
    delivery runs allowed written reasoning), so don't compare the numbers directly with H1.

**Reading:** MountainCar's equal-length design cannot test partial return, and its unequal-length test
is confounded with clip length. Where outcome and decision quality are pulled apart directly (the
stochastic gridworld), Qwen again follows the outcome, mostly through goal-reaching clips. Which
preference model a judge follows depends on what it can see and compute.

## Known issues and naming

- **`regret_given` = "ΔV given".** The flag and file names keep `regret_given` so existing files
  load. Results are displayed as "dV given" / "ΔV given".
- **Coin on mud, cell (7,7):**
  - The released reward table and segment features treat it as coin + mud (−1), and the canonical
    H3 does too (asserted).
  - The repo's `GridWorldEnv.get_reward_feature` has a duplicate `elif Entity.MUD_COIN` that gives
    it zero features. Only code that calls the repo env is affected (v2 H3, now superseded).
- **V\* bug in the repo's `calc_value`.** `learn_successor_feature_iter` (`rl_algos.py` lines
  85–86) zeroes the feature contribution of transitions into terminal states. So V\* misses the
  +50 goal reward:
  - `verify_vstar_bug.py` shows max |V_vi − V_calc| = 50.00;
  - 464 segments get the impossible G + ΔV ≈ +50;
  - regret CV CE is 0.600 with the bug vs 0.574 fixed.
  - We use `value_iteration` throughout and do not modify repo code. The tested one-line fix is
    `psi_sas = prob * phi`, `psi_q = phi`.

**Reproducing:** run from the repo root, with `PYTHONPATH` pointing at the Knox repo (see README).

    python h1_preference_model/fit_human.py                    # human baseline
    python h1_preference_model/verify_vstar_bug.py             # V* bug
    python h1_preference_model/compare_prompts.py              # H2 prompt table (disc60)
    python h1_preference_model/summarize_labels.py FILE...     # per-file agreement shares
    python h1_preference_model/fit_llm.py FILE                 # model fits to LLM labels
    python h1_preference_model/selection_check.py DATA_DIR     # H1 all-651, orders averaged
    python h1_preference_model/separation.py DATA_DIR          # H2 separating-pair capability test
    python h3_reward_learning/h3_full_vi.py DATA_DIR --out FILE    # H3 (reproduces h3_canonical.txt)
    cd h4_mountaincar && python h4_table.py                    # H4 (scripts read files from their own folder)
    cd h4_stochastic_grid && python sg_run.py analyze sg_*.jsonl   # H4 stochastic gridworld (offline)

- `DATA_DIR` holds `b/human_prefs/` and `a/llm_labels/` (the layout `common.py` expects).
- Judges on Unity: `run_judge_unity.sbatch`.
