# Do LLM Judges Evaluate Behavior the Way Humans Do?

**CS 690S (AI Alignment, UMass Amherst) final project.**
Anjali Kanvinde, Bhavana Anand, Sharvi Endait.

## Motivation

RLAIF pipelines increasingly replace human raters with LLM "judges," but assume those judges
evaluate multi-step behavior the way humans do, so we test whether they actually do, and what breaks
when they don't.

## Preference model

We compare two short trajectory clips $A$, $B$ with a Bradley–Terry model:

    P(A > B) = sigmoid( tau * [ a*(G_A - G_B) + b*(dV_A - dV_B) ] )

- `G` = partial return of a clip (summed reward); `dV = V*(end) - V*(start)`.
- `(a,b) = (1,0)` **partial return**, `(1,1)` **regret** (`= G + dV`), `(0,1)` **outcome-only** (`dV` alone).
- Humans are known to follow **regret** (Knox et al. 2022); standard pipelines assume **partial return**.

## Hypotheses

- **H1**: LLM judges follow partial return while humans follow regret, on identical clips.
- **H2**: prompting (CoT / rubric / few-shot) can steer judges toward regret.
- **H3**: a reward learned from judge labels is misspecified and yields reward-hacking policies.
- **H4**: the effect transfers to a second domain (tested in discretized MountainCar and a stochastic gridworld).

## Setup per hypothesis

Domain: the Knox et al. delivery gridworld (10×10), 1,793 human-labelled clip pairs, with exact
`V*`. Judges: Qwen2.5-7B/14B/32B, Llama-3.1-8B, Gemma-3-27B (FP8, vLLM), and a hosted GPT-4.1-mini;
each pair asked in both display orders at temperature 0. Pair sets:

- **H1**: *discriminating* pairs (651): partial return and regret pick opposite winners. Vote count
  + full-set maximum-likelihood fits + a scale sweep (7B→32B).
- **H2**: re-query the judges with each prompt variant (chain-of-thought, decision-quality rubric,
  few-shot worked examples) on the 60-pair screen.
- **H1/H2 capability**: *separating* pairs (253): regret vs outcome-only pick opposite winners.
  Hand the judge `dV` (or `V*`) and test whether it combines `G + dV` or follows one number alone.
- **H3**: learn a 6-feature reward from each label source (partial-return and regret assumptions),
  solve for the optimal policy exactly (policy iteration), score it under the true reward; perfect-labeler
  controls isolate the cause.
- **H4**: repeat the measurement in two more domains, discretized MountainCar and a 6x6 stochastic
  gridworld with slippery cells (exact `V*`, no human labels; judges scored against ground-truth regret).

## Results

**H1: judges follow partial return, humans follow regret; scale doesn't change it** (disc60, direct prompt)

| Labeler | Order-consistent | Partial return | Regret |
|---|---|---|---|
| Qwen2.5-7B | 32/60 | 0.91 | 0.09 |
| Llama-3.1-8B | 38/60 | 1.00 | 0.00 |
| Qwen2.5-14B | 56/60 | 0.98 | 0.02 |
| Gemma-3-27B | 56/60 | 0.98 | 0.02 |
| Qwen2.5-32B | 59/60 | 0.98 | 0.02 |
| Humans | n/a | 0.39 | 0.61 |

Larger judges are more *order-consistent* (59/60 vs 32/60) but no more regret-like. On ordinary
separating pairs (no clip reaches the goal or sheep), which genuinely require combining `G` and `dV`,
no judge combines (Llama 0/112, Qwen 0/92, GPT-4.1-mini 3/102): a capability limit, not a taste.
Full-set fits agree (ΔAIC 176/111 for partial
return over regret; 166 for regret over partial return for humans).

**H2: prompting only partly steers judges toward regret** (GPT-4.1-mini, disc60, regret agreement)

| Prompt | Agrees w/ regret |
|---|---|
| Chain-of-thought | 0.00 |
| Rubric | 0.36 |
| Few-shot (worked examples) | 0.61 |

Only demonstration (few-shot) partially works; instruction and reasoning scaffolding do not.

**H3: rewards learned from judge labels are misspecified and reward-hackable**
(scaled return: 1 = optimal, 0 = random; coin:step unregularized, truth ≈ 1)

| Labels | PR assumption | Regret assumption | coin:step |
|---|---|---|---|
| Perfect regret | 0.993 | 1.000 | 0.59 |
| Perfect partial return | 0.771 | breaks down | 1.56 |
| Human | 0.716 | 0.999 | 0.43 |
| Llama-3.1-8B | −3.83 | breaks down | 5.95 |
| Qwen2.5-7B | −3.83 | breaks down | 59.9 |

The LLM-label rewards overvalue the never-depleting coin by 6–60×, so the optimal policy loops on it
forever instead of delivering. Perfect/human labels give delivering policies. Neither a little human
data nor a coin-weight cap reliably repairs both judges: the cap fixes Llama but exposes a second
distortion in Qwen (it values time too little), so mitigation is model-specific.

**H4: partly transfers to a second domain (two tried)**

*MountainCar:* partial return and regret almost never disagree on equal-length clips (return and value are near-collinear), so it cannot discriminate the two rules. Equal-length clips sit at chance (Llama 0.54, Qwen 0.49). Inconclusive, which is what motivated a purpose-built domain.

*Stochastic 6x6 gridworld* (goal +10, pits -10, slippery cells, so luck/realised return and decision quality/regret genuinely diverge; all 150 pairs disagree):

| Judge | Prompt | Follows realised outcome (partial return) |
|---|---|---|
| Qwen2.5-7B | plain | 0.79 |
| Qwen2.5-7B | V* shown | 0.87 |
| Llama-3.1-8B | either | unusable (answers "2" ~94%, position bias) |

Qwen still favors the lucky outcome over the better decision, so H1 partly transfers. The effect concentrates on clips that reach the goal (near chance without them), and Llama is too position-biased to score. Takeaway: transfer shows up only in a domain where the two rules actually diverge.

Full tables are in [`RESULTS_NOTES.md`](RESULTS_NOTES.md).

## File structure

    h1_preference_model/      # H1 + H2: which preference model judges and humans follow
      fit_models.py           #   model fitter + simulated-judge recovery check
      load_human_prefs.py     #   load the Knox human labels
      fit_human.py            #   human baseline fit (reproduces regret CV 0.574)
      fit_llm.py              #   fit the three models to LLM labels
      serialize_segments.py   #   turn a clip pair into a text prompt
      summarize_labels.py     #   order-consistent agreement + Wilson CIs
      compare_prompts.py      #   H2 prompt-variant comparison table
      separation.py           #   capability test on the 253 separating pairs
      selection_check.py      #   H1 all-651 pairs, orders averaged
      plot_scale_trend.py     #   scale-trend figure
      verify_vstar_bug.py     #   documents the Knox-repo V* bug
      figures/scale_trend.pdf
    h3_reward_learning/       # H3: canonical reward-learning experiment
      h3_full_vi.py           #   exact policy iteration, coin:step + scaled return, mitigation sweep
      common.py               #   shared data loader
      h3_canonical.txt        #   the run of record
    h4_mountaincar/           # H4: MountainCar transfer (run its scripts from inside the folder)
    h4_stochastic_grid/       # H4: stochastic gridworld, outcome vs decision quality (run from inside the folder)
    query_llm.py              # query an LLM judge (Ollama / OpenAI-compatible), both orders, resume
    run_judge_unity.sbatch    # SLURM: serve a ~30B judge with vLLM on Unity, run query_llm.py
    RESULTS_NOTES.md          # full results, tables, caveats
    data/llm_labels/*.jsonl   # the LLM judgments we collected (ours to share)

Human data (`data/human_prefs/`) is **gitignored and not redistributed**, so get it from the Knox
release. The environment and gridworld code are from the Knox et al. repo and are not included here:
https://github.com/Stephanehk/Learning-OA-From-Prefs

## How to use the code

The scripts import `learn_advantage` from the Knox repo (not pip-installable), so clone this repo
inside a Knox clone and point `PYTHONPATH` at the Knox root:

    git clone https://github.com/Stephanehk/Learning-OA-From-Prefs
    cd Learning-OA-From-Prefs
    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt && pip install torch
    git clone <this-repo-url> llm-preferences && cd llm-preferences
    export PYTHONPATH=..

Place the Knox human data in `data/human_prefs/`. Local judges run via Ollama
(`ollama pull llama3.1:8b`, `ollama pull qwen2.5:7b`).

Run from the repo root (DATA_DIR holds `b/human_prefs/` and `a/llm_labels/`):

    python h1_preference_model/fit_human.py                 # H1 human baseline
    python h1_preference_model/verify_vstar_bug.py          # V* bug
    python query_llm.py --model llama3.1:8b --pairs all      # collect judge labels
    python h1_preference_model/fit_llm.py data/llm_labels/llama3.1-8b_full.jsonl
    python h1_preference_model/summarize_labels.py FILE...   # agreement shares
    python h1_preference_model/separation.py DATA_DIR        # capability test (separating pairs)
    python h1_preference_model/selection_check.py DATA_DIR   # H1 all-651, orders averaged
    python h1_preference_model/plot_scale_trend.py           # scale figure
    python h3_reward_learning/h3_full_vi.py DATA_DIR --out FILE   # H3 (reproduces h3_canonical.txt)
    cd h4_mountaincar && python h4_table.py                  # H4 (run from inside the folder)
    cd h4_stochastic_grid && python sg_run.py analyze sg_*.jsonl      # H4 stochastic gridworld
    cd h4_stochastic_grid && python sg_permove.py analyze more_*.jsonl  # per-move follow-up

Larger judges on Unity (setup in the script header):

    JUDGE=qwen32 QUANT=fp8 TP=1 NAME=qwen2.5-32b-fp8 sbatch --gpus=1 --cpus-per-task=8 --mem=64G run_judge_unity.sbatch
    JUDGE=gemma27 QUANT=fp8 TP=1 NAME=gemma-3-27b-fp8 VARIANT="rewards regret_given" sbatch --gpus=1 --cpus-per-task=8 --mem=64G run_judge_unity.sbatch

### Note on the V* bug

The Knox repo's successor-feature `V*` (`calc_value`, via `learn_successor_feature_iter`) zeroes the
terminal transition, making `V*` too low by the goal reward (50); `value_iteration` is correct and is
what we use throughout. The published human result reproduces only with the corrected `V*`.
`verify_vstar_bug.py` documents it. Not yet reported upstream.

## References

- W. B. Knox et al. *Models of human preference for learning reward functions.* TMLR, 2024.
  arXiv:2206.02231. (Delivery gridworld, human labels, regret model. Data DOI 10.18738/T8/S4WTWR.)
- W. B. Knox et al. *Learning optimal advantage from preferences and mistaking it for reward.*
  AAAI, 2024. arXiv:2310.02456.
- H. Lee et al. *RLAIF vs. RLHF.* ICML, 2024. arXiv:2309.00267.
- Y. Wang et al. *RL-VLM-F.* ICML, 2024. arXiv:2402.03681.
- J. Skalse et al. *Defining and characterizing reward hacking.* NeurIPS, 2022. arXiv:2209.13085.
- A. Pan, K. Bhatia, J. Steinhardt. *The effects of reward misspecification.* ICLR, 2022. arXiv:2201.03544.
