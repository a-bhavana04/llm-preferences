# Final project: new results and what to change (Dec 13)

"Regret share" = how often a judge picks the lower-regret clip, among pairs where it answered the same in both orders.

## Fix these before the next submission

1. **The "regret-given" condition supplies ΔV, not regret, by design** (`query_llm.py`: "never G + dV"; `compare_prompts.py` labels it "dV given"). The name is misleading: report it as "ΔV given", not as evidence that judges follow regret. (An earlier version of this report called it a bug. That was wrong.)
2. **On discriminating pairs, regret and outcome-only (ΔV alone) always pick the same clip.** This follows from the definition. So the "Regret" column cannot tell the two apart, for judges or humans. Use the 253-pair control set as well.
3. **Dropping order-inconsistent pairs makes H1 look stronger.** Averaging both orders over all 651 pairs, regret share is 0.17 (Llama) and 0.32 (Qwen), not 0.02 and 0.19. Humans on the judges' own subsets stay at 0.59-0.60. The conclusion holds; report both.
4. **Describe the "direct prompt" precisely.** It is the `rewards` prompt, and replies often contain step-by-step arithmetic (up to 2000 tokens allowed).

Your H1 table itself reproduces exactly (humans 0.60; agreement 0.40 and 0.44).

## H2: can prompting steer judges? (from your existing label files, 60 discriminating pairs)

| Prompt | Llama3.1-8B | Qwen2.5-7B |
|---|---|---|
| reward table | 0.00 | 0.09 |
| neutral | 0.23 | 0.07 |
| chain-of-thought | 0.00 | 0.02 |
| regret rubric | 0.38 | 0.20 |
| V* shown | 0.59 | 0.73 |

Instructions alone do not get judges to human level (0.60). Showing V* moves them there, which points to a capability limit more than a fixed preference. See the control set before claiming they compute regret.

## Control set: 253 pairs where ΔV alone gives the wrong answer

| Who | Follows G + ΔV [95%] |
|---|---|
| Humans | 0.71 [0.64, 0.76] |
| Llama3.1-8B, V* shown | 0.69 [0.63, 0.75] |
| Qwen2.5-14B, V* shown (60 pairs) | 0.69 [0.54, 0.81] |
| Qwen2.5-7B, V* shown | 0.57 [0.49, 0.64] |

Given V*, judges combine it with reward only part of the time.

## H3: do the judges' labels give worse policies? Yes

Reward (6 weights) fitted to each label set, then the induced policy scored on the true reward. Optimal mean return is 41.2. Median over 5 seeds x 3 regularisation strengths.

| Labels | Fitted as partial return | Fitted as regret |
|---|---|---|
| Oracle regret labels | 40.4 (unstable, worst -1481) | 41.2 |
| Human | 9.3 | 41.1 |
| Llama3.1-8B | -495 (never finishes) | -46 |
| Qwen2.5-7B | -495 (never finishes) | -46 |
| Oracle partial-return labels | 14.0 | -46 |

- Under the standard (partial-return) model, the policies from both judges' labels never reach a terminal state from any start.
- **Limitation:** policies are chosen from the 69 whose successor features ship with the data, not by full value iteration. Do full value iteration before publishing.
- Oracle partial-return labels also fall short (14.0), so not all of the loss is the judge.

## H4: MountainCar

### Equal-length clips (the original design; partial return is always tied)

| Judge, prompt | Pairs | Consistent | Picks lower-regret clip [95%] |
|---|---|---|---|
| Qwen, plain | 150 | 115 | 0.52 [0.43, 0.61] |
| Qwen, V* shown | 150 | 85 | 0.69 [0.59, 0.78] |
| Qwen, chain-of-thought | 60 | 49 | 0.51 [0.37, 0.64] |
| Qwen, chain-of-thought + V* | 60 | 37 | 0.73 [0.57, 0.85] |
| Llama, plain | 150 | 21 | 0.76 (not usable) |
| Llama, V* shown | 150 | 19 | 0.89 (not usable) |
| Llama, chain-of-thought + V* | 60 | 29 | 0.72 [0.54, 0.85] |

Qwen is at chance until it is shown V*, with or without chain-of-thought. Llama answers "A" 76-94% of the time.

### New test: 4-step vs 12-step clips (partial return and regret can disagree)

| Qwen2.5-7B | Picks regret winner | Picks shorter clip (partial return) |
|---|---|---|
| plain, discriminating | 33/47 = 0.70 | 0.30 |
| plain, control | 14/42 = 0.33 | 0.33 |
| V* shown, discriminating | 45/47 = 0.96 | 0.04 |
| V* shown, control | 5/21 = 0.24 | 0.24 |

- Unlike in the gridworld, Qwen does **not** follow partial return here. It mostly picks the longer clip, and with V* shown it follows the V* change alone.
- So the H1 result **does not transfer** as it stands. Possible reasons: no per-step rewards are visible to add up, or longer clips simply look like more progress. These runs do not separate the two.
- Llama was consistent on only 3-14 of 60 pairs; leave it out.

## For a conference paper

In order of value:
1. **Reframe the claim:** "Which preference model a judge follows depends on what it can compute." Reward table shown: partial return. V* shown: closer to regret/outcome. No rewards shown: neither.
2. **More and stronger judges:** at least 3 model families and some frontier models. Two 7-8B models will not be enough for reviewers.
3. **A design that separates all three models** (partial return, regret, outcome-only) from the start, in both domains.
4. **Noise control for H3:** flip oracle labels at each judge's disagreement and flip rates, to separate "wrong preference model" from "noisy labeller".
5. **Full value iteration** for H3, and a third domain.
6. **Fix position bias** before scoring (for example, score the A and B token probabilities).
7. **Fit a mixture** of preference models per judge instead of picking one.
8. **Related work:** I found no study testing which preference model an LLM judge follows, but my search was short. Do a proper one before claiming "first". Closest: Knox et al. (arXiv:2206.02231, 2310.02456) and Hatgis-Kessell et al. (arXiv:2501.06416).

## Files and how to rerun

Delivery analyses (`final_analysis/`, DATA_DIR = `final_analysis/data`):

```bash
cd final_analysis && ../h4-mountaincar/venv/bin/python conditions.py data
```

Also `separation.py`, `selection_check.py`, `h3_policies.py`, `h3_robustness.py`.

MountainCar (`h4-mountaincar/`): `h4_extended.py`, `h4_discriminating.py`, `ext_*.jsonl`, `disc_*.jsonl`.
