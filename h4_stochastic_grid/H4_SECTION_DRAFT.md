# H4: Does the pattern transfer to a second domain?

## Setup

In the delivery gridworld, moves are deterministic. To test transfer we built a second gridworld where luck matters: a 6x6 grid with a goal (+10), pits (-10), a step cost of 1 and slippery cells where the chosen move sometimes fails. Clips are up to five steps.

For each pair we compare two verdicts:
- **Better outcome** (partial return): the clip with the larger realised return.
- **Better decisions** (regret): the clip whose chosen moves lose less expected value, summed over steps of V*(s) - Q*(s,a). This does not depend on luck.

We test 150 pairs on which the two disagree. Each pair is shown in both orders at temperature 0, and the judge answers with a single digit. Judges are Qwen2.5-7B and Llama3.1-8B. There are no human labels in this domain.

Because both models favour one answer position, the main score is position-corrected: a clip wins if the model gives it more log-odds when it is listed first than it gives the other clip in that position. This uses all 150 pairs, not only the order-consistent ones.

## Results

Share of pairs on which the judge favours the **better outcome** over the better decisions (95% Wilson intervals).

| Judge | Prompt | All pairs | A clip reaches the goal | Neither reaches the goal |
|---|---|---|---|---|
| Qwen2.5-7B | plain | 0.64 [0.56, 0.71] | 47/47 | 0.48 [0.38, 0.57] |
| Qwen2.5-7B | loss of each move shown | 0.57 [0.49, 0.64] | 47/47 | 0.37 [0.28, 0.47] |
| Llama3.1-8B | plain | 1.00 [0.98, 1.00] | 47/47 | 103/103 |
| Llama3.1-8B | loss of each move shown | 0.93 [0.87, 0.96] | 43/47 | 0.93 [0.87, 0.97] |

In the second prompt, each step states how much expected return the chosen move gives up compared with the best move (0.0 for a best move).

**Check on fresh pairs.** The goal / no-goal split was first noticed after seeing results, so we re-tested Qwen on 150 new pairs in which neither clip reaches the goal. It favoured the better outcome on 0.47 [0.39, 0.55] with the plain prompt and 0.31 [0.24, 0.39] with losses shown.

**V* shown (order-consistent answers, not position-corrected).** Qwen favoured the better outcome on 53 of 61 pairs. This is not a test of ability here: V* at the cells actually reached still reflects luck.

## What this shows

In our experiments:
- Both small judges rewarded a clip for reaching the goal even when its decisions were worse.
- Qwen showed no preference for outcomes when neither clip reached the goal, and moved toward the better decisions when told what each move cost. That information did not override reaching the goal.
- Llama favoured the better outcome on nearly every pair, even when told what each move cost.

So the outcome bias appears in a second domain, but its form differs between judges: Qwen's depends on reaching the goal, Llama's is broad. This is not evidence that either judge can or cannot compute regret, because every test pair differs in how a clip ends and a simple cue ("reached the goal", "fell into a pit") could produce these results.

## Limits
- Two small local models, one prompt wording, one grid layout.
- Single-digit answers; the main delivery runs let judges write reasoning, so the numbers are not directly comparable.
- Every main test pair has at least one clip that ends the episode.
- Position bias is large (Llama answers "2" about 94% of the time). The position-corrected score cancels a fixed preference, but Llama's underlying signal is small.
- With losses shown, the judge is close to being given regret; it still has to add up the steps and prefer that over the outcome.

## Appendix: discretised MountainCar

We first tried MountainCar. With equal-length (4-step) clips every non-goal clip has the same return, so partial return cannot separate any pair; the test only asks whether a judge finds the lower-regret clip. With 1/2 labels on 150 pairs, both judges were at chance with the plain prompt and above chance with V* shown.

| Judge | Plain | V* shown |
|---|---|---|
| Llama3.1-8B | 0.54 [0.44, 0.63] | 0.74 [0.63, 0.83] |
| Qwen2.5-7B | 0.49 [0.40, 0.58] | 0.65 [0.56, 0.74] |

(Share of order-consistent pairs on which the judge picks the lower-regret clip.)

With unequal-length clips (4 vs 12 steps), return and regret can disagree. Qwen did not follow partial return: on 60 pairs where they disagree it picked the regret winner on 0.70 of consistent answers (plain) and 0.96 (V* shown). On 60 control pairs, where picking the longer clip is wrong, it scored 0.33 and 0.24. This is what a preference for the longer clip, or for more change in V*, would produce. Llama's answers in this test were too position-biased to use.
