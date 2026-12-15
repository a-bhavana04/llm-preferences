# H4: stochastic gridworld (luck vs decision quality)

6x6 grid with a goal (+10), pits (-10), step cost 1 and slippery cells. Clips are up to 5 steps.
- Outcome winner (partial return): the clip with the larger realised return.
- Decision winner (regret): the clip with the larger sum of Q*(s,a) - V*(s), which does not depend on luck.

All 150 test pairs have these two disagreeing. Each pair is shown in both orders, temperature 0, single-digit answer.

| Judge | Prompt | Consistent | Follows outcome [95% Wilson] | A clip reaches the goal | No goal involved | Share answering "1" |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | plain | 89 | 0.79 [0.69, 0.86] | 46/46 | 24/43 | 0.31 |
| Qwen2.5-7B | V* shown | 61 | 0.87 [0.76, 0.93] | 28/28 | 25/33 | 0.20 |
| Llama3.1-8B | plain | 19 | 1.00 (not usable) | 4/4 | 15/15 | 0.06 |
| Llama3.1-8B | V* shown | 18 | 1.00 (not usable) | 15/15 | 3/3 | 0.06 |

## Reading
- Qwen favours the better result over the better decisions. On the plain prompt this comes entirely from clips that reach the goal; without them it is at chance.
- With V* shown it also favours the better result when no goal is involved (25 of 33). This is a small, post-hoc split.
- Llama answers "2" about 94% of the time in both conditions, so its consistent pairs are not a fair sample.

## Limits
- **The V* condition is not a capability control here.** With slips, judging a decision needs the expected value of the chosen action (Q*), not the V* of wherever the robot ended up. V* at realised cells still reflects luck. A proper control would show, for each step, how much the chosen move loses against the best move.
- The goal / no-goal split was chosen after seeing the results.
- Every test pair involves at least one clip that ends the episode.
- Small local models, one prompt wording, one random draw of pairs. The main delivery runs let judges write out reasoning; these did not, so do not compare the numbers directly.

The per-move test suggested above has since been run; see H4_SECTION_DRAFT.md for the current table.
