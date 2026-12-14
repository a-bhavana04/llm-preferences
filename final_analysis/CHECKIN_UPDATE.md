# Updated results section (draft, replaces sections 4-5 of the check-in)

Draft text for the team to check and edit. It does not change the submitted PDF.

## H1: LLM judges and humans follow different models. Supported.

Among the 651 discriminating pairs:

| Judge (reward-table prompt) | n consistent | Regret, consistent pairs | Regret, all 651 pairs (orders averaged) |
|---|---|---|---|
| Llama3.1-8B | 406 | 0.02 | 0.17 |
| Qwen2.5-7B | 368 | 0.19 | 0.32 |
| Humans | 565 | 0.60 | - |

Model fits on all 1,793 pairs (reproduced): partial return is preferred for both judges (AIC gap 176 and 111), regret for humans (166).

Note: on discriminating pairs, "regret" and "change in V* only" always choose the same clip (651 of 651), so these pairs cannot separate the two.

## H2: prompting can steer judges toward regret. Little evidence so far.

Regret share on 60 discriminating pairs: chain-of-thought 0.00 (Llama) and 0.02 (Qwen); regret rubric 0.38 and 0.20; V* shown 0.59 and 0.73.

On 253 control pairs, where V* change alone gives the wrong answer, the share siding with G + change in V* is: humans 0.71, Llama with V* 0.69, Qwen-7B with V* 0.57.

**Do not read this as judges combining points with V*.** On all these pairs partial return picks the same clip as regret, so a judge that sometimes counts points and sometimes compares V* would give the same pattern.

The condition named `regret_given` in the files supplies ΔV only (by design, never G + ΔV). Report it as "ΔV given": judges follow ΔV on both pair sets, so it shows they use a supplied value, not that they follow regret.

## H3: the mismatch degrades learned policies. Supported.

Reward fitted to each label set, optimal policy computed exactly, scored on the true reward (optimum 41.2; median over 3 seeds x 3 regularisation strengths).

| Labels | Fitted as partial return | Fitted as regret |
|---|---|---|
| Oracle regret | 40.4 | 41.2 |
| Human | 9.3 | 41.1 |
| Llama3.1-8B | -501 | -46.4 |
| Qwen2.5-7B | -501 | -43.1 |
| Oracle partial return | 17.4 | -47.6 |

Noise control (oracle labels corrupted at each judge's error rates, independently per pair; 10 draws): about -8 when fitted as partial return, -27 to -41 when fitted as regret. So under partial return the judges' failure comes from systematic errors, not noise alone. Under the regret model, noise explains much of it.

Some fits are unstable (oracle regret fitted as partial return ranges down to -1498).

## H4: transfer to MountainCar. The gridworld finding does not transfer.

- Equal-length clips: both judges are at chance on the plain prompt (Llama 0.54, Qwen 0.49) and above chance with V* shown (0.74, 0.65).
- Unequal-length clips: Qwen does not follow partial return; with V* shown it follows the V* change alone.
- Details and caveats: `h4-mountaincar/H4_SUMMARY.md`.

## Still open

- Reconcile H3 with the team run on branch `results/h3-capability` (same conclusion for partial-return fits of LLM labels; some other cells differ).
- Merge the ~30B judge results from branch `results/32b-judge` (Qwen2.5-32B, Gemma-3-27B) into H1. 72B was attempted and dropped.
- Run those ~30B judges with ΔV supplied on the 253 control pairs: following ΔV on the discriminating pairs cannot by itself show regret.
- V*-given on all discriminating pairs, not only 60.
- Final report and presentation.
