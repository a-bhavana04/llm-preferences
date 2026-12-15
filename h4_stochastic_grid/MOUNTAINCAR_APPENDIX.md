# Appendix: discretised MountainCar (exploratory transfer test)

We first tried MountainCar as the second domain. With equal-length (4-step) clips every non-goal clip has the same return,
so partial return cannot separate any pair and the test only asks whether a judge can find the lower-regret clip.
With 1/2 answer labels and 150 pairs, both judges were at chance on the plain prompt (Llama-3.1-8B 0.54, Qwen-2.5-7B 0.49)
and above chance when V* was shown (0.74, 0.65).

We also built a version with 4-step and 12-step clips, where return (equal to minus the length) and regret can disagree.
Qwen did not follow partial return there: it mostly picked the longer clip, and with V* shown it followed the V* change alone.
Length and progress are linked in that design, so a preference for longer clips would look the same.
Llama's answers in the unequal-length test were too position-biased to use.

Full table and caveats: `h4-mountaincar/H4_SUMMARY.md`.
