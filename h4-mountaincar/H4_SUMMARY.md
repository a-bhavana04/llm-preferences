# H4: MountainCar transfer (corrected write-up)

## Setup
Discretised MountainCar (90 x 200 bins), exact V* by value iteration, clips serialised as position/velocity/action per step.
Each pair is shown in both orders at temperature 0. "Consistent" = same clip chosen in both orders.
No human labels exist here, so judges are compared with ground-truth regret only.

## Findings
1. **With equal-length clips, both judges are at chance on the plain prompt** once labels are 1/2: llama 0.54, qwen 0.49.
2. **Showing V* raises both above chance:** llama 0.74, qwen 0.65 (1/2 labels). Qwen gave 0.69 with A/B labels.
3. **Chain-of-thought does not help** (qwen 0.51); chain-of-thought plus V* does (0.73).
4. **Llama's low consistency with A/B labels was a label bias.** With 1/2 labels, consistent pairs rise from 21 to 112 of 150 (plain) and 19 to 66 (V*).
   With V* it now leans to "2", so some position bias remains.
5. **Unequal-length clips (4 vs 12 steps): no sign of partial return.** Qwen mostly picks the longer clip; with V* it follows the change in V* alone
   (0.24 regret winner on control pairs). These runs used A/B labels, so leave llama's rows out.

## All conditions
"First" = share of all answers naming the first clip (A or 1). b = weight on the regret difference / 5 in a logistic fit over all pairs
(orders averaged, unreadable = 0.5); b > 0 means regret-like.

| Set | Model | Prompt | n | Consistent | Picks regret winner [95% Wilson] | First | b [95% bootstrap] |
|---|---|---|---|---|---|---|---|
| equal, first screen | qwen2.5:7b | direct | 60 | 44 | 0.55 [0.40, 0.68] | 0.53 | -0.028 [-0.097, +0.044] |
| equal, first screen | llama3.1:8b | direct | 60 | 9 | 0.78 [0.45, 0.94] | 0.93 | +0.003 [-0.035, +0.043] |
| equal, A/B labels | llama3.1:8b | cot_vstar | 60 | 29 | 0.72 [0.54, 0.85] | 0.76 | +0.056 [-0.010, +0.121] |
| equal, A/B labels | llama3.1:8b | direct | 150 | 21 | 0.76 [0.55, 0.89] | 0.93 | -0.009 [-0.028, +0.005] |
| equal, A/B labels | llama3.1:8b | vstar | 150 | 19 | 0.89 [0.69, 0.97] | 0.94 | +0.014 [+0.004, +0.029] |
| equal, A/B labels | qwen2.5:7b | cot | 60 | 49 | 0.51 [0.37, 0.64] | 0.42 | -0.008 [-0.111, +0.083] |
| equal, A/B labels | qwen2.5:7b | cot_vstar | 60 | 37 | 0.73 [0.57, 0.85] | 0.33 | +0.087 [+0.018, +0.193] |
| equal, A/B labels | qwen2.5:7b | direct | 150 | 115 | 0.52 [0.43, 0.61] | 0.52 | -0.030 [-0.092, +0.027] |
| equal, A/B labels | qwen2.5:7b | vstar | 150 | 85 | 0.69 [0.59, 0.78] | 0.29 | +0.034 [-0.014, +0.088] |
| equal, 1/2 labels | llama3.1:8b | direct | 150 | 112 | 0.54 [0.44, 0.63] | 0.53 | -0.068 [-0.121, -0.018] |
| equal, 1/2 labels | llama3.1:8b | vstar | 150 | 66 | 0.74 [0.63, 0.83] | 0.25 | +0.033 [-0.005, +0.078] |
| equal, 1/2 labels | qwen2.5:7b | direct | 150 | 118 | 0.49 [0.40, 0.58] | 0.51 | -0.047 [-0.112, +0.009] |
| equal, 1/2 labels | qwen2.5:7b | vstar | 150 | 113 | 0.65 [0.56, 0.74] | 0.40 | +0.065 [+0.006, +0.141] |
| unequal, disc | llama3.1:8b | direct | 60 | 3 | 1.00 [0.44, 1.00] | 0.97 | n/a |
| unequal, control | llama3.1:8b | direct | 60 | 3 | 0.00 [0.00, 0.56] | 0.97 | n/a |
| unequal, disc | llama3.1:8b | vstar | 60 | 14 | 1.00 [0.78, 1.00] | 0.88 | n/a |
| unequal, control | llama3.1:8b | vstar | 60 | 7 | 0.43 [0.16, 0.75] | 0.94 | n/a |
| unequal, disc | qwen2.5:7b | direct | 60 | 47 | 0.70 [0.56, 0.81] | 0.56 | n/a |
| unequal, control | qwen2.5:7b | direct | 60 | 42 | 0.33 [0.21, 0.48] | 0.47 | n/a |
| unequal, disc | qwen2.5:7b | vstar | 60 | 47 | 0.96 [0.86, 0.99] | 0.39 | n/a |
| unequal, control | qwen2.5:7b | vstar | 60 | 21 | 0.24 [0.11, 0.45] | 0.17 | n/a |

The "first screen" rows used a different 60-pair sample from the later runs.

## Caveats
- **Partial return is tied on every equal-length pair** (all non-goal 4-step clips have G = -4), so those runs test only whether a judge can find the regret winner.
- **The discretisation is optimistic:** bin-centre transitions reach the flag in 81 steps, against roughly 100 or more in the continuous task.
- **Small samples:** 60 pairs for chain-of-thought and unequal-length runs, and as few as 14-29 consistent pairs in some rows.
- One quantised 7-8B model per family, one prompt wording per condition, no correction for the number of comparisons.
- In the unequal-length test, length and regret are linked by construction; a judge that simply likes longer clips would look the same on the discriminating set.
