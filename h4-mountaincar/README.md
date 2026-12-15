# H4: discretized MountainCar transfer test (standalone, does not touch teammates' repo)
Needs: python3, numpy, `pip install openai`, a local Ollama server (or any OpenAI-compatible endpoint).
1. `python mc_env.py` (sanity: greedy reaches goal in ~81 steps from start, V* start = -81)  [90x200 bins; 40x40 was degenerate: start could not reach goal]
2. `python make_pairs.py` -> prints pair-type distribution, writes mc_pairs.json (already generated)
3. `python serialize_and_query.py --show-prompt` to eyeball the prompt
4. Screen: `python serialize_and_query.py --n 60 --model qwen2.5:7b --out mountaincar_screen.jsonl`  (also llama3.1:8b)
5. `python serialize_and_query.py --analyze mountaincar_screen.jsonl`
Then read ~10 raw_ab/raw_ba lines (max_tokens=8 so they are just letters; raise it + ask for a reason if you want to see reasoning).
Findings so far (no LLM run yet): partial return is a TIE on 100% of pairs (all 4-step non-goal clips have G=-4), so the "partial-return" side of the delivery test cannot be reproduced; the test is "does the judge beat 50% at picking the regret winner". End mechanical energy agrees with the regret winner on 72% of pairs (end speed 66%, end position 50%), so a judge reasoning about momentum should land near 70%, one guessing ~50%.
Caveats: no human labels; discretization (bin-center transitions are optimistic: 81 steps vs ~100+ continuous); G tie means no AIC-style (a,b) fit is identifiable here (b only) -- fit only b.
