"""Seed and regularisation sensitivity for h3_policies.py, plus how often the learned policy never terminates."""
import runpy, io, contextlib, sys, numpy as np
src = open(__file__.replace("h3_robustness", "h3_policies")).read()
exec(src.split('print(f"start states=')[0])
term = (S[:, starts][:, :, 1] + S[:, starts][:, :, 2]) > 0      # ever reaches destination or sheep
print(f"{'labels':22s} {'assumed':8s} {'return min / median / max over 5 seeds x 3 l2':>48s} {'never terminates':>17s}")
for name, y in sets.items():
    rows = np.where(~np.isnan(y))[0]
    for model in ("partial", "regret"):
        rets, loop = [], []
        for l2 in (1e-4, 1e-3, 1e-2):
            for seed in range(5):
                r = fit(y, rows, model, l2=l2, seed=seed)
                rets.append(score(r)[0]); pick = (S[:, starts] @ r).argmax(0)
                loop.append(1 - term[pick, np.arange(len(starts))].mean())
        print(f"{name:22s} {model:8s} {min(rets):14.1f} / {np.median(rets):8.1f} / {max(rets):8.1f} {np.median(loop):22.2f}")
