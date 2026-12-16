"""Plays the final policies of both methods on the same new starts and compares them.

python scripts/compare.py runs/diffusion_seed* runs/regression_seed* --out results/compare.json
"""
import argparse
import json
import time

import numpy as np
import torch

from pusht_diffusion.policy import Policy
from pusht_diffusion.rollout import evaluate

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--first-seed", type=int, default=300_000, help="starts not used anywhere else")
p.add_argument("--steps", type=int, default=10, help="DDIM steps for the diffusion policies")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

scores = {}
for run in args.runs:
    start = time.time()
    policy = Policy.load(f"{run}/policy.pt", args.device)
    s = evaluate(policy, args.episodes, args.first_seed, sampler="ddim", steps=args.steps,
                 generator=torch.Generator(args.device).manual_seed(0))
    scores.setdefault(policy.method, []).append(s.tolist())
    print(f"{run}: score {s.mean():.3f}, solved {(s >= 1).mean():.3f}, {(time.time() - start) / 60:.1f} min", flush=True)

rng = np.random.default_rng(0)
out = dict(episodes=args.episodes, first_seed=args.first_seed, steps=args.steps, methods={}, scores=scores)
for method, s in scores.items():
    s = np.array(s)
    out["methods"][method] = dict(score=s.mean(), solved=(s >= 1).mean(), score_per_seed=s.mean(1).tolist(),
                                  solved_per_seed=(s >= 1).mean(1).tolist())
if len(scores) == 2:
    d, r = np.array(scores["diffusion"]), np.array(scores["regression"])
    pick = rng.integers(0, args.episodes, (10_000, args.episodes))
    for name, gap in (("score", d.mean(0) - r.mean(0)), ("solved", (d >= 1).mean(0) - (r >= 1).mean(0))):
        low, high = np.percentile(gap[pick].mean(1), [2.5, 97.5])
        out[f"{name}_gap"] = dict(mean=gap.mean(), low=low, high=high)
        print(f"{name}: diffusion ahead by {gap.mean():.3f} (95% interval {low:.3f} to {high:.3f}, over starts)")
with open(args.out, "w") as f:
    json.dump(out, f, indent=1)
