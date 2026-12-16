"""Tests which denoising steps matter when only one to three are used.

python scripts/step_placement.py runs/diffusion_seed* --out results/step_placement.json
"""
import argparse
import json

import numpy as np
import torch

from pusht_diffusion.policy import Policy
from pusht_diffusion.rollout import evaluate

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--first-seed", type=int, default=200_000, help="the same starts as sampler_study.py")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

policies = [Policy.load(f"{r}/policy.pt", args.device) for r in args.runs]
rows = []
for times in ([99, 0], [99, 50], [50, 0], [75, 25], [50], [75], [99, 50, 0], [75, 50, 25]):
    scores = np.array([evaluate(pol, args.episodes, args.first_seed, sampler="ddim", times=times,
                                generator=torch.Generator(args.device).manual_seed(0)) for pol in policies])
    rows.append(dict(times=times, score=scores.mean(), solved=(scores >= 1).mean(), per_seed=scores.mean(1).tolist()))
    print(rows[-1], flush=True)
signal = policies[0].schedule.alpha_bars.sqrt()
with open(args.out, "w") as f:
    json.dump(dict(episodes=args.episodes, signal_left={t: float(signal[t]) for t in (99, 75, 50, 25, 0)}, rows=rows),
              f, indent=1)
