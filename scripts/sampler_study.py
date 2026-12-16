"""Measures score and latency for each sampler and step count, using trained policies.

python scripts/sampler_study.py runs/diffusion_seed* --out results/samplers.json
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
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--first-seed", type=int, default=200_000, help="starts not used while training")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

settings = [("ddpm", 100)] + [("ddim", n) for n in (100, 50, 20, 10, 5, 3, 2, 1)]
policies = [Policy.load(f"{r}/policy.pt", args.device) for r in args.runs]
rows = []
for sampler, steps in settings:
    scores = np.concatenate([evaluate(pol, args.episodes, args.first_seed, sampler=sampler, steps=steps,
                                      generator=torch.Generator(args.device).manual_seed(0)) for pol in policies])
    obs = np.full((1, 2, 5), 200.0, dtype=np.float32)
    times = []
    for i in range(25):
        start = time.perf_counter()
        policies[0].act(obs, sampler=sampler, steps=steps).cpu()
        times.append(time.perf_counter() - start)
    rows.append(dict(sampler=sampler, steps=steps, score=float(scores.mean()), solved=float((scores >= 1).mean()),
                     per_seed=[float(s.mean()) for s in np.split(scores, len(policies))],
                     latency_ms=float(np.median(times[5:]) * 1000)))
    print(rows[-1], flush=True)
with open(args.out, "w") as f:
    json.dump(dict(device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu", episodes=args.episodes,
                   rows=rows), f, indent=1)
