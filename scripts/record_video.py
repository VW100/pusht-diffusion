"""Saves a GIF of a trained policy: python scripts/record_video.py runs/diffusion_seed0/policy.pt results/rollouts.gif"""
import sys

import imageio
import numpy as np
import torch

from pusht_diffusion.policy import Policy
from pusht_diffusion.rollout import evaluate

path, out = sys.argv[1:3]
policy = Policy.load(path)
scores, frames = evaluate(policy, episodes=4, first_seed=200_000, record=4, sampler="ddim", steps=10,
                          generator=torch.Generator().manual_seed(0))
longest = max(map(len, frames))
grid = []
for t in range(0, longest, 3):
    grid.append(np.concatenate([f[min(t, len(f) - 1)] for f in frames], axis=1))
imageio.mimsave(out, grid + [grid[-1]] * 12, duration=100, loop=0)
print("scores", np.round(scores, 2), "frames", len(grid), "size", grid[0].shape)
