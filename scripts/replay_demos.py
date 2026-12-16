"""Replays the human demonstrations in the simulator, to confirm it matches the recordings.

python scripts/replay_demos.py data/pusht/pusht_cchi_v7_replay.zarr
"""
import sys

import numpy as np

from pusht_diffusion.data import load_demonstrations
from pusht_diffusion.rollout import make_env, reset_to

states, actions, ends = load_demonstrations(sys.argv[1])
env, scores, drift, start = make_env(), [], [], 0
for end in ends:
    reset_to(env, states[start])
    best = 0.0
    for t in range(start, end):
        obs, reward, done, _, _ = env.step(actions[t])
        best = max(best, reward)
        if done or t + 1 == end:
            break
        if t - start == 20:
            drift.append(np.abs(obs[2:4] - states[t + 1][2:4]).max())
    scores.append(best)
    start = end
scores = np.array(scores)
print(f"{len(scores)} demonstrations: mean score {scores.mean():.3f}, {np.mean(scores >= 0.9):.0%} reach 0.9, "
      f"{np.mean(scores >= 1):.0%} count as solved, median block drift after 2 seconds {np.median(drift):.2f} px")
