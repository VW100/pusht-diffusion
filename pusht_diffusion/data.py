"""Push-T demonstrations as fixed-length training windows."""
from __future__ import annotations

import numpy as np
import torch


class Normalizer:
    """Maps each dimension to [-1, 1] using the range seen in training."""

    def __init__(self, low, high):
        self.low = torch.as_tensor(low, dtype=torch.float32)
        self.high = torch.as_tensor(high, dtype=torch.float32)

    @classmethod
    def fit(cls, data: np.ndarray) -> "Normalizer":
        return cls(data.min(axis=0), data.max(axis=0))

    def to(self, device) -> "Normalizer":
        return Normalizer(self.low.to(device), self.high.to(device))

    def normalize(self, x):
        return (x - self.low) / (self.high - self.low) * 2 - 1

    def unnormalize(self, x):
        return (x + 1) / 2 * (self.high - self.low) + self.low

    def state_dict(self):
        return {"low": self.low.cpu(), "high": self.high.cpu()}


def load_demonstrations(path: str):
    """Returns states (agent x, y, block x, y, angle), target-position actions and episode ends."""
    import zarr

    root = zarr.open(path, mode="r")
    return (np.asarray(root["data/state"], dtype=np.float32),
            np.asarray(root["data/action"], dtype=np.float32),
            np.asarray(root["meta/episode_ends"], dtype=np.int64))


def window_indices(episode_ends: np.ndarray, pred_horizon: int, obs_horizon: int, action_horizon: int):
    """Row indices of every training window, shape (windows, pred_horizon).

    Windows may start before an episode or run past its end. Those positions repeat the first or
    last step, so the policy also learns how to begin and how to stop.
    """
    windows = []
    start = 0
    for end in episode_ends:
        first = start - (obs_horizon - 1)
        last = end - pred_horizon + (action_horizon - 1)
        for s in range(first, last + 1):
            windows.append(np.clip(np.arange(s, s + pred_horizon), start, end - 1))
        start = end
    return np.stack(windows)


class WindowDataset:
    """Keeps every window on the training device, so batches are a single indexing operation."""

    def __init__(self, path, pred_horizon=16, obs_horizon=2, action_horizon=8, episodes=None, device="cpu"):
        states, actions, ends = load_demonstrations(path)
        if episodes is not None:
            ends = ends[:episodes]
            states, actions = states[:ends[-1]], actions[:ends[-1]]
        self.obs_norm, self.act_norm = Normalizer.fit(states), Normalizer.fit(actions)
        idx = torch.from_numpy(window_indices(ends, pred_horizon, obs_horizon, action_horizon))
        obs = self.obs_norm.normalize(torch.from_numpy(states))
        act = self.act_norm.normalize(torch.from_numpy(actions))
        self.obs = obs[idx[:, :obs_horizon]].to(device)
        self.act = act[idx].to(device)

    def __len__(self):
        return len(self.obs)

    def epoch(self, batch_size, generator=None):
        """Yields shuffled (observations, actions) batches, dropping the incomplete last one."""
        order = torch.randperm(len(self), generator=generator, device=self.obs.device)
        for i in range(0, len(self) - batch_size + 1, batch_size):
            rows = order[i:i + batch_size]
            yield self.obs[rows], self.act[rows]
