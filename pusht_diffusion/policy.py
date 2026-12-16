"""Policies: turn recent observations into a short sequence of actions."""
from __future__ import annotations

import torch

from .data import Normalizer
from .model import ConditionalUNet1D
from .schedule import NoiseSchedule

METHODS = ("diffusion", "regression")


class Policy:
    """Diffusion Policy, or a regression baseline that uses the same network.

    The baseline predicts the actions in one pass and is trained with mean squared error. It shows
    what the network can do without diffusion.
    """

    def __init__(self, method="diffusion", widths=(256, 512, 1024), pred_horizon=16, obs_horizon=2,
                 action_horizon=8, obs_dim=5, action_dim=2, diffusion_steps=100, device="cpu"):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.config = dict(method=method, widths=tuple(widths), pred_horizon=pred_horizon, obs_horizon=obs_horizon,
                           action_horizon=action_horizon, obs_dim=obs_dim, action_dim=action_dim,
                           diffusion_steps=diffusion_steps)
        self.method, self.device = method, device
        self.pred_horizon, self.obs_horizon, self.action_horizon = pred_horizon, obs_horizon, action_horizon
        self.action_dim = action_dim
        self.model = ConditionalUNet1D(action_dim, obs_dim * obs_horizon, widths).to(device)
        self.schedule = NoiseSchedule(diffusion_steps, device)
        self.obs_norm = self.act_norm = None

    def set_normalizers(self, obs_norm: Normalizer, act_norm: Normalizer):
        self.obs_norm, self.act_norm = obs_norm.to(self.device), act_norm.to(self.device)

    def loss(self, obs, actions):
        """obs and actions are already normalised."""
        cond = obs.flatten(1)
        if self.method == "regression":
            zeros = torch.zeros(len(actions), dtype=torch.long, device=actions.device)
            return torch.nn.functional.mse_loss(self.model(torch.zeros_like(actions), zeros, cond), actions)
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.schedule.steps, (len(actions),), device=actions.device)
        return torch.nn.functional.mse_loss(self.model(self.schedule.add_noise(actions, noise, t), t, cond), noise)

    @torch.no_grad()
    def act(self, obs, sampler="ddpm", steps=None, generator=None, times=None):
        """obs: (batch, obs_horizon, obs_dim) in simulator units. Returns the actions to execute."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        cond = self.obs_norm.normalize(obs).flatten(1)
        shape = (len(obs), self.pred_horizon, self.action_dim)
        if self.method == "regression":
            x = self.model(torch.zeros(shape, device=self.device),
                           torch.zeros(len(obs), dtype=torch.long, device=self.device), cond)
        elif sampler == "ddpm":
            x = self.schedule.sample_ddpm(self.model, shape, cond, generator)
        elif sampler == "ddim":
            x = self.schedule.sample_ddim(self.model, shape, cond, steps or 10, generator, times)
        else:
            raise ValueError(f"unknown sampler {sampler}")
        first = self.obs_horizon - 1
        return self.act_norm.unnormalize(x[:, first:first + self.action_horizon])

    def state_dict(self, weights=None):
        return {"config": self.config, "weights": weights or self.model.state_dict(),
                "obs_norm": self.obs_norm.state_dict(), "act_norm": self.act_norm.state_dict()}

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        policy = cls(**data["config"], device=device)
        policy.model.load_state_dict({k: v.float() for k, v in data["weights"].items()})
        policy.model.eval()
        policy.set_normalizers(Normalizer(**data["obs_norm"]), Normalizer(**data["act_norm"]))
        return policy
