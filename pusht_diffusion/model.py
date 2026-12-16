"""Conditional 1D U-Net over action sequences, as in Diffusion Policy (Chi et al., 2023)."""
from __future__ import annotations

import math

import torch
from torch import nn


class StepEmbedding(nn.Module):
    """Sinusoidal encoding of the diffusion step."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half, device=t.device))
        angles = t[:, None].float() * freq[None]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


def conv_block(c_in, c_out, kernel=5, groups=8):
    return nn.Sequential(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2), nn.GroupNorm(groups, c_out), nn.Mish())


class FiLMResBlock(nn.Module):
    """Residual block whose features are scaled and shifted by the observations and step (FiLM)."""

    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.block1, self.block2 = conv_block(c_in, c_out), conv_block(c_out, c_out)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.film(cond)[..., None].chunk(2, dim=1)
        return self.block2(self.block1(x) * scale + bias) + self.skip(x)


class ConditionalUNet1D(nn.Module):
    def __init__(self, action_dim=2, obs_dim=10, widths=(256, 512, 1024), step_dim=256):
        super().__init__()
        self.step_encoder = nn.Sequential(StepEmbedding(step_dim), nn.Linear(step_dim, step_dim * 4), nn.Mish(),
                                          nn.Linear(step_dim * 4, step_dim))
        cond = step_dim + obs_dim
        pairs = list(zip((action_dim, *widths[:-1]), widths))
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(pairs):
            shrink = nn.Conv1d(b, b, 3, stride=2, padding=1) if i < len(pairs) - 1 else nn.Identity()
            self.down.append(nn.ModuleList([FiLMResBlock(a, b, cond), FiLMResBlock(b, b, cond), shrink]))
        self.mid = nn.ModuleList([FiLMResBlock(widths[-1], widths[-1], cond) for _ in range(2)])
        self.up = nn.ModuleList()
        for a, b in reversed(pairs[1:]):
            self.up.append(nn.ModuleList([FiLMResBlock(b * 2, a, cond), FiLMResBlock(a, a, cond),
                                          nn.ConvTranspose1d(a, a, 4, stride=2, padding=1)]))
        self.out = nn.Sequential(conv_block(widths[0], widths[0]), nn.Conv1d(widths[0], action_dim, 1))

    def forward(self, actions, t, obs):
        """actions: (batch, horizon, action_dim); t: (batch,); obs: (batch, obs_dim)."""
        x = actions.transpose(1, 2)
        cond = torch.cat([self.step_encoder(t), obs], dim=-1)
        skips = []
        for res1, res2, shrink in self.down:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = shrink(x)
        for res in self.mid:
            x = res(x, cond)
        for res1, res2, grow in self.up:
            x = grow(res2(res1(torch.cat([x, skips.pop()], dim=1), cond), cond))
        return self.out(x).transpose(1, 2)


class EMA:
    """Moving average of the weights, with the warm-up used by Diffusion Policy."""

    def __init__(self, model, power=0.75, max_decay=0.9999):
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.power, self.max_decay, self.step = power, max_decay, 0

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        decay = min(self.max_decay, 1 - (1 + self.step) ** -self.power)
        params = model.state_dict()
        torch._foreach_lerp_(list(self.shadow.values()), [params[k] for k in self.shadow], 1 - decay)
