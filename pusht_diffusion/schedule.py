"""Noise schedule with DDPM and DDIM sampling, written out from the papers."""
from __future__ import annotations

import math

import torch


class NoiseSchedule:
    """Square-cosine schedule (Nichol and Dhariwal, 2021). The network predicts the added noise."""

    def __init__(self, steps: int = 100, device="cpu"):
        def alpha_bar(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        betas = [min(1 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), 0.999) for i in range(steps)]
        self.steps = steps
        self.betas = torch.tensor(betas, dtype=torch.float32, device=device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0, noise, t):
        """Jumps straight to diffusion step t: x_t = sqrt(abar) x0 + sqrt(1 - abar) noise."""
        abar = self.alpha_bars[t].view(-1, *[1] * (x0.dim() - 1))
        return abar.sqrt() * x0 + (1 - abar).sqrt() * noise

    def _predict_x0(self, x_t, eps, abar):
        # Actions are normalised to [-1, 1], so anything outside is an error worth clipping.
        return ((x_t - (1 - abar).sqrt() * eps) / abar.sqrt()).clamp(-1, 1)

    @torch.no_grad()
    def sample_ddpm(self, model, shape, cond, generator=None):
        """Ancestral sampling through every training step (Ho et al., 2020)."""
        x = torch.randn(shape, device=cond.device, generator=generator)
        for t in reversed(range(self.steps)):
            eps = model(x, torch.full((shape[0],), t, device=cond.device), cond)
            abar = self.alpha_bars[t]
            abar_prev = self.alpha_bars[t - 1] if t > 0 else torch.ones_like(abar)
            x0 = self._predict_x0(x, eps, abar)
            mean = (abar_prev.sqrt() * self.betas[t] * x0 + self.alphas[t].sqrt() * (1 - abar_prev) * x) / (1 - abar)
            if t > 0:
                var = self.betas[t] * (1 - abar_prev) / (1 - abar)
                x = mean + var.sqrt() * torch.randn(shape, device=cond.device, generator=generator)
            else:
                x = mean
        return x

    @torch.no_grad()
    def sample_ddim(self, model, shape, cond, steps: int, generator=None, times=None):
        """Deterministic sampling on a subset of the steps (Song et al., 2021).

        The steps are evenly spaced from the last to the first unless `times` lists them.
        """
        x = torch.randn(shape, device=cond.device, generator=generator)
        times = times or torch.linspace(self.steps - 1, 0, steps).round().long().tolist()
        for i, t in enumerate(times):
            eps = model(x, torch.full((shape[0],), t, device=cond.device), cond)
            abar = self.alpha_bars[t]
            abar_prev = self.alpha_bars[times[i + 1]] if i + 1 < len(times) else torch.ones_like(abar)
            x0 = self._predict_x0(x, eps, abar)
            eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()
            x = abar_prev.sqrt() * x0 + (1 - abar_prev).sqrt() * eps
        return x
