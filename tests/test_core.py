import numpy as np
import pytest
import torch

from pusht_diffusion.data import Normalizer, window_indices
from pusht_diffusion.model import EMA, ConditionalUNet1D
from pusht_diffusion.policy import Policy
from pusht_diffusion.rollout import evaluate, initial_state, make_env, reset_to
from pusht_diffusion.schedule import NoiseSchedule
from pusht_diffusion.train import lr_scale


def test_windows_stay_inside_their_episode():
    idx = window_indices(np.array([20, 50]), pred_horizon=16, obs_horizon=2, action_horizon=8)
    assert idx.shape[1] == 16
    first = idx[idx[:, -1] < 20]
    assert len(first) + (idx[:, 0] >= 20).sum() == len(idx)
    assert list(idx[0]) == [0] + list(range(15))  # starts one step early, repeating the first row
    assert list(idx[-1][-8:]) == [49] * 8         # ends late, repeating the last row


def test_normalizer_round_trip():
    data = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
    norm = Normalizer.fit(data)
    x = norm.normalize(torch.from_numpy(data))
    assert x.min() >= -1 - 1e-5 and x.max() <= 1 + 1e-5
    torch.testing.assert_close(norm.unnormalize(x), torch.from_numpy(data), atol=1e-4, rtol=1e-4)


def test_schedule_ends_as_pure_noise():
    s = NoiseSchedule(100)
    assert torch.all(s.alpha_bars[1:] < s.alpha_bars[:-1])
    assert s.alpha_bars[0] > 0.99 and s.alpha_bars[-1] < 1e-3


@pytest.mark.parametrize("sampler", ["ddpm", "ddim"])
def test_samplers_recover_data_with_a_perfect_model(sampler):
    """With the exact noise as the prediction, sampling must return the clean data."""
    s = NoiseSchedule(100)
    x0 = torch.rand(4, 16, 2) * 1.8 - 0.9

    def oracle(x, t, cond):
        abar = s.alpha_bars[t].view(-1, 1, 1)
        return (x - abar.sqrt() * x0) / (1 - abar).sqrt()

    cond = torch.zeros(4, 1)
    out = s.sample_ddpm(oracle, x0.shape, cond) if sampler == "ddpm" else s.sample_ddim(oracle, x0.shape, cond, 10)
    torch.testing.assert_close(out, x0, atol=2e-2, rtol=0)


def test_samplers_match_a_known_distribution():
    """For data from N(0.2, 0.1^2) the best noise prediction has a formula. Samples must match it."""
    s, mu, sd = NoiseSchedule(100), 0.2, 0.1

    def ideal(x, t, cond):
        abar = s.alpha_bars[t].view(-1, 1, 1)
        var = abar * sd**2 + 1 - abar
        return (1 - abar).sqrt() * (x - abar.sqrt() * mu) / var

    gen = torch.Generator().manual_seed(0)
    cond = torch.zeros(20000, 1)
    for out in (s.sample_ddpm(ideal, (20000, 1, 1), cond, gen), s.sample_ddim(ideal, (20000, 1, 1), cond, 100, gen)):
        assert abs(out.mean() - mu) < 0.01 and abs(out.std() - sd) < 0.015


def test_network_uses_observations_and_step():
    net = ConditionalUNet1D(widths=(32, 64, 128))
    x, t, obs = torch.randn(3, 16, 2), torch.tensor([0, 50, 99]), torch.randn(3, 10)
    out = net(x, t, obs)
    assert out.shape == x.shape
    assert not torch.allclose(out, net(x, t, obs + 1)) and not torch.allclose(out, net(x, t.flip(0), obs))


def test_ema_moves_towards_the_weights():
    net = torch.nn.Linear(2, 2)
    ema = EMA(net)
    with torch.no_grad():
        net.weight += 1
    for _ in range(50):
        ema.update(net)
    torch.testing.assert_close(ema.shadow["weight"], net.weight.detach(), atol=1e-3, rtol=1e-3)


def test_learning_rate_shape():
    assert lr_scale(0, 10, 100) == 0 and lr_scale(10, 10, 100) == 1 and lr_scale(100, 10, 100) < 1e-9


def test_simulator_starts_where_told():
    env, state = make_env(), initial_state(7)
    obs = reset_to(env, state)
    np.testing.assert_allclose(obs[:4], state[:4], atol=1e-6)
    assert abs((obs[4] - state[4] + np.pi) % (2 * np.pi) - np.pi) < 1e-6


@pytest.mark.parametrize("method", ["diffusion", "regression"])
def test_policy_saves_loads_and_rolls_out(method, tmp_path):
    norm = Normalizer(np.zeros(5), np.full(5, 512.0)), Normalizer(np.zeros(2), np.full(2, 512.0))
    policy = Policy(method, widths=(32, 64, 128), diffusion_steps=4)
    policy.set_normalizers(*norm)
    assert policy.loss(torch.zeros(2, 2, 5), torch.zeros(2, 16, 2)) > 0
    torch.save(policy.state_dict(), tmp_path / "p.pt")
    loaded = Policy.load(tmp_path / "p.pt")
    scores = evaluate(loaded, episodes=2)
    assert scores.shape == (2,) and np.all((scores >= 0) & (scores <= 1))
