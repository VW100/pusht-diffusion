"""Runs policies in the Push-T simulator and scores them the way the paper does."""
from __future__ import annotations

from collections import deque

import gym_pusht  # noqa: F401  (registers the environment)
import gymnasium as gym
import numpy as np

MAX_STEPS = 300
TEST_SEED = 100_000


def initial_state(seed: int) -> np.ndarray:
    """Random start for one test episode: agent x, y, then block x, y and angle."""
    rng = np.random.RandomState(seed)
    return np.array([rng.randint(50, 450), rng.randint(50, 450), rng.randint(100, 400), rng.randint(100, 400),
                     rng.randn() * 2 * np.pi - np.pi])


def make_env(render_mode="rgb_array"):
    return gym.make("gym_pusht/PushT-v0", obs_type="state", max_episode_steps=MAX_STEPS,
                    render_mode=render_mode).unwrapped


def reset_to(env, state) -> np.ndarray:
    """Starts an episode exactly at `state` and returns the observation.

    The simulator's own "reset_to_state" option sets the block's position before its angle. Rotating
    then swings the block around its centre of mass and moves it by up to about 90 pixels. Setting
    the angle first avoids that, and recorded demonstrations replay correctly.
    """
    env.reset()
    env.agent.position, env.agent.velocity = list(state[:2]), (0, 0)
    env.block.angle = float(state[4])
    env.block.position = list(state[2:4])
    env.block.velocity, env.block.angular_velocity = (0, 0), 0
    env.space.reindex_shapes_for_body(env.block)
    return env.get_obs()


def evaluate(policy, episodes=50, first_seed=TEST_SEED, record=0, **sampling):
    """Plays every episode in parallel and returns one score per episode.

    The score is the best target coverage reached at any moment, divided by 0.95 and capped at 1.
    """
    envs = [make_env() for _ in range(episodes)]
    history, best, done = [], np.zeros(episodes), np.zeros(episodes, dtype=bool)
    frames = [[] for _ in range(record)]
    for i, env in enumerate(envs):
        obs = reset_to(env, initial_state(first_seed + i))
        history.append(deque([obs] * policy.obs_horizon, maxlen=policy.obs_horizon))
    step = 0
    while step < MAX_STEPS and not done.all():
        active = np.flatnonzero(~done)
        actions = policy.act(np.stack([np.stack(history[i]) for i in active]), **sampling).cpu().numpy()
        for row, i in enumerate(active):
            for k in range(min(policy.action_horizon, MAX_STEPS - step)):
                obs, reward, terminated, _, _ = envs[i].step(actions[row, k])
                history[i].append(obs)
                best[i] = max(best[i], reward)
                if i < record:
                    frames[i].append(envs[i].render())
                if terminated:
                    done[i] = True
                    break
        step += policy.action_horizon
    for env in envs:
        env.close()
    return (best, frames) if record else best
