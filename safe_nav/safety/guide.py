"""CBF-guided learning (Cheng et al. 2019, eqs. 15-16 and Algorithm 1).

The deployed input in policy iteration k is

    u_k = u_RL(s) + u_bar(s) + u_CBF(s, u_RL + u_bar)

where the network u_bar approximates the sum of all earlier filter corrections. PPO therefore explores around the
controller that was deployed in the previous iteration, not around its own unfiltered proposal.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from safe_nav.config import GuideConfig, RobotConfig


class GuideNetwork:
    """u_bar: MLP from observation to a correction in physical units. Zero until the first fit."""

    def __init__(self, robot: RobotConfig, guide: GuideConfig, obs_dim: int, seed: int = 0):
        self.cfg = guide
        # The network works in units of half the input range, so v and omega count equally in the loss.
        self.scale = np.array([(robot.v_max - robot.v_min) / 2, robot.omega_max])
        with torch.random.fork_rng():  # leaves PPO's random numbers untouched
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(obs_dim, guide.hidden), nn.Tanh(),
                nn.Linear(guide.hidden, guide.hidden), nn.Tanh(),
                nn.Linear(guide.hidden, 2),
            )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=guide.learning_rate)
        self.rng = torch.Generator().manual_seed(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.as_tensor(obs, dtype=torch.float32)).numpy() * self.scale

    def fit(self, obs: np.ndarray, corrections: np.ndarray) -> None:
        """Least-squares fit to the total corrections u_bar + u_CBF of the last iteration (Algorithm 1, line 13)."""
        x = torch.as_tensor(obs, dtype=torch.float32)
        y = torch.as_tensor(corrections / self.scale, dtype=torch.float32)
        for _ in range(self.cfg.n_epochs):
            for batch in torch.randperm(len(x), generator=self.rng).split(self.cfg.batch_size):
                loss = nn.functional.mse_loss(self.net(x[batch]), y[batch])
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def save(self, path: str | Path) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.net.load_state_dict(torch.load(path, weights_only=True))


class GuideWrapper(gym.Wrapper):
    """Adds u_bar(observation) to the agent's input before it reaches the CBF filter.

    The sum may exceed the input limits; the QP enforces the limits on the total input, as in eq. 16.
    """

    def __init__(self, env: gym.Env, guide: GuideNetwork):
        super().__init__(env)
        self.guide = guide
        # Limiting u_RL itself to the input limits would stop the agent from cancelling u_bar.
        low, high = env.action_space.low, env.action_space.high
        center, half_range = (high + low) / 2, (high - low) / 2 * guide.cfg.action_range
        self.action_space = gym.spaces.Box(center - half_range, center + half_range, dtype=np.float32)

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        return self._obs, info

    def step(self, action):
        u_proposed = action + self.guide(self._obs)
        self._obs, reward, terminated, truncated, info = self.env.step(u_proposed)
        info.update(u_rl=action, u_proposed=u_proposed)
        return self._obs, reward, terminated, truncated, info
