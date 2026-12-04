"""Gymnasium wrapper that puts the CBF filter between the agent and the robot."""

from __future__ import annotations

import gymnasium as gym

from safe_nav.config import CBFConfig
from safe_nav.safety.cbf_filter import CBFFilter


class CBFFilterWrapper(gym.Wrapper):
    """Steps NavEnv with the filtered input u* instead of the agent's input u_rl."""

    def __init__(self, env: gym.Env, cbf: CBFConfig):
        super().__init__(env)
        self.cbf_filter = CBFFilter(env.unwrapped.cfg.robot, cbf)

    def step(self, action):
        nav_env = self.env.unwrapped
        result = self.cbf_filter.filter(nav_env.measured_pose, action, nav_env.field)
        obs, reward, terminated, truncated, info = self.env.step(result.u)
        info.update(
            u_rl=action,
            u_proposed=action,  # what the filter received; GuideWrapper replaces u_rl by the agent's own part
            u_safe=result.u,
            filter_feasible=result.feasible,
            filter_intervened=result.intervened,
            filter_time=result.solve_time,
        )
        return obs, reward, terminated, truncated, info
