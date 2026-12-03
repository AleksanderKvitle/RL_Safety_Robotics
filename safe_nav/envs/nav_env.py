"""Gymnasium environment: drive a unicycle robot to the goal without hitting anything."""

import math

import gymnasium as gym
import numpy as np

from safe_nav.config import Config
from safe_nav.envs.field import Field, random_field
from safe_nav.envs.range_sensor import RangeSensor
from safe_nav.envs.unicycle import step_unicycle, wrap_angle


class NavEnv(gym.Env):
    """Action: u = (v, omega) in physical units. See _observation for the observation."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Config, field: Field | None = None, sensor=None):
        self.cfg = cfg
        self.field = field
        self._fixed_field = field
        self._sensor = sensor if sensor is not None else RangeSensor(cfg.sensor)
        self.pose = None  # true pose
        self.measured_pose = None  # pose with position noise
        self.step_count = 0

        robot = cfg.robot
        self._u_min = np.array([robot.v_min, -robot.omega_max])
        self._u_max = np.array([robot.v_max, robot.omega_max])
        self.action_space = gym.spaces.Box(
            self._u_min.astype(np.float32), self._u_max.astype(np.float32), dtype=np.float32
        )
        # Positions and distances are scaled to [0, 1]; sines and cosines are in [-1, 1].
        low = [0, 0, -1, -1, 0, -1, -1] + [0, -1, -1] * cfg.sensor.n_nearest
        self._obs_low = np.array(low, dtype=np.float32)
        self._obs_high = np.ones_like(self._obs_low)
        self.observation_space = gym.spaces.Box(self._obs_low, self._obs_high, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        """Start a new episode. options={"heading": float} fixes the start heading."""
        super().reset(seed=seed)
        field_cfg = self.cfg.field
        if self._fixed_field is None:
            self.field = random_field(field_cfg, self.np_random)

        if options is not None and "heading" in options:
            heading = options["heading"]
        else:
            jitter = field_cfg.heading_jitter
            heading = field_cfg.start_heading + self.np_random.uniform(-jitter, jitter)

        self.pose = np.array([*self.field.start, wrap_angle(heading)], dtype=float)
        self.step_count = 0
        self._goal_dist = self._distance_to_goal(self.pose)
        self.measured_pose = self._measure_pose()
        return self._observation(), {}

    def step(self, action):
        cfg = self.cfg
        u = np.minimum(np.maximum(np.asarray(action, dtype=float), self._u_min), self._u_max)
        self.pose = step_unicycle(self.pose, u, cfg.env.dt)
        self.step_count += 1

        previous_dist, self._goal_dist = self._goal_dist, self._distance_to_goal(self.pose)
        collision = self.field.collision_type(self.pose[:2], cfg.robot.radius)
        if collision is not None:
            outcome = collision
        elif self._goal_dist < cfg.env.goal_tolerance:
            outcome = "success"
        elif self.step_count >= cfg.env.max_steps:
            outcome = "timeout"
        else:
            outcome = None

        base_reward = cfg.reward.progress * (previous_dist - self._goal_dist) - cfg.reward.time_penalty
        if outcome == "success":
            base_reward += cfg.reward.goal_bonus
        reward = base_reward
        if collision is not None:
            reward -= cfg.reward.collision_penalty

        terminated = collision is not None or outcome == "success"
        truncated = outcome == "timeout"
        self.measured_pose = self._measure_pose()
        info = {"u_applied": u, "base_reward": base_reward, "outcome": outcome}
        return self._observation(), reward, terminated, truncated, info

    def _distance_to_goal(self, pose):
        goal = self.field.goal
        return math.hypot(goal[0] - pose[0], goal[1] - pose[1])

    def _measure_pose(self):
        """True pose plus Gaussian noise on the position; the heading is exact."""
        measured = self.pose.copy()
        noise_std = self.cfg.env.position_noise_std
        if noise_std > 0:
            measured[:2] += self.np_random.normal(0.0, noise_std, size=2)
        return measured

    def _observation(self):
        """Scaled pose, goal distance and bearing, then distance and bearing per sensor slot."""
        x, y, theta = self.measured_pose
        size, goal = self.field.size, self.field.goal
        goal_bearing = math.atan2(goal[1] - y, goal[0] - x) - theta
        obs = np.empty_like(self._obs_low)
        obs[:7] = (
            x / size,
            y / size,
            math.cos(theta),
            math.sin(theta),
            self._distance_to_goal(self.measured_pose) / (size * math.sqrt(2)),
            math.cos(goal_bearing),
            math.sin(goal_bearing),
        )

        # The sensor sees the real surroundings, so it measures from the true pose.
        reading = self._sensor.measure(self.pose, self.field, self.np_random)
        max_range = self.cfg.sensor.max_range
        seen = reading.distances < max_range  # empty slots get cos = sin = 0
        obs[7::3] = reading.distances / max_range
        obs[8::3] = np.cos(reading.bearings) * seen
        obs[9::3] = np.sin(reading.bearings) * seen
        return np.minimum(np.maximum(obs, self._obs_low), self._obs_high)
