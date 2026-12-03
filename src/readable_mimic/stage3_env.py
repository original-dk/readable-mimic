"""Reference-free Genesis goal-reaching environment for Stage 3 FuncEncoder RL."""

from dataclasses import replace
import math
import torch

from . import data_transforms as transforms
from .func_encoder import GOAL_RADIUS_M, HEIGHT_SCAN_SHAPE, goal_command, randomize_height_scan
from .kinematics import Kinematics
from .rotations import mv3, so3_exp
from .sim import (
    CONTROL_DT,
    create_simulation,
    initialize_xi,
    joint_pos_offset_limits,
    randomize_joint_pos_offsets,
)
from .stage3_terrain import ProceduralTerrainAtlas
from .terrain import height_scan


class Stage3Env:
    """Vectorized reference-free obstacle-navigation environment on procedural terrain tiles."""

    def __init__(
        self,
        config,
        robot,
        num_envs,
        device,
        num_tiles=64,
        max_episode_steps=500,
        reach_radius=0.40,
        standing_height=0.78,
        seed=0,
    ):
        self.num_envs = num_envs
        self.num_joints = robot.num_joints
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps
        self.reach_radius = reach_radius
        self.standing_height = standing_height
        self.height_scan_noise = getattr(config, "height_scan_noise", {"uniform": 0.01, "episode_bias": 0.01})
        self.tilt_threshold = float(config.reward["termination_tilt_threshold"])
        self.soft_limit_factor = float(config.reward.get("soft_limit_factor", 0.9))
        self.robot_description = robot

        self.atlas = ProceduralTerrainAtlas(num_tiles=num_tiles, seed=seed, device=self.device)
        physics_robot = replace(robot, terrain_boxes=self.atlas.boxes, terrain_scenes=())
        self.simulation = create_simulation(
            physics_robot, num_envs, self.device, config.simulation, config.simulator, config.genesis,
        )
        self.kinematics = Kinematics(robot, self.device)
        self.default_joint_pos = torch.tensor(robot.default_joint_pos_list(), device=self.device)
        self.action_scale = torch.tensor(robot.action_scale_list(), device=self.device)
        self.joint_pos_offset_limits = joint_pos_offset_limits(robot, self.device)
        self.observation_noise_limits = transforms.compute_observation_noise_limits(
            robot.observation_noise, robot.num_joints,
        ).to(self.device)

        # Soft joint limits for smoothness penalty
        low = self.kinematics.joint_pos_lower_limit
        high = self.kinematics.joint_pos_upper_limit
        mid = 0.5 * (low + high)
        half = 0.5 * (high - low) * self.soft_limit_factor
        self.soft_low = mid - half
        self.soft_high = mid + half

        self.evaluation = False
        self.xi = initialize_xi(self, randomize=True)
        self.env_tiles = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.terrain_origins = torch.zeros(num_envs, 3, device=self.device)
        self.terrain_bias = torch.zeros(num_envs, 1, device=self.device)
        self.wp_index = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.prev_dist = torch.zeros(num_envs, device=self.device)
        self.best_dist = torch.zeros(num_envs, device=self.device)
        self.stall_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.episode_step = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros(num_envs, self.num_joints, device=self.device)
        self.previous_target = self.default_joint_pos.unsqueeze(0).expand(num_envs, -1).clone()

        self.reset(torch.arange(num_envs, device=self.device))

    def state(self):
        s = self.simulation.state()
        return (s[0] - self.terrain_origins, *s[1:])

    def _active_waypoint(self):
        return self.atlas.waypoints[self.env_tiles, self.wp_index]

    def reset(self, env_indices):
        n = len(env_indices)
        if n == 0:
            return
        dr = self.robot_description.domain_randomization
        tiles = torch.randint(self.atlas.num_tiles, (n,), device=self.device)
        self.env_tiles[env_indices] = tiles
        origins = self.atlas.origins[tiles]
        self.terrain_origins[env_indices] = origins

        base_pos = torch.zeros(n, 3, device=self.device)
        base_pos[:, 0] = torch.empty(n, device=self.device).uniform_(-0.3, 0.3)
        base_pos[:, 1] = torch.empty(n, device=self.device).uniform_(-0.3, 0.3)
        base_pos[:, 2] = self.standing_height + torch.empty(n, device=self.device).uniform_(-0.02, 0.02)

        yaw = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        rot_vec = torch.zeros(n, 3, device=self.device)
        rot_vec[:, 2] = yaw
        base_rot = so3_exp(rot_vec)

        lin_vel = torch.zeros(n, 3, device=self.device)
        ang_vel = torch.zeros(n, 3, device=self.device)
        joint_pos = self.default_joint_pos.unsqueeze(0).expand(n, -1).clone()
        joint_pos += torch.empty_like(joint_pos).uniform_(-dr.reset_joint_pos, dr.reset_joint_pos)
        joint_pos = joint_pos.clamp(self.kinematics.joint_pos_lower_limit, self.kinematics.joint_pos_upper_limit)
        joint_vel = torch.zeros_like(joint_pos)

        self.simulation.reset(env_indices, (base_pos + origins, base_rot, lin_vel, ang_vel, joint_pos, joint_vel))
        self.wp_index[env_indices] = 0
        wp = self.atlas.waypoints[tiles, 0]
        init_dist = (wp[:, :2] - base_pos[:, :2]).norm(dim=-1)
        self.prev_dist[env_indices] = init_dist
        self.best_dist[env_indices] = init_dist
        self.stall_steps[env_indices] = 0
        self.episode_step[env_indices] = 0
        self.last_action[env_indices] = 0.0
        self.previous_target[env_indices] = joint_pos

        bias_amp = float(self.height_scan_noise.get("episode_bias", 0.0))
        self.terrain_bias[env_indices] = torch.empty(n, 1, device=self.device).uniform_(-bias_amp, bias_amp)
        randomize_joint_pos_offsets(self.xi, env_indices, self.joint_pos_offset_limits)
        if self.robot_description.has_action_delay:
            max_lag = round(dr.action_delay_max_ms / 5)
            if max_lag:
                self.xi[env_indices, -1] = torch.randint(max_lag + 1, (n,), device=self.device).to(self.xi.dtype)
            else:
                self.xi[env_indices, -1] = self.robot_description.action_delay_steps

    def observe(self, state=None):
        if state is None:
            state = self.state()
        obs = transforms.compute_observation(state, self.last_action, self.xi, None, None, self.default_joint_pos)
        noisy_obs = transforms.apply_observation_noise(obs, self.observation_noise_limits)

        wp = self._active_waypoint()
        target_pos = torch.cat((wp[:, :2], state[0][:, 2:3]), -1)
        target_rot_vec = torch.zeros_like(target_pos)
        target_rot_vec[:, 2] = wp[:, 2]
        goal = goal_command(state[0], state[1], target_pos, so3_exp(target_rot_vec))

        clean_scan = height_scan(state, self.atlas.tile_boxes[self.env_tiles], HEIGHT_SCAN_SHAPE)
        noisy_scan = randomize_height_scan(clean_scan, self.height_scan_noise, self.terrain_bias)

        # Privileged critic features (noise-free state + goal + distance + clean scan)
        world_to_base = state[1].transpose(-1, -2)
        base_lin_vel = mv3(world_to_base, state[2])
        dist = (wp[:, :2] - state[0][:, :2]).norm(dim=-1, keepdim=True).clamp(max=10.0) / 10.0
        critic_obs = torch.cat((obs, base_lin_vel, state[0][:, 2:3], goal, dist, clean_scan), -1)
        return noisy_obs, goal, noisy_scan, critic_obs

    def step(self, action):
        last_action = self.last_action.clone()
        joint_pos_offset = self.xi[:, 1 : 1 + self.num_joints]
        target_joint_pos = self.default_joint_pos + joint_pos_offset + self.action_scale * action
        if self.robot_description.has_action_delay:
            self.simulation.step(target_joint_pos, self.previous_target, self.xi[:, -1].long())
        else:
            self.simulation.step(target_joint_pos)
        self.previous_target = target_joint_pos.clone()
        self.last_action = action.clone()
        self.episode_step += 1

        next_state = self.state()
        base_pos, base_rot, _, _, joint_pos, _ = next_state
        wp = self._active_waypoint()
        curr_dist = (wp[:, :2] - base_pos[:, :2]).norm(dim=-1)

        # Dense progress toward active waypoint (no free alive bonus for standing still)
        progress = ((self.prev_dist - curr_dist) / CONTROL_DT).clamp(-1.0, 2.5)
        robot_yaw = torch.atan2(base_rot[:, 1, 0], base_rot[:, 0, 0])
        yaw_err = (wp[:, 2] - robot_yaw + math.pi).remainder(2 * math.pi) - math.pi
        heading_bonus = 0.2 * torch.exp(-(yaw_err ** 2) / 0.5) * progress.clamp(0.0, 1.0)

        reached = curr_dist <= self.reach_radius
        max_wp = self.atlas.waypoint_counts[self.env_tiles] - 1
        can_advance = reached & (self.wp_index < max_wp)
        finished = reached & (self.wp_index == max_wp)
        self.wp_index = torch.where(can_advance, self.wp_index + 1, self.wp_index)
        wp_bonus = torch.where(can_advance | finished, 10.0, 0.0)

        # Refresh prev_dist & track stall (hugging a box without advancing)
        new_wp = self._active_waypoint()
        new_dist = (new_wp[:, :2] - base_pos[:, :2]).norm(dim=-1)
        self.prev_dist = new_dist
        improved = (new_dist < self.best_dist - 0.05) | can_advance
        self.best_dist = torch.where(can_advance, new_dist, torch.minimum(self.best_dist, new_dist))
        self.stall_steps = torch.where(improved, torch.zeros_like(self.stall_steps), self.stall_steps + 1)
        stalled = self.stall_steps >= 150

        tilt = 1.0 - base_rot[:, 2, 2]
        excess_tilt = (tilt - 0.30).clamp_min(0.0)
        action_rate = (action - last_action).square().mean(dim=-1)
        limit_violation = ((self.soft_low - joint_pos).clamp_min(0.0) + (joint_pos - self.soft_high).clamp_min(0.0)).sum(-1)

        xy = base_pos[:, :2]
        outside = ((xy < self.atlas.low[self.env_tiles]) | (xy > self.atlas.high[self.env_tiles])).any(-1)
        fell = (tilt > self.tilt_threshold) | (base_pos[:, 2] < 0.25)
        termination = fell | outside | stalled
        timeout = (self.episode_step >= self.max_episode_steps) | finished
        done = termination | timeout

        reward = (
            2.0 * progress
            + heading_bonus
            + wp_bonus
            - 0.05
            - 1.0 * excess_tilt
            - 0.05 * action_rate
            - 2.0 * limit_violation
            - 3.0 * fell.float()
            - 2.0 * stalled.float()
        )

        metrics = {
            "reached": reached.float().mean(),
            "fell": fell.float().mean(),
            "max_z": base_pos[:, 2].max(),
        }
        completed = done.nonzero().flatten()
        if len(completed) > 0:
            self.reset(completed)
        return reward, termination, done, metrics
