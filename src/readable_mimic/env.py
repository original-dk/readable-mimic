"""Actor action -> physics step -> state / reward / replay transition."""

from dataclasses import replace

from .sim import (
    create_simulation,
    joint_pos_offset_limits,
    initialize_xi,
    randomize_joint_pos_offsets,
)
from . import data_transforms as transforms
import torch
from .task import MAX_STEP_REWARD
from .rotations import so3_exp, mat_to_quat
from .timing import TrainingTimer
from .motion import BIN_FRAMES


class TrackingEnv:
    def __init__(
        self,
        simulation_settings,
        num_envs,
        robot,
        motion,
        task,
        device,
        max_episode_steps=500,
        evaluation=False,
        timer=None,
        backend="mujoco",
        genesis_settings=None,
        failure_reset_fraction=0.0,
        compile_reward=False,
        reset_sampler=None,
    ):
        self.reset_sampler = reset_sampler
        self.evaluation = evaluation
        self.num_envs = num_envs
        self.num_joints = robot.num_joints
        self.device = device
        self.timer = timer if timer is not None else TrainingTimer(False, device)
        self.robot_description = robot
        if robot.action_delay_steps not in range(5):
            raise ValueError("Fixed action_delay_steps must be an integer from 0 to 4 physical steps")
        self.motion = motion
        self.task = task
        self.max_episode_steps = max_episode_steps
        self.terrain_atlas = None
        physics_robot = robot
        if robot.terrain_scenes and backend == "genesis":
            from .terrain import TerrainAtlas

            self.terrain_atlas = TerrainAtlas(motion, robot.terrain_scenes)
            physics_robot = replace(robot, terrain_boxes=self.terrain_atlas.boxes, terrain_scenes=())
            self.terrain_origins = self.terrain_atlas.origins.new_zeros((num_envs, 3))
            self.terrain_regions = self.terrain_atlas.clip_scenes.new_zeros((num_envs,))
        self.simulation = create_simulation(
            physics_robot, num_envs, device, simulation_settings, backend, genesis_settings
        )
        self.default_joint_pos = torch.tensor(robot.default_joint_pos_list(), device=device)
        self.action_scale = torch.tensor(robot.action_scale_list(), device=device)
        self.joint_pos_offset_limits = joint_pos_offset_limits(robot, device)
        self.xi = initialize_xi(self, randomize=not evaluation)
        self.motion_frame_index = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.init_f = torch.zeros_like(self.motion_frame_index)
        self.init_root = torch.empty(num_envs, 7, device=device)
        self.episode_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.previous_target = torch.zeros(num_envs, self.num_joints, device=device)
        self.last_action = torch.zeros(num_envs, self.num_joints, device=device)
        self.episode_return = torch.zeros(num_envs, device=device)
        self.terrain_bias = torch.zeros(num_envs, 1, device=device)
        self.failure_reset = None
        if failure_reset_fraction and not evaluation:
            from .failure_reset import FailureReset

            self.failure_reset = FailureReset(motion, num_envs, failure_reset_fraction, max_episode_steps)
        self.reset(torch.arange(num_envs, device=device))
        self.observation_noise_limits = transforms.compute_observation_noise_limits(
            robot.observation_noise, robot.num_joints
        ).to(device)

        if compile_reward and torch.device(device).type == "cuda":
            self.reward_and_termination = torch.compile(
                self.reward_and_termination,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )

    def reward_and_termination(self, state, motion_frame_index, action, last_action, init_root, init_f):
        reward = self.task.reward(
            state, motion_frame_index, action, last_action,
            init_root=init_root, init_f=init_f,
        )
        termination = self.task.termination(state, motion_frame_index)
        return reward, termination

    def state(self):
        state = self.simulation.state()
        if self.terrain_atlas is not None:
            state = (state[0] - self.terrain_origins, *state[1:])
        return state

    def sample_motion_frames(self, num_samples):
        if self.reset_sampler is not None:
            return self.reset_sampler.sample(num_samples)
        selector = getattr(self.motion, "_start_selector", None)
        if selector is not None:
            return selector.sample(num_samples)
        bin_indices = torch.randint(self.motion.num_bins, (num_samples,), device=self.device)
        clip_end = self.motion.clip_end[self.motion.bin_clip[bin_indices]]
        # A start still needs a following reference frame, even in a terminal-only bin.
        start_frames = torch.minimum(self.motion.bin_start[bin_indices], clip_end - 1)
        end_frames = torch.minimum(start_frames + BIN_FRAMES, clip_end)
        return (
            start_frames + (torch.rand(num_samples, device=self.device) * (end_frames - start_frames)).long()
        )

    def reset(self, env_indices, motion_frames=None):
        num_resets = len(env_indices)
        reset_config = self.robot_description.domain_randomization
        explicit_start = motion_frames is not None
        if not explicit_start:
            motion_frames = self.sample_motion_frames(num_resets)
            if self.failure_reset is not None:
                motion_frames = self.failure_reset.choose(env_indices, motion_frames)
        elif self.failure_reset is not None:
            self.failure_reset.target_bin[env_indices] = -1
        if not self.evaluation and (explicit_start or self.failure_reset is not None):
            motion_frames = self.motion.select_start_frames(motion_frames)
        base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = (
            values.clone() for values in self.motion.ref_state(motion_frames)
        )

        def uniform_noise(limits):
            return torch.stack(
                [torch.empty(num_resets, device=self.device).uniform_(-limit, limit) for limit in limits], -1
            )

        if not self.evaluation:
            base_pos_w += uniform_noise(reset_config.reset_pos)
            base_rot_mat_w = so3_exp(uniform_noise(reset_config.reset_rot)) @ base_rot_mat_w
            base_lin_vel_w += uniform_noise(reset_config.reset_lin_vel)
            base_ang_vel_w += uniform_noise(reset_config.reset_ang_vel)
            joint_pos += torch.empty_like(joint_pos).uniform_(
                -reset_config.reset_joint_pos, reset_config.reset_joint_pos
            )
            joint_vel += torch.empty_like(joint_vel).uniform_(
                -reset_config.reset_joint_vel, reset_config.reset_joint_vel
            )
        joint_pos = joint_pos.clamp(
            self.task.kinematics.joint_pos_lower_limit, self.task.kinematics.joint_pos_upper_limit
        )
        physics_pos = base_pos_w
        if self.terrain_atlas is not None:
            clips = torch.searchsorted(self.motion.clip_end, motion_frames.contiguous())
            regions = self.terrain_atlas.clip_scenes[clips]
            self.terrain_regions[env_indices] = regions
            origins = self.terrain_atlas.origins[regions]
            self.terrain_origins[env_indices] = origins
            physics_pos = base_pos_w + origins
        self.simulation.reset(
            env_indices, (physics_pos, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel)
        )
        self.init_root[env_indices] = torch.cat((base_pos_w, mat_to_quat(base_rot_mat_w)), -1)
        self.init_f[env_indices] = motion_frames
        self.motion_frame_index[env_indices] = motion_frames
        self.episode_step[env_indices] = 0
        self.previous_target[env_indices] = joint_pos
        self.last_action[env_indices] = 0
        self.episode_return[env_indices] = 0
        amplitude = 0. if self.evaluation else getattr(self.motion, "height_scan_noise", {}).get("episode_bias", 0.)
        self.terrain_bias[env_indices] = torch.empty(num_resets, 1, device=self.device).uniform_(-amplitude, amplitude)
        if not self.evaluation:
            randomize_joint_pos_offsets(self.xi, env_indices, self.joint_pos_offset_limits)
            if self.robot_description.has_action_delay:
                max_lag = round(reset_config.action_delay_max_ms / 5)
                if max_lag:
                    self.xi[env_indices, -1] = torch.randint(
                        max_lag + 1, (num_resets,), device=self.device,
                    ).to(self.xi.dtype)
                else:
                    self.xi[env_indices, -1] = self.robot_description.action_delay_steps

    def observe(self, state=None):
        observation = transforms.compute_observation(
            self.state() if state is None else state,
            self.last_action,
            self.xi,
            self.motion_frame_index,
            self.motion,
            self.default_joint_pos,
        )
        return (
            observation
            if self.evaluation
            else transforms.apply_observation_noise(observation, self.observation_noise_limits)
        )

    def step(self, action):
        state = self.state()
        last_action = self.last_action.clone()
        motion_frame_index = self.motion_frame_index.clone()
        episode_step = self.episode_step.clone()
        joint_pos_offset = self.xi[:, 1 : 1 + self.num_joints]
        target_joint_pos = self.default_joint_pos + joint_pos_offset + self.action_scale * action
        previous_target = self.previous_target.clone()
        if self.robot_description.has_action_delay:
            self.simulation.step(target_joint_pos, previous_target, self.xi[:, -1].long())
        else:
            self.simulation.step(target_joint_pos)
        self.previous_target = target_joint_pos.clone()
        next_state = self.state()
        self.timer.record("collect_physics")
        next_motion_frame_index = motion_frame_index + 1
        reward, termination = self.reward_and_termination(
            next_state, next_motion_frame_index, action, last_action, self.init_root, self.init_f,
        )
        if self.terrain_atlas is not None:
            xy = next_state[0][:, :2]
            outside = ((xy < self.terrain_atlas.low[self.terrain_regions])
                       | (xy > self.terrain_atlas.high[self.terrain_regions])).any(-1)
            termination = termination | outside
        clip_end_frame = self.motion.end_frame(motion_frame_index)
        timeout = (next_motion_frame_index >= clip_end_frame) | (episode_step + 1 >= self.max_episode_steps)
        done = termination | timeout
        self.timer.record("collect_reward")
        transition = dict(
            state=transforms.flatten_state(state),
            next_state=transforms.flatten_state(next_state),
            action=action.clone(),
            last_action=last_action,
            previous_target=previous_target,
            motion_frame_index=motion_frame_index,
            episode_step=episode_step,
            init_root=self.init_root.clone(),
            init_f=self.init_f.clone(),
            xi=self.xi.clone(),
            reward=reward,
            termination=termination,
            done=done,
            transition_cut=done,
            terrain_bias=self.terrain_bias.clone(),
        )
        if self.failure_reset is not None:
            self.failure_reset.observe(next_motion_frame_index, termination, done)
        self.motion_frame_index = next_motion_frame_index
        self.episode_step += 1
        self.last_action = action.clone()
        self.episode_return += reward
        completed_env_indices = done.nonzero().flatten()
        if len(completed_env_indices) > 0:
            episode_length = self.episode_step[completed_env_indices].float()
            transition["episode_length"] = episode_length
            transition["normalized_episode_return"] = self.episode_return[completed_env_indices] / (
                episode_length * MAX_STEP_REWARD
            )
            if not self.evaluation:
                self.reset(completed_env_indices)
        self.timer.record("collect_finalize")
        return transition
