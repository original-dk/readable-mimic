"""Differentiable task-encoder rollouts over frozen motion dynamics."""

import torch
from torch.nn import functional as F

from . import data_transforms as transforms
from .func_encoder import reference_goal_command
from .terrain import height_scan


def encoder_latent(encoder, history, state, frames, motion, boxes):
    return encoder(history, reference_goal_command(state, frames, motion), height_scan(state, boxes))


class FuncEncoderRollout:
    def __init__(self, env, actor, world_model, critic, command_frames, horizon, gamma, contact_reward):
        self.env = env
        self.actor = actor.eval().requires_grad_(False)
        self.world_model = world_model.eval().requires_grad_(False)
        self.critic = critic.eval().requires_grad_(False)
        self.horizon = horizon
        self.contact_reward = contact_reward
        self.command_offsets = torch.arange(1, command_frames + 1, device=env.device)
        self.steps = torch.arange(horizon, device=env.device)[:, None]
        self.discounts = gamma ** self.steps.float()
        self.bootstrap_discount = gamma ** horizon
        self.xi_center, self.xi_scale = transforms.compute_xi_normalization(
            env.robot_description, env.joint_pos_offset_limits,
        )

    def loss(self, encoder, start, history, bc_weight):
        env, motion = self.env, self.env.motion
        state = transforms.unflatten_state(start["state"])
        frames, xi = start["motion_frame_index"], start["xi"]
        last_action = start["last_action"]
        previous_target = start["previous_target"] if self.world_model.use_last_action else None
        normalized_xi = transforms.compute_normalized_xi(xi, self.xi_center, self.xi_scale)
        boxes = motion.terrain_bank.for_frames(frames)
        default_target = env.default_joint_pos + xi[:, 1:1 + env.num_joints]
        rollout_frames = frames + self.steps
        next_frames = rollout_frames + 1
        with torch.no_grad():
            bootstrap_command = transforms.compute_command(next_frames[-1], self.command_offsets, motion)
            if bc_weight:
                teacher_command = transforms.compute_command(rollout_frames.flatten(), self.command_offsets, motion)
                teacher_latents = self.actor.encode(teacher_command)

        states, actions, previous_actions, latents = [], [], [], []
        for step_frames, step_next_frames in zip(rollout_frames, next_frames):
            latent = encoder_latent(encoder, history, state, step_frames, motion, boxes)
            action = self.actor.decode(history, latent).clamp(-20, 20)
            state = self.world_model.step(
                state, action, last_action, normalized_xi, previous_target, terrain_boxes=boxes,
            )
            if self.world_model.use_last_action:
                previous_target = default_target + env.action_scale * action
            states.append(state)
            actions.append(action)
            previous_actions.append(last_action)
            latents.append(latent)
            last_action = action
            observation = transforms.compute_observation(
                state, action, xi, step_next_frames, motion, env.default_joint_pos,
            )
            observation = transforms.apply_observation_noise(observation, env.observation_noise_limits)
            history = transforms.update_observation_history(history, observation)

        flat_state = tuple(torch.cat(components) for components in zip(*states))
        flat_frames = next_frames.flatten()
        init_root, init_f = start["init_root"], start["init_f"]
        rewards = env.task.reward(
            flat_state, flat_frames, torch.cat(actions), torch.cat(previous_actions),
            init_root=init_root.repeat(self.horizon, 1), init_f=init_f.repeat(self.horizon),
            foot_contact_reward_weight=self.contact_reward,
        ).view(self.horizon, -1)
        terminations = env.task.soft_termination(flat_state, flat_frames).reshape_as(rewards)
        features = transforms.compute_critic_input(
            state, next_frames[-1], normalized_xi, bootstrap_command, env.task, init_root, init_f, previous_target,
        )
        returns, _, _ = transforms.compute_actor_return(
            rewards, terminations, self.critic(features), self.discounts, self.bootstrap_discount,
        )
        bc_loss = F.mse_loss(torch.cat(latents), teacher_latents) if bc_weight else returns.new_zeros(())
        return -returns.mean() + bc_weight * bc_loss, returns.mean().detach(), bc_loss.detach()
