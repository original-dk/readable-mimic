"""Fine-tune a supervised PHP task encoder through frozen motion dynamics."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import data_transforms as transforms
from .config import load_config
from .critic import Critic
from .func_encoder import FuncEncoder
from .func_encoder_rollout import FuncEncoderRollout, encoder_latent
from .robot import get_robot
from .sim import CONTROL_DT, compute_xi_dim
from .terrain import attach_contact_labels
from .train_func_encoder import create_php_env, load_teacher, observe_history, save_encoder
from .world_model import WorldModel


def load_dynamics(checkpoint, robot, device):
    config = checkpoint["config"]
    joints, xi_dim = robot.num_joints, compute_xi_dim(robot)
    world_model = WorldModel(
        joints, xi_dim, use_last_action=robot.has_action_delay,
        hidden_dims=tuple(map(int, config["wm_hidden"].split(","))),
        structured=config["wm_structured"], control_time_step=CONTROL_DT,
    )
    command_dim = transforms.compute_command_dim(joints, config["goal_frames"])
    critic = Critic(transforms.compute_critic_input_dim(
        joints, len(robot.tracked_bodies), xi_dim, command_dim, robot.has_action_delay,
    ))
    world_model.load_state_dict(checkpoint["world_model"])
    critic.load_state_dict(checkpoint["critic"])
    return world_model.to(device), critic.to(device)


@torch.no_grad()
def collect_starts(env, student, actor, history, steps, horizon):
    motion = env.motion
    reward = history.new_zeros(())
    for step in range(steps):
        state, frames = env.state(), env.motion_frame_index
        history = observe_history(env, state, history)
        boxes = motion.terrain_bank.for_frames(frames)
        action = actor.decode(history, encoder_latent(student, history, state, frames, motion, boxes))
        if step == steps - 1:
            rows = torch.nonzero(frames + horizon <= motion.end_frame(frames)).flatten()
            start = {name: getattr(env, name)[rows] for name in (
                "motion_frame_index", "xi", "last_action", "previous_target", "init_root", "init_f",
            )}
            start["state"] = transforms.flatten_state(tuple(component[rows] for component in state))
            start_history = history[rows]
        reward += env.step(action.clamp(-20, 20))["reward"].sum()
    return history, start, start_history, reward / (steps * env.num_envs)


def optimize_starts(rollout, student, optimizer, starts, history, batch_size, bc_weight):
    indices = torch.randperm(len(history), device=history.device)
    totals = history.new_zeros(2)
    for rows in indices.split(batch_size):
        if not len(rows):
            continue
        batch = {name: values[rows] for name, values in starts.items()}
        loss, imagined_return, bc_loss = rollout.loss(student, batch, history[rows], bc_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        totals += torch.stack((imagined_return, bc_loss)) * len(rows)
    return totals / max(1, len(history))


def train(config, args):
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA PHP rollouts require CUDA-enabled PyTorch and an NVIDIA GPU")
    torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    teacher_config = checkpoint["config"]
    actor = load_teacher(checkpoint, get_robot(config.robot), device)
    saved = torch.load(args.func_encoder, map_location="cpu", weights_only=True)
    architecture = saved["architecture"]
    observation_dim = actor.observation_normalizer.mean.numel()
    if architecture["history_length"] != actor.history_length or architecture["observation_dim"] != observation_dim:
        raise ValueError("Func encoder history and observation dimensions must match the frozen Actor")
    student = FuncEncoder(**architecture).to(device)
    student.load_state_dict(saved["func_encoder"])

    env = create_php_env(config, teacher_config, args.num_envs, device)
    if int(env.motion.clip_len.max()) <= args.horizon:
        raise ValueError("The rollout horizon must fit at least one PHP clip")
    world_model, critic = load_dynamics(checkpoint, env.robot_description, device)
    del checkpoint
    contact_reward = teacher_config.get("contact_reward", 0.0)
    if contact_reward:
        env.task.feet = [env.robot_description.tracked_bodies.index(name)
                         for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        attach_contact_labels(env.motion, env.task.feet)
    rollout = FuncEncoderRollout(
        env, actor, world_model, critic, teacher_config["goal_frames"], args.horizon,
        teacher_config["gamma"], contact_reward,
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    history = torch.zeros(args.num_envs, actor.history_length, observation_dim, device=device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.iterations + 1):
        history, starts, start_history, sim_reward = collect_starts(
            env, student, actor, history, args.rollout_steps, args.horizon,
        )
        metrics = optimize_starts(rollout, student, optimizer, starts, start_history, args.batch_size, args.bc_weight)
        if iteration == 1 or iteration % 10 == 0 or iteration == args.iterations:
            imagined_return, latent_mse, reward = torch.cat((metrics, sim_reward[None])).tolist()
            print(json.dumps(dict(
                iteration=iteration, starts=len(start_history), imagined_return=imagined_return,
                latent_mse=latent_mse, sim_reward=reward,
            )), flush=True)
        if iteration % args.save_every == 0 or iteration == args.iterations:
            save_encoder(output, student, architecture, args.checkpoint, iteration)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True, help="Frozen Actor, WM and Critic checkpoint")
    parser.add_argument("--func-encoder", required=True, help="Stage-1 task encoder checkpoint")
    parser.add_argument("--output", default="runs/umi_php_step2")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--bc-weight", type=float, default=0.1)
    args = parser.parse_args(argv)
    for name in ("num_envs", "rollout_steps", "horizon", "batch_size", "iterations", "save_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.bc_weight) or args.bc_weight < 0:
        parser.error("--bc-weight must be finite and nonnegative")
    train(load_config(args.config, restore_training_config=False), args)


if __name__ == "__main__":
    main()
