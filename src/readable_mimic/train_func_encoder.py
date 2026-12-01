"""Fit a task encoder to PHP motion latents using frozen-Actor rollouts."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import data_transforms as transforms
from .actor import load_actor
from .config import load_config, ObservationNoiseConfig
from .env import TrackingEnv
from .func_encoder import FuncEncoder, HEIGHT_SCAN_SHAPE, randomize_height_scan, reference_goal_command
from .kinematics import Kinematics
from .motion import ReferenceMotion
from .robot import get_robot
from .self_collision_starts import configure_start_selection
from .sim import DomainRandomizationConfig
from .task import RewardConfig, TrackingTask
from .terrain import TerrainBank, configure_scene, height_scan, terrain_motion_source


def load_teacher(checkpoint, robot, device):
    if checkpoint["config"].get("pi_ref_skip", False):
        raise ValueError("Latent-only supervision requires a teacher checkpoint with pi_ref_skip=false")
    return load_actor(checkpoint, robot, device).requires_grad_(False)


def create_php_env(config, teacher_config, num_envs, device):
    if not config.terrain_manifest:
        raise ValueError("PHP training requires terrain_manifest")
    robot = replace(
        get_robot(config.robot),
        domain_randomization=DomainRandomizationConfig(**teacher_config["domain_randomization"]),
        observation_noise=ObservationNoiseConfig(**teacher_config["observation_noise"]),
    )
    robot = configure_scene(robot, config)
    files, loader, robot = terrain_motion_source(None, robot, config.terrain_manifest)
    kinematics = Kinematics(robot, device)
    motion = ReferenceMotion(files, kinematics, device, loader)
    configure_start_selection(
        motion, robot, config.self_collision_reset, config.grad_optimization.get("reset_tail", 50),
        load_motion=loader,
    )
    motion.terrain_bank = TerrainBank(motion, robot.terrain_scenes)
    motion.height_scan_noise = config.height_scan_noise
    task = TrackingTask(kinematics, motion, RewardConfig(**teacher_config["reward"]))
    return TrackingEnv(
        config.simulation, num_envs, robot, motion, task, device,
        max_episode_steps=config.max_episode_steps, backend=config.simulator,
        genesis_settings=config.genesis,
    )


def observe_history(env, state, history):
    observation = transforms.compute_observation(
        state, env.last_action, env.xi, env.motion_frame_index, env.motion, env.default_joint_pos,
    )
    observation = transforms.apply_observation_noise(observation, env.observation_noise_limits)
    return transforms.update_observation_history(history, observation, env.episode_step == 0)


def save_encoder(output, student, architecture, teacher_checkpoint, iteration):
    temporary = output / "last.pt.tmp"
    torch.save(dict(
        func_encoder=student.state_dict(), architecture=architecture,
        teacher_checkpoint=str(Path(teacher_checkpoint).resolve()), iteration=iteration,
    ), temporary)
    temporary.replace(output / "last.pt")


@torch.no_grad()
def collect_rollout(env, teacher, history, command_offsets, steps):
    motion = env.motion
    histories = history.new_empty((steps, *history.shape))
    goals = history.new_empty((steps, env.num_envs, 3))
    scans = history.new_empty((steps, env.num_envs, math.prod(HEIGHT_SCAN_SHAPE)))
    latents = history.new_empty((steps, env.num_envs, 32))
    reward = history.new_zeros(())
    for step in range(steps):
        frames = env.motion_frame_index
        state = env.state()
        history = observe_history(env, state, history)
        command = transforms.compute_command(frames, command_offsets, motion)
        latent = teacher.encode(command)
        histories[step] = history
        goals[step] = reference_goal_command(state, frames, motion)
        scans[step] = height_scan(state, motion.terrain_bank.for_frames(frames), HEIGHT_SCAN_SHAPE)
        noise = getattr(motion, "height_scan_noise", None)
        if noise is not None:
            scans[step] = randomize_height_scan(scans[step], noise, getattr(env, "terrain_bias", None))
        latents[step] = latent
        transition = env.step(teacher.decode(history, latent).clamp(-20, 20))
        reward += transition["reward"].sum()
    batch = tuple(value.flatten(0, 1) for value in (histories, goals, scans, latents))
    return history, batch, reward / (steps * env.num_envs)


def fit_rollout(student, optimizer, teacher, batch, batch_size):
    history, goal, scan, target = batch
    indices = torch.randperm(len(target), device=target.device)
    error_sum = target.new_zeros(())
    for rows in indices.split(batch_size):
        prediction = student(history[rows], goal[rows], scan[rows])
        loss = F.mse_loss(prediction, target[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        error_sum += loss.detach() * len(rows)

    with torch.no_grad():
        rows = indices[:batch_size]
        current_history = history[rows]
        predicted = student(current_history, goal[rows], scan[rows])
        action_error = F.mse_loss(
            teacher.decode(current_history, predicted),
            teacher.decode(current_history, target[rows]),
        )
    return error_sum / len(target), action_error


def train(config, args):
    if not config.terrain_manifest:
        raise ValueError("PHP supervision requires terrain_manifest")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA teacher rollouts require CUDA-enabled PyTorch and an NVIDIA GPU")
    torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    teacher_config = checkpoint["config"]
    teacher = load_teacher(checkpoint, get_robot(config.robot), device)
    goal_frames = teacher_config["goal_frames"]
    del checkpoint

    env = create_php_env(config, teacher_config, args.num_envs, device)
    observation_dim = transforms.compute_observation_dim(env.num_joints)
    architecture = {"observation_dim": observation_dim, "history_length": teacher.history_length}
    student = FuncEncoder(**architecture).to(device)
    student.observation_normalizer.load_state_dict(teacher.observation_normalizer.state_dict())
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    history = torch.zeros(args.num_envs, teacher.history_length, observation_dim, device=device)
    command_offsets = torch.arange(1, goal_frames + 1, device=device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.iterations + 1):
        started = time.perf_counter()
        history, batch, reward = collect_rollout(env, teacher, history, command_offsets, args.rollout_steps)
        latent_mse, action_mse = fit_rollout(student, optimizer, teacher, batch, args.batch_size)
        if iteration == 1 or iteration % 10 == 0 or iteration == args.iterations:
            metrics = torch.stack((latent_mse, action_mse, reward)).tolist()
            print(json.dumps(dict(
                iteration=iteration, samples=len(batch[-1]), latent_mse=metrics[0],
                action_mse=metrics[1], teacher_reward=metrics[2],
                seconds=time.perf_counter() - started,
            )), flush=True)
        del batch
        if iteration % args.save_every == 0 or iteration == args.iterations:
            save_encoder(output, student, architecture, args.checkpoint, iteration)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True, help="Frozen PHP motion policy checkpoint")
    parser.add_argument("--output", default="runs/umi_php_step1")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args(argv)
    for name in ("num_envs", "rollout_steps", "batch_size", "iterations", "save_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    train(load_config(args.config, restore_training_config=False), args)


if __name__ == "__main__":
    main()
