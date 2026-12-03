"""Stage 3: Reference-free Goal-Reaching PPO fine-tuning of FuncEncoder over procedural terrains."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from . import data_transforms as transforms
from .actor import load_actor
from .common import RunningNorm, mlp
from .config import ObservationNoiseConfig, load_config
from .func_encoder import FuncEncoder, HEIGHT_SCAN_SHAPE
from .robot import get_robot
from .sim import DomainRandomizationConfig
from .stage3_env import Stage3Env


class Stage3Critic(nn.Module):
    def __init__(self, input_dim, hidden_dims=(512, 256, 128)):
        super().__init__()
        self.normalizer = RunningNorm(input_dim)
        self.network = mlp(input_dim, list(hidden_dims), 1, activation=nn.SiLU)

    def forward(self, obs):
        return self.network(self.normalizer(obs)).squeeze(-1)


def compute_gae(rewards, values, last_value, terminations, dones, gamma=0.99, lam=0.95):
    steps = len(rewards)
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(steps)):
        next_val = last_value if t == steps - 1 else values[t + 1]
        # Bootstrap on timeouts (done & ~termination), zero out on true terminations.
        not_term = (~terminations[t]).float()
        not_done = (~dones[t]).float()
        delta = rewards[t] + gamma * next_val * not_term - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values


def ppo_update(
    func_encoder,
    log_std,
    critic,
    init_encoder,
    optimizer,
    rollout,
    *,
    epochs=4,
    minibatches=8,
    clip=0.2,
    entropy_coef=0.002,
    anchor_coef=0.02,
):
    histories, goals, scans, critic_obs, latents, old_log_probs, advantages, returns = rollout
    n = len(returns)
    advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    batch_size = max(1, n // minibatches)
    p_loss_sum = v_loss_sum = a_loss_sum = 0.0
    updates = 0

    for _ in range(epochs):
        perm = torch.randperm(n, device=returns.device)
        for idx in perm.split(batch_size):
            h, g, s = histories[idx], goals[idx], scans[idx]
            z_mean = func_encoder(h, g, s)
            std = log_std.clamp(-4.0, -0.5).exp()
            dist = Normal(z_mean, std)
            log_prob = dist.log_prob(latents[idx]).sum(-1)
            ratio = (log_prob - old_log_probs[idx]).exp()
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * adv
            policy_loss = -torch.minimum(surr1, surr2).mean()
            entropy = dist.entropy().sum(-1).mean()

            value_pred = critic(critic_obs[idx])
            value_loss = 0.5 * F.mse_loss(value_pred, returns[idx])

            anchor_loss = returns.new_zeros(())
            if anchor_coef > 0 and init_encoder is not None:
                with torch.no_grad():
                    z_init = init_encoder(h, g, s)
                anchor_loss = F.mse_loss(z_mean, z_init)

            loss = policy_loss + value_loss - entropy_coef * entropy + anchor_coef * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(func_encoder.parameters()) + [log_std] + list(critic.parameters()), 1.0,
            )
            optimizer.step()

            p_loss_sum += float(policy_loss.detach())
            v_loss_sum += float(value_loss.detach())
            a_loss_sum += float(anchor_loss.detach())
            updates += 1

    return p_loss_sum / updates, v_loss_sum / updates, a_loss_sum / updates


def save_stage3(output, func_encoder, architecture, teacher_checkpoint, iteration):
    payload = dict(
        func_encoder=func_encoder.state_dict(),
        architecture=architecture,
        teacher_checkpoint=str(Path(teacher_checkpoint).resolve()),
        iteration=iteration,
    )
    tmp = output / "last.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(output / "last.pt")
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_dir / f"iteration_{iteration:06d}.pt")


def train(config, args):
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA Stage 3 training requires CUDA-enabled PyTorch and an NVIDIA GPU")
    torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    teacher_config = checkpoint["config"]
    if teacher_config.get("pi_ref_skip", False):
        raise ValueError("Stage 3 requires a frozen Actor with pi_ref_skip=false")
    robot = replace(
        get_robot(config.robot),
        domain_randomization=DomainRandomizationConfig(**teacher_config["domain_randomization"]),
        observation_noise=ObservationNoiseConfig(**teacher_config["observation_noise"]),
    )
    actor = load_actor(checkpoint, robot, device).eval().requires_grad_(False)
    del checkpoint

    saved = torch.load(args.func_encoder, map_location="cpu", weights_only=True)
    architecture = saved["architecture"]
    func_encoder = FuncEncoder(**architecture).to(device)
    func_encoder.load_state_dict(saved["func_encoder"])
    init_encoder = deepcopy(func_encoder).eval().requires_grad_(False) if args.anchor_coef > 0 else None
    log_std = nn.Parameter(torch.full((32,), math.log(args.init_std), device=device))

    env = Stage3Env(
        config, robot, args.num_envs, device,
        num_tiles=args.num_tiles, max_episode_steps=args.max_episode_steps, seed=config.seed,
    )
    obs, goal, scan, critic_obs = env.observe()
    critic = Stage3Critic(critic_obs.shape[-1]).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": func_encoder.parameters(), "lr": args.lr},
            {"params": [log_std], "lr": args.lr},
            {"params": critic.parameters(), "lr": args.critic_lr},
        ]
    )

    history = transforms.compute_observation_history(obs, actor.history_length)
    steps = args.rollout_steps
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metrics_file = output / "metrics.jsonl"

    for iteration in range(1, args.iterations + 1):
        started = time.perf_counter()
        buf_hist = history.new_empty((steps, *history.shape))
        buf_goal = goal.new_empty((steps, *goal.shape))
        buf_scan = scan.new_empty((steps, *scan.shape))
        buf_cobs = critic_obs.new_empty((steps, *critic_obs.shape))
        buf_z = goal.new_empty((steps, args.num_envs, 32))
        buf_logp = goal.new_empty((steps, args.num_envs))
        buf_val = goal.new_empty((steps, args.num_envs))
        buf_rew = goal.new_empty((steps, args.num_envs))
        buf_term = torch.empty((steps, args.num_envs), dtype=torch.bool, device=device)
        buf_done = torch.empty((steps, args.num_envs), dtype=torch.bool, device=device)

        reached_sum = fell_sum = 0.0
        max_z = 0.0
        func_encoder.eval()
        with torch.no_grad():
            for t in range(steps):
                obs, goal, scan, critic_obs = env.observe()
                history = transforms.update_observation_history(history, obs, env.episode_step == 0)
                critic.normalizer.update(critic_obs)
                z_mean = func_encoder(history, goal, scan)
                dist = Normal(z_mean, log_std.clamp(-4.0, -0.5).exp())
                z = dist.sample()
                action = actor.decode(history, z.clamp(-1.0, 1.0)).clamp(-20.0, 20.0)

                buf_hist[t] = history
                buf_goal[t] = goal
                buf_scan[t] = scan
                buf_cobs[t] = critic_obs
                buf_z[t] = z
                buf_logp[t] = dist.log_prob(z).sum(-1)
                buf_val[t] = critic(critic_obs)

                rew, term, done, m = env.step(action)
                buf_rew[t] = rew
                buf_term[t] = term
                buf_done[t] = done
                reached_sum += float(m["reached"])
                fell_sum += float(m["fell"])
                max_z = max(max_z, float(m["max_z"]))

            _, _, _, last_cobs = env.observe()
            last_val = critic(last_cobs)
            advantages, returns = compute_gae(buf_rew, buf_val, last_val, buf_term, buf_done, config.gamma, config.lam)

        func_encoder.train()
        rollout = tuple(
            x.flatten(0, 1)
            for x in (buf_hist, buf_goal, buf_scan, buf_cobs, buf_z, buf_logp, advantages, returns)
        )
        p_loss, v_loss, a_loss = ppo_update(
            func_encoder, log_std, critic, init_encoder, optimizer, rollout,
            epochs=args.ppo_epochs, minibatches=args.minibatches,
            entropy_coef=args.entropy_coef, anchor_coef=args.anchor_coef,
        )

        if iteration == 1 or iteration % args.log_every == 0 or iteration == args.iterations:
            record = dict(
                iteration=iteration,
                mean_reward=float(buf_rew.mean()),
                waypoint_rate=reached_sum / steps,
                fall_rate=fell_sum / steps,
                max_base_z=max_z,
                latent_std=float(log_std.clamp(-4.0, -0.5).exp().mean()),
                policy_loss=p_loss,
                value_loss=v_loss,
                anchor_loss=a_loss,
                seconds=time.perf_counter() - started,
            )
            line = json.dumps(record)
            print(line, flush=True)
            with metrics_file.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

        if iteration % args.save_every == 0 or iteration == args.iterations:
            save_stage3(output, func_encoder, architecture, args.checkpoint, iteration)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True, help="Frozen motion policy checkpoint")
    parser.add_argument("--func-encoder", required=True, help="Stage 2 FuncEncoder checkpoint")
    parser.add_argument("--output", default="runs/umi_php_stage3")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--num-tiles", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--init-std", type=float, default=0.12)
    parser.add_argument("--entropy-coef", type=float, default=0.002)
    parser.add_argument("--anchor-coef", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args(argv)
    train(load_config(args.config, restore_training_config=False), args)


if __name__ == "__main__":
    main()
