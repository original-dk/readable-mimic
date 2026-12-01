from __future__ import annotations
import torch
import torch.nn as nn
from .common import mlp, RunningNorm


class Actor(nn.Module):
    """Encode command and decode observation_history into action with an optional ref pose skip."""

    def __init__(
        self,
        observation_dim: int,
        command_dim: int,
        num_actions: int,
        history_length: int = 10,
        motion_latent_dim: int = 32,
        encoder_hidden_dims=(2048, 1024, 512, 256),
        decoder_hidden_dims=(2048, 1024, 512, 256),
        ref_action_skip=None,
    ):
        super().__init__()
        self.history_length = history_length
        self.ref_joint_pos_offset = None
        if ref_action_skip is not None:
            self.ref_joint_pos_offset = ref_action_skip[0]
            self.register_buffer("default_joint_pos", torch.tensor(ref_action_skip[1], dtype=torch.float32))
            self.register_buffer("action_scale", torch.tensor(ref_action_skip[2], dtype=torch.float32))
        self.command_encoder = mlp(command_dim, list(encoder_hidden_dims), motion_latent_dim)
        self.action_decoder = mlp(
            motion_latent_dim + observation_dim * history_length, list(decoder_hidden_dims), num_actions
        )
        with torch.no_grad():
            self.action_decoder[-1].weight.mul_(0.01)
            self.action_decoder[-1].bias.zero_()
        self.observation_normalizer = RunningNorm(observation_dim)
        self.command_normalizer = RunningNorm(command_dim)

    def forward(
        self,
        observation_history: torch.Tensor,
        command: torch.Tensor,
        motion_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """obs_hist: (B, history_length, obs_dim) noisy observations, newest last. ``z`` (optional) is
        ``encode(command)`` computed beforehand."""
        if motion_latent is None:
            motion_latent = self.encode(command)
        action = self.decode(observation_history, motion_latent)
        if self.ref_joint_pos_offset is not None:
            ref_joint_pos = command[
                ..., self.ref_joint_pos_offset : self.ref_joint_pos_offset + action.shape[-1]
            ]
            action = action + (ref_joint_pos - self.default_joint_pos) / self.action_scale
        return action

    def decode(self, observation_history: torch.Tensor, motion_latent: torch.Tensor) -> torch.Tensor:
        history = self.observation_normalizer(observation_history).flatten(-2)
        return self.action_decoder(torch.cat((motion_latent, history), -1))

    def encode(self, command: torch.Tensor) -> torch.Tensor:
        """Motion latent z from the command features (reference only, independent of the robot state)."""
        return torch.tanh(self.command_encoder(self.command_normalizer(command)))


def actor_kwargs(config: dict, robot) -> dict:
    """Policy keyword arguments of a run with the training arguments ``config``."""
    return {"ref_action_skip": ref_action_skip(config, robot)}


def select_actor_weights(checkpoint):
    average = checkpoint.get("actor_average")
    if average is not None and int(average["n_averaged"]) > 0:
        return {
            name.removeprefix("module."): value
            for name, value in average.items()
            if name.startswith("module.")
        }
    return checkpoint["actor"]


def load_actor(checkpoint, robot, device):
    from .data_transforms import compute_command_dim, compute_observation_dim

    config = checkpoint["config"]
    if config["robot"] != robot.name:
        raise ValueError("Checkpoint robot does not match the configured robot")
    actor = Actor(
        compute_observation_dim(robot.num_joints),
        compute_command_dim(robot.num_joints, config["goal_frames"]),
        robot.num_joints,
        history_length=config["hist"],
        encoder_hidden_dims=tuple(map(int, config["enc_hidden"].split(","))),
        decoder_hidden_dims=tuple(map(int, config["dec_hidden"].split(","))),
        **actor_kwargs(config, robot),
    )
    actor.load_state_dict(select_actor_weights(checkpoint))
    return actor.to(device).eval()


def ref_action_skip(config: dict, robot):
    """Policy(ref_skip=...) argument of a run with the training arguments ``config`` (None without --pi_ref_skip)."""
    if not config.get("pi_ref_skip", False):
        return None
    from .motion import REF_JOINT_POS_COMMAND_OFFSET

    return (REF_JOINT_POS_COMMAND_OFFSET, robot.default_joint_pos_list(), robot.action_scale_list())
