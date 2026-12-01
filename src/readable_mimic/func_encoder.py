"""Task observations to the frozen motion decoder's latent space."""

import math

import torch
from torch import nn

from .common import RunningNorm, mlp
from .rotations import yaw_mat
from .sim import CONTROL_DT


HEIGHT_SCAN_SHAPE = (17, 11)
GOAL_LOOKAHEAD_STEPS = round(1.0 / CONTROL_DT)
GOAL_RADIUS_M = 0.30


def goal_command(base_pos, base_rotation, target_pos, target_rotation):
    """Bounded horizontal goal and relative yaw in the robot's heading frame."""
    world_to_heading = yaw_mat(base_rotation).transpose(-1, -2)
    displacement = target_pos[..., :2] - base_pos[..., :2]
    direction = (world_to_heading[..., :2, :2] @ displacement.unsqueeze(-1)).squeeze(-1)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(GOAL_RADIUS_M)
    relative_heading = world_to_heading @ yaw_mat(target_rotation)
    yaw = torch.atan2(relative_heading[..., 1, 0], relative_heading[..., 0, 0])
    yaw = (yaw + math.pi).remainder(2 * math.pi) - math.pi
    return torch.cat((direction, yaw.unsqueeze(-1)), -1)


def reference_goal_command(state, frames, motion):
    targets = torch.minimum(frames + GOAL_LOOKAHEAD_STEPS, motion.end_frame(frames))
    return goal_command(state[0], state[1], motion.base_pos_w[targets], motion.base_rotation(targets))


class FuncEncoder(nn.Module):
    def __init__(self, observation_dim, history_length, latent_dim=32, hidden_dims=(512, 256, 128)):
        super().__init__()
        self.observation_normalizer = RunningNorm(observation_dim)
        input_dim = observation_dim * history_length + 3 + math.prod(HEIGHT_SCAN_SHAPE)
        self.network = mlp(input_dim, list(hidden_dims), latent_dim, activation=nn.SiLU)

    def forward(self, observation_history, goal, height_scan):
        history = self.observation_normalizer(observation_history).flatten(-2)
        return torch.tanh(self.network(torch.cat((history, goal, height_scan), -1)))
