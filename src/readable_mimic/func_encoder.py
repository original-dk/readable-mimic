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


def missing_scan_patch(scan, fraction, probability=1., shape=HEIGHT_SCAN_SHAPE):
    """Cheap spatially contiguous missing-data augmentation, not a LiDAR simulator."""
    lower, upper = fraction
    if upper == 0 or probability == 0:
        return torch.zeros_like(scan, dtype=torch.bool)
    rows, cols = shape
    area = torch.empty_like(scan[..., :1]).uniform_(lower, upper) * (rows * cols)
    aspect = torch.empty_like(area).uniform_(.5, 2.)
    width = (area * aspect).sqrt().clamp(max=float(rows))
    height = (area / width.clamp_min(1e-6)).clamp(max=float(cols))
    width = (area / height.clamp_min(1e-6)).clamp(max=float(rows))
    cx = (torch.rand_like(area) - .5) * (rows - width)
    cy = (torch.rand_like(area) - .5) * (cols - height)
    x = (torch.arange(rows, device=scan.device, dtype=scan.dtype) - (rows - 1) / 2).repeat_interleave(cols)
    y = (torch.arange(cols, device=scan.device, dtype=scan.dtype) - (cols - 1) / 2).repeat(rows)
    enabled = torch.rand_like(area) < probability
    return enabled & ((x - cx).abs() < width / 2) & ((y - cy).abs() < height / 2)


def rear_scan_mask(scan, probability=0., shape=HEIGHT_SCAN_SHAPE):
    """Mask rear rows (x <= cutoff) to match head-mounted LiDAR blind spots."""
    if probability == 0:
        return torch.zeros_like(scan, dtype=torch.bool)
    rows, cols = shape
    x = (torch.arange(rows, device=scan.device, dtype=scan.dtype) - (rows - 1) / 2).repeat_interleave(cols)
    cutoff = torch.empty_like(scan[..., :1]).uniform_(-2.5, .5)
    enabled = torch.rand_like(cutoff) < probability
    return enabled & (x <= cutoff)


def randomize_height_scan(scan, noise, height_bias=None, unknown_height=-4., shape=HEIGHT_SCAN_SHAPE):
    amount = noise["uniform"]
    if amount:
        scan = scan + (2 * torch.rand_like(scan) - 1) * amount
    if height_bias is not None:
        scan = scan + height_bias
    missing = missing_scan_patch(
        scan, noise.get("unknown_fraction", (0., 0.)), noise.get("unknown_probability", 1.), shape=shape,
    ) | rear_scan_mask(scan, noise.get("rear_unknown_probability", 0.), shape=shape)
    return torch.where(~missing, scan, unknown_height)


class FuncEncoder(nn.Module):
    def __init__(self, observation_dim, history_length, latent_dim=32, hidden_dims=(512, 256, 128)):
        super().__init__()
        self.observation_normalizer = RunningNorm(observation_dim)
        input_dim = observation_dim * history_length + 3 + math.prod(HEIGHT_SCAN_SHAPE)
        self.network = mlp(input_dim, list(hidden_dims), latent_dim, activation=nn.SiLU)

    def forward(self, observation_history, goal, height_scan):
        history = self.observation_normalizer(observation_history).flatten(-2)
        return torch.tanh(self.network(torch.cat((history, goal, height_scan), -1)))
