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


def randomize_height_scan(scan, noise, height_bias=None, unknown_height=-4., shape=HEIGHT_SCAN_SHAPE):
    amount = noise["uniform"]
    if amount:
        scan = scan + (2 * torch.rand_like(scan) - 1) * amount
    if height_bias is not None:
        scan = scan + height_bias
    missing = missing_scan_patch(
        scan, noise.get("unknown_fraction", (0., 0.)), noise.get("unknown_probability", 1.), shape=shape,
    )
    return torch.where(~missing, scan, unknown_height)


class FuncEncoder(nn.Module):
    def __init__(
        self,
        observation_dim,
        history_length,
        latent_dim=32,
        hidden_dims=(512, 256, 128),
        embed_dim=64,
        num_heads=4,
        num_queries=4,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads, self.num_queries = embed_dim, num_heads, num_queries
        self.observation_normalizer = RunningNorm(observation_dim)
        rows, cols = HEIGHT_SCAN_SHAPE
        x = (torch.arange(0, rows, 2, dtype=torch.float32) - (rows - 1) / 2) * 0.1
        y = (torch.arange(0, cols, 2, dtype=torch.float32) - (cols - 1) / 2) * 0.1
        gx, gy = torch.meshgrid(x, y, indexing="ij")
        self.num_tokens = len(x) * len(y)
        self.register_buffer("grid_xy", torch.stack((gx.flatten(), gy.flatten()), -1))
        self.terrain_cnn = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, embed_dim, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.pos_encoder = nn.Linear(2, embed_dim)
        state_dim = observation_dim * history_length + 3
        self.query_encoder = mlp(state_dim, [256], embed_dim, activation=nn.SiLU)
        self.query_embed = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, 2 * embed_dim)
        head_dim = embed_dim // num_heads
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        self.attended_norm = nn.LayerNorm(num_queries * embed_dim)
        self.network = mlp(
            state_dim + num_queries * (embed_dim + 3), list(hidden_dims), latent_dim, activation=nn.SiLU,
        )

    def forward(self, observation_history, goal, height_scan):
        batch = height_scan.shape[:-1]
        n = math.prod(batch)
        rows, cols = HEIGHT_SCAN_SHAPE
        valid = height_scan > -3.5
        scan_map = torch.cat((
            torch.where(valid, height_scan, 0.0).reshape(n, 1, rows, cols),
            valid.to(height_scan.dtype).reshape(n, 1, rows, cols),
        ), 1)
        tokens = self.terrain_cnn(scan_map).flatten(2).transpose(1, 2) + self.pos_encoder(self.grid_xy)
        z_tokens = scan_map[:, 0, ::2, ::2].reshape(n, self.num_tokens, 1)
        xyz = torch.cat((self.grid_xy.expand(n, -1, -1), z_tokens), -1)

        history = self.observation_normalizer(observation_history).flatten(-2).reshape(n, -1)
        state_input = torch.cat((history, goal.reshape(n, 3)), -1)
        queries = self.query_encoder(state_input).unsqueeze(1) + self.query_embed

        head_dim = self.embed_dim // self.num_heads
        q = self.q_norm(self.q_proj(queries).view(n, self.num_queries, self.num_heads, head_dim).transpose(1, 2))
        k, v = self.kv_proj(tokens).view(n, self.num_tokens, 2, self.num_heads, head_dim).unbind(2)
        k, v = self.k_norm(k.transpose(1, 2)), v.transpose(1, 2)
        weights = ((q @ k.transpose(-2, -1)) * (head_dim ** -0.5)).softmax(dim=-1)
        attended = self.attended_norm((weights @ v).transpose(1, 2).reshape(n, self.num_queries * self.embed_dim))
        attended_xyz = (weights.mean(dim=1) @ xyz).reshape(n, self.num_queries * 3)

        latent = torch.tanh(self.network(torch.cat((state_input, attended, attended_xyz), -1)))
        return latent.reshape(*batch, -1)
