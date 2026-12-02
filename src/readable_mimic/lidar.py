"""Head-mounted simulated LiDAR and causal point-cloud elevation mapping.

Static plane/oriented boxes are raycast with first-hit occlusion. This is a
geometric mapping baseline, not ACP's trained neural denoiser or DLIO. Simulator
poses provide odometry. Robot self-occlusion is not modeled by this backend.
"""
from dataclasses import dataclass
import math
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from .func_encoder import HEIGHT_SCAN_SHAPE
from .sim import CONTROL_DT
from .rotations import yaw_mat, mv3, mm3, axis_angle_to_mat, quat_to_mat


@dataclass(frozen=True)
class LidarConfig:
    body: str = "head_link"
    offset: tuple = (0., 0., .56)
    rotation_rpy_deg: tuple = (180., 30., 0.)
    rays: int = 20000
    range_min: float = .1
    range_max: float = 6.
    elevation_min: float = -7.
    elevation_max: float = 52.
    frequency: float = 10.
    resolution: float = .03
    noise_std: float = 0.
    unknown_height: float = -4.

    def __post_init__(self):
        if self.rays < 1 or not 0 <= self.range_min < self.range_max:
            raise ValueError("Invalid LiDAR ray count or range")
        if not -90 <= self.elevation_min < self.elevation_max <= 90:
            raise ValueError("Invalid LiDAR elevation field of view")
        if self.frequency <= 0 or self.frequency > 50 or self.resolution <= 0 or self.noise_std < 0:
            raise ValueError("Invalid LiDAR rate, resolution or noise")
        if len(self.offset) != 3 or not np.isfinite(self.offset).all():
            raise ValueError("Invalid LiDAR mount offset")
        if len(self.rotation_rpy_deg) != 3 or not np.isfinite(self.rotation_rpy_deg).all():
            raise ValueError("Invalid LiDAR mount rotation")


class HeadLidar:
    def __init__(self, robot, kinematics, config, device):
        self.config, self.kinematics = config, kinematics
        self.device = device
        self.boxes = robot.terrain_boxes
        model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        body = model.body(config.body).id
        owner = body
        while model.body(owner).name not in kinematics.body_names:
            owner = int(model.body_parentid[owner])
            if owner == 0:
                raise ValueError("LiDAR mount has no tracked moving ancestor")
        self.owner = kinematics.body_names.index(model.body(owner).name)
        chain = []
        index = self.owner
        while kinematics.parent_indices[index] >= 0:
            chain.append(index)
            index = kinematics.parent_indices[index]
        self.pose_chain = tuple(reversed(chain))
        owner_rotation = data.xmat[owner].reshape(3, 3)
        body_rotation = data.xmat[body].reshape(3, 3)
        mount = data.xpos[body] + body_rotation @ np.asarray(config.offset)
        self.offset = torch.tensor(owner_rotation.T @ (mount - data.xpos[owner]), device=device, dtype=torch.float32)
        from .deployment.lidar import mount_rotation
        self.rotation = torch.tensor(owner_rotation.T @ body_rotation @ mount_rotation(config.rotation_rpy_deg), device=device, dtype=torch.float32)
        # Deterministic panoramic sampling; configurable virtual sensor, not a MID-360 timing replica.
        i = torch.arange(config.rays, device=device, dtype=torch.float32)
        azimuth = i * (math.pi * (3 - math.sqrt(5)))
        low, high = math.sin(math.radians(config.elevation_min)), math.sin(math.radians(config.elevation_max))
        vertical = low + (high - low) * (i + .5) / config.rays
        horizontal = (1 - vertical.square()).sqrt()
        self.directions = torch.stack((horizontal * azimuth.cos(), horizontal * azimuth.sin(), vertical), -1)

    @property
    def boxes(self):
        return self._boxes

    @boxes.setter
    def boxes(self, boxes):
        self._boxes = tuple(boxes)
        tensors = []
        for box in self._boxes:
            values = torch.tensor(box, device=self.device, dtype=torch.float32)
            if len(box) == 6:
                half, rotation = values[3:], torch.eye(3, device=self.device)
            elif len(box) == 10:
                half = values[7:] / 2
                rotation = quat_to_mat(values[3:7] / values[3:7].norm())
            else:
                raise ValueError("LiDAR boxes require xyz+half-size or xyz+wxyz+full-size")
            tensors.append((values[:3], half, rotation))
        self.box_tensors = tuple(tensors)

    def pose(self, state):
        # Only the base-to-mount chain matters. Arms/legs and velocities are unnecessary.
        position, rotation = state[:2]
        kinematics = self.kinematics
        for index in self.pose_chain:
            position = position + mv3(rotation, kinematics.joint_origin_pos[index])
            rotation = mm3(mm3(rotation, kinematics.joint_origin_rot_mat[index]),
                           axis_angle_to_mat(kinematics.joint_axes[index], state[4][..., kinematics.body_joint_indices[index]]))
        origin = position + (rotation @ self.offset[..., None]).squeeze(-1)
        return origin, rotation @ self.rotation

    @torch.no_grad()
    def cast(self, state):
        origin, rotation = self.pose(state)
        return self.cast_pose(origin, rotation)

    @torch.no_grad()
    def cast_pose(self, origin, rotation):
        direction = self.directions @ rotation.transpose(-1, -2)
        start = origin.unsqueeze(-2)
        dz = direction[..., 2]
        ground_distance = -start[..., 2] / torch.where(dz.abs() > 1e-8, dz, torch.ones_like(dz))
        distance = torch.where((dz < -1e-8) & (ground_distance >= 0), ground_distance, torch.inf)
        for center, half, box_rotation in self.box_tensors:
            # Rigidly transform rays into the box frame; ray distance is unchanged.
            local_start = (start - center) @ box_rotation
            local_direction = direction @ box_rotation
            parallel = local_direction.abs() < 1e-8
            safe_direction = torch.where(parallel, torch.ones_like(local_direction), local_direction)
            a, b = (-half - local_start) / safe_direction, (half - local_start) / safe_direction
            near = torch.where(parallel, -torch.inf, torch.minimum(a, b)).amax(-1)
            far = torch.where(parallel, torch.inf, torch.maximum(a, b)).amin(-1)
            outside = (parallel & ((local_start < -half) | (local_start > half))).any(-1)
            candidate = torch.where(near >= 0, near, far)
            valid = ~outside & (far >= near.clamp_min(0)) & (candidate >= 0)
            distance = torch.minimum(distance, torch.where(valid, candidate, torch.inf))
        hit = (distance >= self.config.range_min) & (distance <= self.config.range_max)
        measured = distance.clamp(max=self.config.range_max)
        if self.config.noise_std:
            measured = (measured + torch.randn_like(measured) * self.config.noise_std).clamp(0, self.config.range_max)
        points = start + direction * measured.unsqueeze(-1)
        return origin, points, hit


class ElevationMap:
    """Per-environment map built exclusively from observed ray endpoints.

    Maps cover 6×3 m in world-aligned coordinates; re-centering discards the old
    map rather than inventing geometry. Reset always clears the affected worlds.
    """
    def __init__(self, device, config):
        self.config = config
        self.shape = (round(6 / config.resolution) + 1, round(3 / config.resolution) + 1)
        self.heights = torch.full((1, *self.shape), -torch.inf, device=device)
        self.filled = self.heights.clone()
        self.center = torch.zeros((1, 2), device=device)
        self.ids = torch.arange(1, device=device)

    def reset(self, ids, positions):
        self.heights[ids] = -torch.inf
        self.filled[ids] = -torch.inf
        self.center[ids] = positions[..., :2]

    @torch.no_grad()
    def integrate(self, ids, points, hit):
        relative = points[..., :2] - self.center[ids, None]
        indices = torch.round(relative / self.config.resolution + relative.new_tensor([(self.shape[0] - 1) / 2, (self.shape[1] - 1) / 2])).long()
        valid = hit & (indices[..., 0] >= 0) & (indices[..., 0] < self.shape[0]) & (indices[..., 1] >= 0) & (indices[..., 1] < self.shape[1])
        flat = (indices[..., 0] * self.shape[1] + indices[..., 1]).clamp(0, self.shape[0] * self.shape[1] - 1)
        scan = torch.full((len(ids), self.shape[0] * self.shape[1]), -torch.inf, device=points.device)
        scan.scatter_reduce_(1, flat, torch.where(valid, points[..., 2], -torch.inf), reduce="amax", include_self=True)
        old = self.heights[ids].flatten(1)
        # Preserve previously observed upper surfaces when a later scan sees the floor below them.
        heights = torch.maximum(old, scan).view(-1, *self.shape)
        self.heights[ids] = heights
        known = torch.isfinite(heights)
        minimum = torch.where(known, heights, torch.inf)
        # A square min filter is separable: two 7-tap passes equal one 49-tap pass.
        vertical = F.max_pool2d(-minimum[:, None], (7, 1), stride=1, padding=(3, 0))
        filled = -F.max_pool2d(vertical, (1, 7), stride=1, padding=(0, 3))[:, 0]
        self.filled[ids] = torch.where(known, heights, filled)

    def scan(self, state):
        ids = self.ids
        xy = scan_world_xy(state, HEIGHT_SCAN_SHAPE)
        relative = xy - self.center[ids, None]
        # Neighborhood fill is cached at the measurement rate, not rebuilt at policy rate.
        indices = torch.round(relative / self.config.resolution + relative.new_tensor([(self.shape[0] - 1) / 2, (self.shape[1] - 1) / 2])).long()
        inside = (indices[..., 0] >= 0) & (indices[..., 0] < self.shape[0]) & (indices[..., 1] >= 0) & (indices[..., 1] < self.shape[1])
        x, y = indices[..., 0].clamp(0, self.shape[0] - 1), indices[..., 1].clamp(0, self.shape[1] - 1)
        values = self.filled[ids[:, None], x, y]
        known = inside & torch.isfinite(values)
        return torch.where(known, values - state[0][..., 2:3], self.config.unknown_height), known


def scan_world_xy(state, shape):
    p, rotation = state[:2]
    x = (torch.arange(shape[0], device=p.device, dtype=p.dtype) - (shape[0] - 1) / 2) * .1
    y = (torch.arange(shape[1], device=p.device, dtype=p.dtype) - (shape[1] - 1) / 2) * .1
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack((gx.flatten(), gy.flatten()), -1)
    return p[..., None, :2] + grid @ yaw_mat(rotation)[..., :2, :2].transpose(-1, -2)


def fill_unknown_scan(scan, known, state, shape=HEIGHT_SCAN_SHAPE, steps=16):
    """Fill unknown scan cells via iterative 3x3 minimum propagation, falling back to z=0."""
    if known.all():
        return scan
    grid = scan.view(-1, 1, *shape)
    mask = known.view(-1, 1, *shape)
    cur = torch.where(mask, grid, torch.inf)
    for _ in range(steps):
        if mask.all():
            break
        propagated = -F.max_pool2d(-cur, 3, stride=1, padding=1)
        cur = torch.where(mask, cur, propagated)
        mask = torch.isfinite(cur)
    fallback = (-state[0][..., 2:3]).view(-1, 1, 1, 1)
    return torch.where(mask, cur, fallback).view_as(scan)


class LidarPerception:
    """Causal range scan and elevation map for one evaluation environment."""

    def __init__(self, robot, kinematics, device, config=LidarConfig()):
        self.sensor = HeadLidar(robot, kinematics, config, device)
        self.map = ElevationMap(device, config)
        self.period = max(1, round(1 / (CONTROL_DT * config.frequency)))
        self.step = 0

    @torch.no_grad()
    def scan(self, state, *, reset=False):
        ids = self.map.ids
        if reset:
            self.step = 0
            self.map.reset(ids, state[0])
        if self.step % self.period == 0:
            moved = (state[0][0, :2] - self.map.center[0]).abs()
            if bool((moved > moved.new_tensor((2.0, 1.0))).any()):
                self.map.reset(ids, state[0])
            _, points, hit = self.sensor.cast(state)
            self.map.integrate(ids, points, hit)
        self.step += 1
        return self.map.scan(state)
