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

from .rotations import yaw_mat, mv3, mm3, axis_angle_to_mat, quat_to_mat

SCAN_SHAPE = (17, 11)
MAP_SIZE = 17 * 11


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
    batch_size: int = 128

    def __post_init__(self):
        if self.rays < 1 or not 0 <= self.range_min < self.range_max:
            raise ValueError("Invalid LiDAR ray count or range")
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError("LiDAR batch_size must be a positive integer")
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
    def __init__(self, num_envs, device, config, grid_filter=None):
        self.config = config
        # A trained elevation/uncertainty filter can replace this baseline raster here.
        self.grid_filter = grid_filter
        self.shape = (round(6 / config.resolution) + 1, round(3 / config.resolution) + 1)
        self.heights = torch.full((num_envs, *self.shape), -torch.inf, device=device)
        self.filled = self.heights.clone()
        self.center = torch.zeros(num_envs, 2, device=device)
        self.ids = torch.arange(num_envs, device=device)

    def reset(self, ids, positions):
        self.heights[ids] = -torch.inf
        self.filled[ids] = -torch.inf
        self.center[ids] = positions[..., :2]

    @torch.no_grad()
    def integrate(self, ids, origin, points, hit):
        relative = points[..., :2] - self.center[ids, None]
        indices = torch.round(relative / self.config.resolution + relative.new_tensor([(self.shape[0] - 1) / 2, (self.shape[1] - 1) / 2])).long()
        valid = hit & (indices[..., 0] >= 0) & (indices[..., 0] < self.shape[0]) & (indices[..., 1] >= 0) & (indices[..., 1] < self.shape[1])
        flat = (indices[..., 0] * self.shape[1] + indices[..., 1]).clamp(0, self.shape[0] * self.shape[1] - 1)
        scan = torch.full((len(ids), self.shape[0] * self.shape[1]), -torch.inf, device=points.device)
        scan.scatter_reduce_(1, flat, torch.where(valid, points[..., 2], -torch.inf), reduce="amax", include_self=True)
        if self.grid_filter is not None:
            scan = self.grid_filter(scan.view(-1, *self.shape), origin).flatten(1)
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

    def snapshot(self, state, ids=None):
        if ids is None:
            ids = self.ids
        xy = scan_world_xy(state, SCAN_SHAPE)
        relative = xy - self.center[ids, None]
        # Neighborhood fill is cached at the measurement rate, not rebuilt at policy rate.
        indices = torch.round(relative / self.config.resolution + relative.new_tensor([(self.shape[0] - 1) / 2, (self.shape[1] - 1) / 2])).long()
        inside = (indices[..., 0] >= 0) & (indices[..., 0] < self.shape[0]) & (indices[..., 1] >= 0) & (indices[..., 1] < self.shape[1])
        x, y = indices[..., 0].clamp(0, self.shape[0] - 1), indices[..., 1].clamp(0, self.shape[1] - 1)
        values = self.filled[ids[:, None], x, y]
        known = inside & torch.isfinite(values)
        # NaN encodes unknown cells so replay needs no second mask plane.
        values = torch.where(known, values, torch.nan)
        rotation = yaw_mat(state[1])
        pose = torch.cat((state[0], rotation[..., :2, 0]), -1)
        return values, pose


def scan_world_xy(state, shape):
    p, rotation = state[:2]
    x = (torch.arange(shape[0], device=p.device, dtype=p.dtype) - (shape[0] - 1) / 2) * .1
    y = (torch.arange(shape[1], device=p.device, dtype=p.dtype) - (shape[1] - 1) / 2) * .1
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack((gx.flatten(), gy.flatten()), -1)
    return p[..., None, :2] + grid @ yaw_mat(rotation)[..., :2, :2].transpose(-1, -2)


def query_snapshot(state, terrain_map, terrain_pose, shape=(17, 11), unknown_height=-4.):
    """Query a replay snapshot at a predicted pose; unknown remains explicitly invalid.

    Nearest-cell lookup preserves observed discontinuities. Gradients flow through
    relative sensor height, but not across cell boundaries.
    """
    if terrain_map is None or terrain_pose is None:
        raise ValueError("LiDAR terrain context required; ground-truth terrain fallback is disabled")
    xy = scan_world_xy(state, shape) - terrain_pose[..., None, :2]
    c, s = terrain_pose[..., 3:4], terrain_pose[..., 4:5]
    local = torch.stack((xy[..., 0] * c + xy[..., 1] * s, -xy[..., 0] * s + xy[..., 1] * c), -1)
    index = torch.round(local / .1 + local.new_tensor([8., 5.])).long()
    inside = (index[..., 0] >= 0) & (index[..., 0] < 17) & (index[..., 1] >= 0) & (index[..., 1] < 11)
    flat = index[..., 0].clamp(0, 16) * 11 + index[..., 1].clamp(0, 10)
    values = torch.gather(terrain_map.float(), -1, flat)
    known = inside & torch.isfinite(values)
    heights = torch.nan_to_num(values, nan=0.) - state[0][..., 2:3]
    return torch.where(known, heights, unknown_height), known


class LidarPerception:
    def __init__(self, robot, kinematics, num_envs, device, settings, grid_filter=None):
        self.config = LidarConfig(**settings)
        self.sensor = HeadLidar(robot, kinematics, self.config, device)
        self.map = ElevationMap(num_envs, device, self.config, grid_filter=grid_filter)
        self.period = max(1, round(50 / self.config.frequency))
        self.steps = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.latest_cloud = None

    @torch.no_grad()
    def update(self, state, reset_ids=None, snapshot_ids=None):
        if reset_ids is not None:
            self.map.reset(reset_ids, state[0][reset_ids])
            self.steps[reset_ids] = 0
            ids = reset_ids
        else:
            self.steps += 1
            ids = (self.steps % self.period == 0).nonzero().flatten()
        if len(ids):
            moved = (state[0][ids, :2] - self.map.center[ids]).abs()
            recenter_ids = ids[((moved[..., 0] > 2.) | (moved[..., 1] > 1.)).nonzero().flatten()]
            self.map.reset(recenter_ids, state[0][recenter_ids])
            origin, rotation = self.sensor.pose(tuple(part[ids] for part in state))
        for offset in range(0, len(ids), self.config.batch_size):
            chunk = ids[offset:offset + self.config.batch_size]
            origin_chunk, points, hit = self.sensor.cast_pose(origin[offset:offset + len(chunk)], rotation[offset:offset + len(chunk)])
            self.map.integrate(chunk, origin_chunk, points, hit)
            self.latest_cloud = (origin_chunk, points, hit)
        if snapshot_ids is not None:
            return self.map.snapshot(tuple(part[snapshot_ids] for part in state), snapshot_ids)
        return self.map.snapshot(state)
