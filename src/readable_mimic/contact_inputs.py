"""ACP Stage-1 reference contacts and state-dependent policy/value inputs.

Contact annotations are geometric supervision, not measured support forces.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from contextlib import nullcontext

from .rotations import yaw_mat, mv3
from .lidar import query_snapshot
from .terrain import height_scan

CONTACT_BODIES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_knee_link", "right_knee_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_elbow_link", "right_elbow_link", "pelvis",
)
COMMAND_DIM = 63 + 27 + 3


def attach_contact_inputs(motion, robot, config, archives=None):
    if getattr(config, "policy_command", "motion") != "contact":
        return
    if not robot.has_terrain:
        raise ValueError("Contact policy requires scene_path terrain")
    scenes = dict(zip(robot.terrain_motion_names, robot.terrain_scenes))
    selected_scenes = []
    targets, valid, flags, bodies = [], [], [], []
    for path, (start, end) in zip(motion.files, motion._clip_bounds):
        with (nullcontext(archives[path]) if archives is not None and path in archives
              else np.load(path, allow_pickle=False)) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("contact_body_links") != list(CONTACT_BODIES):
                raise ValueError(f"Regenerate contact labels with tools/label_contacts.py: {path}")
            saved_boxes = np.asarray(metadata.get("contact_terrain_boxes", []))
            if scenes:
                saved_boxes = saved_boxes.reshape(-1, 10)
            boxes = scenes[Path(path).name] if scenes else robot.terrain_boxes
            selected_scenes.append(boxes)
            expected = np.asarray(boxes).reshape(-1, 10) if scenes else np.asarray(boxes)
            if saved_boxes.shape != expected.shape or not np.allclose(saved_boxes, expected):
                raise ValueError(f"Contact labels do not match current terrain: {path}")
            # Normalize line endings so Windows-generated labels also load on Linux.
            robot_hash = hashlib.sha256(Path(robot.mjcf_path).read_text(encoding="utf-8").encode()).hexdigest()
            if metadata.get("contact_robot_sha256") != robot_hash:
                raise ValueError(f"Contact labels do not match current robot: {path}")
            if metadata.get("contact_motion_sha256") != hashlib.sha256(np.ascontiguousarray(archive["qpos"]).tobytes()).hexdigest():
                raise ValueError(f"Contact labels do not match current motion: {path}")
            indices = np.rint(np.arange(end - start + 1) * .02 * metadata["fps"]).astype(int)
            indices = np.minimum(indices, len(archive["contact_flags"]) - 1)
            targets.append(archive["contact_targets"][indices])
            valid.append(archive["target_valid"][indices])
            flags.append(archive["contact_flags"][indices])
            bodies.append(archive["body_positions"][indices])
    motion.contact_conditioned = True
    motion.terrain_source = config.terrain_source
    motion.height_scan_noise = config.height_scan_noise
    motion.lidar_settings = config.lidar
    motion.terrain_boxes = robot.terrain_boxes
    raster_config = getattr(config, "geometry_heightmap", {})
    if scenes or (motion.terrain_source == "geometry" and raster_config.get("enabled", False)):
        from .terrain import TerrainBank
        motion.terrain_bank = TerrainBank(motion, selected_scenes, raster_config)
    motion.contact_targets = torch.tensor(np.concatenate(targets), device=motion.device, dtype=torch.float32)
    motion.contact_valid = torch.tensor(np.concatenate(valid), device=motion.device, dtype=torch.bool)
    motion.contact_flags = torch.tensor(np.concatenate(flags), device=motion.device, dtype=torch.float32)
    motion.contact_body_positions = torch.tensor(np.concatenate(bodies), device=motion.device, dtype=torch.float32)
    motion.goal_lookahead = round(config.contact_goal_lookahead_s / .02)
    motion.default_joint_pos = torch.tensor(robot.default_joint_pos_list(), device=motion.device)
    motion.ref_foot_contact = motion.contact_flags[:, :2].bool()


def terrain_scan(state, motion, shape=(17, 11), terrain_map=None, terrain_pose=None, return_known=False, frames=None):
    if motion.terrain_source == "geometry":
        bank = getattr(motion, "terrain_bank", None)
        if bank is not None and frames is None:
            raise ValueError("Multi-terrain scan requires reference frames")
        scan = height_scan(state, motion.terrain_boxes, shape) if bank is None else bank.scan(state, frames, shape)
        if not return_known:
            return scan
        known = torch.ones_like(scan, dtype=torch.bool)
    elif motion.terrain_source == "lidar":
        scan, known = query_snapshot(state, terrain_map, terrain_pose, shape)
    else:
        raise ValueError("Unknown terrain source")
    return (scan, known) if return_known else scan


def missing_scan_patch(scan, fraction, probability=1.):
    """Cheap spatially contiguous missing-data augmentation, not a LiDAR simulator."""
    lower, upper = fraction
    if upper == 0 or probability == 0:
        return torch.zeros_like(scan, dtype=torch.bool)
    area = torch.empty_like(scan[..., :1]).uniform_(lower, upper) * 63
    aspect = torch.empty_like(area).uniform_(.5, 2.)
    width = (area * aspect).sqrt().clamp(max=9.)
    height = (area / width.clamp_min(1e-6)).clamp(max=7.)
    width = (area / height.clamp_min(1e-6)).clamp(max=9.)
    cx = (torch.rand_like(area) - .5) * (9 - width)
    cy = (torch.rand_like(area) - .5) * (7 - height)
    x = (torch.arange(9, device=scan.device, dtype=scan.dtype) - 4).repeat_interleave(7)
    y = (torch.arange(7, device=scan.device, dtype=scan.dtype) - 3).repeat(9)
    enabled = torch.rand_like(area) < probability
    return enabled & ((x - cx).abs() < width / 2) & ((y - cy).abs() < height / 2)


def contact_command(state, frames, motion, terrain_map=None, terrain_pose=None, noisy=False, height_bias=None):
    p, rotation = state[:2]
    world_to_yaw = yaw_mat(rotation).transpose(-1, -2)
    targets = mv3(world_to_yaw.unsqueeze(-3), motion.contact_targets[frames] - p.unsqueeze(-2))
    visible = motion.contact_valid[frames] & (targets[..., 0].abs() <= .8) & (targets[..., 1].abs() <= .5)
    targets = torch.where(visible.unsqueeze(-1), targets, 0.)
    goal_frames = torch.minimum(frames + motion.goal_lookahead, motion.end_frame(frames))
    delta = mv3(world_to_yaw, motion.base_pos_w[goal_frames] - p)[..., :2]
    direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(.3)
    relative = world_to_yaw @ yaw_mat(motion.base_rotation(goal_frames))
    heading = torch.atan2(relative[..., 1, 0], relative[..., 0, 0]).unsqueeze(-1)
    scan, known = terrain_scan(state, motion, (9, 7), terrain_map, terrain_pose, return_known=True, frames=frames)
    if noisy:
        # Actor observation randomization only; critic/WM retain clean terrain inputs.
        amount = motion.height_scan_noise["uniform"]
        scan = scan + (2 * torch.rand_like(scan) - 1) * amount
        if height_bias is not None:
            scan = scan + height_bias
        missing = missing_scan_patch(scan, motion.height_scan_noise.get("unknown_fraction", (0., 0.)),
                                     motion.height_scan_noise.get("unknown_probability", 1.))
        # Real and simulated missing cells use exactly the same finite sentinel.
        scan = torch.where(known & ~missing, scan, -4.)
    return torch.cat((scan, targets.flatten(-2), direction, heading), -1)


def contact_critic_input(state, frames, xi, task, previous_target, last_action, terrain_map=None, terrain_pose=None):
    from .data_transforms import compute_observation
    m = task.motion
    if last_action is None:
        raise ValueError("Contact critic requires the actual previous action")
    # Critic has noise-free actual joint positions, without sensor offsets.
    observation = compute_observation(state, last_action, torch.zeros_like(xi), frames, m, m.default_joint_pos)
    ref = m.ref_state(frames)
    ref_world_to_base = ref[1].transpose(-1, -2)
    ref_kinematics = torch.cat((mv3(ref_world_to_base, ref[2]), mv3(ref_world_to_base, ref[3]), ref[4], ref[5]), -1)
    body_pos = m.contact_body_positions[frames]
    ref_body = mv3(yaw_mat(ref[1]).transpose(-1, -2).unsqueeze(-3), body_pos - ref[0].unsqueeze(-2))
    features = [observation, mv3(state[1].transpose(-1, -2), state[2]),
                terrain_scan(state, m, terrain_map=terrain_map, terrain_pose=terrain_pose, frames=frames), ref_kinematics, ref_body.flatten(-2), m.contact_flags[frames], xi]
    if previous_target is not None:
        features.append(previous_target - state[4])
    return torch.cat(features, -1)
