"""Ground-supported reset starts on the training reference frame grid."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from .self_collision_starts import LegalStartSelector


def foot_heights(model, qpos, foot_body_names):
    """Height of the lowest actual collision sole, not the ankle origin."""
    data = mujoco.MjData(model)
    foot_ids = {model.body(name).id for name in foot_body_names}
    geom_indices = [
        index
        for index in range(model.ngeom)
        if model.geom_bodyid[index] in foot_ids
        and (model.geom_contype[index] or model.geom_conaffinity[index])
    ]
    if not geom_indices:
        raise ValueError("No collision geoms on the G1 feet")
    geom_indices = np.asarray(geom_indices)
    geom_types = model.geom_type[geom_indices]
    sphere_mask = geom_types == mujoco.mjtGeom.mjGEOM_SPHERE
    if not np.all(sphere_mask | (geom_types == mujoco.mjtGeom.mjGEOM_BOX)):
        raise ValueError("Expected sphere or box collision geoms on the G1 feet")
    sizes = model.geom_size[geom_indices]
    heights = []
    for frame in qpos:
        data.qpos[:] = frame
        mujoco.mj_kinematics(model, data)
        rotations = data.geom_xmat[geom_indices].reshape(-1, 3, 3)
        box_radius = np.einsum("ij,ij->i", np.abs(rotations[:, 2]), sizes)
        vertical_radius = np.where(sphere_mask, sizes[:, 0], box_radius)
        heights.append(np.min(data.geom_xpos[geom_indices, 2] - vertical_radius))
    return np.asarray(heights)


def check_start_coverage(heights, clearance, gap_limit):
    # The clip endpoint cannot be a start because the next step needs a reference frame.
    eligible = heights[:-1] <= clearance
    legal = np.flatnonzero(eligible)
    edges = np.flatnonzero(np.diff(np.r_[False, ~eligible, False]))
    excluded = []
    for start, stop in zip(edges[::2], edges[1::2]):
        before = int(start - 1) if start else None
        after = int(stop) if stop < len(eligible) else None
        # Between two legal starts, count their frame-index distance.
        gap = int(after - before if before is not None and after is not None else stop - start)
        excluded.append(dict(
            start_frame=int(start), end_frame=int(stop - 1),
            previous_legal_start=before, next_legal_start=after,
            gap_frames=gap, exceeds_limit=gap > gap_limit,
        ))
    return dict(
        frame_count=len(heights),
        legal_start_count=len(legal),
        excluded_start_count=int((~eligible).sum()),
        excluded_frame_fraction=float((~eligible).sum() / len(heights)),
        last_frame_excluded=len(heights) - 1,
        status="passed" if len(legal) and not any(r["exceeds_limit"] for r in excluded) else "rejected",
        reason="no_legal_start" if not len(legal) else (
            "start_gap_too_long" if any(r["exceeds_limit"] for r in excluded) else None
        ),
        excluded_ranges=excluded,
    )


def clip_foot_heights(motion, start, stop, model, joint_indices, foot_bodies):
    qpos = np.zeros((stop - start, model.nq))
    qpos[:, :3] = motion.base_pos_w[start:stop].cpu().numpy()
    state = motion.compact_state[start:stop].cpu().float().numpy()
    qpos[:, 3:7] = state[:, :4]
    qpos[:, joint_indices] = state[:, 10 : 10 + motion.num_joints]
    return foot_heights(model, qpos, foot_bodies)


def restrict_flat_starts(motion, robot, config, tail):
    """Intersect the existing reset mask with the original flat-foot rule for CSV clips."""
    flat_clips = [index for index, path in enumerate(motion.files) if Path(path).suffix == ".csv"]
    if not flat_clips:
        return
    clearance = config.reset_foot_clearance_cm / 100
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("reset_foot_clearance_cm must be finite and nonnegative")

    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    joint_indices = [model.joint(name).qposadr[0] for name in robot.joint_names]
    selector = getattr(motion, "_start_selector", None)
    mask = (selector.mask.clone() if selector is not None
            else torch.ones(motion.num_frames, device=motion.device, dtype=torch.bool))
    gap_limit = config.max_episode_steps * 0.8
    rejected = {}
    for index in flat_clips:
        start, end = motion._clip_bounds[index]
        heights = clip_foot_heights(motion, start, end + 1, model, joint_indices, config.reset_foot_bodies)
        coverage = check_start_coverage(heights, clearance, gap_limit)
        if coverage["status"] == "rejected":
            rejected[index] = coverage["reason"]
            mask[start:end + 1] = False
        else:
            mask[start:end + 1] &= torch.as_tensor(heights <= clearance, device=motion.device)
    if selector is None:
        for start, end in motion._clip_bounds:
            mask[max(start, end + 1 - tail):end + 1] = False
    motion._start_selector = LegalStartSelector(motion, mask, excluded_clips=tuple(rejected))
    if rejected:
        print("Excluded flat motion from reset sampling: " + " | ".join(
            f"{motion.names[index]}: {reason}" for index, reason in rejected.items()
        ), flush=True)
