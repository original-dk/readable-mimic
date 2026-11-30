"""Regenerate geometric reference contacts against the configured robot and fixed terrain.

Uses collision geoms only, rejects invalid distance witnesses and large penetrations,
and retains contact segments lasting at least 0.2 seconds. These are kinematic
proximity annotations, not measurements of support force or dynamic feasibility.
"""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from readable_mimic.contact_inputs import CONTACT_BODIES
from readable_mimic.terrain import add_boxes


def surface_distance(point, geom, model, data):
    local = data.geom_xmat[geom].reshape(3, 3).T @ (point - data.geom_xpos[geom])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
        return abs(local[2])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(local) - model.geom_size[geom]
        return abs(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0))
    raise ValueError("Only plane/box terrain is supported")


def label_arrays(arrays, robot, tolerance=0.015, min_duration=0.2, max_speed=0.3):
    """Return new annotations without modifying the source mapping or its trajectory."""
    arrays = dict(arrays)
    metadata = json.loads(str(arrays["metadata"]))
    if tuple(metadata["joint_names"]) != robot.joint_names:
        raise ValueError("Reference joint order differs from robot")
    spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    spec.worldbody.add_geom(name="contact_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1])
    add_boxes(spec, robot.terrain_boxes)
    model = spec.compile()
    data = mujoco.MjData(model)
    body_ids = [model.body(name).id for name in CONTACT_BODIES]
    owners = {}
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        while body:
            if body in body_ids:
                owners[geom] = body_ids.index(body)
                break
            body = int(model.body_parentid[body])
    terrain = np.flatnonzero(model.geom_bodyid == 0)
    qpos = arrays["qpos"]
    fps = float(metadata["fps"])
    addresses = [model.joint(name).qposadr[0] for name in robot.joint_names]
    flags = np.zeros((len(qpos), 9), dtype=bool)
    points = np.zeros((len(qpos), 9, 3))
    bodies = np.zeros_like(points)
    witnesses_rejected = 0
    penetration_max = 0.0
    penetrating_frames = 0
    for t, pose in enumerate(qpos):
        data.qpos[:7] = pose[:7]
        data.qpos[addresses] = pose[7:]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        frame_depth = max(
            (
                max(0.0, -float(c.dist))
                for c in data.contact
                if (model.geom_bodyid[c.geom1] == 0) != (model.geom_bodyid[c.geom2] == 0)
            ),
            default=0.0,
        )
        penetration_max = max(penetration_max, frame_depth)
        penetrating_frames += frame_depth > 0.005
        bodies[t] = data.xpos[body_ids]
        best = np.full(9, np.inf)
        for geom, owner in owners.items():
            for ground in terrain:
                segment = np.zeros(6)
                distance = mujoco.mj_geomDistance(model, data, geom, int(ground), 0.1, segment)
                if not -0.005 <= distance <= tolerance:
                    continue
                point = segment[3:]
                # Unsupported distance pairs can return unusable witness segments.
                if not np.isfinite(segment).all() or surface_distance(point, ground, model, data) > 1e-4:
                    witnesses_rejected += 1
                    continue
                if abs(np.linalg.norm(segment[:3] - point) - abs(distance)) > 1e-4:
                    witnesses_rejected += 1
                    continue
                if abs(distance) < best[owner]:
                    best[owner] = abs(distance)
                    flags[t, owner] = True
                    points[t, owner] = point
    speed = np.linalg.norm(np.gradient(bodies, 1 / fps, axis=0), axis=-1)
    flags &= speed <= max_speed
    targets = np.zeros_like(points)
    valid = np.zeros_like(flags)
    min_frames = int(np.ceil(min_duration * fps))
    for body in range(9):
        edges = np.flatnonzero(np.diff(np.r_[False, flags[:, body], False]))
        segments = []
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start < min_frames:
                flags[start:stop, body] = False
            else:
                segments.append((start, stop))
        # Earliest active or upcoming segment, represented by its onset contact point.
        for t in range(len(qpos)):
            for start, stop in segments:
                if stop > t and start - t <= round(1.5 * fps):
                    targets[t, body] = points[start, body]
                    valid[t, body] = True
                    break
    points[~flags] = 0
    # These old diagnostics were measured against the source scene, not this scene.
    arrays.pop("min_geometry_distance", None)
    metadata.pop("max_penetration_m", None)
    metadata.update(
        contact_body_links=list(CONTACT_BODIES),
        contact_terrain_boxes=robot.terrain_boxes,
        contact_robot_sha256=hashlib.sha256(
            Path(robot.mjcf_path).read_text(encoding="utf-8").encode()
        ).hexdigest(),
        contact_motion_sha256=hashlib.sha256(np.ascontiguousarray(qpos).tobytes()).hexdigest(),
        label_method="collision geometry proximity with surface witnesses, speed and duration checks; not forces",
        contact_tolerance_m=tolerance,
        contact_min_duration_s=min_duration,
        contact_max_speed_m_s=max_speed,
    )
    arrays.update(
        contact_flags=flags,
        contact_positions=points,
        contact_targets=targets,
        target_valid=valid,
        body_positions=bodies,
        metadata=np.array(json.dumps(metadata)),
    )
    return arrays, {
        "contact_frames": flags.sum(0).tolist(),
        "rejected_witnesses": witnesses_rejected,
        "ref_penetration_max_m": penetration_max,
        "ref_penetrating_frames_5mm": penetrating_frames,
        "ref_geometry_clear_5mm": penetration_max <= 0.005,
    }


def label_archive(path, robot, tolerance=0.015, min_duration=0.2, max_speed=0.3):
    with np.load(path, allow_pickle=False) as archive:
        original = {key: archive[key] for key in archive.files}
    arrays, diagnostics = label_arrays(original, robot, tolerance, min_duration, max_speed)
    # Leave the reference motion itself unchanged.
    temporary = path.with_suffix(".contacts.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return dict(path=str(path), **diagnostics)
