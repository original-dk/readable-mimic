"""Regenerate geometric reference contacts against the configured robot and fixed terrain.

Uses collision geoms only, rejects invalid distance witnesses and large penetrations,
and retains contact segments lasting at least 0.2 seconds. These are kinematic
proximity annotations, not measurements of support force or dynamic feasibility.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from readable_mimic.config import load_config
from readable_mimic.contact_inputs import CONTACT_BODIES
from readable_mimic.robot import get_robot
from readable_mimic.terrain import add_boxes, configure_scene


def surface_distance(point, geom, model, data):
    local = data.geom_xmat[geom].reshape(3, 3).T @ (point - data.geom_xpos[geom])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
        return abs(local[2])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(local) - model.geom_size[geom]
        return abs(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0))
    raise ValueError("Only plane/box terrain is supported")


def label_archive(path, robot, tolerance=.015, min_duration=.2, max_speed=.3):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(arrays["metadata"]))
    if tuple(metadata["joint_names"]) != robot.joint_names:
        raise ValueError("Reference joint order differs from robot")
    spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    spec.worldbody.add_geom(name="contact_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, .1])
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
    for t, pose in enumerate(qpos):
        data.qpos[:7] = pose[:7]
        data.qpos[addresses] = pose[7:]
        mujoco.mj_kinematics(model, data)
        bodies[t] = data.xpos[body_ids]
        best = np.full(9, np.inf)
        for geom, owner in owners.items():
            for ground in terrain:
                segment = np.zeros(6)
                distance = mujoco.mj_geomDistance(model, data, geom, int(ground), .1, segment)
                if not -.005 <= distance <= tolerance:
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
    metadata.update(contact_body_links=list(CONTACT_BODIES), contact_terrain_boxes=robot.terrain_boxes,
                    contact_robot_sha256=hashlib.sha256(Path(robot.mjcf_path).read_text(encoding="utf-8").encode()).hexdigest(),
                    contact_motion_sha256=hashlib.sha256(np.ascontiguousarray(qpos).tobytes()).hexdigest(),
                    label_method="collision geometry proximity with surface witnesses, speed and duration checks; not forces",
                    contact_tolerance_m=tolerance, contact_min_duration_s=min_duration, contact_max_speed_m_s=max_speed)
    arrays.update(contact_flags=flags, contact_positions=points, contact_targets=targets,
                  target_valid=valid, body_positions=bodies, metadata=np.array(json.dumps(metadata)))
    # Leave the reference motion itself unchanged.
    temporary = path.with_suffix(".contacts.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return dict(path=str(path), contact_frames=flags.sum(0).tolist(), rejected_witnesses=witnesses_rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.stairs.json")
    args = parser.parse_args()
    config = load_config(args.config, restore_training_config=False)
    robot = configure_scene(get_robot(config.robot), config)
    from readable_mimic.motion import ReferenceMotion
    for filename in ReferenceMotion.find_files(config.motion_dir, robot):
        print(json.dumps(label_archive(Path(filename), robot)), flush=True)


if __name__ == "__main__":
    main()
