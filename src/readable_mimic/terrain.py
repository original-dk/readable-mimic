"""Fixed scene geometry shared by physics, rendering and privileged dynamics inputs."""
from dataclasses import replace
from functools import partial
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch


def load_npz_motion(path, joint_names=None):
    with np.load(path, allow_pickle=False) as archive:
        qpos = archive["qpos"]
        metadata = json.loads(str(archive["metadata"]))
    if joint_names is not None and tuple(metadata["joint_names"]) != tuple(joint_names):
        raise ValueError("Processed motion joint order does not match the robot")
    if qpos.ndim != 2 or qpos.shape[1] != 36:
        raise ValueError("Expected processed G1 NPZ with 36 qpos columns")
    return qpos[:, :3], qpos[:, 3:7], qpos[:, 7:], float(metadata["fps"])


def configure_scene(robot, config):
    scene = getattr(config, "scene_path", None)
    if scene is None:
        return robot
    world = ET.parse(scene).getroot().find("worldbody")
    boxes = []
    for geom in world.findall("geom"):
        if geom.get("type") != "box":
            continue
        if geom.get("quat") or geom.get("euler"):
            raise ValueError("Fixed scene boxes must be axis-aligned")
        pos = tuple(float(x) for x in geom.get("pos", "0 0 0").split())
        size = tuple(float(x) for x in geom.get("size", "").split())
        if len(pos) != 3 or len(size) != 3 or min(size) <= 0:
            raise ValueError("Invalid scene box")
        boxes.append(pos + size)
    if not boxes:
        raise ValueError("scene_path must contain worldbody box terrain")
    return replace(robot, terrain_boxes=tuple(boxes), motion_glob="*.npz", load_motion=partial(load_npz_motion, joint_names=robot.joint_names))


def add_boxes(spec, boxes):
    for i, (x, y, z, sx, sy, sz) in enumerate(boxes):
        spec.worldbody.add_geom(
            name=f"stair_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, z], size=[sx, sy, sz], friction=[1., .005, .0001],
        )


def boxes_spec(boxes):
    spec = mujoco.MjSpec()
    add_boxes(spec, boxes)
    return spec


def add_genesis_boxes(scene, boxes):
    import genesis as gs
    return [
        scene.add_entity(gs.morphs.Box(pos=box[:3], size=tuple(2 * x for x in box[3:]), fixed=True))
        for box in boxes
    ]


def height_at(xy, boxes):
    height = torch.zeros_like(xy[..., 0])
    for x, y, z, sx, sy, sz in boxes:
        inside = ((xy[..., 0] - x).abs() <= sx) & ((xy[..., 1] - y).abs() <= sy)
        height = torch.maximum(height, torch.where(inside, z + sz, 0.0))
    return height


def height_scan(state, boxes, shape=(17, 11)):
    """Base-relative elevations on a 10 cm grid aligned with the current base yaw."""
    from .rotations import yaw_mat
    p, rotation = state[:2]
    nx, ny = shape
    x = (torch.arange(nx, device=p.device, dtype=p.dtype) - (nx - 1) / 2) * .1
    y = (torch.arange(ny, device=p.device, dtype=p.dtype) - (ny - 1) / 2) * .1
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack((gx.flatten(), gy.flatten(), torch.zeros_like(gx).flatten()), -1)
    world = p.unsqueeze(-2) + grid @ yaw_mat(rotation).transpose(-1, -2)
    return height_at(world[..., :2], boxes) - p[..., 2:3]


def attach_contact_labels(motion):
    labels = []
    for path, (start, end) in zip(motion.files, motion._clip_bounds):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            names = metadata["body_names"]
            feet = [names.index("left_foot"), names.index("right_foot")]
            flags = archive["contact_flags"][:, feet]
            indices = np.rint(np.arange(end - start + 1) * .02 * metadata["fps"]).astype(int)
            labels.append(flags[np.minimum(indices, len(flags) - 1)])
    motion.ref_foot_contact = torch.as_tensor(np.concatenate(labels), device=motion.device)


def terrain_entity_config(boxes):
    from mjlab.entity import EntityCfg
    return EntityCfg(spec_fn=partial(boxes_spec, boxes))
