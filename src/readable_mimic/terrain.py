"""Fixed scene geometry shared by physics, rendering and privileged dynamics inputs."""

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch


def load_box_variant(path, variant):
    """PHP box arrays store (box, complete-scene variant, xyz+wxyz+full size)."""
    path = str(Path(path).resolve())
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        path = "\\\\?\\" + path
    boxes = np.load(path, allow_pickle=False)
    if variant < 0:
        raise ValueError("terrain variant must be nonnegative")
    if boxes.size == 0:
        variants = boxes.shape[1] if boxes.ndim == 3 else 1
        if variant >= variants:
            raise ValueError(f"Invalid terrain variant {variant} for {boxes.shape}")
        return np.empty((0, 10))
    if boxes.ndim != 3 or boxes.shape[-1] != 10 or variant >= boxes.shape[1]:
        raise ValueError(
            f"Expected terrain (boxes, variants, 10); invalid variant {variant} for {boxes.shape}"
        )
    boxes = boxes[:, variant].copy()
    norms = np.linalg.norm(boxes[:, 3:7], axis=-1, keepdims=True)
    if not np.isfinite(boxes).all() or (boxes[:, 7:] <= 0).any() or (norms < 1e-8).any():
        raise ValueError("Invalid terrain position, quaternion or full box dimensions")
    boxes[:, 3:7] /= norms
    return boxes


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
    manifest = getattr(config, "terrain_manifest", None)
    if manifest:
        if getattr(config, "scene_path", None):
            raise ValueError("Choose terrain_manifest or scene_path, not both")
        entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["motions"]
        names = tuple(entry["file"] for entry in entries)
        if len(names) != len(set(names)) or names != tuple(sorted(names)):
            raise ValueError("Terrain manifest motion names must be unique and sorted")
        scenes = tuple(tuple(tuple(box) for box in entry["boxes"]) for entry in entries)
        if not scenes:
            raise ValueError("Empty terrain manifest")
        return replace(
            robot,
            terrain_scenes=scenes,
            terrain_motion_names=names,
            motion_glob="*.npz",
            load_motion=partial(load_npz_motion, joint_names=robot.joint_names),
        )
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
    return replace(
        robot,
        terrain_boxes=tuple(boxes),
        motion_glob="*.npz",
        load_motion=partial(load_npz_motion, joint_names=robot.joint_names),
    )


def add_boxes(spec, boxes):
    for i, box in enumerate(boxes):
        if len(box) == 10:
            pos, quat, size = box[:3], box[3:7], [x / 2 for x in box[7:]]
        else:
            pos, quat, size = box[:3], [1, 0, 0, 0], box[3:]
        spec.worldbody.add_geom(
            name=f"stair_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            quat=quat,
            size=size,
            friction=[1.0, 0.005, 0.0001],
        )


def boxes_spec(boxes):
    spec = mujoco.MjSpec()
    add_boxes(spec, boxes)
    return spec


def add_genesis_boxes(scene, boxes):
    import genesis as gs

    return [
        scene.add_entity(
            gs.morphs.Box(
                pos=box[:3],
                quat=box[3:7] if len(box) == 10 else (1, 0, 0, 0),
                size=box[7:] if len(box) == 10 else tuple(2 * x for x in box[3:]),
                fixed=True,
            )
        )
        for box in boxes
    ]


def height_at(xy, boxes):
    height = torch.zeros_like(xy[..., 0])
    if isinstance(boxes, torch.Tensor):
        for i in range(boxes.shape[-2]):
            box = boxes[..., i, :]
            dx = xy[..., 0] - box[..., 0, None]
            dy = xy[..., 1] - box[..., 1, None]
            c = 1 - 2 * box[..., 6, None].square()
            s = 2 * box[..., 3, None] * box[..., 6, None]
            inside = (
                ((c * dx + s * dy).abs() <= box[..., 7, None] / 2)
                & ((-s * dx + c * dy).abs() <= box[..., 8, None] / 2)
                & (box[..., 9, None] > 0)
            )
            height = torch.maximum(
                height, torch.where(inside, box[..., 2, None] + box[..., 9, None] / 2, 0.0)
            )
        return height
    if boxes and len(boxes[0]) == 10:
        return height_at(xy, torch.tensor(boxes, device=xy.device, dtype=xy.dtype))
    for x, y, z, sx, sy, sz in boxes:
        inside = ((xy[..., 0] - x).abs() <= sx) & ((xy[..., 1] - y).abs() <= sy)
        height = torch.maximum(height, torch.where(inside, z + sz, 0.0))
    return height


def height_scan(state, boxes, shape=(17, 11)):
    """Base-relative elevations on a 10 cm grid aligned with the current base yaw."""
    from .rotations import yaw_mat

    p, rotation = state[:2]
    nx, ny = shape
    x = (torch.arange(nx, device=p.device, dtype=p.dtype) - (nx - 1) / 2) * 0.1
    y = (torch.arange(ny, device=p.device, dtype=p.dtype) - (ny - 1) / 2) * 0.1
    gx, gy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack((gx.flatten(), gy.flatten(), torch.zeros_like(gx).flatten()), -1)
    world = p.unsqueeze(-2) + grid @ yaw_mat(rotation).transpose(-1, -2)
    return height_at(world[..., :2], boxes) - p[..., 2:3]


def mirror_boxes(boxes):
    """Reflect yaw-only terrain across world y=0 along with mirrored WM states."""
    signs = boxes.new_tensor([1, -1, 1, 1, 1, 1, -1, 1, 1, 1])
    return boxes * signs


class TerrainBank:
    """Each reference clip uniquely identifies its fixed terrain, including replay samples."""

    def __init__(self, motion, scenes, raster_config=None):
        from .heightmap import StaticHeightMaps

        self.clip_end = motion.clip_end
        width = max(1, max(map(len, scenes)))
        self.boxes = torch.zeros(len(scenes), width, 10, device=motion.device)
        for i, scene in enumerate(scenes):
            if scene:
                self.boxes[i, : len(scene)] = torch.tensor(StaticHeightMaps.canonical_boxes(scene), device=motion.device)
        self.raster = None
        if raster_config and raster_config.get("enabled", False):
            self.raster = StaticHeightMaps(scenes, motion.device, raster_config.get("resolution", .01),
                                           raster_config.get("max_cells", 64_000_000))

    def for_frames(self, frames):
        return self.boxes[torch.searchsorted(self.clip_end, frames.contiguous())]

    def context_for_frames(self, frames):
        return (torch.searchsorted(self.clip_end, frames.contiguous()) if self.raster is not None
                else self.for_frames(frames))

    def mirror_context(self, context):
        return -context - 1 if self.raster is not None else mirror_boxes(context)

    def scan(self, state, frames, shape=(17, 11)):
        if self.raster is not None:
            return self.raster.scan(state, self.context_for_frames(frames), shape)
        return height_scan(state, self.for_frames(frames), shape)

    def height_at(self, xy, frames):
        if self.raster is not None:
            return self.raster.height_at(xy, self.context_for_frames(frames))
        return height_at(xy, self.for_frames(frames))


def sample_clip_bins(motion, clips, bins=None):
    """Draw uniform bins within each assigned clip without an env-by-bin weight matrix."""
    bins = torch.arange(motion.num_bins, device=clips.device) if bins is None else bins
    owners = motion.bin_clip[bins]
    first = torch.searchsorted(owners, clips.contiguous())
    stop = torch.searchsorted(owners, clips.contiguous(), right=True)
    valid = stop > first
    positions = first + (torch.rand_like(clips, dtype=torch.float32) * (stop - first).clamp_min(1)).long()
    return bins[positions.clamp_max(len(bins) - 1)], valid


def attach_contact_labels(motion):
    labels = []
    for path, (start, end) in zip(motion.files, motion._clip_bounds):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            names = metadata["body_names"]
            feet = [names.index("left_foot"), names.index("right_foot")]
            flags = archive["contact_flags"][:, feet]
            indices = np.rint(np.arange(end - start + 1) * 0.02 * metadata["fps"]).astype(int)
            labels.append(flags[np.minimum(indices, len(flags) - 1)])
    motion.ref_foot_contact = torch.as_tensor(np.concatenate(labels), device=motion.device)


def terrain_entity_config(boxes):
    from mjlab.entity import EntityCfg

    return EntityCfg(spec_fn=partial(boxes_spec, boxes))
