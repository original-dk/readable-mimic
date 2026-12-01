"""Fixed scene geometry shared by physics, rendering and privileged dynamics inputs."""

import json
import os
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


def load_terrain_library_clip(path, *, csv_loader, joint_names):
    if Path(path).suffix == ".csv":
        return csv_loader(path)
    return load_npz_motion(path, joint_names)


def configure_scene(robot, config):
    manifest = getattr(config, "terrain_manifest", None)
    if manifest:
        entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["motions"]
        names = tuple(entry["file"] for entry in entries)
        if len(names) != len(set(names)) or names != tuple(sorted(names)):
            raise ValueError("Terrain manifest motion names must be unique and sorted")
        scenes = tuple(tuple(tuple(box) for box in entry["boxes"]) for entry in entries)
        if not scenes:
            raise ValueError("Empty terrain manifest")
        return replace(robot, terrain_scenes=scenes, terrain_motion_names=names)
    return robot


def terrain_motion_source(motion_dir, robot, manifest):
    """Pair manifest NPZ clips with maps before joining the ordinary motion library."""
    from .motion import ReferenceMotion

    directory = Path(manifest).parent / "motions"
    terrain_files = []
    for name in robot.terrain_motion_names:
        if Path(name).name != name or Path(name).suffix != ".npz":
            raise ValueError(f"Invalid motion filename in terrain manifest: {name}")
        path = str((directory / name).resolve())
        if os.name == "nt" and not path.startswith("\\\\?\\"):
            path = "\\\\?\\" + path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing motion archive from terrain manifest: {path}")
        terrain_files.append(path)
    flat_files = ReferenceMotion.find_files(motion_dir, robot) if motion_dir else []
    files = terrain_files + flat_files
    names = tuple(Path(path).name for path in files)
    if len({Path(name).stem for name in names}) != len(names):
        raise ValueError("Terrain and flat motion names must be unique")
    robot = replace(robot, terrain_motion_names=names,
                    terrain_scenes=robot.terrain_scenes + ((),) * len(flat_files))
    loader = partial(load_terrain_library_clip, csv_loader=robot.load_motion, joint_names=robot.joint_names)
    return files, loader, robot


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


def add_genesis_boxes(scene, boxes, *, visualization=True):
    import genesis as gs

    return [
        scene.add_entity(
            gs.morphs.Box(
                pos=box[:3],
                quat=box[3:7] if len(box) == 10 else (1, 0, 0, 0),
                size=box[7:] if len(box) == 10 else tuple(2 * x for x in box[3:]),
                fixed=True,
                batch_fixed_verts=False,
                visualization=visualization,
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

    def __init__(self, motion, scenes):
        self.clip_end = motion.clip_end
        scenes, clip_scenes = group_terrain_scenes(scenes)
        self.clip_scene_ids = torch.tensor(clip_scenes, device=motion.device, dtype=torch.long)
        width = max(1, max(map(len, scenes)))
        self.boxes = torch.zeros(len(scenes), width, 10, device=motion.device)
        for i, scene in enumerate(scenes):
            if scene:
                boxes = torch.tensor(scene, device=motion.device)
                if boxes.shape[-1] == 6:
                    self.boxes[i, : len(scene), :3] = boxes[:, :3]
                    self.boxes[i, : len(scene), 3] = 1
                    self.boxes[i, : len(scene), 7:] = boxes[:, 3:] * 2
                else:
                    self.boxes[i, : len(scene)] = boxes

    def for_frames(self, frames):
        clips = torch.searchsorted(self.clip_end, frames.contiguous())
        return self.boxes[self.clip_scene_ids[clips]]


def group_terrain_scenes(scenes):
    """Map each clip to its physical geometry, sharing one scene for empty maps."""
    unique = {}
    clip_scenes = []
    for boxes in scenes:
        clip_scenes.append(unique.setdefault(tuple(map(tuple, boxes)), len(unique)))
    return tuple(unique), clip_scenes


class TerrainAtlas:
    """Pack static maps into a shared scene while keeping reference states map-local."""

    def __init__(self, motion, scenes):
        if len(scenes) != len(motion.clip_len):
            raise ValueError("Terrain atlas requires one map entry per motion clip")
        scenes, clip_scenes = group_terrain_scenes(scenes)
        self.clip_scenes = torch.tensor(clip_scenes, device=motion.device, dtype=torch.long)
        xy = motion.base_pos_w[:, :2].contiguous()
        low = np.full((len(scenes), 2), np.inf)
        high = np.full_like(low, -np.inf)
        np.minimum.at(low, clip_scenes, torch.segment_reduce(xy, "min", lengths=motion.clip_len).cpu().numpy())
        np.maximum.at(high, clip_scenes, torch.segment_reduce(xy, "max", lengths=motion.clip_len).cpu().numpy())
        for i, scene in enumerate(scenes):
            if scene:
                boxes = np.asarray(scene)
                radius = np.linalg.norm(boxes[:, 7:], axis=1, keepdims=True) / 2
                low[i] = np.minimum(low[i], (boxes[:, :2] - radius).min(axis=0))
                high[i] = np.maximum(high[i], (boxes[:, :2] + radius).max(axis=0))

        # Leave space for tracking errors and stop episodes before the neighboring tile.
        sizes = high - low + 16.0
        row_width = max(sizes[:, 0].max(), np.sqrt(np.prod(sizes, axis=1).sum()))
        origins = np.zeros((len(scenes), 3))
        packed_boxes = []
        x = y = row_height = 0.0
        for i in sorted(range(len(scenes)), key=lambda idx: -sizes[idx, 1]):
            width, height = sizes[i]
            if x and x + width > row_width:
                x, y, row_height = 0.0, y + row_height, 0.0
            if len(scenes) > 1:
                origins[i, :2] = (x, y) - low[i] + 8.0
            dx, dy = map(float, origins[i, :2])
            packed_boxes.extend((bx + dx, by + dy, *rest) for bx, by, *rest in scenes[i])
            x += width
            row_height = max(row_height, height)
        self.boxes = tuple(packed_boxes)
        self.origins = xy.new_tensor(origins)
        self.low = xy.new_tensor(low - 6.0)
        self.high = xy.new_tensor(high + 6.0)


def attach_contact_labels(motion, feet):
    labels = getattr(motion, "ref_foot_contact", None)
    for path, (start, end) in zip(motion.files, motion._clip_bounds):
        if Path(path).suffix == ".csv":
            continue
        if labels is None:
            indexes = torch.arange(motion.num_frames, device=motion.device)
            from .task import CONTACT_Z
            labels = torch.cat([motion.ref_body_state(batch)[0][..., feet, 2] < CONTACT_Z
                                for batch in indexes.split(65536)])
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            names = metadata["body_names"]
            feet = [names.index("left_foot"), names.index("right_foot")]
            flags = archive["contact_flags"][:, feet]
            indices = np.rint(np.arange(end - start + 1) * 0.02 * metadata["fps"]).astype(int)
            labels[start : end + 1] = torch.as_tensor(flags[np.minimum(indices, len(flags) - 1)], device=motion.device)
    if labels is not None:
        motion.ref_foot_contact = labels


def terrain_entity_config(boxes):
    from mjlab.entity import EntityCfg

    return EntityCfg(spec_fn=partial(boxes_spec, boxes))
