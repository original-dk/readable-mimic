"""Cached reference self-penetration masks for training starts, never motion edits."""
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from .motion import BIN_FRAMES
from .sim import CONTROL_DT


def exclusion_mask(length, collision_frames, margin):
    difference = np.zeros(length + 1, dtype=np.int64)
    frames = np.asarray(collision_frames, dtype=np.int64)
    np.add.at(difference, np.maximum(frames - margin, 0), 1)
    np.add.at(difference, np.minimum(frames + margin + 1, length), -1)
    return difference[:-1].cumsum() == 0


def attach_legal_starts(motion, robot, settings):
    if not settings.get("enabled", False):
        return
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in robot.joint_names]
    model_hash = hashlib.sha256(Path(robot.mjcf_path).read_bytes()).digest()
    masks, empty = [], []
    threshold, margin = settings["threshold_mm"] / 1000, settings["margin_frames"]
    collisions = 0
    for index, path in enumerate(motion.files):
        p, q, joints, fps = robot.load_motion(path)
        poses = np.concatenate((p, q, joints), axis=-1).astype(np.float64)
        key = hashlib.sha256(model_hash + poses.tobytes() + repr((float(fps), threshold)).encode()).hexdigest()
        cache = Path(path).parent / ".self_collision_cache" / (key + ".npz")
        if os.name == "nt" and not str(cache).startswith("\\\\?\\"):
            cache = Path("\\\\?\\" + str(cache.resolve()))
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                frames = saved["collision_frames"]
        else:
            frames = []
            for frame, pose in enumerate(poses):
                data.qpos[:7] = pose[:7]
                data.qpos[addresses] = pose[7:]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_collision(model, data)
                if any(c.dist < -threshold and model.geom_bodyid[c.geom1] != 0
                       and model.geom_bodyid[c.geom2] != 0
                       and model.geom_bodyid[c.geom1] != model.geom_bodyid[c.geom2] for c in data.contact):
                    frames.append(frame)
            frames = np.asarray(frames, dtype=np.int64)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, collision_frames=frames)
        collisions += len(frames)
        # Mark both neighboring 50 Hz frames for source events between sample times.
        times = frames / fps / CONTROL_DT
        times = np.where(np.abs(times - np.rint(times)) < 1e-8, np.rint(times), times)
        mapped = np.unique(np.r_[np.floor(times), np.ceil(times)]).astype(int)
        length = motion._clip_bounds[index][1] - motion._clip_bounds[index][0] + 1
        mapped = mapped[(mapped >= 0) & (mapped < length)]
        legal = exclusion_mask(length, mapped, margin)
        legal[-1] = False  # A reset needs a subsequent reference frame.
        masks.append(legal)
        if not legal.any():
            empty.append(str(path))
        if (index + 1) % 25 == 0 or index + 1 == len(motion.files):
            print(f"Self-collision reset audit {index + 1}/{len(motion.files)}", flush=True)
    if empty:
        raise ValueError("No legal reset starts after self-collision exclusion: " + " | ".join(empty))
    motion.legal_start_mask = torch.as_tensor(np.concatenate(masks), device=motion.device)
    motion.reset_frame_pool, motion.reset_frame_counts = frame_pool(motion)
    print(f"Legal reset starts: {int(motion.legal_start_mask.sum())}/{motion.num_frames}; "
          f"{collisions} source collision frames, margin +/-{margin} frames at 50 Hz", flush=True)


def frame_pool(motion, tail=1):
    frames = motion.bin_start[:, None] + torch.arange(BIN_FRAMES, device=motion.device)
    end = motion.clip_end[motion.bin_clip, None] - tail
    valid = (frames <= end) & motion.legal_start_mask[frames.clamp_max(motion.num_frames - 1)]
    # Stable order keeps the first ranking frame at the first legal frame in each bin.
    order = torch.argsort(~valid, dim=-1, stable=True)
    return frames.gather(1, order), valid.sum(-1)


def sample_pool(pool, counts, bins):
    offsets = (torch.rand(len(bins), device=bins.device) * counts[bins]).long()
    return pool[bins, offsets]
