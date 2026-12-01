"""Cached reference self-penetration masks for training starts, never motion edits."""
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from .sim import CONTROL_DT


def exclusion_mask(length, collision_frames, margin):
    difference = np.zeros(length + 1, dtype=np.int64)
    frames = np.asarray(collision_frames, dtype=np.int64)
    np.add.at(difference, np.maximum(frames - margin, 0), 1)
    np.add.at(difference, np.minimum(frames + margin + 1, length), -1)
    return difference[:-1].cumsum() == 0


def configure_start_selection(motion, robot, settings, tail=1, *, load_motion=None):
    if not settings.get("enabled", False):
        return
    threshold, margin = settings["threshold_mm"] / 1000, settings["margin_frames"]
    if (not np.isfinite(threshold) or threshold < 0 or type(margin) is not int or margin < 0
            or type(tail) is not int or tail < 1):
        raise ValueError("Invalid self-collision reset threshold, margin or tail")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in robot.joint_names]
    model_hash = hashlib.sha256(Path(robot.mjcf_path).read_bytes()).digest()
    masks, empty = [], []
    collisions = 0
    load_motion = load_motion or robot.load_motion
    for index, path in enumerate(motion.files):
        p, q, joints, fps = load_motion(path)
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
        legal[max(0, length - tail):] = False
        masks.append(legal)
        if not legal.any():
            empty.append(str(path))
        if (index + 1) % 25 == 0 or index + 1 == len(motion.files):
            print(f"Self-collision reset audit {index + 1}/{len(motion.files)}", flush=True)
    if empty:
        raise ValueError("No legal reset starts after self-collision/tail exclusion: " + " | ".join(empty))
    mask = torch.as_tensor(np.concatenate(masks), device=motion.device)
    motion._start_selector = LegalStartSelector(motion, mask)
    print(f"Legal reset starts: {int(mask.sum())}/{motion.num_frames}; "
          f"{collisions} source collision frames, margin +/-{margin} frames at 50 Hz", flush=True)


class LegalStartSelector:
    """Keep legal candidates; replace others inside their bin, or their own clip.

    Sampling strategies only propose frames. This selector is applied once at the
    actual environment reset boundary, after all strategies have finished.
    """
    def __init__(self, motion, mask, *, excluded_clips=()):
        self.mask = mask
        self.frames = mask.nonzero().flatten()
        clip_first = torch.searchsorted(self.frames, motion.clip_start)
        clip_stop = torch.searchsorted(self.frames, motion.clip_end, right=True)
        empty_clips = clip_stop == clip_first
        if excluded_clips:
            empty_clips[list(excluded_clips)] = False
        if empty_clips.any() or not len(self.frames):
            raise ValueError("A motion has no legal reference reset starts")
        self.has_excluded_clips = bool(excluded_clips)
        self.bin_start = motion.bin_start
        first = torch.searchsorted(self.frames, motion.bin_start)
        from .motion import BIN_FRAMES
        end = torch.minimum(motion.bin_start + BIN_FRAMES - 1, motion.clip_end[motion.bin_clip])
        stop = torch.searchsorted(self.frames, end, right=True)
        self.valid_bins = (stop > first).nonzero().flatten()
        self.bin_first, self.bin_count = first, stop - first
        self.first = torch.where(stop > first, first, clip_first[motion.bin_clip])
        self.count = torch.where(stop > first, stop - first, (clip_stop - clip_first)[motion.bin_clip])

    def __call__(self, candidates):
        bins = torch.searchsorted(self.bin_start, candidates.contiguous(), right=True) - 1
        if self.has_excluded_clips and (self.count[bins] == 0).any():
            raise ValueError("Requested motion has no legal reference reset starts")
        draw = self.first[bins] + (torch.rand_like(candidates, dtype=torch.float32) * self.count[bins]).long()
        return torch.where(self.mask[candidates], candidates, self.frames[draw])

    def sample(self, count):
        bins = self.valid_bins[torch.randint(len(self.valid_bins), (count,), device=self.frames.device)]
        offset = (torch.rand(count, device=self.frames.device) * self.bin_count[bins]).long()
        return self.frames[self.bin_first[bins] + offset]
