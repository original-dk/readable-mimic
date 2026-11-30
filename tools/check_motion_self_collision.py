"""Read-only per-frame self-penetration audit using the project's MJCF model."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from play_motion import filesystem_path, load_motion
from readable_mimic.robot import get_robot


def penetrating_pairs(model, data, threshold):
    """Maximum depth per body pair; MuJoCo applies geom masks/weld/parent filters."""
    pairs = {}
    for contact in data.contact:
        a, b = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
        if not a or not b or a == b or contact.dist >= -threshold:
            continue
        key = tuple(sorted((model.body(a).name, model.body(b).name)))
        pairs[key] = max(pairs.get(key, 0.), -float(contact.dist))
    return pairs


def audit_one(arguments):
    path, root, model_path, threshold = arguments
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    qpos, fps = load_motion(path)
    if qpos.shape[1] != model.nq:
        raise ValueError(f"Motion/model qpos mismatch: {path}")
    events, counts, maximum = [], Counter(), 0.
    foot_frames = 0
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        pairs = penetrating_pairs(model, data, threshold)
        if not pairs:
            continue
        foot = ("left_ankle_roll_link", "right_ankle_roll_link") in pairs
        foot_frames += int(foot)
        maximum = max(maximum, max(pairs.values()))
        counts.update(" | ".join(pair) for pair in pairs)
        events.append({"frame": frame, "time_s": frame / fps,
                       "pairs": [{"bodies": list(pair), "depth_m": depth} for pair, depth in sorted(pairs.items())]})
    return {"file": Path(path).relative_to(root).as_posix(), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "fps": fps, "frames": len(qpos), "collision_frames": len(events), "foot_foot_frames": foot_frames,
            "max_depth_m": maximum, "pair_frame_counts": dict(counts), "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-dir", type=Path, default=Path("data/php_parkour_refined"))
    parser.add_argument("--report", type=Path, default=Path("outputs/php_self_collision.json"))
    parser.add_argument("--threshold-mm", type=float, default=1., help="Report penetration deeper than this tolerance")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not np.isfinite(args.threshold_mm) or args.threshold_mm < 0 or args.workers < 1:
        parser.error("threshold must be finite/nonnegative and workers positive")
    root = filesystem_path(args.motion_dir)
    files = sorted(root.rglob("*_motion.npz"))
    if not files:
        parser.error(f"No *_motion.npz in {root}")
    model_path = get_robot("g1").mjcf_path
    jobs = [(str(p), root, model_path, args.threshold_mm / 1000) for p in files]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(audit_one, jobs):
            results.append(result)
            if len(results) % 25 == 0 or len(results) == len(files):
                print(f"Audited {len(results)}/{len(files)}", flush=True)
    counts = Counter()
    for r in results:
        counts.update(r["pair_frame_counts"])
    summary = {"motions": len(results), "frames": sum(r["frames"] for r in results),
               "motions_with_collision": sum(r["collision_frames"] > 0 for r in results),
               "collision_frames": sum(r["collision_frames"] for r in results),
               "motions_with_foot_foot_collision": sum(r["foot_foot_frames"] > 0 for r in results),
               "foot_foot_frames": sum(r["foot_foot_frames"] for r in results),
               "max_depth_m": max(r["max_depth_m"] for r in results), "pair_frame_counts": dict(counts.most_common())}
    report = {"method": "MuJoCo mj_collision on original frame poses, no dynamics, no terrain",
              "filtering": "MJCF collision masks and MuJoCo default weld/parent/exclude filters; not an exact Genesis audit",
              "frame_indexing": "zero-based source frames at each motion fps, not resampled 50 Hz training frames",
              "threshold_mm": args.threshold_mm, "robot_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
              "summary": summary, "motions": results}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Report: {args.report.resolve()}", flush=True)


if __name__ == "__main__":
    main()
