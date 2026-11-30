"""One command: unpack PHP bundles, refine, audit, label and prepare joint training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from label_contacts import label_archive
from play_motion import load_motion, load_terrain
from refine_php_motions import native_path, write_json
from unpack_php_parkour import BUNDLES, unpack

from readable_mimic.robot import get_robot

ROOT = Path(__file__).resolve().parents[1]


def ensure_robot_assets():
    """Only fetch the existing project's G1 assets if this server lacks them."""
    import mujoco

    model = Path(get_robot("g1").mjcf_path)
    if model.exists():
        try:
            mujoco.MjModel.from_xml_path(str(model))
            return
        except ValueError:
            # Keep an existing custom XML, but restore any missing standard meshes.
            pass
    from download_data import download, list_files

    for remote in list_files("robot_description/g1/meshes"):
        download(remote, ROOT / "data/g1_description/meshes" / Path(remote).name)
    if not model.exists():
        download(
            "robot_description/g1/g1_29dof_rev_1_0.urdf", ROOT / "data/g1_description/g1_29dof_rev_1_0.urdf"
        )
        subprocess.run([sys.executable, str(ROOT / "tools/urdf_to_mjcf.py")], check=True)
    mujoco.MjModel.from_xml_path(str(model))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared_name(relative):
    return "__".join(relative.parts)


def prepare_clip(path, source, output):
    """Write a separate training archive; never add annotations to the refined source."""
    relative = path.relative_to(source)
    target = output / "motions" / prepared_name(relative)
    terrain_path = path.with_name(path.name.replace("_motion.npz", "_terrain.npy"))
    robot = get_robot("g1")
    boxes = load_terrain(terrain_path, 0)
    if len(boxes) and not np.allclose(boxes[:, 4:6], 0, atol=1e-6):
        raise ValueError(f"PHP training currently requires yaw-only boxes: {relative}")
    identity = {
        "motion": sha(path),
        "terrain": sha(terrain_path),
        "robot": hashlib.sha256(Path(robot.mjcf_path).read_text(encoding="utf-8").encode()).hexdigest(),
        "version": 1,
    }
    cached = False
    if target.exists():
        try:
            with np.load(target, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"]))
                cached = (
                    metadata.get("preparation_identity") == identity
                    and {"contact_flags", "contact_targets", "target_valid", "body_positions"}
                    <= set(archive.files)
                    and metadata.get("contact_motion_sha256")
                    == hashlib.sha256(np.ascontiguousarray(archive["qpos"]).tobytes()).hexdigest()
                )
        except (OSError, ValueError, EOFError, KeyError, BadZipFile):
            cached = False
    if not cached:
        qpos, fps = load_motion(path)
        metadata = {
            "fps": fps,
            "joint_names": list(robot.joint_names),
            "body_names": [
                "left_foot",
                "right_foot",
                "left_knee",
                "right_knee",
                "left_hand",
                "right_hand",
                "left_elbow",
                "right_elbow",
                "pelvis",
            ],
            "original_motion": relative.as_posix(),
            "terrain_variant": 0,
            "preparation_identity": identity,
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        work = target.with_suffix(".prepare.tmp.npz")
        np.savez_compressed(work, qpos=qpos, metadata=np.array(json.dumps(metadata)))
        robot = replace(robot, terrain_boxes=tuple(map(tuple, boxes)))
        label_archive(work, robot)
        work.replace(target)
    terrain_output = target.with_name(target.name.replace("_motion.npz", "_terrain.npy"))
    if not terrain_output.exists() or sha(terrain_output) != identity["terrain"]:
        shutil.copyfile(terrain_path, terrain_output)
    review_path = path.with_name(path.name.replace("_motion.npz", "_refinement.json"))
    report = json.loads(review_path.read_text())
    with np.load(target, allow_pickle=False) as archive:
        flags = archive["contact_flags"]
        if not flags[:, :2].any():
            raise ValueError(f"No usable foot contacts in prepared motion: {relative}")
        frames = len(archive["qpos"])
    return {
        "file": target.name,
        "source": relative.as_posix(),
        "boxes": boxes.tolist(),
        "variant": 0,
        "frames": frames,
        "contact_frames": flags.sum(0).tolist(),
        "needs_review": not report["accepted_geometry"],
        "prepared_sha256": sha(target),
    }


def existing_refinement_valid(source, refined):
    report_path = refined / "refinement_report.json"
    if not report_path.exists():
        return False
    report = json.loads(report_path.read_text())
    if not report.get("complete") or report.get("total") != 296 or report.get("physics_audited") != 296:
        return False
    robot_hash = sha(Path(get_robot("g1").mjcf_path))
    for entry in report["motions"]:
        relative = Path(entry["motion"].replace("\\", "/"))
        src, dst = source / relative, refined / relative
        terrain = src.with_name(src.name.replace("_motion.npz", "_terrain.npy"))
        if not src.exists() or not dst.exists() or not terrain.exists():
            return False
        if (
            entry["identity"]["source_sha256"] != sha(src)
            or entry["identity"]["terrain_sha256"] != sha(terrain)
            or entry["identity"]["robot_sha256"] != robot_hash
            or entry.get("physics_collision_audit", {}).get("output_sha256") != sha(dst)
        ):
            return False
    return True


def validate_training_inputs(config, robot):
    """Check real loaders and policy/value/dynamics inputs without starting a simulator."""
    import torch

    from readable_mimic import data_transforms as transforms
    from readable_mimic.contact_inputs import attach_contact_inputs
    from readable_mimic.kinematics import Kinematics
    from readable_mimic.motion import ReferenceMotion
    from readable_mimic.sim import DomainRandomizationConfig, compute_xi_dim
    from readable_mimic.task import RewardConfig, TrackingTask
    from readable_mimic.world_model import WorldModel

    if config.robot != "g1":
        raise ValueError("PHP prepared motions require robot=g1")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    robot = replace(robot, domain_randomization=DomainRandomizationConfig(**config.domain_randomization))
    kinematics = Kinematics(robot, "cpu")
    motion = ReferenceMotion.from_dir(config.motion_dir, robot, kinematics, "cpu")
    if tuple(Path(p).name for p in motion.files) != robot.terrain_motion_names:
        raise ValueError("Prepared motion files and terrain manifest differ")
    if config.num_envs < len(motion.files):
        raise ValueError("num_envs must cover every fixed motion scene")
    attach_contact_inputs(motion, robot, config)
    frames = motion.clip_start
    state = motion.ref_state(frames)
    action = torch.zeros(len(frames), robot.num_joints)
    xi = torch.zeros(len(frames), compute_xi_dim(robot))
    command = transforms.compute_command(frames, torch.arange(1, config.goal_frames + 1), motion, state)
    task = TrackingTask(kinematics, motion, RewardConfig(**config.reward))
    critic = transforms.compute_critic_input(
        state, frames, xi, command, task, None, None, state[4] if robot.has_action_delay else None, action
    )
    world_model = WorldModel(
        robot.num_joints,
        xi.shape[-1],
        use_last_action=robot.has_action_delay,
        hidden_dims=(8,),
        scene_conditioned=True,
        terrain_batched=True,
        terrain_lookup=motion.terrain_bank.raster,
    )
    dynamics = world_model.inputs(
        state,
        action,
        action,
        xi,
        state[4] if robot.has_action_delay else None,
        motion.terrain_bank.context_for_frames(frames),
    )
    for name, values in (("actor command", command), ("critic", critic), ("world model", dynamics)):
        if not torch.isfinite(values).all():
            raise ValueError(f"Nonfinite prepared {name} inputs")
    return {
        "motions": len(frames),
        "frames": motion.num_frames,
        "command_dim": command.shape[-1],
        "critic_dim": critic.shape[-1],
        "wm_dim": dynamics.shape[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/php_parkour")
    parser.add_argument("--refined-dir", type=Path, default=ROOT / "data/php_parkour_refined")
    parser.add_argument("--output", type=Path, default=ROOT / "data/php_parkour_ready")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument(
        "--play", action="store_true", help="Open the prepared example after completion (desktop only)"
    )
    launch.add_argument(
        "--train", action="store_true", help="Prepare everything then start Genesis training via uv"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    ensure_robot_assets()
    source, refined, output = (native_path(p) for p in (args.data_dir, args.refined_dir, args.output))
    if any(
        a == b or a.is_relative_to(b) or b.is_relative_to(a)
        for a, b in ((source, refined), (source, output), (refined, output))
    ):
        parser.error("Input, refined and output directories must be separate and non-nested")
    for name in BUNDLES:
        archive = source / f"php-motions-{name}-v1.tar.gz"
        if archive.exists():
            unpack(archive, source / name)
        elif not (source / name).is_dir():
            parser.error(f"Missing downloaded bundle: {archive}")
    files = sorted(source.rglob("*_motion.npz"))
    if len(files) != 296:
        parser.error(f"Expected the five PHP bundles with 296 motions, found {len(files)}")
    config_output = ROOT / "config.php_parkour.json"
    if existing_refinement_valid(source, refined):
        print("Reusing verified refinement of all 296 motions.", flush=True)
    else:
        command = [
            sys.executable,
            str(ROOT / "tools/refine_php_motions.py"),
            "--input",
            str(source),
            "--output",
            str(refined),
            "--workers",
            str(args.workers),
        ]
        for options in (
            [],
            ["--iterations", "48"],
            ["--iterations", "48", "--clear-weight", "10000"],
            ["--audit-only"],
            ["--summarize-only"],
        ):
            subprocess.run(command + options, cwd=ROOT, check=True)
    entries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(prepare_clip, refined / p.relative_to(source), refined, output) for p in files]
        for future in as_completed(pending):
            entry = future.result()
            entries.append(entry)
            print(f"Contacts {len(entries)}/296: {entry['file']}", flush=True)
    entries.sort(key=lambda item: item["file"])
    expected = {e["file"] for e in entries}
    extras = {p.name for p in (output / "motions").glob("*.npz")} - expected
    if extras:
        raise ValueError(f"Unrelated motion archives in output; choose a clean --output: {sorted(extras)}")
    manifest = {
        "version": 1,
        "variant": 0,
        "motions": entries,
        "needs_review": [e["file"] for e in entries if e["needs_review"]],
    }
    write_json(output / "terrain_manifest.json", manifest)
    config_exists = config_output.exists()
    config = json.loads(
        (config_output if config_exists else ROOT / "config.stairs.json").read_text(encoding="utf-8")
    )
    portable_output = Path(str(output).removeprefix("\\\\?\\"))
    config.update(
        scene_path=None,
        terrain_manifest=os.path.relpath(portable_output / "terrain_manifest.json", ROOT),
        motion_dir=os.path.relpath(portable_output / "motions", ROOT),
        terrain_source="geometry",
    )
    if not config_exists:
        config.update(log_dir="runs/php_parkour", resume=None, failure_reset_fraction=0.0)
    config.setdefault("geometry_heightmap", {"enabled": True, "resolution": .01, "max_cells": 64_000_000})
    # Drop the Windows extended-path prefix by storing portable paths relative to the repo root.
    for key in ("motion_dir", "terrain_manifest"):
        config[key] = config[key].replace("\\", "/")
    write_json(config_output, config)
    from readable_mimic.config import load_config
    from readable_mimic.terrain import configure_scene

    checked = load_config(config_output, restore_training_config=False)
    configured_robot = configure_scene(get_robot("g1"), checked)
    if tuple(e["file"] for e in entries) != configured_robot.terrain_motion_names:
        raise ValueError("Prepared motion order differs from physics scene order")
    preflight = validate_training_inputs(checked, configured_robot)
    write_json(
        output / "ready.json",
        {
            "preflight": preflight,
            "manifest_sha256": sha(output / "terrain_manifest.json"),
            "needs_review": manifest["needs_review"],
        },
    )
    print(
        f"READY: {len(entries)} motions, variant 0; {len(manifest['needs_review'])} marked for review.",
        flush=True,
    )
    print("Play: python tools/play_motion.py --php --loop", flush=True)
    print(
        "Train: UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python -m readable_mimic.train --config config.php_parkour.json",
        flush=True,
    )
    if args.play:
        subprocess.run([sys.executable, str(ROOT / "tools/play_motion.py"), "--php", "--loop"], check=True)
    elif args.train:
        if shutil.which("uv") is None:
            raise RuntimeError("--train requires uv to launch the separate Genesis environment")
        training_environment = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(ROOT / ".venv-genesis")}
        subprocess.run(
            [
                "uv",
                "run",
                "--extra",
                "genesis",
                "python",
                "-m",
                "readable_mimic.train",
                "--config",
                str(config_output),
            ],
            cwd=ROOT,
            env=training_environment,
            check=True,
        )


if __name__ == "__main__":
    main()
