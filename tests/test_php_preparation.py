"""Prepared data, terrain identity, reset sampling and differentiable training agree."""

import importlib.util
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from readable_mimic import data_transforms as transforms
from readable_mimic.config import load_config
from readable_mimic.robot import get_robot
from readable_mimic.sim import default_xi
from readable_mimic.terrain import height_at, mirror_boxes
from readable_mimic.trainer import Trainer

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]


def preparation_module():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("prepare_php", ROOT / "tools/prepare_php_parkour.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


@pytest.fixture(params=[False, True], ids=["boxes", "heightmap"])
def terrain_trainer(tmp_path, request):
    tool = preparation_module()
    robot = get_robot("g1")
    if not Path(robot.mjcf_path).exists():
        pytest.skip("G1 assets not installed")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    q = np.r_[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], robot.default_joint_pos_list()]
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    feet = [i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
    q[2] = -min(data.geom_xpos[i, 2] - model.geom_size[i, 0] for i in feet)
    source, output = tmp_path / "refined", tmp_path / "ready"
    source.mkdir()
    entries = []
    for i, name in enumerate(("flat", "raised")):
        folder = source / name
        folder.mkdir()
        path = folder / "standing_motion.npz"
        motion = np.tile(q, (120, 1))
        motion[:, 2] += i * 0.2
        np.savez_compressed(path, joint_pos=motion, joint_names=robot.joint_names, fps=np.array([50.0]))
        boxes = (
            np.empty((0, 10, 10))
            if not i
            else np.tile([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.2], (1, 10, 1))
        )
        np.save(folder / "standing_terrain.npy", boxes)
        (folder / "standing_refinement.json").write_text(json.dumps({"accepted_geometry": True}))
        entries.append(tool.prepare_clip(path, source, output))
        # Cached preparation must be byte-identical and contain complete annotations.
        assert tool.prepare_clip(path, source, output) == entries[-1]
    entries.sort(key=lambda e: e["file"])
    manifest = output / "terrain_manifest.json"
    manifest.write_text(json.dumps({"motions": entries}))
    config = load_config(ROOT / "config.stairs.json")
    config.motion_dir = str(output / "motions")
    config.scene_path = None
    config.terrain_manifest = str(manifest)
    config.device = "cpu"
    config.geometry_heightmap = {"enabled": request.param, "resolution": .01, "max_cells": 100_000}
    config.num_envs = 4
    config.buffer_steps = 32
    config.warmup_steps = 8
    config.wm_hidden = config.enc_hidden = config.dec_hidden = "16,16"
    config.horizon = 3
    config.wm_window = 2
    config.wm_batch = config.pi_batch = 4
    config.critic_epochs = config.critic_minibatches = 1
    return Trainer(config)


def test_terrain_bank_uses_replay_clip_and_mirrors_yaw_boxes(terrain_trainer):
    trainer = terrain_trainer
    motion = trainer.motion
    frames = motion.clip_start + 10
    boxes = motion.terrain_bank.for_frames(frames)
    xy = torch.zeros(2, 1, 2)
    torch.testing.assert_close(height_at(xy, boxes).flatten(), torch.tensor([0.0, 0.2]))
    reflected = torch.tensor([[0.2, 0.5, 0.1, 0.9238795, 0.0, 0.0, 0.3826834, 0.6, 0.2, 0.2]])
    probes = torch.tensor([[[0.2, 0.5], [0.3, 0.6], [0.7, 0.8]]])
    torch.testing.assert_close(
        height_at(probes, reflected), height_at(probes * torch.tensor([1.0, -1.0]), mirror_boxes(reflected))
    )
    clips = torch.tensor([0, 1] * 100)
    chosen = trainer.model_reset.sample(len(clips), clips=clips)
    torch.testing.assert_close(torch.searchsorted(motion.clip_end, chosen), clips)
    assert motion.contact_valid[:, :2].any(0).all()


def test_joint_training_updates_use_matching_terrain_after_replay_and_mirror(terrain_trainer):
    trainer = terrain_trainer
    motion = trainer.motion
    starts = motion.clip_start[torch.tensor([0, 1, 0, 1])] + 10
    for step in range(12):
        frames = starts + step
        state, next_state = motion.ref_state(frames), motion.ref_state(frames + 1)
        action = torch.zeros(4, 29)
        xi = default_xi(trainer.robot, "cpu").expand(4, -1).clone()
        trainer.buffer.add(
            {
                "state": transforms.flatten_state(state),
                "next_state": transforms.flatten_state(next_state),
                "action": action,
                "last_action": action,
                "previous_target": state[4],
                "xi": xi,
                "reward": torch.ones(4),
                "done": torch.zeros(4, dtype=torch.bool),
                "transition_cut": torch.zeros(4, dtype=torch.bool),
                "motion_frame_index": frames,
                "init_f": starts,
                "init_root": transforms.flatten_state(motion.ref_state(starts))[:, :7],
                "episode_step": torch.full((4,), step),
                "terrain_bias": torch.zeros(4, 1),
            }
        )
    windows = trainer.buffer.sample_windows(4)
    assert "motion_frame_index" in windows
    windows["terrain_map"] = motion.terrain_bank.context_for_frames(windows["motion_frame_index"])
    mirrored = trainer.updates.mirror_windows(windows, 2)
    torch.testing.assert_close(mirrored["terrain_map"][:2], motion.terrain_bank.mirror_context(windows["terrain_map"][:2]))
    for value in (
        *trainer.updates.update_world_model(),
        *trainer.updates.update_actor(),
        trainer.updates.rank_reference(starts, 3),
    ):
        assert torch.isfinite(value).all()


def test_evaluation_variant_switches_geometry_and_contacts_without_rewriting_data(terrain_trainer):
    import hashlib

    from readable_mimic.contact_inputs import attach_contact_inputs, terrain_scan
    from readable_mimic.evaluate import load_evaluation_motion, parse_args
    from readable_mimic.evaluation_terrain import prepare_evaluation_terrain

    trainer = terrain_trainer
    motion = load_evaluation_motion(
        trainer.config.motion_dir, trainer.robot, trainer.kinematics, "cpu", "raised__standing_motion"
    )
    path = Path(motion.files[0])
    terrain_path = path.with_name(path.name.replace("_motion.npz", "_terrain.npy"))
    boxes = np.load(terrain_path)
    boxes[:, 1, 0] = 3.0  # Remove support beneath the unchanged standing reference.
    boxes[:, 2, 2] = 0.15
    boxes[:, 2, 9] = 0.3  # A higher box now intersects the unchanged reference feet.
    np.save(terrain_path, boxes)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as archive:
        original_qpos = archive["qpos"].copy()
        original_flags = archive["contact_flags"].copy()
    robot, overrides, info = prepare_evaluation_terrain(motion, trainer.robot)
    assert overrides is None and info["variant"] == 0
    robot, overrides, info = prepare_evaluation_terrain(motion, trainer.robot, 0)
    assert not info["geometry_changed_from_prepared"]
    np.testing.assert_array_equal(overrides[motion.files[0]]["contact_flags"], original_flags)
    robot, overrides, info = prepare_evaluation_terrain(motion, trainer.robot, 1)
    assert info["variant"] == 1 and not info["reference_motion_changed"]
    assert info["geometry_changed_from_prepared"]
    assert not overrides[motion.files[0]]["contact_flags"][:, :2].any()
    np.testing.assert_array_equal(overrides[motion.files[0]]["qpos"], original_qpos)
    attach_contact_inputs(motion, robot, trainer.config, archives=overrides)
    frames = torch.tensor([0])
    state = motion.ref_state(frames)
    scan = terrain_scan(state, motion, (9, 7), frames=frames)
    torch.testing.assert_close(scan, -state[0][:, 2:3].expand_as(scan))
    torch.testing.assert_close(motion.terrain_bank.for_frames(frames)[0, 0, 0], torch.tensor(3.0))
    assert not motion.contact_flags[:, :2].any()
    robot, overrides, info = prepare_evaluation_terrain(motion, trainer.robot, 2)
    assert info["ref_penetration_max_m"] > 0.09 and not info["ref_geometry_clear_5mm"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert parse_args(["--checkpoint", "test.pt", "--terrain-variant", "1"]).terrain_variant == 1
    with pytest.raises(SystemExit):
        parse_args(["--checkpoint", "test.pt", "--terrain-variant", "-1"])
    with pytest.raises(ValueError, match="variant"):
        prepare_evaluation_terrain(motion, trainer.robot, 10)
    flat = load_evaluation_motion(
        trainer.config.motion_dir, trainer.robot, trainer.kinematics, "cpu", "flat__standing_motion"
    )
    robot, overrides, info = prepare_evaluation_terrain(flat, trainer.robot, 7)
    assert not info["geometry_changed_from_prepared"]
    attach_contact_inputs(flat, robot, trainer.config, archives=overrides)
    assert flat.contact_flags[:, :2].any()


def test_genesis_fixed_terrain_groups_have_different_collision_heights(tmp_path, monkeypatch):
    """Optional real-physics test, run on a server with the Genesis extra installed."""
    pytest.importorskip("genesis")
    from dataclasses import replace

    from test_pipeline import tiny_trainer

    from readable_mimic.sim_genesis import GenesisSim

    trainer = tiny_trainer.__wrapped__(tmp_path, monkeypatch)
    template = trainer.robot
    joints = template.joint_names
    robot = replace(
        template,
        terrain_scenes=(
            ((0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.1),),
            ((0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.3),),
        ),
        terrain_motion_names=("a.npz", "b.npz"),
        joint_stiffness={n: 5.0 for n in joints},
        joint_damping={n: 1.0 for n in joints},
        joint_effort_limit={n: 20.0 for n in joints},
        joint_armature={n: 0.01 for n in joints},
    )
    sim = GenesisSim(robot, 4, "cpu", trainer.config.simulation, trainer.config.genesis)
    try:
        torch.testing.assert_close(sim.scene_clip_ids, torch.tensor([0, 0, 1, 1]))
        p = torch.zeros(4, 3)
        p[:, 2] = 1.2
        sim.reset(
            torch.arange(4),
            (
                p,
                torch.eye(3).expand(4, 3, 3),
                torch.zeros(4, 3),
                torch.zeros(4, 3),
                torch.zeros(4, 2),
                torch.zeros(4, 2),
            ),
        )
        for _ in range(60):
            sim.step(torch.zeros(4, 2))
        heights = sim.state()[0][:, 2]
        assert float(heights[2:].mean() - heights[:2].mean()) > 0.12
        torch.testing.assert_close(heights[0], heights[1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(heights[2], heights[3], atol=1e-4, rtol=1e-4)
    finally:
        sim.scene.destroy()
