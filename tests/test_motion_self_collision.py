"""Audit detects penetration without counting terrain or tiny overlaps."""
import importlib.util
from pathlib import Path
import sys

import mujoco
import pytest
import numpy as np
import torch
from types import SimpleNamespace


def test_penetration_threshold_and_separated_poses():
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location("self_audit", tools / "check_motion_self_collision.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="plane" size="10 10 .1"/>
      <body name="a"><freejoint/><geom type="sphere" size=".1"/></body>
      <body name="b" pos=".15 0 0"><freejoint/><geom type="sphere" size=".1"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert mod.penetrating_pairs(model, data, .001) == {("a", "b"): pytest.approx(.05)}
    assert not mod.penetrating_pairs(model, data, .06)
    data.qpos[7] = .3
    mujoco.mj_forward(model, data)
    assert not mod.penetrating_pairs(model, data, .001)


def test_inclusive_margin_does_not_cross_clip_boundaries():
    from readable_mimic.self_collision_starts import exclusion_mask
    legal = exclusion_mask(200, [70], 50)
    assert legal[:20].all() and not legal[20:121].any() and legal[121:].all()
    assert not exclusion_mask(30, [0, 29], 50).any()
    assert exclusion_mask(30, [], 50).all()


def test_holes_are_respected_by_uniform_and_ranked_resets():
    from readable_mimic.self_collision_starts import frame_pool
    from readable_mimic.grad_optimization import GradientOptimizationConfig, ModelRankedReset
    from readable_mimic.env import TrackingEnv
    from readable_mimic.failure_reset import FailureReset
    mask = torch.ones(240, dtype=torch.bool)
    mask[20:75] = False
    mask[145:190] = False
    mask[[119, 239]] = False
    motion = SimpleNamespace(device="cpu", num_frames=240, num_bins=6, files=["a", "b"],
                             clip_start=torch.tensor([0, 120]), clip_end=torch.tensor([119, 239]),
                             bin_start=torch.tensor([0, 50, 100, 120, 170, 220]),
                             bin_clip=torch.tensor([0, 0, 0, 1, 1, 1]), legal_start_mask=mask)
    motion.reset_frame_pool, motion.reset_frame_counts = frame_pool(motion)
    ranked = ModelRankedReset(motion, GradientOptimizationConfig(reset_tail=32))
    ranked.hard[:] = True
    ranked.past[:] = True
    env = TrackingEnv.__new__(TrackingEnv)
    env.motion, env.device = motion, "cpu"
    for sampler in [None, ranked]:
        env.reset_sampler = sampler
        for clips in [None, torch.arange(4000) % 2]:
            frames = env.sample_motion_frames(4000, clips)
            assert mask[frames].all()
            if clips is not None:
                torch.testing.assert_close(torch.searchsorted(motion.clip_end, frames), clips)
    assert mask[ranked.ranking_frames()].all()
    failure = FailureReset(motion, 4000, 1., 500)
    failure.recent_failures[:] = 10
    failure.report()
    frames = failure.choose(torch.arange(4000), torch.zeros(4000, dtype=torch.long))
    assert mask[frames].all()


def test_startup_audit_cache_and_margin(tmp_path, monkeypatch):
    from readable_mimic import self_collision_starts as audit
    xml = tmp_path / "robot.xml"
    xml.write_text('''<mujoco><worldbody>
      <body name="a"><freejoint/><geom type="sphere" size=".1"/></body>
      <body name="b" pos="1 0 0"><joint name="hinge"/><geom type="sphere" size=".1"/></body>
      </worldbody></mujoco>''')
    positions = np.zeros((120, 3))
    positions[60, 0] = .85
    quaternions = np.tile([1., 0., 0., 0.], (120, 1))
    robot = SimpleNamespace(mjcf_path=str(xml), joint_names=["hinge"],
                            load_motion=lambda path: (positions, quaternions, np.zeros((120, 1)), 50.))
    motion = SimpleNamespace(files=[str(tmp_path / "motion.npz")], device="cpu", num_frames=120,
                             _clip_bounds=[(0, 119)], clip_end=torch.tensor([119]),
                             bin_start=torch.tensor([0, 50, 100]), bin_clip=torch.tensor([0, 0, 0]))
    config = {"enabled": True, "threshold_mm": 1., "margin_frames": 10}
    audit.attach_legal_starts(motion, robot, config)
    assert not motion.legal_start_mask[50:71].any()
    assert motion.legal_start_mask[:50].all() and motion.legal_start_mask[71:119].all()
    def unexpected(*args):
        raise AssertionError("Cached collision detection ran again")
    monkeypatch.setattr(audit.mujoco, "mj_collision", unexpected)
    audit.attach_legal_starts(motion, robot, {**config, "margin_frames": 20})
    assert not motion.legal_start_mask[40:81].any()
