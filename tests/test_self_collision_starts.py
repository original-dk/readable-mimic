from types import SimpleNamespace

import numpy as np
import pytest
import torch

from readable_mimic.motion import ReferenceMotion
from readable_mimic.self_collision_starts import LegalStartSelector, configure_start_selection, exclusion_mask


def motion_with_holes():
    motion = ReferenceMotion.__new__(ReferenceMotion)
    motion.clip_start, motion.clip_end = torch.tensor([0, 120]), torch.tensor([119, 239])
    motion.bin_start = torch.tensor([0, 50, 100, 120, 170, 220])
    motion.bin_clip = torch.tensor([0, 0, 0, 1, 1, 1])
    mask = torch.ones(240, dtype=torch.bool)
    mask[50:100] = False  # An entirely excluded bin must fall back within its clip.
    mask[145:190] = False
    mask[[119, 239]] = False
    motion._start_selector = LegalStartSelector(motion, mask)
    return motion, mask


def test_inclusive_margin_and_unconfigured_identity():
    legal = exclusion_mask(200, [70], 50)
    assert legal[:20].all() and not legal[20:121].any() and legal[121:].all()
    assert exclusion_mask(30, [], 50).all()
    motion = ReferenceMotion.__new__(ReferenceMotion)
    frames = torch.arange(30)
    assert motion.select_start_frames(frames) is frames


def test_selector_keeps_legal_candidates_and_clip_identity():
    motion, mask = motion_with_holes()
    candidates = torch.arange(240).repeat(20)
    selected = motion.select_start_frames(candidates)
    assert mask[selected].all()
    torch.testing.assert_close(selected[mask[candidates]], candidates[mask[candidates]])
    torch.testing.assert_close(torch.searchsorted(motion.clip_end, selected),
                               torch.searchsorted(motion.clip_end, candidates))
    empty = mask.clone()
    empty[:120] = False
    with pytest.raises(ValueError, match="no legal"):
        LegalStartSelector(motion, empty)


def test_flat_foot_filter_keeps_php_and_ranks_only_remaining_starts(monkeypatch):
    from readable_mimic import motion_starts
    from readable_mimic.grad_optimization import GradientOptimizationConfig, ModelRankedReset

    motion, collision_mask = motion_with_holes()
    motion.files = ("flat.csv", "parkour.npz")
    motion.names = ("flat", "parkour")
    motion._clip_bounds = [(0, 119), (120, 239)]
    motion.device, motion.num_frames = "cpu", 240
    robot = SimpleNamespace(mjcf_path="unused.xml", joint_names=())
    config = SimpleNamespace(reset_foot_clearance_cm=3.0, max_episode_steps=500, reset_foot_bodies=())
    monkeypatch.setattr(motion_starts.mujoco, "MjModel", SimpleNamespace(from_xml_path=lambda _: None))
    heights = np.full(120, 0.03)
    heights[:10] = 0.04
    monkeypatch.setattr(motion_starts, "clip_foot_heights", lambda *_: heights)

    motion_starts.restrict_flat_starts(motion, robot, config, tail=1)
    combined = motion._start_selector.mask
    assert not combined[:10].any()
    torch.testing.assert_close(combined[10:], collision_mask[10:])
    sampler = ModelRankedReset(motion, GradientOptimizationConfig())
    assert sampler.ranking_frames()[0] == 10
    assert combined[sampler.ranking_frames()].all()
    assert combined[sampler.sample(512)].all()


@pytest.mark.parametrize("failure,evaluation,explicit", [(False, False, False), (True, False, False),
                                                        (False, False, True), (False, True, True)])
def test_reset_selects_once_after_all_candidate_strategies(failure, evaluation, explicit):
    from readable_mimic.env import TrackingEnv
    motion, mask = motion_with_holes()
    env = TrackingEnv.__new__(TrackingEnv)
    env.motion, env.evaluation = motion, evaluation
    env.robot_description = SimpleNamespace(domain_randomization=None)
    env.terrain_atlas = None
    proposed = torch.tensor([60, 160])
    env.sample_motion_frames = lambda count: proposed if failure else motion.select_start_frames(proposed)
    env.failure_reset = (SimpleNamespace(choose=lambda ids, frames: torch.tensor([80, 180])) if failure else None)
    received = []
    class ReachedState(Exception):
        pass
    def ref_state(frames):
        received.append(frames)
        raise ReachedState
    motion.ref_state = ref_state
    with pytest.raises(ReachedState):
        env.reset(torch.arange(2), proposed if explicit else None)
    if evaluation:
        torch.testing.assert_close(received[0], proposed)
    else:
        assert mask[received[0]].all()


def test_cached_audit_and_tail(tmp_path, monkeypatch):
    from readable_mimic import self_collision_starts as audit
    xml = tmp_path / "robot.xml"
    xml.write_text('''<mujoco><worldbody>
      <body name="a"><freejoint/><geom type="sphere" size=".1"/></body>
      <body name="b" pos="1 0 0"><joint name="hinge"/><geom type="sphere" size=".1"/></body>
      </worldbody></mujoco>''')
    positions = np.zeros((120, 3))
    positions[60, 0] = .85
    robot = SimpleNamespace(mjcf_path=str(xml), joint_names=["hinge"], load_motion=lambda path:
                            (positions, np.tile([1., 0., 0., 0.], (120, 1)), np.zeros((120, 1)), 50.))
    motion = ReferenceMotion.__new__(ReferenceMotion)
    motion.files, motion.device, motion.num_frames = [str(tmp_path / "motion.npz")], "cpu", 120
    motion._clip_bounds, motion.clip_start, motion.clip_end = [(0, 119)], torch.tensor([0]), torch.tensor([119])
    motion.bin_start, motion.bin_clip = torch.tensor([0, 50, 100]), torch.tensor([0, 0, 0])
    settings = {"enabled": True, "threshold_mm": 1., "margin_frames": 10}
    configure_start_selection(motion, robot, settings, tail=20)
    mask = motion._start_selector.mask
    assert not mask[50:71].any() and not mask[100:].any()
    assert mask[:50].all() and mask[71:100].all()
    def unexpected(*args):
        raise AssertionError("Cached collision detection ran again")
    monkeypatch.setattr(audit.mujoco, "mj_collision", unexpected)
    configure_start_selection(motion, robot, {**settings, "margin_frames": 20}, tail=20)
    assert not motion._start_selector.mask[40:81].any()
    positions[0, 0] = .5
    with pytest.raises(AssertionError, match="ran again"):
        configure_start_selection(motion, robot, settings)
