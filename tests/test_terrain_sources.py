"""One contact policy can use clean geometry or causal LiDAR maps at evaluation."""
import pytest
import torch
import json
from contextlib import contextmanager
import numpy as np
from types import SimpleNamespace

from test_stairs_tracking import stairs_trainer as stairs_trainer
from readable_mimic.contact_inputs import contact_command
from readable_mimic.evaluate import parse_args
from readable_mimic.lidar import LidarPerception
from readable_mimic.buffer import ReplayBuffer


def test_geometry_training_does_not_construct_a_lidar(stairs_trainer, monkeypatch):
    t = stairs_trainer
    assert t.config.terrain_source == "geometry"
    assert "terrain_map" not in t.buffer.fields
    assert "terrain_pose" not in t.buffer.fields
    assert "terrain_bias" in t.buffer.fields
    def unexpected(*args, **kwargs):
        raise AssertionError("Geometry mode must not construct a LiDAR")
    monkeypatch.setattr("readable_mimic.lidar.LidarPerception", unexpected)
    frames = torch.tensor([20, 160])
    state = t.motion.ref_state(frames)
    clean = contact_command(state, frames, t.motion)
    assert clean.shape == (2, 93)
    assert torch.isfinite(t.updates.rank_reference(frames, 2)).all()
    xi = torch.zeros(2, t.xi_dim)
    assert torch.isfinite(t.world_model.inputs(state, torch.zeros(2, 29), torch.zeros(2, 29), xi, state[4])).all()


def test_scan_noise_is_actor_only_and_bias_is_shared_over_cells(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([20, 160])
    state = t.motion.ref_state(frames)
    clean = contact_command(state, frames, t.motion)
    bias = torch.tensor([[.03], [-.02]])
    t.motion.height_scan_noise = {"uniform": 0., "episode_bias": .05}
    biased = contact_command(state, frames, t.motion, noisy=True, height_bias=bias)
    torch.testing.assert_close(biased[:, :63] - clean[:, :63], bias.expand(2, 63))
    torch.testing.assert_close(biased[:, 63:], clean[:, 63:])
    t.motion.height_scan_noise["uniform"] = .1
    noisy = contact_command(state, frames, t.motion, noisy=True, height_bias=bias)
    delta = noisy[:, :63] - clean[:, :63] - bias
    assert (delta.abs() <= .100001).all()
    assert delta.std() > .01
    xi, action = torch.zeros(2, t.xi_dim), torch.zeros(2, 29)
    a = t.updates.critic_features(state, frames, xi, clean, None, None, state[4], action)
    b = t.updates.critic_features(state, frames, xi, noisy, None, None, state[4], action)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(contact_command(state, frames, t.motion), clean)


def test_same_actor_accepts_both_sources_and_lidar_has_no_oracle_fallback(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([0, 160])
    state = t.motion.ref_state(frames)
    geometry = contact_command(state, frames, t.motion)
    history = torch.zeros(2, 5, 93)
    sensor = LidarPerception(t.robot, t.kinematics, 2, "cpu", {**t.config.lidar, "rays": 1024})
    context = sensor.update(state, torch.arange(2))
    t.motion.terrain_source = "lidar"
    with pytest.raises(ValueError, match="fallback is disabled"):
        contact_command(state, frames, t.motion)
    lidar = contact_command(state, frames, t.motion, *context)
    torch.testing.assert_close(geometry[:, 63:], lidar[:, 63:])
    assert not torch.allclose(geometry[:, :63], lidar[:, :63])
    assert t.actor(history, geometry).shape == t.actor(history, lidar).shape == (2, 29)


def test_bias_is_saved_with_replay_start_without_map_storage():
    buffer = ReplayBuffer(3, 1, "cpu", 1, 1, window_length=1, history_length=1, contact_bias=True)
    transition = {name: torch.zeros((1, *storage.shape[2:]), dtype=storage.dtype)
                  for name, storage in buffer.data.items()}
    transition["terrain_bias"].fill_(.04)
    buffer.add(transition)
    transition["terrain_bias"].zero_()
    start, _ = buffer.starts_at(torch.tensor([0]), torch.tensor([0]))
    torch.testing.assert_close(start["terrain_bias"], torch.tensor([[.04]]))
    assert "terrain_map" not in buffer.data


@pytest.mark.parametrize("source", ["geometry", "lidar"])
def test_evaluate_terrain_source_option(source):
    args = parse_args(["--checkpoint", "last.pt", "--terrain-source", source])
    assert args.terrain_source == source


def test_scan_diagnostics_exposes_unknown_outliers_without_changing_control(stairs_trainer):
    from readable_mimic.evaluate import diagnose_scan
    t = stairs_trainer
    frames = torch.tensor([0])
    state = t.motion.ref_state(frames)
    sensor = LidarPerception(t.robot, t.kinematics, 1, "cpu", {**t.config.lidar, "rays": 20000})
    context = sensor.update(state, torch.tensor([0]))
    t.motion.terrain_source = "lidar"
    command = contact_command(state, frames, t.motion, *context)
    t.actor.command_normalizer.mean[:63] = -1.
    t.actor.command_normalizer.var[:63] = .01
    history = torch.zeros(1, 5, 93)
    action = t.actor(history, command)
    saved_command, saved_action = command.clone(), action.clone()
    env = SimpleNamespace(motion=t.motion, state=lambda: state, terrain_map=context[0],
                          terrain_pose=context[1], motion_frame_index=frames)
    report = diagnose_scan(env, t.actor, history, command, action)
    assert report["unknown_cells"] > 0
    assert report["normalized_scan_abs_max"] > 20
    assert report["known_height_mae_m"] < .005
    assert report["diagnostic_only_oracle_fill_delta_vs_geometry_l2"] < 1e-4
    assert report["counterfactual_actions_applied"] is False
    torch.testing.assert_close(command, saved_command)
    torch.testing.assert_close(action, saved_action)


def test_missing_region_augmentation_preserves_targets_and_evaluation(stairs_trainer):
    t = stairs_trainer
    frames = torch.full((128,), 20, dtype=torch.long)
    state = t.motion.ref_state(frames)
    t.motion.height_scan_noise = {"uniform": 0., "episode_bias": 0., "unknown_fraction": [.25, .25]}
    clean = contact_command(state, frames, t.motion)
    masked = contact_command(state, frames, t.motion, noisy=True)
    missing = masked[:, :63] == -4
    assert .18 < float(missing.float().mean()) < .34
    torch.testing.assert_close(masked[:, :63][~missing], clean[:, :63][~missing])
    torch.testing.assert_close(masked[:, 63:], clean[:, 63:])
    torch.testing.assert_close(contact_command(state, frames, t.motion, noisy=False), clean)
    t.motion.height_scan_noise["unknown_fraction"] = [0., 0.]
    torch.testing.assert_close(contact_command(state, frames, t.motion, noisy=True), clean)
    t.motion.height_scan_noise.update(unknown_fraction=[.25, .25], unknown_probability=0.)
    torch.testing.assert_close(contact_command(state, frames, t.motion, noisy=True), clean)


def test_real_unknown_cells_keep_exact_sentinel_under_observation_noise(stairs_trainer):
    from readable_mimic.lidar import query_snapshot
    t = stairs_trainer
    frames = torch.tensor([0])
    state = t.motion.ref_state(frames)
    sensor = LidarPerception(t.robot, t.kinematics, 1, "cpu", {**t.config.lidar, "rays": 1024})
    context = sensor.update(state, torch.tensor([0]))
    _, known = query_snapshot(state, *context, shape=(9, 7))
    t.motion.terrain_source = "lidar"
    command = contact_command(state, frames, t.motion, *context, noisy=True, height_bias=torch.tensor([[.05]]))
    assert (~known).any()
    assert (command[:, :63][~known] == -4).all()


def test_missing_augmentation_compiles_with_finite_gradients(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([20, 160])
    state = list(t.motion.ref_state(frames))
    state[0] = state[0].clone().requires_grad_()
    t.motion.height_scan_noise = {"uniform": .1, "episode_bias": .05, "unknown_fraction": [.2, .4]}
    compiled = torch.compile(contact_command, backend="aot_eager", fullgraph=True)
    command = compiled(state, frames, t.motion, noisy=True, height_bias=torch.zeros(2, 1))
    assert (command[:, :63] == -4).any()
    gradient = torch.autograd.grad(command.square().sum(), state[0])[0]
    assert torch.isfinite(command).all() and torch.isfinite(gradient).all()


@pytest.mark.parametrize("source", ["geometry", "lidar"])
def test_real_evaluate_same_geometry_checkpoint_with_both_sources(stairs_trainer, tmp_path, monkeypatch, source):
    gs = pytest.importorskip("genesis")
    from readable_mimic import evaluate
    import readable_mimic.render_genesis as render_module
    t = stairs_trainer
    checkpoint = tmp_path / "last.pt"
    t.save(checkpoint)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(vars(t.config)), encoding="utf-8")
    observed = []
    original_env = evaluate.TrackingEnv
    def capture_env(*args, **kwargs):
        env = original_env(*args, **kwargs)
        observed.append(env)
        return env
    class Renderer:
        def __init__(self, robot):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        @contextmanager
        def video_writer(self, path, fps):
            yield self
        def append_data(self, frame):
            assert frame.shape == (8, 8, 3)
        def render(self, state, ghost):
            return np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(evaluate, "TrackingEnv", capture_env)
    monkeypatch.setattr(render_module, "GenesisRenderer", Renderer)
    try:
        evaluate.main(["--config", str(config), "--checkpoint", str(checkpoint),
                       "--terrain-source", source, "--start-frame", "0", "--duration", ".04",
                       "--scan-diagnostics",
                       "--output-dir", str(tmp_path / "videos")])
        env = observed[0]
        assert (env.perception is not None) == (source == "lidar")
        assert (env.terrain_bias == 0).all()
        report = json.loads((tmp_path / "videos" / f"reference.{source}.json").read_text())
        assert report["terrain_source"] == source
        assert report["initial_scan"]["counterfactual_actions_applied"] is False
    finally:
        if gs._initialized:
            gs.destroy()
