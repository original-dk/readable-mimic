"""Terrain/contact coordinate parity and differentiable imagined policy inputs."""
import json
import numpy as np
import pytest
import torch

from test_stairs_tracking import stairs_trainer as stairs_trainer
from readable_mimic import data_transforms as transforms
from readable_mimic.contact_inputs import contact_command
from readable_mimic.deployment.inputs import compute_command as numpy_command
from readable_mimic.rotations import so3_exp
from readable_mimic.lidar import LidarPerception, query_snapshot


def sense(t, state):
    sensor = LidarPerception(t.robot, t.kinematics, len(state[0]), "cpu", {**t.config.lidar, "rays": 2048})
    return sensor.update(state, torch.arange(len(state[0])))


def test_contact_command_matches_numpy_at_displaced_rotated_pose(stairs_trainer):
    t = stairs_trainer
    frames = torch.arange(t.motion.num_frames)
    reference = t.motion.ref_state(frames)
    archive = dict(base_pos_w=reference[0].numpy(), base_rot_mat_w=reference[1].numpy(),
                   contact_targets=t.motion.contact_targets.numpy(), target_valid=t.motion.contact_valid.numpy())
    settings = dict(policy_command="contact", terrain_source=t.motion.terrain_source, terrain_boxes=t.robot.terrain_boxes, contact_goal_lookahead_s=1.)
    for frame in (0, 150, 300, 435):
        state = list(t.motion.ref_state(torch.tensor([frame])))
        state[0] = state[0] + torch.tensor([[.023, -.041, .012]])
        state[1] = so3_exp(torch.tensor([[.1, -.2, .7]]))
        context = sense(t, state)
        expected = contact_command(state, torch.tensor([frame]), t.motion, *context)
        actual = numpy_command(archive, frame, 435, 10, settings=settings,
                               base_pos=state[0][0].numpy(), base_rotation=state[1][0].numpy(),
                               terrain_scan=query_snapshot(state, *context, shape=(9, 7))[0][0].numpy())
        np.testing.assert_allclose(actual, expected.numpy(), atol=2e-6)


def test_terrain_and_targets_update_with_pose_and_have_finite_gradients(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([20, 160])
    state = list(t.motion.ref_state(frames))
    state[0] = state[0].clone().requires_grad_()
    state[1] = state[1].clone().requires_grad_()
    context = sense(t, state)
    command = contact_command(state, frames, t.motion, *context)
    assert command.shape == (2, 93)
    shifted = list(state)
    shifted[0] = state[0] + torch.tensor([[.5, 0., .1]])
    updated = contact_command(shifted, frames, t.motion, *context)
    assert not torch.allclose(command[:, :63], updated[:, :63])
    assert not torch.allclose(command[:, 63:], updated[:, 63:])
    gradients = torch.autograd.grad(command.square().sum(), (state[0], state[1]))
    assert all(torch.isfinite(g).all() for g in gradients)
    # No data from future reference joint angles is exposed in the policy command.
    saved = t.motion.compact_state.clone()
    t.motion.compact_state[:, 10:] = 100
    torch.testing.assert_close(command, contact_command(state, frames, t.motion, *context))
    t.motion.compact_state.copy_(saved)


def test_contact_critic_dimensions_and_previous_action(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([20, 160])
    state = t.motion.ref_state(frames)
    action = torch.zeros(2, 29)
    xi = torch.zeros(2, t.xi_dim)
    previous_target = state[4]
    context = sense(t, state)
    command = contact_command(state, frames, t.motion, *context)
    features = t.updates.critic_features(state, frames, xi, command, None, None, previous_target, action, *context)
    assert features.shape == (2, 383 + t.xi_dim + 29)
    changed = t.updates.critic_features(state, frames, xi, command, None, None, previous_target, action + 1, *context)
    torch.testing.assert_close(changed[:, 64:93] - features[:, 64:93], torch.ones(2, 29))
    assert t.world_model.input_dim == 316 + t.xi_dim
    compiled = torch.compile(t.updates.critic_features, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(compiled(state, frames, xi, command, None, None, previous_target, action, *context), features)


def test_imagined_step_requeries_inputs_and_compiles(stairs_trainer):
    t = stairs_trainer
    frames = torch.tensor([20, 160])
    state = t.motion.ref_state(frames)
    action = torch.zeros(2, 29)
    xi = t.xi_center.expand(2, -1)
    observation = transforms.compute_observation(state, action, xi, frames, t.motion, t.default_joint_pos)
    history = transforms.compute_observation_history(observation, 5)
    context = sense(t, state)
    command = contact_command(state, frames, t.motion, *context)
    compiled = torch.compile(t.updates.imagine_step, backend="aot_eager", fullgraph=True)
    results = []
    for step in (t.updates.imagine_step, compiled):
        differentiable = list(state)
        differentiable[0] = state[0].clone().requires_grad_()
        result = step(differentiable, history, action, frames, xi, torch.zeros_like(xi), command,
                      noisy=False, previous_target=state[4], terrain_map=context[0], terrain_pose=context[1])
        expected_command = contact_command(result[0], frames + 1, t.motion, *context)
        torch.testing.assert_close(result[-1], expected_command)
        gradient = torch.autograd.grad(result[-1].square().sum(), differentiable[0])[0]
        assert torch.isfinite(gradient).all()
        results.append((result[-1], gradient))
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])


def test_relabelled_contacts_are_on_current_surfaces(stairs_trainer):
    t = stairs_trainer
    with np.load(t.motion.files[0]) as archive:
        flags, points = archive["contact_flags"], archive["contact_positions"]
        assert not flags[:, 2:].any()
        active = points[flags]
        distance = np.abs(active[:, 2])
        for box in t.robot.terrain_boxes:
            q = np.abs(active - np.array(box[:3])) - np.array(box[3:])
            signed = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
            distance = np.minimum(distance, np.abs(signed))
        assert distance.max() < 1e-4


def test_contact_export_and_headless_play(stairs_trainer, tmp_path):
    pytest.importorskip("onnxruntime")
    from readable_mimic.deployment.export_onnx import export_policy
    from readable_mimic.deployment.play_mujoco import play
    t = stairs_trainer
    checkpoint = tmp_path / "last.pt"
    t.save(checkpoint)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(vars(t.config)), encoding="utf-8")
    output = export_policy(checkpoint, config_path, tmp_path / "contact.onnx")
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["policy_command"] == "contact"
    with np.load(output.with_suffix(".motion.npz")) as archive:
        assert archive["contact_targets"].shape == (436, 9, 3)
    # Real native playback verifies loading the exported contact arrays and computing inputs.
    for source in ("geometry", "lidar"):
        summaries = play(output, duration=.04, headless=True, terrain_source=source)
        assert summaries[0]["terrain_source"] == source
