import json
import math
import numpy as np
import pytest
import torch

from readable_mimic.actor import Actor
from readable_mimic.data_transforms import compute_command_dim, compute_observation_dim
from readable_mimic.deployment_php.inputs import fill_unknown_scan as np_fill_unknown_scan
from readable_mimic.deployment_php.inputs import goal_command as np_goal_command
from readable_mimic.deployment_php.inputs import height_scan_boxes as np_height_scan
from readable_mimic.deployment_php.terrains import build_steps_course, parse_waypoints, preset_course
from readable_mimic.func_encoder import FuncEncoder, goal_command as torch_goal_command
from readable_mimic.lidar import fill_unknown_scan as torch_fill_unknown_scan
from readable_mimic.robot import get_robot
from readable_mimic.terrain import height_scan as torch_height_scan


def test_numpy_inputs_match_torch_implementations():
    yaw = 0.4
    rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                    [math.sin(yaw), math.cos(yaw), 0.0],
                    [0.0, 0.0, 1.0]], dtype=np.float32)
    pos = np.array([1.2, -0.3, 0.78], dtype=np.float32)
    target_xy = np.array([2.5, 0.4], dtype=np.float32)
    target_yaw = -0.2
    target_rot = np.array([[math.cos(target_yaw), -math.sin(target_yaw), 0.0],
                           [math.sin(target_yaw), math.cos(target_yaw), 0.0],
                           [0.0, 0.0, 1.0]], dtype=np.float32)

    actual_goal = np_goal_command(pos, rot, target_xy, target_yaw)
    expected_goal = torch_goal_command(
        torch.tensor(pos)[None], torch.tensor(rot)[None],
        torch.tensor([2.5, 0.4, 0.78])[None], torch.tensor(target_rot)[None],
    )[0].numpy()
    np.testing.assert_allclose(actual_goal, expected_goal, atol=1e-5)

    boxes = [(1.6, -0.1, 0.25, 0.5, 0.6, 0.25)]
    actual_scan = np_height_scan(pos, rot, boxes)
    expected_scan = torch_height_scan((torch.tensor(pos)[None], torch.tensor(rot)[None]), boxes)[0].numpy()
    np.testing.assert_allclose(actual_scan, expected_scan, atol=1e-5)

    known = np.zeros(187, dtype=bool)
    known[10 * 11 + 5] = True
    known[11 * 11 + 5] = True
    raw = np.full(187, -4.0, dtype=np.float32)
    raw[10 * 11 + 5] = -0.78
    raw[11 * 11 + 5] = -0.28
    actual_fill = np_fill_unknown_scan(raw, known, pos[2])
    expected_fill = torch_fill_unknown_scan(
        torch.tensor(raw)[None], torch.tensor(known)[None], (torch.tensor(pos)[None],),
    )[0].numpy()
    np.testing.assert_allclose(actual_fill, expected_fill, atol=1e-6)


def test_terrains_and_waypoints_builders():
    course = preset_course("parkour_course")
    assert len(course["boxes"]) == 3
    assert len(course["waypoints"]) == 6
    custom = build_steps_course([0.3, 0.5, 0.7], spacing=1.2)
    assert len(custom["boxes"]) == 3
    assert [round(b[5] * 2, 2) for b in custom["boxes"]] == [0.3, 0.5, 0.7]
    wps = parse_waypoints("1.0, 0.0; 2.5, -0.5, 0.4")
    assert wps == [[1.0, 0.0, 0.0], [2.5, -0.5, 0.4]]


def test_export_and_reference_free_mujoco_playback(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from readable_mimic.deployment_php.export_onnx import export_php_policy
    from readable_mimic.deployment_php.play_mujoco import play
    robot = get_robot("g1")
    obs_dim = compute_observation_dim(robot.num_joints)
    cmd_dim = compute_command_dim(robot.num_joints, 10)
    actor = Actor(
        obs_dim, cmd_dim, robot.num_joints, history_length=5,
        encoder_hidden_dims=(32,), decoder_hidden_dims=(32,),
    )
    ckpt_path = tmp_path / "actor.pt"
    torch.save({
        "config": {
            "robot": "g1",
            "hist": 5,
            "goal_frames": 10,
            "enc_hidden": "32",
            "dec_hidden": "32",
            "pi_ref_skip": False,
            "domain_randomization": {"action_delay_max_ms": 0.0},
        },
        "actor": actor.state_dict(),
    }, ckpt_path)

    arch = {"observation_dim": obs_dim, "history_length": 5, "hidden_dims": (32,), "embed_dim": 16}
    encoder = FuncEncoder(**arch)
    enc_path = tmp_path / "func_encoder.pt"
    torch.save({"func_encoder": encoder.state_dict(), "architecture": arch}, enc_path)

    onnx_path = tmp_path / "php_policy.onnx"
    export_php_policy(ckpt_path, enc_path, "config.json", onnx_path)
    assert onnx_path.is_file()
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["policy_type"] == "php_func_encoder"
    assert meta["height_scan_shape"] == [17, 11]

    # Play unseen 0.5 m step with geometry and with lidar + fill
    s_geom = play(onnx_path, course="step_0.5m", terrain_source="geometry", duration=0.10, headless=True)
    assert s_geom["course"] == "step_0.5m" and s_geom["steps"] > 0
    s_lidar = play(
        onnx_path, step_heights="0.35,0.55", step_spacing=1.0,
        waypoints="1.5,0,0;3.0,0.2,0.1", terrain_source="lidar", lidar_fill=True,
        duration=0.10, headless=True,
    )
    assert s_lidar["course"] == "custom_steps" and s_lidar["lidar_fill"] is True and s_lidar["steps"] > 0
