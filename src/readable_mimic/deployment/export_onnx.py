"""Export checkpoint Actor, frozen normalizers, motion reference and deployment settings."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from readable_mimic.actor import Actor, actor_kwargs
from readable_mimic.data_transforms import compute_observation_dim, compute_command_dim
from readable_mimic.config import load_config
from readable_mimic.kinematics import Kinematics
from readable_mimic.motion import ReferenceMotion
from readable_mimic.robot import get_robot


def export_policy(checkpoint_path, config_path, output_path):
    config = load_config(config_path, restore_training_config=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_config = checkpoint["config"]
    from readable_mimic.terrain import configure_scene
    robot = configure_scene(get_robot(actor_config["robot"]), config)
    num_joints = robot.num_joints
    observation_dim = compute_observation_dim(num_joints)
    contact_conditioned = actor_config.get("policy_command", "motion") == "contact"
    command_dim = compute_command_dim(num_joints, actor_config["goal_frames"], contact_conditioned)
    actor = Actor(
        observation_dim,
        command_dim,
        num_joints,
        history_length=actor_config["hist"],
        encoder_hidden_dims=tuple(map(int, actor_config["enc_hidden"].split(","))),
        decoder_hidden_dims=tuple(map(int, actor_config["dec_hidden"].split(","))),
        **actor_kwargs(actor_config, robot),
    ).eval()
    average = checkpoint.get("actor_average")
    use_average = average is not None and int(average["n_averaged"]) > 0
    weights = (
        {name.removeprefix("module."): value for name, value in average.items() if name.startswith("module.")}
        if use_average
        else checkpoint["actor"]
    )
    actor.load_state_dict(weights)
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    history = torch.randn(1, actor_config["hist"], observation_dim)
    command = torch.randn(1, command_dim)
    torch.onnx.export(
        actor,
        (history, command),
        str(output),
        input_names=["observation_history", "command"],
        output_names=["action"],
        opset_version=18,
        dynamo=True,
        verbose=False,
        external_data=False,
    )
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        history = torch.randn(history.shape, generator=generator)
        command = torch.randn(command.shape, generator=generator)
        with torch.no_grad():
            expected = actor(history, command).numpy()
        actual = session.run(
            ["action"], {"observation_history": history.numpy(), "command": command.numpy()}
        )[0]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
    print("Actor verified; preparing motion reference...", flush=True)
    motion = ReferenceMotion.from_dir(config.motion_dir, robot, Kinematics(robot, "cpu"), "cpu")
    from readable_mimic.contact_inputs import attach_contact_inputs
    config.policy_command = actor_config.get("policy_command", "motion")
    config.lidar = actor_config.get("lidar", {})
    config.terrain_source = actor_config.get("terrain_source", "geometry")
    config.height_scan_noise = actor_config.get("height_scan_noise", {"uniform": .1, "episode_bias": .05})
    config.contact_goal_lookahead_s = actor_config.get("contact_goal_lookahead_s", 1.)
    attach_contact_inputs(motion, robot, config)
    motion_path = output.with_suffix(".motion.npz")
    frames = torch.arange(len(motion.base_pos_w))
    state = motion.ref_state(frames)
    world_to_base = state[1].transpose(-1, -2)
    arrays = dict(zip(
        ("base_pos_w", "base_rot_mat_w", "base_lin_vel_w", "base_ang_vel_w", "joint_pos", "joint_vel"),
        (value.numpy() for value in state),
    ))
    arrays["base_lin_vel"] = (world_to_base @ state[2].unsqueeze(-1)).squeeze(-1).numpy()
    arrays["base_ang_vel"] = (world_to_base @ state[3].unsqueeze(-1)).squeeze(-1).numpy()
    if contact_conditioned:
        arrays["contact_targets"] = motion.contact_targets.numpy()
        arrays["target_valid"] = motion.contact_valid.numpy()
    np.savez_compressed(
        motion_path, names=np.array(motion.names), clip_start=motion.clip_start.numpy(),
        clip_end=motion.clip_end.numpy(), **arrays,
    )
    try:
        mjcf_path = os.path.relpath(robot.mjcf_path, output.parent)
    except ValueError:  # Windows exports can reside on a different drive.
        mjcf_path = str(Path(robot.mjcf_path).resolve())
    metadata = {
        "format_version": 1,
        "robot": robot.name,
        "terrain_boxes": list(robot.terrain_boxes),
        "policy_command": actor_config.get("policy_command", "motion"),
        "terrain_source": actor_config.get("terrain_source", "geometry") if contact_conditioned else "none",
        "lidar": actor_config.get("lidar", {}),
        "contact_goal_lookahead_s": actor_config.get("contact_goal_lookahead_s", 1.),
        "actor_weights": "ema" if use_average else "actor",
        "mjcf_path": mjcf_path,
        "motion_file": motion_path.name,
        "joint_names": list(robot.joint_names),
        "history_length": actor_config["hist"],
        "command_frames": actor_config["goal_frames"],
        "observation_dim": observation_dim,
        "default_joint_pos": robot.default_joint_pos_list(),
        "action_scale": robot.action_scale_list(),
        "joint_stiffness": [robot.joint_stiffness[name] for name in robot.joint_names],
        "joint_damping": [robot.joint_damping[name] for name in robot.joint_names],
        "joint_effort_limit": [robot.joint_effort_limit[name] for name in robot.joint_names],
        "joint_armature": [robot.joint_armature[name] for name in robot.joint_names],
        "control_dt": 0.02,
        "decimation": 4,
        "center_of_mass_body": robot.center_of_mass_body,
        "friction": 1.0,
        "action_delay_max_ms": actor_config.get("domain_randomization", {}).get("action_delay_max_ms", 0.0),
        "kp_scale": 1.0,
        "kd_scale": 1.0,
        "simulation": config.simulation,
        "termination_height_threshold": config.reward["termination_height_threshold"],
        "termination_tilt_threshold": config.reward["termination_tilt_threshold"],
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported {output}; ONNX Runtime matches PyTorch on 3 input batches.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output", default="exports/policy.onnx")
    args = parser.parse_args()
    export_policy(args.checkpoint, args.config, args.output)


if __name__ == "__main__":
    main()
