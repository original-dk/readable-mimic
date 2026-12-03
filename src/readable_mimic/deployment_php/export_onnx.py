"""Export a frozen Actor decoder + PHP FuncEncoder to a single reference-free ONNX bundle."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from readable_mimic.actor import load_actor
from readable_mimic.config import load_config
from readable_mimic.data_transforms import compute_observation_dim
from readable_mimic.func_encoder import FuncEncoder, GOAL_RADIUS_M, HEIGHT_SCAN_SHAPE
from readable_mimic.robot import get_robot


class PhpPolicy(nn.Module):
    def __init__(self, actor, func_encoder):
        super().__init__()
        self.actor = actor
        self.func_encoder = func_encoder

    def forward(self, observation_history, goal, height_scan):
        latent = self.func_encoder(observation_history, goal, height_scan)
        return self.actor.decode(observation_history, latent).clamp(-20.0, 20.0)


def export_php_policy(checkpoint_path, func_encoder_path, config_path, output_path):
    config = load_config(config_path, restore_training_config=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_config = checkpoint["config"]
    robot = get_robot(actor_config["robot"])
    actor = load_actor(checkpoint, robot, "cpu").eval()
    if actor.ref_joint_pos_offset is not None:
        raise ValueError("PHP FuncEncoder export requires an Actor with pi_ref_skip=false")

    saved = torch.load(func_encoder_path, map_location="cpu", weights_only=True)
    func_encoder = FuncEncoder(**saved["architecture"]).eval()
    func_encoder.load_state_dict(saved["func_encoder"])
    policy = PhpPolicy(actor, func_encoder).eval()

    observation_dim = compute_observation_dim(robot.num_joints)
    history_length = actor_config["hist"]
    scan_dim = math.prod(HEIGHT_SCAN_SHAPE)

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    history = torch.randn(1, history_length, observation_dim)
    goal = torch.randn(1, 3)
    scan = torch.randn(1, scan_dim)
    torch.onnx.export(
        policy,
        (history, goal, scan),
        str(output),
        input_names=["observation_history", "goal", "height_scan"],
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
        h = torch.randn(history.shape, generator=generator)
        g = torch.randn(goal.shape, generator=generator)
        s = torch.randn(scan.shape, generator=generator)
        with torch.no_grad():
            expected = policy(h, g, s).numpy()
        actual = session.run(
            ["action"], {"observation_history": h.numpy(), "goal": g.numpy(), "height_scan": s.numpy()}
        )[0]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)

    try:
        mjcf_path = os.path.relpath(robot.mjcf_path, output.parent)
    except ValueError:
        mjcf_path = str(Path(robot.mjcf_path).resolve())

    metadata = {
        "format_version": 1,
        "policy_type": "php_func_encoder",
        "robot": robot.name,
        "mjcf_path": mjcf_path,
        "joint_names": list(robot.joint_names),
        "history_length": history_length,
        "observation_dim": observation_dim,
        "height_scan_shape": list(HEIGHT_SCAN_SHAPE),
        "goal_radius_m": GOAL_RADIUS_M,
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
        "termination_tilt_threshold": config.reward["termination_tilt_threshold"],
        "standing_base_height": 0.78,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported {output}; ONNX Runtime matches PyTorch on 3 input batches.")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Frozen motion policy checkpoint")
    parser.add_argument("--func-encoder", required=True, help="Trained PHP FuncEncoder checkpoint")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output", default="exports/php_policy.onnx")
    args = parser.parse_args(argv)
    export_php_policy(args.checkpoint, args.func_encoder, args.config, args.output)


if __name__ == "__main__":
    main()
