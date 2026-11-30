"""One JSON file is the source of experiment configuration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace


@dataclass(frozen=True)
class ObservationNoiseConfig:
    joint_pos_noise: float = 0.01
    joint_vel_noise: float = 0.5
    base_ang_vel_noise: float = 0.2
    projected_gravity_noise: float = 0.05
    ref_base_rot_noise: float = 0.05


def load_config(path="config.json", resume=None, *, restore_training_config=True):
    path = Path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    values.setdefault("grad_optimization", {})
    values.setdefault("scene_path", None)
    values.setdefault("terrain_manifest", None)
    if not isinstance(values.get("self_collision_reset", {}), dict):
        raise ValueError("self_collision_reset must be an object")
    values["self_collision_reset"] = {"enabled": False, "threshold_mm": 1.0, "margin_frames": 50,
                                      **values.get("self_collision_reset", {})}
    collision_reset = values["self_collision_reset"]
    if (set(collision_reset) != {"enabled", "threshold_mm", "margin_frames"}
            or type(collision_reset["enabled"]) is not bool
            or not isinstance(collision_reset["threshold_mm"], (int, float))
            or not math.isfinite(collision_reset["threshold_mm"]) or collision_reset["threshold_mm"] < 0
            or type(collision_reset["margin_frames"]) is not int or collision_reset["margin_frames"] < 0):
        raise ValueError("Invalid self_collision_reset enabled/threshold_mm/margin_frames")
    values.setdefault("policy_command", "motion")
    values.setdefault("lidar", {})
    values.setdefault("terrain_source", "geometry" if values["policy_command"] == "contact" else "none")
    values.setdefault("height_scan_noise", {"uniform": .1, "episode_bias": .05})
    values.setdefault("contact_goal_lookahead_s", 1.0)
    values.setdefault("resume", None)
    values.setdefault("failure_reset_fraction", values.get("fail_reset", 0.0))
    values.setdefault("profile_speed", False)
    values.setdefault("compile_world_model", True)
    values.setdefault("compile_actor", True)
    values.setdefault("compile_actor_step", values["compile_actor"])
    values.setdefault("allow_tf32", True)
    values.setdefault("simulator", "mujoco")
    values.setdefault(
        "genesis",
        {
            "enable_self_collision": False,
            "enable_adjacent_collision": False,
            "enable_mujoco_compatibility": True,
            "use_hibernation": False,
        },
    )
    if resume is not None:
        values["resume"] = str(Path(resume).resolve())
    motion_directories = values["motion_dir"]
    if isinstance(motion_directories, list):
        if not motion_directories or any(not isinstance(item, str) or not item.strip() for item in motion_directories):
            raise ValueError("motion_dir must contain at least one nonempty directory")
        values["motion_dir"] = [str((path.parent / item).resolve()) for item in motion_directories]
    elif isinstance(motion_directories, str) and motion_directories.strip():
        values["motion_dir"] = str((path.parent / motion_directories).resolve())
    else:
        raise ValueError("motion_dir must be a directory string or a nonempty list of directories")
    for key in ("log_dir", "resume", "scene_path", "terrain_manifest"):
        if values[key] is not None:
            values[key] = str((path.parent / values[key]).resolve())
    if restore_training_config and values["resume"] is not None:
        import torch

        checkpoint = torch.load(values["resume"], map_location="cpu", weights_only=False)
        saved_config = checkpoint["config"]
        if values["policy_command"] != saved_config.get("policy_command", "motion"):
            raise ValueError("Cannot resume a different policy_command input format; start a new training run")
        runtime_fields = (
            "device",
            "num_threads",
            "motion_dir",
            "terrain_manifest",
            "self_collision_reset",
            "scene_path",
            "terrain_source",
            "height_scan_noise",
            "failure_reset_fraction",
            "log_dir",
            "resume",
            "iterations",
            "ckpt_every",
            "ckpt_minutes",
            "max_hours",
            "log_every",
            "profile_speed",
            "compile_world_model",
            "compile_actor",
            "compile_actor_step",
            "allow_tf32",
            "simulator",
            "genesis",
        )
        runtime_config = {name: values[name] for name in runtime_fields}
        values = {**values, **saved_config, **runtime_config}
        # Older checkpoints resume their original update rule.
        values["grad_optimization"] = saved_config.get("grad_optimization", {})
    if values["policy_command"] not in ("motion", "contact"):
        raise ValueError("policy_command must be motion or contact")
    if values["policy_command"] == "contact":
        from .lidar import LidarConfig
        LidarConfig(**values["lidar"])
        if values["terrain_source"] not in ("geometry", "lidar"):
            raise ValueError("Contact policies require terrain_source=geometry or lidar")
    if values["terrain_manifest"] and (values["policy_command"] != "contact" or values["terrain_source"] != "geometry" or values["simulator"] != "genesis"):
        raise ValueError("Multi-terrain manifests currently require contact policies, geometry scans and Genesis")
    if values["policy_command"] == "contact":
        noise = values["height_scan_noise"]
        required = {"uniform", "episode_bias"}
        if not required <= set(noise) or set(noise) - required - {"unknown_fraction", "unknown_probability"} or any(not math.isfinite(noise[k]) or noise[k] < 0 for k in required):
            raise ValueError("height_scan_noise requires nonnegative finite uniform and episode_bias")
        bounds = noise.get("unknown_fraction", (0., 0.))
        if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 <= bounds[0] <= bounds[1] < 1:
            raise ValueError("height_scan_noise.unknown_fraction must be [min,max] within [0,1)")
        probability = noise.get("unknown_probability", 1.)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("height_scan_noise.unknown_probability must be within [0,1]")
    if not .5 <= values["contact_goal_lookahead_s"] <= 1.5:
        raise ValueError("contact_goal_lookahead_s must be in [0.5, 1.5]")
    config = SimpleNamespace(**values)
    from .grad_optimization import GradientOptimizationConfig
    gradient_config = GradientOptimizationConfig(**config.grad_optimization)
    if gradient_config.model_resets and config.failure_reset_fraction:
        raise ValueError("Choose model-ranked resets or failure_reset_fraction")

    assert config.simulator in ("mujoco", "genesis"), "simulator must be mujoco or genesis"
    assert config.amp == "none", "Only FP32 is supported."
    if not 0 <= config.failure_reset_fraction <= 1:
        raise ValueError("failure_reset_fraction must be in [0, 1]")
    assert config.warmup_steps >= config.wm_window
    assert config.buffer_steps >= config.warmup_steps
    assert config.horizon * config.pi_batch >= config.critic_minibatches
    assert config.utd > 0
    assert config.pi_ema > 0 and config.pi_ema < 1
    assert config.simulation["control_dt"] == 0.02 and config.simulation["decimation"] == 4, (
        "Reference resampling uses 50 Hz and four physics substeps."
    )
    assert config.ckpt_every > 0 and config.log_every > 0
    assert config.critic_epochs > 0 and config.wm_batches > 0
    assert 0 <= config.wm_mirror <= 1
    return config
