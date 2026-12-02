"""Render random-start Actor rollouts to MP4, with an optional base-following ref ghost."""

import os
import sys
import imageio.v2 as imageio
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import mujoco
import numpy as np
import torch
from . import data_transforms as transforms
from .actor import load_actor
from .actor import select_actor_weights as select_actor_weights
from .config import load_config
from .sim import CONTROL_DT, DomainRandomizationConfig
from .env import TrackingEnv
from .fixed_dr import load_dr
from .func_encoder import FuncEncoder, HEIGHT_SCAN_SHAPE, reference_goal_command
from .kinematics import Kinematics
from .motion import ReferenceMotion
from .robot import get_robot
from .task import MAX_STEP_REWARD, RewardConfig, TrackingTask
from .rotations import mat_to_quat
from .terrain import height_scan

if sys.platform.startswith("linux") and (not os.environ.get("DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--ckpt", required=True)
    parser.add_argument("--func-encoder", help="Use a supervised task encoder with this checkpoint's frozen decoder.")
    parser.add_argument("--terrain-source", choices=("geometry", "lidar"), default="geometry",
                        help="Source of the func encoder's 17×11 height scan.")
    parser.add_argument("--lidar-fill", action="store_true",
                        help="Fill unknown LiDAR cells with iterative 3×3 minimum propagation.")
    parser.add_argument("--output-dir", default="videos", help="One MP4 per selected trajectory.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--dr", help="Fixed DR JSON, shared with deployment playback.")
    parser.add_argument("--motion-dir", help="Override the reference motion directory in the config.")
    parser.add_argument("--terrain-variant", type=int, default=None,
                        help="PHP paired terrain variant (0-9); relabel reference contacts without modifying training data.")
    parser.add_argument("--motions", default="all", help="Exact clip names separated by | (quote the list).")
    parser.add_argument("--duration", type=float, default=30.0, help="Playback seconds per selected clip.")
    parser.add_argument(
        "--ghost-base",
        choices=("follow", "reference"),
        default="follow",
        help="follow: align ghost xy/yaw to robot; reference: retain the ref world trajectory.",
    )
    parser.add_argument(
        "--start-frame", type=int,
        help="Start each reset at this zero-based reference frame (50 Hz) within each clip. Default: random.",
    )
    parser.add_argument("--seed", type=int, default=0)
    if argv is None:
        arguments = parser.parse_args()
    else:
        arguments = parser.parse_args(argv)
    if not math.isfinite(arguments.duration) or arguments.duration <= 0:
        parser.error("--duration must be finite and positive")
    if arguments.terrain_variant is not None and arguments.terrain_variant < 0:
        parser.error("--terrain-variant must be nonnegative")
    if arguments.terrain_source == "lidar" and not arguments.func_encoder:
        parser.error("--terrain-source lidar requires --func-encoder")
    return arguments


def select_motion_indices(names, requested_motions):
    if requested_motions == "all":
        return list(range(len(names)))
    requested_names = []
    for value in requested_motions.split("|"):
        name = Path(value.strip()).name
        # PHP clip names contain decimal durations (e.g. walk0.5s). Strip only
        # actual motion-file extensions; Path.stem truncates extensionless names.
        suffix = Path(name).suffix
        if name not in names and suffix.lower() in (".npz", ".csv"):
            name = name[:-len(suffix)]
        requested_names.append(name)
    unknown = [name for name in requested_names if name not in names]
    if unknown:
        raise ValueError(f"Unknown motion names: {unknown}. Available: {' | '.join(names)}")
    return [names.index(name) for name in requested_names]


def load_evaluation_motion(motion_dir, robot, kinematics, device, requested_motions, *, files=None, loader=None):
    if files is None:
        files = ReferenceMotion.find_files(motion_dir, robot)
    indices = select_motion_indices([Path(path).stem for path in files], requested_motions)
    return ReferenceMotion([files[index] for index in indices], kinematics, device, loader or robot.load_motion)


def sample_start_frame(motion, clip_index, start_frame=None):
    clip_start = int(motion.clip_start[clip_index])
    clip_end = int(motion.clip_end[clip_index])
    last_start_frame = clip_end - clip_start - 1
    if last_start_frame < 0:
        raise ValueError(f"Motion {motion.names[clip_index]} has fewer than two frames.")
    if start_frame is None:
        return torch.randint(clip_start, clip_end, (1,), device=motion.device)
    if not 0 <= start_frame <= last_start_frame:
        raise ValueError(
            f"{motion.names[clip_index]}: --start-frame {start_frame} outside valid range 0..{last_start_frame}"
        )
    return torch.tensor([clip_start + start_frame], device=motion.device)


class GhostOverlay:
    """Visual geoms only: the ghost never enters the physics model."""

    def __init__(self, model, base_qpos_indices, joint_qpos_indices, robot_geom_indices):
        self.model = model
        self.data = mujoco.MjData(model)
        self.base_qpos_indices = np.asarray(base_qpos_indices, dtype=int)
        self.joint_qpos_indices = np.asarray(joint_qpos_indices, dtype=int)
        self.robot_geom_indices = set(np.asarray(robot_geom_indices, dtype=int).reshape(-1).tolist())
        self.scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 32)
        self.options = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.perturbation = mujoco.MjvPerturb()

    def update(self, user_scene, robot_qpos, ghost_pose, append=False):
        base_pos_w, base_rot_mat_w, joint_pos = ghost_pose
        base_quat_w = mat_to_quat(base_rot_mat_w)
        self.data.qpos[:] = robot_qpos
        self.data.qpos[self.base_qpos_indices] = (
            torch.cat((base_pos_w, base_quat_w), -1).cpu().numpy().reshape(-1)
        )
        self.data.qpos[self.joint_qpos_indices] = joint_pos.cpu().numpy().reshape(-1)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.options,
            self.perturbation,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        if not append:
            user_scene.ngeom = 0
        for geom_index in range(self.scene.ngeom):
            source = self.scene.geoms[geom_index]
            if source.objtype != mujoco.mjtObj.mjOBJ_GEOM or source.objid not in self.robot_geom_indices:
                continue
            if user_scene.ngeom >= user_scene.maxgeom:
                raise RuntimeError("Viewer ghost geometry capacity exceeded.")
            target = user_scene.geoms[user_scene.ngeom]
            mujoco.mjv_initGeom(
                target,
                source.type,
                source.size.astype(np.float64),
                source.pos.astype(np.float64),
                source.mat.astype(np.float64).reshape(9),
                np.array([0.2, 0.65, 1.0, 0.3], dtype=np.float32),
            )
            target.dataid = source.dataid
            target.modelrbound = source.modelrbound
            target.matid = -1
            target.emission = 0.3
            target.transparent = True
            user_scene.ngeom += 1


@torch.no_grad()
def render_motion(
    env,
    actor,
    motion,
    clip_index,
    history_length,
    command_frames,
    duration,
    renderer,
    render_data,
    ghost,
    follow_base,
    output_path,
    native_renderer=None,
    start_frame=None,
    func_encoder=None,
    lidar=None,
    lidar_fill=False,
):
    command_frame_offsets = torch.arange(1, command_frames + 1, device=env.device)
    env_indices = torch.tensor([0], device=env.device)
    env.reset(env_indices, sample_start_frame(motion, clip_index, start_frame))
    history = transforms.compute_observation_history(env.observe(), history_length)
    camera = mujoco.MjvCamera()
    camera.distance = 3.0
    camera.azimuth = 135.0
    camera.elevation = -15.0
    steps = math.ceil(duration / CONTROL_DT)
    writer_context = (
        imageio.get_writer(
            str(output_path),
            fps=round(1 / CONTROL_DT),
            codec="libx264",
            macro_block_size=1,
            pixelformat="yuv420p",
        )
        if native_renderer is None
        else native_renderer.video_writer(output_path, round(1 / CONTROL_DT))
    )
    reward_sum = torch.zeros((), device=env.device)
    known_sum = torch.zeros_like(reward_sum)
    lidar_reset = True
    completed_returns = []
    failures = []
    clip_start = int(motion.clip_start[clip_index])
    with writer_context as writer:
        for step_index in range(steps):
            if func_encoder is None:
                command = transforms.compute_command(env.motion_frame_index, command_frame_offsets, motion)
                action = actor(history, command)
            else:
                state = env.state()
                goal = reference_goal_command(state, env.motion_frame_index, motion)
                if lidar is None:
                    scan = height_scan(state, env.robot_description.terrain_boxes, HEIGHT_SCAN_SHAPE)
                else:
                    scan, known = lidar.scan(state, reset=lidar_reset)
                    known_sum += known.float().mean()
                    if lidar_fill:
                        from .lidar import fill_unknown_scan

                        scan = fill_unknown_scan(scan, known, state)
                    lidar_reset = False
                action = actor.decode(history, func_encoder(history, goal, scan)).clamp(-20, 20)
            transition = env.step(action)
            reward_sum += transition["reward"].sum()
            robot_state = env.state()
            if bool(transition["termination"][0]):
                height_error, tilt_error = env.task.termination_errors(robot_state, env.motion_frame_index)
                ref_frame = int(env.motion_frame_index[0]) - clip_start
                errors = dict(base_height_error=float(height_error[0]), base_tilt_error=float(tilt_error[0]))
                thresholds = dict(
                    base_height_error=env.task.config.termination_height_threshold,
                    base_tilt_error=env.task.config.termination_tilt_threshold,
                )
                failure = dict(
                    video_frame=step_index,
                    video_time_s=step_index * CONTROL_DT,
                    ref_frame=ref_frame,
                    ref_time_s=ref_frame * CONTROL_DT,
                    reasons=[name for name, value in errors.items() if value > thresholds[name]],
                    errors=errors,
                    thresholds=thresholds,
                )
                failures.append(failure)
                print(f"{motion.names[clip_index]} failure: {json.dumps(failure)}", flush=True)
            ref_state = motion.ref_state(env.motion_frame_index)
            ghost_pose = transforms.compute_ghost_pose(ref_state, robot_state, follow_base)
            if native_renderer is not None:
                writer.append_data(native_renderer.render(robot_state, ghost_pose))
            else:
                render_data.qpos[ghost.base_qpos_indices] = (
                    torch.cat((robot_state[0], mat_to_quat(robot_state[1])), -1)[0].cpu().numpy()
                )
                render_data.qpos[ghost.joint_qpos_indices] = robot_state[4][0].cpu().numpy()
                mujoco.mj_forward(ghost.model, render_data)
                camera.lookat[:] = robot_state[0][0].cpu().numpy()
                renderer.update_scene(render_data, camera=camera)
                ghost.update(renderer.scene, render_data.qpos, ghost_pose, append=True)
                writer.append_data(renderer.render())
            if bool(transition["done"][0]):
                completed_returns.append(float(transition["normalized_episode_return"][0]))
                env.reset(env_indices, sample_start_frame(motion, clip_index, start_frame))
                lidar_reset = True
                history = transforms.compute_observation_history(env.observe(), history_length)
            else:
                history = transforms.update_observation_history(history, env.observe())
            if (step_index + 1) % 250 == 0 or step_index + 1 == steps:
                print(f"{motion.names[clip_index]}: {step_index + 1}/{steps} video frames", flush=True)

    summary = dict(
        motion=motion.names[clip_index],
        terrain_evaluation=getattr(motion, "terrain_evaluation", None),
        video_frames=steps,
        sim_r=float(reward_sum) / (steps * MAX_STEP_REWARD),
        episode_return=sum(completed_returns) / len(completed_returns) if completed_returns else None,
        completed_episodes=len(completed_returns),
        failure_count=len(failures),
        first_failure=failures[0] if failures else None,
        failures=failures,
    )
    if func_encoder is not None:
        summary["terrain_source"] = "geometry" if lidar is None else "lidar"
    if lidar is not None:
        summary["lidar_known_fraction"] = float(known_sum) / steps
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "failures"}), flush=True)


def apply_evaluation_dr(env, dr):
    """Keep fixed physical parameters and observation offsets paired across resets."""
    xi = env.xi.clone()
    joint_count = env.num_joints
    xi[:, 0] = dr["friction"]
    xi[:, 1:1 + joint_count] = torch.as_tensor(
        dr["joint_pos_offset"], device=xi.device, dtype=xi.dtype,
    )
    xi[:, 1 + joint_count:4 + joint_count] = xi.new_tensor(dr["center_of_mass_offset"])
    xi[:, 4 + joint_count : 11 + joint_count] = xi.new_tensor([
        dr["mass_scale"], dr["inertia_scale"], dr["armature_scale"],
        dr["passive_damping_add"], dr["frictionloss_add"], dr["kp_scale"], dr["kd_scale"],
    ])
    if env.robot_description.has_action_delay:
        xi[:, -1] = dr["action_delay_ms"] / 5
    elif dr["action_delay_ms"] > 0:
        raise ValueError("Fixed delay needs an evaluation environment with action delay enabled")
    env.simulation.apply_xi(xi, randomize=False, ground_friction=dr["ground_friction"])
    env.xi = xi
    print("Fixed evaluation DR " + json.dumps(dr, ensure_ascii=False), flush=True)


def main(argv=None):
    arguments = parse_args(argv)
    config = load_config(arguments.config, restore_training_config=False)
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=False)
    actor_config = checkpoint["config"]
    if actor_config["robot"] != config.robot:
        raise ValueError("Checkpoint robot does not match config.robot.")
    torch.manual_seed(arguments.seed)
    torch.set_num_threads(config.num_threads)
    robot = replace(
        get_robot(config.robot), domain_randomization=DomainRandomizationConfig(**config.domain_randomization)
    )
    dr = None
    if arguments.dr is not None:
        dr = load_dr(arguments.dr, {
            "joint_names": robot.joint_names, "center_of_mass_body": robot.center_of_mass_body,
            "friction": 1.0, "kp_scale": 1.0, "kd_scale": 1.0,
        })
        delay_max_ms = max(robot.domain_randomization.action_delay_max_ms, dr["action_delay_ms"])
        robot = replace(
            robot, center_of_mass_body=dr["center_of_mass_body"],
            domain_randomization=replace(robot.domain_randomization, action_delay_max_ms=delay_max_ms),
        )
    from .terrain import configure_scene, add_boxes, terrain_motion_source
    robot = configure_scene(robot, config)
    kinematics = Kinematics(robot, config.device)
    motion_dir = arguments.motion_dir if arguments.motion_dir is not None else config.motion_dir
    files = loader = None
    if config.terrain_manifest:
        files, loader, robot = terrain_motion_source(
            motion_dir, robot, config.terrain_manifest
        )
    motion = load_evaluation_motion(motion_dir, robot, kinematics, config.device, arguments.motions,
                                    files=files, loader=loader)
    from .evaluation_terrain import prepare_evaluation_terrain
    robot, _, terrain_evaluation = prepare_evaluation_terrain(motion, robot, arguments.terrain_variant)
    motion.terrain_evaluation = terrain_evaluation
    if terrain_evaluation is not None:
        print("Terrain evaluation " + json.dumps(terrain_evaluation), flush=True)
    history_length, command_frames = (actor_config["hist"], actor_config["goal_frames"])
    actor = load_actor(checkpoint, robot, config.device)
    func_encoder = None
    lidar = None
    if arguments.func_encoder:
        if actor.ref_joint_pos_offset is not None:
            raise ValueError("Task encoder evaluation requires an Actor with pi_ref_skip=false")
        saved = torch.load(arguments.func_encoder, map_location="cpu", weights_only=True)
        func_encoder = FuncEncoder(**saved["architecture"]).to(config.device).eval()
        func_encoder.load_state_dict(saved["func_encoder"])
        if arguments.terrain_source == "lidar":
            from .lidar import LidarPerception

            lidar = LidarPerception(robot, kinematics, config.device)
    task = TrackingTask(kinematics, motion, RewardConfig(**config.reward), robot.terrain_boxes)
    env = TrackingEnv(
        config.simulation,
        1,
        robot,
        motion,
        task,
        config.device,
        max_episode_steps=math.ceil(arguments.duration / CONTROL_DT) + 1,
        evaluation=True,
        backend=config.simulator,
        genesis_settings=config.genesis,
    )
    if dr is not None:
        apply_evaluation_dr(env, dr)
    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    def export(renderer=None, render_data=None, ghost=None, native_renderer=None):
        for clip_index in range(len(motion.names)):
            suffix = "" if arguments.terrain_variant is None else f".variant{arguments.terrain_variant}"
            if func_encoder is not None:
                suffix += ".func_encoder"
            if lidar is not None:
                suffix += ".lidar"
            output_path = output_directory / (motion.names[clip_index] + suffix + ".mp4")
            render_motion(
                env,
                actor,
                motion,
                clip_index,
                history_length,
                command_frames,
                arguments.duration,
                renderer,
                render_data,
                ghost,
                arguments.ghost_base == "follow",
                output_path,
                native_renderer=native_renderer,
                start_frame=arguments.start_frame,
                func_encoder=func_encoder,
                lidar=lidar,
                lidar_fill=arguments.lidar_fill,
            )
            print(f"Saved {output_path.resolve()}", flush=True)

    if config.simulator == "genesis":
        from .render_genesis import GenesisRenderer

        with GenesisRenderer(robot) as native_renderer:
            export(native_renderer=native_renderer)
        return

    render_spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    add_boxes(render_spec, robot.terrain_boxes)
    render_spec.add_texture(
        name="render_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        width=300,
        height=300,
    )
    ground_material = render_spec.add_material(
        name="render_ground_material",
        texuniform=True,
        texrepeat=[4, 4],
        reflectance=0.2,
    )
    ground_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "render_checker"
    render_spec.worldbody.add_geom(
        name="render_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        material="render_ground_material",
    )
    render_spec.worldbody.add_light(pos=[0, -3, 5], dir=[0, 0, -1])
    model = render_spec.compile()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 960)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 720)
    render_data = mujoco.MjData(model)
    free_joint = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    base_qpos_start = model.jnt_qposadr[free_joint]
    robot_body = model.jnt_bodyid[free_joint]
    robot_body_indices = {int(robot_body)}
    for body_index in range(robot_body + 1, model.nbody):
        if int(model.body_parentid[body_index]) in robot_body_indices:
            robot_body_indices.add(body_index)
    ghost = GhostOverlay(
        model,
        np.arange(base_qpos_start, base_qpos_start + 7),
        [model.joint(name).qposadr[0] for name in robot.joint_names],
        np.flatnonzero(np.isin(model.geom_bodyid, list(robot_body_indices))),
    )
    with mujoco.Renderer(model, height=720, width=960) as renderer:
        export(renderer, render_data, ghost)


if __name__ == "__main__":
    main()
