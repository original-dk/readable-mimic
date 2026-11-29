"""Run an exported ONNX Actor in native single-robot MuJoCo, without training Env or Torch."""

import argparse
import json
import math
from pathlib import Path
import time
import mujoco
import numpy as np
import onnxruntime as ort
from ..fixed_dr import load_dr
from .inputs import compute_command, compute_observation, rotation_matrix



def apply_dr(model, settings, dr):
    """Apply the fixed DR once, before constructing simulation data."""
    body_ids = np.arange(1, model.nbody)
    dof_ids = np.array([model.joint(name).dofadr[0] for name in settings["joint_names"]])
    model.body_mass[body_ids] *= dr["mass_scale"]
    model.body_inertia[body_ids] *= dr["mass_scale"] * dr["inertia_scale"]
    model.dof_armature[dof_ids] *= dr["armature_scale"]
    model.dof_damping[dof_ids] += dr["passive_damping_add"]
    model.dof_frictionloss[dof_ids] += dr["frictionloss_add"]
    model.geom_friction[:, 0] = dr["friction"]
    model.geom_friction[model.geom_bodyid == 0, 0] = dr["ground_friction"]
    offset = np.asarray(dr["center_of_mass_offset"])
    if np.any(offset):
        body = model.body(dr["center_of_mass_body"]).id
        if body == 0:
            raise ValueError("COM offset requires a robot body")
        model.body_ipos[body] += offset
        # A shifted inertial origin invalidates compile-time frame coincidences.
        model.body_simple[body] = 0
        model.body_sameframe[body] = 0
    mujoco.mj_setConst(model, mujoco.MjData(model))


def create_model(settings, model_path):
    spec = mujoco.MjSpec.from_file(str(model_path))
    if len(spec.actuators):
        raise ValueError("Use the original robot MJCF without training-generated actuators.")
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = (0, 1)
        geom.friction[0] = settings["friction"]
    spec.add_texture(
        name="ground_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=300,
        height=300,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
    )
    material = spec.add_material(name="ground_material", texuniform=True, texrepeat=[4, 4])
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ground_checker"
    spec.worldbody.add_geom(
        material="ground_material",
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        friction=[settings["friction"], 0.005, 0.0001],
    )
    spec.worldbody.add_light(pos=[0, -3, 5], dir=[0, 0, -1])
    for index, box in enumerate(settings.get("terrain_boxes", [])):
        spec.worldbody.add_geom(
            name=f"stair_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=box[:3], size=box[3:], friction=[settings["friction"], .005, .0001],
        )
    for index, name in enumerate(settings["joint_names"]):
        effort = settings["joint_effort_limit"][index]
        spec.joint(name).armature = settings["joint_armature"][index]
        spec.add_actuator(
            name=f"motor_{name}",
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcelimited=True,
            forcerange=[-effort, effort],
        )
    model = spec.compile()
    physics = settings["simulation"]
    model.opt.timestep = settings["control_dt"] / settings["decimation"]
    model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + physics["integrator"].upper())
    model.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + physics["solver"].upper())
    model.opt.cone = getattr(mujoco.mjtCone, "mjCONE_" + physics["cone"].upper())
    for name in ("iterations", "ls_iterations", "tolerance", "ccd_iterations"):
        setattr(model.opt, name, physics[name])
    return model


def play(model_path, motions="all", duration=30.0, seed=0, headless=False, mjcf_path=None, dr_path=None, terrain_source=None):
    path = Path(model_path).resolve()
    print(f"Loading deployment bundle: {path}", flush=True)
    settings = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if terrain_source is not None:
        if terrain_source not in ("geometry", "lidar") or settings.get("policy_command", "motion") != "contact":
            raise ValueError("Terrain source override requires a contact policy and geometry/lidar")
        settings["terrain_source"] = terrain_source
    print("Loading motion reference into memory...", flush=True)
    with np.load(path.parent / settings["motion_file"], allow_pickle=False) as archive:
        motion = {name: archive[name] for name in archive.files}
    names = motion["names"].tolist()
    requested = names if motions == "all" else [Path(name.strip()).stem for name in motions.split("|")]
    unknown = set(requested) - set(names)
    if unknown:
        raise ValueError(f"Unknown motions: {sorted(unknown)}; available: {names}")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if settings["format_version"] != 1:
        raise ValueError("Unsupported deployment bundle version")
    print("Loading native MuJoCo model...", flush=True)
    model = create_model(settings, Path(mjcf_path) if mjcf_path else path.parent / settings["mjcf_path"])
    dr = load_dr(dr_path, settings)
    apply_dr(model, settings, dr)
    print("Fixed deployment DR " + json.dumps(dr, ensure_ascii=False), flush=True)
    data = mujoco.MjData(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    print("Loading ONNX Runtime session...", flush=True)
    policy = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    joint_qpos_indices = np.array([model.joint(name).qposadr[0] for name in settings["joint_names"]])
    joint_dof_indices = np.array([model.joint(name).dofadr[0] for name in settings["joint_names"]])
    joint_ranges = np.array([model.joint(name).range for name in settings["joint_names"]])
    joint_limited = np.array([bool(model.joint(name).limited[0]) for name in settings["joint_names"]])
    joint_lower = np.where(joint_limited, joint_ranges[:, 0], -np.inf)
    joint_upper = np.where(joint_limited, joint_ranges[:, 1], np.inf)
    free_joint = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free_joint) != 1:
        raise ValueError("Expected a single floating-base robot")
    base_qpos_start, base_dof_start = (model.jnt_qposadr[free_joint[0]], model.jnt_dofadr[free_joint[0]])
    base_qpos_indices = np.arange(base_qpos_start, base_qpos_start + 7)
    default_joint_pos = np.asarray(settings["default_joint_pos"], dtype=np.float32)
    action_scale = np.asarray(settings["action_scale"], dtype=np.float32)
    kp = np.asarray(settings["joint_stiffness"]) * dr["kp_scale"]
    kd = np.asarray(settings["joint_damping"]) * dr["kd_scale"]
    joint_pos_offset = np.asarray(dr["joint_pos_offset"], dtype=np.float32)
    force_limit = np.asarray(settings["joint_effort_limit"])
    rng = np.random.default_rng(seed)
    previous_target = np.zeros(len(joint_qpos_indices), dtype=np.float64)
    delay_steps = int(dr["action_delay_ms"] / 5)
    last_action = np.zeros(len(joint_qpos_indices), dtype=np.float32)
    lidar = None
    if settings.get("policy_command", "motion") == "contact" and settings.get("terrain_source", "lidar") == "lidar":
        from .lidar import NativeLidar
        lidar = NativeLidar(model, data, settings)

    def get_observation(frame):
        base = data.qpos[base_qpos_indices]
        return compute_observation(
            rotation_matrix(base[3:]),
            data.qvel[base_dof_start + 3 : base_dof_start + 6],
            data.qpos[joint_qpos_indices] - joint_pos_offset,
            data.qvel[joint_dof_indices],
            last_action,
            motion["base_rot_mat_w"][frame],
            default_joint_pos,
        )

    def reset(start, end):
        frame = int(rng.integers(start, end))
        mujoco.mj_resetData(model, data)
        quaternion = np.empty(4)
        rotation = motion["base_rot_mat_w"][frame]
        mujoco.mju_mat2Quat(quaternion, rotation.astype(np.float64).reshape(9))
        data.qpos[base_qpos_indices] = np.concatenate((motion["base_pos_w"][frame], quaternion))
        data.qpos[joint_qpos_indices] = np.clip(motion["joint_pos"][frame], joint_lower, joint_upper)
        data.qvel[base_dof_start : base_dof_start + 6] = np.concatenate(
            (motion["base_lin_vel_w"][frame], rotation.T @ motion["base_ang_vel_w"][frame])
        )
        data.qvel[joint_dof_indices] = motion["joint_vel"][frame]
        data.ctrl[:] = 0
        last_action.fill(0)
        previous_target[:] = data.qpos[joint_qpos_indices]
        mujoco.mj_forward(model, data)
        if lidar is not None:
            lidar.reset(data.qpos[base_qpos_indices[:3]])
        observation_history = np.repeat(
            get_observation(frame)[None, None, :], settings["history_length"], axis=1
        )
        return (frame, observation_history)

    summaries = []
    viewer = None
    try:
        if not headless:
            from mujoco import viewer as mujoco_viewer

            viewer = mujoco_viewer.launch_passive(model, data)
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = int(model.jnt_bodyid[free_joint[0]])
                viewer.cam.distance = 3.0
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -15.0
        print(
            f"Ready: {len(names)} motions, physics_dt={model.opt.timestep}, control_dt={settings['control_dt']}",
            flush=True,
        )
        for name in requested:
            index = names.index(name)
            start, end = (int(motion["clip_start"][index]), int(motion["clip_end"][index]))
            print(f"Playing {name}: {duration:g}s", flush=True)
            frame, observation_history = reset(start, end)
            steps, resets = (0, 0)
            playback_start = time.perf_counter()
            work_seconds = 0.0
            for _ in range(math.ceil(duration / settings["control_dt"])):
                if viewer is not None and (not viewer.is_running()):
                    return summaries
                wall_start = time.perf_counter()
                terrain_scan = None
                if lidar is not None:
                    terrain_scan = lidar.scan(data.qpos[base_qpos_indices[:3]], rotation_matrix(data.qpos[base_qpos_indices[3:]]))
                policy_inputs = {
                    "observation_history": observation_history.astype(np.float32),
                    "command": compute_command(
                        motion, frame, end, settings["command_frames"], settings=settings,
                        base_pos=data.qpos[base_qpos_indices[:3]],
                        base_rotation=rotation_matrix(data.qpos[base_qpos_indices[3:]]), terrain_scan=terrain_scan,
                    ),
                }
                action = policy.run(["action"], policy_inputs)[0][0]
                if not np.isfinite(action).all():
                    raise RuntimeError("ONNX Actor produced non-finite actions")
                target_joint_pos = default_joint_pos + joint_pos_offset + action_scale * action
                for substep in range(settings["decimation"]):
                    applied_target = previous_target if substep < delay_steps else target_joint_pos
                    joint_pos = data.qpos[joint_qpos_indices]
                    joint_vel = data.qvel[joint_dof_indices]
                    tau = kp * (applied_target - joint_pos) - kd * joint_vel
                    tau = np.clip(tau, -force_limit, force_limit)
                    data.ctrl[:] = tau
                    mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError("MuJoCo produced a non-finite state")
                previous_target[:] = target_joint_pos
                frame += 1
                last_action[:] = action
                steps += 1
                base = data.qpos[base_qpos_indices]
                rotation = rotation_matrix(base[3:])
                done = (
                    frame >= end
                    or abs(base[2] - motion["base_pos_w"][frame, 2])
                    > settings["termination_height_threshold"]
                    or abs(rotation[2, 2] - motion["base_rot_mat_w"][frame, 2, 2])
                    > settings["termination_tilt_threshold"]
                )
                if viewer is not None:
                    mujoco.mj_kinematics(model, data)
                    if lidar is not None:
                        from .lidar import draw_lidar
                        with viewer.lock():
                            draw_lidar(viewer.user_scn, lidar)
                    viewer.sync(state_only=True)
                if done:
                    frame, observation_history = reset(start, end)
                    resets += 1
                else:
                    observation_history[:, :-1] = observation_history[:, 1:]
                    obs = get_observation(frame)
                    observation_history[:, -1] = obs
                work_seconds += time.perf_counter() - wall_start
                if viewer is not None:
                    deadline = playback_start + steps * settings["control_dt"]
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
            wall_seconds = time.perf_counter() - playback_start
            summary = {
                "terrain_source": settings.get("terrain_source", "none"),
                "motion": name,
                "policy_steps": steps,
                "physics_steps": steps * settings["decimation"],
                "resets": resets,
                "simulated_seconds": steps * settings["control_dt"],
                "wall_seconds": round(wall_seconds, 3),
                "work_ms": round(work_seconds * 1000 / max(steps, 1), 3),
                "rtf": round(steps * settings["control_dt"] / max(wall_seconds, 1e-09), 3),
            }
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
    finally:
        data.ctrl[:] = 0
        if viewer is not None:
            viewer.close()
        del policy
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="exports/policy.onnx")
    parser.add_argument("--motions", default="all")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mjcf", help="Override the bundle MJCF path after moving assets")
    parser.add_argument("--dr", help="Fixed DR JSON, e.g. --dr dr.json")
    parser.add_argument("--terrain-source", choices=("geometry", "lidar"))
    args = parser.parse_args()
    try:
        play(args.model, args.motions, args.duration, args.seed, args.headless, args.mjcf, args.dr, args.terrain_source)
    except KeyboardInterrupt:
        print("\nPlayback interrupted.", flush=True)
    else:
        print("Playback finished.", flush=True)


if __name__ == "__main__":
    main()
