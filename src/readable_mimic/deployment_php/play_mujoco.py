"""Reference-free MuJoCo playback for exported PHP FuncEncoder ONNX policies.

Supports arbitrary box terrains (unseen heights, custom spacing, multi-obstacle courses),
free waypoint/goal navigation without reference motions, and geometry or causal LiDAR sensing.
"""

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from readable_mimic.deployment.inputs import compute_observation, rotation_matrix
from readable_mimic.deployment.lidar import NativeLidar, draw_lidar
from readable_mimic.deployment.play_mujoco import apply_dr
from readable_mimic.fixed_dr import load_dr
from .inputs import fill_unknown_scan, goal_command, height_scan_boxes
from .terrains import build_steps_course, load_terrain_json, parse_waypoints, preset_course


def create_model(settings, mjcf_path, boxes):
    spec = mujoco.MjSpec.from_file(str(mjcf_path))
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
    for index, box in enumerate(boxes):
        if len(box) == 6:
            pos, quat, size = box[:3], [1, 0, 0, 0], box[3:]
        elif len(box) == 10:
            pos, quat, size = box[:3], box[3:7], [x / 2.0 for x in box[7:]]
        else:
            raise ValueError("Terrain boxes require 6 or 10 floats")
        spec.worldbody.add_geom(
            name=f"obstacle_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            quat=quat,
            size=size,
            rgba=[0.78, 0.45, 0.25, 1.0],
            friction=[settings["friction"], 0.005, 0.0001],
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


def draw_waypoints(scene, waypoints, active_index, append=True):
    if not append:
        scene.ngeom = 0
    for idx, wp in enumerate(waypoints):
        if scene.ngeom >= scene.maxgeom:
            return
        if idx < active_index:
            color = [0.5, 0.5, 0.5, 0.5]
        elif idx == active_index:
            color = [0.1, 0.9, 0.2, 0.9]
        else:
            color = [0.95, 0.8, 0.1, 0.7]
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.10, 0.0, 0.0]),
            np.array([wp[0], wp[1], 0.95]),
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        scene.ngeom += 1


def play(
    model_path,
    course="parkour_course",
    terrain_json=None,
    step_heights=None,
    step_spacing=1.5,
    step_depth=1.2,
    step_width=2.0,
    runup=2.0,
    waypoints=None,
    reach_radius=0.40,
    terrain_source="lidar",
    lidar_fill=True,
    draw_rays=False,
    duration=20.0,
    headless=False,
    mjcf_path=None,
    dr_path=None,
):
    path = Path(model_path).resolve()
    settings = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if settings.get("policy_type") != "php_func_encoder":
        raise ValueError("Expected an ONNX bundle exported by readable_mimic.deployment_php.export_onnx")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

    if terrain_json is not None:
        scene = load_terrain_json(terrain_json)
    elif step_heights is not None:
        heights = [float(v.strip()) for v in step_heights.split(",") if v.strip()]
        scene = build_steps_course(heights, spacing=step_spacing, depth=step_depth, width=step_width, runup=runup)
    else:
        scene = preset_course(course)
    if waypoints is not None:
        scene["waypoints"] = parse_waypoints(waypoints) if isinstance(waypoints, str) else waypoints

    boxes = scene["boxes"]
    wps = scene["waypoints"]
    start = scene["start"]

    model = create_model(settings, Path(mjcf_path) if mjcf_path else path.parent / settings["mjcf_path"], boxes)
    dr = load_dr(dr_path, settings)
    apply_dr(model, settings, dr)
    data = mujoco.MjData(model)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    policy = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    joint_qpos_indices = np.array([model.joint(name).qposadr[0] for name in settings["joint_names"]])
    joint_dof_indices = np.array([model.joint(name).dofadr[0] for name in settings["joint_names"]])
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
    delay_steps = int(dr["action_delay_ms"] / 5)
    scan_shape = tuple(settings["height_scan_shape"])
    goal_radius = float(settings.get("goal_radius_m", 0.30))
    tilt_threshold = float(settings.get("termination_tilt_threshold", 0.8))

    sensor = NativeLidar(model, data, settings) if terrain_source == "lidar" else None

    mujoco.mj_resetData(model, data)
    yaw = float(start[3]) if len(start) > 3 else 0.0
    quat = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)
    start_z = float(start[2]) if len(start) > 2 else float(settings.get("standing_base_height", 0.78))
    data.qpos[base_qpos_indices] = np.concatenate((start[:2], [start_z], quat))
    data.qpos[joint_qpos_indices] = default_joint_pos
    mujoco.mj_forward(model, data)
    if sensor is not None:
        sensor.reset(data.qpos[base_qpos_indices[:3]])

    last_action = np.zeros(len(joint_qpos_indices), dtype=np.float32)
    previous_target = default_joint_pos.astype(np.float64).copy()

    def get_obs():
        base = data.qpos[base_qpos_indices]
        rot = rotation_matrix(base[3:])
        return compute_observation(
            rot,
            data.qvel[base_dof_start + 3 : base_dof_start + 6],
            data.qpos[joint_qpos_indices] - joint_pos_offset,
            data.qvel[joint_dof_indices],
            last_action,
            rot,
            default_joint_pos,
        )

    history = np.repeat(get_obs()[None, None], settings["history_length"], axis=1)
    steps = math.ceil(duration / settings["control_dt"])
    active_wp = 0
    reached = 0
    known_sum = 0.0
    max_x = float(data.qpos[base_qpos_indices[0]])
    max_z = float(data.qpos[base_qpos_indices[2]])
    fell = False
    fell_step = None

    viewer = None
    if not headless:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
    try:
        for step_index in range(steps):
            if viewer is not None and not viewer.is_running():
                break
            tick = time.perf_counter()
            base_pos = data.qpos[base_qpos_indices[:3]].copy()
            base_rot = rotation_matrix(data.qpos[base_qpos_indices[3:]])
            max_x = max(max_x, float(base_pos[0]))
            max_z = max(max_z, float(base_pos[2]))

            # Advance free waypoint when within reach_radius
            while active_wp < len(wps) - 1:
                dist = float(np.linalg.norm(base_pos[:2] - np.asarray(wps[active_wp][:2])))
                if dist <= reach_radius:
                    active_wp += 1
                    reached = max(reached, active_wp)
                else:
                    break
            if active_wp == len(wps) - 1:
                if float(np.linalg.norm(base_pos[:2] - np.asarray(wps[-1][:2]))) <= reach_radius:
                    reached = len(wps)

            wp = wps[active_wp]
            goal = goal_command(base_pos, base_rot, wp[:2], wp[2], radius=goal_radius)[None]
            if sensor is None:
                scan = height_scan_boxes(base_pos, base_rot, boxes, scan_shape)[None]
                known_sum += 1.0
            else:
                raw_scan = sensor.scan(base_pos, base_rot, shape=scan_shape)
                known = sensor.last_known
                known_sum += float(known.mean())
                if lidar_fill:
                    raw_scan = fill_unknown_scan(raw_scan, known, base_pos[2], shape=scan_shape)
                scan = raw_scan[None]

            action = policy.run(
                ["action"],
                {"observation_history": history, "goal": goal, "height_scan": scan},
            )[0][0]
            action = np.clip(action, -20.0, 20.0).astype(np.float32)
            target = default_joint_pos + joint_pos_offset + action_scale * action
            for substep in range(settings["decimation"]):
                active_target = previous_target if substep < delay_steps else target
                torques = kp * (active_target - data.qpos[joint_qpos_indices]) - kd * data.qvel[joint_dof_indices]
                data.ctrl[:] = np.clip(torques, -force_limit, force_limit)
                mujoco.mj_step(model, data)
            previous_target = target.astype(np.float64).copy()
            last_action = action

            next_rot = rotation_matrix(data.qpos[base_qpos_indices[3:]])
            if 1.0 - float(next_rot[2, 2]) > tilt_threshold:
                fell = True
                fell_step = step_index
                if headless:
                    break

            history = np.concatenate((history[:, 1:], get_obs()[None, None]), axis=1)
            if viewer is not None:
                viewer.user_scn.ngeom = 0
                if draw_rays and sensor is not None:
                    draw_lidar(viewer.user_scn, sensor, append=True)
                draw_waypoints(viewer.user_scn, wps, active_wp, append=True)
                viewer.cam.lookat[:] = data.qpos[base_qpos_indices[:3]]
                viewer.sync()
                remaining = settings["control_dt"] - (time.perf_counter() - tick)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        if viewer is not None:
            viewer.close()

    executed = step_index + 1 if steps > 0 else 0
    final_dist = float(np.linalg.norm(data.qpos[base_qpos_indices[:2]] - np.asarray(wps[-1][:2])))
    summary = {
        "course": scene["name"],
        "terrain_source": terrain_source,
        "lidar_fill": bool(lidar_fill) if terrain_source == "lidar" else False,
        "steps": executed,
        "waypoints_reached": reached,
        "total_waypoints": len(wps),
        "final_distance_m": round(final_dist, 4),
        "max_base_x": round(max_x, 4),
        "max_base_z": round(max_z, 4),
        "fell": fell,
        "fell_step": fell_step,
        "lidar_known_fraction": round(known_sum / max(executed, 1), 4),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exported PHP ONNX policy path")
    parser.add_argument("--course", default="parkour_course",
                        choices=("flat", "step_0.5m", "stairs", "parkour_course"),
                        help="Built-in free-navigation obstacle course")
    parser.add_argument("--terrain-json", help="Custom JSON file with boxes, waypoints, and optional start")
    parser.add_argument("--step-heights", help="Comma-separated custom box heights in meters, e.g. 0.3,0.5,0.7")
    parser.add_argument("--step-spacing", type=float, default=1.5, help="Gap between custom steps in meters")
    parser.add_argument("--step-depth", type=float, default=1.2, help="Box length along x in meters")
    parser.add_argument("--step-width", type=float, default=2.0, help="Box width along y in meters")
    parser.add_argument("--runup", type=float, default=2.0, help="Flat run-up distance before first custom step in meters")
    parser.add_argument("--waypoints", help="Override free waypoints as 'x1,y1,yaw1;x2,y2,yaw2' (yaw optional)")
    parser.add_argument("--reach-radius", type=float, default=0.40, help="Waypoint arrival radius in meters")
    parser.add_argument("--terrain-source", choices=("geometry", "lidar"), default="lidar")
    parser.add_argument("--no-lidar-fill", action="store_true", help="Disable minimum-propagation fill on LiDAR holes")
    parser.add_argument("--draw-lidar", action="store_true", help="Render LiDAR rays in the interactive viewer")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mjcf", help="Optional robot MJCF path override")
    parser.add_argument("--dr", help="Optional fixed DR JSON")
    args = parser.parse_args(argv)
    play(
        args.model,
        course=args.course,
        terrain_json=args.terrain_json,
        step_heights=args.step_heights,
        step_spacing=args.step_spacing,
        step_depth=args.step_depth,
        step_width=args.step_width,
        runup=args.runup,
        waypoints=args.waypoints,
        reach_radius=args.reach_radius,
        terrain_source=args.terrain_source,
        lidar_fill=not args.no_lidar_fill,
        draw_rays=args.draw_lidar,
        duration=args.duration,
        headless=args.headless,
        mjcf_path=args.mjcf,
        dr_path=args.dr,
    )


if __name__ == "__main__":
    main()
