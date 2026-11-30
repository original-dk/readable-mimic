"""Evaluate a contact actor using an explicit task JSON and native MuJoCo."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from .actor import Actor, actor_kwargs
from .data_transforms import compute_observation_dim
from .deployment.inputs import compute_observation, rotation_matrix, yaw_matrix
from .evaluate import select_actor_weights
from .robot import get_robot
from .terrain import add_boxes


def load_task(path):
    task = json.loads(Path(path).read_text(encoding="utf-8"))
    for stage in task["stages"]:
        targets = np.asarray(stage["targets"], dtype=float)
        valid = np.asarray(stage["valid"], dtype=bool)
        if targets.shape != (9, 3) or valid.shape != (9,) or not valid.any():
            raise ValueError("Each stage requires nine xyz targets and nine valid flags, with an active target")
        if not np.isfinite(targets).all() or np.asarray(stage["goal_xy"]).shape != (2,):
            raise ValueError("Invalid stage targets or goal_xy")
    if not task["stages"]:
        raise ValueError("Task needs at least one stage")
    position = np.asarray(task["initial_base_pos"], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("initial_base_pos requires three finite coordinates")
    for stage in task["stages"]:
        for key, default in (("contact_tolerance", .08), ("goal_tolerance", .2), ("hold_s", .1)):
            if not math.isfinite(stage.get(key, default)) or stage.get(key, default) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not np.isfinite(stage["goal_xy"]).all() or not math.isfinite(stage["yaw"]):
            raise ValueError("Stage navigation goal must be finite")
    return task


def command(stage, position, rotation, scan):
    transform = yaw_matrix(rotation).T
    targets = (np.asarray(stage["targets"]) - position) @ transform.T
    visible = np.asarray(stage["valid"], dtype=bool) & (np.abs(targets[:, 0]) <= .8) & (np.abs(targets[:, 1]) <= .5)
    targets = np.where(visible[:, None], targets, 0.)
    delta = (transform @ np.r_[np.asarray(stage["goal_xy"]) - position[:2], 0.])[:2]
    direction = delta / max(np.linalg.norm(delta), .3)
    heading = math.atan2(math.sin(stage["yaw"] - math.atan2(rotation[1, 0], rotation[0, 0])),
                         math.cos(stage["yaw"] - math.atan2(rotation[1, 0], rotation[0, 0])))
    return np.concatenate((scan, targets.ravel(), direction, [heading])).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", required=True, help="Independent terrain, initial pose and contact stages JSON")
    parser.add_argument("--duration", type=float, default=120.)
    parser.add_argument("--terrain-source", choices=("lidar", "geometry"), default="lidar")
    parser.add_argument("--output", default="outputs/contact_evaluation.json")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be positive and finite")
    task = load_task(args.task)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("policy_command") != "contact":
        raise ValueError("A contact policy checkpoint is required")
    robot = get_robot(config["robot"])
    boxes = tuple(tuple(box) for box in task.get("boxes", []))
    robot = replace(robot, terrain_boxes=boxes)
    spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100, 100, .1],
                            rgba=[.22, .27, .32, 1])
    spec.worldbody.add_light(pos=[0, -3, 5], dir=[0, .5, -1])
    add_boxes(spec, boxes)
    for index in range(len(boxes)):
        spec.geom(f"stair_{index}").rgba = [.7, .48, .22, 1]
    for name in robot.joint_names:
        spec.joint(name).armature = robot.joint_armature[name]
        spec.add_actuator(name="motor_" + name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          forcelimited=True, forcerange=[-robot.joint_effort_limit[name], robot.joint_effort_limit[name]])
    model = spec.compile()
    model.opt.timestep = .005
    physics = config["simulation"]
    model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + physics["integrator"].upper())
    model.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + physics["solver"].upper())
    model.opt.cone = getattr(mujoco.mjtCone, "mjCONE_" + physics["cone"].upper())
    for name in ("iterations", "ls_iterations", "tolerance", "ccd_iterations"):
        setattr(model.opt, name, physics[name])
    data = mujoco.MjData(model)
    qi = np.array([model.joint(n).qposadr[0] for n in robot.joint_names])
    vi = np.array([model.joint(n).dofadr[0] for n in robot.joint_names])
    default = np.asarray(robot.default_joint_pos_list())
    data.qpos[:7] = np.r_[task["initial_base_pos"], task.get("initial_base_quat", [1, 0, 0, 0])]
    data.qpos[qi] = task.get("initial_joint_pos", default)
    mujoco.mj_forward(model, data)
    actor = Actor(compute_observation_dim(robot.num_joints), 93, robot.num_joints,
                  history_length=config["hist"], encoder_hidden_dims=tuple(map(int, config["enc_hidden"].split(","))),
                  decoder_hidden_dims=tuple(map(int, config["dec_hidden"].split(","))), **actor_kwargs(config, robot)).eval()
    actor.load_state_dict(select_actor_weights(checkpoint))
    lidar = None
    if args.terrain_source == "lidar":
        from .deployment.lidar import NativeLidar
        lidar = NativeLidar(model, data, {"lidar": config.get("lidar", {})})
        lidar.reset(data.qpos[:3])
    from .contact_inputs import CONTACT_BODIES
    bodies = [model.body(name).id for name in CONTACT_BODIES]
    last_action = np.zeros(robot.num_joints)
    def observation():
        return compute_observation(rotation_matrix(data.qpos[3:7]), data.qvel[3:6], data.qpos[qi],
                                   data.qvel[vi], last_action, None, default)
    history = np.repeat(observation()[None], config["hist"], axis=0)
    kp = np.array([robot.joint_stiffness[n] for n in robot.joint_names])
    kd = np.array([robot.joint_damping[n] for n in robot.joint_names])
    scale = np.array(robot.action_scale_list())
    viewer = None
    if not args.headless:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(model, data)
        with viewer.lock():
            viewer.cam.lookat[:] = [.6, 0, .45]
            viewer.cam.distance = 3.
            viewer.cam.azimuth = 135.
            viewer.cam.elevation = -25.
        viewer.sync()
    index, held = 0, 0.
    result = "timeout"
    reached = []
    try:
        for step in range(math.ceil(args.duration / .02)):
            start = time.perf_counter()
            if viewer is not None and not viewer.is_running():
                result = "closed"
                break
            stage = task["stages"][index]
            rotation = rotation_matrix(data.qpos[3:7])
            if lidar is not None:
                scan = lidar.scan(data.qpos[:3], rotation)
            else:
                from .terrain import height_scan
                scan = height_scan((torch.tensor(data.qpos[:3], dtype=torch.float32)[None],
                                    torch.tensor(rotation, dtype=torch.float32)[None]), boxes, (9, 7))[0].numpy()
            inputs = command(stage, data.qpos[:3], rotation, scan)
            with torch.no_grad():
                action = actor(torch.tensor(history[None], dtype=torch.float32), torch.tensor(inputs[None]))[0].numpy()
            if not np.isfinite(action).all():
                result = "invalid_action"
                break
            target = default + scale * action
            for _ in range(4):
                data.ctrl[:] = kp * (target - data.qpos[qi]) - kd * data.qvel[vi]
                mujoco.mj_step(model, data)
            last_action[:] = action
            history = np.concatenate((history[1:], observation()[None]))
            if not np.isfinite(data.qpos).all() or rotation_matrix(data.qpos[3:7])[2, 2] < task.get("min_upright", .5):
                result = "fall"
                break
            errors = np.linalg.norm(data.xpos[bodies] - np.asarray(stage["targets"]), axis=-1)
            active = np.asarray(stage["valid"], dtype=bool)
            arrived = np.linalg.norm(data.qpos[:2] - stage["goal_xy"]) <= stage.get("goal_tolerance", .2)
            held = held + .02 if arrived and (errors[active] <= stage.get("contact_tolerance", .08)).all() else 0.
            if held >= stage.get("hold_s", .1):
                reached.append({"stage": index, "time_s": (step + 1) * .02})
                index += 1
                held = 0.
                if index == len(task["stages"]):
                    result = "success"
                    break
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0., .02 - (time.perf_counter() - start)))
    finally:
        if viewer is not None:
            viewer.close()
    summary = dict(result=result, elapsed_s=(step + 1) * .02, stages_reached=len(reached),
                   stages_total=len(task["stages"]), stage_completion=len(reached) / len(task["stages"]),
                   reached=reached, terrain_source=args.terrain_source, final_base_pos=data.qpos[:3].tolist())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
