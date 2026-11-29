"""Kinematic G1 CSV/NPZ playback, including PHP motion/rotated-terrain pairs."""

import argparse
import os
from pathlib import Path
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def filesystem_path(path):
    """Generated PHP locomotion filenames can exceed Windows' legacy path limit."""
    path = Path(path)
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        path = Path("\\\\?\\" + str(path.resolve()))
    return path


def load_motion(motion_path, fps=None):
    path = filesystem_path(motion_path)
    if path.suffix.lower() == ".npz":
        import json
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"])) if "metadata" in archive else {}
            if "qpos" in archive:
                qpos = archive["qpos"].copy()
            elif "joint_pos" in archive:
                qpos = load_php_qpos(archive)
            else:
                raise ValueError("NPZ requires qpos or PHP joint_pos data")
            if fps is None:
                rate = np.asarray(metadata["fps"] if "fps" in metadata else archive["fps"] if "fps" in archive else [])
                if rate.size != 1:
                    raise ValueError("NPZ requires one metadata.fps/fps value or an explicit --fps")
                fps = float(rate.item())
    else:
        motion = np.loadtxt(path, delimiter=",", ndmin=2)
        qpos = motion.copy()
        if qpos.shape[1] != 36:
            raise ValueError("Expected 36 CSV columns")
        qpos[:, 3:7] = motion[:, [6, 3, 4, 5]]
        fps = 30.0 if fps is None else fps
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) == 0 or not np.isfinite(qpos).all():
        raise ValueError("Expected nonempty finite G1 qpos with 36 columns")
    return qpos, float(fps)


def load_php_qpos(archive):
    """Prepared bundles can store full MuJoCo qpos in joint_pos; other PHP exports store 29 joints."""
    from readable_mimic.robot import get_robot
    target_names = get_robot("g1").joint_names
    if "joint_names" not in archive:
        raise ValueError("PHP joint_pos requires joint_names to determine joint order")
    names = archive["joint_names"].tolist()
    if len(names) != len(set(names)) or set(names) != set(target_names):
        raise ValueError("PHP motion joint_names do not match G1 29-DoF joints")
    order = [names.index(name) for name in target_names]
    joints = archive["joint_pos"]
    if joints.ndim != 2:
        raise ValueError("PHP joint_pos must be a 2D array")
    if joints.shape[1] == 36:
        qpos = joints.copy()
        qpos[:, 7:] = joints[:, 7:][:, order]
        return qpos
    if joints.shape[1] != 29:
        raise ValueError("PHP joint_pos must contain 29 joints or 36 qpos values")
    bodies = archive["body_names"].tolist() if "body_names" in archive else None
    if bodies is None or "pelvis" not in bodies:
        raise ValueError("29-column PHP data requires body_names including pelvis")
    root = bodies.index("pelvis")
    return np.concatenate((archive["body_pos_w"][:, root], archive["body_quat_w"][:, root], joints[:, order]), -1)


def load_terrain(path, variant=0):
    boxes = np.load(filesystem_path(path), allow_pickle=False)
    if variant < 0:
        raise ValueError("terrain variant must be nonnegative")
    if boxes.size == 0:
        variants = boxes.shape[1] if boxes.ndim == 3 else 1
        if variant >= variants:
            raise ValueError(f"Invalid terrain variant {variant} for {boxes.shape}")
        return np.empty((0, 10))
    if boxes.ndim != 3 or boxes.shape[-1] != 10 or variant >= boxes.shape[1]:
        raise ValueError(f"Expected terrain (boxes, variants, 10); invalid variant {variant} for {boxes.shape}")
    boxes = boxes[:, variant].copy()
    norms = np.linalg.norm(boxes[:, 3:7], axis=-1, keepdims=True)
    if not np.isfinite(boxes).all() or (boxes[:, 7:] <= 0).any() or (norms < 1e-8).any():
        raise ValueError("Invalid terrain position, quaternion or full box dimensions")
    boxes[:, 3:7] /= norms
    return boxes


def play(motion_path, mjcf_path, fps=None, loop=False, headless=False, lidar=False, lidar_settings=None, snapshot=None, snapshot_frame=160, terrain_path=None, terrain_variant=0):
    motion_path = filesystem_path(motion_path)
    qpos, fps = load_motion(motion_path, fps)
    quaternion_norm = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    if np.any(quaternion_norm < 1e-8):
        raise ValueError("Motion contains a zero quaternion")
    qpos[:, 3:7] /= quaternion_norm

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    if terrain_path is None and str(motion_path).endswith("_motion.npz"):
        paired = Path(str(motion_path)[:-len("_motion.npz")] + "_terrain.npy")
        if paired.exists():
            terrain_path = paired
    if terrain_path is not None:
        boxes = load_terrain(terrain_path, terrain_variant)
        for i, box in enumerate(boxes):
            spec.worldbody.add_geom(name=f"php_box_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=box[:3], quat=box[3:7], size=box[7:] / 2,
                                    rgba=[.45, .55, .62, 1], friction=[1, .005, .0001])
        print(f"Terrain: {terrain_path}, shared variant={terrain_variant}, boxes={len(boxes)}", flush=True)
    has_ground = any(geom.type == mujoco.mjtGeom.mjGEOM_PLANE for geom in spec.geoms)
    if not has_ground:
        spec.add_texture(
            name="ground_checker",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            width=300,
            height=300,
            rgb1=[0.2, 0.3, 0.4],
            rgb2=[0.1, 0.2, 0.3],
        )
        ground_material = spec.add_material(name="ground_material", texuniform=True, texrepeat=[4, 4])
        ground_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ground_checker"
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1], material="ground_material")
    if not len(spec.lights):
        spec.worldbody.add_light(pos=[0, -3, 5], dir=[0, 0, -1],
                                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 ambient=[.25, .25, .25], diffuse=[.9, .9, .9])
    model = spec.compile()
    if model.nq != 36 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected the project's floating-base G1 29-DoF MJCF in CSV joint order")
    data = mujoco.MjData(model)
    sensor = None
    if lidar:
        from readable_mimic.deployment.lidar import NativeLidar
        sensor = NativeLidar(model, data, {"lidar": lidar_settings or {}, "control_dt": 1 / fps})
    viewer = None
    try:
        if not headless:
            from mujoco import viewer as mujoco_viewer

            viewer = mujoco_viewer.launch_passive(model, data)
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = int(model.jnt_bodyid[0])
                viewer.cam.distance = 2.5
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15
        print(f"Playing {Path(motion_path).name}: {len(qpos)} frames at {fps:g} fps", flush=True)
        while True:
            start = time.perf_counter()
            for frame_index, frame_qpos in enumerate(qpos):
                if viewer is not None and not viewer.is_running():
                    return
                data.qpos[:] = frame_qpos
                data.time = frame_index / fps
                mujoco.mj_forward(model, data)
                if sensor is not None:
                    if frame_index == 0:
                        sensor.reset(data.qpos[:3])
                    sensor.scan(data.qpos[:3], data.xmat[model.jnt_bodyid[0]].reshape(3, 3))
                if snapshot is not None and frame_index == min(snapshot_frame, len(qpos) - 1):
                    import imageio.v3 as iio
                    from readable_mimic.deployment.lidar import draw_lidar
                    with mujoco.Renderer(model, height=480, width=640) as renderer:
                        camera = mujoco.MjvCamera()
                        camera.lookat[:] = data.qpos[:3] + [0, 0, .25]
                        camera.distance, camera.azimuth, camera.elevation = 4., 130., -18.
                        renderer.update_scene(data, camera=camera)
                        if sensor is not None:
                            draw_lidar(renderer.scene, sensor, append=True)
                        Path(snapshot).parent.mkdir(parents=True, exist_ok=True)
                        iio.imwrite(snapshot, renderer.render())
                if viewer is not None:
                    if sensor is not None:
                        from readable_mimic.deployment.lidar import draw_lidar
                        with viewer.lock():
                            draw_lidar(viewer.user_scn, sensor)
                    viewer.sync(state_only=True)
                    remaining = start + (frame_index + 1) / fps - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
            if not loop:
                break
    finally:
        if viewer is not None:
            viewer.close()
    print("Playback finished.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", default=None)
    parser.add_argument("--php", action="store_true", help="Play the one-command prepared PHP example")
    parser.add_argument("--mjcf", "--scene", dest="mjcf", type=Path, default=ROOT / "data/g1_description/g1_29dof.xml")
    parser.add_argument("--fps", type=float, help="Override rate; CSV defaults to 30, NPZ uses metadata.fps")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument(
        "--headless", action="store_true", help="Validate playback without a window or waiting"
    )
    parser.add_argument("--lidar", action="store_true", help="Show head-mounted virtual LiDAR and terrain rays")
    parser.add_argument("--lidar-rays", type=int, default=20000, help="Measurement rays per scan; display is subsampled")
    parser.add_argument("--snapshot", type=Path, help="Save one offscreen preview PNG")
    parser.add_argument("--snapshot-frame", type=int, default=160)
    parser.add_argument("--terrain-file", type=Path, help="PHP terrain NPY; defaults to the paired *_terrain.npy")
    parser.add_argument("--terrain-variant", type=int, default=0, help="Shared terrain-scene variant index for all boxes")
    args = parser.parse_args()
    if args.motion is None:
        if args.php:
            import json
            config = ROOT / "config.php_parkour.json"
            directory = json.loads(config.read_text(encoding="utf-8"))["motion_dir"] if config.exists() else "data/php_parkour_ready/motions"
            args.motion = ROOT / directory / "low-step__forward_walk0.5s_step0.5s_motion.npz"
        else:
            args.motion = ROOT / "data/amass/candidates/CMU__106__106_27_stageii.csv"
    try:
        play(args.motion, args.mjcf, args.fps, args.loop, args.headless, args.lidar, {"rays": args.lidar_rays}, args.snapshot, args.snapshot_frame, args.terrain_file, args.terrain_variant)
    except KeyboardInterrupt:
        print("\nPlayback interrupted.", flush=True)


if __name__ == "__main__":
    main()
