"""Kinematic playback of G1 CSV (xyzw, 30 Hz) or processed NPZ (qpos wxyz, metadata fps)."""

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_motion(motion_path, fps=None):
    path = Path(motion_path)
    if path.suffix.lower() == ".npz":
        import json
        with np.load(path, allow_pickle=False) as archive:
            qpos = archive["qpos"].copy()
            metadata = json.loads(str(archive["metadata"])) if "metadata" in archive else {}
        if fps is None:
            if "fps" not in metadata:
                raise ValueError("NPZ requires metadata.fps or an explicit --fps")
            fps = metadata["fps"]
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


def play(motion_path, mjcf_path, fps=None, loop=False, headless=False, lidar=False, lidar_settings=None, snapshot=None, snapshot_frame=160):
    qpos, fps = load_motion(motion_path, fps)
    quaternion_norm = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    if np.any(quaternion_norm < 1e-8):
        raise ValueError("Motion contains a zero quaternion")
    qpos[:, 3:7] /= quaternion_norm

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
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
        spec.worldbody.add_light(pos=[0, -3, 5], dir=[0, 0, -1])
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
    parser.add_argument("--motion", default=ROOT / "data/amass/candidates/CMU__106__106_27_stageii.csv")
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
    args = parser.parse_args()
    try:
        play(args.motion, args.mjcf, args.fps, args.loop, args.headless, args.lidar, {"rays": args.lidar_rays}, args.snapshot, args.snapshot_frame)
    except KeyboardInterrupt:
        print("\nPlayback interrupted.", flush=True)


if __name__ == "__main__":
    main()
