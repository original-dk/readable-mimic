"""NumPy deployment inputs matching data_transforms.py, without Torch or xi."""

import numpy as np


def yaw_matrix(rotation):
    x, y = rotation[0, 0], rotation[1, 0]
    norm = np.sqrt(x * x + y * y + 1e-9)
    cosine, sine = x / norm, y / norm
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], dtype=np.float32)


def compute_observation(
    base_rot_mat_w, base_ang_vel, joint_pos, joint_vel, last_action, ref_base_rot_mat_w, default_joint_pos
):
    return np.concatenate(
        (
            joint_pos - default_joint_pos,
            joint_vel,
            base_ang_vel,
            -base_rot_mat_w[2, :],
            last_action,
        )
    ).astype(np.float32)


def compute_command(motion, frame, end_frame, command_frames, *, settings=None, base_pos=None, base_rotation=None, terrain_scan=None):
    if settings is not None and settings.get("policy_command", "motion") == "contact":
        if base_pos is None or base_rotation is None:
            raise ValueError("Contact deployment requires the current robot base pose")
        world_to_yaw = yaw_matrix(base_rotation).T
        if settings.get("terrain_source", "lidar") == "geometry":
            x, y = np.meshgrid(np.arange(-4, 5) * .1, np.arange(-3, 4) * .1, indexing="ij")
            world = base_pos[:2] + np.stack((x.ravel(), y.ravel()), -1) @ world_to_yaw[:2, :2]
            heights = np.zeros(63)
            for cx, cy, cz, sx, sy, sz in settings["terrain_boxes"]:
                inside = (np.abs(world[:, 0] - cx) <= sx) & (np.abs(world[:, 1] - cy) <= sy)
                heights = np.maximum(heights, np.where(inside, cz + sz, 0.))
            terrain_scan = heights - base_pos[2]
        elif settings.get("terrain_source", "lidar") != "lidar":
            raise ValueError("Unknown terrain source")
        if terrain_scan is None:
            raise ValueError("Contact deployment requires a LiDAR map scan; geometry fallback is disabled")
        heights = np.asarray(terrain_scan).reshape(63)
        targets = (motion["contact_targets"][frame] - base_pos) @ world_to_yaw.T
        valid = motion["target_valid"][frame] & (np.abs(targets[:, 0]) <= .8) & (np.abs(targets[:, 1]) <= .5)
        targets = np.where(valid[:, None], targets, 0.)
        goal_frame = min(frame + round(settings.get("contact_goal_lookahead_s", 1.) / .02), end_frame)
        delta = (world_to_yaw @ (motion["base_pos_w"][goal_frame] - base_pos))[:2]
        direction = delta / max(np.linalg.norm(delta), .3)
        relative = world_to_yaw @ yaw_matrix(motion["base_rot_mat_w"][goal_frame])
        heading = np.arctan2(relative[1, 0], relative[0, 0])
        return np.concatenate((heights, targets.ravel(), direction, [heading])).astype(np.float32)[None]
    future = np.minimum(frame + np.arange(1, command_frames + 1), end_frame)
    world_to_heading = yaw_matrix(motion["base_rot_mat_w"][frame]).T
    return (
        np.concatenate(
            (
                (world_to_heading @ (motion["base_pos_w"][future] - motion["base_pos_w"][frame])[..., None])[
                    ..., 0
                ],
                (world_to_heading @ motion["base_rot_mat_w"][future])[..., :, :2].reshape(command_frames, 6),
                motion["base_lin_vel"][future],
                motion["base_ang_vel"][future],
                motion["joint_pos"][future],
                motion["joint_vel"][future] * 0.1,
            ),
            axis=-1,
        )
        .reshape(1, -1)
        .astype(np.float32)
    )


def rotation_matrix(quaternion):
    import mujoco

    values = np.empty(9)
    mujoco.mju_quat2Mat(values, np.asarray(quaternion, dtype=np.float64))
    return values.reshape(3, 3)
