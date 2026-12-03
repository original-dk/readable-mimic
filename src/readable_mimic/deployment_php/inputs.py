"""Pure NumPy inputs for reference-free PHP deployment: goal, geometry scan and LiDAR fill."""

import math
import numpy as np

from readable_mimic.deployment.inputs import rotation_matrix, yaw_matrix


def goal_command(base_pos, base_rot, target_xy, target_yaw, radius=0.30):
    """Bounded horizontal direction and relative yaw in the robot's heading frame."""
    world_to_heading = yaw_matrix(base_rot).T
    displacement = np.asarray(target_xy, dtype=np.float32) - np.asarray(base_pos[:2], dtype=np.float32)
    direction = world_to_heading[:2, :2] @ displacement
    norm = float(np.linalg.norm(direction))
    direction = direction / max(norm, float(radius))
    robot_yaw = math.atan2(float(base_rot[1, 0]), float(base_rot[0, 0]))
    rel_yaw = (float(target_yaw) - robot_yaw + math.pi) % (2 * math.pi) - math.pi
    return np.array([direction[0], direction[1], rel_yaw], dtype=np.float32)


def _normalize_box(box):
    values = np.asarray(box, dtype=np.float64)
    if len(values) == 6:
        return values[:3], values[3:], np.eye(3)
    if len(values) == 10:
        quat = values[3:7] / np.linalg.norm(values[3:7])
        return values[:3], values[7:] / 2.0, rotation_matrix(quat)
    raise ValueError("Boxes require 6 (cx,cy,cz,hx,hy,hz) or 10 (cx,cy,cz,qw,qx,qy,qz,sx,sy,sz) floats")


def height_scan_boxes(base_pos, base_rot, boxes, shape=(17, 11)):
    """Exact NumPy 17x11 terrain height scan relative to pelvis z."""
    rows, cols = shape
    x = (np.arange(rows, dtype=np.float64) - (rows - 1) / 2) * 0.1
    y = (np.arange(cols, dtype=np.float64) - (cols - 1) / 2) * 0.1
    gx, gy = np.meshgrid(x, y, indexing="ij")
    grid = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    world_xy = base_pos[:2] + grid @ yaw_matrix(base_rot)[:2, :2].T
    heights = np.zeros(rows * cols, dtype=np.float64)
    for box in boxes:
        center, half, rot = _normalize_box(box)
        # Yaw-aligned box projection in local XY
        delta = world_xy - center[:2]
        local_xy = delta @ rot[:2, :2]
        inside = (np.abs(local_xy[:, 0]) <= half[0]) & (np.abs(local_xy[:, 1]) <= half[1])
        top = center[2] + half[2]
        heights = np.where(inside, np.maximum(heights, top), heights)
    return (heights - base_pos[2]).astype(np.float32)


def fill_unknown_scan(scan, known, base_z, shape=(17, 11), steps=16):
    """Iterative 3x3 minimum propagation in NumPy, matching readable_mimic.lidar.fill_unknown_scan."""
    if np.all(known):
        return scan.astype(np.float32)
    grid = scan.reshape(shape).astype(np.float32)
    mask = known.reshape(shape).astype(bool)
    cur = np.where(mask, grid, np.inf)
    for _ in range(steps):
        if mask.all():
            break
        padded = np.pad(cur, 1, constant_values=np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
        propagated = windows.min(axis=(-1, -2))
        cur = np.where(mask, cur, propagated)
        mask = np.isfinite(cur)
    return np.where(mask, cur, -float(base_z)).ravel().astype(np.float32)
