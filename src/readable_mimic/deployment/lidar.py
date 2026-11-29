"""NumPy head LiDAR for native playback, with the same geometric mapper as training.

Only plane and axis-aligned box terrain is supported. Robot self-occlusion and
LiDAR odometry estimation are not simulated. No Torch imports are needed.
"""
import math
import mujoco
import numpy as np


def mount_rotation(rpy_degrees):
    roll, pitch, yaw = np.deg2rad(rpy_degrees)
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


class NativeLidar:
    def __init__(self, model, data, settings):
        self.model, self.data = model, data
        mujoco.mj_forward(model, data)
        self.config = dict(body="head_link", offset=[0., 0., .56], rays=20000,
                           range_min=.1, range_max=6., elevation_min=-7., elevation_max=52., rotation_rpy_deg=[180., 30., 0.],
                           frequency=10., resolution=.03, noise_std=0., unknown_height=-4.)
        self.config.update(settings.get("lidar", {}))
        c = self.config
        if c["rays"] < 1 or not 0 <= c["range_min"] < c["range_max"] or not 0 < c["frequency"] <= 50 or c["resolution"] <= 0:
            raise ValueError("Invalid LiDAR settings")
        self.body_id = model.body(c["body"]).id
        self.mount_rotation = mount_rotation(c["rotation_rpy_deg"])
        self.period = max(1, round(50 / c["frequency"]))
        self.dt = settings.get("control_dt", .02)
        self.period = max(1, round(1 / (self.dt * c["frequency"])))
        i = np.arange(c["rays"], dtype=np.float32)
        azimuth = i * np.float32(math.pi * (3 - math.sqrt(5)))
        low, high = math.sin(math.radians(c["elevation_min"])), math.sin(math.radians(c["elevation_max"]))
        vertical = low + (high - low) * (i + .5) / c["rays"]
        horizontal = np.sqrt(1 - vertical**2)
        self.directions = np.stack((horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), vertical), -1)
        self.boxes = []
        for geom in range(model.ngeom):
            if model.body_weldid[model.geom_bodyid[geom]] != 0:
                continue
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                if not np.allclose(data.geom_xmat[geom].reshape(3, 3), np.eye(3)):
                    raise ValueError("LiDAR box backend requires axis-aligned terrain")
                self.boxes.append((data.geom_xpos[geom].copy(), model.geom_size[geom].copy()))
            elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
                if not np.allclose(data.geom_xpos[geom, 2], 0):
                    raise ValueError("LiDAR plane must be at z=0")
            else:
                raise ValueError("LiDAR backend supports only plane/box static terrain")
        self.shape = (round(6 / c["resolution"]) + 1, round(3 / c["resolution"]) + 1)
        self.heights = np.full(self.shape, -np.inf)
        self.center = np.zeros(2)
        self.steps = 0
        self.latest_cloud = None

    def reset(self, base_position):
        self.heights.fill(-np.inf)
        self.center[:] = base_position[:2]
        self.steps = 0
        self.measure()

    def measure(self):
        c = self.config
        body_rotation = self.data.xmat[self.body_id].reshape(3, 3)
        origin = self.data.xpos[self.body_id] + body_rotation @ np.asarray(c["offset"])
        rotation = body_rotation @ self.mount_rotation
        directions = self.directions @ rotation.T
        dz = directions[:, 2]
        distance = np.full(len(directions), np.inf)
        np.divide(-origin[2], dz, out=distance, where=dz < -1e-8)
        distance[distance < 0] = np.inf
        for center, half in self.boxes:
            parallel = np.abs(directions) < 1e-8
            safe = np.where(parallel, 1., directions)
            a, b = (center - half - origin) / safe, (center + half - origin) / safe
            near = np.where(parallel, -np.inf, np.minimum(a, b)).max(-1)
            far = np.where(parallel, np.inf, np.maximum(a, b)).min(-1)
            outside = (parallel & ((origin < center - half) | (origin > center + half))).any(-1)
            candidate = np.where(near >= 0, near, far)
            valid = ~outside & (far >= np.maximum(near, 0)) & (candidate >= 0)
            distance = np.minimum(distance, np.where(valid, candidate, np.inf))
        hit = (distance >= c["range_min"]) & (distance <= c["range_max"])
        distance = np.minimum(distance, c["range_max"])
        if c["noise_std"]:
            distance = np.clip(distance + np.random.normal(0, c["noise_std"], len(distance)), 0, c["range_max"])
        points = origin + directions * distance[:, None]
        self.latest_cloud = (origin.copy(), points, hit)
        relative = (points[:, :2] - self.center) / c["resolution"]
        indices = np.rint(relative + (np.asarray(self.shape) - 1) / 2).astype(int)
        valid = hit & (indices >= 0).all(-1) & (indices < np.asarray(self.shape)).all(-1)
        np.maximum.at(self.heights, (indices[valid, 0], indices[valid, 1]), points[valid, 2])

    def scan(self, base_position, base_rotation, shape=(9, 7)):
        if self.steps and self.steps % self.period == 0:
            if (np.abs(base_position[:2] - self.center) > [2., 1.]).any():
                self.heights.fill(-np.inf)
                self.center[:] = base_position[:2]
            self.measure()
        self.steps += 1
        known = np.isfinite(self.heights)
        values = np.where(known, self.heights, np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, 3, constant_values=np.inf), (7, 7))
        filled = np.where(known, self.heights, windows.min(axis=(-1, -2)))
        from .inputs import yaw_matrix
        x, y = np.meshgrid((np.arange(shape[0]) - (shape[0] - 1) / 2) * .1,
                           (np.arange(shape[1]) - (shape[1] - 1) / 2) * .1, indexing="ij")
        world = base_position[:2] + np.stack((x.ravel(), y.ravel()), -1) @ yaw_matrix(base_rotation)[:2, :2].T
        indices = np.rint((world - self.center) / self.config["resolution"] + (np.asarray(self.shape) - 1) / 2).astype(int)
        inside = (indices >= 0).all(-1) & (indices < np.asarray(self.shape)).all(-1)
        indices = np.clip(indices, 0, np.asarray(self.shape) - 1)
        heights = filled[indices[:, 0], indices[:, 1]]
        valid = inside & np.isfinite(heights)
        self.last_known = valid
        return np.where(valid, heights - base_position[2], self.config["unknown_height"]).astype(np.float32)


def draw_lidar(scene, sensor, max_rays=64, append=False):
    """Visual-only mount marker, sampled beams and hit points; no added mass/collisions."""
    if sensor.latest_cloud is None:
        return
    origin, points, hits = sensor.latest_cloud
    if not append:
        scene.ngeom = 0
    def add(kind, size, pos, color, matrix=None):
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size, dtype=float), np.asarray(pos, dtype=float),
                          np.eye(3).ravel() if matrix is None else matrix.ravel(), np.asarray(color, dtype=np.float32))
        scene.ngeom += 1
        return geom
    rotation = sensor.data.xmat[sensor.body_id].reshape(3, 3)
    mount = sensor.data.xpos[sensor.body_id] + rotation @ np.asarray(sensor.config["offset"])
    add(mujoco.mjtGeom.mjGEOM_CYLINDER, [.035, .035, .025], mount, [.1, .3, .95, 1], rotation @ sensor.mount_rotation)
    stride = max(1, math.ceil(len(points) / max_rays))
    for point, hit in zip(points[::stride], hits[::stride]):
        geom = add(mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], origin, [.2, 1, .3, .35] if hit else [.3, .5, 1, .12])
        if geom is not None:
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 1., origin, point)
        if hit:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [.008, .008, .008], point, [1, .25, .1, 1])
