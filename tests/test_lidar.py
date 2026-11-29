"""Visibility, causal maps, replay isolation and shared native/training sensors."""
import mujoco
import numpy as np
import pytest
import torch

from test_stairs_tracking import stairs_trainer as stairs_trainer
from readable_mimic.lidar import ElevationMap, HeadLidar, LidarConfig, query_snapshot
from readable_mimic.deployment.lidar import NativeLidar, draw_lidar
from readable_mimic.buffer import ReplayBuffer


def test_nearest_surface_blocks_farther_object(stairs_trainer):
    t = stairs_trainer
    sensor = HeadLidar(t.robot, t.kinematics, LidarConfig(rays=3), "cpu")
    sensor.pose = lambda state: (torch.tensor([[0., 0., 1.]]), torch.eye(3)[None])
    sensor.directions = torch.tensor([[1., 0., 0.], [0., 0., -1.], [-1., 0., 0.]])
    sensor.boxes = ((1., 0., 1., .1, .2, 1.), (2., 0., 1., .1, .2, 1.))
    origin, points, hit = sensor.cast(None)
    assert hit.tolist() == [[True, True, False]]
    torch.testing.assert_close(points[0, 0], torch.tensor([.9, 0., 1.]))
    torch.testing.assert_close(points[0, 1], torch.zeros(3))
    # Changing an occluded box cannot change measurements.
    sensor.boxes = (sensor.boxes[0], (2., 0., 1., .8, .2, 1.))
    torch.testing.assert_close(sensor.cast(None)[1], points)


def test_unobserved_map_reset_and_snapshot_queries(stairs_trainer):
    state = list(stairs_trainer.motion.ref_state(torch.tensor([0, 0])))
    state[0] = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    state[1] = torch.eye(3).expand(2, -1, -1)
    mapper = ElevationMap(2, "cpu", LidarConfig(rays=1))
    ids = torch.arange(2)
    mapper.reset(ids, state[0])
    context = mapper.snapshot(state)
    heights, known = query_snapshot(state, *context)
    assert not known.any()
    assert (heights == -4).all()
    points = torch.tensor([[[0., 0., .4]], [[0., 0., .7]]])
    mapper.integrate(ids, state[0], points, torch.ones(2, 1, dtype=torch.bool))
    snapshot, pose = mapper.snapshot(state)
    heights, known = query_snapshot(state, snapshot, pose)
    torch.testing.assert_close(heights[:, 93], torch.tensor([-.6, -.3]))
    assert known[:, 93].all()
    shifted = list(state)
    shifted[0] = state[0] + torch.tensor([[10., 0., 0.]])
    assert not query_snapshot(shifted, snapshot, pose)[1].any()
    mapper.reset(torch.tensor([0]), state[0][:1])
    assert not torch.isfinite(mapper.heights[0]).any()
    assert torch.isfinite(mapper.heights[1]).any()
    # A replay snapshot is unchanged by later scans and resets.
    torch.testing.assert_close(query_snapshot(state, snapshot, pose)[0], heights)
    with pytest.raises(ValueError, match="fallback is disabled"):
        query_snapshot(state, None, None)


def test_native_and_torch_head_mount_and_measurements(stairs_trainer):
    t = stairs_trainer
    config = {**t.config.lidar, "rays": 1024}
    sensor = HeadLidar(t.robot, t.kinematics, LidarConfig(**config), "cpu")
    model = mujoco.MjModel.from_xml_path(str(t.config.scene_path))
    data = mujoco.MjData(model)
    with np.load(t.motion.files[0]) as motion:
        data.qpos[:] = motion["qpos"][160]
    mujoco.mj_forward(model, data)
    native = NativeLidar(model, data, {"lidar": config})
    native.reset(data.qpos[:3])
    origin, points, hit = sensor.cast(t.motion.ref_state(torch.tensor([160])))
    np.testing.assert_allclose(origin[0].numpy(), native.latest_cloud[0], atol=3e-4)
    # The reference library quantizes joints to FP16; compare with identical exact joint inputs.
    state = list(t.motion.ref_state(torch.tensor([160])))
    state[4] = torch.tensor(data.qpos[7:], dtype=torch.float32)[None]
    state[1] = torch.tensor(data.xmat[model.body("pelvis").id].reshape(3, 3), dtype=torch.float32)[None]
    origin, points, hit = sensor.cast(state)
    np.testing.assert_allclose(origin[0].numpy(), native.latest_cloud[0], atol=2e-5)
    np.testing.assert_array_equal(hit[0].numpy(), native.latest_cloud[2])
    np.testing.assert_allclose(points[0].numpy(), native.latest_cloud[1], atol=2e-4)
    scene = mujoco.MjvScene(model, maxgeom=400)
    draw_lidar(scene, native)
    assert 1 < scene.ngeom <= 321


def test_replay_owns_map_snapshot_and_preserves_pose():
    buffer = ReplayBuffer(3, 1, "cpu", 1, 1, window_length=1, history_length=1, lidar=True)
    transition = {name: torch.zeros((1, *storage.shape[2:]), dtype=storage.dtype)
                  for name, storage in buffer.data.items()}
    transition["terrain_map"].fill_(.5)
    transition["terrain_pose"][:] = torch.tensor([1., 2., 3., 1., 0.])
    buffer.add(transition)
    transition["terrain_map"].fill_(9)
    start, history = buffer.starts_at(torch.tensor([0]), torch.tensor([0]))
    assert (start["terrain_map"] == .5).all()
    torch.testing.assert_close(start["terrain_pose"], torch.tensor([[1., 2., 3., 1., 0.]]))
