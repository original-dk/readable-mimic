"""Visibility, causal maps, replay isolation and shared native/training sensors."""
import mujoco
import numpy as np
import pytest
import torch

from test_stairs_tracking import stairs_trainer as stairs_trainer
from readable_mimic.lidar import ElevationMap, HeadLidar, LidarConfig, LidarPerception, query_snapshot
from readable_mimic.deployment.lidar import NativeLidar, draw_lidar
from readable_mimic.buffer import ReplayBuffer


def test_rotated_php_boxes_match_mujoco_first_hits():
    from readable_mimic.terrain import add_boxes

    sensor = HeadLidar.__new__(HeadLidar)
    sensor.device = "cpu"
    sensor.config = LidarConfig(rays=256)
    angle = .63
    boxes = ((1., .2, .6, np.cos(angle / 2), 0., 0., np.sin(angle / 2), 1., .4, 1.2),
             (2., 0., .5, 1., 0., 0., 0., .3, 1., 1.))
    sensor.boxes = boxes
    generator = torch.Generator().manual_seed(7)
    directions = torch.randn(256, 3, generator=generator)
    sensor.directions = directions / directions.norm(dim=-1, keepdim=True)
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1])
    add_boxes(spec, boxes)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Includes a point inside the first box and a point above both boxes.
    origins = torch.tensor([[0., 0., 1.], [1., .2, .6], [1., .2, 2.]])
    _, points, hit = sensor.cast_pose(origins, torch.eye(3).expand(3, -1, -1))
    for batch, origin in enumerate(origins):
        for index, direction in enumerate(sensor.directions):
            distance = mujoco.mj_ray(model, data, origin.double().numpy(), direction.double().numpy(),
                                     None, 1, -1, np.array([-1], dtype=np.int32))
            expected = sensor.config.range_min <= distance <= sensor.config.range_max
            assert bool(hit[batch, index]) == expected
            if expected:
                np.testing.assert_allclose(points[batch, index].numpy(),
                                           origin.numpy() + distance * direction.numpy(), atol=2e-5)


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


def test_mount_chain_matches_full_fk_without_computing_limbs(stairs_trainer, monkeypatch):
    t = stairs_trainer
    state = t.motion.ref_state(torch.tensor([0, 70, 150, 250, 400]))
    sensor = HeadLidar(t.robot, t.kinematics, LidarConfig(rays=16), "cpu")
    p, r = t.kinematics.forward(*state, all_bodies=True)[:2]
    expected_p = p[:, sensor.owner] + (r[:, sensor.owner] @ sensor.offset[:, None]).squeeze(-1)
    expected_r = r[:, sensor.owner] @ sensor.rotation
    def unexpected(*args, **kwargs):
        raise AssertionError("LiDAR must not compute whole-body FK")
    monkeypatch.setattr(t.kinematics, "forward", unexpected)
    actual_p, actual_r = sensor.pose(state)
    torch.testing.assert_close(actual_p, expected_p, rtol=0, atol=0)
    torch.testing.assert_close(actual_r, expected_r, rtol=1e-6, atol=1e-7)
    assert len(sensor.pose_chain) < t.kinematics.num_bodies // 2


def test_batching_and_subset_reset_preserve_other_maps(stairs_trainer):
    t = stairs_trainer
    state = t.motion.ref_state(torch.tensor([0, 100, 200]))
    contexts = []
    for batch_size in (1, 3):
        sensor = LidarPerception(t.robot, t.kinematics, 3, "cpu", {**t.config.lidar, "rays": 512, "batch_size": batch_size})
        contexts.append(sensor.update(state, torch.arange(3)))
    for a, b in zip(*contexts):
        torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)
    old = sensor.map.heights[[0, 2]].clone()
    old_steps = sensor.steps.clone()
    maps, poses = sensor.update(state, reset_ids=torch.tensor([1]), snapshot_ids=torch.tensor([1]))
    assert maps.shape == (1, 187)
    assert poses.shape == (1, 5)
    torch.testing.assert_close(sensor.map.heights[[0, 2]], old, rtol=0, atol=0)
    torch.testing.assert_close(sensor.steps[[0, 2]], old_steps[[0, 2]])
