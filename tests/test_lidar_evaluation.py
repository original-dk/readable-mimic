from types import SimpleNamespace

import torch

from readable_mimic.lidar import ElevationMap, LidarConfig, LidarPerception


def test_lidar_scan_is_causal_and_drops_previous_episode_map():
    lidar = LidarPerception.__new__(LidarPerception)
    config = LidarConfig()
    lidar.map = ElevationMap("cpu", config)
    lidar.period = 5
    lidar.step = 0
    calls = []

    def cast(state):
        calls.append(state[0].clone())
        point = state[0].clone()
        point[:, 2] = 0.25
        return state[0], point[:, None], torch.tensor([[len(calls) == 1]])

    lidar.sensor = SimpleNamespace(cast=cast)
    state = (torch.tensor([[0.0, 0.0, 1.0]]), torch.eye(3)[None])
    scan, known = lidar.scan(state, reset=True)
    assert scan.shape == (1, 187)
    assert scan[0, 93] == -0.75
    assert known[0, 93]
    assert scan[~known].eq(config.unknown_height).all()
    lidar.scan(state)
    assert len(calls) == 1
    scan, known = lidar.scan(state, reset=True)
    assert len(calls) == 2
    assert not known.any()
    assert scan.eq(config.unknown_height).all()
