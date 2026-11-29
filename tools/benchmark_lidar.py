"""Measure the LiDAR/map path separately from physics and model training."""
import argparse
import json
import statistics
import time

import torch

from readable_mimic.config import load_config
from readable_mimic.kinematics import Kinematics
from readable_mimic.lidar import LidarPerception
from readable_mimic.motion import ReferenceMotion
from readable_mimic.robot import get_robot
from readable_mimic.terrain import configure_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.stairs.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--rays", type=int)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num-envs and --steps must be positive")
    config = load_config(args.config, restore_training_config=False)
    torch.set_num_threads(config.num_threads)
    robot = configure_scene(get_robot(config.robot), config)
    kinematics = Kinematics(robot, args.device)
    motion = ReferenceMotion.from_dir(config.motion_dir, robot, kinematics, args.device)
    state = motion.ref_state(torch.arange(args.num_envs, device=args.device) % motion.num_frames)
    settings = dict(config.lidar)
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
    if args.rays is not None:
        settings["rays"] = args.rays
    sensor = LidarPerception(robot, kinematics, args.num_envs, args.device, settings)
    sensor.update(state, torch.arange(args.num_envs, device=args.device))
    def measure(scan):
        times = []
        for _ in range(args.steps + 2):
            sensor.steps.fill_(sensor.period - 1 if scan else 0)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            sensor.update(state)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times[2:])
    print(json.dumps(dict(device=args.device, num_envs=args.num_envs, rays=sensor.config.rays,
                          batch_size=sensor.config.batch_size, scan_update_ms=measure(True),
                          between_scans_ms=measure(False) if sensor.period > 1 else None, steps=args.steps)), flush=True)


if __name__ == "__main__":
    main()
