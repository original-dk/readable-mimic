"""Regenerate reference contacts against the configured robot and fixed terrain."""

import argparse
import json
from pathlib import Path

from readable_mimic.config import load_config
from readable_mimic.contact_labels import label_archive, surface_distance  # noqa: F401
from readable_mimic.motion import ReferenceMotion
from readable_mimic.robot import get_robot
from readable_mimic.terrain import configure_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.stairs.json")
    args = parser.parse_args()
    config = load_config(args.config, restore_training_config=False)
    robot = configure_scene(get_robot(config.robot), config)
    for filename in ReferenceMotion.find_files(config.motion_dir, robot):
        print(json.dumps(label_archive(Path(filename), robot)), flush=True)


if __name__ == "__main__":
    main()
