"""Train a task encoder on PHP through the standard motion training loop."""

import argparse
from pathlib import Path

from .config import load_config
from .trainer import Trainer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True, help="Frozen motion checkpoint")
    parser.add_argument("--func-encoder", required=True, help="Initial task encoder checkpoint")
    parser.add_argument("--output", default="runs/umi_php_step2_replay")
    parser.add_argument("--iterations", type=int, help="Override the training iterations from config")
    args = parser.parse_args(argv)
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")

    config = load_config(args.config, restore_training_config=False)
    if not config.terrain_manifest:
        parser.error("PHP task encoder training requires terrain_manifest")
    config.motion_dir = None
    config.resume = None
    if args.iterations is not None:
        config.iterations = args.iterations
    config.log_dir = str(Path(args.output).resolve())
    Trainer(config, frozen_checkpoint=args.checkpoint, encoder_checkpoint=args.func_encoder).run()


if __name__ == "__main__":
    main()
