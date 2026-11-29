"""Unpack the locally downloaded PHP motion/terrain bundles without modifying originals."""

import argparse
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ("locomotion", "low-step", "high-step", "low-climb-76", "high-climb-76")


def unpack(archive, destination):
    destination = Path(destination).resolve()
    # Generated locomotion names exceed Windows' legacy 260-character path limit.
    if os.name == "nt" and not str(destination).startswith("\\\\?\\"):
        destination = Path("\\\\?\\" + str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive, "r:gz") as bundle:
        for entry in bundle:
            relative = PurePosixPath(entry.name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in entry.name or ":" in entry.name:
                raise ValueError(f"Unsafe archive member: {entry.name}")
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive member escapes destination: {entry.name}")
            if entry.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not entry.isfile():
                raise ValueError(f"Unsupported archive member: {entry.name}")
            if target.suffix not in (".npz", ".npy", ".md"):
                raise ValueError(f"Unexpected PHP bundle file: {entry.name}")
            if target.exists():
                if not target.is_file() or target.stat().st_size != entry.size:
                    raise FileExistsError(f"Existing file differs in size; preserving it: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            count += target.name.endswith("_motion.npz")
    print(f"{archive}: {count} motions in {destination}", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/php_parkour")
    parser.add_argument("--bundle", choices=(*BUNDLES, "all"), default="low-step")
    args = parser.parse_args()
    for name in BUNDLES if args.bundle == "all" else (args.bundle,):
        unpack(args.data_dir / f"php-motions-{name}-v1.tar.gz", args.data_dir / name)


if __name__ == "__main__":
    main()
