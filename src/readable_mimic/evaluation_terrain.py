"""Select PHP evaluation geometry and regenerate oracle contacts in memory."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .contact_labels import label_arrays
from .terrain import load_box_variant


def prepare_evaluation_terrain(motion, robot, variant=None):
    if not robot.terrain_scenes:
        if variant is not None:
            raise ValueError("--terrain-variant requires a PHP terrain_manifest")
        return robot, None, None
    if len(motion.files) != 1:
        raise ValueError(
            "Evaluate PHP terrain policies one motion at a time with --motions <prepared motion name>"
        )
    path = Path(motion.files[0])
    if path.suffix == ".csv":
        if variant is not None:
            raise ValueError("--terrain-variant requires a PHP motion")
        return replace(robot, terrain_boxes=(), terrain_scenes=(), terrain_motion_names=()), None, None
    scene = dict(zip(robot.terrain_motion_names, robot.terrain_scenes))[path.name]
    if variant is None:
        selected = replace(
            robot, terrain_boxes=scene, terrain_scenes=(scene,), terrain_motion_names=(path.name,)
        )
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
        return (
            selected,
            None,
            {
                "variant": metadata.get("terrain_variant", 0),
                "contact_source": "prepared reference contacts",
                "reference_motion_changed": False,
                "geometry_changed_from_prepared": False,
            },
        )
    terrain_path = path.with_name(path.name.replace("_motion.npz", "_terrain.npy"))
    if terrain_path == path or not terrain_path.is_file():
        raise ValueError(f"Missing paired PHP terrain array: {terrain_path}")
    boxes = load_box_variant(terrain_path, variant)
    if len(boxes) and not np.allclose(boxes[:, 4:6], 0, atol=1e-6):
        raise ValueError("PHP height scans support yaw-only terrain boxes")
    prepared_boxes = np.asarray(scene).reshape(-1, 10)
    geometry_changed = prepared_boxes.shape != boxes.shape or not np.allclose(prepared_boxes, boxes)
    scene = tuple(map(tuple, boxes))
    selected = replace(robot, terrain_boxes=scene, terrain_scenes=(scene,), terrain_motion_names=(path.name,))
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(arrays["metadata"]))
    metadata["terrain_variant"] = variant
    arrays["metadata"] = np.array(json.dumps(metadata))
    # No IK or motion adaptation: only annotations and selected scene change.
    arrays, diagnostics = label_arrays(arrays, selected)
    info = {
        "variant": variant,
        "contact_source": "reference geometry relabelled for selected variant",
        "reference_motion_changed": False,
        "geometry_changed_from_prepared": geometry_changed,
        **diagnostics,
    }
    return selected, {motion.files[0]: arrays}, info
