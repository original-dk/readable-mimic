"""Preset and customizable free-navigation terrains (unseen heights, spacing, multi-obstacle courses)."""

import json
from pathlib import Path


def _aabb_on_ground(x_center, y_center, length, width, height):
    """Axis-aligned box sitting on z=0 in 6-float [cx, cy, cz, hx, hy, hz] format."""
    return [float(x_center), float(y_center), float(height) / 2.0,
            float(length) / 2.0, float(width) / 2.0, float(height) / 2.0]


def build_steps_course(heights, spacing=1.5, depth=1.2, width=2.0, runup=2.0):
    """Build a customizable sequence of boxes with arbitrary heights and spacing."""
    boxes = []
    waypoints = []
    x = float(runup)
    for h in heights:
        cx = x + depth / 2.0
        if h > 0:
            boxes.append(_aabb_on_ground(cx, 0.0, depth, width, h))
        waypoints.append([cx, 0.0, 0.0])
        x += depth + float(spacing)
        if spacing > 0:
            waypoints.append([x - spacing / 2.0, 0.0, 0.0])
    waypoints.append([x + 0.5, 0.0, 0.0])
    return {
        "name": "custom_steps",
        "start": [0.0, 0.0, 0.78, 0.0],
        "boxes": boxes,
        "waypoints": waypoints,
    }


def preset_course(name):
    """Return a built-in free-navigation obstacle course."""
    if name == "flat":
        return {
            "name": "flat",
            "start": [0.0, 0.0, 0.78, 0.0],
            "boxes": [],
            "waypoints": [[2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        }
    if name == "step_0.5m":
        return {
            "name": "step_0.5m",
            "start": [0.0, 0.0, 0.78, 0.0],
            "boxes": [_aabb_on_ground(2.8, 0.0, 1.6, 2.0, 0.50)],
            "waypoints": [[2.8, 0.0, 0.0], [5.2, 0.0, 0.0]],
        }
    if name == "stairs":
        # Ascending stairs (0.20 -> 0.40 -> 0.60 m) with 0 spacing
        return {
            "name": "stairs",
            "start": [0.0, 0.0, 0.78, 0.0],
            "boxes": [
                _aabb_on_ground(2.2, 0.0, 0.6, 2.0, 0.20),
                _aabb_on_ground(2.8, 0.0, 0.6, 2.0, 0.40),
                _aabb_on_ground(3.8, 0.0, 1.4, 2.0, 0.60),
            ],
            "waypoints": [[2.2, 0.0, 0.0], [2.8, 0.0, 0.0], [4.0, 0.0, 0.0]],
        }
    if name == "parkour_course":
        # Continuous multi-obstacle combo: 0.25 m step -> gap -> unseen 0.50 m step -> gap -> 0.76 m climb
        return {
            "name": "parkour_course",
            "start": [0.0, 0.0, 0.78, 0.0],
            "boxes": [
                _aabb_on_ground(2.2, 0.0, 1.0, 2.0, 0.25),
                _aabb_on_ground(4.6, 0.0, 1.2, 2.0, 0.50),
                _aabb_on_ground(7.4, 0.0, 1.6, 2.0, 0.76),
            ],
            "waypoints": [
                [2.2, 0.0, 0.0],
                [3.4, 0.0, 0.0],
                [4.6, 0.0, 0.0],
                [5.9, 0.0, 0.0],
                [7.4, 0.0, 0.0],
                [9.5, 0.0, 0.0],
            ],
        }
    raise ValueError(f"Unknown preset course: {name!r}; choose from flat, step_0.5m, stairs, parkour_course")


def load_terrain_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "name": Path(path).stem,
        "start": list(data.get("start", [0.0, 0.0, 0.78, 0.0])),
        "boxes": list(data.get("boxes", [])),
        "waypoints": list(data.get("waypoints", [[3.0, 0.0, 0.0]])),
    }


def parse_waypoints(text):
    """Parse 'x1,y1,yaw1;x2,y2,yaw2' (yaw optional, defaults to 0.0)."""
    waypoints = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [float(v.strip()) for v in item.split(",")]
        if len(parts) == 2:
            waypoints.append([parts[0], parts[1], 0.0])
        elif len(parts) == 3:
            waypoints.append(parts)
        else:
            raise ValueError(f"Invalid waypoint {item!r}; expected x,y or x,y,yaw")
    if not waypoints:
        raise ValueError("At least one waypoint is required")
    return waypoints
