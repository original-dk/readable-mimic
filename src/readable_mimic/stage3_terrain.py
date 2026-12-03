"""Procedural multi-obstacle terrain tiles packed into a single Genesis atlas for Stage 3 RL."""

import math
import numpy as np
import torch


def _box_10(cx, cy, length, width, height):
    """Axis-aligned box sitting on z=0 in 10-float [cx, cy, cz, qw, qx, qy, qz, sx, sy, sz] format."""
    return (float(cx), float(cy), float(height) / 2.0, 1.0, 0.0, 0.0, 0.0, float(length), float(width), float(height))


def _sample_tile(rng, kind):
    """Return (boxes, waypoints) in tile-local coordinates with robot starting near (0, 0)."""
    if kind == "flat":
        d1 = rng.uniform(2.5, 4.5)
        yaw1 = rng.uniform(-0.8, 0.8)
        d2 = rng.uniform(2.5, 4.5)
        x2 = d1 + d2 * math.cos(yaw1)
        y2 = d2 * math.sin(yaw1)
        return [], [(d1, 0.0, yaw1), (x2, y2, yaw1)]

    if kind == "single_box":
        runup = rng.uniform(1.5, 3.0)
        height = rng.uniform(0.15, 0.80)
        depth = rng.uniform(1.0, 1.8)
        width = rng.uniform(1.8, 2.6)
        cy = rng.uniform(-0.25, 0.25)
        cx = runup + depth / 2.0
        boxes = [_box_10(cx, cy, depth, width, height)]
        waypoints = [(cx, cy, 0.0), (cx + depth / 2.0 + 1.5, cy, 0.0)]
        return boxes, waypoints

    if kind == "stairs":
        runup = rng.uniform(1.5, 2.5)
        n_steps = int(rng.integers(2, 4))
        rise = rng.uniform(0.15, 0.26)
        step_depth = rng.uniform(0.55, 0.90)
        width = rng.uniform(1.8, 2.4)
        boxes, waypoints = [], []
        x = runup
        for i in range(n_steps):
            h = (i + 1) * rise
            d = step_depth if i < n_steps - 1 else rng.uniform(1.2, 1.8)
            cx = x + d / 2.0
            boxes.append(_box_10(cx, 0.0, d, width, h))
            waypoints.append((cx, 0.0, 0.0))
            x += d
        return boxes, waypoints

    # Continuous multi-obstacle parkour course (2-3 boxes with random heights and gaps)
    n_boxes = int(rng.integers(2, 4))
    width = rng.uniform(1.8, 2.4)
    boxes, waypoints = [], []
    x = rng.uniform(1.6, 2.4)
    for _ in range(n_boxes):
        h = rng.uniform(0.20, 0.76)
        d = rng.uniform(1.0, 1.6)
        cy = rng.uniform(-0.2, 0.2)
        cx = x + d / 2.0
        boxes.append(_box_10(cx, cy, d, width, h))
        waypoints.append((cx, cy, 0.0))
        gap = rng.uniform(0.9, 1.8)
        x += d + gap
        waypoints.append((x - gap / 2.0, cy, 0.0))
    waypoints.append((x + 0.5, 0.0, 0.0))
    return boxes, waypoints


class ProceduralTerrainAtlas:
    """Packs procedural obstacle tiles into one shared scene with per-tile box and waypoint tensors."""

    def __init__(self, num_tiles=64, seed=0, device="cpu", tile_size=(16.0, 10.0)):
        rng = np.random.default_rng(seed)
        kinds = ("flat", "single_box", "stairs", "parkour")
        probs = (0.15, 0.35, 0.25, 0.25)

        cols = max(1, int(math.ceil(math.sqrt(num_tiles))))
        sx, sy = float(tile_size[0]), float(tile_size[1])
        origins = np.zeros((num_tiles, 3), dtype=np.float32)
        low = np.zeros((num_tiles, 2), dtype=np.float32)
        high = np.zeros((num_tiles, 2), dtype=np.float32)

        tile_boxes_list = []
        tile_waypoints_list = []
        packed_boxes = []

        for i in range(num_tiles):
            kind = str(rng.choice(kinds, p=probs))
            boxes, waypoints = _sample_tile(rng, kind)
            row, col = divmod(i, cols)
            ox, oy = col * sx, row * sy
            origins[i] = (ox, oy, 0.0)
            low[i] = (-2.0, -sy / 2.0 + 1.0)
            high[i] = (sx - 2.5, sy / 2.0 - 1.0)
            tile_boxes_list.append(boxes)
            tile_waypoints_list.append(waypoints)
            for b in boxes:
                packed_boxes.append((b[0] + ox, b[1] + oy, *b[2:]))

        max_boxes = max((len(b) for b in tile_boxes_list), default=1)
        max_wps = max(len(w) for w in tile_waypoints_list)
        box_tensor = torch.zeros(num_tiles, max(max_boxes, 1), 10, device=device, dtype=torch.float32)
        wp_tensor = torch.zeros(num_tiles, max_wps, 3, device=device, dtype=torch.float32)
        wp_counts = torch.zeros(num_tiles, device=device, dtype=torch.long)

        for i, (boxes, wps) in enumerate(zip(tile_boxes_list, tile_waypoints_list)):
            if boxes:
                box_tensor[i, : len(boxes)] = torch.tensor(boxes, device=device, dtype=torch.float32)
            wp_tensor[i, : len(wps)] = torch.tensor(wps, device=device, dtype=torch.float32)
            if len(wps) < max_wps:
                wp_tensor[i, len(wps) :] = wp_tensor[i, len(wps) - 1]
            wp_counts[i] = len(wps)

        self.num_tiles = num_tiles
        self.boxes = tuple(packed_boxes)
        self.origins = torch.tensor(origins, device=device, dtype=torch.float32)
        self.low = torch.tensor(low, device=device, dtype=torch.float32)
        self.high = torch.tensor(high, device=device, dtype=torch.float32)
        self.tile_boxes = box_tensor
        self.waypoints = wp_tensor
        self.waypoint_counts = wp_counts
