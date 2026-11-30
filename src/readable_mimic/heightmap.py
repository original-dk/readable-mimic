"""Static world-space terrain atlas. No box iteration is performed by queries."""
from __future__ import annotations

import math

import numpy as np
import torch

from .rotations import yaw_mat


class StaticHeightMaps:
    """Ragged scene maps packed into one atlas, queried by signed scene IDs.

    Negative context -id-1 reflects query y for WM mirror augmentation. Maps are
    sampled at the nearest node: bilinear interpolation would invent stair ramps.
    Outside a map's box bounds the known infinite ground plane has height zero.
    """

    def __init__(self, scenes, device, resolution=.01, max_cells=64_000_000):
        if not math.isfinite(resolution) or resolution <= 0 or max_cells < 1:
            raise ValueError("Heightmap resolution and cell budget must be positive")
        self.resolution = float(resolution)
        unique, lookup, mapping = [], {}, []
        total = 0
        for scene in scenes:
            boxes = self.canonical_boxes(scene)
            key = boxes.tobytes()
            if key not in lookup:
                if len(boxes):
                    c = 1 - 2 * boxes[:, 6] ** 2
                    s = 2 * boxes[:, 3] * boxes[:, 6]
                    hx, hy = boxes[:, 7] / 2, boxes[:, 8] / 2
                    ext = np.c_[abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy]
                    lower = np.floor((boxes[:, :2] - ext).min(0) / resolution) - 2
                    upper = np.ceil((boxes[:, :2] + ext).max(0) / resolution) + 2
                    counts = upper - lower + 1
                    if not np.isfinite(counts).all() or (counts > max_cells).any():
                        raise ValueError("Static heightmap exceeds cell budget; increase resolution/max_cells")
                    shape = tuple(int(v) for v in counts)
                    origin = lower * resolution
                else:
                    shape, origin = (1, 1), np.zeros(2)
                cells = math.prod(shape)
                if total + cells > max_cells:
                    raise ValueError(f"Static heightmaps exceed {max_cells} cells at resolution={resolution}; "
                                     "increase geometry_heightmap.resolution/max_cells or disable the atlas")
                lookup[key] = len(unique)
                unique.append((boxes, origin, shape, total))
                total += cells
            mapping.append(lookup[key])
        atlas = np.zeros(total, np.float32)
        for boxes, origin, shape, offset in unique:
            grid = atlas[offset:offset + math.prod(shape)].reshape(shape)
            # Initialization only: fill each box's AABB rather than every scene cell.
            for box in boxes:
                c, s = 1 - 2 * box[6] ** 2, 2 * box[3] * box[6]
                hx, hy = box[7] / 2, box[8] / 2
                ext = np.array([abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy])
                first = np.maximum(0, np.floor((box[:2] - ext - origin) / resolution).astype(int) - 1)
                last = np.minimum(shape, np.ceil((box[:2] + ext - origin) / resolution).astype(int) + 2)
                x = origin[0] + np.arange(first[0], last[0]) * resolution - box[0]
                y = origin[1] + np.arange(first[1], last[1]) * resolution - box[1]
                inside = ((abs(c * x[:, None] + s * y[None, :]) <= hx + 1e-9) &
                          (abs(-s * x[:, None] + c * y[None, :]) <= hy + 1e-9))
                view = grid[first[0]:last[0], first[1]:last[1]]
                np.maximum(view, np.where(inside, box[2] + box[9] / 2, 0.), out=view)
        self.values = torch.as_tensor(atlas, device=device)
        self.origins = torch.tensor(np.array([unique[i][1] for i in mapping]), dtype=torch.float32, device=device)
        self.shapes = torch.tensor([unique[i][2] for i in mapping], dtype=torch.long, device=device)
        self.offsets = torch.tensor([unique[i][3] for i in mapping], dtype=torch.long, device=device)
        self.grids = {}
        for shape in ((9, 7), (17, 11)):
            self.grids[shape] = self.make_grid(shape, device)
        self.num_unique = len(unique)

    @staticmethod
    def canonical_boxes(scene):
        boxes = []
        for box in scene:
            if len(box) == 6:
                box = (*box[:3], 1., 0., 0., 0., *(2 * x for x in box[3:]))
            boxes.append(box)
        result = np.asarray(boxes, dtype=np.float64).reshape(-1, 10)
        if len(result):
            norms = np.linalg.norm(result[:, 3:7], axis=-1, keepdims=True)
            if not np.isfinite(result).all() or (norms < 1e-8).any() or (result[:, 7:] <= 0).any():
                raise ValueError("Invalid static heightmap box geometry")
            result[:, 3:7] /= norms
            if not np.allclose(result[:, 4:6], 0, atol=1e-6):
                raise ValueError("Static heightmaps support yaw-only boxes")
        return result

    @staticmethod
    def make_grid(shape, device):
        x = (torch.arange(shape[0], device=device, dtype=torch.float32) - (shape[0] - 1) / 2) * .1
        y = (torch.arange(shape[1], device=device, dtype=torch.float32) - (shape[1] - 1) / 2) * .1
        gx, gy = torch.meshgrid(x, y, indexing="ij")
        return torch.stack((gx.flatten(), gy.flatten(), torch.zeros_like(gx).flatten()), -1)

    def height_at(self, xy, context):
        mirrored = context < 0
        scene = torch.where(mirrored, -context - 1, context)
        x = xy[..., 0]
        y = torch.where(mirrored[..., None], -xy[..., 1], xy[..., 1])
        origin = self.origins[scene]
        shape = self.shapes[scene]
        ix = torch.floor((x - origin[..., 0, None]) / self.resolution + .5).long()
        iy = torch.floor((y - origin[..., 1, None]) / self.resolution + .5).long()
        valid = (ix >= 0) & (iy >= 0) & (ix < shape[..., 0, None]) & (iy < shape[..., 1, None])
        ix = torch.minimum(ix.clamp_min(0), shape[..., 0, None] - 1)
        iy = torch.minimum(iy.clamp_min(0), shape[..., 1, None] - 1)
        index = self.offsets[scene][..., None] + ix * shape[..., 1, None] + iy
        return torch.where(valid, self.values[index], 0.)

    def scan(self, state, context, shape=(17, 11)):
        p, rotation = state[:2]
        grid = self.grids[shape]
        world = p.unsqueeze(-2) + grid @ yaw_mat(rotation).transpose(-1, -2)
        return self.height_at(world[..., :2], context) - p[..., 2:3]
