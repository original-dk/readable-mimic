"""Offline, whole-trajectory geometric IK for PHP motion/terrain pairs.

Uses this project's G1 collision model and exact MuJoCo distance queries. This is
geometric cleanup, not a dynamics or torque-feasibility guarantee. The approach
is inspired by Acp_supermimic_vibed/refine_motion.py; no upstream code is required.
Original bundles are never modified. Variant 0 is optimized by default, while all
variants are audited. Output remains compatible with tools/play_motion.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np
from play_motion import load_motion, load_terrain
from scipy import sparse
from scipy.sparse.linalg import spsolve

from readable_mimic.contact_inputs import CONTACT_BODIES
from readable_mimic.robot import get_robot

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def native_path(path):
    path = Path(path).resolve()
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        return Path("\\\\?\\" + str(path))
    return path


def angular_velocity(quat, fps):
    """World-frame angular velocity, insensitive to quaternion sign changes."""
    result = np.zeros((len(quat), 3))
    for t in range(len(quat)):
        a, b = max(0, t - 1), min(len(quat) - 1, t + 1)
        relative = np.empty(4)
        mujoco.mju_mulQuat(relative, quat[b], quat[a] * (1, -1, -1, -1))
        if relative[0] < 0:
            relative *= -1
        mujoco.mju_quat2Vel(result[t], relative, (b - a) / fps)
    return result


def contact_segments(distances, positions, fps):
    """Conservative source support inference; never treat airborne frames as support."""
    speed = np.linalg.norm(np.gradient(positions, 1 / fps, axis=0), axis=-1)
    near = np.array([0.035, 0.035, 0.012, 0.012, 0.035, 0.035, 0.012, 0.012, 0.008])
    flags = np.isfinite(distances) & ((distances < 0.008) | ((distances < near) & (speed < 0.5)))
    for b in range(flags.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[False, flags[:, b], False]))
        for stop, start in zip(edges[1::2][:-1], edges[::2][1:]):
            if start - stop <= round(0.06 * fps):
                flags[stop:start, b] = True
        edges = np.flatnonzero(np.diff(np.r_[False, flags[:, b], False]))
        minimum = max(2, round((0.08 if b < 2 else 0.2) * fps))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start < minimum:
                flags[start:stop, b] = False
    return flags


class GeometryIK:
    def __init__(self, robot, boxes):
        self.robot = robot
        spec = mujoco.MjSpec.from_file(robot.mjcf_path)
        spec.worldbody.add_geom(name="php_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100, 100, 0.1])
        for i, box in enumerate(boxes):
            spec.worldbody.add_geom(
                name=f"php_box_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=box[:3],
                quat=box[3:7],
                size=box[7:] / 2,
            )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.addresses = np.array([m.joint(name).qposadr[0] for name in robot.joint_names])
        self.dofs = np.r_[np.arange(6), [m.joint(name).dofadr[0] for name in robot.joint_names]]
        self.body_ids = np.array([m.body(name).id for name in robot.tracked_bodies])
        self.contact_ids = np.array([m.body(name).id for name in CONTACT_BODIES])
        self.geoms, self.owners = [], []
        for g in range(m.ngeom):
            body = int(m.geom_bodyid[g])
            if not body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            self.geoms.append(g)
            while body and body not in self.contact_ids:
                body = int(m.body_parentid[body])
            self.owners.append(list(self.contact_ids).index(body) if body else -1)
        self.terrain = [m.geom("php_ground").id] + [m.geom(f"php_box_{i}").id for i in range(len(boxes))]
        self.jp = np.empty((3, m.nv))
        self.jr = np.empty_like(self.jp)
        self.lower = np.array([m.joint(name).range[0] for name in robot.joint_names])
        self.upper = np.array([m.joint(name).range[1] for name in robot.joint_names])

    def pose(self, q):
        self.data.qpos[:7] = q[:7]
        self.data.qpos[self.addresses] = q[7:]
        # mj_jac needs subtree COM and joint-axis positions, not only mj_kinematics.
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def jacobian(self, point, body):
        mujoco.mj_jac(self.model, self.data, self.jp, self.jr, point, body)
        return self.jp[:, self.dofs].copy()

    def distance(self, geom, terrain):
        segment = np.zeros(6)
        d = mujoco.mj_geomDistance(self.model, self.data, geom, terrain, 0.2, segment)
        if d >= 0.2:
            return 0.2, segment  # Outside the query range; not an invalid witness.
        # Unsupported/degenerate queries may return zero with invalid witnesses.
        valid = np.isfinite(d) and np.isfinite(segment).all()
        valid &= abs(np.linalg.norm(segment[:3] - segment[3:]) - abs(d)) < 1e-5
        if abs(d) < 1e-9 and np.linalg.norm(segment) < 1e-12:
            valid = False
        return (float(d), segment) if valid else (None, segment)

    def scan_frame(self, q, derivatives=False):
        self.pose(q)
        body = self.data.xpos[self.body_ids].copy()
        contact_pos = self.data.xpos[self.contact_ids].copy()
        best = np.full(9, np.inf)
        pairs = np.full((9, 2), -1, dtype=int)
        points = np.zeros((9, 3))
        clear, rows = [], []
        rejected = 0
        for geom, owner in zip(self.geoms, self.owners):
            for terrain in self.terrain:
                d, segment = self.distance(geom, terrain)
                if d is None:
                    rejected += 1
                    continue
                if owner >= 0 and d < best[owner]:
                    best[owner], pairs[owner], points[owner] = d, (geom, terrain), segment[3:]
                clear.append(d)
                if derivatives and d < 0:
                    normal = (segment[:3] - segment[3:]) / d
                    rows.append((d, normal @ self.jacobian(segment[:3], int(self.model.geom_bodyid[geom]))))
        return body, contact_pos, best, pairs, points, np.asarray(clear), rows, rejected

    def measure(self, qpos):
        frames = [self.scan_frame(q) for q in qpos]
        return {
            "body": np.stack([f[0] for f in frames]),
            "positions": np.stack([f[1] for f in frames]),
            "distances": np.stack([f[2] for f in frames]),
            "pairs": np.stack([f[3] for f in frames]),
            "points": np.stack([f[4] for f in frames]),
            "penetration_max_m": float(max(max(0.0, -f[5].min()) if f[5].size else 0.0 for f in frames)),
            "rejected_queries": sum(f[7] for f in frames),
        }

    def difference(self, source, qpos):
        delta = np.empty((len(source), self.model.nv))
        a, b = self.data.qpos.copy(), self.data.qpos.copy()
        for t in range(len(source)):
            a[:7], a[self.addresses] = source[t, :7], source[t, 7:]
            b[:7], b[self.addresses] = qpos[t, :7], qpos[t, 7:]
            mujoco.mj_differentiatePos(self.model, delta[t], 1.0, a, b)
        return delta[:, self.dofs]

    def refine(self, source, fps, iterations=12, clear_weight=1000.0):
        before = self.measure(source)
        flags = contact_segments(before["distances"], before["positions"], fps)
        n, width = len(source), len(self.dofs)
        d1 = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
        d2 = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
        temporal = sparse.kron(2 * (d1.T @ d1) + 20 * (d2.T @ d2), sparse.eye(width), format="csc")
        prior = np.r_[np.full(3, 0.1), np.full(3, 0.01), np.full(width - 6, 0.01)]
        qpos = source.copy()
        trace = []
        best_value, best_qpos = np.inf, qpos.copy()
        for iteration in range(iterations + 1):
            delta = self.difference(source, qpos)
            value = float(np.sum(prior * delta**2) + delta.ravel() @ (temporal @ delta.ravel()))
            penetration = 0.0
            hessians, gradients = [], []
            for t, q in enumerate(qpos):
                body, _, _, _, _, _, rows, _ = self.scan_frame(q, True)
                h = np.diag(prior + 1e-5)
                g = prior * delta[t]
                for bid, error in zip(self.body_ids, body - before["body"][t]):
                    value += float(error @ error / len(body))
                    j = self.jacobian(self.data.xpos[bid], int(bid))
                    h += j.T @ j / len(body)
                    g += j.T @ error / len(body)
                for d, j in rows:
                    penetration = max(penetration, -d)
                    value += clear_weight * d**2
                    h += clear_weight * np.outer(j, j)
                    g += clear_weight * j * d
                for b in np.flatnonzero(flags[t]):
                    geom, terrain = before["pairs"][t, b]
                    d, segment = self.distance(int(geom), int(terrain))
                    if d is None or abs(d) < 1e-9:
                        continue
                    value += 300 * d**2
                    j = ((segment[:3] - segment[3:]) / d) @ self.jacobian(
                        segment[:3], int(self.model.geom_bodyid[geom])
                    )
                    h += 300 * np.outer(j, j)
                    g += 300 * j * d
                hessians.append(h)
                gradients.append(g)
            if value < best_value and penetration <= before["penetration_max_m"] + 1e-6:
                best_value, best_qpos = value, qpos.copy()
            if iteration == iterations:
                break
            system = sparse.block_diag(hessians, format="csc") + temporal
            rhs = -np.asarray(gradients).ravel() - temporal @ delta.ravel()
            step = spsolve(system, rhs).reshape(n, width)
            if not np.isfinite(step).all():
                raise FloatingPointError("Nonfinite IK step")
            # One global trust-region scale preserves the trajectory coupling.
            scale = min(
                1.0, 0.02 / max(abs(step[:, :3]).max(), 1e-12), 0.08 / max(abs(step[:, 3:]).max(), 1e-12)
            )
            step *= scale
            for t in range(n):
                self.pose(qpos[t])
                velocity = np.zeros(self.model.nv)
                velocity[self.dofs] = step[t]
                mujoco.mj_integratePos(self.model, self.data.qpos, velocity, 1.0)
                qpos[t, :7] = self.data.qpos[:7]
                qpos[t, 7:] = np.clip(self.data.qpos[self.addresses], self.lower, self.upper)
            trace.append(float(np.max(abs(step))))
        qpos = best_qpos
        after = self.measure(qpos)
        correction = self.difference(source, qpos)

        def stats(measure):
            error = np.abs(measure["distances"][flags])
            return {
                "penetration_max_m": measure["penetration_max_m"],
                "contact_error_p95_m": float(np.quantile(error, 0.95)) if error.size else 0.0,
                "rejected_queries": measure["rejected_queries"],
            }

        report = {
            "before": stats(before),
            "after": stats(after),
            "iterations": len(trace),
            "contact_frames": flags.sum(0).tolist(),
            "body_displacement_mean_m": float(np.linalg.norm(after["body"] - before["body"], axis=-1).mean()),
            "root_displacement_max_m": float(np.linalg.norm(qpos[:, :3] - source[:, :3], axis=-1).max()),
            "joint_change_max_rad": float(abs(qpos[:, 7:] - source[:, 7:]).max()),
            "correction_acceleration_rms": float(np.sqrt(np.mean(np.diff(correction, n=2, axis=0) ** 2))),
            "final_step_max": trace[-1],
        }
        return qpos, report


def write_motion(path, output, robot, qpos):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    fps = float(np.asarray(arrays["fps"]).item())
    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    d = mujoco.MjData(m)
    names = arrays["body_names"].tolist()
    ids = {name: m.body(name).id for name in names if not name.endswith("_foot_contact_point")}
    offsets = {}
    for name in names:
        if name in ids:
            continue
        if not name.endswith("_foot_contact_point"):
            raise ValueError(f"Unknown PHP body: {name}")
        parent = name.split("_")[0] + "_ankle_roll_link"
        index = names.index(parent)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, arrays["body_quat_w"][0, index])
        offsets[name] = (
            parent,
            rotation.reshape(3, 3).T
            @ (arrays["body_pos_w"][0, names.index(name)] - arrays["body_pos_w"][0, index]),
        )
    bp = np.empty((len(qpos), len(names), 3))
    bq = np.empty((len(qpos), len(names), 4))
    addresses = [m.joint(name).qposadr[0] for name in robot.joint_names]
    for t, q in enumerate(qpos):
        d.qpos[:7], d.qpos[addresses] = q[:7], q[7:]
        mujoco.mj_kinematics(m, d)
        for b, name in enumerate(names):
            if name in ids:
                bp[t, b], bq[t, b] = d.xpos[ids[name]], d.xquat[ids[name]]
            else:
                parent, offset = offsets[name]
                bid = ids[parent]
                bp[t, b], bq[t, b] = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ offset, d.xquat[bid]
    order = [robot.joint_names.index(name) for name in arrays["joint_names"].tolist()]
    joint_pos = np.c_[qpos[:, :7], qpos[:, 7:][:, order]]
    if arrays["joint_pos"].shape[1] == 29:
        joint_pos = joint_pos[:, 7:]
    arrays.update(
        joint_pos=joint_pos,
        joint_vel=np.c_[
            np.gradient(qpos[:, :3], 1 / fps, axis=0),
            angular_velocity(qpos[:, 3:7], fps),
            np.gradient(qpos[:, 7:][:, order], 1 / fps, axis=0),
        ],
        body_pos_w=bp,
        body_quat_w=bq,
        body_lin_vel_w=np.gradient(bp, 1 / fps, axis=0),
        body_ang_vel_w=np.stack([angular_velocity(bq[:, b], fps) for b in range(len(names))], axis=1),
    )
    # Existing annotations describe the uncorrected geometry and must not survive.
    for key in list(arrays):
        if key.startswith("contact_") or key in ("target_valid", "min_geometry_distance"):
            arrays.pop(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(output)


def run_clip(path, source_root, output_root, robot, iterations, variant, clear_weight=1000.0):
    relative = path.relative_to(source_root)
    output = output_root / relative
    terrain_path = path.with_name(path.name.replace("_motion.npz", "_terrain.npy"))
    report_path = output.with_name(output.name.replace("_motion.npz", "_refinement.json"))
    identity = {
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "terrain_sha256": hashlib.sha256(terrain_path.read_bytes()).hexdigest(),
        "robot_sha256": hashlib.sha256(Path(robot.mjcf_path).read_bytes()).hexdigest(),
        "iterations_requested": iterations,
        "clear_weight": clear_weight,
        "optimized_variant": variant,
        "method_version": 2,
    }
    old = None
    if report_path.exists() and output.exists():
        old = json.loads(report_path.read_text())
        previous = old.get("identity", {})
        if {k: v for k, v in previous.items() if k not in ("iterations_requested", "clear_weight")} != {
            k: v for k, v in identity.items() if k not in ("iterations_requested", "clear_weight")
        }:
            raise FileExistsError(f"Output settings differ; choose a new --output directory: {relative}")
        attempted = old.get("last_retry_settings", {})
        if (
            old["accepted_geometry"]
            or (
                attempted.get("clear_weight") == clear_weight and attempted.get("iterations", 0) >= iterations
            )
            or (
                iterations <= old.get("attempted_iterations", previous["iterations_requested"])
                and clear_weight == previous.get("clear_weight", 1000.0)
            )
        ):
            return old
    source, fps = load_motion(path)
    if len(source) < 3:
        raise ValueError(f"Need at least three motion frames: {relative}")
    norms = np.linalg.norm(source[:, 3:7], axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError(f"Zero root quaternion: {relative}")
    source[:, 3:7] /= norms
    boxes = load_terrain(terrain_path, variant)
    solver = GeometryIK(robot, boxes)
    corrected, report = solver.refine(source, fps, iterations, clear_weight)
    variants = []
    terrain = np.load(terrain_path, allow_pickle=False)
    for v in range(terrain.shape[1] if terrain.ndim == 3 else 1):
        audit = solver if v == variant else GeometryIK(robot, load_terrain(terrain_path, v))
        before = (
            audit.measure(source)["penetration_max_m"]
            if v != variant
            else report["before"]["penetration_max_m"]
        )
        after = (
            audit.measure(corrected)["penetration_max_m"]
            if v != variant
            else report["after"]["penetration_max_m"]
        )
        variants.append(
            {
                "variant": v,
                "before_penetration_max_m": before,
                "after_penetration_max_m": after,
                "geometry_clear_5mm": after <= 0.005,
            }
        )
    report.update(
        identity=identity,
        motion=relative.as_posix(),
        frames=len(source),
        fps=fps,
        variants=variants,
        contact_bodies=list(CONTACT_BODIES),
        accepted_geometry=report["after"]["penetration_max_m"] <= 0.005
        and report["after"]["contact_error_p95_m"] <= 0.015
        and report["root_displacement_max_m"] <= 0.15
        and report["joint_change_max_rad"] <= 0.6,
        note="Geometric IK only; contact labels must be regenerated before training. Other variants are audited, not optimized.",
    )

    def quality(result):
        return max(
            result["after"]["penetration_max_m"] / 0.005,
            result["after"]["contact_error_p95_m"] / 0.015,
            result["root_displacement_max_m"] / 0.15,
            result["joint_change_max_rad"] / 0.6,
        )

    if old is not None and quality(report) >= quality(old):
        old["attempted_iterations"] = iterations
        old["last_retry_settings"] = {"iterations": iterations, "clear_weight": clear_weight}
        old["last_retry_after"] = report["after"]
        write_json(report_path, old)
        return old
    write_motion(path, output, robot, corrected)
    shutil.copyfile(terrain_path, output.with_name(output.name.replace("_motion.npz", "_terrain.npy")))
    write_json(report_path, report)
    return report


def worker(path, source, output, iterations, variant, clear_weight):
    # Each process owns its MuJoCo models and data, with no shared mutable solver.
    return run_clip(path, source, output, get_robot("g1"), iterations, variant, clear_weight)


def audit_clip(path, source, output):
    """Cross-check distance witnesses against MuJoCo's actual terrain contacts."""
    relative = path.relative_to(source)
    result_path = output / relative
    report_path = result_path.with_name(result_path.name.replace("_motion.npz", "_refinement.json"))
    report = json.loads(report_path.read_text())
    terrain_path = path.with_name(path.name.replace("_motion.npz", "_terrain.npy"))
    q0, _ = load_motion(path)
    q1, _ = load_motion(result_path)
    robot = get_robot("g1")
    for key, filename in (
        ("source_sha256", path),
        ("terrain_sha256", terrain_path),
        ("robot_sha256", Path(robot.mjcf_path)),
    ):
        if hashlib.sha256(filename.read_bytes()).hexdigest() != report["identity"][key]:
            raise ValueError(f"Refinement input changed; use a new output directory: {filename}")
    variants = []
    terrain_array = np.load(terrain_path, allow_pickle=False)
    if terrain_array.ndim == 3 and not terrain_array.size and len(report["variants"]) == 1:
        report["variants"] = [dict(report["variants"][0], variant=v) for v in range(terrain_array.shape[1])]
    cache = {}
    for original in report["variants"]:
        v = original["variant"]
        boxes = load_terrain(terrain_path, v)
        key = boxes.tobytes()
        if key not in cache:
            ik = GeometryIK(robot, boxes)
            terrain = set(ik.terrain)
            values = []
            for poses in (q0, q1):
                depth = 0.0
                for q in poses:
                    ik.pose(q)
                    mujoco.mj_collision(ik.model, ik.data)
                    for contact in ik.data.contact:
                        if (int(contact.geom1) in terrain) != (int(contact.geom2) in terrain):
                            depth = max(depth, -float(contact.dist))
                values.append(depth)
            cache[key] = values
        values = cache[key]
        original["collision_before_penetration_max_m"] = values[0]
        original["collision_after_penetration_max_m"] = values[1]
        original["geometry_clear_5mm"] &= values[1] <= 0.005
        variants.append(
            {"variant": v, "before_penetration_max_m": values[0], "after_penetration_max_m": values[1]}
        )
    report["physics_collision_audit"] = {
        "output_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "variants": variants,
        "method": "mj_collision terrain contacts; geometric audit, not a dynamics rollout",
    }
    selected = variants[report["identity"]["optimized_variant"]]
    report["accepted_geometry"] &= selected["after_penetration_max_m"] <= 0.005
    report["motion"] = relative.as_posix()
    write_json(report_path, report)
    return report


def saved_report(path, source, output):
    result = output / path.relative_to(source)
    if not result.is_file():
        raise FileNotFoundError(result)
    report = json.loads(result.with_name(result.name.replace("_motion.npz", "_refinement.json")).read_text())
    audit = report.get("physics_collision_audit")
    if audit and audit["output_sha256"] != hashlib.sha256(result.read_bytes()).hexdigest():
        raise ValueError(f"Collision audit is stale; rerun --audit-only: {result}")
    checks = {
        "distance_penetration_5mm": report["after"]["penetration_max_m"] <= 0.005,
        "source_contact_p95_15mm": report["after"]["contact_error_p95_m"] <= 0.015,
        "root_change_15cm": report["root_displacement_max_m"] <= 0.15,
        "joint_change_0_6rad": report["joint_change_max_rad"] <= 0.6,
    }
    if audit:
        checks["collision_penetration_5mm"] = (
            audit["variants"][report["identity"]["optimized_variant"]]["after_penetration_max_m"] <= 0.005
        )
    report["quality_checks"] = checks
    report["accepted_geometry"] = all(checks.values())
    report["motion"] = path.relative_to(source).as_posix()
    write_json(result.with_name(result.name.replace("_motion.npz", "_refinement.json")), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/php_parkour")
    parser.add_argument("--output", type=Path, default=ROOT / "data/php_parkour_refined")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument(
        "--clear-weight", type=float, default=1000.0, help="Terrain penetration penalty for IK"
    )
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--filter", default="", help="Substring of relative motion path")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--audit-only", action="store_true", help="Audit existing outputs with mj_collision; no IK"
    )
    modes.add_argument(
        "--summarize-only", action="store_true", help="Rebuild summary from saved per-clip reports"
    )
    args = parser.parse_args()
    if (
        args.iterations < 1
        or args.workers < 1
        or args.limit is not None
        and args.limit < 1
        or not np.isfinite(args.clear_weight)
        or args.clear_weight <= 0
    ):
        parser.error("iterations, workers and limit must be positive")
    source, output = native_path(args.input), native_path(args.output)
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("input and output must be separate, non-nested directories")
    files = sorted(
        p
        for p in source.rglob("*_motion.npz")
        if args.filter.replace("\\", "/") in p.relative_to(source).as_posix()
    )
    if args.limit:
        files = files[: args.limit]
    if not files:
        parser.error("No motion files found")
    reports = []
    summary_name = "refinement_subset_report.json" if args.filter or args.limit else "refinement_report.json"
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.summarize_only:
            pending = [pool.submit(saved_report, p, source, output) for p in files]
        elif args.audit_only:
            pending = [pool.submit(audit_clip, p, source, output) for p in files]
        else:
            pending = [
                pool.submit(worker, p, source, output, args.iterations, args.variant, args.clear_weight)
                for p in files
            ]
        for future in as_completed(pending):
            report = future.result()
            report["motion"] = report["motion"].replace("\\", "/")
            reports.append(report)
            print(
                f"{len(reports)}/{len(files)} {report['motion']}: penetration "
                f"{report['before']['penetration_max_m']:.4f}->{report['after']['penetration_max_m']:.4f} m, "
                f"touch p95 {report['after']['contact_error_p95_m']:.4f} m, "
                f"accepted={report['accepted_geometry']} ({time.monotonic() - start:.0f}s)",
                flush=True,
            )
            summary = {
                "total": len(reports),
                "expected": len(files),
                "complete": len(reports) == len(files),
                "accepted_geometry": sum(r["accepted_geometry"] for r in reports),
                "physics_audited": sum("physics_collision_audit" in r for r in reports),
                "geometry_clear_pairs_5mm": sum(
                    v["geometry_clear_5mm"] for r in reports for v in r["variants"]
                ),
                "needs_review": [r["motion"] for r in reports if not r["accepted_geometry"]],
                "motions": sorted(reports, key=lambda r: r["motion"]),
            }
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / summary_name, summary)


if __name__ == "__main__":
    main()
