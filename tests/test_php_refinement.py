"""Signed-distance IK and trajectory serialization contracts."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")


def module():
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location("refine_php", tools / "refine_php_motions.py")
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result
    finally:
        sys.path.pop(0)


def test_exact_collision_ik_lifts_support_without_changing_source(tmp_path):
    mod = module()
    names = mod.CONTACT_BODIES
    bodies = "".join(
        f'<body name="{name}" pos="{0.1 if i == 0 else -0.1} 0 {-0.1 if i < 2 else 0.3}">'
        + ('<joint name="hinge" range="-1 1"/>' if i == 0 else "")
        + '<geom type="sphere" size=".02" mass=".1"/></body>'
        for i, name in enumerate(names)
        if name != "pelvis"
    )
    xml = tmp_path / "robot.xml"
    xml.write_text(
        '<mujoco><compiler angle="radian"/><worldbody><body name="pelvis"><freejoint/>'
        '<geom type="sphere" size=".01" mass="1"/>' + bodies + "</body></worldbody></mujoco>"
    )
    robot = SimpleNamespace(mjcf_path=str(xml), joint_names=("hinge",), tracked_bodies=names)
    ik = mod.GeometryIK(robot, np.empty((0, 10)))
    source = np.tile([0.0, 0.0, 0.11, 1.0, 0.0, 0.0, 0.0, 0.0], (8, 1))
    original = source.copy()
    corrected, report = ik.refine(source, 50.0, iterations=6)
    np.testing.assert_array_equal(source, original)
    assert report["before"]["penetration_max_m"] > 0.009
    assert report["after"]["penetration_max_m"] < 0.0001
    assert report["after"]["contact_error_p95_m"] < 0.0001
    assert abs(corrected[:, 2].mean() - 0.12) < 0.0001
    np.testing.assert_allclose(np.linalg.norm(corrected[:, 3:7], axis=1), 1.0)


def test_quaternion_velocity_and_airborne_contact():
    mod = module()
    angles = np.arange(8) * 0.02
    quat = np.c_[np.cos(angles / 2), np.zeros((8, 2)), np.sin(angles / 2)]
    quat[::2] *= -1
    np.testing.assert_allclose(mod.angular_velocity(quat, 50.0), np.tile([0, 0, 1.0], (8, 1)), atol=1e-10)
    distances = np.full((20, 9), 0.2)
    positions = np.zeros((20, 9, 3))
    assert not mod.contact_segments(distances, positions, 50.0).any()
    distances[:, :2] = 0.01
    assert mod.contact_segments(distances, positions, 50.0)[:, :2].all()


def test_empty_terrain_preserves_variant_indices(tmp_path):
    mod = module()
    path = tmp_path / "empty.npy"
    np.save(path, np.empty((0, 10, 10)))
    assert mod.load_terrain(path, 9).shape == (0, 10)
    with pytest.raises(ValueError, match="variant"):
        mod.load_terrain(path, 10)


def test_summary_rejects_stale_collision_audit(tmp_path):
    mod = module()
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    result = output / "example_motion.npz"
    np.savez(result, value=np.zeros(3))
    report = {
        "after": {"penetration_max_m": 0.001, "contact_error_p95_m": 0.002},
        "root_displacement_max_m": 0.01,
        "joint_change_max_rad": 0.1,
        "identity": {"optimized_variant": 0},
        "physics_collision_audit": {
            "output_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
            "variants": [{"after_penetration_max_m": 0.001}],
        },
    }
    (output / "example_refinement.json").write_text(json.dumps(report))
    assert mod.saved_report(source / result.name, source, output)["accepted_geometry"]
    np.savez(result, value=np.ones(3))
    with pytest.raises(ValueError, match="stale"):
        mod.saved_report(source / result.name, source, output)


def test_rewrite_regenerates_body_state_and_keeps_joint_name_order(tmp_path):
    import mujoco

    from readable_mimic.robot import get_robot

    mod = module()
    robot = get_robot("g1")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    names = ["pelvis", "left_ankle_roll_link", "left_foot_contact_point"]
    qpos = np.tile(np.r_[[0, 0, 0.8, 1, 0, 0, 0], robot.default_joint_pos_list()], (5, 1))
    body = np.zeros((5, 3, 3))
    quat = np.zeros((5, 3, 4))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for b, name in enumerate(names[:2]):
            bid = model.body(name).id
            body[t, b], quat[t, b] = data.xpos[bid], data.xquat[bid]
        bid = model.body(names[1]).id
        body[t, 2] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ np.array([0.02, 0, -0.03])
        quat[t, 2] = data.xquat[bid]
    source = tmp_path / "source.npz"
    output = tmp_path / "output.npz"
    # An unusual source order must survive serialization correctly.
    np.savez(
        source,
        fps=np.array([50.0]),
        joint_pos=qpos,
        body_names=names,
        joint_names=robot.joint_names[::-1],
        body_pos_w=body,
        body_quat_w=quat,
        contact_flags=np.ones((5, 9)),
        vel_cmd=np.zeros((5, 15)),
    )
    qpos[:, 0] += np.arange(5) * 0.02
    mod.write_motion(source, output, robot, qpos)
    with np.load(output) as archive:
        np.testing.assert_allclose(archive["body_pos_w"][:, 0], qpos[:, :3])
        np.testing.assert_allclose(archive["joint_pos"][:, 7:], qpos[:, 7:][:, ::-1])
        np.testing.assert_allclose(archive["body_lin_vel_w"][:, 0, 0], 1.0)
        np.testing.assert_allclose(archive["joint_vel"][:, 0], 1.0)
        assert "contact_flags" not in archive
        assert "vel_cmd" in archive
        np.testing.assert_allclose(
            archive["body_pos_w"][:, 2] - archive["body_pos_w"][:, 1], body[:, 2] - body[:, 1]
        )
