from contextlib import nullcontext
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
from mujoco import viewer


@pytest.mark.parametrize("exit_mode", ["normal", "close", "interrupt"])
def test_kinematic_play_quaternion_and_exit(tmp_path, monkeypatch, exit_mode):
    module = runpy.run_path(str(Path(__file__).parents[1] / "tools/play_motion.py"))
    model_path = tmp_path / "g1.xml"
    joints = "".join(
        f'<body name="link_{index}"><joint name="joint_{index}"/><geom type="sphere" size=".01"/></body>'
        for index in range(29)
    )
    model_path.write_text(
        '<mujoco><worldbody><body name="pelvis"><freejoint/>'
        '<geom type="sphere" size=".1"/>' + joints + "</body></worldbody></mujoco>"
    )
    motion_path = tmp_path / "motion.csv"
    motion = np.zeros((2, 36))
    motion[:, :3] = [[1, 2, 0.8], [2, 3, 0.9]]
    motion[:, 3:7] = [[0, 0, np.sqrt(0.5), np.sqrt(0.5)], [0, 0, 1, 0]]
    motion[:, 7:] = 0.01
    np.savetxt(motion_path, motion, delimiter=",")
    snapshots = []

    class Viewer:
        cam = SimpleNamespace()
        closed = False

        def lock(self):
            return nullcontext()

        def is_running(self):
            return exit_mode != "close"

        def sync(self, state_only):
            assert state_only
            if exit_mode == "interrupt":
                raise KeyboardInterrupt
            snapshots.append((self.data.qpos.copy(), self.data.xmat[1].reshape(3, 3).copy()))

        def close(self):
            self.closed = True

    window = Viewer()

    def launch(model, data):
        window.data = data
        return window

    monkeypatch.setattr(viewer, "launch_passive", launch)
    monkeypatch.setattr(module["time"], "sleep", lambda seconds: None)
    if exit_mode == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            module["play"](motion_path, model_path)
    else:
        module["play"](motion_path, model_path)
    assert window.closed
    if exit_mode == "normal":
        assert len(snapshots) == 2
        np.testing.assert_allclose(snapshots[0][0][:3], [1, 2, 0.8])
        np.testing.assert_allclose(snapshots[0][0][3:7], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
        np.testing.assert_allclose(snapshots[0][1], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-14)
        np.testing.assert_allclose(snapshots[1][1], np.diag([-1, -1, 1]), atol=1e-14)
        np.testing.assert_allclose(snapshots[1][0][7:], 0.01)


def test_acp_scene_and_processed_motion():
    import mujoco
    root = Path(__file__).parents[1]
    module = runpy.run_path(str(root / "tools/play_motion.py"))
    qpos, fps = module["load_motion"](root / "assets/acp_stairs/reference.npz")
    assert qpos.shape == (436, 36)
    assert fps == 50
    model = mujoco.MjModel.from_xml_path(str(root / "assets/acp_stairs/scene.xml"))
    assert model.nq == 36
    for i in range(3):
        geom = model.geom(f"step_{i}").id
        assert model.geom_pos[geom, 2] + model.geom_size[geom, 2] == pytest.approx((i + 1) * .135)
    with np.load(root / "assets/acp_stairs/reference.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(qpos, archive["qpos"])
    module["play"](root / "assets/acp_stairs/reference.npz", root / "assets/acp_stairs/scene.xml", headless=True)


@pytest.mark.parametrize("full_qpos", [False, True])
def test_php_joint_names_and_root_conventions(tmp_path, full_qpos):
    from readable_mimic.robot import get_robot
    module = runpy.run_path(str(Path(__file__).parents[1] / "tools/play_motion.py"))
    names = list(get_robot("g1").joint_names)
    order = np.arange(29)[::-1]
    q = np.arange(58).reshape(2, 29) * .01
    root = np.array([[1, 2, .8, 1, 0, 0, 0], [2, 3, .9, 0, 0, 0, 1]])
    joint_pos = np.c_[root, q[:, order]] if full_qpos else q[:, order]
    path = tmp_path / "test_motion.npz"
    np.savez(path, fps=np.array([50]), joint_pos=joint_pos, joint_names=np.array(names)[order],
             body_names=np.array(["pelvis"]), body_pos_w=root[:, None, :3], body_quat_w=root[:, None, 3:7])
    actual, fps = module["load_motion"](path)
    np.testing.assert_allclose(actual, np.c_[root, q])
    assert fps == 50


def test_php_terrain_uses_one_shared_variant_and_full_sizes(tmp_path):
    module = runpy.run_path(str(Path(__file__).parents[1] / "tools/play_motion.py"))
    boxes = np.zeros((2, 3, 10))
    boxes[..., 3] = 1
    boxes[..., 7:] = [1., 2., .5]
    boxes[0, :, 0] = [1, 2, 3]
    boxes[1, :, 0] = [4, 5, 6]
    path = tmp_path / "terrain.npy"
    np.save(path, boxes)
    chosen = module["load_terrain"](path, 1)
    np.testing.assert_allclose(chosen[:, 0], [2, 5])
    np.testing.assert_allclose(chosen[:, 7:], [[1, 2, .5]] * 2)
    with pytest.raises(ValueError):
        module["load_terrain"](path, 3)
    np.save(path, np.empty(0))
    assert module["load_terrain"](path).shape == (0, 10)


def test_php_unpack_rejects_escaping_archive_paths(tmp_path):
    import tarfile
    import io
    module = runpy.run_path(str(Path(__file__).parents[1] / "tools/unpack_php_parkour.py"))
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        entry = tarfile.TarInfo("../escape.npz")
        entry.size = 1
        bundle.addfile(entry, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe"):
        module["unpack"](archive, tmp_path / "out")
    assert not (tmp_path / "escape.npz").exists()
