"""Single-motion stair tracking with ACP contact and terrain inputs."""
from pathlib import Path
import pytest
import torch

from readable_mimic.config import load_config
from readable_mimic.trainer import Trainer
from readable_mimic.terrain import height_at, height_scan


@pytest.fixture
def stairs_trainer(request):
    config = load_config(Path(__file__).parents[1] / "config.stairs.json")
    config.terrain_source = getattr(request, "param", config.terrain_source)
    config.device = "cpu"
    config.num_envs = config.pi_batch = config.wm_batch = 2
    config.horizon = 3
    config.wm_window = 2
    config.warmup_steps = 4
    config.buffer_steps = 8
    config.wm_hidden = config.enc_hidden = config.dec_hidden = "32,32"
    config.critic_epochs = 1
    config.critic_minibatches = 2
    config.grad_optimization = dict(cap=10, start_draw=True, candidates=2)
    return Trainer(config)


def test_stairs_reference_reset_and_actor_interface(stairs_trainer):
    trainer = stairs_trainer
    assert trainer.motion.num_frames == 436
    assert trainer.motion.names == ["reference"]
    assert trainer.observation_dim == 93
    assert trainer.world_model.scene_conditioned
    assert not hasattr(trainer.motion, "reset_starts")
    assert trainer.motion.ref_foot_contact.shape == (436, 2)
    xy = torch.tensor([[0., 0.], [1.5, 0.], [1.9, 0.], [2.5, 0.], [2.5, 1.]])
    torch.testing.assert_close(height_at(xy, trainer.robot.terrain_boxes), torch.tensor([0., .135, .27, .405, 0.]))
    state = trainer.motion.ref_state(torch.tensor([0, 340]))
    assert height_scan(state, trainer.robot.terrain_boxes).shape == (2, 187)
    assert trainer.actor.history_length == 5
    assert trainer.actor.ref_joint_pos_offset is None
    assert trainer.actor.command_normalizer.mean.shape[-1] == 93


def test_reset_sampling_ignores_contact_labels(stairs_trainer):
    from readable_mimic.env import TrackingEnv
    env = TrackingEnv.__new__(TrackingEnv)
    env.motion = stairs_trainer.motion
    env.device = "cpu"
    env.reset_sampler = None
    torch.manual_seed(7)
    frames = env.sample_motion_frames(20000)
    assert frames.unique().numel() == env.motion.num_frames - 1
    assert (~env.motion.ref_foot_contact[frames].any(-1)).any()


@pytest.mark.parametrize("stairs_trainer", ["geometry", "lidar"], indirect=True)
def test_real_genesis_stairs_collection_and_learning(stairs_trainer):
    gs = pytest.importorskip("genesis")
    trainer = stairs_trainer
    try:
        trainer.create_env()
        assert len(trainer.env.simulation.terrain_entities) == 3
        if trainer.config.terrain_source == "geometry":
            assert trainer.env.perception is None
            assert "terrain_map" not in trainer.buffer.fields
        else:
            assert trainer.env.perception is not None
            assert "terrain_map" in trainer.buffer.fields
        assert trainer.env.state()[0].shape == (2, 3)
        trainer.collect(4)
        steps = trainer.buffer.data["episode_step"][:4]
        biases = trainer.buffer.data["terrain_bias"][:4]
        continuing = steps[1:] > 0
        torch.testing.assert_close(biases[1:][continuing], biases[:-1][continuing])
        assert all(torch.isfinite(value).all() for value in trainer.updates.update_world_model())
        assert all(torch.isfinite(value).all() for value in trainer.updates.update_actor())
        assert torch.isfinite(trainer.updates.rank_reference(torch.tensor([0, 150]), 3)).all()
    finally:
        gs.destroy()


def test_real_mujoco_stairs_step(stairs_trainer):
    pytest.importorskip("mjlab")
    trainer = stairs_trainer
    trainer.config.simulator = "mujoco"
    trainer.create_env()
    assert len(trainer.env.simulation.terrain_geom_ids) == 3
    trainer.collect(2)
    assert torch.isfinite(trainer.env.state()[0]).all()


def test_stairs_world_model_compiles(stairs_trainer):
    trainer = stairs_trainer
    state = trainer.motion.ref_state(torch.tensor([0, 340]))
    action = torch.zeros(2, trainer.robot.num_joints)
    xi = trainer.xi_center.expand(2, -1)
    previous_target = state[4]
    compiled = torch.compile(trainer.world_model.inputs, backend="aot_eager", fullgraph=True)
    from readable_mimic.lidar import LidarPerception
    sensor = LidarPerception(trainer.robot, trainer.kinematics, 2, "cpu", {**trainer.config.lidar, "rays": 2048})
    context = sensor.update(state, torch.arange(2))
    expected = trainer.world_model.inputs(state, action, action, xi, previous_target, *context)
    torch.testing.assert_close(compiled(state, action, action, xi, previous_target, *context), expected)
