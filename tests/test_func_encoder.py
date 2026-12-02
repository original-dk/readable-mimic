import json
import math
from types import SimpleNamespace

import pytest
import torch

from readable_mimic import data_transforms as transforms
from readable_mimic.buffer import ReplayBuffer
from readable_mimic.config import load_config
from readable_mimic.func_encoder import FuncEncoder, randomize_height_scan, reference_goal_command
from readable_mimic.sim import default_xi
from readable_mimic.train_func_encoder import collect_rollout, fit_rollout, load_teacher

from test_pipeline import tiny_trainer


def test_reference_goal_uses_actual_heading_and_stops_at_clip_end():
    motion = SimpleNamespace(
        end_frame=lambda frames: frames.new_full(frames.shape, 1),
        base_pos_w=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.15, 2.0]]),
        base_rotation=lambda frames: torch.eye(3).expand(len(frames), 3, 3),
    )
    rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    state = (torch.zeros(1, 3), rotation)
    expected = torch.tensor([[0.5, 0.0, -math.pi / 2]])
    torch.testing.assert_close(reference_goal_command(state, torch.tensor([0]), motion), expected)


def test_supervision_pairs_rollout_and_updates_only_func_encoder(tiny_trainer):
    trainer = tiny_trainer
    motion = trainer.motion
    config = {**vars(trainer.config), "robot": trainer.robot.name}
    teacher = load_teacher({"config": config, "actor": trainer.actor.state_dict()}, trainer.robot, "cpu")
    env = SimpleNamespace(
        motion=motion,
        num_envs=2,
        motion_frame_index=torch.tensor([10, 20]),
        episode_step=torch.zeros(2, dtype=torch.long),
        last_action=torch.zeros(2, trainer.robot.num_joints),
        xi=default_xi(trainer.robot, "cpu").expand(2, -1),
        default_joint_pos=trainer.default_joint_pos,
        observation_noise_limits=torch.zeros(trainer.observation_dim),
    )

    def step(action):
        env.last_action = action
        env.motion_frame_index += 1
        env.episode_step += 1
        return {"reward": torch.ones(2)}

    env.step = step
    env.state = lambda: motion.ref_state(env.motion_frame_index)
    offsets = trainer.command_frame_offsets
    first_command = transforms.compute_command(env.motion_frame_index, offsets, motion)
    history = torch.zeros(2, teacher.history_length, trainer.observation_dim)
    history, batch, reward = collect_rollout(env, teacher, history, offsets, steps=2)
    torch.testing.assert_close(batch[-1][:2], teacher.encode(first_command))
    assert batch[2].shape == (4, 187)
    assert reward.item() == 1

    student = FuncEncoder(trainer.observation_dim, teacher.history_length, hidden_dims=(8,))
    optimizer = torch.optim.Adam(student.parameters(), lr=0.01)
    student_before = student.network[0].weight.detach().clone()
    teacher_before = {name: value.clone() for name, value in teacher.state_dict().items()}
    assert all(torch.isfinite(value) for value in fit_rollout(student, optimizer, teacher, batch, 2))
    assert not torch.equal(student_before, student.network[0].weight)
    assert all(parameter.grad is None for parameter in teacher.parameters())
    for name, value in teacher.state_dict().items():
        torch.testing.assert_close(value, teacher_before[name])


def test_bptt_reuses_replay_and_capped_actor_update(tiny_trainer, tmp_path):
    from copy import deepcopy
    from readable_mimic.trainer import Trainer

    teacher = tiny_trainer
    config = deepcopy(teacher.config)
    config.grad_optimization = {"cap": 10, "start_draw": True, "candidates": 2}
    frozen_path = tmp_path / "teacher.pt"
    teacher.save(frozen_path)
    architecture = dict(observation_dim=teacher.observation_dim, history_length=teacher.actor.history_length,
                        hidden_dims=(8, 8))
    student = FuncEncoder(**architecture)
    student_path = tmp_path / "student.pt"
    torch.save(dict(func_encoder=student.state_dict(), architecture=architecture), student_path)

    trainer = Trainer(config, frozen_checkpoint=frozen_path, encoder_checkpoint=student_path)
    for name, data in teacher.buffer.data.items():
        trainer.buffer.data[name].copy_(data)
    trainer.buffer.size = teacher.buffer.size
    trainer.buffer.write_index = teacher.buffer.write_index
    before = trainer.func_encoder.network[0].weight.detach().clone()
    models = (trainer.actor, trainer.world_model, trainer.critic)
    frozen = [{name: value.clone() for name, value in model.state_dict().items()} for model in models]
    assert all(torch.isfinite(value) for value in trainer.updates.update_actor())
    assert not torch.equal(before, trainer.func_encoder.network[0].weight)
    for model, state in zip(models, frozen):
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, state[name])
    output = tmp_path / "last.pt"
    trainer.save(output)
    saved = torch.load(output, weights_only=True)
    assert saved["architecture"] == architecture
    assert saved["teacher_checkpoint"] == str(frozen_path.resolve())


def test_height_scan_noise_and_missing_patch_match_v083_semantics():
    clean = torch.zeros(128, 187)
    bias = torch.full((128, 1), 0.03)
    biased = randomize_height_scan(clean, {"uniform": 0.0, "episode_bias": 0.05}, height_bias=bias)
    torch.testing.assert_close(biased, bias.expand_as(clean))

    noisy = randomize_height_scan(clean, {"uniform": 0.1, "episode_bias": 0.05}, height_bias=bias)
    delta = noisy - bias
    assert (delta.abs() <= 0.100001).all()
    assert delta.std() > 0.01

    masked = randomize_height_scan(
        clean, {"uniform": 0.0, "episode_bias": 0.0, "unknown_fraction": [0.25, 0.25]},
    )
    missing = masked == -4.0
    assert 0.18 < float(missing.float().mean()) < 0.34
    torch.testing.assert_close(masked[~missing], clean[~missing])

    torch.testing.assert_close(
        randomize_height_scan(clean, {"uniform": 0.0, "episode_bias": 0.0, "unknown_fraction": [0.0, 0.0]}),
        clean,
    )
    torch.testing.assert_close(
        randomize_height_scan(
            clean, {"uniform": 0.0, "episode_bias": 0.0, "unknown_fraction": [0.25, 0.25], "unknown_probability": 0.0},
        ),
        clean,
    )


def test_height_scan_noise_compiles_with_finite_gradients():
    clean = torch.zeros(4, 187, requires_grad=True)
    noise = {"uniform": 0.1, "episode_bias": 0.05, "unknown_fraction": [0.2, 0.4]}
    compiled = torch.compile(randomize_height_scan, backend="aot_eager", fullgraph=True)
    randomized = compiled(clean, noise, height_bias=torch.zeros(4, 1))
    assert (randomized == -4.0).any()
    gradient = torch.autograd.grad(randomized.square().sum(), clean)[0]
    assert torch.isfinite(randomized).all() and torch.isfinite(gradient).all()


def test_replay_buffer_saves_terrain_bias_with_starts():
    buffer = ReplayBuffer(3, 1, "cpu", 1, 1, window_length=1, history_length=1, terrain_bias=True)
    transition = {name: torch.zeros((1, *storage.shape[2:]), dtype=storage.dtype)
                  for name, storage in buffer.data.items()}
    transition["terrain_bias"].fill_(0.04)
    buffer.add(transition)
    transition["terrain_bias"].zero_()
    start, _ = buffer.starts_at(torch.tensor([0]), torch.tensor([0]))
    torch.testing.assert_close(start["terrain_bias"], torch.tensor([[0.04]]))


def test_config_validates_height_scan_noise(tmp_path):
    base = json.loads(open("config.json", encoding="utf-8").read())
    base["height_scan_noise"] = {"uniform": 0.1, "episode_bias": 0.05, "unknown_fraction": [0.5, 0.2]}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown_fraction"):
        load_config(bad, restore_training_config=False)


def test_cross_attention_cnn_func_encoder_handles_holes_and_compiles():
    encoder = FuncEncoder(observation_dim=12, history_length=3, embed_dim=32, num_heads=4, num_queries=2, hidden_dims=(16,))
    history = torch.randn(2, 4, 3, 12)
    goal = torch.randn(2, 4, 3)
    scan = torch.randn(2, 4, 187, requires_grad=True)
    masked = torch.where(torch.arange(187) < 80, -4.0, scan)

    out = encoder(history, goal, masked)
    assert out.shape == (2, 4, 32)
    assert torch.isfinite(out).all() and (out.abs() <= 1.0).all()

    all_unknown = encoder(history[:, 0], goal[:, 0], torch.full((2, 187), -4.0))
    assert all_unknown.shape == (2, 32) and torch.isfinite(all_unknown).all()

    compiled = torch.compile(encoder, backend="aot_eager", fullgraph=True)
    compiled_out = compiled(history[0], goal[0], masked[0])
    grad = torch.autograd.grad(compiled_out.square().sum(), scan)[0]
    assert torch.isfinite(compiled_out).all() and torch.isfinite(grad).all()

    encoder.requires_grad_(False)
    scan2 = scan.detach().clone().requires_grad_()
    masked2 = torch.where(torch.arange(187) < 80, -4.0, scan2)
    def checkpointed(h, g, s):
        return torch.utils.checkpoint.checkpoint(encoder, h, g, s, use_reentrant=False)
    compiled_ckpt = torch.compile(checkpointed, backend="aot_eager", fullgraph=True)
    ckpt_out = compiled_ckpt(history[0], goal[0], masked2[0])
    ckpt_grad = torch.autograd.grad(ckpt_out.square().sum(), scan2)[0]
    torch.testing.assert_close(ckpt_out, compiled_out)
    torch.testing.assert_close(ckpt_grad, grad)
