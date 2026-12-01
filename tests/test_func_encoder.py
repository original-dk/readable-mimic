import math
from types import SimpleNamespace

import torch

from readable_mimic import data_transforms as transforms
from readable_mimic.func_encoder import FuncEncoder, reference_goal_command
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


def test_bptt_updates_encoder_with_no_bc_gradient(tiny_trainer):
    from readable_mimic.func_encoder_rollout import FuncEncoderRollout
    from readable_mimic.train_func_encoder_bptt import optimize_starts

    trainer = tiny_trainer
    env = SimpleNamespace(
        device="cpu", motion=trainer.motion, task=trainer.task, robot_description=trainer.robot,
        joint_pos_offset_limits=trainer.joint_pos_offset_limits, num_joints=trainer.robot.num_joints,
        default_joint_pos=trainer.default_joint_pos, action_scale=trainer.updates.action_scale,
        observation_noise_limits=torch.zeros(trainer.observation_dim),
    )
    with torch.no_grad():
        trainer.world_model.network[-1].weight.normal_(std=0.01)
    rollout = FuncEncoderRollout(
        env, trainer.actor, trainer.world_model, trainer.critic, trainer.command_frames, 3, .99, 0.0,
    )
    start, history = trainer.buffer.sample_starts(4)
    states = transforms.unflatten_state(history["state"])
    observations = transforms.compute_observation(
        states, history["last_action"], history["xi"], history["motion_frame_index"],
        trainer.motion, trainer.default_joint_pos,
    )
    student = FuncEncoder(trainer.observation_dim, trainer.actor.history_length, hidden_dims=(8,))
    optimizer = torch.optim.Adam(student.parameters(), lr=0.01)
    before = student.network[0].weight.detach().clone()
    metrics = optimize_starts(rollout, student, optimizer, start, observations, 2, 0.0)
    assert torch.isfinite(metrics).all()
    assert metrics[1] == 0
    assert not torch.equal(before, student.network[0].weight)
    for model in (trainer.actor, trainer.world_model, trainer.critic):
        assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
