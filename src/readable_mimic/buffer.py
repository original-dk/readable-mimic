"""Fixed-size replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations
from . import data_transforms as transforms
import torch


def fields(num_joints: int, xi_dim: int, action_delay=False, terrain_bias=False) -> dict:
    out = {
        "state": (transforms.compute_state_dim(num_joints), torch.float32),
        "next_state": (transforms.compute_state_dim(num_joints), torch.float32),
        "action": (num_joints, torch.float32),
        "last_action": (num_joints, torch.float32),
        "xi": (xi_dim, torch.float32),
        "reward": ((), torch.float32),
        "motion_frame_index": ((), torch.long),
        "init_root": (7, torch.float32),
        "init_f": ((), torch.long),
        "episode_step": ((), torch.int32),
        "done": ((), torch.bool),
        "transition_cut": ((), torch.bool),
    }
    if action_delay:
        out["previous_target"] = (num_joints, torch.float32)
    if terrain_bias:
        out["terrain_bias"] = (1, torch.float32)
    return out


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        device: str,
        num_joints: int,
        xi_dim: int,
        window_length,
        history_length,
        action_delay=False,
        storage_device=None,
        terrain_bias=False,
    ):
        self.capacity, self.num_envs, self.device = (capacity, num_envs, device)
        self.storage_device = torch.device(storage_device or device)
        self.fields = fields(num_joints, xi_dim, action_delay, terrain_bias)
        self.data = {}
        for field_name, (shape, dtype) in self.fields.items():
            storage_shape = (capacity, num_envs) + ((shape,) if isinstance(shape, int) else shape)
            self.data[field_name] = torch.zeros(storage_shape, dtype=dtype, device=self.storage_device)
        self.write_index, self.size = (0, 0)
        self.window_length = window_length
        self.window_offsets = torch.arange(window_length, device=device)
        self.history_lookback = torch.arange(history_length - 1, -1, -1, device=device)[None]

    def _randint(self, n, batch_size: int) -> torch.Tensor:
        return torch.randint(0, n, (batch_size,), device=self.device)

    def add(self, transition: dict):
        for field_name in self.fields:
            self.data[field_name][self.write_index] = transition[field_name]
        self.write_index = (self.write_index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _row(self, ages: torch.Tensor) -> torch.Tensor:
        return (self.write_index - self.size + ages) % self.capacity

    def _sample(self, names, rows, env_indices):
        if self.storage_device.type == "cpu" and rows.is_cuda:
            # Transfer one index array and gather contiguous transition rows on the host.
            indices = rows * self.num_envs + env_indices
            flat_indices = indices.flatten().cpu()
            sampled = {}
            for name in names:
                data = self.data[name]
                selected = data.flatten(0, 1).index_select(0, flat_indices)
                sampled[name] = selected.reshape(indices.shape + data.shape[2:]).to(rows.device)
            return sampled
        rows = rows.to(self.storage_device)
        env_indices = env_indices.to(self.storage_device)
        return {name: self.data[name][rows, env_indices].to(self.device) for name in names}

    def sample_windows(self, batch_size: int):
        window_length = self.window_length
        "k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."
        start_ages = self._randint(self.size - window_length + 1, batch_size)
        env_indices = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        ages = start_ages.unsqueeze(-1) + self.window_offsets
        rows = self._row(ages)
        window_env_indices = env_indices.unsqueeze(-1).expand_as(rows)
        names = (
            "state",
            "next_state",
            "action",
            "last_action",
            "xi",
            "transition_cut",
            "motion_frame_index",
        )
        if "previous_target" in self.data:
            names += ("previous_target",)
        windows = self._sample(names, rows, window_env_indices)
        cut_mask = windows["transition_cut"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(batch_size, 1, device=self.device), 1 - cut_mask[:, :-1]), -1), -1
        )
        windows["mask"] = mask
        return windows

    def sample_starts(self, batch_size: int):
        ages = self._randint(self.size, batch_size)
        env_indices = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        return self.starts_at(ages, env_indices)

    def starts_at(self, ages: torch.Tensor, env_indices: torch.Tensor):
        row_indices = self._row(ages)
        history_fields = ("state", "last_action", "xi", "motion_frame_index")
        start_fields = history_fields + ("init_root", "init_f", "episode_step")
        if "previous_target" in self.data:
            start_fields += ("previous_target",)
        if "terrain_bias" in self.data:
            start_fields += ("terrain_bias",)
        start = self._sample(start_fields, row_indices, env_indices)
        episode_step = start.pop("episode_step").long()
        history_rows = self._row(transforms.compute_history_ages(ages, episode_step, self.history_lookback))
        history = self._sample(history_fields, history_rows, env_indices[:, None])
        return (start, history)
