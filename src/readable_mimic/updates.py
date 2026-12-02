"""Update equations with optional compilation of WM and imagined actor computations."""

from . import data_transforms as transforms
from .timing import TrainingTimer
import torch
from .task import MAX_STEP_REWARD
from torch import nn
from .grad_optimization import GradientOptimizationConfig, GradientStartSampler, capped_action_gradients
from .func_encoder import randomize_height_scan, reference_goal_command
from .terrain import height_scan


def set_requires_grad(module, enabled):
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


class TrainingUpdates:
    def __init__(
        self,
        *,
        config,
        actor,
        critic,
        world_model,
        buffer,
        task,
        motion,
        robot,
        actor_optimizer,
        critic_optimizer,
        world_model_optimizer,
        actor_average,
        mirror,
        state_error_floor,
        xi_center,
        xi_scale,
        command_frame_offsets,
        func_encoder=None,
    ):
        self.config = config
        self.grad_config = GradientOptimizationConfig(**getattr(config, "grad_optimization", {}))
        self.start_sampler = GradientStartSampler(self.grad_config, config.device)
        self.grad_metrics = {}
        self.actor = actor
        self.func_encoder = func_encoder
        self.trainable_actor = actor if func_encoder is None else func_encoder
        self.critic = critic
        self.world_model = world_model
        self.buffer = buffer
        self.task = task
        self.motion = motion
        self.robot = robot
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.world_model_optimizer = world_model_optimizer
        self.actor_average = actor_average
        self.mirror = mirror
        self.state_error_floor = state_error_floor
        self.device = config.device
        self.timer = TrainingTimer(config.profile_speed, self.device)
        self.horizon = config.horizon
        self.history_length = config.hist
        self.command_frames = config.goal_frames
        self.action_scale = torch.tensor(robot.action_scale_list(), device=self.device)
        self.default_joint_pos = torch.tensor(robot.default_joint_pos_list(), device=self.device)
        self.observation_noise_limits = transforms.compute_observation_noise_limits(
            robot.observation_noise, robot.num_joints
        ).to(self.device)
        self.xi_center = xi_center
        self.xi_scale = xi_scale
        self.command_frame_offsets = command_frame_offsets
        self.discount_factors = (
            config.gamma ** torch.arange(config.horizon, device=self.device, dtype=torch.float32)[:, None]
        )
        self.bootstrap_discount = config.gamma**config.horizon
        if func_encoder is None and config.compile_world_model and torch.device(self.device).type == "cuda":
            self.world_model_rollout = torch.compile(
                self.world_model_rollout,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            self.world_model_loss = torch.compile(
                self.world_model_loss,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
        if (config.compile_actor or getattr(config, "compile_actor_step", False)) and torch.device(self.device).type == "cuda":
            self.policy_gradient_loss = torch.compile(
                self.policy_gradient_loss,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            self.critic_features = torch.compile(
                self.critic_features,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            self.imagine_step = torch.compile(
                self.imagine_step,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
        if config.compile_actor and torch.device(self.device).type == "cuda":
            self.reward_and_termination = torch.compile(
                self.reward_and_termination,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )

    def critic_features(self, state, motion_frame_index, normalized_xi, command, init_root, init_f, previous_target=None):
        if self.robot.has_action_delay and previous_target is None:
            raise ValueError("Delayed critic requires previous_target")
        return transforms.compute_critic_input(
            state, motion_frame_index, normalized_xi, command, self.task, init_root, init_f, previous_target,
        )

    def policy_input(self, state, frames, command, boxes=None, noisy=False, height_bias=None):
        if self.func_encoder is None:
            return command
        if boxes is None:
            boxes = self.motion.terrain_bank.for_frames(frames)
        scan = height_scan(state, boxes)
        if noisy:
            noise = getattr(self.motion, "height_scan_noise", {"uniform": 0., "episode_bias": 0.})
            scan = randomize_height_scan(scan, noise, height_bias)
        return torch.cat((reference_goal_command(state, frames, self.motion), scan), -1)

    def policy_action(self, history, inputs):
        if self.func_encoder is None:
            return self.actor(history, inputs)
        if torch.is_grad_enabled() and not self.func_encoder.network[0].weight.requires_grad:
            latent = torch.utils.checkpoint.checkpoint(
                self.func_encoder, history, inputs[..., :3], inputs[..., 3:], use_reentrant=False,
            )
        else:
            latent = self.func_encoder(history, inputs[..., :3], inputs[..., 3:])
        return self.actor.decode(history, latent)

    def policy_gradient_loss(self, history, inputs, action_gradient):
        return -(self.policy_action(history, inputs) * action_gradient).sum()

    @torch.no_grad()
    def sample_actor_starts(self):
        batch_size = self.config.pi_batch
        count = batch_size * self.grad_config.candidates if self.grad_config.start_draw else batch_size
        start, history = self.sample_valid_starts(count)
        importance = torch.ones(batch_size, device=self.device)
        quantiles = None
        if self.grad_config.start_draw:
            state = transforms.unflatten_state(start["state"])
            command = transforms.compute_command(start["motion_frame_index"], self.command_frame_offsets, self.motion)
            normalized_xi = transforms.compute_normalized_xi(start["xi"], self.xi_center, self.xi_scale)
            values = self.critic(self.critic_features(
                state, start["motion_frame_index"], normalized_xi, command, start["init_root"], start["init_f"],
                start.get("previous_target"),
            ))
            selected, importance, quantiles = self.start_sampler.draw(values, batch_size)
            start = {key: value[selected] for key, value in start.items()}
            history = {key: value[selected] for key, value in history.items()}
        return start, history, importance, quantiles

    @torch.no_grad()
    def rank_reference(self, frames, horizon):
        state = self.motion.ref_state(frames)
        init_root = transforms.flatten_state(state)[:, :7]
        init_f = frames
        xi = transforms.default_xi(self.robot, self.device).expand(len(frames), -1).clone()
        xi[:, 0] = 1.0
        normalized_xi = transforms.compute_normalized_xi(xi, self.xi_center, self.xi_scale)
        previous_target = state[4] if self.robot.has_action_delay else None
        action = torch.zeros(len(frames), self.robot.num_joints, device=self.device)
        observation = transforms.compute_observation(
            state, action, xi, frames, self.motion, self.default_joint_pos,
        )
        history = transforms.compute_observation_history(observation, self.history_length)
        command = transforms.compute_command(frames, self.command_frame_offsets, self.motion)
        total = torch.zeros(len(frames), device=self.device)
        survival = torch.ones_like(total)
        for step in range(horizon):
            previous_action = action
            state, action, history, frames, command = self.imagine_step(
                state, history, action, frames, xi, normalized_xi, command, noisy=False,
                previous_target=previous_target,
            )
            if self.robot.has_action_delay:
                previous_target = self.default_joint_pos + xi[:, 1:1 + self.robot.num_joints] + self.action_scale * action
            # Rank the same contact-free tracking objective reported in simulation.
            reward = self.task.reward(state, frames, action, previous_action, init_root=init_root, init_f=init_f)
            termination = self.task.soft_termination(state, frames)
            total += self.config.gamma**step * survival * reward
            survival *= 1 - termination
        bootstrap = self.critic(self.critic_features(state, frames, normalized_xi, command, init_root, init_f, previous_target))
        return total + self.config.gamma**horizon * survival * bootstrap

    def world_model_rollout(self, start, action, last_action, xi, previous_targets=None, *, terrain_boxes):
        state = transforms.unflatten_state(start[:, 0])
        normalized_xi = transforms.compute_normalized_xi(xi, self.xi_center, self.xi_scale)
        predicted_states = []
        for step_index in range(self.config.wm_window):
            state = self.world_model.step(
                state,
                action[:, step_index],
                last_action[:, step_index],
                normalized_xi[:, step_index],
                None if previous_targets is None else previous_targets[:, step_index],
                terrain_boxes=terrain_boxes[:, 0],
            )
            predicted_states.append(state)
        return tuple(
            (
                torch.stack(
                    [predicted_step_state[component_index] for predicted_step_state in predicted_states], 1
                )
                for component_index in range(6)
            )
        )

    def world_model_loss(self, predicted_state, next_states, mask):
        error_scale = torch.maximum(self.world_model.increment_normalizer.std(), self.state_error_floor)
        next_state = transforms.unflatten_state(next_states)
        squared_state_error = (self.world_model.state_error(predicted_state, next_state) / error_scale) ** 2
        squared_state_error = squared_state_error.mean(-1)
        return ((squared_state_error * mask).sum() / next_states.shape[0], squared_state_error[:, -1])

    def imagine_step(
        self,
        state,
        observation_history,
        last_action,
        motion_frame_index,
        xi,
        normalized_xi,
        command,
        action_perturbation=None,
        noisy=True,
        previous_target=None,
        policy_inputs=None,
        geometry=None,
    ):
        if geometry is None:
            geometry = self.motion.terrain_bank.for_frames(motion_frame_index)
        if policy_inputs is None:
            policy_inputs = self.policy_input(state, motion_frame_index, command, geometry, noisy=noisy)
        action = self.policy_action(observation_history, policy_inputs)
        if action_perturbation is not None:
            action = action + action_perturbation
        next_state = self.world_model.step(state, action, last_action, normalized_xi, previous_target, terrain_boxes=geometry)
        next_motion_frame_index = motion_frame_index + 1
        next_observation = transforms.compute_observation(
            next_state, action, xi, next_motion_frame_index, self.motion, self.default_joint_pos,
        )
        if noisy:
            next_observation = transforms.apply_observation_noise(next_observation, self.observation_noise_limits)
        observation_history = transforms.update_observation_history(observation_history, next_observation)
        return (
            next_state,
            action,
            observation_history,
            next_motion_frame_index,
            transforms.compute_command(next_motion_frame_index, self.command_frame_offsets, self.motion),
        )

    def reward_and_termination(self, state, motion_frame_index, action, last_action, init_root, init_f):
        return (
            self.task.reward(
                state,
                motion_frame_index,
                action,
                last_action,
                init_root=init_root,
                init_f=init_f,
                foot_contact_reward_weight=self.config.contact_reward,
            ),
            self.task.soft_termination(state, motion_frame_index),
        )

    def critic_loss(self, critic_features, value_targets, importance=None):
        errors = (self.critic(critic_features) - value_targets) ** 2
        if importance is not None:
            errors = errors * importance
        return errors.mean()

    def mirror_windows(self, windows: dict, num_samples: int) -> dict:
        """Replace the first n windows by their mirror images (states, actions, sim context)."""
        out = dict(windows)
        mirror_flat_state = lambda x: transforms.flatten_state(
            self.mirror.state(transforms.unflatten_state(x))
        )
        for field_name, mirror_function in (
            ("state", mirror_flat_state),
            ("next_state", mirror_flat_state),
            ("action", self.mirror.joints),
            ("last_action", self.mirror.joints),
            ("previous_target", self.mirror.joints),
            ("xi", self.mirror.xi),
        ):
            if field_name not in windows:
                continue
            out[field_name] = torch.cat(
                (mirror_function(windows[field_name][:num_samples]), windows[field_name][num_samples:])
            )
        if "terrain_boxes" in windows:
            boxes = windows["terrain_boxes"]
            from .terrain import mirror_boxes
            out["terrain_boxes"] = torch.cat((mirror_boxes(boxes[:num_samples]), boxes[num_samples:]))
        return out

    def update_world_model(self):
        windows = self.buffer.sample_windows(self.config.wm_batch)
        # The rollout stays on its starting map, including steps masked after a reset.
        windows["terrain_boxes"] = self.motion.terrain_bank.for_frames(windows["motion_frame_index"][:, :1])
        if self.mirror is not None:
            windows = self.mirror_windows(windows, int(self.config.wm_batch * self.config.wm_mirror))
        self.timer.record("world_model_prepare")
        predicted_state = self.world_model_rollout(
            windows["state"], windows["action"], windows["last_action"], windows["xi"],
            windows.get("previous_target"), terrain_boxes=windows["terrain_boxes"],
        )
        loss, last_step_state_error = self.world_model_loss(
            predicted_state, windows["next_state"], windows["mask"]
        )
        self.timer.record("world_model_forward")
        self.world_model_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.timer.record("world_model_backward")
        nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0)
        self.timer.record("world_model_clip")
        self.world_model_optimizer.step()
        self.timer.record("world_model_optimizer")
        last_step_mask = windows["mask"][:, -1]
        result = (
            loss.detach() / self.config.wm_window,
            (last_step_state_error.detach() * last_step_mask).sum() / last_step_mask.sum().clamp(min=1),
        )
        self.timer.record("world_model_other")
        return result

    def sample_valid_starts(self, batch_size: int):
        starts, histories, num_samples = ([], [], 0)
        for attempt in range(100):
            if num_samples >= batch_size:
                break
            start, history = self.buffer.sample_starts(2 * batch_size)
            motion_frame_index = start["motion_frame_index"]
            valid_starts = (
                motion_frame_index + self.horizon
                <= self.motion.end_frame(motion_frame_index)
            )
            selected_indices = valid_starts.nonzero(as_tuple=False).squeeze(-1)[: batch_size - num_samples]
            (
                starts.append({field_name: value[selected_indices] for field_name, value in start.items()}),
                histories.append(
                    {field_name: value[selected_indices] for field_name, value in history.items()}
                ),
            )
            num_samples += len(selected_indices)
        if num_samples < batch_size:
            raise RuntimeError("No valid rollout starts: collect more data or reduce horizon.")
        concatenate_batches = lambda batches: {
            field_name: torch.cat(
                [termination_probabilities[field_name] for termination_probabilities in batches]
            )
            for field_name in batches[0]
        }
        return (concatenate_batches(starts), concatenate_batches(histories))

    def update_actor(self):
        self.grad_metrics = {}
        start, history, importance, quantiles = self.sample_actor_starts()
        state = transforms.unflatten_state(start["state"])
        xi, motion_frame_index, last_action = (
            start["xi"],
            start["motion_frame_index"],
            start["last_action"],
        )
        previous_target = start.get("previous_target")
        normalized_xi = transforms.compute_normalized_xi(xi, self.xi_center, self.xi_scale)
        with torch.no_grad():
            observation_history = transforms.compute_replay_observation_history(
                history, self.motion, self.default_joint_pos, self.observation_noise_limits
            )
        set_requires_grad(self.world_model, False)
        set_requires_grad(self.critic, False)
        capped = self.grad_config.cap > 0
        if capped:
            set_requires_grad(self.trainable_actor, False)
        action_perturbations, policy_histories, policy_inputs_history = [], [], []
        batch_size = self.config.pi_batch
        initial_command = transforms.compute_command(
            motion_frame_index, self.command_frame_offsets, self.motion
        )
        command = initial_command
        initial_state = state
        geometry = self.motion.terrain_bank.for_frames(motion_frame_index)
        rollout_states, rollout_actions, rollout_last_actions, rollout_frames, rollout_commands = (
            [],
            [],
            [],
            [],
            [],
        )
        self.timer.record("actor_prepare")
        for step_index in range(self.horizon):
            perturbation = None
            policy_inputs = self.policy_input(
                state, motion_frame_index, command, geometry,
                noisy=True, height_bias=start.get("terrain_bias"),
            )
            if capped:
                perturbation = torch.zeros_like(last_action, requires_grad=True)
                action_perturbations.append(perturbation)
                policy_histories.append(observation_history.detach())
                policy_inputs_history.append(policy_inputs.detach())
            rollout_last_actions.append(last_action)
            state, last_action, observation_history, motion_frame_index, command = self.imagine_step(
                state,
                observation_history,
                last_action,
                motion_frame_index,
                xi,
                normalized_xi,
                command,
                action_perturbation=perturbation,
                previous_target=previous_target,
                policy_inputs=policy_inputs,
                geometry=geometry,
            )
            if self.robot.has_action_delay:
                previous_target = self.default_joint_pos + xi[:, 1:1 + self.robot.num_joints] + self.action_scale * last_action
            (
                rollout_states.append(state),
                rollout_actions.append(last_action),
                rollout_frames.append(motion_frame_index),
                rollout_commands.append(command),
            )
        self.timer.record("actor_rollout")
        flat = lambda xs: torch.stack(xs).flatten(0, 1)
        all_states = tuple(
            (
                flat([step_state[component_index] for step_state in rollout_states])
                for component_index in range(6)
            )
        )
        all_frames = flat(rollout_frames)
        rewards, termination_probabilities = self.reward_and_termination(
            all_states, all_frames, flat(rollout_actions), flat(rollout_last_actions),
            start["init_root"].repeat(self.horizon, 1), start["init_f"].repeat(self.horizon),
        )
        rewards, termination_probabilities = (
            rewards.view(self.horizon, batch_size),
            termination_probabilities.view(self.horizon, batch_size),
        )
        self.timer.record("reward")
        bootstrap_value = self.critic(
            self.critic_features(
                state,
                motion_frame_index,
                normalized_xi,
                command,
                start["init_root"],
                start["init_f"],
                previous_target,
            )
        )
        actor_return, survival_weights, final_survival = transforms.compute_actor_return(
            rewards,
            termination_probabilities,
            bootstrap_value,
            self.discount_factors,
            self.bootstrap_discount,
        )
        reward_sum = (survival_weights * rewards).detach().sum(0)
        detached_rewards, detached_terminations = (rewards.detach(), termination_probabilities.detach())
        loss = -actor_return.mean()
        self.timer.record("actor_return")
        self.actor_optimizer.zero_grad(set_to_none=True)
        if capped:
            gradients = torch.stack(torch.autograd.grad(actor_return.sum(), action_perturbations))
            weighted_gradients, raw_norms, self.grad_metrics = capped_action_gradients(
                gradients, importance, self.grad_config.cap,
            )
            if quantiles is not None:
                self.start_sampler.observe(quantiles, raw_norms)
            self.grad_metrics["start_importance_min"] = importance.min()
            self.grad_metrics["start_importance_max"] = importance.max()
            set_requires_grad(self.trainable_actor, True)
            # Group independent policy evaluations while keeping the activation
            # memory bounded independently of the imagination horizon.
            chunk = 1 if self.func_encoder is not None else 4
            for start_step in range(0, self.horizon, chunk):
                steps = slice(start_step, start_step + chunk)
                surrogate = self.policy_gradient_loss(
                    flat(policy_histories[steps]), flat(policy_inputs_history[steps]),
                    weighted_gradients[steps].flatten(0, 1) / batch_size,
                )
                surrogate.backward()
        else:
            loss.backward()
        self.timer.record("actor_backward_gradients")
        gradient_norm = nn.utils.clip_grad_norm_(self.trainable_actor.parameters(), 1.0)
        if self.config.pi_clip_value > 0:
            nn.utils.clip_grad_value_(self.trainable_actor.parameters(), self.config.pi_clip_value)
        self.timer.record("actor_backward_clip")
        if torch.isfinite(gradient_norm):
            self.actor_optimizer.step()
        self.timer.record("actor_backward_optimizer")
        if self.actor_average is not None:
            self.actor_average.update_parameters(self.trainable_actor)
        self.timer.record("actor_backward_ema")
        critic_loss = loss.new_zeros(())
        if self.func_encoder is None:
            set_requires_grad(self.world_model, True)
            set_requires_grad(self.critic, True)
        self.timer.record("actor_backward_other")
        if self.func_encoder is None:
            critic_loss = self.update_critic(
                initial_state, rollout_states, start, rollout_frames, initial_command, rollout_commands,
                normalized_xi, detached_rewards, detached_terminations, batch_size, importance, rollout_actions,
            )
        self.timer.record("critic")
        return (
            loss.detach(),
            critic_loss.detach(),
            (reward_sum / self.horizon / MAX_STEP_REWARD).mean(),
            gradient_norm.detach(),
            final_survival.mean().detach(),
        )

    def update_critic(
        self,
        initial_state,
        rollout_states,
        start,
        rollout_frames,
        initial_command,
        rollout_commands,
        normalized_xi,
        detached_rewards,
        detached_terminations,
        batch_size,
        importance=None,
        rollout_actions=None,
    ):
        value_loss = torch.zeros(())
        with torch.no_grad():
            critic_states = tuple(
                (
                    torch.cat(
                        (
                            initial_state[component_index].unsqueeze(0),
                            torch.stack(
                                [step_state[component_index].detach() for step_state in rollout_states]
                            ),
                        ),
                        0,
                    ).flatten(0, 1)
                    for component_index in range(6)
                )
            )
            critic_frames = torch.cat(
                (start["motion_frame_index"].unsqueeze(0), torch.stack(rollout_frames)), 0
            ).flatten()
            critic_commands = torch.cat(
                (initial_command.unsqueeze(0), torch.stack(rollout_commands)), 0
            ).flatten(0, 1)
            critic_xi = normalized_xi.unsqueeze(0).expand(self.horizon + 1, -1, -1).flatten(0, 1)
            critic_previous_target = None
            if self.robot.has_action_delay:
                issued_actions = torch.stack([action.detach() for action in rollout_actions])
                issued_targets = (
                    self.default_joint_pos + start["xi"][None, :, 1:1 + self.robot.num_joints]
                    + self.action_scale * issued_actions
                )
                critic_previous_target = torch.cat((start["previous_target"][None], issued_targets), 0).flatten(0, 1)
            critic_features = self.critic_features(
                critic_states,
                critic_frames,
                critic_xi,
                critic_commands,
                start["init_root"].repeat(self.horizon + 1, 1),
                start["init_f"].repeat(self.horizon + 1),
                critic_previous_target,
            ).view(self.horizon + 1, batch_size, -1)
        self.critic.norm.update(critic_features)
        with torch.no_grad():
            targets = transforms.compute_value_targets(
                self.critic(critic_features),
                detached_rewards,
                detached_terminations,
                self.config.gamma,
                self.config.lam,
            )
        flat_critic_features, flat_value_targets = (
            critic_features[:-1].reshape(-1, critic_features.shape[-1]),
            targets.reshape(-1),
        )
        if importance is None:
            importance = torch.ones(batch_size, device=self.device)
        critic_importance = importance.repeat(self.horizon)
        num_samples = flat_critic_features.shape[0]
        minibatch_size = num_samples // self.config.critic_minibatches
        for _ in range(self.config.critic_epochs):
            sample_permutation = torch.randperm(num_samples, device=self.device)
            for component_index in range(self.config.critic_minibatches):
                selected_indices = sample_permutation[
                    component_index * minibatch_size : (component_index + 1) * minibatch_size
                ]
                value_loss = self.critic_loss(
                    flat_critic_features[selected_indices], flat_value_targets[selected_indices],
                    critic_importance[selected_indices],
                )
                self.critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.critic_optimizer.step()
        return value_loss
