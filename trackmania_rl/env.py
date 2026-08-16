"""Gymnasium environment backed by the Windows protocol-v2 RL bridge."""

from __future__ import annotations

import csv
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .config import AppConfig
from .network import EnvironmentRecovery, TrackmaniaConnection
from .reward import OpticalFlowReward, RewardFunction, RewardResult


LOGGER = logging.getLogger(__name__)


class SteeringCurriculumAdapter:
    """Map curriculum-specific policy output to the full controller action."""

    policy_action_size = 1

    def map(self, action: NDArray[np.float32]) -> tuple[float, float, float]:
        steering = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        return steering, 1.0, 0.0


class TrackmaniaVisionEnv(gym.Env[NDArray[np.uint8], NDArray[np.float32]]):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: AppConfig,
        *,
        connection: TrackmaniaConnection | None = None,
        reward_function: RewardFunction | None = None,
        metrics_path: str | Path | None = None,
        render_mode: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self.config = config
        self.connection = connection or TrackmaniaConnection(
            config.network.host,
            config.network.port,
            config.network.socket_timeout_seconds,
            config.network.reset_timeout_seconds,
            config.network.protocol_version,
            config.network.environment_recovery_timeout_seconds,
        )
        self.reward_function = reward_function or OpticalFlowReward(config.reward)
        self.adapter = SteeringCurriculumAdapter()
        self.render_mode = render_mode
        self.clock = clock
        shape = (
            config.environment.frame_stack,
            config.environment.height,
            config.environment.width,
        )
        self.observation_space = spaces.Box(0, 255, shape=shape, dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.frames: deque[NDArray[np.uint8]] = deque(
            maxlen=config.environment.frame_stack
        )
        self.episode_number = 0
        self.reset_count = 0
        self.total_environment_steps = 0
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_started_at = 0.0
        self.steerings: list[float] = []
        self.motion_reward_sum = 0.0
        self.stuck_count = 0
        self.environment_interruptions = 0
        self.environment_recoveries = 0
        self.environment_recovery_time_total = 0.0
        self.environment_recovery_time_max = 0.0
        self._recovered_episode_waiting_for_reset = False
        self._recovered_reset_info: dict | None = None
        self._last_frame: NDArray[np.uint8] | None = None
        self._last_reward: RewardResult | None = None
        self._metrics_file = None
        self._metrics_writer = None
        if metrics_path is not None:
            target = Path(metrics_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            exists = target.exists() and target.stat().st_size > 0
            self._metrics_file = target.open("a", newline="", encoding="utf-8")
            fields = [
                "episode",
                "episode_steps",
                "episode_duration",
                "episode_reward",
                "steering_mean",
                "steering_std",
                "motion_reward",
                "stuck_count",
                "reset_count",
                "total_environment_steps",
                "steps_per_second",
                "terminated",
                "truncated",
                "termination_reason",
                "environment_interruptions",
                "environment_recoveries",
                "environment_recovery_time_total",
                "environment_recovery_time_max",
            ]
            self._metrics_writer = csv.DictWriter(self._metrics_file, fieldnames=fields)
            if not exists:
                self._metrics_writer.writeheader()

    def _validate_frame(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        expected = (self.config.environment.height, self.config.environment.width)
        if frame.dtype != np.uint8 or frame.shape != expected:
            raise RuntimeError(
                f"expected uint8 grayscale frame {expected}, got {frame.dtype} {frame.shape}"
            )
        return frame

    def _stack(self) -> NDArray[np.uint8]:
        observation = np.stack(tuple(self.frames), axis=0)
        if not self.observation_space.contains(observation):
            raise RuntimeError("constructed observation violates observation space")
        return observation

    def _initialize_episode(self, message, frame, now: float, *, reset_requested: bool):
        self.frames.clear()
        self.frames.extend([frame] * self.config.environment.frame_stack)
        self._last_frame = frame
        self.reward_function.reset(frame, now)
        self.episode_number += 1
        if reset_requested:
            self.reset_count += 1
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_started_at = now
        self.steerings.clear()
        self.motion_reward_sum = 0.0
        self._last_reward = None
        return {
            "episode": self.episode_number,
            "episode_id": message.episode_id,
            "episode_step": message.episode_step,
            "reset_count": self.reset_count,
            "environment_interruptions": self.environment_interruptions,
            "environment_recoveries": self.environment_recoveries,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        del options
        if self._recovered_episode_waiting_for_reset:
            self._recovered_episode_waiting_for_reset = False
            assert self._recovered_reset_info is not None
            info = self._recovered_reset_info
            self._recovered_reset_info = None
            return self._stack(), info
        message = self.connection.reset_episode()
        frame = self._validate_frame(self.connection.decode_pending())
        info = self._initialize_episode(
            message, frame, self.clock(), reset_requested=True
        )
        return self._stack(), info

    def step(self, action: NDArray[np.float32]):
        if self._last_frame is None:
            raise RuntimeError("reset() must be called before step()")
        if self._recovered_episode_waiting_for_reset:
            raise RuntimeError("reset() must acknowledge the recovered episode")
        steering, throttle, brake = self.adapter.map(action)
        # These final values are both sent to Windows and passed to stuck
        # detection. Future curriculum adapters therefore cannot accidentally
        # make termination depend on unclipped policy outputs.
        steering = float(np.clip(steering, -1.0, 1.0))
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        exchange_started = time.perf_counter_ns()
        action_result = self.connection.action(steering, throttle, brake)
        exchange_ms = (time.perf_counter_ns() - exchange_started) / 1_000_000
        if isinstance(action_result, EnvironmentRecovery):
            return self._handle_environment_interruption(
                action_result, steering, throttle, brake, exchange_ms
            )
        message = action_result
        current_frame = self._validate_frame(self.connection.decode_pending())
        now = self.clock()
        reward_started = time.perf_counter_ns()
        reward_result = self.reward_function.compute(
            self._last_frame,
            current_frame,
            now,
            applied_throttle=throttle,
            applied_brake=brake,
        )
        reward_compute_ms = (time.perf_counter_ns() - reward_started) / 1_000_000
        self._last_reward = reward_result
        self.frames.append(current_frame)
        self._last_frame = current_frame
        self.episode_steps += 1
        self.total_environment_steps += 1
        self.episode_reward += reward_result.total
        self.motion_reward_sum += reward_result.motion_reward
        self.steerings.append(steering)
        terminated = reward_result.stuck
        if terminated:
            self.stuck_count += 1
        duration = now - self.episode_started_at
        truncated = (
            not terminated
            and duration >= self.config.environment.max_episode_seconds
        )
        termination_reason = "stuck" if terminated else "timeout" if truncated else None
        info = {
            "episode_id": message.episode_id,
            "episode_step": message.episode_step,
            "frame_id": message.frame_id,
            "motion_reward": reward_result.motion_reward,
            "motion_magnitude": reward_result.motion_magnitude,
            "motion_metric": reward_result.motion_magnitude,
            "directional_coherence": reward_result.directional_coherence,
            "chaos_penalty": reward_result.chaos_penalty,
            "alive_bonus": reward_result.alive_bonus,
            "stuck_penalty": reward_result.stuck_penalty,
            "total_reward": reward_result.total,
            "steering": steering,
            "throttle": throttle,
            "brake": brake,
            "applied_throttle": throttle,
            "applied_brake": brake,
            "stuck_candidate_duration": reward_result.stuck_candidate_duration,
            "trying_to_move": reward_result.trying_to_move,
            "termination_reason": termination_reason,
            "action_to_observation_ms": exchange_ms,
            "reward_compute_ms": reward_compute_ms,
        }
        if terminated:
            LOGGER.warning(
                "STUCK detected: episode_id=%d episode_step=%d "
                "active_duration=%.3f candidate_duration=%.3f motion=%.5f "
                "motion_threshold=%.5f throttle=%.3f throttle_threshold=%.3f "
                "brake=%.3f brake_threshold=%.3f",
                message.episode_id,
                message.episode_step,
                duration,
                reward_result.stuck_candidate_duration,
                reward_result.motion_magnitude,
                self.config.reward.stuck_motion_threshold,
                throttle,
                self.config.reward.stuck_throttle_threshold,
                brake,
                self.config.reward.stuck_brake_threshold,
            )
        if terminated or truncated:
            info["episode_metrics"] = self._finish_episode(
                duration, terminated, truncated, termination_reason
            )
        if self.render_mode == "human":
            self.render()
        return self._stack(), float(reward_result.total), terminated, truncated, info

    def _handle_environment_interruption(
        self,
        recovery: EnvironmentRecovery,
        steering: float,
        throttle: float,
        brake: float,
        exchange_ms: float,
    ):
        """Create a clean Gym boundary using only the first recovered race frame."""
        self.environment_interruptions += 1
        self.environment_recoveries += 1
        self.environment_recovery_time_total += recovery.recovery_time
        self.environment_recovery_time_max = max(
            self.environment_recovery_time_max, recovery.recovery_time
        )
        self.episode_steps += 1
        self.total_environment_steps += 1
        self.steerings.append(steering)
        active_duration = max(
            0.0,
            self.clock() - self.episode_started_at - recovery.recovery_time,
        )
        episode_metrics = self._finish_episode(
            active_duration,
            terminated=False,
            truncated=True,
            termination_reason="environment_interruption",
        )
        recovered_frame = self._validate_frame(
            self.connection.decode_pending()
        )
        reset_info = self._initialize_episode(
            recovery.observation,
            recovered_frame,
            self.clock(),
            reset_requested=False,
        )
        reset_info.update(
            {
                "environment_recovery_time": recovery.recovery_time,
                "recovered_from_episode_id": recovery.previous_episode_id,
            }
        )
        self._recovered_episode_waiting_for_reset = True
        self._recovered_reset_info = reset_info
        info = {
            "episode_id": recovery.previous_episode_id,
            "episode_step": recovery.previous_episode_step,
            "termination_reason": "environment_interruption",
            "applied_throttle": throttle,
            "applied_brake": brake,
            "action_to_observation_ms": exchange_ms,
            "environment_interruptions": self.environment_interruptions,
            "environment_recoveries": self.environment_recoveries,
            "environment_recovery_time": recovery.recovery_time,
            "environment_recovery_time_total": self.environment_recovery_time_total,
            "environment_recovery_time_max": self.environment_recovery_time_max,
            "episode_metrics": episode_metrics,
        }
        LOGGER.info(
            "Environment recovered: episode_id=%d step=0 after %.2f s",
            recovery.observation.episode_id,
            recovery.recovery_time,
        )
        LOGGER.info("Training resumed")
        return self._stack(), 0.0, False, True, info

    def _finish_episode(
        self,
        duration: float,
        terminated: bool,
        truncated: bool,
        termination_reason: str | None,
    ) -> dict[str, float | int | bool]:
        metrics: dict[str, float | int | bool] = {
            "episode": self.episode_number,
            "episode_steps": self.episode_steps,
            "episode_duration": duration,
            "episode_reward": self.episode_reward,
            "steering_mean": float(np.mean(self.steerings)) if self.steerings else 0.0,
            "steering_std": float(np.std(self.steerings)) if self.steerings else 0.0,
            "motion_reward": self.motion_reward_sum,
            "stuck_count": self.stuck_count,
            "reset_count": self.reset_count,
            "total_environment_steps": self.total_environment_steps,
            "steps_per_second": self.episode_steps / max(duration, 1e-9),
            "terminated": terminated,
            "truncated": truncated,
            "termination_reason": termination_reason,
            "environment_interruptions": self.environment_interruptions,
            "environment_recoveries": self.environment_recoveries,
            "environment_recovery_time_total": self.environment_recovery_time_total,
            "environment_recovery_time_max": self.environment_recovery_time_max,
        }
        if not math.isfinite(float(metrics["episode_reward"])):
            raise RuntimeError("episode reward is non-finite")
        if self._metrics_writer is not None:
            self._metrics_writer.writerow(metrics)
            assert self._metrics_file is not None
            self._metrics_file.flush()
        return metrics

    def render(self) -> None:
        if self._last_frame is None:
            return
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("rendering requires opencv-python") from exc
        display = cv2.cvtColor(self._last_frame, cv2.COLOR_GRAY2BGR)
        steering = self.steerings[-1] if self.steerings else 0.0
        cv2.putText(
            display,
            f"ep={self.episode_number} reward={self.episode_reward:.2f} steer={steering:+.2f}",
            (2, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (0, 255, 0),
            1,
        )
        cv2.imshow("Trackmania RL debug", cv2.resize(display, (640, 360)))
        cv2.waitKey(1)

    def close(self) -> None:
        self.connection.close()
        if self._metrics_file is not None:
            self._metrics_file.close()
        if self.render_mode == "human":
            with __import__("contextlib").suppress(ImportError):
                import cv2

                cv2.destroyAllWindows()
