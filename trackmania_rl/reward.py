"""Modular visual-motion reward and telemetry-free stuck detection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import RewardConfig


@dataclass(frozen=True, slots=True)
class RewardResult:
    total: float
    motion_reward: float
    motion_magnitude: float
    directional_coherence: float
    chaos_penalty: float
    alive_bonus: float
    stuck_penalty: float
    stuck: bool
    stuck_candidate_duration: float
    trying_to_move: bool


class StuckDetector:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.started_at = 0.0
        self.candidate_started_at: float | None = None
        self.candidate_duration = 0.0
        self.previous_motion: float | None = None

    def reset(self, now: float) -> None:
        self.started_at = now
        self.candidate_started_at = None
        self.candidate_duration = 0.0
        self.previous_motion = None

    def _clear_candidate(self) -> None:
        self.candidate_started_at = None
        self.candidate_duration = 0.0

    def update(
        self,
        motion: float,
        applied_throttle: float,
        applied_brake: float,
        now: float,
    ) -> bool:
        self.previous_motion = motion
        if now - self.started_at < self.config.stuck_grace_seconds:
            self._clear_candidate()
            return False

        trying_to_move = (
            applied_throttle >= self.config.stuck_throttle_threshold
            and applied_brake < self.config.stuck_brake_threshold
        )
        low_motion = motion < self.config.stuck_motion_threshold
        if not trying_to_move or not low_motion:
            self._clear_candidate()
            return False
        if self.candidate_started_at is None:
            self.candidate_started_at = now
        self.candidate_duration = max(0.0, now - self.candidate_started_at)
        return self.candidate_duration >= self.config.stuck_duration_seconds

    def trying_to_move(self, applied_throttle: float, applied_brake: float) -> bool:
        return (
            applied_throttle >= self.config.stuck_throttle_threshold
            and applied_brake < self.config.stuck_brake_threshold
        )


class RewardFunction:
    def reset(self, first_frame: NDArray[np.uint8], now: float) -> None:
        raise NotImplementedError

    def compute(
        self,
        previous_frame: NDArray[np.uint8],
        current_frame: NDArray[np.uint8],
        now: float,
        applied_throttle: float,
        applied_brake: float,
    ) -> RewardResult:
        raise NotImplementedError


class OpticalFlowReward(RewardFunction):
    """Reward coherent scene motion while penalizing directionally chaotic flow."""

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.stuck_detector = StuckDetector(config)
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpticalFlowReward requires opencv-python") from exc
        self.cv2 = cv2

    def reset(self, first_frame: NDArray[np.uint8], now: float) -> None:
        del first_frame
        self.stuck_detector.reset(now)

    def _small(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        return self.cv2.resize(
            frame,
            (self.config.flow_downsample_width, self.config.flow_downsample_height),
            interpolation=self.cv2.INTER_AREA,
        )

    def compute(
        self,
        previous_frame: NDArray[np.uint8],
        current_frame: NDArray[np.uint8],
        now: float,
        applied_throttle: float,
        applied_brake: float,
    ) -> RewardResult:
        previous = self._small(previous_frame)
        current = self._small(current_frame)
        flow = self.cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 2, 5, 1.1, 0
        )
        magnitude = np.linalg.norm(flow, axis=2)
        robust_motion = float(np.median(np.clip(magnitude, 0.0, 20.0)))
        moving = magnitude > 0.05
        if np.any(moving):
            unit = flow[moving] / np.maximum(magnitude[moving, None], 1e-6)
            coherence = float(np.linalg.norm(np.mean(unit, axis=0)))
        else:
            coherence = 0.0
        chaos = 1.0 - coherence
        base = math.tanh(robust_motion / self.config.motion_normalizer)
        motion_reward = self.config.motion_scale * base * (
            (1.0 - self.config.coherence_weight)
            + self.config.coherence_weight * coherence
        )
        chaos_penalty = -self.config.chaos_penalty_weight * base * chaos
        stuck = self.stuck_detector.update(
            robust_motion, applied_throttle, applied_brake, now
        )
        stuck_penalty = self.config.stuck_penalty if stuck else 0.0
        total = motion_reward + chaos_penalty + self.config.alive_bonus + stuck_penalty
        values = (total, motion_reward, robust_motion, coherence, chaos_penalty)
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("non-finite visual reward")
        return RewardResult(
            total,
            motion_reward,
            robust_motion,
            coherence,
            chaos_penalty,
            self.config.alive_bonus,
            stuck_penalty,
            stuck,
            self.stuck_detector.candidate_duration,
            self.stuck_detector.trying_to_move(applied_throttle, applied_brake),
        )
