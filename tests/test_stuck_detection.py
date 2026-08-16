from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from trackmania_rl.config import AppConfig, load_config
from trackmania_rl.env import TrackmaniaVisionEnv
from trackmania_rl.mock_windows import MockWindowsBridge
from trackmania_rl.network import TrackmaniaConnection
from trackmania_rl.reward import RewardFunction, RewardResult, StuckDetector


class IncrementingClock:
    def __init__(self, step: float) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        self.value += self.step
        return self.value


class ControlledReward(RewardFunction):
    def __init__(self, config, motion: float = 0.0) -> None:
        self.detector = StuckDetector(config)
        self.motion = motion
        self.last_throttle = -1.0
        self.last_brake = -1.0

    def reset(self, first_frame, now: float) -> None:
        del first_frame
        self.detector.reset(now)

    def compute(
        self,
        previous_frame,
        current_frame,
        now: float,
        applied_throttle: float,
        applied_brake: float,
    ) -> RewardResult:
        del previous_frame, current_frame
        self.last_throttle = applied_throttle
        self.last_brake = applied_brake
        stuck = self.detector.update(
            self.motion, applied_throttle, applied_brake, now
        )
        penalty = -1.0 if stuck else 0.0
        return RewardResult(
            penalty,
            0.0,
            self.motion,
            0.0,
            0.0,
            0.0,
            penalty,
            stuck,
            self.detector.candidate_duration,
            self.detector.trying_to_move(applied_throttle, applied_brake),
        )


class FutureAdapter:
    def __init__(self, throttle: float, brake: float) -> None:
        self.throttle = throttle
        self.brake = brake

    def map(self, action):
        return float(action[0]), self.throttle, self.brake


class StuckDetectorTests(unittest.TestCase):
    def config(self):
        config = AppConfig().reward
        config.stuck_motion_threshold = 0.08
        config.stuck_duration_seconds = 2.5
        config.stuck_grace_seconds = 3.0
        config.stuck_throttle_threshold = 0.5
        config.stuck_brake_threshold = 0.1
        return config

    def detector(self):
        detector = StuckDetector(self.config())
        detector.reset(0.0)
        return detector

    def test_no_or_below_threshold_throttle_never_starts_candidate(self):
        for throttle in (0.0, 0.49):
            detector = self.detector()
            for now in (3.0, 4.0, 8.0):
                self.assertFalse(detector.update(0.0, throttle, 0.0, now))
                self.assertEqual(detector.candidate_duration, 0.0)

    def test_sufficient_throttle_starts_and_continuous_condition_triggers(self):
        detector = self.detector()
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 3.0))
        self.assertEqual(detector.candidate_duration, 0.0)
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 5.49))
        self.assertTrue(detector.update(0.0, 1.0, 0.0, 5.5))
        self.assertAlmostEqual(detector.candidate_duration, 2.5)

    def test_motion_recovery_resets_candidate(self):
        detector = self.detector()
        detector.update(0.0, 1.0, 0.0, 3.0)
        detector.update(0.0, 1.0, 0.0, 4.0)
        self.assertFalse(detector.update(0.08, 1.0, 0.0, 4.1))
        self.assertEqual(detector.candidate_duration, 0.0)
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 6.5))

    def test_throttle_release_and_braking_reset_candidate(self):
        for throttle, brake in ((0.49, 0.0), (1.0, 0.1), (1.0, 1.0)):
            detector = self.detector()
            detector.update(0.0, 1.0, 0.0, 3.0)
            detector.update(0.0, 1.0, 0.0, 4.0)
            self.assertFalse(detector.update(0.0, throttle, brake, 4.1))
            self.assertEqual(detector.candidate_duration, 0.0)

    def test_grace_does_not_accumulate_and_earliest_stuck_is_5_5_seconds(self):
        detector = self.detector()
        for now in (0.5, 2.0, 2.99):
            self.assertFalse(detector.update(0.0, 1.0, 0.0, now))
            self.assertEqual(detector.candidate_duration, 0.0)
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 3.0))
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 5.499))
        self.assertTrue(detector.update(0.0, 1.0, 0.0, 5.5))

    def test_reset_clears_candidate_and_previous_episode_state(self):
        detector = self.detector()
        detector.update(0.0, 1.0, 0.0, 3.0)
        detector.update(0.0, 1.0, 0.0, 5.0)
        self.assertGreater(detector.candidate_duration, 0.0)
        detector.reset(10.0)
        self.assertEqual(detector.candidate_duration, 0.0)
        self.assertIsNone(detector.candidate_started_at)
        self.assertIsNone(detector.previous_motion)
        self.assertFalse(detector.update(0.0, 1.0, 0.0, 12.99))
        self.assertEqual(detector.candidate_duration, 0.0)

    def test_legacy_window_config_migrates_to_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(
                json.dumps({"reward": {"stuck_window_seconds": 4.0}}),
                encoding="utf-8",
            )
            self.assertEqual(load_config(path).reward.stuck_duration_seconds, 4.0)


class EnvironmentStuckTests(unittest.TestCase):
    def make_env(self, *, config: AppConfig, clock=None):
        connection = TrackmaniaConnection("127.0.0.1", 0, 1.0, 2.0)
        connection.open()
        mock = MockWindowsBridge("127.0.0.1", connection.bound_port)
        mock.start()
        env = TrackmaniaVisionEnv(
            config,
            connection=connection,
            clock=clock or IncrementingClock(0.05),
        )
        self.addCleanup(env.close)
        self.addCleanup(mock.close)
        return env, mock

    def test_applied_clamped_action_drives_stuck_detector(self):
        config = AppConfig()
        controlled = ControlledReward(config.reward)
        env, mock = self.make_env(config=config)
        env.reward_function = controlled
        env.adapter = FutureAdapter(throttle=2.0, brake=-1.0)
        env.reset()
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertEqual((controlled.last_throttle, controlled.last_brake), (1.0, 0.0))
        self.assertEqual((info["applied_throttle"], info["applied_brake"]), (1.0, 0.0))
        self.assertEqual(mock.actions[-1][3:], (1.0, 0.0))

    def test_v1_mapping_and_stuck_diagnostics_and_flags(self):
        config = AppConfig()
        config.reward.stuck_grace_seconds = 0.0
        config.reward.stuck_duration_seconds = 0.1
        controlled = ControlledReward(config.reward)
        env, mock = self.make_env(
            config=config, clock=IncrementingClock(0.1)
        )
        env.reward_function = controlled
        env.reset()
        env.step(np.array([0.0], dtype=np.float32))
        _, _, terminated, truncated, info = env.step(
            np.array([0.0], dtype=np.float32)
        )
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["termination_reason"], "stuck")
        self.assertEqual(info["applied_throttle"], 1.0)
        self.assertEqual(info["applied_brake"], 0.0)
        self.assertIn("motion_metric", info)
        self.assertGreaterEqual(info["stuck_candidate_duration"], 0.1)
        self.assertEqual(mock.actions[-1][3:], (1.0, 0.0))

    def test_environment_reset_clears_candidate(self):
        config = AppConfig()
        config.reward.stuck_grace_seconds = 0.0
        config.reward.stuck_duration_seconds = 1.0
        controlled = ControlledReward(config.reward)
        env, _ = self.make_env(config=config, clock=IncrementingClock(0.4))
        env.reward_function = controlled
        env.reset()
        env.step(np.array([0.0], dtype=np.float32))
        env.step(np.array([0.0], dtype=np.float32))
        self.assertGreater(controlled.detector.candidate_duration, 0.0)
        env.reset()
        self.assertEqual(controlled.detector.candidate_duration, 0.0)
        self.assertIsNone(controlled.detector.previous_motion)


if __name__ == "__main__":
    unittest.main(verbosity=2)
