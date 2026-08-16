from __future__ import annotations

import socket
import threading
import time
import unittest
import tempfile
from pathlib import Path

import numpy as np

from trackmania_rl.config import AppConfig
from trackmania_rl.checkpoints import (
    TrainingCheckpointCallback,
    learn_with_failure_checkpoint,
)
from trackmania_rl.env import TrackmaniaVisionEnv
from trackmania_rl.factory import make_ppo
from trackmania_rl.mock_windows import MockWindowsBridge
from trackmania_rl.network import (
    EnvironmentRecoveryTimeout,
    TrackmaniaConnection,
)
from trackmania_rl.reward import RewardFunction, RewardResult, StuckDetector
from vision.protocol import (
    ACTION_COMMAND_SIZE,
    COMMAND_RESET_EPISODE,
    FRAME_HEADER_V2_SIZE,
    PROTOCOL_V2,
    PROTOCOL_V3,
    RESET_COMMAND_SIZE,
    STATUS_ENV_PAUSED,
    STATUS_ENV_RECOVERING,
    STATUS_MAGIC,
    STATUS_SIZE,
    STATUS_STRUCT,
    ProtocolError,
    encode_status,
    encode_reset,
    recv_windows_message,
)


class TrackingReward(RewardFunction):
    def __init__(self, config) -> None:
        self.detector = StuckDetector(config)
        self.compute_calls = 0
        self.reset_calls = 0

    def reset(self, first_frame, now: float) -> None:
        del first_frame
        self.reset_calls += 1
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
        self.compute_calls += 1
        stuck = self.detector.update(
            0.0, applied_throttle, applied_brake, now
        )
        return RewardResult(
            -1.0 if stuck else 0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0 if stuck else 0.0,
            stuck,
            self.detector.candidate_duration,
            True,
        )


class SupervisorV3Tests(unittest.TestCase):
    def make_env(
        self,
        *,
        interruptions: set[int] | None = None,
        recovery_delay: float = 0.0,
        recovery_timeout: float = 1.0,
        action_timeout: float = 1.0,
        recovery_episode_increment: int = 1,
        recovery_observation_step: int = 0,
    ):
        config = AppConfig()
        config.network.protocol_version = PROTOCOL_V3
        config.network.environment_recovery_timeout_seconds = recovery_timeout
        config.environment.max_episode_seconds = 1000.0
        connection = TrackmaniaConnection(
            "127.0.0.1",
            0,
            action_timeout,
            2.0,
            PROTOCOL_V3,
            recovery_timeout,
        )
        connection.open()
        mock = MockWindowsBridge(
            "127.0.0.1",
            connection.bound_port,
            protocol_version=PROTOCOL_V3,
            interrupt_after_actions=interruptions,
            recovery_delay_seconds=recovery_delay,
            recovery_episode_increment=recovery_episode_increment,
            recovery_observation_step=recovery_observation_step,
        )
        mock.start()
        reward = TrackingReward(config.reward)
        env = TrackmaniaVisionEnv(
            config,
            connection=connection,
            reward_function=reward,
        )
        self.addCleanup(env.close)
        self.addCleanup(mock.close)
        return env, mock, reward, config

    def test_protocol_v3_constants_sizes_and_v2_unchanged(self):
        self.assertEqual(STATUS_ENV_PAUSED, 3)
        self.assertEqual(STATUS_ENV_RECOVERING, 4)
        self.assertEqual(STATUS_STRUCT.format, "!4sBBHII")
        self.assertEqual(STATUS_SIZE, 16)
        self.assertEqual(FRAME_HEADER_V2_SIZE, 42)
        self.assertEqual(ACTION_COMMAND_SIZE, 28)
        self.assertEqual(RESET_COMMAND_SIZE, 8)
        self.assertEqual(encode_reset(PROTOCOL_V2)[4], PROTOCOL_V2)
        self.assertEqual(encode_reset(PROTOCOL_V3)[4], PROTOCOL_V3)
        packet = encode_status(STATUS_ENV_PAUSED, 1, 2, PROTOCOL_V3)
        left, right = socket.socketpair()
        try:
            left.sendall(packet)
            with self.assertRaisesRegex(ProtocolError, "status version must be 2"):
                recv_windows_message(right, PROTOCOL_V2)
        finally:
            left.close()
            right.close()

    def test_interruption_truncates_without_reward_or_redundant_reset(self):
        env, mock, reward, _ = self.make_env(interruptions={1})
        env.reset()
        old_frame = env._last_frame
        observation, value, terminated, truncated, info = env.step(
            np.array([0.0], dtype=np.float32)
        )
        self.assertEqual(value, 0.0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "environment_interruption")
        self.assertEqual(reward.compute_calls, 0)
        self.assertIsNot(env._last_frame, old_frame)
        self.assertTrue(all(np.array_equal(observation[0], frame) for frame in observation))
        reset_count_before = mock.reset_count
        recovered, reset_info = env.reset()
        self.assertEqual(mock.reset_count, reset_count_before)
        self.assertEqual(reset_info["episode_step"], 0)
        self.assertTrue(np.array_equal(recovered, observation))
        self.assertEqual(mock.commands.count(COMMAND_RESET_EPISODE), 1)

    def test_stuck_and_temporal_state_reset_and_grace_restarts(self):
        env, _, reward, _ = self.make_env(interruptions={2})
        env.config.reward.stuck_grace_seconds = 0.0
        env.config.reward.stuck_duration_seconds = 100.0
        env.reset()
        env.step(np.array([0.0], dtype=np.float32))
        self.assertIsNotNone(reward.detector.candidate_started_at)
        _, _, _, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
        self.assertTrue(truncated)
        self.assertIsNone(reward.detector.candidate_started_at)
        self.assertEqual(reward.detector.candidate_duration, 0.0)
        self.assertIsNone(reward.detector.previous_motion)
        self.assertEqual(reward.compute_calls, 1)
        self.assertEqual(reward.reset_calls, 2)

    def test_long_manual_pause_uses_recovery_timeout_and_generates_no_experience(self):
        env, mock, reward, _ = self.make_env(
            interruptions={1},
            recovery_delay=0.2,
            action_timeout=0.05,
            recovery_timeout=1.0,
        )
        env.reset()
        result = []
        thread = threading.Thread(
            target=lambda: result.append(env.step(np.array([0.0], dtype=np.float32)))
        )
        thread.start()
        time.sleep(0.08)
        self.assertEqual(len(mock.commands), 2)  # initial RESET, then ACTION
        self.assertEqual(env.total_environment_steps, 0)
        self.assertEqual(reward.compute_calls, 0)
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(result[0][3])
        info = result[0][4]
        self.assertGreaterEqual(info["environment_recovery_time"], 0.18)
        self.assertEqual(info["environment_interruptions"], 1)
        self.assertEqual(info["environment_recoveries"], 1)
        self.assertGreaterEqual(info["environment_recovery_time_total"], 0.18)
        self.assertGreaterEqual(info["environment_recovery_time_max"], 0.18)

    def test_recovery_timeout_has_diagnostics(self):
        env, _, _, _ = self.make_env(
            interruptions={1}, recovery_delay=0.2, recovery_timeout=0.05
        )
        env.reset()
        with self.assertRaises(EnvironmentRecoveryTimeout) as caught:
            env.step(np.array([0.0], dtype=np.float32))
        self.assertEqual(caught.exception.previous_episode_id, 1)
        self.assertEqual(caught.exception.expected_episode_id, 2)
        self.assertEqual(caught.exception.last_status, "ENV_RECOVERING")
        self.assertGreaterEqual(caught.exception.elapsed_recovery_time, 0.04)

    def test_recovery_episode_mismatch_fails_closed(self):
        env, _, _, _ = self.make_env(
            interruptions={1}, recovery_episode_increment=2
        )
        env.reset()
        with self.assertRaisesRegex(ProtocolError, "replacement episode"):
            env.step(np.array([0.0], dtype=np.float32))

    def test_first_recovered_observation_must_be_step_zero(self):
        env, _, _, _ = self.make_env(
            interruptions={1}, recovery_observation_step=1
        )
        env.reset()
        with self.assertRaisesRegex(ProtocolError, "observation steps differ"):
            env.step(np.array([0.0], dtype=np.float32))

    def test_malformed_v3_status_fails_closed(self):
        packet = STATUS_STRUCT.pack(STATUS_MAGIC, PROTOCOL_V3, 9, STATUS_SIZE, 1, 0)
        left, right = socket.socketpair()
        try:
            left.sendall(packet)
            with self.assertRaisesRegex(ProtocolError, "unknown status type"):
                recv_windows_message(right, PROTOCOL_V3)
        finally:
            left.close()
            right.close()

    def test_regular_v3_action_and_reset_still_work(self):
        env, mock, reward, _ = self.make_env()
        env.reset()
        time.sleep(0.02)  # trainer-side delay before ACTION remains ordinary behavior
        _, _, terminated, truncated, _ = env.step(
            np.array([0.0], dtype=np.float32)
        )
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward.compute_calls, 1)
        env.reset()
        self.assertEqual(mock.reset_count, 2)

    def test_repeated_interruptions_and_mock_ppo_single_learn_call(self):
        env, mock, _, config = self.make_env(
            interruptions={2, 5, 8, 11, 14}, recovery_delay=0.08
        )
        config.ppo.n_steps = 16
        config.ppo.batch_size = 8
        config.ppo.n_epochs = 1
        model, _ = make_ppo(config, env, "cpu", tensorboard_log=None)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_callback = TrainingCheckpointCallback(
                directory,
                16,
                2,
                config.to_dict(),
                periodic_checkpoint_frequency=8,
                verbose=0,
            )
            learn_with_failure_checkpoint(
                model,
                directory,
                total_timesteps=16,
                callback=checkpoint_callback,
            )
            self.assertFalse((Path(directory) / "interrupted_model.zip").exists())
        self.assertGreaterEqual(env.environment_interruptions, 4)
        self.assertEqual(env.environment_interruptions, env.environment_recoveries)
        self.assertEqual(mock.reset_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
