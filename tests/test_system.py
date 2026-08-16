from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from trackmania_rl.checkpoints import TrainingCheckpointCallback
from trackmania_rl.config import AppConfig
from trackmania_rl.env import SteeringCurriculumAdapter, TrackmaniaVisionEnv
from trackmania_rl.factory import make_ppo
from trackmania_rl.mock_windows import MockWindowsBridge
from trackmania_rl.model import select_device
from trackmania_rl.network import TrackmaniaConnection
from trackmania_rl.reward import OpticalFlowReward, StuckDetector
from vision.protocol import ProtocolError, recv_windows_message


class IncrementingClock:
    def __init__(self, step: float = 0.05) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        self.value += self.step
        return self.value


class SystemTests(unittest.TestCase):
    def make_env(
        self,
        *,
        clock=None,
        disconnect_after_actions: int | None = None,
        corrupt_step_after_actions: int | None = None,
        config: AppConfig | None = None,
    ):
        config = config or AppConfig()
        connection = TrackmaniaConnection("127.0.0.1", 0, 1.0, 2.0)
        connection.open()
        mock = MockWindowsBridge(
            "127.0.0.1",
            connection.bound_port,
            disconnect_after_actions=disconnect_after_actions,
            corrupt_step_after_actions=corrupt_step_after_actions,
        )
        mock.start()
        env = TrackmaniaVisionEnv(
            config,
            connection=connection,
            clock=clock or IncrementingClock(),
        )
        self.addCleanup(env.close)
        self.addCleanup(mock.close)
        return env, mock

    def test_frame_stack_uint8_action_clip_and_curriculum(self):
        env, mock = self.make_env()
        observation, info = env.reset()
        self.assertEqual(observation.shape, (4, 90, 160))
        self.assertEqual(observation.dtype, np.uint8)
        self.assertTrue(np.array_equal(observation[0], observation[3]))
        env.step(np.array([4.0], dtype=np.float32))
        _, step, steering, throttle, brake = mock.actions[-1]
        self.assertEqual(step, 0)
        self.assertEqual((steering, throttle, brake), (1.0, 1.0, 0.0))
        self.assertEqual(info["episode_step"], 0)

    def test_reset_handshake_and_episode_synchronization(self):
        env, mock = self.make_env()
        _, first = env.reset()
        self.assertEqual((first["episode_id"], first["episode_step"]), (1, 0))
        env.step(np.array([0.0], dtype=np.float32))
        _, second = env.reset()
        self.assertEqual((second["episode_id"], second["episode_step"]), (2, 0))
        self.assertEqual(mock.reset_count, 2)

    def test_reward_is_finite(self):
        reward = OpticalFlowReward(AppConfig().reward)
        previous = np.zeros((90, 160), dtype=np.uint8)
        current = np.roll(previous + np.arange(160, dtype=np.uint8), 2, axis=1)
        reward.reset(previous, 0.0)
        result = reward.compute(previous, current, 0.05, 1.0, 0.0)
        self.assertTrue(np.isfinite(result.total))

    def test_stuck_detector(self):
        config = AppConfig().reward
        config.stuck_grace_seconds = 1.0
        config.stuck_duration_seconds = 1.0
        detector = StuckDetector(config)
        detector.reset(0.0)
        stuck = False
        for index in range(1, 41):
            stuck = detector.update(0.0, 1.0, 0.0, index * 0.05)
        self.assertTrue(stuck)

    def test_timeout_truncation(self):
        config = AppConfig()
        config.environment.max_episode_seconds = 0.1
        env, _ = self.make_env(clock=IncrementingClock(0.2), config=config)
        env.reset()
        _, _, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")

    def test_disconnect_stops_environment(self):
        env, _ = self.make_env(disconnect_after_actions=1)
        env.reset()
        with self.assertRaises((ConnectionError, OSError)):
            env.step(np.array([0.0], dtype=np.float32))

    def test_unexpected_episode_step_stops_environment(self):
        env, _ = self.make_env(corrupt_step_after_actions=1)
        env.reset()
        with self.assertRaisesRegex(ProtocolError, "expected episode step"):
            env.step(np.array([0.0], dtype=np.float32))

    def test_malformed_message(self):
        left, right = socket.socketpair()
        try:
            left.sendall(b"BAD!")
            with self.assertRaises(ProtocolError):
                recv_windows_message(right)
        finally:
            left.close()
            right.close()

    def test_random_policy_episode(self):
        config = AppConfig()
        config.environment.max_episode_seconds = 0.2
        env, _ = self.make_env(clock=IncrementingClock(0.1), config=config)
        env.reset()
        done = False
        while not done:
            _, reward, terminated, truncated, info = env.step(env.action_space.sample())
            self.assertTrue(np.isfinite(reward))
            done = terminated or truncated
        self.assertIn("episode_metrics", info)

    def test_gymnasium_check_env(self):
        env, _ = self.make_env()
        check_env(env, skip_render_check=True)

    def test_mps_detection_or_cpu_fallback(self):
        self.assertIn(select_device("auto"), ("mps", "cpu"))

    def test_ppo_checkpoint_save_load_smoke(self):
        config = AppConfig()
        config.ppo.n_steps = 16
        config.ppo.batch_size = 8
        config.ppo.n_epochs = 1
        config.environment.max_episode_seconds = 0.025
        env, _ = self.make_env(clock=IncrementingClock(0.01), config=config)
        with tempfile.TemporaryDirectory() as directory:
            model, _ = make_ppo(config, env, "cpu", tensorboard_log=directory)
            callback = TrainingCheckpointCallback(directory, 16, 2, config.to_dict(), verbose=0)
            model.learn(total_timesteps=16, callback=callback)
            checkpoint = Path(directory) / "latest_model.zip"
            self.assertTrue(checkpoint.exists())
            self.assertTrue((Path(directory) / "best_model.zip").exists())
            loaded = PPO.load(checkpoint, env=env, device="cpu")
            action, _ = loaded.predict(env.observation_space.sample(), deterministic=True)
            self.assertEqual(action.shape, (1,))

    def test_ppo_resume_keeps_global_periodic_timestep_numbers(self):
        config = AppConfig()
        config.ppo.n_steps = 4
        config.ppo.batch_size = 2
        config.ppo.n_epochs = 1
        config.environment.max_episode_seconds = 0.025
        env, _ = self.make_env(clock=IncrementingClock(0.01), config=config)
        with tempfile.TemporaryDirectory() as directory:
            model, _ = make_ppo(config, env, "cpu", tensorboard_log=directory)
            first_callback = TrainingCheckpointCallback(
                directory,
                checkpoint_every_steps=4,
                best_window_episodes=2,
                config=config.to_dict(),
                periodic_checkpoint_frequency=4,
                verbose=0,
            )
            model.learn(total_timesteps=4, callback=first_callback)
            root = Path(directory)
            self.assertTrue((root / "periodic/ppo_4_steps.zip").exists())

            resumed = PPO.load(root / "latest_model.zip", env=env, device="cpu")
            self.assertEqual(resumed.num_timesteps, 4)
            resumed_callback = TrainingCheckpointCallback(
                directory,
                checkpoint_every_steps=4,
                best_window_episodes=2,
                config=config.to_dict(),
                periodic_checkpoint_frequency=4,
                verbose=0,
            )
            resumed.learn(
                total_timesteps=4,
                callback=resumed_callback,
                reset_num_timesteps=False,
            )
            self.assertEqual(resumed.num_timesteps, 8)
            self.assertTrue((root / "periodic/ppo_8_steps.zip").exists())
            self.assertEqual(
                sorted(path.name for path in (root / "periodic").glob("*.zip")),
                ["ppo_4_steps.zip", "ppo_8_steps.zip"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
