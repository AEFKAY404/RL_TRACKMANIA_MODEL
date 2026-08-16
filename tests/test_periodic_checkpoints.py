from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trackmania_rl.checkpoints import (
    TrainingCheckpointCallback,
    learn_with_failure_checkpoint,
)
from trackmania_rl.config import AppConfig
from train import parse_args


class StubModel:
    def __init__(self, num_timesteps: int = 0, failure: BaseException | None = None):
        self.num_timesteps = num_timesteps
        self.failure = failure
        self.saved: list[Path] = []

    def save(self, path) -> None:
        target = Path(path)
        if target.suffix != ".zip":
            target = target.with_suffix(".zip")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub")
        self.saved.append(target)

    def learn(self, **kwargs):
        del kwargs
        if self.failure is not None:
            raise self.failure
        return self


def callback(directory: str, model: StubModel, frequency: int = 5_000):
    result = TrainingCheckpointCallback(
        directory,
        checkpoint_every_steps=10_000,
        best_window_episodes=1,
        config={},
        periodic_checkpoint_frequency=frequency,
        verbose=0,
    )
    result.model = model
    result.num_timesteps = model.num_timesteps
    result.locals = {"infos": [], "dones": []}
    result._on_training_start()
    return result


class PeriodicCheckpointTests(unittest.TestCase):
    def test_cli_and_config_default_frequency_is_5000(self):
        self.assertEqual(parse_args([]).checkpoint_freq, 5_000)
        self.assertEqual(AppConfig().training.periodic_checkpoint_frequency, 5_000)

    def test_periodic_checkpoints_through_25000(self):
        with tempfile.TemporaryDirectory() as directory:
            model = StubModel()
            cb = callback(directory, model)
            for step in range(1, 25_001):
                model.num_timesteps = step
                cb.num_timesteps = step
                cb._on_step()
            periodic = Path(directory) / "periodic"
            self.assertEqual(
                sorted(path.name for path in periodic.glob("*.zip")),
                [
                    "ppo_10000_steps.zip",
                    "ppo_15000_steps.zip",
                    "ppo_20000_steps.zip",
                    "ppo_25000_steps.zip",
                    "ppo_5000_steps.zip",
                ],
            )

    def test_resume_uses_next_global_multiple_and_never_restarts_at_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            model = StubModel(num_timesteps=10_000)
            cb = callback(directory, model)
            self.assertEqual(cb.next_periodic_step, 15_000)
            model.num_timesteps = 15_000
            cb.num_timesteps = 15_000
            cb._on_step()
            periodic = Path(directory) / "periodic"
            self.assertTrue((periodic / "ppo_15000_steps.zip").exists())
            self.assertFalse((periodic / "ppo_5000_steps.zip").exists())

    def test_periodic_checkpoint_does_not_overwrite_existing_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            periodic = Path(directory) / "periodic"
            periodic.mkdir(parents=True)
            archive = periodic / "ppo_5000_steps.zip"
            archive.write_bytes(b"original")
            model = StubModel()
            cb = callback(directory, model)
            model.num_timesteps = cb.num_timesteps = 5_000
            cb._on_step()
            self.assertEqual(archive.read_bytes(), b"original")

    def test_latest_and_best_behavior_remain(self):
        with tempfile.TemporaryDirectory() as directory:
            model = StubModel()
            cb = callback(directory, model)
            model.num_timesteps = cb.num_timesteps = 1
            cb.locals = {
                "dones": [True],
                "infos": [{"episode_metrics": {"episode_reward": 3.0}}],
            }
            cb._on_step()
            cb._on_training_end()
            root = Path(directory)
            self.assertTrue((root / "best_model.zip").exists())
            self.assertTrue((root / "latest_model.zip").exists())

    def test_keyboard_interrupt_saves_interrupted_model_and_reraises(self):
        with tempfile.TemporaryDirectory() as directory:
            model = StubModel(failure=KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):
                learn_with_failure_checkpoint(model, directory)
            self.assertTrue((Path(directory) / "interrupted_model.zip").exists())

    def test_catchable_failure_preserves_original_exception(self):
        class ExpectedFailure(RuntimeError):
            pass

        with tempfile.TemporaryDirectory() as directory:
            model = StubModel(failure=ExpectedFailure("original"))
            with self.assertRaisesRegex(ExpectedFailure, "original"):
                learn_with_failure_checkpoint(model, directory)
            self.assertTrue((Path(directory) / "interrupted_model.zip").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
