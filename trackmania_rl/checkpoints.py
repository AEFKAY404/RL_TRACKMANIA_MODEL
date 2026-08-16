"""Stable-Baselines3 checkpoint and rolling-best callback."""

from __future__ import annotations

import json
import logging
import shutil
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


LOGGER = logging.getLogger(__name__)


class TrainingCheckpointCallback(BaseCallback):
    def __init__(
        self,
        checkpoint_dir: str | Path,
        checkpoint_every_steps: int,
        best_window_episodes: int,
        config: dict[str, Any],
        periodic_checkpoint_frequency: int = 5_000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.directory = Path(checkpoint_dir)
        self.every = checkpoint_every_steps
        self.rewards: deque[float] = deque(maxlen=best_window_episodes)
        self.config = config
        if periodic_checkpoint_frequency <= 0:
            raise ValueError("periodic checkpoint frequency must be positive")
        self.periodic_frequency = periodic_checkpoint_frequency
        self.periodic_directory = self.directory / "periodic"
        self.next_periodic_step = periodic_checkpoint_frequency
        self.episodes = 0
        self.best_mean = -float("inf")
        self.last_checkpoint_step = 0

    def _on_training_start(self) -> None:
        starting_step = int(self.model.num_timesteps)
        self.last_checkpoint_step = starting_step
        self.next_periodic_step = (
            (starting_step // self.periodic_frequency) + 1
        ) * self.periodic_frequency

    def _metadata(self, rolling_mean: float | None = None) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_environment_steps": int(self.num_timesteps),
            "episode_count": self.episodes,
            "rolling_mean_reward": rolling_mean,
            "configuration": self.config,
        }

    def _save_named(self, stem: str, rolling_mean: float | None = None) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / stem
        self.model.save(target)
        archive = target.with_suffix(".zip")
        target.with_suffix(".json").write_text(
            json.dumps(self._metadata(rolling_mean), indent=2) + "\n",
            encoding="utf-8",
        )
        return archive

    def _checkpoint(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        archive = self._save_named(f"checkpoint_{self.num_timesteps}_{timestamp}")
        shutil.copy2(archive, self.directory / "latest_model.zip")
        shutil.copy2(archive.with_suffix(".json"), self.directory / "latest_model.json")
        self.last_checkpoint_step = self.num_timesteps

    def _periodic_checkpoint(self) -> None:
        self.periodic_directory.mkdir(parents=True, exist_ok=True)
        target = self.periodic_directory / f"ppo_{self.num_timesteps}_steps"
        archive = target.with_suffix(".zip")
        if archive.exists():
            LOGGER.warning("Periodic checkpoint already exists; preserving %s", archive)
            return
        self.model.save(target)
        target.with_suffix(".json").write_text(
            json.dumps(self._metadata(), indent=2) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Checkpoint saved: %s", archive)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if not done or "episode_metrics" not in info:
                continue
            self.episodes += 1
            reward = float(info["episode_metrics"]["episode_reward"])
            self.rewards.append(reward)
            if len(self.rewards) == self.rewards.maxlen:
                rolling_mean = float(np.mean(self.rewards))
                if rolling_mean > self.best_mean:
                    self.best_mean = rolling_mean
                    self._save_named("best_model", rolling_mean)
        if self.num_timesteps - self.last_checkpoint_step >= self.every:
            self._checkpoint()
        while self.num_timesteps >= self.next_periodic_step:
            self._periodic_checkpoint()
            self.next_periodic_step += self.periodic_frequency
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self.last_checkpoint_step:
            self._checkpoint()


def save_interrupted_checkpoint(model, checkpoint_dir: str | Path) -> Path:
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "interrupted_model"
    model.save(target)
    archive = target.with_suffix(".zip")
    LOGGER.warning("Interrupted checkpoint saved: %s", archive)
    return archive


def learn_with_failure_checkpoint(model, checkpoint_dir: str | Path, **learn_kwargs):
    """Run SB3 learning and preserve the original failure after a best-effort save."""
    try:
        return model.learn(**learn_kwargs)
    except BaseException:
        try:
            save_interrupted_checkpoint(model, checkpoint_dir)
        except Exception:
            LOGGER.exception("Could not save interrupted checkpoint")
        raise
