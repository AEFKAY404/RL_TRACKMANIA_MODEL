"""Validated JSON configuration for training and evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class NetworkConfig:
    host: str = "0.0.0.0"
    port: int = 6000
    socket_timeout_seconds: float = 2.0
    reset_timeout_seconds: float = 15.0
    protocol_version: int = 2
    environment_recovery_timeout_seconds: float = 300.0


@dataclass(slots=True)
class EnvironmentConfig:
    width: int = 160
    height: int = 90
    frame_stack: int = 4
    max_episode_seconds: float = 30.0
    expected_hz: float = 20.0


@dataclass(slots=True)
class RewardConfig:
    motion_scale: float = 1.0
    motion_normalizer: float = 2.0
    coherence_weight: float = 0.5
    chaos_penalty_weight: float = 0.25
    alive_bonus: float = 0.002
    stuck_penalty: float = -1.0
    stuck_duration_seconds: float = 2.5
    stuck_motion_threshold: float = 0.08
    stuck_grace_seconds: float = 3.0
    stuck_throttle_threshold: float = 0.5
    stuck_brake_threshold: float = 0.1
    flow_downsample_width: int = 80
    flow_downsample_height: int = 45


@dataclass(slots=True)
class ModelConfig:
    conv_channels: list[int] = field(default_factory=lambda: [16, 32, 32])
    features_dim: int = 256


@dataclass(slots=True)
class PPOConfig:
    learning_rate: float = 0.0003
    n_steps: int = 512
    batch_size: int = 512
    n_epochs: int = 1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass(slots=True)
class TrainingConfig:
    total_timesteps: int = 100_000
    checkpoint_every_steps: int = 10_000
    periodic_checkpoint_frequency: int = 5_000
    best_window_episodes: int = 10
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    metrics_dir: str = "metrics"


@dataclass(slots=True)
class AppConfig:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> AppConfig:
    config = AppConfig()
    if path is None:
        return config
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # Migrate configurations written before stuck detection became a continuous,
    # action-conditional timer.
    reward_data = data.get("reward", {})
    if "stuck_window_seconds" in reward_data:
        if "stuck_duration_seconds" in reward_data:
            raise ValueError(
                "configure only stuck_duration_seconds, not stuck_window_seconds"
            )
        reward_data["stuck_duration_seconds"] = reward_data.pop(
            "stuck_window_seconds"
        )
    for section_name in ("network", "environment", "reward", "model", "ppo", "training"):
        if section_name not in data:
            continue
        section = getattr(config, section_name)
        unknown = set(data[section_name]) - set(section.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown {section_name} settings: {sorted(unknown)}")
        for key, value in data[section_name].items():
            setattr(section, key, value)
    validate_config(config)
    return config


def validate_config(config: AppConfig) -> None:
    if not 0 <= config.network.port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    if config.network.protocol_version not in (2, 3):
        raise ValueError("protocol_version must be 2 or 3")
    if config.network.environment_recovery_timeout_seconds <= 0:
        raise ValueError("environment recovery timeout must be positive")
    if config.environment.frame_stack < 1:
        raise ValueError("frame_stack must be positive")
    if config.environment.width < 1 or config.environment.height < 1:
        raise ValueError("observation dimensions must be positive")
    if config.ppo.n_steps < 2 or config.ppo.batch_size < 1:
        raise ValueError("invalid PPO rollout or batch size")
    if config.ppo.n_steps % config.ppo.batch_size != 0:
        raise ValueError("n_steps must be divisible by batch_size for one environment")
    if config.training.periodic_checkpoint_frequency <= 0:
        raise ValueError("periodic_checkpoint_frequency must be positive")
    if config.reward.stuck_duration_seconds <= 0:
        raise ValueError("stuck_duration_seconds must be positive")
    if config.reward.stuck_grace_seconds < 0:
        raise ValueError("stuck_grace_seconds must be non-negative")
    if not 0 <= config.reward.stuck_throttle_threshold <= 1:
        raise ValueError("stuck_throttle_threshold must be in [0,1]")
    if not 0 <= config.reward.stuck_brake_threshold <= 1:
        raise ValueError("stuck_brake_threshold must be in [0,1]")


def save_config(config: AppConfig, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
