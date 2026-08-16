"""Factories shared by training and evaluation entry points."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO

from .config import AppConfig
from .env import TrackmaniaVisionEnv
from .model import SmallTrackmaniaCNN, count_trainable_parameters, select_device


def make_env(config: AppConfig, *, render: bool = False) -> TrackmaniaVisionEnv:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    metrics = Path(config.training.metrics_dir) / f"episodes_{timestamp}.csv"
    return TrackmaniaVisionEnv(
        config,
        metrics_path=metrics,
        render_mode="human" if render else None,
    )


def make_ppo(config: AppConfig, env, device: str, tensorboard_log: str = "metrics/tensorboard"):
    selected = select_device(device)
    policy_kwargs = {
        "features_extractor_class": SmallTrackmaniaCNN,
        "features_extractor_kwargs": {
            "features_dim": config.model.features_dim,
            "conv_channels": config.model.conv_channels,
        },
        "net_arch": {"pi": [64], "vf": [64]},
        "normalize_images": True,
    }
    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=config.ppo.learning_rate,
        n_steps=config.ppo.n_steps,
        batch_size=config.ppo.batch_size,
        n_epochs=config.ppo.n_epochs,
        gamma=config.ppo.gamma,
        gae_lambda=config.ppo.gae_lambda,
        clip_range=config.ppo.clip_range,
        ent_coef=config.ppo.ent_coef,
        vf_coef=config.ppo.vf_coef,
        max_grad_norm=config.ppo.max_grad_norm,
        seed=config.training.seed,
        device=selected,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        verbose=1,
    )
    return model, count_trainable_parameters(model.policy)
