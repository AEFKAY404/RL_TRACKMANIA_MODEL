#!/usr/bin/env python3
"""Train a randomly initialized PPO policy against the Windows bridge."""

from __future__ import annotations

import argparse
import logging

from stable_baselines3 import PPO

from trackmania_rl.checkpoints import (
    TrainingCheckpointCallback,
    learn_with_failure_checkpoint,
)
from trackmania_rl.config import load_config, save_config
from trackmania_rl.factory import make_env, make_ppo
from trackmania_rl.model import count_trainable_parameters, select_device


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--protocol-version", type=int, choices=(2, 3))
    parser.add_argument("--environment-recovery-timeout", type=float)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--checkpoint-freq", type=int, default=5_000)
    parser.add_argument("--resume")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)
    if args.checkpoint_freq <= 0:
        parser.error("--checkpoint-freq must be positive")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = load_config(args.config)
    if args.host is not None:
        config.network.host = args.host
    if args.port is not None:
        config.network.port = args.port
    if args.protocol_version is not None:
        config.network.protocol_version = args.protocol_version
    if args.environment_recovery_timeout is not None:
        config.network.environment_recovery_timeout_seconds = (
            args.environment_recovery_timeout
        )
    if args.timesteps is not None:
        config.training.total_timesteps = args.timesteps
    config.training.periodic_checkpoint_frequency = args.checkpoint_freq
    env = make_env(config, render=args.render)
    try:
        if args.resume:
            device = select_device(args.device)
            model = PPO.load(args.resume, env=env, device=device)
            parameters = count_trainable_parameters(model.policy)
        else:
            model, parameters = make_ppo(config, env, args.device)
        logging.info("Trainable parameters: %d", parameters)
        logging.info(
            "Periodic checkpoints: every %d timesteps",
            config.training.periodic_checkpoint_frequency,
        )
        logging.info(
            "Checkpoint directory: %s/periodic",
            config.training.checkpoint_dir,
        )
        logging.info("Starting model timestep: %d", model.num_timesteps)
        save_config(config, f"{config.training.checkpoint_dir}/training_config.json")
        callback = TrainingCheckpointCallback(
            config.training.checkpoint_dir,
            config.training.checkpoint_every_steps,
            config.training.best_window_episodes,
            config.to_dict(),
            config.training.periodic_checkpoint_frequency,
        )
        learn_with_failure_checkpoint(
            model,
            config.training.checkpoint_dir,
            total_timesteps=config.training.total_timesteps,
            callback=callback,
            reset_num_timesteps=not bool(args.resume),
            progress_bar=True,
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
