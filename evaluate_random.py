#!/usr/bin/env python3
"""Evaluate uniformly random steering using the real environment and reward."""

from __future__ import annotations

import argparse
import logging

from trackmania_rl.config import load_config
from trackmania_rl.factory import make_env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--protocol-version", type=int, choices=(2, 3))
    parser.add_argument("--environment-recovery-timeout", type=float)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.host:
        config.network.host = args.host
    if args.port is not None:
        config.network.port = args.port
    if args.protocol_version is not None:
        config.network.protocol_version = args.protocol_version
    if args.environment_recovery_timeout is not None:
        config.network.environment_recovery_timeout_seconds = args.environment_recovery_timeout
    env = make_env(config, render=args.render)
    try:
        for _ in range(args.episodes):
            _, _ = env.reset()
            done = False
            while not done:
                _, _, terminated, truncated, info = env.step(env.action_space.sample())
                done = terminated or truncated
            logging.info("Random baseline episode: %s", info["episode_metrics"])
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
