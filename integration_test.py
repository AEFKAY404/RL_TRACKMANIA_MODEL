#!/usr/bin/env python3
"""Real Windows protocol/reset test with neutral steering and no learning."""

from __future__ import annotations

import argparse
import logging

import numpy as np

from trackmania_rl.config import load_config
from trackmania_rl.env import TrackmaniaVisionEnv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6000)
    parser.add_argument("--protocol-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--environment-recovery-timeout", type=float, default=300.0)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    config.network.host = args.host
    config.network.port = args.port
    config.network.protocol_version = args.protocol_version
    config.network.environment_recovery_timeout_seconds = args.environment_recovery_timeout
    env = TrackmaniaVisionEnv(config)
    try:
        observation, info = env.reset()
        logging.info("Reset synchronized: %s, observation=%s", info, observation.shape)
        for index in range(args.steps):
            _, reward, terminated, truncated, info = env.step(
                np.array([0.0], dtype=np.float32)
            )
            if not np.isfinite(reward):
                raise RuntimeError("non-finite reward")
            if terminated or truncated:
                logging.info("Episode boundary at integration step %d", index + 1)
                env.reset()
        logging.info(
            "Integration passed: %d actions; last episode=%d step=%d",
            args.steps,
            info["episode_id"],
            info["episode_step"],
        )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
