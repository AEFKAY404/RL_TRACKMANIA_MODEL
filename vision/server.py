#!/usr/bin/env python3
"""Protocol-v2 fixed-action benchmark server (not the PPO trainer)."""

from __future__ import annotations

import argparse
import logging
import math
import time

from trackmania_rl.network import TrackmaniaConnection


LOGGER = logging.getLogger("trackmania_vision_server")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6000)
    parser.add_argument("--steering", type=float, default=0.0)
    parser.add_argument("--throttle", type=float, default=0.0)
    parser.add_argument("--brake", type=float, default=0.0)
    parser.add_argument("--client-timeout", type=float, default=2.0)
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in (args.steering, args.throttle, args.brake)):
        parser.error("actions must be finite")
    if not -1 <= args.steering <= 1:
        parser.error("steering must be in [-1,1]")
    if not 0 <= args.throttle <= 1 or not 0 <= args.brake <= 1:
        parser.error("throttle and brake must be in [0,1]")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    connection = TrackmaniaConnection(
        args.host, args.port, args.client_timeout, reset_timeout_seconds=15.0
    )
    frames = 0
    started = time.monotonic()
    last_log = started
    try:
        observation = connection.accept_and_sync()
        LOGGER.info(
            "Windows connected: episode=%d step=%d", observation.episode_id, observation.episode_step
        )
        while True:
            observation = connection.action(args.steering, args.throttle, args.brake)
            frames += 1
            now = time.monotonic()
            if now - last_log >= 10:
                LOGGER.info(
                    "frames=%d fps=%.2f episode=%d step=%d payload=%d",
                    frames,
                    frames / (now - started),
                    observation.episode_id,
                    observation.episode_step,
                    len(observation.payload),
                )
                last_log = now
    except KeyboardInterrupt:
        LOGGER.info("Ctrl+C received")
    except (OSError, ConnectionError, ValueError) as exc:
        LOGGER.error("Vision server stopped safely: %s", exc)
        return 1
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
