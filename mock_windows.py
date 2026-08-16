#!/usr/bin/env python3
"""Run a deterministic fake Windows protocol-v2 bridge."""

from __future__ import annotations

import argparse
import logging
import time

from trackmania_rl.mock_windows import MockWindowsBridge


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="Mac server address")
    parser.add_argument("--port", type=int, default=6000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    bridge = MockWindowsBridge(args.host, args.port)
    bridge.start()
    try:
        while True:
            bridge.assert_healthy()
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
