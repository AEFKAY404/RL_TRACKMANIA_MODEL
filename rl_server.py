#!/usr/bin/env python3
"""Low-latency TCP server for the Mac side of Trackmania RL."""

from __future__ import annotations

import argparse
import logging
import socket
import time
from contextlib import suppress

from protocol import ConnectionClosed, recv_observation, send_action


LOGGER = logging.getLogger("trackmania_rl_server")
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5555
DEFAULT_CLIENT_TIMEOUT = 10.0
STATUS_INTERVAL_SECONDS = 10.0


def choose_action(observation: tuple[float, ...]) -> tuple[float, float, float]:
    """Return an action for one observation.

    Replace this function's body with PPO policy inference in a future phase.
    """
    del observation  # The networking test intentionally ignores the values.
    return 0.25, 1.0, 0.0


def close_client(client: socket.socket) -> None:
    """Best-effort clean shutdown of a connected client socket."""
    with suppress(OSError):
        client.shutdown(socket.SHUT_RDWR)
    client.close()


def handle_client(client: socket.socket, address: tuple[str, int]) -> None:
    """Serve observation/action exchanges until this client disconnects."""
    packet_count = 0
    connected_at = time.monotonic()
    last_status_at = connected_at

    while True:
        try:
            observation = recv_observation(client)
            steering, throttle, brake = choose_action(observation)
            send_action(client, steering, throttle, brake)
            packet_count += 1
        except socket.timeout:
            LOGGER.warning(
                "Client %s:%d timed out waiting for a complete observation",
                *address,
            )
            return
        except ConnectionClosed as exc:
            LOGGER.info("Client %s:%d disconnected (%s)", *address, exc)
            return
        except (ConnectionResetError, BrokenPipeError) as exc:
            LOGGER.info("Connection to %s:%d was lost (%s)", *address, exc)
            return

        now = time.monotonic()
        if now - last_status_at >= STATUS_INTERVAL_SECONDS:
            elapsed = now - connected_at
            LOGGER.info(
                "Client %s:%d: %d exchanges, average %.1f exchanges/s",
                *address,
                packet_count,
                packet_count / elapsed,
            )
            last_status_at = now


def run_server(host: str, port: int, client_timeout: float) -> None:
    """Listen indefinitely, serving one client at a time."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        # A short accept timeout lets Ctrl+C be handled promptly on all platforms.
        server.settimeout(1.0)
        LOGGER.info("Listening on %s:%d", host, port)

        while True:
            try:
                client, address = server.accept()
            except socket.timeout:
                continue

            LOGGER.info("Client connected from %s:%d", *address)
            try:
                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                client.settimeout(client_timeout)
                handle_client(client, address)
            except OSError:
                LOGGER.exception("Socket error while serving %s:%d", *address)
            finally:
                close_client(client)
                LOGGER.info("Ready for another client")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trackmania RL binary-protocol TCP server"
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="address to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port")
    parser.add_argument(
        "--client-timeout",
        type=float,
        default=DEFAULT_CLIENT_TIMEOUT,
        help="seconds to wait for a complete observation (default: %(default)s)",
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.client_timeout <= 0:
        parser.error("--client-timeout must be positive")
    return args


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()

    try:
        run_server(args.host, args.port, args.client_timeout)
    except KeyboardInterrupt:
        LOGGER.info("Ctrl+C received; shutting down")
    except OSError as exc:
        LOGGER.error("Could not start or continue the server: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
