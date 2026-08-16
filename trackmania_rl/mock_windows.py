"""Deterministic protocol-v2 Windows bridge replacement for Mac-only tests."""

from __future__ import annotations

import socket
import threading
import time
from contextlib import suppress

import numpy as np

from vision.protocol import (
    ACTION_COMMAND_PAYLOAD,
    COMMAND_ACTION,
    COMMAND_RESET_EPISODE,
    ENCODING_RAW,
    STATUS_RACE_READY,
    STATUS_RESET_ACCEPTED,
    STATUS_ENV_PAUSED,
    STATUS_ENV_RECOVERING,
    PROTOCOL_V2,
    ObservationMessage,
    ProtocolError,
    encode_observation,
    encode_status,
    recv_command,
)


class MockWindowsBridge:
    def __init__(
        self,
        host: str,
        port: int,
        *,
        width: int = 160,
        height: int = 90,
        disconnect_after_actions: int | None = None,
        corrupt_step_after_actions: int | None = None,
        protocol_version: int = PROTOCOL_V2,
        interrupt_after_actions: set[int] | None = None,
        recovery_delay_seconds: float = 0.0,
        recovery_episode_increment: int = 1,
        recovery_observation_step: int = 0,
    ) -> None:
        self.host = host
        self.port = port
        self.width = width
        self.height = height
        self.disconnect_after_actions = disconnect_after_actions
        self.corrupt_step_after_actions = corrupt_step_after_actions
        self.protocol_version = protocol_version
        self.interrupt_after_actions = interrupt_after_actions or set()
        self.recovery_delay_seconds = recovery_delay_seconds
        self.recovery_episode_increment = recovery_episode_increment
        self.recovery_observation_step = recovery_observation_step
        self.episode_id = 0
        self.episode_step = 0
        self.frame_id = 0
        self.actions: list[tuple[int, int, float, float, float]] = []
        self.reset_count = 0
        self.commands: list[int] = []
        self.error: BaseException | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket: socket.socket | None = None

    def _frame(self) -> bytes:
        y, x = np.indices((self.height, self.width))
        shift = self.episode_step * 3
        image = ((x // 8 + (y + shift) // 8) % 2 * 110 + 50).astype(np.uint8)
        center = self.width // 2 + int(12 * np.sin(self.episode_step / 6))
        image[:, max(0, center - 2) : min(self.width, center + 2)] = 240
        return image.tobytes()

    def _observation(self) -> bytes:
        message = ObservationMessage(
            self.frame_id,
            time.perf_counter_ns(),
            self.episode_id,
            self.episode_step,
            self.width,
            self.height,
            1,
            ENCODING_RAW,
            self._frame(),
        )
        self.frame_id += 1
        return encode_observation(message, self.protocol_version)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _connect(self) -> socket.socket:
        deadline = time.monotonic() + 5.0
        while not self._stop.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=0.2)
                sock.settimeout(2.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return sock
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        raise RuntimeError("mock stopped before connecting")

    def _run(self) -> None:
        try:
            sock = self._connect()
            self._socket = sock
            sock.sendall(
                encode_status(
                    STATUS_RACE_READY,
                    self.episode_id,
                    self.episode_step,
                    self.protocol_version,
                )
            )
            sock.sendall(self._observation())
            while not self._stop.is_set():
                command_type, payload = recv_command(sock, self.protocol_version)
                self.commands.append(command_type)
                if command_type == COMMAND_ACTION:
                    episode_id, episode_step, steering, throttle, brake = (
                        ACTION_COMMAND_PAYLOAD.unpack(payload)
                    )
                    if (episode_id, episode_step) != (self.episode_id, self.episode_step):
                        raise ProtocolError("Mac ACTION episode metadata mismatch")
                    self.actions.append(
                        (episode_id, episode_step, steering, throttle, brake)
                    )
                    if len(self.actions) in self.interrupt_after_actions:
                        sock.sendall(
                            encode_status(
                                STATUS_ENV_PAUSED,
                                self.episode_id,
                                self.episode_step,
                                self.protocol_version,
                            )
                        )
                        self.episode_id = (
                            self.episode_id + self.recovery_episode_increment
                        ) & 0xFFFFFFFF
                        self.episode_step = 0
                        sock.sendall(
                            encode_status(
                                STATUS_ENV_RECOVERING,
                                self.episode_id,
                                0,
                                self.protocol_version,
                            )
                        )
                        if self.recovery_delay_seconds:
                            time.sleep(self.recovery_delay_seconds)
                        sock.sendall(
                            encode_status(
                                STATUS_RACE_READY,
                                self.episode_id,
                                0,
                                self.protocol_version,
                            )
                        )
                        self.episode_step = self.recovery_observation_step
                        sock.sendall(self._observation())
                        self.episode_step = 0
                        continue
                    if (
                        self.disconnect_after_actions is not None
                        and len(self.actions) >= self.disconnect_after_actions
                    ):
                        return
                    self.episode_step += 1
                    if len(self.actions) == self.corrupt_step_after_actions:
                        self.episode_step += 1
                    sock.sendall(self._observation())
                elif command_type == COMMAND_RESET_EPISODE:
                    self.reset_count += 1
                    self.episode_id = (self.episode_id + 1) & 0xFFFFFFFF
                    self.episode_step = 0
                    sock.sendall(
                        encode_status(
                            STATUS_RESET_ACCEPTED,
                            self.episode_id,
                            self.episode_step,
                            self.protocol_version,
                        )
                    )
                    sock.sendall(
                        encode_status(
                            STATUS_RACE_READY,
                            self.episode_id,
                            self.episode_step,
                            self.protocol_version,
                        )
                    )
                    sock.sendall(self._observation())
        except BaseException as exc:
            if not self._stop.is_set():
                self.error = exc
        finally:
            if self._socket is not None:
                with suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)
                self._socket.close()

    def close(self) -> None:
        self._stop.set()
        if self._socket is not None:
            with suppress(OSError):
                self._socket.shutdown(socket.SHUT_RDWR)
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def assert_healthy(self) -> None:
        if self.error is not None:
            raise AssertionError("mock Windows bridge failed") from self.error
