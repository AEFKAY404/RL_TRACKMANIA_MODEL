"""Strict protocol-v2/v3 server state machine used by Gymnasium."""

from __future__ import annotations

import socket
import time
import logging
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum

from vision.protocol import (
    STATUS_RACE_READY,
    STATUS_RESET_ACCEPTED,
    STATUS_ENV_PAUSED,
    STATUS_ENV_RECOVERING,
    PROTOCOL_V2,
    PROTOCOL_V3,
    ObservationMessage,
    ProtocolError,
    StatusMessage,
    decode_frame,
    encode_action,
    encode_reset,
    recv_windows_message,
)


LOGGER = logging.getLogger(__name__)


class ConnectionState(Enum):
    NORMAL = "normal"
    WINDOWS_RECOVERING = "windows_recovering"


class EnvironmentRecoveryTimeout(TimeoutError):
    def __init__(
        self,
        previous_episode_id: int,
        expected_episode_id: int,
        last_status: str,
        elapsed_recovery_time: float,
    ) -> None:
        self.previous_episode_id = previous_episode_id
        self.expected_episode_id = expected_episode_id
        self.last_status = last_status
        self.elapsed_recovery_time = elapsed_recovery_time
        super().__init__(
            "environment recovery timed out: "
            f"previous_episode_id={previous_episode_id} "
            f"expected_episode_id={expected_episode_id} "
            f"last_status={last_status} "
            f"elapsed_recovery_time={elapsed_recovery_time:.3f}s"
        )


@dataclass(frozen=True, slots=True)
class EnvironmentRecovery:
    observation: ObservationMessage
    previous_episode_id: int
    previous_episode_step: int
    recovery_time: float


class TrackmaniaConnection:
    def __init__(
        self,
        host: str,
        port: int,
        socket_timeout_seconds: float,
        reset_timeout_seconds: float,
        protocol_version: int = PROTOCOL_V2,
        environment_recovery_timeout_seconds: float = 300.0,
    ) -> None:
        if protocol_version not in (PROTOCOL_V2, PROTOCOL_V3):
            raise ValueError("protocol_version must be 2 or 3")
        self.host = host
        self.port = port
        self.socket_timeout_seconds = socket_timeout_seconds
        self.reset_timeout_seconds = reset_timeout_seconds
        self.protocol_version = protocol_version
        self.environment_recovery_timeout_seconds = (
            environment_recovery_timeout_seconds
        )
        self.listener: socket.socket | None = None
        self.client: socket.socket | None = None
        self.pending: ObservationMessage | None = None
        self.ready: StatusMessage | None = None
        self.state = ConnectionState.NORMAL

    def open(self) -> None:
        if self.listener is not None:
            return
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(1)
        self.listener = listener

    @property
    def bound_port(self) -> int:
        if self.listener is None:
            raise RuntimeError("listener is not open")
        return int(self.listener.getsockname()[1])

    def accept_and_sync(self) -> ObservationMessage:
        self.open()
        assert self.listener is not None
        client, _ = self.listener.accept()
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        client.settimeout(self.reset_timeout_seconds)
        self.client = client
        message = recv_windows_message(client, self.protocol_version)
        if not isinstance(message, StatusMessage) or message.status_type != STATUS_RACE_READY:
            raise ProtocolError("first message after connect must be RACE_READY")
        self.ready = message
        observation = recv_windows_message(client, self.protocol_version)
        if not isinstance(observation, ObservationMessage):
            raise ProtocolError("RACE_READY must be followed by an observation")
        self._verify_ready_observation(message, observation, allow_nonzero_step=True)
        self.pending = observation
        client.settimeout(self.socket_timeout_seconds)
        return observation

    @staticmethod
    def _verify_ready_observation(
        ready: StatusMessage,
        observation: ObservationMessage,
        *,
        allow_nonzero_step: bool,
    ) -> None:
        if observation.episode_id != ready.episode_id:
            raise ProtocolError("RACE_READY and observation episode IDs differ")
        if observation.episode_step != ready.episode_step:
            raise ProtocolError("RACE_READY and observation steps differ")
        if not allow_nonzero_step and observation.episode_step != 0:
            raise ProtocolError("first post-reset observation must have step zero")

    def ensure_pending(self) -> ObservationMessage:
        if self.pending is None:
            return self.accept_and_sync()
        return self.pending

    def action(
        self, steering: float, throttle: float, brake: float
    ) -> ObservationMessage | EnvironmentRecovery:
        current = self.ensure_pending()
        assert self.client is not None
        self.client.sendall(
            encode_action(
                current.episode_id,
                current.episode_step,
                steering,
                throttle,
                brake,
                self.protocol_version,
            )
        )
        self.pending = None
        message = recv_windows_message(self.client, self.protocol_version)
        if isinstance(message, StatusMessage):
            if self.protocol_version == PROTOCOL_V3 and message.status_type in (
                STATUS_ENV_PAUSED,
                STATUS_ENV_RECOVERING,
            ):
                return self._recover_environment(current, message)
            raise ProtocolError("ACTION must be followed by the next observation")
        if not isinstance(message, ObservationMessage):
            raise ProtocolError("ACTION must be followed by the next observation")
        if message.episode_id != current.episode_id:
            raise ProtocolError("episode ID changed without reset")
        if message.episode_step != current.episode_step + 1:
            raise ProtocolError(
                f"expected episode step {current.episode_step + 1}, "
                f"got {message.episode_step}"
            )
        self.pending = message
        return message

    def _recovery_timeout(
        self,
        previous: ObservationMessage,
        expected_episode_id: int,
        last_status: str,
        started_at: float,
    ) -> EnvironmentRecoveryTimeout:
        return EnvironmentRecoveryTimeout(
            previous.episode_id,
            expected_episode_id,
            last_status,
            time.monotonic() - started_at,
        )

    def _recv_recovery_message(
        self,
        previous: ObservationMessage,
        expected_episode_id: int,
        last_status: str,
        started_at: float,
    ):
        assert self.client is not None
        remaining = self.environment_recovery_timeout_seconds - (
            time.monotonic() - started_at
        )
        if remaining <= 0:
            raise self._recovery_timeout(
                previous, expected_episode_id, last_status, started_at
            )
        self.client.settimeout(remaining)
        try:
            return recv_windows_message(self.client, self.protocol_version)
        except socket.timeout as exc:
            raise self._recovery_timeout(
                previous, expected_episode_id, last_status, started_at
            ) from exc

    def _recover_environment(
        self, previous: ObservationMessage, first_status: StatusMessage
    ) -> EnvironmentRecovery:
        """Wait without sending commands until Windows supplies a new race frame."""
        assert self.client is not None
        self.state = ConnectionState.WINDOWS_RECOVERING
        started_at = time.monotonic()
        expected_episode_id = (previous.episode_id + 1) & 0xFFFFFFFF
        last_status = "ENV_PAUSED"
        try:
            if first_status.status_type == STATUS_ENV_PAUSED:
                if first_status.episode_id != previous.episode_id:
                    raise ProtocolError("ENV_PAUSED episode ID does not match active episode")
                LOGGER.info(
                    "Environment interruption: episode_id=%d step=%d",
                    first_status.episode_id,
                    first_status.episode_step,
                )
                LOGGER.info(
                    "Training paused: Trackmania requires manual UI intervention"
                )
                recovering = self._recv_recovery_message(
                    previous, expected_episode_id, last_status, started_at
                )
                if not isinstance(recovering, StatusMessage) or (
                    recovering.status_type != STATUS_ENV_RECOVERING
                ):
                    raise ProtocolError("ENV_PAUSED must be followed by ENV_RECOVERING")
            else:
                recovering = first_status
            last_status = "ENV_RECOVERING"
            if (
                recovering.episode_id != expected_episode_id
                or recovering.episode_step != 0
            ):
                raise ProtocolError("ENV_RECOVERING replacement episode must be E+1 step 0")
            LOGGER.info(
                "Environment recovering: episode_id=%d",
                recovering.episode_id,
            )

            ready = self._recv_recovery_message(
                previous, expected_episode_id, last_status, started_at
            )
            if not isinstance(ready, StatusMessage) or ready.status_type != STATUS_RACE_READY:
                raise ProtocolError("ENV_RECOVERING must be followed by RACE_READY")
            last_status = "RACE_READY"
            if ready.episode_id != expected_episode_id or ready.episode_step != 0:
                raise ProtocolError("recovery RACE_READY must be replacement episode step 0")
            observation = self._recv_recovery_message(
                previous, expected_episode_id, last_status, started_at
            )
            if not isinstance(observation, ObservationMessage):
                raise ProtocolError("recovery RACE_READY must be followed by observation")
            self._verify_ready_observation(ready, observation, allow_nonzero_step=False)
            self.pending = observation
            self.ready = ready
            return EnvironmentRecovery(
                observation,
                previous.episode_id,
                first_status.episode_step,
                time.monotonic() - started_at,
            )
        finally:
            self.state = ConnectionState.NORMAL
            self.client.settimeout(self.socket_timeout_seconds)

    def reset_episode(self) -> ObservationMessage:
        current = self.ensure_pending()
        assert self.client is not None
        if self.state is ConnectionState.WINDOWS_RECOVERING:
            raise ProtocolError("Mac must not RESET while Windows owns recovery")
        self.client.sendall(encode_reset(self.protocol_version))
        self.pending = None
        self.client.settimeout(self.reset_timeout_seconds)
        try:
            accepted = recv_windows_message(self.client, self.protocol_version)
            if not isinstance(accepted, StatusMessage) or (
                accepted.status_type != STATUS_RESET_ACCEPTED
            ):
                raise ProtocolError("RESET must be followed by RESET_ACCEPTED")
            expected_episode = (current.episode_id + 1) & 0xFFFFFFFF
            if accepted.episode_id != expected_episode or accepted.episode_step != 0:
                raise ProtocolError("invalid RESET_ACCEPTED episode metadata")
            ready = recv_windows_message(self.client, self.protocol_version)
            if not isinstance(ready, StatusMessage) or ready.status_type != STATUS_RACE_READY:
                raise ProtocolError("RESET_ACCEPTED must be followed by RACE_READY")
            if ready.episode_id != accepted.episode_id or ready.episode_step != 0:
                raise ProtocolError("RACE_READY does not match RESET_ACCEPTED")
            observation = recv_windows_message(self.client, self.protocol_version)
            if not isinstance(observation, ObservationMessage):
                raise ProtocolError("RACE_READY must be followed by an observation")
            self._verify_ready_observation(ready, observation, allow_nonzero_step=False)
            self.ready = ready
            self.pending = observation
            return observation
        finally:
            self.client.settimeout(self.socket_timeout_seconds)

    def decode_pending(self):
        return decode_frame(self.ensure_pending())

    def close(self) -> None:
        for sock in (self.client, self.listener):
            if sock is not None:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
        self.client = None
        self.listener = None
        self.pending = None
        self.state = ConnectionState.NORMAL
