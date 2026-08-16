"""Canonical protocol-v2 implementation shared by the Mac RL components."""

from __future__ import annotations

import math
import socket
import struct
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray


PROTOCOL_V1 = 1
PROTOCOL_V2 = 2
PROTOCOL_V3 = 3
FRAME_MAGIC = b"TMRL"
COMMAND_MAGIC = b"TMCM"
STATUS_MAGIC = b"TMST"

ENCODING_RAW = 0
ENCODING_JPEG = 1
COMMAND_ACTION = 1
COMMAND_RESET_EPISODE = 2
STATUS_RESET_ACCEPTED = 1
STATUS_RACE_READY = 2
STATUS_ENV_PAUSED = 3
STATUS_ENV_RECOVERING = 4
MAX_PAYLOAD_SIZE = 16 * 1024 * 1024

FRAME_HEADER_V1 = struct.Struct("!4sBBHQQHHBBI")
FRAME_HEADER_V2 = struct.Struct("!4sBBHQQIIHHBBI")
FRAME_PREFIX = struct.Struct("!4sBBH")
COMMAND_HEADER = struct.Struct("!4sBBH")
ACTION_COMMAND_PAYLOAD = struct.Struct("!II3f")
STATUS_STRUCT = struct.Struct("!4sBBHII")

FRAME_HEADER_V1_SIZE = 34
FRAME_HEADER_V2_SIZE = 42
COMMAND_HEADER_SIZE = 8
ACTION_COMMAND_SIZE = 28
RESET_COMMAND_SIZE = 8
STATUS_SIZE = 16

# Explicit assertions prevent a platform or edit from silently changing the wire.
assert FRAME_HEADER_V1.size == FRAME_HEADER_V1_SIZE
assert FRAME_HEADER_V2.size == FRAME_HEADER_V2_SIZE
assert COMMAND_HEADER.size == COMMAND_HEADER_SIZE
assert ACTION_COMMAND_PAYLOAD.size == 20
assert STATUS_STRUCT.size == STATUS_SIZE


class ProtocolError(ValueError):
    """A peer message violates protocol v2."""


class ConnectionClosed(ConnectionError):
    """The peer closed during an exact read."""


@dataclass(frozen=True, slots=True)
class ObservationMessage:
    frame_id: int
    capture_timestamp_ns: int
    episode_id: int
    episode_step: int
    width: int
    height: int
    channels: int
    encoding: int
    payload: bytes


@dataclass(frozen=True, slots=True)
class StatusMessage:
    status_type: int
    episode_id: int
    episode_step: int


WindowsMessage: TypeAlias = ObservationMessage | StatusMessage


def _validate_protocol_version(protocol_version: int) -> None:
    if protocol_version not in (PROTOCOL_V2, PROTOCOL_V3):
        raise ValueError("protocol_version must be 2 or 3")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    if size < 0:
        raise ValueError("size must be non-negative")
    data = bytearray(size)
    view = memoryview(data)
    received = 0
    while received < size:
        count = sock.recv_into(view[received:], size - received)
        if count == 0:
            raise ConnectionClosed(
                f"Windows disconnected after {received} of {size} bytes"
            )
        received += count
    return bytes(data)


def _validate_frame_fields(
    *,
    version: int,
    encoding: int,
    header_size: int,
    width: int,
    height: int,
    channels: int,
    reserved: int,
    payload_length: int,
) -> None:
    if version not in (PROTOCOL_V2, PROTOCOL_V3):
        raise ProtocolError(f"frame version must be 2 or 3, got {version}")
    if header_size != FRAME_HEADER_V2_SIZE:
        raise ProtocolError(f"frame header size must be 42, got {header_size}")
    if encoding not in (ENCODING_RAW, ENCODING_JPEG):
        raise ProtocolError(f"invalid encoding {encoding}")
    if not 1 <= width <= 0xFFFF or not 1 <= height <= 0xFFFF:
        raise ProtocolError(f"invalid dimensions {width}x{height}")
    if channels not in (1, 3):
        raise ProtocolError(f"invalid channel count {channels}")
    if reserved != 0:
        raise ProtocolError(f"reserved field must be zero, got {reserved}")
    if not 1 <= payload_length <= MAX_PAYLOAD_SIZE:
        raise ProtocolError(f"invalid payload length {payload_length}")
    if encoding == ENCODING_RAW:
        expected = width * height * channels
        if payload_length != expected:
            raise ProtocolError(
                f"RAW payload length {payload_length} does not match {expected}"
            )


def recv_windows_message(
    sock: socket.socket, protocol_version: int = PROTOCOL_V2
) -> WindowsMessage:
    """Receive one multiplexed message for the explicitly selected protocol."""
    _validate_protocol_version(protocol_version)
    magic = recv_exact(sock, 4)
    if magic == STATUS_MAGIC:
        packet = magic + recv_exact(sock, STATUS_SIZE - 4)
        _, version, status_type, size, episode_id, episode_step = (
            STATUS_STRUCT.unpack(packet)
        )
        if version != protocol_version:
            raise ProtocolError(
                f"status version must be {protocol_version}, got {version}"
            )
        if size != STATUS_SIZE:
            raise ProtocolError(f"status size must be 16, got {size}")
        allowed_statuses = (
            (STATUS_RESET_ACCEPTED, STATUS_RACE_READY)
            if protocol_version == PROTOCOL_V2
            else (
                STATUS_RESET_ACCEPTED,
                STATUS_RACE_READY,
                STATUS_ENV_PAUSED,
                STATUS_ENV_RECOVERING,
            )
        )
        if status_type not in allowed_statuses:
            raise ProtocolError(f"unknown status type {status_type}")
        return StatusMessage(status_type, episode_id, episode_step)

    if magic != FRAME_MAGIC:
        raise ProtocolError(f"unknown Windows message magic: {magic!r}")

    prefix = magic + recv_exact(sock, 4)
    _, version, encoding, header_size = FRAME_PREFIX.unpack(prefix)
    if header_size != FRAME_HEADER_V2_SIZE:
        raise ProtocolError(f"frame header size must be 42, got {header_size}")
    header = prefix + recv_exact(sock, header_size - FRAME_PREFIX.size)
    (
        _,
        version,
        encoding,
        header_size,
        frame_id,
        capture_timestamp_ns,
        episode_id,
        episode_step,
        width,
        height,
        channels,
        reserved,
        payload_length,
    ) = FRAME_HEADER_V2.unpack(header)
    _validate_frame_fields(
        version=version,
        encoding=encoding,
        header_size=header_size,
        width=width,
        height=height,
        channels=channels,
        reserved=reserved,
        payload_length=payload_length,
    )
    if version != protocol_version:
        raise ProtocolError(
            f"frame version must be {protocol_version}, got {version}"
        )
    payload = recv_exact(sock, payload_length)
    return ObservationMessage(
        frame_id,
        capture_timestamp_ns,
        episode_id,
        episode_step,
        width,
        height,
        channels,
        encoding,
        payload,
    )


def decode_frame(message: ObservationMessage) -> NDArray[np.uint8]:
    """Decode RAW without a pixel copy; decode JPEG only when OpenCV exists."""
    if message.encoding == ENCODING_RAW:
        flat = np.frombuffer(message.payload, dtype=np.uint8)
        shape = (
            (message.height, message.width)
            if message.channels == 1
            else (message.height, message.width, 3)
        )
        return flat.reshape(shape)
    try:
        import cv2
    except ImportError as exc:
        raise ProtocolError(
            "JPEG observation received but OpenCV is not installed"
        ) from exc
    encoded = np.frombuffer(message.payload, dtype=np.uint8)
    mode = cv2.IMREAD_GRAYSCALE if message.channels == 1 else cv2.IMREAD_COLOR
    frame = cv2.imdecode(encoded, mode)
    if frame is None:
        raise ProtocolError("OpenCV could not decode JPEG observation")
    if message.channels == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    expected = (
        (message.height, message.width)
        if message.channels == 1
        else (message.height, message.width, 3)
    )
    if frame.shape != expected:
        raise ProtocolError(
            f"decoded JPEG shape {frame.shape} does not match {expected}"
        )
    return frame


def encode_action(
    episode_id: int,
    episode_step: int,
    steering: float,
    throttle: float,
    brake: float,
    protocol_version: int = PROTOCOL_V2,
) -> bytes:
    _validate_protocol_version(protocol_version)
    values = (steering, throttle, brake)
    if not all(math.isfinite(value) for value in values):
        raise ProtocolError("action values must be finite")
    if not 0 <= episode_id <= 0xFFFFFFFF or not 0 <= episode_step <= 0xFFFFFFFF:
        raise ProtocolError("episode ID and step must fit uint32")
    steering = min(1.0, max(-1.0, steering))
    throttle = min(1.0, max(0.0, throttle))
    brake = min(1.0, max(0.0, brake))
    payload = ACTION_COMMAND_PAYLOAD.pack(
        episode_id, episode_step, steering, throttle, brake
    )
    return COMMAND_HEADER.pack(
        COMMAND_MAGIC, protocol_version, COMMAND_ACTION, len(payload)
    ) + payload


def encode_reset(protocol_version: int = PROTOCOL_V2) -> bytes:
    _validate_protocol_version(protocol_version)
    return COMMAND_HEADER.pack(
        COMMAND_MAGIC, protocol_version, COMMAND_RESET_EPISODE, 0
    )


def encode_status(
    status_type: int,
    episode_id: int,
    episode_step: int,
    protocol_version: int = PROTOCOL_V2,
) -> bytes:
    """Encode a Windows status for tests and the mock bridge."""
    _validate_protocol_version(protocol_version)
    allowed = (
        (STATUS_RESET_ACCEPTED, STATUS_RACE_READY)
        if protocol_version == PROTOCOL_V2
        else (
            STATUS_RESET_ACCEPTED,
            STATUS_RACE_READY,
            STATUS_ENV_PAUSED,
            STATUS_ENV_RECOVERING,
        )
    )
    if status_type not in allowed:
        raise ProtocolError(f"invalid status type {status_type}")
    return STATUS_STRUCT.pack(
        STATUS_MAGIC, protocol_version, status_type, STATUS_SIZE, episode_id, episode_step
    )


def encode_observation(
    message: ObservationMessage, protocol_version: int = PROTOCOL_V2
) -> bytes:
    """Encode a Windows observation for tests and the mock bridge."""
    _validate_protocol_version(protocol_version)
    payload_length = len(message.payload)
    _validate_frame_fields(
        version=protocol_version,
        encoding=message.encoding,
        header_size=FRAME_HEADER_V2_SIZE,
        width=message.width,
        height=message.height,
        channels=message.channels,
        reserved=0,
        payload_length=payload_length,
    )
    header = FRAME_HEADER_V2.pack(
        FRAME_MAGIC,
        protocol_version,
        message.encoding,
        FRAME_HEADER_V2_SIZE,
        message.frame_id,
        message.capture_timestamp_ns,
        message.episode_id,
        message.episode_step,
        message.width,
        message.height,
        message.channels,
        0,
        payload_length,
    )
    return header + message.payload


def recv_command(
    sock: socket.socket, protocol_version: int = PROTOCOL_V2
) -> tuple[int, bytes]:
    """Decode a Mac command header/payload for the mock bridge."""
    _validate_protocol_version(protocol_version)
    header = recv_exact(sock, COMMAND_HEADER_SIZE)
    magic, version, command_type, payload_length = COMMAND_HEADER.unpack(header)
    if magic != COMMAND_MAGIC or version != protocol_version:
        raise ProtocolError("invalid command magic or version")
    if command_type == COMMAND_ACTION and payload_length != 20:
        raise ProtocolError("ACTION payload must be 20 bytes")
    if command_type == COMMAND_RESET_EPISODE and payload_length != 0:
        raise ProtocolError("RESET payload must be empty")
    if command_type not in (COMMAND_ACTION, COMMAND_RESET_EPISODE):
        raise ProtocolError(f"unknown command type {command_type}")
    return command_type, recv_exact(sock, payload_length)
