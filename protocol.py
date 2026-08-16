"""Binary wire protocol shared by the Trackmania client and RL server."""

from __future__ import annotations

import socket
import struct
from collections.abc import Sequence


# "!" selects network byte order (big-endian) with standard field sizes.
OBSERVATION_VALUE_COUNT = 16
ACTION_VALUE_COUNT = 3

OBSERVATION_STRUCT = struct.Struct(f"!{OBSERVATION_VALUE_COUNT}f")
ACTION_STRUCT = struct.Struct(f"!{ACTION_VALUE_COUNT}f")

OBSERVATION_PACKET_SIZE = OBSERVATION_STRUCT.size
ACTION_PACKET_SIZE = ACTION_STRUCT.size


class ConnectionClosed(ConnectionError):
    """Raised when the peer disconnects before a complete packet arrives."""


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exactly *size* bytes or raise ConnectionClosed.

    TCP is a byte stream: a single recv() can return fewer bytes than requested.
    Socket timeouts are intentionally allowed to propagate to the caller.
    """
    if size < 0:
        raise ValueError("size must be non-negative")

    data = bytearray(size)
    view = memoryview(data)
    received = 0

    while received < size:
        chunk_size = sock.recv_into(view[received:], size - received)
        if chunk_size == 0:
            raise ConnectionClosed(
                f"peer disconnected after {received} of {size} bytes"
            )
        received += chunk_size

    return bytes(data)


def pack_observation(values: Sequence[float]) -> bytes:
    """Encode 16 observation values as network-order float32 values."""
    if len(values) != OBSERVATION_VALUE_COUNT:
        raise ValueError(
            f"observation must contain {OBSERVATION_VALUE_COUNT} values, "
            f"got {len(values)}"
        )
    return OBSERVATION_STRUCT.pack(*values)


def unpack_observation(packet: bytes) -> tuple[float, ...]:
    """Decode one complete observation packet."""
    if len(packet) != OBSERVATION_PACKET_SIZE:
        raise ValueError(
            f"observation packet must be {OBSERVATION_PACKET_SIZE} bytes, "
            f"got {len(packet)}"
        )
    return OBSERVATION_STRUCT.unpack(packet)


def recv_observation(sock: socket.socket) -> tuple[float, ...]:
    """Receive and decode one observation packet."""
    return unpack_observation(recv_exact(sock, OBSERVATION_PACKET_SIZE))


def pack_action(steering: float, throttle: float, brake: float) -> bytes:
    """Encode one action as three network-order float32 values."""
    return ACTION_STRUCT.pack(steering, throttle, brake)


def unpack_action(packet: bytes) -> tuple[float, float, float]:
    """Decode one complete action packet."""
    if len(packet) != ACTION_PACKET_SIZE:
        raise ValueError(
            f"action packet must be {ACTION_PACKET_SIZE} bytes, got {len(packet)}"
        )
    return ACTION_STRUCT.unpack(packet)


def send_action(
    sock: socket.socket, steering: float, throttle: float, brake: float
) -> None:
    """Encode and send one complete action packet."""
    sock.sendall(pack_action(steering, throttle, brake))
