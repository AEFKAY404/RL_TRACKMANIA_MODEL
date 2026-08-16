#!/usr/bin/env python3
"""Protocol-v2 framing tests."""

from __future__ import annotations

import socket
import threading
import time
import unittest

import numpy as np

from vision.protocol import (
    ACTION_COMMAND_PAYLOAD,
    ACTION_COMMAND_SIZE,
    COMMAND_ACTION,
    COMMAND_RESET_EPISODE,
    ENCODING_RAW,
    FRAME_HEADER_V2,
    FRAME_HEADER_V2_SIZE,
    STATUS_RACE_READY,
    ObservationMessage,
    ProtocolError,
    StatusMessage,
    decode_frame,
    encode_action,
    encode_observation,
    encode_reset,
    encode_status,
    recv_command,
    recv_windows_message,
)


class ProtocolV2Tests(unittest.TestCase):
    def fragmented_receive(self, packet: bytes):
        left, right = socket.socketpair()

        def send_fragments():
            for offset in range(0, len(packet), 3):
                left.sendall(packet[offset : offset + 3])

        thread = threading.Thread(target=send_fragments)
        thread.start()
        try:
            return recv_windows_message(right)
        finally:
            thread.join()
            left.close()
            right.close()

    def test_exact_sizes(self):
        self.assertEqual(FRAME_HEADER_V2.format, "!4sBBHQQIIHHBBI")
        self.assertEqual(FRAME_HEADER_V2_SIZE, 42)
        self.assertEqual(ACTION_COMMAND_SIZE, 28)
        self.assertEqual(len(encode_reset()), 8)

    def test_fragmented_observation_and_raw_decode(self):
        frame = np.arange(160 * 90, dtype=np.uint8).reshape(90, 160)
        source = ObservationMessage(
            2**40, time.perf_counter_ns(), 12, 34, 160, 90, 1, ENCODING_RAW, frame.tobytes()
        )
        received = self.fragmented_receive(encode_observation(source))
        self.assertIsInstance(received, ObservationMessage)
        self.assertEqual((received.episode_id, received.episode_step), (12, 34))
        self.assertTrue(np.array_equal(decode_frame(received), frame))

    def test_status(self):
        status = self.fragmented_receive(encode_status(STATUS_RACE_READY, 7, 9))
        self.assertEqual(status, StatusMessage(STATUS_RACE_READY, 7, 9))

    def test_action_and_reset_commands(self):
        for packet, expected_type in (
            (encode_action(7, 9, 0.25, 1.0, 0.0), COMMAND_ACTION),
            (encode_reset(), COMMAND_RESET_EPISODE),
        ):
            left, right = socket.socketpair()
            try:
                left.sendall(packet)
                command, payload = recv_command(right)
                self.assertEqual(command, expected_type)
                if command == COMMAND_ACTION:
                    self.assertEqual(ACTION_COMMAND_PAYLOAD.unpack(payload)[:2], (7, 9))
            finally:
                left.close()
                right.close()

    def test_unknown_magic_rejected(self):
        left, right = socket.socketpair()
        try:
            left.sendall(b"NOPE")
            with self.assertRaises(ProtocolError):
                recv_windows_message(right)
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
