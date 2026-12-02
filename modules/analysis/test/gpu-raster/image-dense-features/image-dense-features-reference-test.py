# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Isolated regression tests for the two-segment checkpoint publication."""

import hashlib
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


PUBLISH = runpy.run_path(str(Path(__file__).with_name("image-dense-features-reference.py")))[
    "checkpoint_fixture"
]
POINTER_NAME = "dino-depth-small-current.json"


class CheckpointPublicationTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name)
        self.pointer = self.destination / POINTER_NAME
        # Two one-tensor blocks are enough to exercise both segments and their block remapping.
        self.packed = {
            "blocks.0.weight": ((1,), b"\x00\x00\x80\x3f"),
            "blocks.1.weight": ((1,), b"\x00\x00\x00\x40"),
        }
        patches = np.array([1.0])
        configuration = {
            "CHECKPOINT": {"blockCount": 2},
            "CHECKPOINT_SPLIT": 1,
            "read_checkpoint": lambda _: ({}, self.packed),
            "tensor_shapes": lambda model: [
                (f"blocks.{index}.weight", (1,)) for index in range(model["blockCount"])
            ],
            "forward": lambda *_: ({"block-0": patches}, patches, None),
        }
        checkpoint_patch = patch.dict(PUBLISH.__globals__, configuration)
        checkpoint_patch.start()
        self.addCleanup(checkpoint_patch.stop)

    def publish(self):
        return PUBLISH(Path("synthetic.pth"), self.destination)

    def generation(self):
        return self.destination / json.loads(self.pointer.read_bytes())["generation"]

    def assert_readable(self, generation, expected):
        fixture = json.loads((generation / "checkpoint-expected.json").read_bytes())
        self.assertEqual(fixture, expected)
        for segment in fixture["segments"]:
            stem = segment["stem"]
            layout = json.loads((generation / f"{stem}-layout.json").read_bytes())
            self.assertEqual(layout["bufferLengths"], segment["bufferLengths"])
            for index, (length, digest) in enumerate(
                zip(segment["bufferLengths"], segment["sha256"], strict=True)
            ):
                shard = (generation / f"{stem}-{index}.f32").read_bytes()
                self.assertEqual(len(shard), length * 4)
                self.assertEqual(hashlib.sha256(shard).hexdigest(), digest)

    def test_interrupted_trailing_shard_keeps_previous_generation(self):
        previous = self.publish()
        previous_generation = self.generation()
        pointer = self.pointer.read_bytes()
        write_bytes = Path.write_bytes

        def write_partial(path, contents):
            if path.name == "dino-depth-small-tail-0.f32":
                write_bytes(path, contents[:2])
                self.assertTrue((path.parent / "dino-depth-small-layout.json").is_file())
                self.assertEqual(self.pointer.read_bytes(), pointer)
                raise KeyboardInterrupt("interrupted after a partial shard write")
            return write_bytes(path, contents)

        with patch.object(Path, "write_bytes", write_partial):
            with self.assertRaisesRegex(KeyboardInterrupt, "partial shard"):
                self.publish()
        self.assertEqual(self.pointer.read_bytes(), pointer)
        self.assert_readable(previous_generation, previous)

    def test_verifies_bytes_before_publish_and_keeps_previous_readers_working(self):
        previous = self.publish()
        previous_generation = self.generation()
        pointer = self.pointer.read_bytes()
        write_bytes = Path.write_bytes

        def write_corrupt(path, contents):
            if path.name == "dino-depth-small-tail-0.f32":
                return write_bytes(path, b"\xff" * len(contents))
            return write_bytes(path, contents)

        with patch.object(Path, "write_bytes", write_corrupt):
            with self.assertRaisesRegex(OSError, "shard failed verification"):
                self.publish()
        self.assertEqual(self.pointer.read_bytes(), pointer)
        self.packed["blocks.1.weight"] = ((1,), b"\x00\x00\x80\x40")
        current = self.publish()
        self.assertNotEqual(current, previous)
        self.assertNotEqual(self.generation(), previous_generation)
        self.assert_readable(self.generation(), current)
        self.assert_readable(previous_generation, previous)


if __name__ == "__main__":
    unittest.main()
