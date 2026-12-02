# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Isolated stdlib tests for the checkpoint publication transaction."""

from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "moge_converter_for_test", Path(__file__).with_name("extract-moge-weights.py")
)
CONVERTER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CONVERTER
sys.dont_write_bytecode = True
SPEC.loader.exec_module(CONVERTER)


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=os.environ.get("MOGE_TEST_TEMP_DIR"))
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name)
        # The first two tensors would flush a shard before the last tensor is encountered.
        self.state = {
            "first": CONVERTER.Tensor("0", 48, 0, (48,), (1,)),
            "second": CONVERTER.Tensor("1", 40, 0, (40,), (1,)),
            "third": CONVERTER.Tensor("2", 96, 0, (96,), (1,)),
        }
        self.payload = {record.key: bytes([index + 1]) * (4 * record.storage_count)
                        for index, record in enumerate(self.state.values())}

    def extract(self, capacity, error_key=None):
        def read(_archive, record):
            if record.key == error_key:
                active = json.loads((self.destination / CONVERTER.LAYOUT_FILENAME).read_bytes())
                published = {self.destination / name for name in active["shardFiles"]}
                staged = set(self.destination.glob("moge-weights-*/*.f32")) - published
                self.assertEqual(len(staged), 1)
                raise OSError("simulated read failure after flushing a shard")
            return self.payload[record.key]

        with (
            patch.object(CONVERTER, "open_checkpoint", return_value=nullcontext()),
            patch.object(CONVERTER, "get_checkpoint_metadata", return_value=(self.state, {})),
            patch.object(CONVERTER, "get_tensor_payload", side_effect=read) as reader,
        ):
            self.reader = reader
            CONVERTER.extract(Path("synthetic.pt"), self.destination, capacity)

    def snapshot(self):
        layout = (self.destination / CONVERTER.LAYOUT_FILENAME).read_bytes()
        contents = json.loads(layout)
        digests = []
        for name in contents["shardFiles"]:
            digests.append(hashlib.sha256((self.destination / name).read_bytes()).hexdigest())
        self.assertEqual(digests, contents["sha256"])
        return layout, digests

    def test_oversized_late_tensor_preserves_previous_installation(self):
        self.extract(512)
        previous = self.snapshot()
        files = list(self.destination.iterdir())
        with self.assertRaisesRegex(ValueError, "third requires 384 bytes"):
            self.extract(256)
        self.reader.assert_not_called()
        self.assertEqual(self.snapshot(), previous)
        self.assertCountEqual(self.destination.iterdir(), files)

    def test_staged_read_failure_preserves_layout_and_completed_shards(self):
        self.extract(512)
        previous = self.snapshot()
        files = list(self.destination.iterdir())
        with self.assertRaisesRegex(OSError, "simulated read failure"):
            self.extract(400, error_key="2")
        self.assertEqual(self.snapshot(), previous)
        self.assertCountEqual(self.destination.iterdir(), files)

    def test_success_leaves_preceding_generation_readable(self):
        self.extract(512)
        previous, digests = self.snapshot()
        self.extract(400)
        current, _ = self.snapshot()
        self.assertNotEqual(current, previous)
        for path, digest in zip(json.loads(previous)["shardFiles"], digests, strict=True):
            self.assertEqual(hashlib.sha256((self.destination / path).read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
