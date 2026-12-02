# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Convert the pinned MoGe-2 ViT-S normal ZIP into aligned float32 shards."""

from array import array
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickletools
import sys
import tempfile
from zipfile import ZipFile

CHECKPOINT_SHA256 = "79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc"
DEFAULT_SHARD_BYTES = 16 * 1024 * 1024
GLOBAL_NAMES = {"collections OrderedDict", "torch FloatStorage", "torch._utils _rebuild_tensor_v2"}


@dataclass(frozen=True)
class Tensor:
    key: str
    storage_count: int
    offset: int
    shape: tuple
    strides: tuple


def decode_metadata(payload):
    """Interpret a closed grammar. Global, Reduce and Build never invoke any callable."""
    stack, memo = [], {}
    marker = object()

    def pop_marked():
        index = len(stack) - 1
        while stack[index] is not marker:
            index -= 1
        values = stack[index + 1:]
        del stack[index:]
        return values

    def set_entries(target, entries):
        for key, value in zip(entries[::2], entries[1::2], strict=True):
            if not isinstance(key, str) or key in target:
                raise ValueError(f"Invalid or duplicate dictionary key {key!r}")
            target[key] = value

    for opcode, value, position in pickletools.genops(payload):
        name = opcode.name
        if name == "PROTO" and position == 0 and value == 2:
            continue
        if name in {"BINUNICODE", "BININT", "BININT1", "BININT2"} or (
            name == "GLOBAL" and value in GLOBAL_NAMES
        ):
            stack.append(value)
        elif name == "MARK":
            stack.append(marker)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "NONE":
            stack.append(None)
        elif name == "TUPLE":
            stack.append(tuple(pop_marked()))
        elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            count = int(name[-1])
            values = stack[-count:]
            del stack[-count:]
            stack.append(tuple(values))
        elif name in {"BINPUT", "LONG_BINPUT"}:
            memo[value] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[value])
        elif name == "SETITEM":
            entries = stack[-2:]
            del stack[-2:]
            set_entries(stack[-1], entries)
        elif name == "SETITEMS":
            entries = pop_marked()
            set_entries(stack[-1], entries)
        elif name == "APPENDS":
            entries = pop_marked()
            stack[-1].extend(entries)
        elif name == "BINPERSID":
            kind, dtype, key, location, count = stack.pop()
            if (kind, dtype) != ("storage", "torch FloatStorage") or location not in {"cpu", "cuda:0"}:
                raise ValueError(f"Unsupported storage at {position}")
            if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or count < 1:
                raise ValueError(f"Invalid storage key or size at {position}")
            stack.append((key, count))
        elif name == "REDUCE":
            arguments, factory = stack.pop(), stack.pop()
            if factory == "collections OrderedDict" and arguments == ():
                stack.append({})
            elif factory == "torch._utils _rebuild_tensor_v2":
                (key, count), offset, shape, strides, gradient, hooks = arguments
                if gradient is not False or hooks != {}:
                    raise ValueError(f"Unsupported tensor state at {position}")
                stack.append(Tensor(key, count, offset, shape, strides))
            else:
                raise ValueError(f"Unsupported tensor factory at {position}")
        elif name == "BUILD":
            state = stack.pop()
            if not isinstance(stack[-1], dict) or not isinstance(state, dict) or set(state) != {"_metadata"}:
                raise ValueError(f"Unsupported state at {position}")
        elif name == "STOP" and len(stack) == 1 and isinstance(stack[0], dict):
            return stack[0]
        else:
            raise ValueError(f"Unsupported metadata opcode {name} at {position}")
    raise ValueError("Missing checkpoint dictionary")


def get_tensor_payload(archive, record):
    shape, strides = record.shape, record.strides
    if len(shape) != len(strides) or any(axis < 1 for axis in shape) or any(s < 0 for s in strides):
        raise ValueError(f"Invalid shape or strides in storage {record.key}")
    last = record.offset + sum((axis - 1) * stride for axis, stride in zip(shape, strides, strict=True))
    if record.offset < 0 or last >= record.storage_count:
        raise ValueError(f"Invalid tensor offset in storage {record.key}")
    member = archive.getinfo(f"archive/data/{record.key}")
    if member.file_size != 4 * record.storage_count:
        raise ValueError(f"Invalid byte length for storage {record.key}")
    raw = archive.read(member)
    packed_strides = tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape)))
    if strides == packed_strides:
        return raw[4 * record.offset:4 * (record.offset + math.prod(shape))]
    result = bytearray()
    for coordinate in itertools.product(*(range(axis) for axis in shape)):
        index = record.offset + sum(value * stride for value, stride in zip(coordinate, strides, strict=True))
        result.extend(raw[4 * index:4 * (index + 1)])
    return result


@contextmanager
def open_checkpoint(checkpoint):
    with checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint SHA-256 must match the pinned MoGe-2 ViT-S normal model")
        source.seek(0)
        with ZipFile(source) as archive:
            yield archive


def get_checkpoint_metadata(archive):
    if archive.read("archive/byteorder") != b"little":
        raise ValueError("Checkpoint storages must be little endian")
    payload = decode_metadata(archive.read("archive/data.pkl"))
    state, config = payload["model"], payload["model_config"]
    if len(state) != 337 or any(not isinstance(value, Tensor) for value in state.values()):
        raise ValueError("Checkpoint must contain 337 tensor records")
    return state, config


def matrix_payload(name, shape, payload):
    # GPUMatMul consumes [input, output]. The patch input order is channel, row, column.
    dense = name.startswith(("encoder.backbone.blocks.", "scale_head.")) and len(shape) == 2
    dense |= name == "encoder.backbone.patch_embed.proj.weight"
    dense |= name.startswith("encoder.output_projections.") and name.endswith(".weight")
    if not dense:
        return shape, payload
    columns = shape[0]
    inner = math.prod(shape[1:])
    source = array("f")
    source.frombytes(payload)
    if sys.byteorder != "little":
        source.byteswap()
    destination = array("f", [0.0]) * (inner * columns)
    for column in range(columns):
        destination[column::columns] = source[column * inner:(column + 1) * inner]
    if sys.byteorder != "little":
        destination.byteswap()
    return (inner, columns), destination.tobytes()


LAYOUT_FILENAME = "moge-2-vits-normal-layout.json"


def stage_shards(archive, state, generation, shard_bytes):
    layout = {"bufferLengths": [], "tensors": {}, "shardFiles": [], "sha256": []}
    shard = bytearray()

    def flush():
        index = len(layout["shardFiles"])
        filename = f"moge-2-vits-normal-{index}.f32"
        (generation / filename).write_bytes(shard)
        layout["shardFiles"].append(f"{generation.name}/{filename}")
        layout["bufferLengths"].append(len(shard) // 4)
        layout["sha256"].append(hashlib.sha256(shard).hexdigest())
        shard.clear()

    for name, record in sorted(state.items()):
        shape, payload = matrix_payload(name, record.shape, get_tensor_payload(archive, record))
        padding = -len(shard) % 256
        if len(shard) + padding + len(payload) > shard_bytes:
            flush()
            padding = 0
        shard.extend(bytes(padding))
        layout["tensors"][name] = {
            "buffer": len(layout["shardFiles"]), "offset": len(shard) // 4, "shape": shape
        }
        shard.extend(payload)
    flush()
    return layout


def extract(checkpoint, destination, shard_bytes):
    if shard_bytes < 256:
        raise ValueError("Maximum shard bytes must be at least 256")
    with open_checkpoint(checkpoint) as archive:
        state, config = get_checkpoint_metadata(archive)
        for name, record in state.items():
            required_bytes = math.prod(record.shape) * 4
            if required_bytes > shard_bytes:
                raise ValueError(f"{name} requires {required_bytes} bytes, above shard maximum {shard_bytes}")

        destination.mkdir(parents=True, exist_ok=True)
        # The generation is unreferenced until the layout is renamed on the same filesystem.
        # Retain every published generation so readers holding a previous layout can finish.
        generation = Path(tempfile.mkdtemp(prefix="moge-weights-", dir=destination))
        try:
            metadata = stage_shards(archive, state, generation, shard_bytes)
            metadata.update({
                "modelConfig": config, "checkpointSha256": CHECKPOINT_SHA256,
                "parameterCount": sum(math.prod(record.shape) for record in state.values()),
            })
            staged_layout = generation / LAYOUT_FILENAME
            staged_layout.write_text(json.dumps(metadata, indent=2) + "\n")
            staged_layout.replace(destination / LAYOUT_FILENAME)
        except Exception:
            for path in generation.iterdir():
                path.unlink()
            generation.rmdir()
            raise
    print(f'{metadata["parameterCount"]:,} checkpoint floats in {len(metadata["sha256"])} shards')


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: python3 -I extract-moge-weights.py CHECKPOINT OUTPUT_DIR [MAX_SHARD_BYTES]")
    extract(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_SHARD_BYTES)
