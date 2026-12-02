# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Decode the pinned Depth Anything V2 Small tensor records as data under python3 -I."""

from array import array
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickletools
import sys
import zipfile


CHECKPOINT_SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"
ALLOWED_GLOBALS = {"collections OrderedDict", "torch FloatStorage", "torch._utils _rebuild_tensor_v2"}
DEFAULT_SHARD_BYTES = 32 * 1024 * 1024
CHECKPOINT_TENSORS = 239


def read_tensor_records(data):
    """Read only the limited protocol-2 grammar used by this dictionary."""
    stack = []
    memo = {}
    marker = object()

    def marked_values():
        marker_index = len(stack) - 1
        while stack[marker_index] is not marker:
            marker_index -= 1
        values = stack[marker_index + 1:]
        del stack[marker_index:]
        return values

    for opcode, argument, position in pickletools.genops(data):
        instruction = opcode.name
        if instruction == "PROTO" and argument == 2:
            continue
        if instruction == "GLOBAL" and argument in ALLOWED_GLOBALS:
            stack.append(argument)
        elif instruction == "MARK":
            stack.append(marker)
        elif instruction in {"BINUNICODE", "BININT", "BININT1", "BININT2"}:
            stack.append(argument)
        elif instruction == "EMPTY_TUPLE":
            stack.append(())
        elif instruction == "EMPTY_DICT":
            stack.append({})
        elif instruction == "NEWFALSE":
            stack.append(False)
        elif instruction == "TUPLE":
            stack.append(tuple(marked_values()))
        elif instruction in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            size = int(instruction[-1])
            values = stack[-size:]
            del stack[-size:]
            stack.append(tuple(values))
        elif instruction in {"BINPUT", "LONG_BINPUT"}:
            memo[argument] = stack[-1]
        elif instruction in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif instruction == "SETITEMS":
            items = marked_values()
            for name, tensor in zip(items[::2], items[1::2], strict=True):
                if not isinstance(name, str) or name in stack[-1]:
                    raise ValueError(f"Invalid or duplicate tensor name at {position}")
                stack[-1][name] = tensor
        elif instruction == "BINPERSID":
            kind, storage_type, key, location, size = stack.pop()
            if (kind, storage_type, location) != ("storage", "torch FloatStorage", "cpu"):
                raise ValueError(f"Unsupported storage type or device at {position}")
            if not key.isascii() or not key.isdecimal() or size < 1:
                raise ValueError(f"Invalid storage key or extent at {position}")
            stack.append((key, size))
        elif instruction == "REDUCE":
            arguments = stack.pop()
            factory = stack.pop()
            if factory == "collections OrderedDict" and arguments == ():
                stack.append({})
            elif factory == "torch._utils _rebuild_tensor_v2":
                storage, offset, shape, strides, requires_grad, hooks = arguments
                if requires_grad is not False or hooks != {}:
                    raise ValueError(f"Unexpected tensor metadata at {position}")
                stack.append((storage, offset, shape, strides))
            else:
                raise ValueError(f"Unsupported factory at {position}")
        elif instruction == "STOP" and len(stack) == 1 and isinstance(stack[0], dict):
            return stack[0]
        else:
            raise ValueError(f"Unsupported pickle opcode {instruction} at {position}")
    raise ValueError("Incomplete tensor dictionary")


def tensor_bytes(archive, prefix, name, record):
    (key, storage_length), offset, shape, strides = record
    if len(shape) != len(strides) or not shape or min(shape) < 1 or min(strides) < 0 or offset < 0:
        raise ValueError(f"Invalid shape, offset or strides for {name}")
    last = offset + sum((axis - 1) * stride for axis, stride in zip(shape, strides, strict=True))
    if last >= storage_length:
        raise ValueError(f"Storage extent exceeded by {name}")
    member = archive.getinfo(prefix + "data/" + key)
    if member.file_size != 4 * storage_length:
        raise ValueError(f"Unexpected storage length for {name}")
    raw = archive.read(member)
    count = math.prod(shape)
    if strides == tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape))):
        packed = raw[4 * offset:4 * (offset + count)]
    else:
        packed = bytearray()
        for coordinate in itertools.product(*(range(axis) for axis in shape)):
            index = offset + sum(value * stride for value, stride in zip(coordinate, strides, strict=True))
            packed.extend(raw[4 * index:4 * (index + 1)])
    if name == "pretrained.patch_embed.proj.weight" or (name.startswith("pretrained.") and len(shape) == 2 and name.endswith(".weight")):
        # Dense matrices are uploaded as [input, output]. Patch input columns are C,Y,X.
        output_width = shape[0]
        input_width = count // output_width
        original = array("f")
        original.frombytes(packed)
        if sys.byteorder != "little":
            original.byteswap()
        transpose = array("f", [0.0]) * count
        for column in range(output_width):
            transpose[column::output_width] = original[column * input_width:(column + 1) * input_width]
        if sys.byteorder != "little":
            transpose.byteswap()
        return (input_width, output_width), transpose.tobytes()
    return shape, packed


def extract(checkpoint, destination, shard_bytes):
    if shard_bytes < 4:
        raise ValueError("Maximum shard bytes must be at least four")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint SHA-256 must match Depth Anything V2 Small")
    destination.mkdir(parents=True, exist_ok=True)
    lengths = []
    layout = {}
    parameter_count = 0

    def flush(buffer):
        name = f"depth-anything-small-{len(lengths)}.f32"
        (destination / name).write_bytes(buffer)
        lengths.append(len(buffer) // 4)

    with zipfile.ZipFile(checkpoint) as archive:
        prefix = "depth_anything_v2_vits/"
        byte_order = prefix + "byteorder"
        if byte_order in archive.namelist() and archive.read(byte_order) != b"little":
            raise ValueError("Checkpoint must store little-endian floats")
        state = read_tensor_records(archive.read(prefix + "data.pkl"))
        if len(state) != CHECKPOINT_TENSORS:
            raise ValueError("Unexpected Small tensor count")
        buffer = bytearray()
        for name in sorted(state):
            base, _, suffix = name.rpartition(".")
            if suffix == "bias" and base + ".weight" in state:
                continue
            shape, payload = tensor_bytes(archive, prefix, name, state[name])
            parameter_count += math.prod(shape)
            group = [(name, shape, payload)]
            if suffix == "weight":
                bias_name = base + ".bias"
                if bias_name in state:
                    bias_shape, bias = tensor_bytes(archive, prefix, bias_name, state[bias_name])
                    parameter_count += math.prod(bias_shape)
                    group.append((bias_name, bias_shape, bias))
                elif base.rsplit(".", 1)[-1] in {"layer1_rn", "layer2_rn", "layer3_rn", "layer4_rn"}:
                    group.append((bias_name, (shape[0],), bytes(4 * shape[0])))
            group_bytes = sum(len(values) for _, _, values in group)
            if group_bytes > shard_bytes:
                raise ValueError(f"{name} group needs {group_bytes} bytes, above shard maximum {shard_bytes}")
            padding = -len(buffer) % 256
            if len(buffer) + padding + group_bytes > shard_bytes:
                flush(buffer)
                buffer = bytearray()
                padding = 0
            buffer.extend(bytes(padding))
            for key, dimensions, values in group:
                layout[key] = {"buffer": len(lengths), "offset": len(buffer) // 4, "shape": dimensions}
                buffer.extend(values)
        flush(buffer)
    metadata = {
        "maximumBufferBytes": shard_bytes,
        "parameterCount": parameter_count,
        "bufferLengths": lengths,
        "tensors": layout,
    }
    (destination / "depth-anything-small-layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{parameter_count:,} checkpoint floats, shards of {[4 * count for count in lengths]} bytes")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: python3 -I extract-depth-anything-small.py CHECKPOINT OUTPUT_DIR [MAX_SHARD_BYTES]")
    extract(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_SHARD_BYTES)
