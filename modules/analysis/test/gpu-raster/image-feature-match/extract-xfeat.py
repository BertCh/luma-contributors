# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Extract the pinned XFeat checkpoint with python3 -I; pickle opcodes are inert metadata."""

import hashlib
import itertools
import json
import math
from pathlib import Path
import pickletools
import struct
import sys
import zipfile

CHECKPOINT_SHA256 = "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"
STORAGE_DTYPES = {"torch FloatStorage": "float32", "torch LongStorage": "int64"}
STAGES = [
    ("skip1", 1, 1, True),
    ("block1", 0, 4, False),
    ("block2", 0, 2, False),
    ("block3", 0, 3, False),
    ("block4", 0, 3, False),
    ("block5", 0, 4, False),
    ("block_fusion", 0, 3, True),
    ("heatmap_head", 0, 3, True),
    ("keypoint_head", 0, 4, True),
]


def parse_state(data):
    stack = []
    memo = {}
    marks = []
    for opcode, argument, position in pickletools.genops(data):
        instruction = opcode.name
        if instruction == "PROTO" and position == 0 and argument == 2:
            continue
        if instruction == "MARK":
            marks.append(len(stack))
        elif instruction in {"BINUNICODE", "BININT", "BININT1", "BININT2"}:
            stack.append(argument)
        elif instruction == "GLOBAL":
            if argument not in {*STORAGE_DTYPES, "collections OrderedDict", "torch._utils _rebuild_tensor_v2"}:
                raise ValueError(f"Unexpected metadata tag at {position}")
            stack.append(argument)
        elif instruction in {"BINPUT", "LONG_BINPUT"}:
            memo[argument] = stack[-1]
        elif instruction in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif instruction == "EMPTY_DICT":
            stack.append({})
        elif instruction == "EMPTY_TUPLE":
            stack.append(())
        elif instruction == "NEWFALSE":
            stack.append(False)
        elif instruction in {"TUPLE1", "TUPLE2", "TUPLE"}:
            start = marks.pop() if instruction == "TUPLE" else len(stack) - int(instruction[-1])
            items = tuple(stack[start:])
            del stack[start:]
            stack.append(items)
        elif instruction in {"SETITEM", "SETITEMS"}:
            start = marks.pop() if instruction == "SETITEMS" else len(stack) - 2
            stack[start - 1].update(zip(stack[start::2], stack[start + 1::2], strict=True))
            del stack[start:]
        elif instruction == "BINPERSID":
            kind, storage, key, location, size = stack.pop()
            if (kind, location) != ("storage", "cpu") or storage not in STORAGE_DTYPES:
                raise ValueError(f"Unexpected storage at {position}")
            if not key.isascii() or not key.isdecimal() or size < 1:
                raise ValueError(f"Invalid storage extent at {position}")
            stack.append((key, STORAGE_DTYPES[storage], size))
        elif instruction == "REDUCE":
            arguments = stack.pop()
            tag = stack.pop()
            if tag == "collections OrderedDict" and arguments == ():
                stack.append({})
            elif tag == "torch._utils _rebuild_tensor_v2":
                (key, dtype, size), offset, shape, strides, gradient, hooks = arguments
                if gradient is not False or hooks != {}:
                    raise ValueError(f"Unexpected tensor tags at {position}")
                stack.append(dict(storageKey=key, dtype=dtype, storageLength=size,
                                  storageOffset=offset, shape=shape, strides=strides))
            else:
                raise ValueError(f"Unsupported metadata reduction at {position}")
        elif instruction == "BUILD":
            metadata = stack.pop()
            if not isinstance(metadata, dict) or set(metadata) != {"_metadata"}:
                raise ValueError(f"Unexpected state metadata at {position}")
        elif instruction == "STOP" and not marks and len(stack) == 1 and isinstance(stack[0], dict):
            return stack[0]
        else:
            raise ValueError(f"Unsupported opcode {instruction} at {position}")
    raise ValueError("Missing state dictionary")


def read_tensors(archive):
    if "archive/byteorder" in archive.namelist() and archive.read("archive/byteorder") != b"little":
        raise ValueError("Expected little-endian PyTorch storages")
    state = parse_state(archive.read("archive/data.pkl"))
    if len(state) != 122:
        raise ValueError("Expected 122 checkpoint tensors")
    flattened = bytearray()
    tensors = {}
    for name, tensor in state.items():
        shape, strides, offset = (tensor[key] for key in ("shape", "strides", "storageOffset"))
        if offset < 0 or any(count < 1 for count in shape) or any(stride < 0 for stride in strides):
            raise ValueError(f"Invalid shape, offset or strides for {name}")
        last = offset + sum((count - 1) * stride for count, stride in zip(shape, strides, strict=True))
        size = tensor["storageLength"]
        raw = archive.read("archive/data/" + tensor["storageKey"])
        word_size = 4 if tensor["dtype"] == "float32" else 8
        if last >= size or len(raw) != word_size * size:
            raise ValueError(f"Short storage for {name}")
        if tensor["dtype"] == "int64":
            continue
        tensor["flatOffset"] = len(flattened) // 4
        packed = tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape)))
        if packed == strides:
            flattened.extend(raw[4 * offset:4 * (offset + math.prod(shape))])
        else:
            for coordinate in itertools.product(*(range(count) for count in shape)):
                row = offset + sum(index * stride for index, stride in zip(coordinate, strides))
                flattened.extend(raw[4 * row:4 * row + 4])
        tensors[name] = struct.unpack_from(f"<{math.prod(shape)}f", flattened, tensor["flatOffset"] * 4)
    return state, tensors, flattened


def fold(tensors, state, folder):
    layers = {}
    lengths = []
    hashes = []
    for shard, (stage, start, count, last_plain) in enumerate(STAGES):
        result = bytearray()
        for index in range(start, start + count):
            name = f"{stage}.{index}"
            plain = last_plain and index == start + count - 1
            weight_name = name + (".weight" if plain else ".layer.0.weight")
            shape = state[weight_name]["shape"]
            weight = tensors[weight_name]
            if plain:
                bias = tensors[name + ".bias"]
            else:
                moments = name + ".layer.1"
                mean = tensors[moments + ".running_mean"]
                variance = tensors[moments + ".running_var"]
                inverse = [1 / math.sqrt(value + 1e-5) for value in variance]
                stride = math.prod(shape[1:])
                weight = [coefficient * inverse[index // stride] for index, coefficient in enumerate(weight)]
                bias = [-average * scale for average, scale in zip(mean, inverse, strict=True)]
            layers[name] = dict(shard=shard, offset=len(result) // 4, shape=shape)
            result.extend(struct.pack(f"<{len(weight)}f", *weight))
            result.extend(struct.pack(f"<{len(bias)}f", *bias))
        lengths.append(len(result) // 4)
        hashes.append(hashlib.sha256(result).hexdigest())
        (folder / f"weights-{shard}.f32").write_bytes(result)
    (folder / "layout.json").write_text(json.dumps(dict(shardLengths=lengths, layers=layers), indent=2) + "\n")
    (folder / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"{sum(lengths):,} folded sparse-inference float32 values across {len(lengths)} shards")


def main(checkpoint, folder):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the pinned XFeat checkpoint")
    with zipfile.ZipFile(checkpoint) as archive:
        state, tensors, flattened = read_tensors(archive)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "checkpoint-flat.f32").write_bytes(flattened)
    (folder / "checkpoint-tensors.json").write_text(json.dumps(state, indent=2) + "\n")
    fold(tensors, state, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
