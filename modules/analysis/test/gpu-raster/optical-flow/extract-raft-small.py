# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Extract the pinned torchvision RAFT Small checkpoint as data, without unpickling."""

import hashlib
import itertools
import json
import math
from pathlib import Path
import pickletools
import struct
import sys
import zipfile


CHECKPOINT_SHA256 = "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"
GLOBALS = {
    "collections OrderedDict",
    "torch FloatStorage",
    "torch._utils _rebuild_tensor_v2",
}
TENSOR_COUNT = 106
ELEMENT_COUNT = 990162


def read_state(data):
    """Interpret the pinned protocol-2 state dictionary using inert Python data."""
    stack = []
    memo = {}
    marker = object()

    def read_mark():
        elements = []
        while stack[-1] is not marker:
            elements.append(stack.pop())
        stack.pop()
        return elements[::-1]

    for opcode, argument, position in pickletools.genops(data):
        instruction = opcode.name
        if instruction == "PROTO" and argument == 2:
            continue
        if instruction == "GLOBAL" and argument in GLOBALS:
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
            stack.append(tuple(read_mark()))
        elif instruction == "TUPLE1":
            stack.append((stack.pop(),))
        elif instruction in {"BINPUT", "LONG_BINPUT"}:
            memo[argument] = stack[-1]
        elif instruction in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif instruction == "SETITEM":
            value = stack.pop()
            key = stack.pop()
            stack[-1][key] = value
        elif instruction == "SETITEMS":
            items = read_mark()
            stack[-1].update(zip(items[::2], items[1::2], strict=True))
        elif instruction == "BINPERSID":
            storage = stack.pop()
            kind, storage_type, key, location, size = storage
            if (kind, storage_type, location) != ("storage", "torch FloatStorage", "cpu"):
                raise ValueError(f"Unsupported storage declaration at {position}")
            if not key.isascii() or not key.isdecimal() or size < 1:
                raise ValueError(f"Invalid storage extent at {position}")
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
                raise ValueError(f"Unsupported record at {position}")
        elif instruction == "BUILD":
            metadata = stack.pop()
            if not isinstance(metadata, dict) or set(metadata) != {"_metadata"}:
                raise ValueError(f"Unexpected state metadata at {position}")
        elif instruction == "STOP" and len(stack) == 1 and isinstance(stack[0], dict):
            return stack[0]
        else:
            raise ValueError(f"Unsupported pickle opcode {instruction} at {position}")
    raise ValueError("Incomplete state dictionary")


def extract(checkpoint, output_folder):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint must match the pinned torchvision RAFT Small C_T_V2 SHA-256")
    flattened = bytearray()
    layout = {}
    with zipfile.ZipFile(checkpoint) as archive:
        prefix = next(name.removesuffix("data.pkl") for name in archive.namelist()
                      if name.endswith("/data.pkl"))
        byte_order_entry = prefix + "byteorder"
        if byte_order_entry in archive.namelist() and archive.read(byte_order_entry) != b"little":
            raise ValueError("Checkpoint must store little-endian float32")
        state = read_state(archive.read(prefix + "data.pkl"))
        if len(state) != TENSOR_COUNT:
            raise ValueError("Unexpected tensor count")
        for name, ((storage_key, elements), offset, shape, strides) in state.items():
            count = math.prod(shape)
            last_element = offset + sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True))
            if offset < 0 or last_element >= elements or any(size < 1 for size in shape) or any(stride < 0 for stride in strides):
                raise ValueError(f"Invalid shape, offset or strides for {name}")
            raw = archive.read(prefix + "data/" + storage_key)
            if len(raw) != 4 * elements:
                raise ValueError(f"Unexpected storage length for {name}")
            layout[name] = {"offset": len(flattened) // 4, "shape": shape}
            packed_strides = tuple(math.prod(shape[dimension + 1:]) for dimension in range(len(shape)))
            if strides == packed_strides:
                flattened.extend(raw[4 * offset:4 * (offset + count)])
            else:
                for coordinates in itertools.product(*(range(size) for size in shape)):
                    position = offset + sum(coordinate * stride for coordinate, stride in zip(coordinates, strides, strict=True))
                    flattened.extend(raw[4 * position:4 * (position + 1)])
    if len(flattened) != ELEMENT_COUNT * struct.calcsize("<f"):
        raise ValueError("Unexpected flat parameter count")
    output_folder.mkdir(parents=True, exist_ok=True)
    (output_folder / "raft-small-weights.f32").write_bytes(flattened)
    (output_folder / "raft-small-layout.json").write_text(
        json.dumps({"elementCount": ELEMENT_COUNT, "tensors": layout}, indent=2) + "\n"
    )
    print(f"{ELEMENT_COUNT:,} float32 parameters, SHA-256 {hashlib.sha256(flattened).hexdigest()}")


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
