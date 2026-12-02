# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Extract the pinned MobileSAM archive using inert protocol-2 metadata."""

import hashlib
import json
import math
from pathlib import Path
import pickletools
import sys
import zipfile

CHECKPOINT_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
GLOBALS = {
    "collections OrderedDict",
    "torch FloatStorage",
    "torch LongStorage",
    "torch._utils _rebuild_tensor_v2",
}


def read_metadata(payload):
    stack, memo = [], {}
    marker = object()
    for opcode, argument, position in pickletools.genops(payload):
        instruction = opcode.name
        if instruction == "PROTO" and argument == 2:
            continue
        if instruction == "GLOBAL" and argument in GLOBALS:
            stack.append(argument)
        elif instruction == "MARK":
            stack.append(marker)
        elif instruction in {"BINUNICODE", "BININT", "BININT1", "BININT2"}:
            stack.append(argument)
        elif instruction in {"EMPTY_TUPLE", "EMPTY_DICT", "NEWFALSE"}:
            stack.append({"EMPTY_TUPLE": (), "EMPTY_DICT": {}, "NEWFALSE": False}[instruction])
        elif instruction in {"TUPLE1", "TUPLE2"}:
            size = int(instruction[-1])
            values = tuple(stack[-size:])
            del stack[-size:]
            stack.append(values)
        elif instruction in {"TUPLE", "SETITEMS"}:
            start = len(stack) - 1
            while stack[start] is not marker:
                start -= 1
            values = stack[start + 1:]
            del stack[start:]
            if instruction == "TUPLE":
                stack.append(tuple(values))
            else:
                stack[-1].update(zip(values[::2], values[1::2], strict=True))
        elif instruction in {"BINPUT", "LONG_BINPUT"}:
            memo[argument] = stack[-1]
        elif instruction in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif instruction == "SETITEM":
            value, key = stack.pop(), stack.pop()
            stack[-1][key] = value
        elif instruction == "BINPERSID":
            kind, storage_type, key, location, size = stack.pop()
            if (kind != "storage" or storage_type not in {"torch FloatStorage", "torch LongStorage"}
                    or location != "cpu" or not key.isascii() or not key.isdecimal() or size < 1):
                raise ValueError(f"Invalid storage record at {position}")
            stack.append((storage_type, key, size))
        elif instruction == "REDUCE":
            arguments = stack.pop()
            factory = stack.pop()
            if factory == "collections OrderedDict" and arguments == ():
                stack.append({})
            elif factory == "torch._utils _rebuild_tensor_v2":
                storage, offset, shape, strides, requires_grad, hooks = arguments
                if requires_grad is not False or hooks != {}:
                    raise ValueError(f"Invalid tensor metadata at {position}")
                stack.append((storage, offset, shape, strides))
            else:
                raise ValueError(f"Unsupported factory at {position}")
        elif instruction == "BUILD" and isinstance(stack[-1], dict) and set(stack[-1]) == {"_metadata"}:
            stack.pop()
        elif instruction == "STOP" and len(stack) == 1 and isinstance(stack[0], dict):
            return stack[0]
        else:
            raise ValueError(f"Unsupported opcode {instruction} at {position}")
    raise ValueError("Incomplete checkpoint metadata")


def extract(checkpoint, destination):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the staged MobileSAM checkpoint")
    tensors, flattened = {}, bytearray()
    with zipfile.ZipFile(checkpoint) as archive:
        root = "mobile_sam_cpu/"
        state = read_metadata(archive.read(root + "data.pkl"))
        if len(state) != 439:
            raise ValueError("Unexpected MobileSAM state inventory")
        for name, ((storage_type, key, size), offset, shape, strides) in state.items():
            if storage_type == "torch LongStorage":
                if shape != () or not name.endswith(".num_batches_tracked"):
                    raise ValueError(f"Unexpected integer tensor {name}")
                continue
            count = math.prod(shape)
            contiguous = tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape)))
            if offset < 0 or offset + count > size or strides != contiguous:
                raise ValueError(f"Unexpected storage layout for {name}")
            data = archive.read(root + "data/" + key)
            if len(data) != size * 4:
                raise ValueError(f"Unexpected storage length for {name}")
            tensors[name] = {"offset": len(flattened) // 4, "shape": shape}
            flattened.extend(data[offset * 4:(offset + count) * 4])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "mobile-sam-weights.f32").write_bytes(flattened)
    (destination / "mobile-sam-layout.json").write_text(json.dumps({
        "elementCount": len(flattened) // 4,
        "tensors": tensors,
        "checkpointSha256": CHECKPOINT_SHA256
    }, indent=2) + "\n")
    print(f"{len(tensors)} tensors, {len(flattened) // 4:,} float32 values")


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
