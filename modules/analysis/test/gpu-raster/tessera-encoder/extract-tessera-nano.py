# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Translate a protocol-2 Nano checkpoint into the graph's flat float32 weight layout."""

import argparse
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import pickletools
import re
import zipfile

import numpy as np


@dataclass(frozen=True)
class Storage:
    key: str
    dtype: str
    elements: int


@dataclass(frozen=True)
class Tensor:
    storage: Storage
    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]


MAX_METADATA_BYTES = 65_536
MAX_STORAGE_ELEMENTS = 1_100_000
NANO_ELEMENTS = 1_066_402
QK_NORM_ELEMENTS = 288
GLOBAL_NAMES = {
    "torch FloatStorage",
    "torch._utils _rebuild_tensor_v2",
    "collections OrderedDict",
}


def read_metadata(payload: bytes) -> dict:
    """Interpret only literal metadata and symbolic tensor descriptors.

    GLOBAL values are inert strings. REDUCE recognizes two metadata patterns;
    it never resolves, imports or calls a global.
    """
    marker = object()
    stack = []
    memo = {}

    def pop_mark():
        first = len(stack) - 1
        while first >= 0 and stack[first] is not marker:
            first -= 1
        if first < 0:
            raise ValueError("missing MARK in Nano metadata")
        items = stack[first + 1:]
        del stack[first:]
        return items

    for opcode, argument, position in pickletools.genops(payload):
        name = opcode.name
        if name == "PROTO" and argument == 2 and position == 0:
            continue
        if name == "MARK":
            stack.append(marker)
        elif name in {"BINPUT", "LONG_BINPUT"}:
            memo[argument] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[argument])
        elif name in {"BINUNICODE", "BININT", "BININT1", "BININT2"}:
            stack.append(argument)
        elif name in {"NEWTRUE", "NEWFALSE"}:
            stack.append(name == "NEWTRUE")
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "TUPLE":
            stack.append(tuple(pop_mark()))
        elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            count = int(name[-1])
            items = tuple(stack[-count:])
            del stack[-count:]
            stack.append(items)
        elif name == "GLOBAL" and argument in GLOBAL_NAMES:
            stack.append(argument)
        elif name == "BINPERSID":
            tag, dtype, key, location, elements = stack.pop()
            if (
                tag != "storage" or dtype != "torch FloatStorage"
                or not isinstance(key, str) or not re.fullmatch(r"[0-9]{1,4}", key)
                or location != "cpu" or type(elements) is not int
                or not 1 <= elements <= MAX_STORAGE_ELEMENTS
            ):
                raise ValueError("unsupported Nano storage descriptor")
            stack.append(Storage(key, "<f4", elements))
        elif name == "REDUCE":
            arguments = stack.pop()
            symbol = stack.pop()
            if symbol == "collections OrderedDict" and arguments == ():
                stack.append({})
            elif symbol == "torch._utils _rebuild_tensor_v2":
                storage, offset, shape, strides, requires_gradient, hooks = arguments
                if (
                    not isinstance(storage, Storage)
                    or type(offset) is not int or offset < 0
                    or not isinstance(shape, tuple) or not 1 <= len(shape) <= 2
                    or not isinstance(strides, tuple) or len(strides) != len(shape)
                    or any(type(size) is not int or size <= 0 for size in shape)
                    or any(type(stride) is not int or stride < 0 for stride in strides)
                    or type(requires_gradient) is not bool or hooks != {}
                    or offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
                    >= storage.elements
                ):
                    raise ValueError("unsupported Nano tensor descriptor")
                stack.append(Tensor(storage, offset, shape, strides))
            else:
                raise ValueError(f"unsupported Nano REDUCE at byte {position}")
        elif name == "SETITEMS":
            items = pop_mark()
            if not isinstance(stack[-1], dict) or len(items) % 2:
                raise ValueError("invalid Nano metadata dictionary")
            for key, value in zip(items[::2], items[1::2]):
                if not isinstance(key, str) or key in stack[-1]:
                    raise ValueError("invalid or duplicate Nano metadata key")
                stack[-1][key] = value
        elif name == "STOP":
            if position + 1 == len(payload) and len(stack) == 1 and isinstance(stack[0], dict):
                return stack[0]
            raise ValueError("invalid Nano metadata terminator")
        else:
            raise ValueError(f"unsupported Nano pickle opcode {name} at byte {position}")
    raise ValueError("Nano metadata is missing its STOP opcode")


def read_member(archive: zipfile.ZipFile, name: str, maximum: int) -> bytes:
    member = archive.getinfo(name)
    if member.file_size > maximum:
        raise ValueError(f"{name} exceeds {maximum} bytes")
    with archive.open(member) as contents:
        payload = contents.read(maximum + 1)
    if len(payload) != member.file_size:
        raise ValueError(f"{name} has the wrong decoded byte length")
    return payload


def read_checkpoint(checkpoint: Path):
    """Read named tensors in their original PyTorch shapes and storage order."""
    with zipfile.ZipFile(checkpoint) as archive:
        names = archive.namelist()
        candidates = [name for name in names if re.fullmatch(r"[^/]+/data.pkl", name)]
        if len(candidates) != 1 or len(names) != len(set(names)):
            raise ValueError("expected one unambiguous Nano checkpoint archive")
        metadata = candidates[0]
        root = metadata.removesuffix("data.pkl")
        if read_member(archive, root + "byteorder", 6) != b"little":
            raise ValueError("Nano storage must be little-endian")
        payload = read_metadata(read_member(archive, metadata, MAX_METADATA_BYTES))
        config = payload["args"]
        architecture = {
            "repr_dim": 128, "latent_dim": 36, "num_layers": 2, "nhead": 4,
            "dim_feedforward": 384, "max_seq_len": 256, "matryoshka_dims": "16,32,64,128",
        }
        if any(config.get(name) != expected for name, expected in architecture.items()):
            raise ValueError("checkpoint architecture does not match TESSERA Nano")
        qk_norm = config["enable_qk_norm"]
        if type(qk_norm) is not bool:
            raise ValueError("enable_qk_norm must be a boolean")
        parameters = payload["model"]
        expected_count = 90 if qk_norm else 66
        expected_elements = NANO_ELEMENTS + (QK_NORM_ELEMENTS if qk_norm else 0)
        if len(parameters) != expected_count or any(
            not isinstance(descriptor, Tensor) for descriptor in parameters.values()
        ):
            raise ValueError("checkpoint has an unexpected tensor inventory")
        if sum(prod(descriptor.shape) for descriptor in parameters.values()) != expected_elements:
            raise ValueError("checkpoint has an unexpected number of tensor elements")
        storages = {}
        for descriptor in parameters.values():
            storage = descriptor.storage
            if storages.setdefault(storage.key, storage) != storage:
                raise ValueError("inconsistent descriptors for shared Nano storage")
        if sum(storage.elements for storage in storages.values()) > MAX_STORAGE_ELEMENTS:
            raise ValueError("checkpoint exceeds the Nano storage budget")
        buffers = {}
        for key, storage in storages.items():
            size = storage.elements * np.dtype(storage.dtype).itemsize
            contents = read_member(archive, root + "data/" + key, size)
            if len(contents) != size:
                raise ValueError(f"storage {key} must contain {size} bytes")
            buffers[key] = contents
        tensors = {}
        for name, descriptor in parameters.items():
            storage = descriptor.storage
            dtype = np.dtype(storage.dtype)
            contents = buffers[storage.key]
            values = np.ndarray(
                descriptor.shape, dtype=dtype, buffer=contents,
                offset=descriptor.offset * dtype.itemsize,
                strides=tuple(stride * dtype.itemsize for stride in descriptor.strides),
            )
            if not np.isfinite(values).all():
                raise ValueError(f"{name} contains nonfinite weights")
            tensors[name] = values
        return tensors, qk_norm


def extract(checkpoint: Path):
    parameters, qk_norm = read_checkpoint(checkpoint)
    arrays = []
    layout = {}
    offset = 0

    def read_tensor(name, expected_shape):
        values = parameters.pop(name)
        if values.shape != expected_shape:
            raise ValueError(f"{name} must be a tensor of shape {expected_shape}")
        return values

    def add(name, values):
        nonlocal offset
        values = np.ascontiguousarray(values, dtype="<f4")
        layout[name] = {"offset": offset, "shape": list(values.shape)}
        arrays.append(values.reshape(-1))
        offset += values.size

    def linear(target, source, input_width, output_width):
        add(target + ".weight", read_tensor(source + ".weight", (output_width, input_width)).T)
        add(target + ".bias", read_tensor(source + ".bias", (output_width,)))

    def norm(target, source, width):
        for suffix in (".weight", ".bias"):
            add(target + suffix, read_tensor(source + suffix, (width,)))

    for sensor, bands in (("s2", 10), ("s1", 2)):
        backbone = sensor + "_backbone"
        linear(sensor + ".embedFirst", backbone + ".embedding.0", bands, 144)
        linear(sensor + ".embedSecond", backbone + ".embedding.2", 144, 144)
        for layer in range(2):
            target = f"{sensor}.layer{layer}"
            source = f"{backbone}.transformer_encoder.{layer}"
            if qk_norm:
                for suffix, shape in ((".weight", (144, 144)), (".bias", (144,))):
                    projections = [
                        read_tensor(f"{source}.{part}_proj{suffix}", shape)
                        for part in ("q", "k", "v")
                    ]
                    add(target + ".queryKeyValue" + suffix, np.concatenate(projections).T)
                add(target + ".queryNorm", read_tensor(source + ".q_norm.weight", (36,)))
                add(target + ".keyNorm", read_tensor(source + ".k_norm.weight", (36,)))
                attention = source + ".out_proj"
            else:
                source = f"{backbone}.transformer_encoder.layers.{layer}"
                add(target + ".queryKeyValue.weight",
                    read_tensor(source + ".self_attn.in_proj_weight", (432, 144)).T)
                add(target + ".queryKeyValue.bias",
                    read_tensor(source + ".self_attn.in_proj_bias", (432,)))
                attention = source + ".self_attn.out_proj"
            linear(target + ".attentionOutput", attention, 144, 144)
            linear(target + ".expand", source + ".linear1", 144, 384)
            linear(target + ".contract", source + ".linear2", 384, 144)
            norm(target + ".attentionNorm", source + ".norm1", 144)
            norm(target + ".feedForwardNorm", source + ".norm2", 144)
        linear(sensor + ".pool", backbone + ".attn_pool.query", 144, 1)
    linear("fusion.expand", "dim_reducer.0", 288, 576)
    norm("fusion.norm", "dim_reducer.1", 576)
    linear("fusion.project", "dim_reducer.4", 576, 128)
    if parameters or offset != NANO_ELEMENTS + (QK_NORM_ELEMENTS if qk_norm else 0):
        raise ValueError("checkpoint has an unexpected parameter inventory")
    return np.concatenate(arrays).astype("<f4", copy=False), {
        "version": 1, "qkNorm": qk_norm, "elementCount": offset, "tensors": layout
    }

def main():
    repository = Path(__file__).resolve().parents[5]
    staging = repository / ".typecheck/gn"
    stream_directory = staging / "streams/tessera"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, nargs="?",
        default=staging / "vendor/tessera-nano/ckpt/student_nano.pt",
    )
    args = parser.parse_args()
    values, layout = extract(args.checkpoint)
    stream_directory.mkdir(parents=True, exist_ok=True)
    values.tofile(stream_directory / "tessera-nano.f32")
    (stream_directory / "tessera-nano-layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    print(f"Extracted {values.size:,} float32 values across {len(layout['tensors'])} Nano tensors")


if __name__ == "__main__":
    main()
