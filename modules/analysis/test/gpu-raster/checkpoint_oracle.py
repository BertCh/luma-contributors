# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Shared CPU fixture serialization for the opt-in language checkpoint oracles."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
import transformers

STEPS = 16


def procedural_image():
    """Generate a square test chart with 16 distinct colored shapes and thin grid lines."""
    rows, columns = np.indices((96, 96))
    tile = (rows // 24) * 4 + columns // 24
    row = rows % 24 - 12
    column = columns % 24 - 12
    detail = ((columns + 3 * rows) % 7 == 0) * 32
    rgb = np.stack((34 + detail, 43 + detail, 60 + detail), axis=-1)
    shape = np.where(tile % 2 == 0, row**2 + column**2 < 85,
                     (np.abs(row) < 8) & (np.abs(column) < 9))
    colors = np.stack((85 + (tile * 67) % 170, 75 + (tile * 103) % 180,
                       75 + (tile * 43) % 180), axis=-1)
    rgb[shape] = colors[shape]
    rgb[(rows % 24 == 0) | (columns % 24 == 0)] = [225, 226, 228]
    return Image.fromarray(rgb.astype(np.uint8))


def tokenizer_cases(tokenizer, special_text):
    cases = {
        "empty": "",
        "ascii": "A quick brown fox crosses the street.",
        "punctuation": "Wait... can't—won’t! [left]/(right)?; #42",
        "whitespace": "  leading    spaces\t\tand\n\na final line\r\n  ",
        "unicode whitespace": "a\u00a0b\u202fc\u2009d\u0085e",
        "digits": "0123456789 -12.50 +0.125 1,234 ١٢٣ １２３",
        "accents": "café cafe\u0301 déjà vu, Straße, Ångström",
        "emoji": "🙂 🚀👩🏽‍🔬 🧑‍🚀 🇯🇵",
        "cjk": "你好，世界！日本語の風景。한글",
        "special": special_text,
        "paragraph": (
            "Four rows of colored shapes fill the chart. Some are round, others are rectangular. "
            "A thin grid separates the cells and the background carries a subtle pattern. "
            "Describe the colors, then explain where the most prominent shapes appear."
        ) * 4,
    }
    return [
        dict(label=label, text=text, addSpecialTokens=boundaries,
             ids=tokenizer.encode(text, add_special_tokens=boundaries))
        for label, text in cases.items() for boundaries in (False, True)
    ]


class Reference:
    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint).resolve()
        self.destination = self.checkpoint / "reference"
        self.destination.mkdir(exist_ok=True)
        provenance = json.loads((self.checkpoint / "PROVENANCE.json").read_text())
        with safe_open(self.checkpoint / "model.safetensors", framework="pt", device="cpu") as source:
            self.inventory = {
                name: dict(shape=source.get_slice(name).get_shape(),
                           dtype=source.get_slice(name).get_dtype())
                for name in source.keys()
            }
        self.metadata = dict(
            revision=provenance["revision"],
            checkpointSha256=provenance["files"]["model.safetensors"]["sha256"],
            torchVersion=torch.__version__, transformersVersion=transformers.__version__,
            activationSamples={}, decodeSteps=STEPS,
        )

    def binary(self, filename, values, dtype):
        array = np.ascontiguousarray(values, dtype=dtype)
        array.tofile(self.destination / filename)
        return list(array.shape)

    def sample(self, name, values):
        flat = values.detach().to(torch.float32).reshape(-1)
        indices = np.linspace(0, flat.numel() - 1, min(flat.numel(), 512), dtype=np.int64)
        selected = flat[indices].cpu().numpy()
        assert np.isfinite(selected).all(), name
        self.metadata["activationSamples"][name] = dict(
            shape=list(values.shape), indices=indices.tolist(), values=selected.tolist(),
        )

    def hook(self, module, name, convert=lambda output: output):
        return module.register_forward_hook(
            lambda _module, _inputs, output: self.sample(name, convert(output))
        )

    def decode(self, step, initial_token, eos, first_token=None):
        tokens = []
        token = initial_token
        margins = []
        for position in range(STEPS):
            logits = step(position, token).detach().to(torch.float32).reshape(-1)
            assert torch.isfinite(logits).all()
            if position == 0:
                self.metadata["firstLogitsShape"] = self.binary("first-logits.f32", logits, "<f4")
            ranked = torch.topk(logits, 2).values
            margins.append(float(ranked[0] - ranked[1]))
            token = first_token if position == 0 and first_token is not None else int(logits.argmax())
            tokens.append(token)
            if token == eos and position + 1 < STEPS:
                raise RuntimeError(f"EOS before {STEPS} greedy steps: {tokens}")
        self.metadata.update(greedyTokenIds=tokens, greedyMargins=margins,
                             decoderStartToken=initial_token, forcedFirstToken=first_token)

    def save(self):
        (self.destination / "inventory.json").write_text(json.dumps(self.inventory, indent=2) + "\n")
        (self.destination / "reference.json").write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def configure_cpu():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
