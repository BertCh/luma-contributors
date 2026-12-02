# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate test tensors with the staged MobileSAM code and Pillow, using inert extracted weights."""

import argparse
import importlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch


def load_source(vendor):
    # Import only the pinned modeling package, independent of torchvision and the predictor UI.
    namespace = types.ModuleType("mobile_sam")
    namespace.__path__ = [str(vendor / "mobile_sam")]
    sys.modules[namespace.__name__] = namespace
    if importlib.util.find_spec("timm") is None or importlib.util.find_spec("torchvision") is None:
        # TinyViT needs these timm helpers at import/initialization. Inference uses none of the
        # training-only DropPath/registration behavior. Checkpoint loading overwrites initializers.
        modules = {name: types.ModuleType(name) for name in
                   ("timm", "timm.models", "timm.models.layers", "timm.models.registry")}
        layers = modules["timm.models.layers"]

        class UnusedDropPath(torch.nn.Module):
            def forward(self, *args, **kwargs):
                raise RuntimeError("The pinned MobileSAM inference config has zero stochastic depth")

        layers.DropPath = UnusedDropPath
        layers.to_2tuple = lambda value: value if isinstance(value, tuple) else (value, value)
        layers.trunc_normal_ = torch.nn.init.trunc_normal_
        modules["timm.models.registry"].register_model = lambda function: function
        sys.modules.update(modules)
    return importlib.import_module("mobile_sam.build_sam")


def read_state(directory):
    shards = np.fromfile(directory / "mobile-sam-weights.f32", dtype="<f4")
    layout = json.loads((directory / "mobile-sam-layout.json").read_text())
    state = {}
    for name, entry in layout["tensors"].items():
        offset, shape = entry["offset"], entry["shape"]
        state[name] = torch.from_numpy(shards[offset:offset + math.prod(shape)].reshape(shape))
    return state, layout["checkpointSha256"]


def create_model(source, state, reduced_side=None):
    # The pinned constructor's optional checkpoint loader must never run.
    model = source.build_sam_vit_t(checkpoint=None)
    if reduced_side is not None:
        model.image_encoder = source.TinyViT(
            img_size=reduced_side, in_chans=3, num_classes=1000,
            embed_dims=[64, 128, 160, 320], depths=[2, 2, 6, 2], num_heads=[2, 4, 5, 10],
            window_sizes=[7, 7, 14, 7], mlp_ratio=4., drop_rate=0., drop_path_rate=0.,
            use_checkpoint=False, mbconv_expand_ratio=4., local_conv_size=3, layer_lr_decay=0.8,
        )
        model.prompt_encoder.input_image_size = (reduced_side,) * 2
        model.prompt_encoder.image_embedding_size = (reduced_side // 16,) * 2
    model.load_state_dict(state)
    return model.eval()


def bright_square(side, first, last):
    image = np.full((side, side, 3), 15, dtype=np.uint8)
    image[first:last, first:last] = 240
    return image


def resize_rgb(image, side):
    rows, columns = image.shape[:2]
    scale = side / max(rows, columns)
    target = (int(columns * scale + 0.5), int(rows * scale + 0.5))
    return np.asarray(Image.fromarray(image).resize(target, Image.Resampling.BILINEAR)).copy()


def reduced_encoder(model, padded):
    encoder = model.image_encoder
    features = encoder.patch_embed(padded)
    for layer in encoder.layers:
        features = layer(features)
    # The pinned forward hardcodes 64x64 at this reshape. Only the reshape takes the reduced side.
    side = encoder.img_size // 16
    return encoder.neck(features.reshape(1, side, side, -1).permute(0, 3, 1, 2))


def infer(model, image, point, locations, reduced=False):
    resized = resize_rgb(image, model.image_encoder.img_size)
    padded = model.preprocess(torch.from_numpy(resized).permute(2, 0, 1)[None])
    embedding = reduced_encoder(model, padded) if reduced else model.image_encoder(padded)
    old_height, old_width = image.shape[:2]
    new_height, new_width = resized.shape[:2]
    coordinates = torch.tensor([[[point[0] * new_width / old_width, point[1] * new_height / old_height]]])
    sparse, dense = model.prompt_encoder(points=(coordinates, torch.tensor([[1]])), boxes=None, masks=None)
    low_logits, iou = model.mask_decoder(
        image_embeddings=embedding, image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=True,
    )
    masks = model.postprocess_masks(low_logits, resized.shape[:2], image.shape[:2])[0].numpy()
    scores = iou[0].numpy()
    best = int(np.argmax(scores))
    best_mask = masks[best] > 0
    if reduced:
        peak = np.unravel_index(np.argmax(masks[best]), masks[best].shape)
        locations = [*locations, tuple(map(int, peak))]
    target = image[:, :, 0] > 128
    standalone = {"grid": {"width": old_width, "height": old_height}, "point": point,
                  "iou": scores.tolist(), "best": best,
                  "squareIoU": np.count_nonzero(best_mask & target) / np.count_nonzero(best_mask | target),
                  "positions": locations, "logitSamples": [masks[:, row, column].tolist() for row, column in locations]}
    return embedding[0].permute(1, 2, 0).contiguous().numpy(), standalone


def capture_window(model, image, directory):
    sample = {}
    def capture(_block, inputs, result):
        sample["input"] = inputs[0][0].reshape(64, 64, 160)[:14, :14].contiguous().numpy()
        sample["output"] = result[0].reshape(64, 64, 160)[:14, :14].contiguous().numpy()
    hook = model.image_encoder.layers[2].blocks[0].register_forward_hook(capture)
    try:
        embedding, standalone = infer(model, image, [32, 32],
                                      [(12, 31), (18, 18), (20, 20), (32, 32), (44, 44), (55, 32)])
    finally:
        hook.remove()
    embedding.astype("<f4").tofile(directory / "mobile-sam-reference-embedding.f32")
    sample["input"].astype("<f4").tofile(directory / "mobile-sam-reference-window-input.f32")
    # A one-window tile includes all attention keys and its interior convolution neighbourhood.
    positions = [(1, 1), (1, 12), (5, 3), (7, 7), (12, 1), (12, 12)]
    tile = {"positions": positions,
            "values": [sample["output"][row, column].tolist() for row, column in positions]}
    return standalone, tile


def write_fixture(output, document):
    output.write_text(json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vendor", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        source = load_source(arguments.vendor)
        state, digest = read_state(arguments.checkpoint)
        model = create_model(source, state)
        standalone, tile = capture_window(model, bright_square(64, 18, 46), arguments.checkpoint)
        standalone["square"] = [18, 46]
        reduced = create_model(source, state, reduced_side=64)
        embedding, end_to_end = infer(reduced, bright_square(48, 12, 36), [24, 24],
                                      [(0, 0), (10, 10), (12, 12), (24, 24), (35, 35), (41, 29)], True)
        end_to_end["square"] = [12, 36]
        end_to_end["canvas"] = 64
        indices = [(row * 4 + column) * 256 + channel for row in range(4) for column in range(4)
                   for channel in range((row * 7 + column) % 16, 256, 16)]
        end_to_end["embeddingIndices"] = indices
        end_to_end["embeddingSamples"] = embedding.reshape(-1)[indices].tolist()
    commit = subprocess.check_output(["git", "-C", str(arguments.vendor), "rev-parse", "HEAD"], text=True).strip()
    provenance = {"checkpointSha256": digest, "mobileSAMCommit": commit,
                  "torchVersion": torch.__version__, "pillowVersion": pillow_version}
    write_fixture(arguments.output / "checkpoint-mobile-sam.json", standalone)
    write_fixture(arguments.output / "checkpoint-mobile-sam-encoder.json",
                  {"provenance": provenance, "endToEnd": end_to_end, "windowTile": tile})


if __name__ == "__main__":
    main()
