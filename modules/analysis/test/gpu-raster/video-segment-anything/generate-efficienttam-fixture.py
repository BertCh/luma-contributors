# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Generate the reduced parity fixture with CPU PyTorch 2.10 and EfficientTAM
abcd061ebd3cc6e7527d152d75b890126aaa53f6 (Apache-2.0) on PYTHONPATH.

Uses deterministic synthetic tensor values, so no model checkpoint is needed.
Write JSON to stdout. The runtime test reconstructs the same synthetic weights
from the upstream state dict shapes emitted here.
"""

import json
import math

import torch
from efficient_track_anything.modeling.backbones.image_encoder import ImageEncoder, ViTDetNeck
from efficient_track_anything.modeling.backbones.vitdet import ViT
from efficient_track_anything.modeling.efficienttam_base import EfficientTAMBase
from efficient_track_anything.modeling.efficienttam_utils import MLP
from efficient_track_anything.modeling.memory_attention import MemoryAttention, MemoryAttentionLayer
from efficient_track_anything.modeling.memory_encoder import CXBlock, Fuser, MaskDownSampler, MemoryEncoder
from efficient_track_anything.modeling.position_encoding import PositionEmbeddingSine
from efficient_track_anything.modeling.sam.mask_decoder import MaskDecoder
from efficient_track_anything.modeling.sam.prompt_encoder import PromptEncoder
from efficient_track_anything.modeling.sam.transformer import RoPEAttention, TwoWayTransformer


UPSTREAM_REVISION = "abcd061ebd3cc6e7527d152d75b890126aaa53f6"
IMAGE_SIZE = 32
PATCH_SIDE = 2
WIDTH = 8
MEMORY_WIDTH = 4
QUALITY_BIAS = [-2, -1, 3, 0]


class FixtureModel(EfficientTAMBase):
    """Use the same components and inference methods with smaller dimensions."""

    def _build_sam_heads(self):
        self.sam_prompt_embed_dim = WIDTH
        self.sam_image_embedding_size = PATCH_SIDE
        self.sam_prompt_encoder = PromptEncoder(
            WIDTH, (PATCH_SIDE, PATCH_SIDE), (IMAGE_SIZE, IMAGE_SIZE), mask_in_chans=16
        )
        self.sam_mask_decoder = MaskDecoder(
            transformer_dim=WIDTH,
            transformer=TwoWayTransformer(depth=1, embedding_dim=WIDTH, num_heads=1, mlp_dim=64),
            iou_head_hidden_dim=WIDTH,
            iou_prediction_use_sigmoid=True,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
        )
        self.obj_ptr_proj = MLP(WIDTH, WIDTH, WIDTH, 3)


def create_model():
    encoder = ImageEncoder(
        ViT(img_size=IMAGE_SIZE, patch_size=16, embed_dim=4, depth=2, num_heads=1,
            window_size=3, window_block_indexes=[0]),
        ViTDetNeck(PositionEmbeddingSine(WIDTH, warmup_cache=False), WIDTH, [4], neck_norm="LN"),
    )
    memory_layer = MemoryAttentionLayer(
        activation="relu",
        self_attention=RoPEAttention(embedding_dim=WIDTH, num_heads=1, feat_sizes=(2, 2)),
        cross_attention=RoPEAttention(embedding_dim=WIDTH, num_heads=1, feat_sizes=(2, 2),
                                      kv_in_dim=MEMORY_WIDTH, rope_k_repeat=True),
        d_model=WIDTH, dim_feedforward=64, dropout=0.0,
        pos_enc_at_attn=False, pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
    )
    memory_encoder = MemoryEncoder(
        MEMORY_WIDTH,
        MaskDownSampler(embed_dim=WIDTH, kernel_size=3, stride=2, padding=1),
        Fuser(CXBlock(WIDTH, kernel_size=7, padding=3), 2),
        PositionEmbeddingSine(MEMORY_WIDTH, warmup_cache=False),
        in_dim=WIDTH,
    )
    return FixtureModel(
        encoder, MemoryAttention(WIDTH, True, memory_layer, 1), memory_encoder,
        image_size=IMAGE_SIZE, directly_add_no_mem_embed=True, use_obj_ptrs_in_encoder=True,
        pred_obj_scores=True, pred_obj_scores_mlp=True, fixed_no_obj_ptr=True,
        iou_prediction_use_sigmoid=True, use_multimask_token_for_obj_ptr=True,
        sigmoid_scale_for_mem_enc=20.0, sigmoid_bias_for_mem_enc=-10.0,
    ).eval()


def synthesize(name, tensor):
    if name == "sam_mask_decoder.iou_prediction_head.layers.2.bias":
        return torch.tensor(QUALITY_BIAS)
    if name == "sam_mask_decoder.pred_obj_score_head.layers.2.bias":
        return torch.tensor([2.0])
    state = 2166136261
    mask = 0xFFFFFFFF
    for character in name:
        state = ((state ^ ord(character)) * 16777619) & mask
    width = math.prod(tensor.shape[1:])
    if name.endswith(".weight") and tensor.ndim == 1:
        center, scale = 1.0, 0.125
    elif name.endswith(".gamma"):
        center, scale = 0.03, 0.02
    elif name.startswith("obj_ptr_proj") and name.endswith(".bias"):
        center, scale = 0.5, 0.15
    elif name.endswith(".bias"):
        center, scale = 0.0, 0.2
    elif name.endswith("positional_encoding_gaussian_matrix"):
        center, scale = 0.0, 1.5
    else:
        center, scale = 0.0, 1.5 / math.sqrt(width)
    values = []
    for _ in range(tensor.numel()):
        state ^= (state << 13) & mask
        state ^= state >> 17
        state ^= (state << 5) & mask
        values.append(center + scale * (2 * (state & 65535) / 65535 - 1))
    return torch.tensor(values, dtype=torch.float32).reshape(tensor.shape)


def flattened(tensor):
    return tensor.flatten().tolist()


def decode(model, conditioned, coordinates, labels):
    points = {"point_coords": torch.tensor([coordinates], dtype=torch.float32),
              "point_labels": torch.tensor([labels], dtype=torch.int32)}
    _, _, scores, low, _, pointer, object_score = model._forward_sam_heads(
        conditioned, point_inputs=points, multimask_output=len(labels) == 1
    )
    result = {
        "lowLogits": flattened(low),
        "iou": scores.max().item(),
        "objectScoreLogit": object_score.item(),
        "pointer": flattened(pointer),
    }
    if len(labels) == 1:
        sparse, dense = model.sam_prompt_encoder(
            points=(points["point_coords"], points["point_labels"]), boxes=None, masks=None
        )
        _, _, mask_tokens, _ = model.sam_mask_decoder(
            image_embeddings=conditioned, image_pe=model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=True, repeat_image=False
        )
        result["firstCandidatePointer"] = flattened(model.obj_ptr_proj(mask_tokens[:, 0]))
        result["selectedCandidate"] = scores.argmax().item()
    return result


@torch.no_grad()
def generate():
    torch.set_num_threads(1)
    model = create_model()
    state_dict = model.state_dict()
    for name, tensor in state_dict.items():
        tensor.copy_(synthesize(name, tensor))
    image = torch.tensor([[
        [(column * 17 + row * 13 + channel * 19 + row * column * 3) % 113 / 112
         for column in range(IMAGE_SIZE)]
        for row in range(IMAGE_SIZE)
    ] for channel in range(3)]).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    deviation = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    normalized = (image - mean) / deviation
    vision = model.image_encoder(normalized)["vision_features"]
    conditioned = vision + model.no_mem_embed.view(1, WIDTH, 1, 1)
    point = [4, 23]
    box = [2, 7, 23, 30]
    cases = {
        "point": decode(model, conditioned, [point], [1]),
        "swappedPoint": decode(model, conditioned, [point[::-1]], [1]),
        "box": decode(model, conditioned, [box[:2], box[2:]], [2, 3]),
    }
    projections = [block.attn.proj for block in model.image_encoder.trunk.blocks]
    for projection in projections:
        projection.weight.zero_()
        projection.bias.zero_()
    without_attention = model.image_encoder(normalized)["vision_features"]
    return {
        "license": "SPDX-License-Identifier: MIT",
        "copyright": "SPDX-FileCopyrightText: Copyright (c) vis.gl contributors",
        "upstreamRevision": UPSTREAM_REVISION,
        "tensorShapes": {name: list(tensor.shape) for name, tensor in state_dict.items()},
        "vision": flattened(vision.permute(0, 2, 3, 1)),
        "visionWithoutAttention": flattened(without_attention.permute(0, 2, 3, 1)),
        "pointCoordinates": point,
        "boxCoordinates": box,
        **cases,
    }


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
