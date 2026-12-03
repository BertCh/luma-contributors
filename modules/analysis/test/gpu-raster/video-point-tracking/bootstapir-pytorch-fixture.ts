// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Generated on CPU with PyTorch 2.10.0 and google-deepmind/tapnet
// ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b, using the unmodified offline TAPIR forward.
// All parameters absent from the sparse list were filled with zero. The constructor
// uses initial_resolution=(32, 32), and forward uses refinement_resolutions=[(32, 32)].

export const BOOTS_TAPIR_PYTORCH_FIXTURE = {
  axis: 32,
  frameCount: 2,
  queries: [0, 5.5, 12.5, 1, 5.5, 12.5],
  weights: {
    'extra_convs.blocks.0.layer_norm.bias': [[2, 0.3]],
    'extra_convs.blocks.0.layer_norm.weight': [
      [0, 1],
      [1, 1],
      [2, 1]
    ],
    'extra_convs.blocks.1.layer_norm.bias': [[2, 0.3]],
    'extra_convs.blocks.1.layer_norm.weight': [
      [0, 1],
      [1, 1],
      [2, 1]
    ],
    'extra_convs.blocks.2.layer_norm.bias': [[2, 0.3]],
    'extra_convs.blocks.2.layer_norm.weight': [
      [0, 1],
      [1, 1],
      [2, 1]
    ],
    'extra_convs.blocks.3.layer_norm.bias': [[2, 0.3]],
    'extra_convs.blocks.3.layer_norm.weight': [
      [0, 1],
      [1, 1],
      [2, 1]
    ],
    'extra_convs.blocks.4.layer_norm.bias': [[2, 0.3]],
    'extra_convs.blocks.4.layer_norm.weight': [
      [0, 1],
      [1, 1],
      [2, 1]
    ],
    'resnet_torch.block_groups.0.blocks.0.bn_0.bias': [
      [0, 1.1],
      [1, 1.1],
      [2, 0.25]
    ],
    'resnet_torch.block_groups.0.blocks.0.bn_0.weight': [
      [0, 1],
      [1, 1]
    ],
    'resnet_torch.block_groups.0.blocks.0.proj_conv.weight': [
      [0, 1],
      [65, 1],
      [130, 1]
    ],
    'resnet_torch.block_groups.1.blocks.0.bn_0.bias': [
      [0, 1.1],
      [1, 1.1],
      [2, 0.25]
    ],
    'resnet_torch.block_groups.1.blocks.0.bn_0.weight': [
      [0, 1],
      [1, 1]
    ],
    'resnet_torch.block_groups.1.blocks.0.proj_conv.weight': [
      [0, 1],
      [65, 1],
      [130, 1]
    ],
    'resnet_torch.block_groups.2.blocks.0.bn_0.bias': [
      [0, 1.1],
      [1, 1.1],
      [2, 0.25]
    ],
    'resnet_torch.block_groups.2.blocks.0.bn_0.weight': [
      [0, 1],
      [1, 1]
    ],
    'resnet_torch.block_groups.2.blocks.0.proj_conv.weight': [
      [0, 1],
      [129, 1],
      [258, 1]
    ],
    'resnet_torch.block_groups.3.blocks.0.bn_0.bias': [
      [0, 1.1],
      [1, 1.1],
      [2, 0.25]
    ],
    'resnet_torch.block_groups.3.blocks.0.bn_0.weight': [
      [0, 1],
      [1, 1]
    ],
    'resnet_torch.block_groups.3.blocks.0.proj_conv.weight': [
      [0, 1],
      [257, 1],
      [514, 1]
    ],
    'resnet_torch.initial_conv.weight': [
      [24, 1],
      [220, 1]
    ],
    'torch_cost_volume_track_mods.hid1.bias': [[0, 2]],
    'torch_cost_volume_track_mods.hid1.weight': [[4, 1]],
    'torch_cost_volume_track_mods.hid2.weight': [[4, 0.125]],
    'torch_cost_volume_track_mods.hid3.weight': [[4, 1]],
    'torch_cost_volume_track_mods.hid4.weight': [[0, 1]],
    'torch_cost_volume_track_mods.occ_out.weight': [
      [0, 0.25],
      [16, -0.5]
    ],
    'torch_pips_mixer.blocks.11.conv_channels_mixer.mlp2_down.weight': [[2048, 0.125]],
    'torch_pips_mixer.blocks.11.conv_channels_mixer.mlp2_up.weight': [[0, 1]],
    'torch_pips_mixer.blocks.11.layer_norm_1.weight': [[0, 1]],
    'torch_pips_mixer.layer_norm.weight': [
      [0, 1],
      [1, 1]
    ],
    'torch_pips_mixer.linear.bias': [[0, 0.4]],
    'torch_pips_mixer.linear.weight': [
      [413, 0.1],
      [461, 0.7]
    ],
    'torch_pips_mixer.linear_1.weight': [
      [1, 0.025],
      [512, 0.015],
      [1025, 0.05],
      [1536, -0.04]
    ]
  },
  initialPositions: [
    12.5, 5.5, 17.2741641998291, 14.892687797546387, 15.84317398071289, 18.185909271240234, 12.5,
    5.5
  ],
  positions: [
    14.607895851135254, 5.986383438110352, 19.411678314208984, 15.329959869384766,
    17.99361228942871, 18.600194931030273, 14.622406005859375, 5.962858200073242
  ],
  occlusion: [4.8836259841918945, 4.930295467376709, 4.952274322509766, 4.868246078491211],
  expectedDistance: [
    -2.6326937675476074, -2.476595401763916, -2.4075589179992676, -2.4811506271362305
  ]
} as const;

/** Frame-major RGB clip supplied to the pinned PyTorch model. */
export function createAsymmetricBootsTapirVideo(): Float32Array {
  const {axis, frameCount} = BOOTS_TAPIR_PYTORCH_FIXTURE;
  const video = new Float32Array(frameCount * axis * axis * 3);
  for (let frame = 0; frame < frameCount; frame++) {
    for (let y = 0; y < axis; y++) {
      for (let x = 0; x < axis; x++) {
        const index = ((frame * axis + y) * axis + x) * 3;
        video[index] = (((x * (frame + 2) + Math.floor(y / 2) * 5 + frame * 3) % 17) - 8) / 8;
        video[index + 1] = (((Math.floor(x / 2) * 3 + y * (frame + 3) + frame * 5) % 17) - 8) / 8;
      }
    }
  }
  return video;
}
