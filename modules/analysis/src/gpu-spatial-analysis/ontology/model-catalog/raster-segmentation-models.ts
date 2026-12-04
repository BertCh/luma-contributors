// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CLOUD_MASK_DEFAULT_WEIGHT_BUFFER_BYTES,
  CLOUD_MASK_CLASS_COUNT,
  MAXIMUM_CLOUD_MASK_TILE_AXIS,
  MINIMUM_CLOUD_MASK_TILE_AXIS
} from '../../../raster-analysis/cloud-mask/cloud-mask-parameters';
import {
  MOBILE_SAM_MAXIMUM_IMAGE_SIZE,
  MOBILE_SAM_MAXIMUM_POINTS,
  MOBILE_SAM_PATCH_SIZE
} from '../../../raster-analysis/segment-anything/mobile-sam-parameters';
import {
  SAM2_MAXIMUM_GRID_SIDE,
  SAM2_MAXIMUM_POINTS
} from '../../../raster-analysis/segment-anything-2/sam2-parameters';
import {SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY} from '../../../raster-analysis/segment-anything-2/sam2-video-parameters';
import {
  EFFICIENT_TAM_CONFIGURATION,
  EFFICIENT_TAM_MAXIMUM_POINTS,
  EFFICIENT_TAM_PATCH_SIZE,
  EFFICIENT_TAM_POINTER_HISTORY,
  EFFICIENT_TAM_SPATIAL_HISTORY,
  VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE
} from '../../../raster-analysis/video-segment-anything/efficienttam-parameters';
import type {ModelCatalogDefinitions, ModelPort} from './model-catalog-record';

const RGB_BANDS = ['red', 'green', 'blue'] as const;
const SAM2_ENCODER_INPUT = [
  {port: 'image', dtype: 'float32', sampleRange: [0, 255], shape: 'Three planar RGB buffer bands'}
] as const satisfies readonly ModelPort[];
const SAM2_SKIP_SHAPE = '[256, 256, 32] and [128, 128, 64], pixel-major with interleaved channels';
const SAM2_ENCODER_SKIP = {
  port: 'highResolutionFeatures',
  dtype: 'float32',
  shape: SAM2_SKIP_SHAPE
} as const satisfies ModelPort;
const SAM2_INPUT_SKIP = {
  ...SAM2_ENCODER_SKIP,
  port: 'features.highResolutionFeatures'
} as const satisfies ModelPort;
const SAM2_INPUT_CERTIFICATE = {
  port: 'features.status.complete',
  dtype: 'uint32',
  shape: 'One encoder certificate'
} as const satisfies ModelPort;
const SAM2_PROMPTS = [
  {port: 'points.coordinates', dtype: 'float32', shape: '[point, xy]', optional: true},
  {port: 'points.labels', dtype: 'uint32', shape: '[point]', optional: true},
  {port: 'box', dtype: 'float32', shape: '[left, top, right, bottom]', optional: true},
  {port: 'maskPrompt', dtype: 'float32', shape: '[256, 256] prior logits', optional: true}
] as const satisfies readonly ModelPort[];

export const RASTER_SEGMENTATION_MODELS = {
  GPUImageSegmentAnything: {
    task: 'Promptable image segmentation',
    variants: ['MobileSAM'],
    coordinateFrame:
      'Source pixel grid for image, prompts and masks. Supply prompt coordinates in the original image pixel frame.',
    bands: {image: RGB_BANDS},
    input: [
      {
        port: 'image',
        dtype: 'float32',
        sampleRange: [0, 255],
        shape:
          'Three planar RGB bands, encode stage. Calibrated values round to the nearest byte with half ties rounded up before resizing.'
      },
      {port: 'embedding', dtype: 'float32', shape: 'Saved encoder embedding, decode stage'},
      {
        port: 'inputStatus.complete',
        dtype: 'uint32',
        shape: 'Encoder certificate',
        optional: true
      },
      {port: 'points.coordinates', dtype: 'float32', shape: '[point, xy]', optional: true},
      {port: 'points.labels', dtype: 'uint32', shape: '[point]', optional: true},
      {port: 'box', dtype: 'float32', shape: '[left, top, right, bottom]', optional: true}
    ],
    output: [
      {
        port: 'embedding',
        dtype: 'float32',
        shape: '[model patch row, model patch column, channel], encode stage'
      },
      {
        port: 'lowResolutionLogits',
        dtype: 'float32',
        shape: '[mask, native mask row, native mask column], decode stage'
      },
      {
        port: 'maskLogits',
        dtype: 'float32',
        shape: '[mask, source row, source column], decode stage'
      },
      {port: 'iou', dtype: 'float32', shape: '[mask], decode stage'},
      {
        port: 'promptEmbedding',
        dtype: 'float32',
        shape:
          '[token, configuration.embeddingChannels] before the decoder transformer. One IoU token, four mask tokens, the supplied points, then two box corners if a box is present or one absent-point token for points without a box. One point without a box uses seven vectors.',
        optional: true
      },
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the selected stage'
      }
    ],
    weights: {
      binding: 'named-float32-views',
      layout: 'Packed MobileSAM groups required by the selected stage and configuration.'
    },
    shapeLimits: {
      'grid.width': [1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE],
      'grid.height': [1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE],
      'configuration.imageSize': [MOBILE_SAM_PATCH_SIZE, MOBILE_SAM_MAXIMUM_IMAGE_SIZE],
      'points.count': [1, MOBILE_SAM_MAXIMUM_POINTS]
    },
    shapeRequirements:
      'Model canvas side is a multiple of 16. Decode requires points or a box and the matching encoder grid and configuration.',
    memory: {
      checks:
        'Construction preflights weight, activation and caller view bindings and individual allocations against the device.'
    }
  },
  GPUImageSegmentAnything2: {
    task: 'Promptable image segmentation',
    variants: ['SAM 2.1 Hiera-Tiny'],
    coordinateFrame:
      'Zero-based original image pixels. Decode publishes a native logit plane and source-grid logits per mask.',
    bands: {image: RGB_BANDS},
    input: [],
    output: [
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the selected stage'
      }
    ],
    routes: {
      encodeImage: {
        selector: "Set stage to 'encode' and use embeddingMode 'image' (the default).",
        input: SAM2_ENCODER_INPUT,
        output: [
          {
            port: 'embedding',
            dtype: 'float32',
            shape: '[64, 64, 256], includes learned no_mem_embed',
            featureSemantic: 'sam2-image-no-memory'
          },
          SAM2_ENCODER_SKIP
        ]
      },
      encodeVideo: {
        selector: "Set stage to 'encode' and embeddingMode to 'video'.",
        input: SAM2_ENCODER_INPUT,
        output: [
          {
            port: 'embedding',
            dtype: 'float32',
            shape: '[64, 64, 256], raw embedding before no_mem_embed',
            featureSemantic: 'sam2-video-raw'
          },
          SAM2_ENCODER_SKIP
        ]
      },
      decode: {
        selector:
          "Set stage to 'decode'. Supply an image-mode embedding and at least one point, box or mask prompt.",
        input: [
          {
            port: 'features.embedding',
            dtype: 'float32',
            shape: '[64, 64, 256], includes learned no_mem_embed',
            featureSemantic: 'sam2-image-no-memory'
          },
          SAM2_INPUT_SKIP,
          SAM2_INPUT_CERTIFICATE,
          ...SAM2_PROMPTS
        ],
        output: [
          {
            port: 'lowResolutionLogits',
            dtype: 'float32',
            shape: '[mask, 256, 256], clamped to [-32, 32]'
          },
          {
            port: 'maskLogits',
            dtype: 'float32',
            shape: '[mask, source row, source column], unclamped'
          },
          {port: 'iou', dtype: 'float32', shape: '[mask]'},
          {port: 'objectScoreLogit', dtype: 'float32', shape: 'One raw object-score logit'}
        ]
      }
    },
    weights: {
      binding: 'named-float32-views',
      layout: 'Packed Hiera-Tiny weight groups for encode or decode.'
    },
    shapeLimits: {
      'grid.width': [1, SAM2_MAXIMUM_GRID_SIDE],
      'grid.height': [1, SAM2_MAXIMUM_GRID_SIDE],
      'points.count': [1, SAM2_MAXIMUM_POINTS]
    },
    shapeRequirements:
      'One image on a fixed 1024 × 1024 model canvas. Decode consumes both skip maps, the embedding and the encoder certificate.',
    memory: {
      checks:
        'Construction preflights actual storage windows, activation allocations and weight-group allocations on the device.'
    }
  },
  GPUVideoSegmentAnything2: {
    task: 'Promptable single-object video segmentation',
    variants: [
      'SAM 2.1 Hiera-Tiny forward propagation',
      'SAM 2.1 Hiera-Tiny binary-mask initialization'
    ],
    coordinateFrame:
      'Zero-based original image pixels. A supplied binary mask uses the encoder’s square model canvas. Keep the frame grid, checkpoint and memory capacity fixed for each sequence.',
    bands: {},
    input: [
      {
        port: 'features.embedding',
        dtype: 'float32',
        shape: '[64, 64, 256], raw video-mode encoder output',
        featureSemantic: 'sam2-video-raw'
      },
      SAM2_INPUT_SKIP,
      SAM2_INPUT_CERTIFICATE,
      {
        port: 'parameters',
        dtype: 'uint32',
        shape:
          'Three words from getSAM2VideoFrameParameterValues. Zero totalVideoFrames means unknown.',
        wordOrder: ['frameIndex', 'objectId', 'totalVideoFrames']
      },
      {
        port: 'memory',
        dtype: 'float32',
        shape:
          'Imported persistent read/write bank. Each slot has [4096, 64] spatial tokens followed by one 256-channel pointer.'
      },
      {
        port: 'memoryState',
        dtype: 'uint32',
        shape: 'Imported persistent read/write state. Initialize count to zero.',
        wordOrder: ['count', 'lastFrameIndex', 'objectId']
      }
    ],
    output: [
      {
        port: 'lowResolutionLogits',
        dtype: 'float32',
        shape:
          '[256, 256], unclamped native mask. Binary initialization uses antialiased bilinear reduction of the supplied mask mapped to ±10.'
      },
      {
        port: 'maskLogits',
        dtype: 'float32',
        shape: '[source row, source column], bilinear resize of the native logits'
      },
      {
        port: 'iou',
        dtype: 'float32',
        shape:
          'One sigmoid IoU of the selected decoder mask, or the placeholder one for binary initialization'
      },
      {
        port: 'objectScoreLogit',
        dtype: 'float32',
        shape:
          'One raw decoder object score, or +10 for a nonempty supplied mask and −10 for an empty supplied mask'
      },
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for outputs and memory commit'
      },
      {
        port: 'status.overflow',
        dtype: 'uint32',
        shape: 'One flag when an otherwise admissible next frame reaches a full bank'
      },
      {
        port: 'status.inputIncomplete',
        dtype: 'uint32',
        shape: 'One flag when the encoder certificate fails to certify the frame'
      }
    ],
    routes: {
      initialize: {
        selector:
          "Set stage to 'initialize' with a point, box or mask prompt and use inputMode 'decoder' (the default). The stage adds no_mem_embed to the raw video embedding and commits slot zero on success.",
        input: SAM2_PROMPTS,
        output: []
      },
      initializeBinaryMask: {
        selector:
          "Set stage to 'initialize' and inputMode to 'binary-mask'. Omit points, box and maskPrompt. Successful initialization commits spatial memory and the object pointer to slot zero.",
        input: [
          {
            port: 'binaryMask',
            dtype: 'uint32',
            sampleRange: [0, 1],
            shape: '[1024, 1024], one packed row-major model-canvas plane'
          }
        ],
        output: []
      },
      track: {
        selector:
          "Set stage to 'track' for the next frame of the committed object. Memory attention consumes the raw video embedding and the existing bank.",
        input: [],
        output: []
      }
    },
    weights: {
      binding: 'named-float32-views',
      layout:
        "Caller-owned packed groups from getSAM2VideoWeightLayout and prepareSAM2VideoWeights for the selected stage and input mode. Use 'binary-mask' for the initializer layout with the 17-word mask_downsample group."
    },
    shapeLimits: {
      'grid.width': [1, SAM2_MAXIMUM_GRID_SIDE],
      'grid.height': [1, SAM2_MAXIMUM_GRID_SIDE],
      'points.count': [1, SAM2_MAXIMUM_POINTS],
      memoryCapacity: [1, SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY]
    },
    shapeRequirements:
      'The encoder mode must be video. Use getSAM2VideoMemorySizes for the bank and state lengths. One successful frame commits one slot. A failed frame, including a supplied mask with a word above one, publishes NaN to the floating outputs and leaves both persistent views untouched.',
    memory: {
      checks:
        'Construction checks persistent lengths and aligned bindings, attention summaries and activation allocations against device limits.'
    }
  },
  GPUVideoSegmentAnything: {
    task: 'Single-object video segmentation',
    variants: ['EfficientTAM Ti-512'],
    coordinateFrame:
      'Source image grid. Keep the grid, stream order and caller memory consistent across frame submissions.',
    bands: {image: RGB_BANDS},
    input: [
      {
        port: 'image',
        dtype: 'float32',
        sampleRange: [0, 1],
        shape:
          'Three planar RGB buffer bands over one frame. Calibrated float32 values resize without byte rounding.'
      },
      {
        port: 'memory',
        dtype: 'float32',
        shape: 'Persistent feature and object-pointer bank, read and written'
      },
      {
        port: 'memoryState',
        dtype: 'uint32',
        shape:
          'Persistent read-write state with three uint32 words for forward and four for reverse'
      },
      {
        port: 'frameIndex',
        dtype: 'uint32',
        shape: 'One packed row. Required for reverse initialize and track. Omit in forward mode.',
        optional: true
      },
      {
        port: 'points.coordinates',
        dtype: 'float32',
        shape: '[point, xy], initialization only',
        optional: true
      },
      {
        port: 'points.labels',
        dtype: 'uint32',
        shape: '[point], initialization only',
        optional: true
      },
      {
        port: 'box',
        dtype: 'float32',
        shape: '[left, top, right, bottom], initialization only',
        optional: true
      },
      {
        port: 'maskPrompt',
        dtype: 'uint32',
        shape:
          'Binary [configuration.imageSize, configuration.imageSize] in model-canvas row-major order, initialization only. Supply without points or box.',
        optional: true
      }
    ],
    output: [
      {port: 'maskLogits', dtype: 'float32', shape: '[source row, source column]'},
      {
        port: 'lowResolutionLogits',
        dtype: 'float32',
        shape: '[native mask row, native mask column]'
      },
      {port: 'iou', dtype: 'float32', shape: 'One predicted mask quality'},
      {port: 'objectScoreLogit', dtype: 'float32', shape: 'One object-score logit'},
      {port: 'status.complete', dtype: 'uint32', shape: 'One current-frame certificate'}
    ],
    weights: {
      binding: 'named-float32-views',
      layout:
        'Named packed EfficientTAM groups for initialize or track, with matching configuration.'
    },
    shapeLimits: {
      'grid.width': [1, VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE],
      'grid.height': [1, VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE],
      'configuration.imageSize': [EFFICIENT_TAM_PATCH_SIZE, EFFICIENT_TAM_CONFIGURATION.imageSize],
      'points.count': [1, EFFICIENT_TAM_MAXIMUM_POINTS]
    },
    shapeRequirements:
      'One object and one frame per submission. Model canvas side is a multiple of 16. Initialize with a model-canvas mask alone or with points and/or a box in source pixels. Omit all prompts when tracking. Initialize reverse mode at any uint32 frame index and submit consecutive descending indices through zero. A rejected frame preserves the bank and state.',
    memory: {
      checks: `The caller bank has ${EFFICIENT_TAM_SPATIAL_HISTORY} spatial history slots and ${EFFICIENT_TAM_POINTER_HISTORY} pointer slots. Construction checks exact state layouts and device limits for bindings and scratch.`
    }
  },
  GPURasterCloudMask: {
    task: 'Optical cloud and cloud-shadow segmentation',
    variants: ['OmniCloudMask V2–V4, RegNetY-004 or EdgeNeXt-Small'],
    coordinateFrame:
      'Co-registered input affine. Output follows the requested source-grid window and row order.',
    bands: {input: ['red', 'green', 'nearInfrared']},
    input: [
      {
        port: 'input',
        dtype: 'float32',
        shape: 'Three calibrated bands over the planned source window'
      }
    ],
    output: [
      {
        port: 'probabilities',
        dtype: 'float32',
        shape:
          '[clear/thick cloud/thin cloud/cloud shadow, output row, output column]. Nonfinal graph partitions leave running logits where weightSum > 0. The final partition publishes softmax probabilities.'
      },
      {port: 'labels', dtype: 'uint32', shape: '[output row, output column]'},
      {port: 'validity', dtype: 'uint32', shape: '[output row, output column]'},
      {port: 'weightSum', dtype: 'float32', shape: '[output row, output column]'},
      {
        port: 'status.tileCount',
        dtype: 'uint32',
        shape: 'One cumulative tile count for the output window'
      },
      {
        port: 'status.batchCount',
        dtype: 'uint32',
        shape: 'One count of stitched batches for the window'
      },
      {
        port: 'status.budgetLimitedBatchCount',
        dtype: 'uint32',
        shape: 'One count of extra batches required by the byte budget'
      },
      {port: 'status.approximation', dtype: 'uint32', shape: 'One tiling approximation flag'},
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape:
          'One window certificate, zero on a nonfinal partition and set only after final probability publication'
      }
    ],
    weights: {
      binding: 'float32-shards',
      layout:
        'One or two sets of ordered packed checkpoint shards for the selected release. Two sets require distinct encoders.'
    },
    shapeLimits: {
      tileWidth: [MINIMUM_CLOUD_MASK_TILE_AXIS, MAXIMUM_CLOUD_MASK_TILE_AXIS],
      tileHeight: [MINIMUM_CLOUD_MASK_TILE_AXIS, MAXIMUM_CLOUD_MASK_TILE_AXIS],
      'weights.length': [1, 2]
    },
    shapeRequirements:
      'The tiled route normalizes and blends overlapping tiles. The window and its halo must agree with the tiling plan. Nonfinal partitions expose running logits at positive weightSum cells, weightSum and tiling status. Consume probabilities, labels and validity after final publication.',
    memory: {
      defaultWeightShardBytes: CLOUD_MASK_DEFAULT_WEIGHT_BUFFER_BYTES,
      budgetProp: 'maximumTileBatchByteLength',
      windowBytesPerCell: CLOUD_MASK_CLASS_COUNT * Float32Array.BYTES_PER_ELEMENT,
      checks:
        'Minimum budget in bytes is one tile slot plus 16 times the output window cell count. Each slot holds two input planes per input band, four prediction planes, and the configured model scratch. The remaining budget after the window correction determines the number of slots. Device binding and allocation limits also apply.'
    }
  },
  GPUImageSkySegmentation: {
    task: 'Sky segmentation and skyline',
    variants: ['Rigi U²-Net-P'],
    coordinateFrame:
      'Source photo indices with rows increasing downward. Skyline rows are measured from the upper edge.',
    bands: {image: RGB_BANDS},
    input: [
      {
        port: 'image',
        dtype: 'uint32',
        shape: '[row, column], RGBA8 with red in the lowest byte, alpha ignored'
      }
    ],
    output: [
      {
        port: 'skyProbability',
        dtype: 'float32',
        shape: '[row, column], refined sky probability'
      },
      {
        port: 'rawSkyProbability',
        dtype: 'float32',
        shape: '[row, column], unrefined sky probability',
        optional: true
      },
      {port: 'skyMask', dtype: 'uint32', shape: '[row, column], threshold is 0.5'},
      {port: 'validity', dtype: 'uint32', shape: '[row, column]'},
      {port: 'skylineRow', dtype: 'float32', shape: '[column]'},
      {port: 'skylineValidity', dtype: 'uint32', shape: '[column]'}
    ],
    weights: {
      binding: 'checkpoint-bytes',
      checkpointFormat: 'safetensors',
      layout: 'Caller Rigi rigi-u2netp-1 program and F16 or F32 tensors.'
    },
    shapeLimits: {'grid.width': [1, 0x7fffff], 'grid.height': [1, 0x7fffff]},
    shapeRequirements:
      'Source and explicit model grids must fit uint32 indexing. The default model grid uses a 512-pixel long side, rounds axes to multiples of 32 and sets a minimum side of 64.',
    memory: {
      checks:
        'Construction validates checkpoint tensors, model, resize and refinement scratch, and actual buffer and storage-binding sizes against the device.'
    }
  }
} as const satisfies ModelCatalogDefinitions;
