// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BOOTS_TAPIR_GRID_MULTIPLE,
  BOOTS_TAPIR_ITERATIONS_PER_GRID,
  MAXIMUM_BOOTS_TAPIR_FRAME_COUNT,
  MAXIMUM_BOOTS_TAPIR_MODEL_AXIS,
  MAXIMUM_BOOTS_TAPIR_QUERY_COUNT,
  MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS,
  MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS
} from '../../../raster-analysis/video-point-tracking/video-point-tracking-parameters';
import {
  TESSERA_NANO_EMBEDDING_DIMENSIONS,
  TESSERA_NANO_MAXIMUM_OBSERVATIONS,
  TESSERA_NANO_MAXIMUM_PIXEL_COUNT,
  TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH
} from '../../../raster-analysis/tessera-encoder/tessera-nano-parameters';
import {
  GALILEO_BASE_PATCH_SIZE,
  GALILEO_GROUP_NAMES,
  GALILEO_MAXIMUM_GRID_SIZE,
  GALILEO_MAXIMUM_TIME_COUNT,
  GALILEO_MAXIMUM_TOKEN_COUNT,
  getGalileoGroup
} from '../../../raster-analysis/galileo-encoder/galileo-parameters';
import {
  PRITHVI_EMBEDDING_WIDTH,
  PRITHVI_HLS_BANDS,
  PRITHVI_MAXIMUM_FRAME_COUNT,
  PRITHVI_MAXIMUM_INPUT_SIZE,
  PRITHVI_PATCH_SIZE
} from '../../../raster-analysis/prithvi-encoder/prithvi-encoder-parameters';
import {
  MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS,
  MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT,
  MAXIMUM_RASTER_EMBEDDING_HEAD_PIXEL_COUNT
} from '../../../raster-analysis/embedding-head/embedding-head-parameters';
import {
  MAXIMUM_COSINE_OTSU_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_HIDDEN_WIDTH,
  MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT,
  MAXIMUM_LEARNED_EMBEDDING_CHANGE_DIMENSIONS,
  MAXIMUM_LEARNED_EMBEDDING_CHANGE_SCRATCH_BYTES
} from '../../../raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters';
import {MAXIMUM_RASTER_EMBEDDING_DIMENSIONS} from '../../../raster-analysis/raster-embeddings/raster-embedding-common';
import {TINYCLIP_LIMITS} from '../../../raster-analysis/prompt-extraction/tinyclip/tinyclip-parameters';
import {MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT} from '../../../raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe';
import {GPU_FITTING_MAXIMUM_BINDING_BYTES} from '../../../analysis-core/kernels/fitting-utils';
import type {ModelCatalogDefinitions, ModelPort} from './model-catalog-record';

const EMBEDDING_HEAD_INFERENCE_INPUT = [
  {port: 'weights', dtype: 'float32', shape: 'Packed fitted weights and biases'},
  {port: 'fitComplete', dtype: 'uint32', shape: 'One upstream training certificate', optional: true}
] as const satisfies readonly ModelPort[];

const EMBEDDING_HEAD_INFERENCE_VALIDITY = {
  port: 'validity',
  dtype: 'uint32',
  shape: '[row, column]'
} as const satisfies ModelPort;

const EMBEDDING_HEAD_FIT_INPUT = [
  {port: 'pixelRows', dtype: 'uint32', shape: '[label row]'},
  {port: 'initialWeights', dtype: 'float32', shape: 'Packed initializer for weights and biases'},
  {port: 'adamParameters', dtype: 'float32', shape: 'Packed optimizer controls'}
] as const satisfies readonly ModelPort[];

const EMBEDDING_HEAD_FIT_OUTPUT = [
  {port: 'weights', dtype: 'float32', shape: 'Fitted head in packed caller order'},
  {port: 'lossHistory', dtype: 'float32', shape: '[maximumIterations + 1]'},
  {port: 'status.invalidCount', dtype: 'uint32', shape: 'One excluded label row count'},
  {port: 'status.iterationCount', dtype: 'uint32', shape: 'One issued Adam update count'},
  {port: 'status.converged', dtype: 'uint32', shape: 'One fit convergence flag'},
  {port: 'status.iterationLimitReached', dtype: 'uint32', shape: 'One iteration budget flag'}
] as const satisfies readonly ModelPort[];

export const RASTER_EMBEDDING_MODELS = {
  GPUTesseraNanoEncoder: {
    task: 'Annual per-pixel Earth observation embeddings',
    variants: ['TESSERA v2 Nano, with or without QK normalization'],
    coordinateFrame:
      'Caller-aligned pixel rows with ordinal day-of-year in [1, 365]. The native contributor does not read spatial coordinates.',
    bands: {
      sentinel2: ['B04', 'B02', 'B03', 'B08', 'B8A', 'B05', 'B06', 'B07', 'B11', 'B12'],
      sentinel1Ascending: ['VV', 'VH'],
      sentinel1Descending: ['VV', 'VH']
    },
    input: [
      {
        port: 'sentinel2.observations',
        dtype: 'float32',
        shape: '[pixel, acquisition, 11], 10 bands followed by day-of-year',
        optional: true
      },
      {
        port: 'sentinel1Ascending.observations',
        dtype: 'float32',
        shape: '[pixel, acquisition, 3], VV, VH and day-of-year',
        optional: true
      },
      {
        port: 'sentinel1Descending.observations',
        dtype: 'float32',
        shape: '[pixel, acquisition, 3], VV, VH and day-of-year',
        optional: true
      }
    ],
    output: [
      {
        port: 'vectors',
        dtype: 'float32',
        shape: `[pixel, ${TESSERA_NANO_EMBEDDING_DIMENSIONS}]`
      },
      {port: 'validity', dtype: 'uint32', shape: '[pixel]'},
      {
        port: 'quantized.words',
        dtype: 'uint32',
        shape: 'Four int8 channels per word, low byte first',
        optional: true
      },
      {port: 'quantized.scales', dtype: 'float32', shape: '[pixel]', optional: true},
      {port: 'status.invalidCount', dtype: 'uint32', shape: 'One count of invalid pixels'}
    ],
    weights: {
      binding: 'packed-float32',
      layout:
        'One float32 view using getTesseraNanoWeightLayout for the checkpoint’s QK normalization setting.'
    },
    shapeLimits: {
      pixelCount: [0, TESSERA_NANO_MAXIMUM_PIXEL_COUNT],
      'stream.observationCount': [1, TESSERA_NANO_MAXIMUM_OBSERVATIONS],
      'ascending plus descending observationCount': [0, TESSERA_NANO_MAXIMUM_OBSERVATIONS]
    },
    shapeRequirements: `Optical and combined radar histories are each reduced to at most ${TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH} slots internally. Each supplied stream can carry a [pixel, acquisition] mask.`,
    memory: {
      checks:
        'Graph preflight checks the packed weight binding, input and output allocations and shape-dependent scratch on the device.'
    }
  },
  GPURasterGalileoEncoder: {
    task: 'Multisensor patch embeddings',
    variants: ['Galileo Nano (128 channels)', 'Galileo Tiny (192 channels)'],
    coordinateFrame:
      'Co-registered affine raster groups. Patch grid scales the source affine by patchSize. Calendar months are zero-based.',
    bands: Object.fromEntries(
      GALILEO_GROUP_NAMES.map(group => [group, [...getGalileoGroup(group).bandNames]] as const)
    ),
    bandAxes: Object.fromEntries(
      GALILEO_GROUP_NAMES.map(group => {
        const {spatial, temporal} = getGalileoGroup(group);
        return [
          group,
          [
            ...(spatial ? (['row', 'column'] as const) : []),
            ...(temporal ? (['time'] as const) : [])
          ]
        ] as const;
      })
    ),
    input: [
      {
        port: 'groups',
        dtype: 'float32',
        shape:
          'Separate normalized scalar values and optional validity per band. Space-time groups pack [row, column, time], space-only groups pack [row, column], time-only groups pack [time], and static groups use one scalar per band. Time varies fastest in space-time bands and validity.'
      },
      {
        port: 'months',
        dtype: 'uint32',
        shape: '[acquisition], required with a temporal group',
        optional: true
      },
      {port: 'parameters', dtype: 'float32', shape: 'One ground-resolution word in metres'}
    ],
    output: [
      {port: 'patches.vectors', dtype: 'float32', shape: '[patch row, patch column, channel]'},
      {port: 'patches.validity', dtype: 'uint32', shape: '[patch row, patch column]'},
      {
        port: 'pixels.vectors',
        dtype: 'float32',
        shape: '[row, column, channel], nearest patch',
        optional: true
      },
      {port: 'pixels.validity', dtype: 'uint32', shape: '[row, column]', optional: true},
      {port: 'status.complete', dtype: 'uint32', shape: 'One tile certificate'}
    ],
    weights: {
      binding: 'packed-float32',
      checkpointFormat: 'safetensors',
      layout: 'Packed result of loadGalileoEncoderSafetensors for the exact model and patchSize.'
    },
    shapeLimits: {
      'grid.width': [1, GALILEO_MAXIMUM_GRID_SIZE],
      'grid.height': [1, GALILEO_MAXIMUM_GRID_SIZE],
      patchSize: [1, GALILEO_BASE_PATCH_SIZE],
      timeCount: [1, GALILEO_MAXIMUM_TIME_COUNT],
      tokenCount: [1, GALILEO_MAXIMUM_TOKEN_COUNT]
    },
    shapeRequirements:
      'Tiles must be square and divisible by patchSize. Each supplied sensor group is complete. The joint token bound depends on the groups, patch grid and acquisition count.',
    memory: {
      checks:
        'Graph preflight checks the packed weight binding, graph allocations and attention scratch against the device.'
    }
  },
  GPURasterPrithviEncoder: {
    task: 'Satellite acquisition patch embeddings',
    variants: ['Prithvi-EO-2.0 Tiny-TL'],
    coordinateFrame:
      'Common affine HLS grid. Optional geographic conditioning is a separate WGS84 latitude/longitude pair in degrees.',
    bands: {frames: [...PRITHVI_HLS_BANDS]},
    input: [
      {
        port: 'frames',
        dtype: 'float32',
        shape: 'One set of six planar HLS bands per acquisition'
      },
      {
        port: 'temporalCoordinates',
        dtype: 'float32',
        shape: '[acquisition, year and day-of-year]',
        optional: true
      },
      {
        port: 'locationCoordinates',
        dtype: 'float32',
        shape: '[latitude, longitude] of tile center',
        optional: true
      }
    ],
    output: [
      {
        port: 'vectors',
        dtype: 'float32',
        shape: `[patch row, patch column, acquisition, ${PRITHVI_EMBEDDING_WIDTH}]`
      },
      {port: 'validity', dtype: 'uint32', shape: '[patch row, patch column]'},
      {port: 'status.complete', dtype: 'uint32', shape: 'One tile certificate'}
    ],
    weights: {
      binding: 'float32-shards',
      layout:
        'Exact ordered shards from getPrithviEncoderWeightLayout or packPrithviEncoderWeights.'
    },
    shapeLimits: {
      'grid.width': [PRITHVI_PATCH_SIZE, PRITHVI_MAXIMUM_INPUT_SIZE],
      'grid.height': [PRITHVI_PATCH_SIZE, PRITHVI_MAXIMUM_INPUT_SIZE],
      'frames.length': [1, PRITHVI_MAXIMUM_FRAME_COUNT]
    },
    shapeRequirements:
      'Grid axes are divisible by 16. Frame order is preserved. HLS DN standardization is on by default.',
    memory: {
      defaultWeightShardBytes: 32 * 1024 * 1024,
      checks:
        'Graph preflight checks actual weight, activation and caller view storage bindings and allocations against the device.'
    }
  },
  GPUVideoPointTracking: {
    task: 'Offline query point tracking',
    variants: ['BootsTAPIR v2'],
    coordinateFrame:
      'Queries use (frame, y, x) with half-integer source raster centers. Results give x then y in source pixels.',
    bands: {video: ['red', 'green', 'blue']},
    input: [
      {
        port: 'video',
        dtype: 'float32',
        shape: '[frame, row, column, RGB], normalized to [-1, 1]'
      },
      {port: 'mask', dtype: 'uint32', shape: '[frame, row, column]', optional: true},
      {port: 'queries', dtype: 'float32', shape: '[query, frame/y/x]'}
    ],
    output: [
      {port: 'positions', dtype: 'float32', shape: '[query, frame, xy]'},
      {port: 'occlusion', dtype: 'float32', shape: '[query, frame], logits'},
      {port: 'expectedDistance', dtype: 'float32', shape: '[query, frame], logits'},
      {port: 'validity', dtype: 'uint32', shape: '[query, frame]'},
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the full tracking schedule'
      },
      {
        port: 'status.iterationCount',
        dtype: 'uint32',
        shape: 'One count of executed refinement rounds'
      },
      {
        port: 'status.iterationLimitReached',
        dtype: 'uint32',
        shape: 'One flag for a truncated refinement schedule'
      }
    ],
    weights: {
      binding: 'named-float32-views',
      layout: 'Caller supplies the exact ordered state-dict tensors from getBootsTapirWeightLayout.'
    },
    shapeLimits: {
      'grid.width': [1, MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS],
      'grid.height': [1, MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS],
      frameCount: [1, MAXIMUM_BOOTS_TAPIR_FRAME_COUNT],
      queryCount: [1, MAXIMUM_BOOTS_TAPIR_QUERY_COUNT],
      'initialGrid or refinement grid axis': [
        BOOTS_TAPIR_GRID_MULTIPLE,
        MAXIMUM_BOOTS_TAPIR_MODEL_AXIS
      ],
      'refinementGrids.length': [1, MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS],
      maximumIterations: [0, BOOTS_TAPIR_ITERATIONS_PER_GRID * MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS]
    },
    shapeRequirements:
      'Model grid axes are divisible by 16. The iteration limit is four times the number of configured refinement grids.',
    memory: {
      checks:
        'Construction checks aligned binding windows, allocations and all staged tensor lengths against the device.'
    }
  },
  GPUTinyCLIPEncoder: {
    task: 'Text and RGB crop embeddings in a shared similarity space',
    variants: [
      'Bounded caller-shaped ViT-family text and image towers including ViT-8M/16 Text-3M'
    ],
    coordinateFrame:
      'Packed token positions or planar RGB crop pixels. The common embedding has no coordinate interpretation.',
    bands: {rgb: ['red', 'green', 'blue']},
    input: [{port: 'parameters', dtype: 'float32', shape: 'One positive LayerNorm epsilon.'}],
    output: [
      {port: 'pooledEmbedding', dtype: 'float32', shape: '[embeddingWidth], projected pooled row.'},
      {
        port: 'embedding',
        dtype: 'float32',
        shape: '[embeddingWidth], L2-normalized or zero on failure.'
      },
      {port: 'status.complete', dtype: 'uint32', shape: 'One flag for a finite, nonzero embedding.'}
    ],
    routes: {
      text: {
        selector: "Set tower.kind to 'text'.",
        input: [
          {
            port: 'tower.tokenIds',
            dtype: 'uint32',
            shape: '[contextLength], beginning token, content, end token, then padding.'
          },
          {
            port: 'tower.endTokenPosition',
            dtype: 'uint32',
            shape: 'One zero-based end token position.'
          }
        ],
        output: []
      },
      image: {
        selector: "Set tower.kind to 'image'.",
        input: [
          {
            port: 'tower.image',
            dtype: 'float32',
            shape: '[3, imageSize, imageSize], model-ready planar RGB.'
          }
        ],
        output: []
      }
    },
    weights: {
      binding: 'named-float32-views',
      layout:
        'Caller supplies token or patch and class embeddings, position rows, each transformer block, normalization vectors and the final [modelWidth, embeddingWidth] projection.'
    },
    shapeLimits: {
      'tower.contextLength': [2, TINYCLIP_LIMITS.maximumContextLength],
      'tower.vocabularySize': [2, TINYCLIP_LIMITS.maximumVocabularySize],
      'tower.imageSize': [1, TINYCLIP_LIMITS.maximumImageSize],
      'tower.patchSize': [1, TINYCLIP_LIMITS.maximumPatchSize],
      'tower patch count': [1, TINYCLIP_LIMITS.maximumPatchCount],
      modelWidth: [1, TINYCLIP_LIMITS.maximumWidth],
      headCount: [1, TINYCLIP_LIMITS.maximumHeadCount],
      hiddenWidth: [1, TINYCLIP_LIMITS.maximumHiddenWidth],
      embeddingWidth: [1, TINYCLIP_LIMITS.maximumEmbeddingWidth],
      'blocks.length': [1, TINYCLIP_LIMITS.maximumLayerCount]
    },
    shapeRequirements:
      'Head count divides modelWidth. Patch size divides image size. The image sequence includes one class token in addition to patch rows. LayerNorm operands including residual sums are bounded by half the finite float32 maximum.',
    memory: {
      checks:
        'Construction validates tensor shapes and graph declaration checks aligned binding windows and scratch sizes against the device.'
    }
  },
  GPURasterEmbeddingHead: {
    task: 'Classification or regression from packed raster features',
    variants: ['Caller-defined linear head or bounded MLP, inference or supervised fit'],
    coordinateFrame:
      'The declared raster affine and pixel row order. Training labels refer to source pixel rows.',
    bands: {},
    input: [
      {port: 'vectors', dtype: 'float32', shape: '[row, column, model.dimensions]'},
      {port: 'validity', dtype: 'uint32', shape: '[row, column]', optional: true}
    ],
    output: [
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for usable inference or a fitted iterate with finite objective'
      }
    ],
    routes: {
      classificationInference: {
        selector: "Set mode to 'inference' and model.kind to 'classification'.",
        input: EMBEDDING_HEAD_INFERENCE_INPUT,
        output: [
          {
            port: 'probabilities',
            dtype: 'float32',
            shape: 'One view per class over the source grid'
          },
          {port: 'labels', dtype: 'uint32', shape: 'One winning class per cell'},
          EMBEDDING_HEAD_INFERENCE_VALIDITY
        ]
      },
      regressionInference: {
        selector: "Set mode to 'inference' and model.kind to 'regression'.",
        input: EMBEDDING_HEAD_INFERENCE_INPUT,
        output: [
          {
            port: 'values',
            dtype: 'float32',
            shape: 'One view per regression band over the source grid'
          },
          EMBEDDING_HEAD_INFERENCE_VALIDITY
        ]
      },
      classificationFit: {
        selector: "Set mode to 'fit' and model.kind to 'classification'. Supply maximumIterations.",
        input: [
          ...EMBEDDING_HEAD_FIT_INPUT,
          {port: 'targets', dtype: 'uint32', shape: 'One class index per label row'}
        ],
        output: EMBEDDING_HEAD_FIT_OUTPUT
      },
      regressionFit: {
        selector: "Set mode to 'fit' and model.kind to 'regression'. Supply maximumIterations.",
        input: [
          ...EMBEDDING_HEAD_FIT_INPUT,
          {port: 'targets', dtype: 'float32', shape: '[label row, output band]'}
        ],
        output: EMBEDDING_HEAD_FIT_OUTPUT
      }
    },
    weights: {
      binding: 'packed-float32',
      layout:
        'Use the head layout’s dense weight and bias ordering. Inference accepts fitted weights, and fitting accepts caller-owned initialWeights.'
    },
    shapeLimits: {
      pixelCount: [1, MAXIMUM_RASTER_EMBEDDING_HEAD_PIXEL_COUNT],
      'model.dimensions': [1, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS],
      'model.classCount': [1, MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT],
      'model.bandCount': [1, MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT],
      'model.hiddenWidths.length': [0, 2],
      'model.hiddenWidths[]': [1, 64],
      maximumIterations: [0, MAXIMUM_RASTER_EMBEDDING_HEAD_ITERATIONS],
      'pixelRows.length': [1, MAXIMUM_RASTER_EMBEDDING_HEAD_LABEL_COUNT]
    },
    shapeRequirements:
      'Inference evaluates every raster row. Fit uses a bounded, explicit set of labelled pixel rows and a command budget.',
    memory: {
      maximumScratchBytes: 256 * 1024 * 1024,
      maximumBindingBytes: GPU_FITTING_MAXIMUM_BINDING_BYTES,
      checks:
        'The scratch ceiling here applies to inference. Fit uses its separate element, work and command budgets. Graph preflight also checks device limits.'
    }
  },
  GPURasterEmbeddingLinearProbe: {
    task: 'Raster embedding classification with a host-trained linear model',
    variants: ['Caller-defined multinomial linear probe'],
    coordinateFrame:
      'Pixel-major raster rows aligned by the caller. The probe does not read the affine.',
    bands: {},
    input: [
      {port: 'vectors', dtype: 'float32', shape: '[pixel, channel]'},
      {port: 'mask', dtype: 'uint32', shape: '[pixel]', optional: true}
    ],
    output: [
      {port: 'labels', dtype: 'uint32', shape: '[pixel]'},
      {port: 'confidence', dtype: 'float32', shape: '[pixel]', optional: true},
      {port: 'probabilities', dtype: 'float32', shape: '[pixel, class]', optional: true}
    ],
    weights: {
      binding: 'packed-float32',
      layout:
        'Caller supplies weights in [class, channel] order and a separate one-scalar-per-class bias.'
    },
    shapeLimits: {
      pixelCount: [1, 0xffffffff],
      dimensions: [1, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS],
      classCount: [1, MAXIMUM_RASTER_EMBEDDING_PROBE_CLASS_COUNT]
    },
    shapeRequirements:
      'Per-pixel tensors may use aligned chunks with matching complete-pixel boundaries. The shared weight and bias tables must be packed.',
    memory: {
      checks:
        'Graph preflight checks each storage-binding window, including per-chunk vectors and optional probabilities.'
    }
  },
  GPURasterEmbeddingChangeClassifier: {
    task: 'Raster embedding change classification',
    variants: [
      'Caller-weighted linear or one-hidden-layer head',
      'Fitted nearest centroid',
      'Cosine Otsu baseline'
    ],
    coordinateFrame:
      'Co-registered before and after embedding arrays in the same pixel order. Zone and training rows use those same pixel indices.',
    bands: {},
    input: [
      {port: 'before', dtype: 'float32', shape: '[pixel, channel]'},
      {port: 'after', dtype: 'float32', shape: '[pixel, channel]'},
      {port: 'beforeMask', dtype: 'uint32', shape: '[pixel]', optional: true},
      {port: 'afterMask', dtype: 'uint32', shape: '[pixel]', optional: true},
      {port: 'zones.zoneRaster', dtype: 'uint32', shape: '[pixel]', optional: true}
    ],
    output: [
      {
        port: 'changeProbability',
        dtype: 'float32',
        shape: '[pixel], probability mass outside class zero or baseline dissimilarity'
      },
      {port: 'labels', dtype: 'uint32', shape: '[pixel]'},
      {port: 'validity', dtype: 'uint32', shape: '[pixel]'},
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the classification and requested summaries'
      },
      {port: 'status.approximation', dtype: 'uint32', shape: 'One model approximation flag'},
      {
        port: 'zones.mean',
        dtype: 'float32',
        shape: 'One mean change score per zone when zones are supplied',
        optional: true
      },
      {
        port: 'zones.validCount',
        dtype: 'uint32',
        shape: 'One valid pixel count per zone when zones are supplied',
        optional: true
      }
    ],
    routes: {
      weights: {
        selector: "Set model.kind to 'weights' and supply classNames.",
        input: [
          {port: 'model.parameters', dtype: 'float32', shape: 'Packed learned weights and biases'}
        ],
        output: []
      },
      fit: {
        selector: "Set model.kind to 'fit' and supply classNames.",
        input: [
          {port: 'model.pixelRows', dtype: 'uint32', shape: '[training row]'},
          {port: 'model.labels', dtype: 'uint32', shape: '[training row]'}
        ],
        output: [
          {port: 'fittedParameters', dtype: 'float32', shape: 'Packed learned head', optional: true}
        ]
      },
      cosineOtsu: {
        selector: "Set model.kind to 'cosine-otsu'.",
        input: [],
        output: [{port: 'threshold', dtype: 'float32', shape: 'One Otsu threshold', optional: true}]
      }
    },
    weights: {
      binding: 'packed-float32',
      layout:
        'The weights route requires model.parameters, input-major weights then biases from getGPURasterEmbeddingChangeClassifierLayout. Fit and baseline take no checkpoint.'
    },
    shapeLimits: {
      'pixelCount (learned)': [1, MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT],
      'pixelCount (cosine-otsu)': [1, MAXIMUM_COSINE_OTSU_PIXEL_COUNT],
      'dimensions (learned)': [1, MAXIMUM_LEARNED_EMBEDDING_CHANGE_DIMENSIONS],
      'dimensions (cosine-otsu)': [1, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS],
      'model.classNames.length': [2, MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT],
      'model.hiddenWidth': [1, MAXIMUM_EMBEDDING_CHANGE_HIDDEN_WIDTH],
      'model.pixelRows.length': [1, MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT],
      'zones.zoneCount': [1, MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT]
    },
    shapeRequirements:
      'Four feature blocks feed the learned routes. Class zero is unchanged. The cosine baseline uses a separate pixel-count bound.',
    memory: {
      maximumScratchBytes: MAXIMUM_LEARNED_EMBEDDING_CHANGE_SCRATCH_BYTES,
      checks:
        'The scratch ceiling is for learned feature materialization and inference. Graph preflight checks device-dependent bindings and additional zone reductions.'
    }
  }
} as const satisfies ModelCatalogDefinitions;
