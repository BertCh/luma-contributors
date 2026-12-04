// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MAXIMUM_RASTER_OPTICAL_FLOW_AXIS,
  MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS,
  MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS,
  MINIMUM_RASTER_OPTICAL_FLOW_AXIS
} from '../../../raster-analysis/optical-flow/optical-flow-parameters';
import {
  MAXIMUM_DEPTH_INDEX,
  MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES,
  MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE,
  MONOCULAR_DEPTH_PATCH_SIZE
} from '../../../raster-analysis/monocular-depth/monocular-depth-parameters';
import {
  IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES,
  IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE,
  MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
} from '../../../raster-analysis/image-dense-features/image-dense-features-parameters';
import {
  MULTIVIEW_DEPTH_MAXIMUM_AXIS,
  MULTIVIEW_DEPTH_MAXIMUM_VIEWS,
  MULTIVIEW_DEPTH_PATCH_SIZE,
  MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES
} from '../../../raster-analysis/multiview-depth/multiview-depth-parameters';
import {
  IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE,
  IMAGE_GEOMETRY_MAXIMUM_TOKENS,
  IMAGE_GEOMETRY_WEIGHT_SHARD_BYTES
} from '../../../raster-analysis/image-geometry/image-geometry-parameters';
import {IMAGE_GEOMETRY_MAXIMUM_ITERATIONS} from '../../../raster-analysis/image-geometry/image-geometry-camera';
import {
  MAXIMUM_XFEAT_AFFINE_HYPOTHESES,
  MAXIMUM_XFEAT_IMAGE_AXIS,
  MAXIMUM_XFEAT_KEYPOINT_COUNT,
  XFEAT_IMAGE_ALIGNMENT
} from '../../../raster-analysis/image-feature-match/image-feature-match-parameters';
import {
  IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES,
  IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT
} from '../../../raster-analysis/object-detection/object-detection-parameters';
import {DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES} from '../../../raster-analysis/object-detection/dfine/dfine-head-parameters';
import type {ModelCatalogDefinitions, ModelPort} from './model-catalog-record';

const RGB_BANDS = ['red', 'green', 'blue'] as const;

function compactStatus(output: string, rows: string): ModelPort[] {
  return [
    {
      port: `${output}.count`,
      dtype: 'uint32',
      shape: `One live ${rows} count, clamped to capacity`
    },
    {
      port: `${output}.requiredCount`,
      dtype: 'uint32',
      shape: `One ${rows} count before truncation`
    },
    {port: `${output}.overflow`, dtype: 'uint32', shape: `One flag for ${rows} exceeding capacity`}
  ];
}

export const RASTER_IMAGE_MODELS = {
  GPURasterOpticalFlow: {
    task: 'Dense optical flow',
    variants: ['RAFT Small'],
    coordinateFrame:
      'Shared input pixel grid. Flow gives column and row displacement from first to second, in pixels.',
    bands: {rgb: RGB_BANDS, grayscale: ['gray']},
    input: [
      {port: 'first', dtype: 'float32', shape: 'One gray or three planar RGB bands over grid'},
      {port: 'second', dtype: 'float32', shape: 'One gray or three planar RGB bands over grid'}
    ],
    output: [
      {port: 'flow.u', dtype: 'float32', shape: '[row, column]'},
      {port: 'flow.v', dtype: 'float32', shape: '[row, column]'},
      {
        port: 'perIteration.u',
        dtype: 'float32',
        shape: '[iteration, row, column]',
        optional: true
      },
      {
        port: 'perIteration.v',
        dtype: 'float32',
        shape: '[iteration, row, column]',
        optional: true
      },
      {port: 'validity', dtype: 'uint32', shape: '[row, column]', optional: true}
    ],
    weights: {
      binding: 'packed-float32',
      layout: 'One packed view and its exact getRaftSmallWeightLayout tensor layout.'
    },
    shapeLimits: {
      'grid.width': [MINIMUM_RASTER_OPTICAL_FLOW_AXIS, MAXIMUM_RASTER_OPTICAL_FLOW_AXIS],
      'grid.height': [MINIMUM_RASTER_OPTICAL_FLOW_AXIS, MAXIMUM_RASTER_OPTICAL_FLOW_AXIS],
      pixelCount: [1, MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS],
      maximumIterations: [1, MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS]
    },
    shapeRequirements:
      'Both axes must be divisible by 8. The caller declares the normalization for both images.',
    memory: {
      checks:
        'Graph preflight checks actual storage-binding sizes, including correlation scratch and optional per-round flow.'
    }
  },
  GPURasterMonocularDepth: {
    task: 'Relative inverse depth',
    variants: ['Depth Anything V2 Small'],
    coordinateFrame:
      'Depth is sampled on the source pixel grid. Larger values indicate nearer surfaces in a relative scale.',
    bands: {image: RGB_BANDS},
    input: [{port: 'image', dtype: 'float32', shape: 'Three planar RGB bands over grid'}],
    output: [
      {port: 'depth', dtype: 'float32', shape: '[row, column]'},
      {port: 'validity', dtype: 'uint32', shape: '[row, column]', optional: true}
    ],
    weights: {
      binding: 'float32-shards',
      layout: 'Ordered float32 shards using the same maximumBufferBytes as the model weight layout.'
    },
    shapeLimits: {
      maximumInputSize: [MONOCULAR_DEPTH_PATCH_SIZE, Math.floor(Math.sqrt(MAXIMUM_DEPTH_INDEX))]
    },
    shapeRequirements: `maximumInputSize defaults to ${MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE} and must be a multiple of 14. Source axes are 1 through maximumInputSize and resample to the nearest multiple of 14, with a minimum of 14.`,
    memory: {
      defaultWeightShardBytes: MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES,
      checks:
        'Construction checks bound storage windows, activation sizes and weight shard leases against the device. Reports weightByteLength, peakActivationByteLength and largestStorageBindingByteLength.'
    }
  },
  GPUImageDenseFeatures: {
    task: 'Dense image embeddings',
    variants: ['DINOv3 ViT-S/16', 'DINOv2 ViT-S/14'],
    coordinateFrame:
      'Patch and optional pixel vectors in input image row order. The native port carries dimensions without an affine.',
    bands: {image: RGB_BANDS},
    input: [{port: 'image', dtype: 'float32', shape: 'Three planar RGB bands over grid'}],
    output: [
      {
        port: 'patchEmbeddings',
        dtype: 'float32',
        shape: '[patch row, patch column, embedding channel]'
      },
      {
        port: 'pixelEmbeddings',
        dtype: 'float32',
        shape: '[row, column, embedding channel]',
        optional: true
      },
      {
        port: 'patchValidity',
        dtype: 'uint32',
        shape: '[patch row, patch column]',
        optional: true
      },
      {port: 'pixelValidity', dtype: 'uint32', shape: '[row, column]', optional: true}
    ],
    weights: {
      binding: 'float32-shards',
      layout: 'Model-specific float32 buffers and exact ImageDenseFeaturesWeightLayout.'
    },
    shapeLimits: {maximumInputSize: [1, Math.floor(Math.sqrt(MAXIMUM_IMAGE_DENSE_FEATURES_INDEX))]},
    shapeRequirements: `maximumInputSize defaults to ${IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE} and must be at least model.patchSize. Each source axis must be a multiple of the selected patch size and fit the configured cap. The constructor checks packed token and element indexing separately.`,
    memory: {
      defaultWeightShardBytes: IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES,
      checks:
        'Construction checks actual binding windows, weight buffers and scratch allocations against the device. Reports weightByteLength, peakActivationByteLength and largestStorageBindingByteLength.'
    }
  },
  GPUImageMultiviewDepth: {
    task: 'Multiview relative depth and camera estimation',
    variants: ['Depth Anything 3 Small, image-only', 'Depth Anything 3 Small, camera-conditioned'],
    coordinateFrame:
      'Source pixel grid per view. Conditioning cameras are expressed in the caller’s input frame. In both routes the camera decoder predicts OpenCV world-to-camera extrinsics in the model’s relative frame. Depth and predicted translation share the model’s relative scale. Align the predictions to surveyed or otherwise metric geometry before metric use.',
    bands: {image: RGB_BANDS},
    input: [
      {
        port: 'image',
        dtype: 'float32',
        sampleRange: [0, 1],
        shape: 'Three planar bands over [view, row, column]'
      }
    ],
    output: [
      {port: 'depth', dtype: 'float32', shape: '[view, row, column], relative camera-space Z'},
      {port: 'confidence', dtype: 'float32', shape: '[view, row, column]'},
      {port: 'validity', dtype: 'uint32', shape: '[view, row, column]', optional: true},
      {
        port: 'extrinsics',
        dtype: 'float32',
        shape: '[view, 3, 4] predicted world-to-camera matrices in the model’s relative frame'
      },
      {
        port: 'intrinsics',
        dtype: 'float32',
        shape: '[view, 3, 3] camera matrices in source pixels'
      },
      {port: 'status.complete', dtype: 'uint32', shape: 'One whole-scene certificate'}
    ],
    routes: {
      conditioned: {
        selector:
          'Supply cameraConditioning with zero-skew pinhole intrinsics, rigid OpenCV extrinsics and extrinsicDirection (world-to-camera or camera-to-world). A masked camera uses a learned token and its image still participates.',
        input: [
          {
            port: 'cameraConditioning.intrinsics',
            dtype: 'float32',
            shape: 'CPU [view, 3, 3] matrices on the processed grid'
          },
          {
            port: 'cameraConditioning.extrinsics',
            dtype: 'float32',
            shape: 'CPU [view, 3, 4] matrices in the supplied model frame'
          },
          {
            port: 'cameraConditioning.mask',
            dtype: 'uint32',
            shape: 'CPU [view], nonzero supplies a camera',
            optional: true
          },
          {
            port: 'cameraPoseParameters',
            dtype: 'float32',
            shape:
              '[enabled view, 9] from packMultiviewDepthCameraPoses in input order. Mutable and allowed only when at least one view is enabled.',
            wordOrder: [
              'centerX',
              'centerY',
              'centerZ',
              'quaternionX',
              'quaternionY',
              'quaternionZ',
              'quaternionW',
              'verticalFovRadians',
              'horizontalFovRadians'
            ],
            optional: true
          }
        ],
        output: []
      }
    },
    weights: {
      binding: 'float32-shards',
      checkpointFormat: 'safetensors',
      layout:
        'Ordered float32 shards from getMultiviewDepthWeightLayout using the same maximumShardBytes. Camera conditioning requires includeCameraEncoder and its additional shards.'
    },
    shapeLimits: {
      'grid.width': [MULTIVIEW_DEPTH_PATCH_SIZE, MULTIVIEW_DEPTH_MAXIMUM_AXIS],
      'grid.height': [MULTIVIEW_DEPTH_PATCH_SIZE, MULTIVIEW_DEPTH_MAXIMUM_AXIS],
      viewCount: [1, MULTIVIEW_DEPTH_MAXIMUM_VIEWS]
    },
    shapeRequirements: 'Both axes must be multiples of 14 and all views share those dimensions.',
    memory: {
      defaultWeightShardBytes: MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
      checks:
        'Construction checks the actual aligned weight bindings and planned allocations against device limits.'
    }
  },
  GPUImageGeometryEstimate: {
    task: 'Monocular metric geometry',
    variants: ['MoGe-2 ViT-S with normals'],
    coordinateFrame:
      'Pixel-aligned samples of camera-space metric points, depth and normals. No projected CRS is inferred.',
    bands: {image: RGB_BANDS},
    input: [{port: 'image', dtype: 'float32', shape: 'Three planar RGB bands over grid'}],
    output: [
      {port: 'pointMap', dtype: 'float32x3', shape: '[row, column]'},
      {port: 'normals', dtype: 'float32x3', shape: '[row, column]'},
      {port: 'depth', dtype: 'float32', shape: '[row, column]'},
      {port: 'validity', dtype: 'uint32', shape: '[row, column]'},
      {port: 'fieldOfView', dtype: 'float32x2', shape: 'One pair for the camera'},
      {port: 'cameraBoundary', dtype: 'uint32', shape: 'One camera boundary diagnostic'}
    ],
    weights: {
      binding: 'float32-shards',
      layout: 'Ordered float32 buffers and the matching ImageGeometryWeightLayout.'
    },
    shapeLimits: {
      'grid.width': [1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE],
      'grid.height': [1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE],
      tokenBudget: [1, IMAGE_GEOMETRY_MAXIMUM_TOKENS],
      'tokenBudget rounded patch count': [1, 4096],
      maximumIterations: [0, IMAGE_GEOMETRY_MAXIMUM_ITERATIONS]
    },
    shapeRequirements:
      'The source grid and token budget determine a rounded patch grid. The rounded grid is checked separately from tokenBudget.',
    memory: {
      defaultWeightShardBytes: IMAGE_GEOMETRY_WEIGHT_SHARD_BYTES,
      checks:
        'Construction checks weight bindings and activation allocations against device limits. Reports weightByteLength, peakActivationByteLength and largestStorageBindingByteLength.'
    }
  },
  GPUImageFeatureMatch: {
    task: 'Sparse image features, matching and optional affine fitting',
    variants: ['XFeat'],
    coordinateFrame:
      'Zero-based column then row coordinates on each original pixel-center lattice.',
    bands: {rgb: RGB_BANDS, grayscale: ['gray']},
    input: [
      {
        port: 'first.bands',
        dtype: 'float32',
        shape: 'One gray or three planar RGB bands in [0, 1]'
      },
      {
        port: 'second.bands',
        dtype: 'float32',
        shape: 'One gray or three planar RGB bands in [0, 1]'
      },
      {
        port: 'parameters',
        dtype: 'float32',
        shape: 'Packed runtime matcher and affine-fit controls'
      }
    ],
    output: [
      {port: 'first.coordinates', dtype: 'float32', shape: '[keypoint, column/row]'},
      {port: 'second.coordinates', dtype: 'float32', shape: '[keypoint, column/row]'},
      {port: 'first.descriptors', dtype: 'float32', shape: '[keypoint, 64]'},
      {port: 'second.descriptors', dtype: 'float32', shape: '[keypoint, 64]'},
      {port: 'first.scores', dtype: 'float32', shape: '[keypoint]'},
      {port: 'second.scores', dtype: 'float32', shape: '[keypoint]'},
      {port: 'first.validity', dtype: 'uint32', shape: '[keypoint]'},
      {port: 'second.validity', dtype: 'uint32', shape: '[keypoint]'},
      ...compactStatus('first.status', 'first-image keypoint'),
      ...compactStatus('second.status', 'second-image keypoint'),
      {
        port: 'first.status.invalidCount',
        dtype: 'uint32',
        shape: 'One invalid detection input count for the first image',
        optional: true
      },
      {
        port: 'second.status.invalidCount',
        dtype: 'uint32',
        shape: 'One invalid detection input count for the second image',
        optional: true
      },
      {port: 'matches.leftRows', dtype: 'uint32', shape: 'First-image keypoint row per match'},
      {
        port: 'matches.rightRows',
        dtype: 'uint32',
        shape: 'Second-image keypoint row per match'
      },
      {port: 'matches.scores', dtype: 'float32', shape: 'One score per match'},
      ...compactStatus('matches.status', 'thresholded selected-feature mutual pair'),
      {
        port: 'matches.status.complete',
        dtype: 'uint32',
        shape:
          'One certificate for the matched pairs among selected features, with usable controls and images and no pair overflow',
        optional: true
      }
    ],
    routes: {
      affine: {
        selector:
          'Supply maximumIterations together with output.affine to fit the first-to-second transform.',
        input: [],
        output: [
          {
            port: 'affine.coefficients',
            dtype: 'float32',
            shape: 'Six row-major affine coefficients'
          },
          {
            port: 'affine.inlierCount',
            dtype: 'uint32',
            shape: 'One winning hypothesis inlier count'
          },
          {
            port: 'affine.validity',
            dtype: 'uint32',
            shape: 'One flag for a finite fit with at least three inliers'
          },
          {
            port: 'affine.status.iterationCount',
            dtype: 'uint32',
            shape: 'One count of evaluated hypotheses'
          },
          {port: 'affine.status.converged', dtype: 'uint32', shape: 'One fit convergence flag'},
          {
            port: 'affine.status.iterationLimitReached',
            dtype: 'uint32',
            shape: 'One hypothesis budget flag'
          },
          {
            port: 'affine.status.approximation',
            dtype: 'uint32',
            shape: 'One sampled affine estimate flag'
          }
        ]
      }
    },
    livePrefix: {
      first: 'first.status.count',
      second: 'second.status.count',
      matches: 'matches.status.count'
    },
    weights: {
      binding: 'float32-shards',
      layout: 'Caller XFeat checkpoint shards and matching XFeatWeightLayout.'
    },
    shapeLimits: {
      'first.grid.width': [XFEAT_IMAGE_ALIGNMENT, MAXIMUM_XFEAT_IMAGE_AXIS],
      'first.grid.height': [XFEAT_IMAGE_ALIGNMENT, MAXIMUM_XFEAT_IMAGE_AXIS],
      'second.grid.width': [XFEAT_IMAGE_ALIGNMENT, MAXIMUM_XFEAT_IMAGE_AXIS],
      'second.grid.height': [XFEAT_IMAGE_ALIGNMENT, MAXIMUM_XFEAT_IMAGE_AXIS],
      keypointCount: [1, MAXIMUM_XFEAT_KEYPOINT_COUNT],
      maximumIterations: [1, MAXIMUM_XFEAT_AFFINE_HYPOTHESES]
    },
    shapeRequirements:
      'Inference rounds each axis down to a multiple of 32. Each image has keypointCount rows of capacity, with counts scoped to positive reliability-weighted detections. Match capacity is 1 through keypointCount and all match columns have that length. Read each live prefix using its own count and check keypoint validity before using descriptors.',
    memory: {
      checks:
        'Graph preflight checks planned binding lengths including weights and scratch. The contributor exposes estimatedPeakActivationByteLength.'
    }
  },
  GPUImageObjectDetection: {
    task: 'Object detection',
    variants: ['RF-DETR Nano', 'RF-DETR Small'],
    coordinateFrame:
      'Boxes are clipped in image space and published as planar envelopes using the affine in the per-frame parameters.',
    bands: {image: RGB_BANDS},
    input: [
      {port: 'image', dtype: 'float32', shape: 'Three planar RGB bands in [0, 1]'},
      {
        port: 'parameters',
        dtype: 'float32',
        shape:
          'Exactly seven floats from getGPUImageObjectDetectionParameterValues. Threshold and affine may change on each submission.',
        wordOrder: ['threshold', 'a', 'b', 'c', 'd', 'e', 'f']
      }
    ],
    output: [
      {
        port: 'boxes',
        dtype: 'float32x4',
        shape: '[minimumX, minimumY, maximumX, maximumY] per detection'
      },
      {
        port: 'pixelBoxes',
        dtype: 'float32x4',
        shape: 'Clipped [left, top, right, bottom] in original tile pixels, aligned with boxes',
        optional: true
      },
      {
        port: 'scores',
        dtype: 'float32',
        shape: 'Descending sigmoid probability per detection'
      },
      {port: 'classIds', dtype: 'uint32', shape: 'Checkpoint class column per detection'},
      {port: 'queryIds', dtype: 'uint32', shape: 'Zero-based decoder query per detection'},
      ...compactStatus('status', 'post-filter detection'),
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for a usable frame with no overflow or invalid detections'
      },
      {
        port: 'status.invalidCount',
        dtype: 'uint32',
        shape: 'One count of invalid detection rows rejected during publication'
      }
    ],
    livePrefix: {detections: 'status.count'},
    weights: {
      binding: 'float32-shards',
      layout:
        'Model- and class-count-specific ordered float32 shards. Use the same maximumBufferBytes as the packer.'
    },
    shapeLimits: {
      classCount: [1, IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT],
      'output.boxes capacity': [1, 300]
    },
    shapeRequirements:
      'One square tile, exactly 384 for Nano or 512 for Small. Selects the 300 best query/class pairs before filtering. All detection columns share boxes.length and are readable on [0, status.count).',
    memory: {
      defaultWeightShardBytes: IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES,
      checks:
        'Construction checks device storage binding and buffer limits for caller views and planned scratch.'
    }
  },
  GPUDFineObjectDetectionHead: {
    task: 'Object detection',
    variants: ['D-FINE Nano head', 'D-FINE Small head'],
    coordinateFrame:
      'Encoder references are normalized to the tile. Boxes are clipped in tile space and published as planar envelopes using the per-frame affine.',
    bands: {},
    input: [
      {
        port: 'decoderQueries',
        dtype: 'float32',
        shape:
          'Three row-major [300, hiddenWidth] views in decoder-layer order. Width is 128 for Nano or 256 for Small.'
      },
      {
        port: 'referenceBoxes',
        dtype: 'float32',
        shape: 'One row-major [300, 4] sigmoid encoder-reference view with the same query order.',
        sampleRange: [0, 1],
        wordOrder: ['centerX', 'centerY', 'width', 'height']
      },
      {
        port: 'parameters',
        dtype: 'float32',
        shape:
          'Seven words from getGPUImageObjectDetectionParameterValues. Threshold and affine may change on replay.',
        wordOrder: ['threshold', 'a', 'b', 'c', 'd', 'e', 'f']
      }
    ],
    output: [
      {port: 'boxes', dtype: 'float32x4', shape: '[minimumX, minimumY, maximumX, maximumY]'},
      {
        port: 'pixelBoxes',
        dtype: 'float32x4',
        shape: 'Clipped [left, top, right, bottom] in original tile pixels, aligned with boxes',
        optional: true
      },
      {port: 'scores', dtype: 'float32', shape: 'Descending sigmoid score per detection'},
      {port: 'classIds', dtype: 'uint32', shape: 'Zero-based class column per detection'},
      {port: 'queryIds', dtype: 'uint32', shape: 'Zero-based decoder query per detection'},
      ...compactStatus('status', 'post-filter detection'),
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One flag for a valid frame with no invalid queries or capacity overflow'
      },
      {
        port: 'status.invalidCount',
        dtype: 'uint32',
        shape: 'One count of unusable query rows when the frame is valid'
      }
    ],
    livePrefix: {detections: 'status.count'},
    weights: {
      binding: 'float32-shards',
      layout:
        'Ordered caller-packed shards from getDFineObjectDetectionHeadWeightLayout with 256-byte tensor starts and dense matrices in [input, output] order.'
    },
    shapeLimits: {
      'grid.width': [640, 640],
      'grid.height': [640, 640],
      classCount: [1, IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT],
      'output.boxes capacity': [1, 300]
    },
    shapeRequirements:
      'Three decoder layers, 300 queries and 33 bins per side. Ranks the top 300 query/class pairs before clipping and score filtering. Each detection column shares boxes.length and is readable below status.count.',
    memory: {
      defaultWeightShardBytes: DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES,
      checks:
        'Each tensor must fit its shard limit. The largest planned scratch binding is at most 512 KiB. Construction checks device buffer, binding, workgroup and dispatch limits.'
    }
  }
} as const satisfies ModelCatalogDefinitions;
