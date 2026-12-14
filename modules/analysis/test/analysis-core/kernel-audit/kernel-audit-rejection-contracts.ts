// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS} from '../../gpu-raster/quality-mask/raster-quality-mask-kernel-audit';

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/**
 * VAL-12/13: explicit refusal boundaries and structured-field fixtures. Integer maxima and
 * received counts are the rejection builders' supplied dimensions/products, not GPU results.
 * Keep the original independent message/limit tables as a second check of these expectations.
 * REQUIREMENT's legacy boolean/English details are pinned until producers supply richer fields.
 */
export const KERNEL_AUDIT_REJECTION_CONTRACTS = {
  'GPURasterMapDisagreement radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radius',
      received: 9,
      expected: {minimum: 1, maximum: 8},
      id: 'raster-map-disagreement',
      contributor: 'raster-map-disagreement'
    }
  },
  'GPURasterMapDisagreement one cell above the storage binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell plane',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'tile the input grid'
      },
      id: 'raster-map-disagreement',
      contributor: 'raster-map-disagreement'
    }
  },
  'GPURasterPenmanMonteith one cell above the storage binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell plane',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'tile the input grid'
      },
      id: 'raster-penman-monteith',
      contributor: 'raster-penman-monteith'
    }
  },
  'GPUEmbeddingMixture row count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowCount',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'embedding-mixture',
      contributor: 'embedding-mixture'
    }
  },
  'GPUEmbeddingMixture dimensions above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'dimensions',
      received: 129,
      expected: {minimum: 1, maximum: 128},
      id: 'embedding-mixture',
      contributor: 'embedding-mixture'
    }
  },
  'GPUEmbeddingMixture component count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'componentCount',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'embedding-mixture',
      contributor: 'embedding-mixture'
    }
  },
  'GPUEmbeddingMixture iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 65,
      expected: {minimum: 0, maximum: 64},
      id: 'embedding-mixture',
      contributor: 'embedding-mixture'
    }
  },
  'GPUEmbeddingMixture sweep terms above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowCount * dimensions * componentCount',
      received: 16779264,
      expected: {minimum: 1, maximum: 16777216},
      id: 'embedding-mixture',
      contributor: 'embedding-mixture'
    }
  },
  'addLocalFrameRecipe inverse rectangle beyond the nearby pole radius': {
    phase: 'declaration'
  },
  'addShorelineChangeRecipe baseline BVH leaf capacity is not a power of two': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'baselineLeafCapacity',
      received: 3,
      expected: {minimum: 1, maximum: 2147483648, powerOfTwo: true},
      id: 'shoreline-change',
      contributor: 'shoreline-change'
    }
  },
  'GPUTrafficAssignment path length above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumPathLength',
      received: 1025,
      expected: {minimum: 0, maximum: 1024},
      id: 'traffic-assignment',
      contributor: 'traffic-assignment'
    }
  },
  'GPUPolygonAttributeBurn zone raster shorter than the grid': {
    phase: 'construction'
  },
  'GPUPolygonAttributeBurn crossing capacity below the minimum': {
    phase: 'construction'
  },
  'GPUColumnCorrelation columns above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columnCount',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'column-correlation',
      contributor: 'column-correlation'
    }
  },
  'GPUColumnCorrelation rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowCount (values.length / columnCount)',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'column-correlation',
      contributor: 'column-correlation'
    }
  },
  'GPUColumnPCA columns above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columnCount',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'column-pca',
      contributor: 'column-pca'
    }
  },
  'GPUColumnPCA rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowCount (values.length / columnCount)',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'column-pca',
      contributor: 'column-pca'
    }
  },
  'GPUColumnPCA components above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'componentCount',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'column-pca',
      contributor: 'column-pca'
    }
  },
  'GPUColumnPCA sweeps above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'column-pca',
      contributor: 'column-pca'
    }
  },
  'GPUFacilityScenarioEvaluation demand terms above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'decisionCount * scenarioCount * scenario.demandCount',
      received: 1114112,
      expected: {maximum: 1048576},
      id: 'facility-scenario-evaluation',
      contributor: 'facility-scenario-evaluation'
    }
  },
  'GPUFacilityScenarioEvaluation input completeness status above one row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.status.inputIncomplete',
      received: 2,
      expected: {rows: 1},
      id: 'facility-scenario-evaluation',
      contributor: 'facility-scenario-evaluation'
    }
  },
  'GPUSpatialInterferenceSensitivity configuration count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'configurations length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'spatial-interference-sensitivity',
      contributor: 'spatial-interference-sensitivity'
    }
  },
  'GPUProgressiveDensity grid cells above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'gridSize[0] * gridSize[1]',
      received: 16781312,
      expected: {maximum: 16777216},
      id: 'progressive-density',
      contributor: 'progressive-density'
    }
  },
  'GPUProgressiveDensity parameter view shorter than three words': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 2,
      expected: {rows: 3},
      id: 'progressive-density',
      contributor: 'progressive-density'
    }
  },
  'GPUObjectBoxes3D object count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'objectCount',
      received: 257,
      expected: {maximum: 256},
      id: 'gpu-object-boxes-3d',
      contributor: 'gpu-object-boxes-3d'
    }
  },
  'GPUObjectBoxes3D pixel count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width * grid.height',
      received: 2099200,
      expected: {maximum: 2097152},
      id: 'gpu-object-boxes-3d',
      contributor: 'gpu-object-boxes-3d'
    }
  },
  'GPUObjectRelations object count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'boxes object count',
      received: 129,
      expected: {maximum: 128, source: 'GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT'},
      id: 'gpu-object-relations',
      contributor: 'gpu-object-relations'
    }
  },
  'GPUObjectTracks3D frame count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frameCount',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'gpu-object-tracks-3d',
      contributor: 'gpu-object-tracks-3d'
    }
  },
  'GPUObjectTracks3D sample count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'labels.length + pointTracks.queryCount × frameCount',
      received: 4194560,
      expected: {maximum: 4194304},
      id: 'gpu-object-tracks-3d',
      contributor: 'gpu-object-tracks-3d'
    }
  },
  'GPUObjectBoxTransform merge count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'objectCount with merge enabled',
      received: 257,
      expected: {maximum: 256},
      id: 'gpu-object-box-transform',
      contributor: 'gpu-object-box-transform'
    }
  },
  'GPUMultiCameraAssociation track capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'trackCapacity',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'multi-camera-association',
      contributor: 'multi-camera-association'
    }
  },
  'GPUPointAttributeSample search radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'searchRadius',
      received: 9,
      expected: {minimum: 0, maximum: 8},
      id: 'point-attribute-sample',
      contributor: 'point-attribute-sample'
    }
  },
  'GPUCrossViewPointQuery first grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'firstGrid.width',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'cross-view-point-query',
      contributor: 'cross-view-point-query'
    }
  },
  'GPUCrossViewPointQuery query count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'queryPixels length',
      received: 1048577,
      expected: {minimum: 1, maximum: 1048576},
      id: 'cross-view-point-query',
      contributor: 'cross-view-point-query'
    }
  },
  'GPUCrossViewPointQuery provenance without second depth validity': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'secondDepthPropagatedFraction',
      received: false,
      expected: 'secondDepthPropagatedFraction requires secondDepth.validity',
      id: 'cross-view-point-query',
      contributor: 'cross-view-point-query'
    }
  },
  'GPUEpipolarFeatureSearch step count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumSteps',
      received: 129,
      expected: {minimum: 2, maximum: 128},
      id: 'epipolar-feature-search',
      contributor: 'epipolar-feature-search'
    }
  },
  'GPUDepthReprojection grid axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'depth-reprojection',
      contributor: 'depth-reprojection'
    }
  },
  'GPUDepthReprojection grid pixel count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 8392704,
      expected: {minimum: 1, maximum: 8388608},
      id: 'depth-reprojection',
      contributor: 'depth-reprojection'
    }
  },
  'GPUDepthReprojection fill radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fillRadius',
      received: 5,
      expected: {minimum: 0, maximum: 4},
      id: 'depth-reprojection',
      contributor: 'depth-reprojection'
    }
  },
  'GPUDepthUnprojection distortion iterations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'depth-unprojection',
      contributor: 'depth-unprojection'
    }
  },
  'GPUPoseGraphOptimization edge count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'edgeCount',
      received: 8193,
      expected: {minimum: 1, maximum: 8192},
      id: 'pose-graph-optimization',
      contributor: 'pose-graph-optimization'
    }
  },
  'GPUPoseGraphOptimization linear iterations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumLinearIterations',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'pose-graph-optimization',
      contributor: 'pose-graph-optimization'
    }
  },
  'GPUPoseRecordConvert pose count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'poseCount',
      received: 2796203,
      expected: {minimum: 0, maximum: 2796202},
      id: 'pose-record-convert',
      contributor: 'pose-record-convert'
    }
  },
  'GPUNeuralKeyValueCache append count above cache capacity': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tokenCount',
      received: 258,
      expected: {minimum: 1, maximum: 257},
      id: 'neural-key-value-cache',
      contributor: 'neural-key-value-cache'
    }
  },
  'GPUNeuralDecodeAttention query head count not divisible by cache heads': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'queryHeadCount',
      received: false,
      expected: 'queryHeadCount must be a multiple of cache.keyValueHeadCount',
      id: 'neural-decode-attention',
      contributor: 'neural-decode-attention'
    }
  },
  'GPUNeuralMatVec biased input width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'inputWidth',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'neural-mat-vec',
      contributor: 'neural-mat-vec'
    }
  },
  'GPUNeuralRMSNorm channel width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'neural-rms-norm',
      contributor: 'neural-rms-norm'
    }
  },
  'GPUNeuralSwiGLU up projection one row short': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'up',
      received: 33554431,
      expected: {rows: 33554432},
      id: 'neural-swi-glu',
      contributor: 'neural-swi-glu'
    }
  },
  'GPUNeuralTokenSampling vocabulary above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'vocabularySize',
      received: 262145,
      expected: {minimum: 1, maximum: 262144},
      id: 'neural-token-sampling',
      contributor: 'neural-token-sampling'
    }
  },
  'GPUSmolVLM released model initial budget above the command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumNewTokens for this prompt and tile configuration',
      received: 32,
      expected: {minimum: 1, maximum: 12},
      id: 'smolvlm',
      contributor: 'smolvlm'
    }
  },
  'GPUSmolVLM wrong prepared image tensor format': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'tiles[0].tensor',
      received: false,
      expected: 'tiles[0].tensor must supply packed float32 NCHW pixels',
      id: 'smolvlm',
      contributor: 'smolvlm'
    }
  },
  'GPUFlorence2 image axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'imageSize',
      received: 769,
      expected: {minimum: 1, maximum: 768},
      id: 'florence2',
      contributor: 'florence2'
    }
  },
  'GPUTextPointing proposal count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'detections.pixelBoxes.length',
      received: 301,
      expected: {minimum: 0, maximum: 300},
      id: 'text-pointing',
      contributor: 'text-pointing'
    }
  },
  'GPUObjectPropagation object count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'objectCount',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'object-propagation',
      contributor: 'object-propagation'
    }
  },
  'GPUObjectPropagation pixel count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 2099200,
      expected: {maximum: 2097152},
      id: 'object-propagation',
      contributor: 'object-propagation'
    }
  },
  'GPUDepthScaleConsistency affine sample count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'affine reference sample count',
      received: 257,
      expected: {minimum: 3, maximum: 256},
      id: 'depth-scale-consistency',
      contributor: 'depth-scale-consistency'
    }
  },
  'GPUDepthScaleConsistency scale-only sample count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'reference sample count',
      received: 1048577,
      expected: {minimum: 1, maximum: 1048576},
      id: 'depth-scale-consistency',
      contributor: 'depth-scale-consistency'
    }
  },
  'GPUVideoFrameTensor frame stamp without identity destination': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'frameStamp',
      received: false,
      expected: 'frameStamp and output.frameIdentity must be supplied together',
      id: 'video-frame-tensor',
      contributor: 'video-frame-tensor'
    }
  },
  'GPUCameraRigFrames camera count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'cameras.length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'camera-rig-frames',
      contributor: 'camera-rig-frames'
    }
  },
  'GPUPerceptionMetrics compact prediction count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'compactPrediction.points.length',
      received: 301,
      expected: {minimum: 0, maximum: 300},
      id: 'perception-metrics',
      contributor: 'perception-metrics'
    }
  },
  'GPUDepthTSDFFusion image width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'image.width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192},
      id: 'depth-tsdf-fusion',
      contributor: 'depth-tsdf-fusion'
    }
  },
  'GPUTSDFESDF radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumDistanceInVoxels',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'tsdf-esdf',
      contributor: 'tsdf-esdf'
    }
  },
  'GPUPlaceRecognition keyframe capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'database.capacity',
      received: 2049,
      expected: {minimum: 1, maximum: 2048},
      id: 'place-recognition',
      contributor: 'place-recognition'
    }
  },
  'GPURigExtrinsicCalibration camera count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'cameraCount',
      received: 7,
      expected: {minimum: 2, maximum: 6},
      id: 'rig-extrinsic-calibration',
      contributor: 'rig-extrinsic-calibration'
    }
  },
  'GPURigExtrinsicCalibration observation count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observations.length',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'rig-extrinsic-calibration',
      contributor: 'rig-extrinsic-calibration'
    }
  },
  'GPURigExtrinsicCalibration match count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observations[0].matches.leftRows.length',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'rig-extrinsic-calibration',
      contributor: 'rig-extrinsic-calibration'
    }
  },
  'GPUBirdsEyeViewFusion class count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'classCount',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'birds-eye-view-fusion',
      contributor: 'birds-eye-view-fusion'
    }
  },
  'GPUDepthScaleConsistency grid axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'depth-scale-consistency',
      contributor: 'depth-scale-consistency'
    }
  },
  'GPUEpipolarFeatureSearch short per-query line view': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'epipolarLines',
      received: 4,
      expected: {rows: 5},
      id: 'epipolar-feature-search',
      contributor: 'epipolar-feature-search'
    }
  },
  'GPUPlaceRecognition patch count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'patchCount',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'place-recognition',
      contributor: 'place-recognition'
    }
  },
  'GPUPlaceRecognition embedding width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'embeddingWidth',
      received: 1025,
      expected: {minimum: 1, maximum: 1024},
      id: 'place-recognition',
      contributor: 'place-recognition'
    }
  },
  'GPUPlaceRecognition result count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.ids length',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'place-recognition',
      contributor: 'place-recognition'
    }
  },
  'GPURigExtrinsicCalibration views from a different graph': {phase: 'declaration'},
  ...RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS,
  'GPUNetworkNearestPOIs POI rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'poiNodes rows',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'network-nearest-pois',
      contributor: 'network-nearest-pois'
    }
  },
  'GPUNetworkNearestPOIs rank slots above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighborCount',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'network-nearest-pois',
      contributor: 'network-nearest-pois'
    }
  },
  'GPUNetworkNearestPOIs query batches above the command budget': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 41202,
      expected: {maximum: 32768},
      id: 'network-nearest-pois',
      contributor: 'network-nearest-pois'
    }
  },
  'GPUStreetStatistics endpoint distances shorter than segment lengths': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'segmentEndpointDistances',
      received: 9,
      expected: {rows: 10},
      id: 'street-statistics',
      contributor: 'street-statistics'
    }
  },
  'GPUStreetSimplification chain offsets missing terminal row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.chainOffsets',
      received: 3,
      expected: {rows: 4},
      id: 'street-simplification',
      contributor: 'street-simplification'
    }
  },
  'GPUStreetTurnAngles signed angles shorter than turn pairs': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.signedAngles',
      received: 3,
      expected: {rows: 4},
      id: 'street-turn-angles',
      contributor: 'street-turn-angles'
    }
  },
  'GPUAdaptiveS2PredicateFilter crossing row count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowCount',
      received: 262145,
      expected: {minimum: 1, maximum: 262144},
      id: 'adaptive-s2-predicate-filter',
      contributor: 'adaptive-s2-predicate-filter'
    }
  },
  'GPUAdaptiveS2PredicateFilter aligned fourth binding above the device limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fourth chunk 0',
      received: 40,
      expected: {
        maximum: 36,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'adaptive-s2-predicate-filter',
      contributor: 'adaptive-s2-predicate-filter'
    }
  },
  'GPURasterPrithviEncoder acquisition count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frames.length',
      received: 5,
      expected: {minimum: 1, maximum: 4},
      id: 'raster-prithvi-encoder',
      contributor: 'raster-prithvi-encoder'
    }
  },
  'GPURasterPrithviEncoder grid axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'grid',
      received: false,
      expected: 'grid width and height must be multiples of 16 in [16, 224]',
      id: 'raster-prithvi-encoder',
      contributor: 'raster-prithvi-encoder'
    }
  },
  'GPUMeanRadiantTemperature approximation status above one row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.status.approximation',
      received: 2,
      expected: {rows: 1},
      id: 'mean-radiant-temperature',
      contributor: 'mean-radiant-temperature'
    }
  },
  'GPUAccessibilityInverse facilities above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'initialFacilities.length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'accessibility-inverse',
      contributor: 'accessibility-inverse'
    }
  },
  'GPUAccessibilityInverse observations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 16385,
      expected: {minimum: 1, maximum: 16384},
      id: 'accessibility-inverse',
      contributor: 'accessibility-inverse'
    }
  },
  'GPUAccessibilityInverse iterations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 513,
      expected: {minimum: 0, maximum: 512},
      id: 'accessibility-inverse',
      contributor: 'accessibility-inverse'
    }
  },
  'GPUTensorFieldStreetTracing basis row count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'basis row count (eight float32 words per row)',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'tensor-street-tracing',
      contributor: 'tensor-street-tracing'
    }
  },
  'GPUTensorFieldStreetTracing pruning rounds above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'tensor-street-tracing',
      contributor: 'tensor-street-tracing'
    }
  },
  'GPUEmbeddingFewShotClassifier edit capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'editCapacity',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'embedding-few-shot-classifier',
      contributor: 'embedding-few-shot-classifier'
    }
  },
  'GPUEmbeddingFewShotClassifier kNN search work above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pixelCount times labelCapacity times dimensions',
      received: 285212672,
      expected: {maximum: 268435456},
      id: 'embedding-few-shot-classifier',
      contributor: 'embedding-few-shot-classifier'
    }
  },
  'addPromptExtractionRecipe grid cell count above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 263168,
      expected: {minimum: 1, maximum: 262144},
      id: 'prompt-extraction',
      contributor: 'prompt-extraction'
    }
  },
  'addPromptExtractionRecipe point count above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pointCount',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'prompt-extraction',
      contributor: 'prompt-extraction'
    }
  },
  'addPromptExtractionRecipe prompt view shorter than the declared shape': {
    phase: 'declaration',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 101,
      expected: {rows: 102},
      id: 'prompt-extraction',
      contributor: 'prompt-extraction'
    }
  },
  'addRasterObjectClassificationRecipe band count above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'bands.length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'raster-object-classification',
      contributor: 'raster-object-classification'
    }
  },
  'GPUTinyCLIPEncoder text context above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tower.contextLength',
      received: 78,
      expected: {minimum: 2, maximum: 77},
      id: 'tinyclip-encoder',
      contributor: 'tinyclip-encoder'
    }
  },
  'GPUTinyCLIPDetectionSelection detector capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'detections.boxes.length',
      received: 9,
      expected: {minimum: 1, maximum: 8},
      id: 'tinyclip-detection-selection',
      contributor: 'tinyclip-detection-selection'
    }
  },
  'GPUTinyCLIPDetectionSelection pixel box view shorter than the declared shape': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'detections.pixelBoxes',
      received: 7,
      expected: {rows: 8},
      id: 'tinyclip-detection-selection',
      contributor: 'tinyclip-detection-selection'
    }
  },
  'addTinyCLIPPromptExtractionRecipe total prompt slots above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'total prompt slots',
      received: 9,
      expected: {minimum: 1, maximum: 8},
      id: 'tinyclip-grounding-audit',
      contributor: 'tinyclip-grounding-audit'
    }
  },
  'GPUCertifiedDecision threshold rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'parameters.length / 4 (threshold row count)',
      received: 4_194_305,
      expected: {minimum: 0, maximum: 4_194_304},
      id: 'certified-decision',
      contributor: 'certified-decision'
    }
  },
  'GPUPoseLeastSquares batchCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'batchCount',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'pose-least-squares',
      contributor: 'pose-least-squares'
    }
  },
  'GPUPoseLeastSquares observationCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observationCount',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'pose-least-squares',
      contributor: 'pose-least-squares'
    }
  },
  'GPUParticleFilterLocalization particle count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'particleCount',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'particle-filter-localization',
      contributor: 'GPUParticleFilterLocalization'
    }
  },
  'GPUParticleFilterLocalization occupancy cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observation.grid.width * height',
      received: 16_777_217,
      expected: {minimum: 1, maximum: 16_777_216},
      id: 'particle-filter-localization',
      contributor: 'GPUParticleFilterLocalization'
    }
  },
  'GPUKrigingVarianceReduction observation count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observationPositions.length',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'kriging-variance-reduction',
      contributor: 'kriging-variance-reduction'
    }
  },
  'GPUKrigingVarianceReduction candidate count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidatePositions.length',
      received: 129,
      expected: {minimum: 1, maximum: 128},
      id: 'kriging-variance-reduction',
      contributor: 'kriging-variance-reduction'
    }
  },
  'GPUKrigingVarianceReduction target count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targetPositions.length',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'kriging-variance-reduction',
      contributor: 'kriging-variance-reduction'
    }
  },
  'GPUKrigingVarianceReduction pick budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'kriging-variance-reduction',
      contributor: 'kriging-variance-reduction'
    }
  },
  'GPUKrigingMutualInformation observation count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observationPositions.length',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'kriging-mutual-information',
      contributor: 'kriging-mutual-information'
    }
  },
  'GPUKrigingMutualInformation candidate count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidatePositions.length',
      received: 129,
      expected: {minimum: 1, maximum: 128},
      id: 'kriging-mutual-information',
      contributor: 'kriging-mutual-information'
    }
  },
  'GPUKrigingMutualInformation target count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targetPositions.length',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'kriging-mutual-information',
      contributor: 'kriging-mutual-information'
    }
  },
  'GPUKrigingMutualInformation pick budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'kriging-mutual-information',
      contributor: 'kriging-mutual-information'
    }
  },
  'GPUIndicatorKriging threshold count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'thresholds.length',
      received: 16,
      expected: {minimum: 1, maximum: 15},
      id: 'indicator-kriging',
      contributor: 'indicator-kriging'
    }
  },
  'GPUIndicatorKriging neighbor count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighborCount',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'indicator-kriging',
      contributor: 'indicator-kriging'
    }
  },
  'GPUCrowdSimulation one time step above the maximum graph horizon': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumSteps',
      received: 17,
      expected: {minimum: 0, maximum: 16},
      id: 'crowd-simulation',
      contributor: 'crowd-simulation'
    }
  },
  'GPUMPPIController one step above the maximum horizon': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'stepCount',
      received: 129,
      expected: {minimum: 1, maximum: 128},
      id: 'mppi-controller',
      contributor: 'mppi-controller'
    }
  },
  'GPUMPPIController one rollout above the maximum batch': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rolloutCount',
      received: 8193,
      expected: {minimum: 1, maximum: 8192},
      id: 'mppi-controller',
      contributor: 'mppi-controller'
    }
  },
  'GPUMPPIController contribution scratch one byte above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'contribution scratch',
      received: 8486912,
      expected: {
        maximum: 8486911,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce stepCount or rolloutCount'
      },
      id: 'mppi-controller',
      contributor: 'mppi-controller'
    }
  },
  'GPURasterSceneFlow grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192},
      id: 'raster-scene-flow',
      contributor: 'raster-scene-flow'
    }
  },
  'GPURasterSceneFlow grid pixel count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 8396800,
      expected: {minimum: 1, maximum: 8388608},
      id: 'raster-scene-flow',
      contributor: 'raster-scene-flow'
    }
  },
  'GPURasterTrainingSamples patch radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'patchRadius',
      received: 8,
      expected: {minimum: 0, maximum: 7},
      id: 'raster-training-samples',
      contributor: 'GPURasterTrainingSamples'
    }
  },
  'GPURasterTrainingFold bin count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binning.binCount',
      received: 33,
      expected: {minimum: 2, maximum: 32},
      id: 'raster-training-fold',
      contributor: 'raster-training-fold'
    }
  },
  'GPUVideoPointTracking model axis is not a multiple of sixteen': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'initialGrid.width',
      received: false,
      expected: 'initialGrid.width must be a multiple of 16',
      id: 'video-point-tracking',
      contributor: 'video-point-tracking'
    }
  },
  'GPUVideoPointTracking round budget above the configured schedule': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 5,
      expected: {minimum: 0, maximum: 4},
      id: 'video-point-tracking',
      contributor: 'video-point-tracking'
    }
  },
  'GPUVideoPointTracking backbone activation scratch above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'backbone activation scratch',
      received: 136323072,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the clip, model grid or query count'
      },
      id: 'video-point-tracking',
      contributor: 'video-point-tracking'
    }
  },
  'GPURasterPansharpen grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 16781312,
      expected: {minimum: 1, maximum: 16777216},
      id: 'raster-pansharpen',
      contributor: 'raster-pansharpen'
    }
  },
  'GPURasterPansharpen HPF box side above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'boxFilterSize',
      received: 19,
      expected: {minimum: 1, maximum: 17},
      id: 'raster-pansharpen',
      contributor: 'raster-pansharpen'
    }
  },
  'GPURasterDenseDisplacement radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radius',
      received: 16,
      expected: {minimum: 1, maximum: 15},
      id: 'GPURasterDenseDisplacement',
      contributor: 'GPURasterDenseDisplacement'
    }
  },
  'GPURasterDenseDisplacement warp budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 65,
      expected: {minimum: 0, maximum: 64},
      id: 'GPURasterDenseDisplacement',
      contributor: 'GPURasterDenseDisplacement'
    }
  },
  'GPURasterDenseDisplacement moment scratch above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid moment scratch',
      received: 117440512,
      expected: {
        maximum: 117440508,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce grid.width or grid.height'
      },
      id: 'GPURasterDenseDisplacement',
      contributor: 'GPURasterDenseDisplacement'
    }
  },
  'GPURasterEndmemberDiscovery iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 0, maximum: 32},
      id: 'raster-endmember-discovery',
      contributor: 'raster-endmember-discovery'
    }
  },
  'GPURasterSpectralISRA iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 513,
      expected: {minimum: 0, maximum: 512},
      id: 'raster-spectral-isra',
      contributor: 'raster-spectral-isra'
    }
  },
  'GPURasterSpectralNMF iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'raster-spectral-nmf',
      contributor: 'raster-spectral-nmf'
    }
  },
  'GPURasterSimilarityRegistration grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 1024,
      expected: {minimum: 32, maximum: 512, powerOfTwo: true},
      id: 'GPURasterSimilarityRegistration',
      contributor: 'GPURasterSimilarityRegistration'
    }
  },
  'GPURasterSimilarityRegistration pyramid depth above the short-side maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumPyramidLevels',
      received: 2,
      expected: {minimum: 1, maximum: 1},
      id: 'GPURasterSimilarityRegistration',
      contributor: 'GPURasterSimilarityRegistration'
    }
  },
  'GPURasterSimilarityRegistration tile width is not a power of two': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tiles[0].width',
      received: 48,
      expected: {minimum: 16, maximum: 512, powerOfTwo: true},
      id: 'GPURasterSimilarityRegistration',
      contributor: 'GPURasterSimilarityRegistration'
    }
  },
  'GPURasterSimilarityRegistration tile count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tiles.length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'GPURasterSimilarityRegistration',
      contributor: 'GPURasterSimilarityRegistration'
    }
  },
  'GPURasterGCPWarp image controls lose design rank': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'controlPoints.image',
      received: false,
      expected:
        'controlPoints.image must have design rank 3 (non-collinear, relative rank tolerance 1e-12)',
      id: 'raster-gcp-warp',
      contributor: 'raster-gcp-warp'
    }
  },
  'GPURasterGCPWarp ground controls lose transform rank': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'controlPoints.ground',
      received: false,
      expected:
        'controlPoints.ground must yield a transform of rank 2 (relative rank tolerance 1e-12 and float64 solve-error floor)',
      id: 'raster-gcp-warp',
      contributor: 'raster-gcp-warp'
    }
  },
  'GPURasterMaskWarp grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 8388609,
      expected: {minimum: 1, maximum: 8388608},
      id: 'raster-mask-warp',
      contributor: 'raster-mask-warp'
    }
  },
  'GPURasterMaskWarp grid height above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.height',
      received: 8388609,
      expected: {minimum: 1, maximum: 8388608},
      id: 'raster-mask-warp',
      contributor: 'raster-mask-warp'
    }
  },
  'GPURasterMaskWarp grid pixel count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 25165824,
      expected: {minimum: 1, maximum: 16777216},
      id: 'raster-mask-warp',
      contributor: 'raster-mask-warp'
    }
  },
  'GPUImagePlaneSweepDepth view count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'viewCount',
      received: 9,
      expected: {minimum: 2, maximum: 8},
      id: 'image-plane-sweep-depth',
      contributor: 'image-plane-sweep-depth'
    }
  },
  'GPUImagePlaneSweepDepth plane count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'planeCount',
      received: 65,
      expected: {minimum: 2, maximum: 64},
      id: 'image-plane-sweep-depth',
      contributor: 'image-plane-sweep-depth'
    }
  },
  'GPUImagePlaneSweepDepth hypothesis count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width × grid.height × planeCount',
      received: 2_113_536,
      expected: {maximum: 2_097_152},
      id: 'image-plane-sweep-depth',
      contributor: 'image-plane-sweep-depth'
    }
  },
  'GPUImagePlaneSweepDepth grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 2049,
      expected: {minimum: 1, maximum: 2048},
      id: 'image-plane-sweep-depth',
      contributor: 'image-plane-sweep-depth'
    }
  },
  'GPUPointCloudRasterize projected radius one above the cell limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radius projected onto either grid axis in cells',
      received: 17,
      expected: {maximum: 16},
      id: 'gpu-pointcloud-rasterize',
      contributor: 'gpu-pointcloud-rasterize'
    }
  },
  'GPUPointCloudRasterize affine condition number above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.affine condition number',
      received: 64,
      expected: {maximum: 32},
      id: 'gpu-pointcloud-rasterize',
      contributor: 'gpu-pointcloud-rasterize'
    }
  },
  'GPUPointCloudRasterize grid axis one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 131073,
      expected: {minimum: 1, maximum: 131072},
      id: 'gpu-pointcloud-rasterize',
      contributor: 'gpu-pointcloud-rasterize'
    }
  },
  'GPUPointCloudRasterize grid cell count one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 1157050,
      expected: {maximum: 1157049},
      id: 'gpu-pointcloud-rasterize',
      contributor: 'gpu-pointcloud-rasterize'
    }
  },
  'GPUPointCloudRasterize point count one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 11184811,
      expected: {minimum: 0, maximum: 11184810},
      id: 'gpu-pointcloud-rasterize',
      contributor: 'gpu-pointcloud-rasterize'
    }
  },
  'GPUPointCloudPlotMetrics dense polygon membership one row above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'membership.featurePolygonMembership row count',
      received: 4194305,
      expected: {maximum: 4194304},
      id: 'gpu-pointcloud-plot-metrics',
      contributor: 'gpu-pointcloud-plot-metrics'
    }
  },
  'GPUPointCloudPlotMetrics group count one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'areas.length',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'gpu-pointcloud-plot-metrics',
      contributor: 'gpu-pointcloud-plot-metrics'
    }
  },
  'GPUPointCloudPlotMetrics parameter view one row above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'parameters.length',
      received: 34,
      expected: {minimum: 2, maximum: 33},
      id: 'gpu-pointcloud-plot-metrics',
      contributor: 'gpu-pointcloud-plot-metrics'
    }
  },
  'GPUPointCloudClothGround sweep budget one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'gpu-pointcloud-cloth-ground',
      contributor: 'gpu-pointcloud-cloth-ground'
    }
  },
  'GPUPointCloudClothGround cloth settings view one row short': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 3,
      expected: {rows: 4},
      id: 'gpu-pointcloud-cloth-ground',
      contributor: 'gpu-pointcloud-cloth-ground'
    }
  },
  'GPUPointCloudRuleClassification plane source-row capacity one above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'plane.sourceRows.length',
      received: 131073,
      expected: {minimum: 0, maximum: 131072},
      id: 'gpu-pointcloud-rule-classification',
      contributor: 'gpu-pointcloud-rule-classification'
    }
  },
  'addPointCloudTreeCrownsRecipe FIFO grid cell count one above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 16385,
      expected: {maximum: 16384},
      id: 'pointcloud-tree-crowns',
      contributor: 'pointcloud-tree-crowns'
    }
  },
  'addPointCloudTreeCrownsRecipe FIFO pop budget one above the cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumSteps',
      received: 16385,
      expected: {minimum: 1, maximum: 16384},
      id: 'pointcloud-tree-crowns',
      contributor: 'pointcloud-tree-crowns'
    }
  },
  'addPointCloudTreeCrownsRecipe point count one above the packed position limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 11184811,
      expected: {maximum: 11184810},
      id: 'pointcloud-tree-crowns',
      contributor: 'pointcloud-tree-crowns'
    }
  },
  'addPointCloudTreeCrownsRecipe settings view one row short': {
    phase: 'declaration',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 2,
      expected: {rows: 3},
      id: 'pointcloud-tree-crowns',
      contributor: 'pointcloud-tree-crowns'
    }
  },
  'GPUEnsembleReliability one cell above the core ensemble binding limit at maximum members': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'ensemble chunk 0',
      received: 134218240,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'ensemble-reliability',
      contributor: 'ensemble-reliability'
    }
  },
  'GPUGlobalPoissonGLM response rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'response.length',
      received: 1048577,
      expected: {minimum: 1, maximum: 1048576},
      id: 'global-poisson-glm',
      contributor: 'global-poisson-glm'
    }
  },
  'GPUGlobalPoissonGLM predictor count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'predictorCount',
      received: 9,
      expected: {minimum: 0, maximum: 8},
      id: 'global-poisson-glm',
      contributor: 'global-poisson-glm'
    }
  },
  'GPUGlobalPoissonGLM update budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'global-poisson-glm',
      contributor: 'global-poisson-glm'
    }
  },
  'GPURasterEmbeddingChangeClassifier cosine input exceeds packed binding limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'before byteLength',
      received: 134479872,
      expected: {maximum: 134217728},
      id: 'raster-embedding-change-classifier',
      contributor: 'raster-embedding-change-classifier'
    }
  },
  'GPURasterEmbeddingChangeClassifier learned total scratch exceeds budget': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pixelCount, dimensions, classCount, model.hiddenWidth and trainingRowCount scratchByteLength',
      received: 271056912,
      expected: {maximum: 134217728},
      id: 'raster-embedding-change-classifier',
      contributor: 'raster-embedding-change-classifier'
    }
  },
  'GPURasterBlockCodec grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 1073741824,
      expected: {maximum: 1073741823},
      id: 'raster-block-codec-decode',
      contributor: 'raster-block-codec-decode'
    }
  },
  'GPURasterBlockCodec compressed view shorter than one complete stream': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'compressed length',
      received: 15,
      expected: {minimum: 16, maximum: 4294967295},
      id: 'raster-block-codec-decode',
      contributor: 'raster-block-codec-decode'
    }
  },
  'GPURasterGaussianExceedance grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cellCount',
      received: 8388609,
      expected: {maximum: 8388608},
      id: 'gpu-raster-gaussian-exceedance',
      contributor: 'gpu-raster-gaussian-exceedance'
    }
  },
  'GPURasterChangeSignificance grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cellCount',
      received: 8388609,
      expected: {maximum: 8388608},
      id: 'gpu-raster-change-significance',
      contributor: 'gpu-raster-change-significance'
    }
  },
  'GPURasterBackscatter grid above the pixel maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 16781312,
      expected: {minimum: 1, maximum: 16777216},
      id: 'raster-backscatter',
      contributor: 'raster-backscatter'
    }
  },
  'GPUGalileoRadarNormalize grid above the pixel maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid pixel count',
      received: 16781312,
      expected: {minimum: 1, maximum: 16777216},
      id: 'galileo-radar-normalize',
      contributor: 'galileo-radar-normalize'
    }
  },
  'GPURasterLeeSpeckleFilter radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radius',
      received: 9,
      expected: {minimum: 0, maximum: 8},
      id: 'lee-speckle-filter',
      contributor: 'lee-speckle-filter'
    }
  },
  'GPUTesseraRadarPack calendar shorter than acquisition count': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'dayOfYear',
      received: 1,
      expected: {rows: 2},
      id: 'tessera-radar-pack',
      contributor: 'tessera-radar-pack'
    }
  },
  'GPURasterToPoints positions view longer than ID capacity': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.positions',
      received: 5,
      expected: {rows: 4},
      id: 'raster-to-points',
      contributor: 'raster-to-points'
    }
  },
  'GPURasterToPoints placement view shorter than six words': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 5,
      expected: {rows: 6},
      id: 'raster-to-points',
      contributor: 'raster-to-points'
    }
  },
  'GPURasterBlockCompressedStatistics focal radius above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radius',
      received: 9,
      expected: {minimum: 0, maximum: 8},
      id: 'raster-block-compressed-statistics',
      contributor: 'raster-block-compressed-statistics'
    }
  },
  'GPURPC00BForward packed camera shorter than the declared shape': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 120,
      expected: {rows: 121},
      id: 'rpc00b-forward',
      contributor: 'GPURPC00BForward'
    }
  },
  'GPURasterWindowReduction histogram edges above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'histogramEdges length',
      received: 258,
      expected: {minimum: 2, maximum: 257},
      id: 'raster-window-reduction',
      contributor: 'raster-window-reduction'
    }
  },
  'GPURasterWindowReduction float sum output shorter than the digit layout': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.sum',
      received: 39,
      expected: {rows: 40},
      id: 'raster-window-reduction',
      contributor: 'raster-window-reduction'
    }
  },
  'GPURasterWindowReduction integer preparation exceeds available storage bindings': {
    phase: 'declaration',
    validation: {
      code: 'REQUIREMENT',
      path: 'device.limits.maxStorageBuffersPerShaderStage',
      received: false,
      expected: 'device.limits.maxStorageBuffersPerShaderStage must be at least 7',
      id: 'raster-window-reduction',
      contributor: 'raster-window-reduction'
    }
  },
  'GPURasterBlockCompressedStatistics compressed view shorter than one complete stream': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'compressed length',
      received: 15,
      expected: {minimum: 16, maximum: 4294967295},
      id: 'raster-block-compressed-statistics',
      contributor: 'raster-block-compressed-statistics'
    }
  },
  'GPUVariationalHyperbolicLCS iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'variational-hyperbolic-lcs',
      contributor: 'variational-hyperbolic-lcs'
    }
  },
  'GPURoadEndpointStitching retracing window above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tiles[0] retracing window cells',
      received: 262656,
      expected: {minimum: 1, maximum: 262144},
      id: 'road-endpoint-stitching',
      contributor: 'road-endpoint-stitching'
    }
  },
  'GPURoadEndpointStitching packed affine shorter than the declared shape': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 9,
      expected: {rows: 10},
      id: 'road-endpoint-stitching',
      contributor: 'road-endpoint-stitching'
    }
  },
  'GPUDifferentiableFieldSampling queries above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 1048577,
      expected: {minimum: 1, maximum: 1048576},
      id: 'differentiable-field-sampling',
      contributor: 'differentiable-field-sampling'
    }
  },
  'GPUFlowParameterInverse observations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 16385,
      expected: {minimum: 1, maximum: 16384},
      id: 'flow-parameter-inverse',
      contributor: 'flow-parameter-inverse'
    }
  },
  'GPUFlowParameterInverse trials above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'flow-parameter-inverse',
      contributor: 'flow-parameter-inverse'
    }
  },
  'GPUImageFeatureMatch image width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'first.grid.width',
      received: 513,
      expected: {minimum: 32, maximum: 512},
      id: 'image-feature-match',
      contributor: 'image-feature-match'
    }
  },
  'GPUImageFeatureMatch affine hypotheses above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'image-feature-match',
      contributor: 'image-feature-match'
    }
  },
  'GPUDepthOdometry first grid width above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'first.grid.width',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'depth-odometry',
      contributor: 'depth-odometry'
    }
  },
  'GPUDepthOdometry match capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'matches.leftRows length',
      received: 4097,
      expected: {minimum: 1, maximum: 4096},
      id: 'depth-odometry',
      contributor: 'depth-odometry'
    }
  },
  'GPUImageHeightSurface relative oblique with ground controls above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'anchors.length',
      received: 33,
      expected: {minimum: 2, maximum: 32, source: 'GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT'},
      id: 'gpu-image-height-surface',
      contributor: 'gpu-image-height-surface'
    }
  },
  'GPUImageSkyline RGB scratch above the core binding limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid RGB scratch',
      received: 134217984,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce grid dimensions'
      },
      id: 'image-skyline',
      contributor: 'image-skyline'
    }
  },
  'GPURasterOrthorectification destination cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'destinationGrid cell count',
      received: 11184790,
      expected: {maximum: 11184789},
      id: 'raster-orthorectification',
      contributor: 'raster-orthorectification'
    }
  },
  'GPURasterOrthorectification parameter view one word short': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 148,
      expected: {rows: 149},
      id: 'raster-orthorectification',
      contributor: 'raster-orthorectification'
    }
  },
  'GPUImageHazeFit sample scratch above the core binding limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid sample scratch',
      received: 134225920,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'use a device with a larger limit or reduce grid dimensions'
      },
      id: 'image-haze-fit',
      contributor: 'image-haze-fit'
    }
  },
  'GPUImageHazeFit robust rounds above the iteration limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 33,
      expected: {minimum: 1, maximum: 32},
      id: 'image-haze-fit',
      contributor: 'image-haze-fit'
    }
  },
  'GPUVideoSegmentAnything2 memory capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'memoryCapacity',
      received: 8,
      expected: {minimum: 1, maximum: 7},
      id: 'video-segment-anything-2',
      contributor: 'video-segment-anything-2'
    }
  },
  'GPURepresentationErrorReport tile side above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'representation-error-report',
      contributor: 'representation-error-report'
    }
  },
  'GPURepresentationErrorReport tile count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tileCount',
      received: 67108864,
      expected: {
        maximum: 67108863,
        source: 'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT'
      },
      id: 'representation-error-report',
      contributor: 'representation-error-report'
    }
  },
  'GPUSpatialWeightsTraces exact gram false next batch above the command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 32775,
      expected: {maximum: 32768},
      id: 'spatial-weights-traces',
      contributor: 'spatial-weights-traces'
    }
  },
  'GPUSpatialWeightsTraces exact gram false binding-limited rows exceed the command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 262407,
      expected: {maximum: 32768},
      id: 'spatial-weights-traces',
      contributor: 'spatial-weights-traces'
    }
  },
  'GPUSpatialWeightsTraces exact gram true next batch above the command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 32862,
      expected: {maximum: 32768},
      id: 'spatial-weights-traces',
      contributor: 'spatial-weights-traces'
    }
  },
  'GPUSpatialWeightsTraces exact gram true binding-limited rows exceed the command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 270088,
      expected: {maximum: 32768},
      id: 'spatial-weights-traces',
      contributor: 'spatial-weights-traces'
    }
  },
  'GPUColumnProfile numeric rows one above the storage binding maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columns[0].values chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'column-profile',
      contributor: 'column-profile'
    }
  },
  'GPUColumnProfile row metadata one above uint32 addressing': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'columns[0]',
      received: false,
      expected: 'columns[0] length must be at most 4294967295: row indices and counts use uint32',
      id: 'column-profile',
      contributor: 'column-profile'
    }
  },
  'GPUColumnProfile category total one above the maximum, 16 columns': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'category columns categoryCount total',
      received: 33554436,
      expected: {
        maximum: 33554432
      },
      id: 'column-profile',
      contributor: 'column-profile'
    }
  },
  'GPUTemporalReduction word times, slots one cell row above the binding limit': {
    phase: 'declaration'
  },
  'GPUInequality zone count one above the maximum, per-zone views only': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCount',
      received: 3050403,
      expected: {
        minimum: 1,
        maximum: 3050402
      },
      id: 'inequality',
      contributor: 'inequality'
    }
  },
  'GPUInequality zones x 1025 knots one zone above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCount x lorenzKnotCount',
      received: 33555425,
      expected: {
        maximum: 33554432
      },
      id: 'inequality',
      contributor: 'inequality'
    }
  },
  'GPUGroupStatistics uint32x2 keys, groups one above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.keys rows',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'group-statistics',
      contributor: 'group-statistics'
    }
  },
  'GPUColumnQuantiles one row above the maximum (2^24 + 1), float32 counts': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'values',
      received: false,
      expected:
        'values length must be at most 16777216 (2^24): row counts and ranks are held in float32 and are exact only up to 2^24',
      id: 'column-quantiles',
      contributor: 'column-quantiles'
    }
  },
  'GPUClassBreaks one row above the maximum (2^24 + 1), float32 counts': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'values',
      received: false,
      expected:
        'values length must be in [1, 16777216] (2^24): moment counts and quantile ranks are held in float32 and are exact only up to 2^24',
      id: 'class-breaks',
      contributor: 'class-breaks'
    }
  },
  'GPUVariogram maximum rows and lattice, 409 bins with robust channel (points above the maximum)':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'positions length',
        received: 11184811,
        expected: {
          minimum: 1,
          maximum: 11184810
        },
        id: 'variogram',
        contributor: 'variogram'
      }
    },
  'GPUSpatialCorrelogram cumulative bands, maximum rows, lattice and bands (points above the maximum)':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'positions length',
        received: 11184811,
        expected: {
          minimum: 1,
          maximum: 11184810
        },
        id: 'spatial-correlogram',
        contributor: 'spatial-correlogram'
      }
    },
  'GPUSpatialCorrelogram annulus bands, maximum rows, lattice and bands (points above the maximum)':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'positions length',
        received: 11184811,
        expected: {
          minimum: 1,
          maximum: 11184810
        },
        id: 'spatial-correlogram',
        contributor: 'spatial-correlogram'
      }
    },
  'GPURipley maximum rows and lattice, 256 radii, every output (points above the maximum)': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions length',
      received: 11184811,
      expected: {
        minimum: 1,
        maximum: 11184810
      },
      id: 'ripley',
      contributor: 'ripley'
    }
  },
  'GPURipleyEnvelope maximum rows and lattice, 199 simulations, 256 radii (points above the maximum)':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'positions length',
        received: 11184811,
        expected: {
          minimum: 1,
          maximum: 11184810
        },
        id: 'ripley-envelope',
        contributor: 'ripley-envelope'
      }
    },
  'GPUPointPatternIndices maximum rows and lattice, every output (points above the maximum)': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions length',
      received: 11184811,
      expected: {
        minimum: 1,
        maximum: 11184810
      },
      id: 'point-pattern-indices',
      contributor: 'point-pattern-indices'
    }
  },
  'GPURipleyDistanceFunctions maximum rows, lattice and reference grid (2^24) (points above the maximum)':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'positions length',
        received: 11184811,
        expected: {
          minimum: 1,
          maximum: 11184810
        },
        id: 'ripley-distance-functions',
        contributor: 'ripley-distance-functions'
      }
    },
  'GPUNearshoreWaves component count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumComponentCount',
      received: 1025,
      expected: {minimum: 1, maximum: 1024},
      id: 'nearshore-waves',
      contributor: 'nearshore-waves'
    }
  },
  'GPUNearshoreWaves gauge sample capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.gauges.sampleCapacity',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'nearshore-waves',
      contributor: 'nearshore-waves'
    }
  },
  'GPUCoregionalizationFit variableCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'variableCount',
      received: 5,
      expected: {
        minimum: 2,
        maximum: 4
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPUCoregionalizationFit structureCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'structureCount',
      received: 5,
      expected: {
        minimum: 1,
        maximum: 4
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPUCoregionalizationFit maximumIterations-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 1025,
      expected: {
        minimum: 0,
        maximum: 1024
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPUCoregionalizationFit distances.length-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'distances.length',
      received: 257,
      expected: {
        minimum: 0,
        maximum: 256
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPUCoregionalizationFit extended-variableCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'variableCount',
      received: 9,
      expected: {
        minimum: 2,
        maximum: 8
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPUCoregionalizationFit extended-structureCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'structureCount',
      received: 9,
      expected: {
        minimum: 1,
        maximum: 8
      },
      id: 'coregionalization-fit',
      contributor: 'coregionalization-fit'
    }
  },
  'GPULocationChangePoints one cell above the cube binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values chunk 0',
      received: 134219776,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'location-change-points',
      contributor: 'location-change-points'
    }
  },
  'GPUPettittTest one cell above the cube binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values chunk 0',
      received: 134219776,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'pettitt-test',
      contributor: 'pettitt-test'
    }
  },
  'GPUExpectationBasedSpaceTimeScan one zone above the count table limit': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'zones',
      received: false,
      expected:
        'zones * maximumWindowLength received 16777248; must be at most 16777216; reduce zones or maximumWindowLength',
      id: 'expectation-based-scan',
      contributor: 'expectation-based-scan'
    }
  },
  'GPUSpaceTimeKernelDensity one slice above the voxel limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'voxels (grid.width * grid.height * sliceCount)',
      received: 33685504,
      expected: {
        maximum: 33554432
      },
      id: 'space-time-kernel-density',
      contributor: 'space-time-kernel-density'
    }
  },
  'GPUSpaceTimeKernelDensity one point above the row limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions length',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'space-time-kernel-density',
      contributor: 'space-time-kernel-density'
    }
  },
  'GPUSpaceTimeKFunction one row above the row limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions length',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'space-time-k-function',
      contributor: 'space-time-k-function'
    }
  },
  'GPUSpaceTimeKFunction local statistics one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.local rows',
      received: 33554496,
      expected: {
        maximum: 33554432
      },
      id: 'space-time-k-function',
      contributor: 'space-time-k-function'
    }
  },
  'GPUSpaceTimeDiggleTest one permutation above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutationCount',
      received: 1000,
      expected: {
        minimum: 1,
        maximum: 999
      },
      id: 'space-time-diggle-test',
      contributor: 'space-time-diggle-test'
    }
  },
  'GPUSpaceTimeHawkes one event above the row limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions length',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'space-time-hawkes',
      contributor: 'space-time-hawkes'
    }
  },
  'GPUSinkhornDivergence one cell above the grid side limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width and grid.height',
      received: 2049,
      expected: {
        maximum: 2048
      },
      id: 'sinkhorn-divergence',
      contributor: 'sinkhorn-divergence'
    }
  },
  'GPUPointCloudSinkhorn one source point above the cloud limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sourcePositions.length',
      received: 16385,
      expected: {minimum: 1, maximum: 16384},
      id: 'point-cloud-sinkhorn',
      contributor: 'point-cloud-sinkhorn'
    }
  },
  'GPUPointCloudSinkhorn one target point above the cloud limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targetPositions.length',
      received: 16385,
      expected: {minimum: 1, maximum: 16384},
      id: 'point-cloud-sinkhorn',
      contributor: 'point-cloud-sinkhorn'
    }
  },
  'GPUPointCloudSinkhorn one sweep above the iteration limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 1001,
      expected: {minimum: 1, maximum: 1000},
      id: 'point-cloud-sinkhorn',
      contributor: 'point-cloud-sinkhorn'
    }
  },
  'GPUPeriodIndex calendar hour step, one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'calendarYear chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'period-index',
      contributor: 'period-index'
    }
  },
  'GPUPeriodIndex fixed width, one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'timestamps chunk 0',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'period-index',
      contributor: 'period-index'
    }
  },
  'GPUCubeLayoutTranspose cube one period above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values chunk 0',
      received: 134234112,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'cube-layout-transpose',
      contributor: 'cube-layout-transpose'
    }
  },
  'GPUTimeWordsRelative one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'timestamps chunk 0',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'time-words-relative',
      contributor: 'time-words-relative'
    }
  },
  'GPUValueCube one bin above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fixed-point sums',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce cellCount * periodCount'
      },
      id: 'value-cube',
      contributor: 'value-cube'
    }
  },
  'GPUCellPeriodKeys one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'cells chunk 0',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'cell-period-keys',
      contributor: 'cell-period-keys'
    }
  },
  'GPUTrajectoryStaypoints great-circle words, one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-staypoints',
      contributor: 'trajectory-staypoints'
    }
  },
  'GPUTrajectoryLocations one staypoint above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'centroids',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'use fewer staypoints per graph'
      },
      id: 'trajectory-locations',
      contributor: 'trajectory-locations'
    }
  },
  'GPUTrajectorySegments triplegs and trips, one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-segments',
      contributor: 'trajectory-segments'
    }
  },
  'GPUMobilityIndicators all indicators, one staypoint above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'centroids',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'use fewer staypoints per graph'
      },
      id: 'mobility-indicators',
      contributor: 'mobility-indicators'
    }
  },
  'GPUModalSplit count metric, one track above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.modalSplit',
      received: 134217744,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce modeCount or the track count'
      },
      id: 'modal-split',
      contributor: 'modal-split'
    }
  },
  'GPUTrajectoryOutlierFlags one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-outlier-flags',
      contributor: 'trajectory-outlier-flags'
    }
  },
  'GPUTrajectoryHampel one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-hampel',
      contributor: 'trajectory-hampel'
    }
  },
  'GPUTrajectorySplit one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-split',
      contributor: 'trajectory-split'
    }
  },
  'GPUTrajectoryThinning one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-thinning',
      contributor: 'trajectory-thinning'
    }
  },
  'GPUTrajectoryTrackRelativeTimes one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'timestamps',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the tracks over several graphs'
      },
      id: 'trajectory-track-relative-times',
      contributor: 'trajectory-track-relative-times'
    }
  },
  'GPUIsolines maximum grid, levels and capacities with polylines': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'owned cells * levels.length * 2 required segments',
      received: 8585740800,
      expected: {
        maximum: 4294967295
      },
      id: 'isolines',
      contributor: 'isolines'
    }
  },
  'GPUIsolines maximum grid, segments only': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'owned cells * levels.length * 2 required segments',
      received: 8585740800,
      expected: {
        maximum: 4294967295
      },
      id: 'isolines',
      contributor: 'isolines'
    }
  },
  'GPUIsobandRings edge capacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'edgeCapacity',
      received: 8388609,
      expected: {
        minimum: 1,
        maximum: 8388608
      },
      id: 'isoband-rings',
      contributor: 'isoband-rings'
    }
  },
  'GPUIsobandRings ring capacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'ring capacity (output.ringOffsets.length - 1)',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'isoband-rings',
      contributor: 'isoband-rings'
    }
  },
  'GPURasterJoin zones above the maximum with sums, every output': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCount',
      received: 16777216,
      expected: {
        minimum: 1,
        maximum: 16777215
      },
      id: 'raster-join',
      contributor: 'raster-join'
    }
  },
  'GPURasterJoin zones above the maximum, counts only': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCount',
      received: 33554433,
      expected: {
        minimum: 1,
        maximum: 33554432
      },
      id: 'raster-join',
      contributor: 'raster-join'
    }
  },
  'GPUEmptySpaceSkipField volume axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.dimensions[1]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS'},
      id: 'empty-space-skip-field',
      contributor: 'empty-space-skip-field'
    }
  },
  'GPUEmptySpaceSkipField volume cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input grid cellCount',
      received: 4325376,
      expected: {maximum: 4194304, source: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT'},
      id: 'empty-space-skip-field',
      contributor: 'empty-space-skip-field'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal grid axis above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS'},
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.dimensions cellCount',
      received: 4325376,
      expected: {maximum: 4194304, source: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT'},
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal brick table one octet above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.bricks length',
      received: 8388609,
      expected: {
        minimum: 1,
        maximum: 8388601,
        source: 'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT'
      },
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal atlas one word above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.brickCells length',
      received: 4194305,
      expected: {
        minimum: 1,
        maximum: 4194304,
        source: 'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT'
      },
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal ray count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayStarts length',
      received: 1048577,
      expected: {maximum: 1048576, source: 'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT'},
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUNestedEmptySpaceSkipTraversal iteration budget above the grid extent sum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 8706,
      expected: {minimum: 0, maximum: 8705},
      id: 'nested-empty-space-skip-traversal',
      contributor: 'nested-empty-space-skip-traversal'
    }
  },
  'GPUScalarFieldPersistence grid cell count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width * grid.height',
      received: 262656,
      expected: {minimum: 1, maximum: 262144},
      id: 'scalar-field-persistence',
      contributor: 'scalar-field-persistence'
    }
  },
  'GPUScalarFieldPersistence label view below the grid cell count': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.labels',
      received: 262143,
      expected: {rows: 262144},
      id: 'scalar-field-persistence',
      contributor: 'scalar-field-persistence'
    }
  },
  'GPUScalarFieldPersistence status view longer than one row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.pairs.status.complete',
      received: 2,
      expected: {rows: 1},
      id: 'scalar-field-persistence',
      contributor: 'scalar-field-persistence'
    }
  },
  'GPUScalarFieldPersistence child table above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid merge-tree scratch',
      received: 10485760,
      expected: {
        maximum: 10485759,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce grid.width or grid.height'
      },
      id: 'scalar-field-persistence',
      contributor: 'scalar-field-persistence'
    }
  },
  'GPUVectorFieldTopology interpolation cells above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid interpolation cell count',
      received: 8392704,
      expected: {minimum: 1, maximum: 8388608},
      id: 'vector-field-topology',
      contributor: 'vector-field-topology'
    }
  },
  'GPUVectorFieldTopology critical point capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.criticalPoints.ids capacity',
      received: 16777217,
      expected: {minimum: 0, maximum: 16777216},
      id: 'vector-field-topology',
      contributor: 'vector-field-topology'
    }
  },
  'GPUSemanticVoxelFusion feature count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'featureCount',
      received: 1025,
      expected: {
        minimum: 1,
        maximum: 1024,
        source: 'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT'
      },
      id: 'semantic-voxel-fusion',
      contributor: 'semantic-voxel-fusion'
    }
  },
  'GPUSemanticVoxelFusion dense scratch above the binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions accumulation byte length',
      received: 33615432,
      expected: {maximum: 33554432, source: 'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES'},
      id: 'semantic-voxel-fusion',
      contributor: 'semantic-voxel-fusion'
    }
  },
  'GPUSignedDistanceField vertices above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 65537,
      expected: {minimum: 0, maximum: 65536},
      id: 'signed-distance-field',
      contributor: 'signed-distance-field'
    }
  },
  'GPUSignedDistanceField cells above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 4194305,
      expected: {minimum: 1, maximum: 4194304},
      id: 'signed-distance-field',
      contributor: 'signed-distance-field'
    }
  },
  'GPUSplineTrajectoryFit controls above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'initialControlPoints.length',
      received: 33,
      expected: {minimum: 4, maximum: 32},
      id: 'spline-trajectory-fit',
      contributor: 'spline-trajectory-fit'
    }
  },
  'GPUSplineTrajectoryFit samples per span above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'samplesPerSpan',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'spline-trajectory-fit',
      contributor: 'spline-trajectory-fit'
    }
  },
  'GPUSplineTrajectoryFit iterations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'spline-trajectory-fit',
      contributor: 'spline-trajectory-fit'
    }
  },
  'GPUMeshSignedDistanceField triangle count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'triangles.length',
      received: 16385,
      expected: {minimum: 0, maximum: 16384},
      id: 'mesh-signed-distance-field',
      contributor: 'mesh-signed-distance-field'
    }
  },
  'GPUMeshSignedDistanceField tile budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'mesh-signed-distance-field',
      contributor: 'mesh-signed-distance-field'
    }
  },
  'GPUMeshSignedDistanceField sample-triangle pairs above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cellCount × processed triangles.length (set a lower maximumIterations or reduce inputs)',
      received: 16842752,
      expected: {minimum: 0, maximum: 16777216},
      id: 'mesh-signed-distance-field',
      contributor: 'mesh-signed-distance-field'
    }
  },
  'GPURasterDiffusion one cell above the core face storage limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'four packed face weights per cell scratch',
      received: 134217744,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the raster dimensions or output capacity'
      },
      id: 'raster-diffusion',
      contributor: 'raster-diffusion'
    }
  },
  'GPURasterProfile paths above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'line count (lineOffsets.length - 1)',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'raster-profile',
      contributor: 'raster-profile'
    }
  },
  'GPURasterToH3 candidateCapacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidateCapacity',
      received: 4194305,
      expected: {minimum: 0, maximum: 4194304},
      id: 'raster-to-h3',
      contributor: 'raster-to-h3'
    }
  },
  'GPURasterToH3 tupleCapacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tupleCapacity',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'raster-to-h3',
      contributor: 'raster-to-h3'
    }
  },
  'GPUH3ToRaster crossingCapacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'crossingCapacity',
      received: 4194305,
      expected: {minimum: 2, maximum: 4194304},
      id: 'h3-to-raster',
      contributor: 'h3-to-raster'
    }
  },
  'GPURasterZonalDistribution zones above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 33554432,
      expected: {minimum: 1, maximum: 33554431},
      id: 'raster-zonal-distribution',
      contributor: 'raster-zonal-distribution'
    }
  },
  'GPURasterZonalStatistics zones above the maximum, atomic sums, uniform cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 33554433,
      expected: {
        minimum: 1,
        maximum: 33554432
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum without moments, atomic sums, uniform cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 33554433,
      expected: {
        minimum: 1,
        maximum: 33554432
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum, atomic sums, geographic cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 33554433,
      expected: {
        minimum: 1,
        maximum: 33554432
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum without moments, atomic sums, geographic cells':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'zoneCapacity',
        received: 33554433,
        expected: {
          minimum: 1,
          maximum: 33554432
        },
        id: 'raster-zonal-statistics',
        contributor: 'raster-zonal-statistics'
      }
    },
  'GPURasterZonalStatistics zones above the maximum, sorted sums, uniform cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 16777216,
      expected: {
        minimum: 1,
        maximum: 16777215
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum without moments, sorted sums, uniform cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 16777216,
      expected: {
        minimum: 1,
        maximum: 16777215
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum, sorted sums, geographic cells': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCapacity',
      received: 16777216,
      expected: {
        minimum: 1,
        maximum: 16777215
      },
      id: 'raster-zonal-statistics',
      contributor: 'raster-zonal-statistics'
    }
  },
  'GPURasterZonalStatistics zones above the maximum without moments, sorted sums, geographic cells':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'zoneCapacity',
        received: 16777216,
        expected: {
          minimum: 1,
          maximum: 16777215
        },
        id: 'raster-zonal-statistics',
        contributor: 'raster-zonal-statistics'
      }
    },
  'GPURasterStreamingAccumulator tc07-chunk-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'chunkSliceCount',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'raster-streaming-accumulator',
      contributor: 'raster-streaming-accumulator'
    }
  },
  'GPURasterRollingMean rts06-window-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'windowLength',
      received: 129,
      expected: {
        minimum: 1,
        maximum: 128
      },
      id: 'raster-rolling-mean',
      contributor: 'raster-rolling-mean'
    }
  },
  'GPURasterWhittakerSmoother rts02-slices-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sliceCount',
      received: 257,
      expected: {
        minimum: 2,
        maximum: 256
      },
      id: 'raster-whittaker-smoother',
      contributor: 'raster-whittaker-smoother'
    }
  },
  'GPURasterHANTS rts02-memory-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'per-thread',
      received: false,
      expected:
        'per-thread QR working memory (sliceCount 256, 7 coefficients) must fit 2048 floats',
      id: 'raster-hants',
      contributor: 'raster-hants'
    }
  },
  'GPURasterTemporalResample rts02-grid-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'gridCount',
      received: 4097,
      expected: {
        minimum: 1,
        maximum: 4096
      },
      id: 'raster-temporal-resample',
      contributor: 'raster-temporal-resample'
    }
  },
  'GPURasterStandardizedIndexCalibration rts06-calibration-chunk-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'chunkSliceCount',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'raster-standardized-index-calibration',
      contributor: 'raster-standardized-index-calibration'
    }
  },
  'GPURasterStandardizedIndex rts06-index-chunk-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'chunkSliceCount',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'raster-standardized-index',
      contributor: 'raster-standardized-index'
    }
  },
  'GPURasterClimateRunAccumulator rts06-run-chunk-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'chunkSliceCount',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'raster-climate-run-accumulator',
      contributor: 'raster-climate-run-accumulator'
    }
  },
  'GPURasterHarmonicRegression rts04-memory-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'per-thread',
      received: false,
      expected:
        'per-thread QR working memory (sliceCount 256, 6 coefficients) must fit 2048 floats',
      id: 'raster-harmonic-regression',
      contributor: 'raster-harmonic-regression'
    }
  },
  'GPURasterHarmonicRegression rts04-storage-slices-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sliceCount',
      received: 4097,
      expected: {
        minimum: 1,
        maximum: 4096
      },
      id: 'raster-harmonic-regression',
      contributor: 'raster-harmonic-regression'
    }
  },
  'GPURasterCOLDMonitor rts04-cold-memory-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'per-thread',
      received: false,
      expected:
        'per-thread working memory (sliceCount 256, 8 coefficients, 5 bands) must fit 2048 floats',
      id: 'raster-cold-monitor',
      contributor: 'raster-cold-monitor'
    }
  },
  'GPURasterCOLDMonitor rts04-cold-fit-budget-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumFitCount',
      received: 1024,
      expected: {
        minimum: 1,
        maximum: 163
      },
      id: 'raster-cold-monitor',
      contributor: 'raster-cold-monitor'
    }
  },
  'GPURasterBFASTMonitor rts04-bfast-memory-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'per-thread',
      received: false,
      expected:
        'per-thread QR working memory (historySliceCount 200, 8 coefficients) must fit 2048 floats',
      id: 'raster-bfast-monitor',
      contributor: 'raster-bfast-monitor'
    }
  },
  'GPURasterSnapshotCovariance rts07-invocations-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'accumulation',
      received: false,
      expected:
        'accumulation invocations (cellCount 524288, sliceCount 256) must be at most 16776960',
      id: 'raster-snapshot-covariance',
      contributor: 'raster-snapshot-covariance'
    }
  },
  'GPURasterEOFProjection rts07-modes-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'modeCount',
      received: 33,
      expected: {
        minimum: 1,
        maximum: 32
      },
      id: 'raster-eof-projection',
      contributor: 'raster-eof-projection'
    }
  },
  'GPURasterLaggedCorrelation rts07-lags-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lags length',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'raster-lagged-correlation',
      contributor: 'raster-lagged-correlation'
    }
  },
  'GPURasterMedoidComposite rts05-slices-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sliceCount',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'raster-medoid-composite',
      contributor: 'raster-medoid-composite'
    }
  },
  'GPURasterGeometricMedianComposite rts05-iterations-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'iterationCount',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'raster-geometric-median-composite',
      contributor: 'raster-geometric-median-composite'
    }
  },
  'GPURasterBestAvailablePixel rts05-slices-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sliceCount',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'raster-best-available-pixel',
      contributor: 'raster-best-available-pixel'
    }
  },
  'GPURasterPhenologyMetrics rts05-slices-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sliceCount',
      received: 257,
      expected: {
        minimum: 2,
        maximum: 256
      },
      id: 'raster-phenology-metrics',
      contributor: 'raster-phenology-metrics'
    }
  },
  'GPURasterFalseDiscoveryRateMask rts01-histogram-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.histogram bin count',
      received: 65537,
      expected: {
        minimum: 1,
        maximum: 65536
      },
      id: 'raster-false-discovery-rate-mask',
      contributor: 'raster-false-discovery-rate-mask'
    }
  },
  'GPURasterEmbeddingSimilarity rts03-queries-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'queryCount',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'raster-embedding-similarity',
      contributor: 'raster-embedding-similarity'
    }
  },
  'GPURasterEmbeddingTrajectory emb03-years-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'yearCount',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'raster-embedding-trajectory',
      contributor: 'raster-embedding-trajectory'
    }
  },
  'GPURasterEmbeddingTrajectory emb03-dimensions-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'dimensions',
      received: 1025,
      expected: {
        minimum: 1,
        maximum: 1024
      },
      id: 'raster-embedding-trajectory',
      contributor: 'raster-embedding-trajectory'
    }
  },
  'GPURasterEmbeddingKNearestClassifier rts03-training-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'trainingCount',
      received: 4097,
      expected: {
        minimum: 1,
        maximum: 4096
      },
      id: 'raster-embedding-knn-classifier',
      contributor: 'raster-embedding-knn-classifier'
    }
  },
  'GPURasterEmbeddingCovariance rts03-ranges-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rangeCount',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'raster-embedding-covariance',
      contributor: 'raster-embedding-covariance'
    }
  },
  'GPURasterEmbeddingProjection rts03-components-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'componentCount',
      received: 17,
      expected: {
        minimum: 3,
        maximum: 16
      },
      id: 'raster-embedding-projection',
      contributor: 'raster-embedding-projection'
    }
  },
  'GPURasterEmbeddingZoneMean rts03-zones-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'zoneCount',
      received: 65537,
      expected: {
        minimum: 1,
        maximum: 65536
      },
      id: 'raster-embedding-zone-mean',
      contributor: 'raster-embedding-zone-mean'
    }
  },
  'GPURasterEmbeddingPyramidLevel rts03-scale-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'horizontal scale',
      received: 17,
      expected: {
        minimum: 1,
        maximum: 16
      },
      id: 'raster-embedding-pyramid-level',
      contributor: 'raster-embedding-pyramid-level'
    }
  },
  'GPUTerrainSpikeRepair grid above the maximum cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'terrain-spike-repair',
      contributor: 'terrain-spike-repair'
    }
  },
  'GPUTerrainPeakProminence grid above the maximum cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 3355444,
      expected: {
        maximum: 3355443
      },
      id: 'terrain-peak-prominence',
      contributor: 'terrain-peak-prominence'
    }
  },
  'GPUTerrainPeakSnap candidates above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidates rows',
      received: 6710887,
      expected: {
        maximum: 6710886
      },
      id: 'terrain-peak-snap',
      contributor: 'terrain-peak-snap'
    }
  },
  'GPUTerrainPourPointSnap search window above the maximum pixel radius': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'searchDistance',
      received: false,
      expected: 'searchDistance column radius in pixels must be at most 32',
      id: 'terrain-pour-point-snap',
      contributor: 'terrain-pour-point-snap'
    }
  },
  'GPUTerrainTopographicPosition grid above the maximum cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 11184811,
      expected: {
        maximum: 11184810
      },
      id: 'terrain-topographic-position',
      contributor: 'terrain-topographic-position'
    }
  },
  'GPUTerrainTopographicPosition grid x scales above the maximum plane count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells x scales',
      received: 33587200,
      expected: {
        maximum: 33554432
      },
      id: 'terrain-topographic-position',
      contributor: 'terrain-topographic-position'
    }
  },
  'GPUTerrainWeissLandforms global, grid above the maximum cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 11184811,
      expected: {
        maximum: 11184810
      },
      id: 'terrain-weiss-landforms',
      contributor: 'terrain-weiss-landforms'
    }
  },
  'GPUTerrainWeissLandforms local, grid above the maximum cell count': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells',
      received: 11184811,
      expected: {
        maximum: 11184810
      },
      id: 'terrain-weiss-landforms',
      contributor: 'terrain-weiss-landforms'
    }
  },
  'GPUFlowAggregation maximum pairCapacity 2^23 with weights and sorted sums, rows at the binding limit':
    {
      phase: 'construction',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'rows x maximumProbeCount',
        received: 140737488355328,
        expected: {
          maximum: 4294967295
        },
        id: 'flow-aggregation',
        contributor: 'flow-aggregation'
      }
    },
  'GPUMapMatching entryCapacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'entryCapacity',
      received: 33554433,
      expected: {
        minimum: 1,
        maximum: 33554432
      },
      id: 'map-matching',
      contributor: 'map-matching'
    }
  },
  'GPUMapMatching edges above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'topology edges',
      received: 11184811,
      expected: {
        maximum: 11184810
      },
      id: 'map-matching',
      contributor: 'map-matching'
    }
  },
  'GPUNetworkSnapping candidate search, edges above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'topology edges with candidateCapacity',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'network-snapping',
      contributor: 'network-snapping'
    }
  },
  'GPUNetworkSnapping exact scan, points times edges above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions times topology edges without candidateCapacity',
      received: 134217736,
      expected: {
        maximum: 134217728
      },
      id: 'network-snapping',
      contributor: 'network-snapping'
    }
  },
  'GPUNetworkCentrality local iterations 1, maximum rounds, four lanes, over the command node cap':
    {
      phase: 'construction',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'estimated command node count',
        received: 192581,
        expected: {
          maximum: 32768
        },
        id: 'network-centrality',
        contributor: 'network-centrality'
      }
    },
  'GPUNetworkReachability nodes above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.costs rows',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'network-reachability',
      contributor: 'network-reachability'
    }
  },
  'GPUNetworkDeltaSteppingRouting bucket count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'bucketCount',
      received: 16777217,
      expected: {minimum: 1, maximum: 16777216},
      id: 'network-delta-stepping-routing',
      contributor: 'network-delta-stepping-routing'
    }
  },
  'GPUNetworkDeltaSteppingRouting iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 1025,
      expected: {minimum: 0, maximum: 1024},
      id: 'network-delta-stepping-routing',
      contributor: 'network-delta-stepping-routing'
    }
  },
  'GPUNetworkDeltaSteppingRouting label scratch above the core storage binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'labels',
      received: 134217744,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce topology size or source batch size'
      },
      id: 'network-delta-stepping-routing',
      contributor: 'network-delta-stepping-routing'
    }
  },
  'GPUVehicleRelocation matrix rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'matrix.rowCount',
      received: 65,
      expected: {minimum: 2, maximum: 64},
      id: 'vehicle-relocation',
      contributor: 'vehicle-relocation'
    }
  },
  'GPUVehicleRelocation vehicles above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'vehicleCapacities.length',
      received: 17,
      expected: {minimum: 1, maximum: 16},
      id: 'vehicle-relocation',
      contributor: 'vehicle-relocation'
    }
  },
  'GPUNetworkTraversalAdapter weighted dense adjacency above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'view 0 chunk 0',
      received: 134235396,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'network-traversal-adapter',
      contributor: 'network-traversal-adapter'
    }
  },
  'GPURiverReaches endpoint scratch above the core storage binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'endpoint scratch (2 × reaches.sourceCells.length)',
      received: 134217736,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce batch size or output capacity'
      },
      id: 'river-reaches',
      contributor: 'river-reaches'
    }
  },
  'GPURiverReaches private CSR offsets above the core storage binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'CSR offset scratch (output.nodes.cellIds.length + 2)',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce batch size or output capacity'
      },
      id: 'river-reaches',
      contributor: 'river-reaches'
    }
  },
  'GPUNetworkKFunction events at the pair-count limit, row blocks past the invocation limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rowsPerBlock x events',
      received: 4294976562,
      expected: {
        maximum: 4294967295
      },
      id: 'network-k-function',
      contributor: 'network-k-function'
    }
  },
  'GPUNetworkKFunction events above the pair-count limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'eventCount',
      received: 92683,
      expected: {
        maximum: 92682
      },
      id: 'network-k-function',
      contributor: 'network-k-function'
    }
  },
  'GPUNetworkCoarsening weighted superedges above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.edges.ids rows with output.edgeWeights',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'network-coarsening',
      contributor: 'network-coarsening'
    }
  },
  'GPUNetworkLineGraph planar, base edges above the maximum, arcs and banned turns at the binding limit':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'topology edges',
        received: 16777217,
        expected: {
          maximum: 16777216
        },
        id: 'network-line-graph',
        contributor: 'network-line-graph'
      }
    },
  'GPUNetworkLineGraph great-circle, base edges above the maximum, arcs and banned turns at the binding limit':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'topology edges with a great-circle spatialContext',
        received: 8388609,
        expected: {
          maximum: 8388608
        },
        id: 'network-line-graph',
        contributor: 'network-line-graph'
      }
    },
  'GPUNetworkNoding intersection capacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'intersectionCapacity',
      received: 1048577,
      expected: {
        minimum: 1,
        maximum: 1048576
      },
      id: 'network-noding',
      contributor: 'network-noding'
    }
  },
  'GPUNetworkAudit node rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'network.nodeCount',
      received: 1048577,
      expected: {minimum: 1, maximum: 1048576},
      id: 'network-audit',
      contributor: 'network-audit'
    }
  },
  'GPUNetworkAudit physical edge rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'network.edges.fromNodes rows',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'network-audit',
      contributor: 'network-audit'
    }
  },
  'GPUNetworkAudit issue rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.ids rows',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152},
      id: 'network-audit',
      contributor: 'network-audit'
    }
  },
  'GPUNetworkAudit component iterations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'network-audit',
      contributor: 'network-audit'
    }
  },
  'GPUNetworkAudit issue flags shorter than the issue table': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'output.issueFlags',
      received: 19,
      expected: {rows: 20},
      id: 'network-audit',
      contributor: 'network-audit'
    }
  },
  'GPUNetworkKFunction events at the pair-count limit, one-row blocks, over the command node budget':
    {
      phase: 'construction',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'estimated command node count',
        received: 1112384,
        expected: {
          maximum: 32768
        },
        id: 'network-k-function',
        contributor: 'network-k-function'
      }
    },
  'GPUNetworkCostMatrix lane count 1, 40 rows, maximum rounds, over the command node budget': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 41041,
      expected: {
        maximum: 32768
      },
      id: 'network-cost-matrix',
      contributor: 'network-cost-matrix'
    }
  },
  'GPUNetworkStopTour over the exact stop cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'stopCount (matrix.rowCount)',
      received: 13,
      expected: {minimum: 2, maximum: 12},
      id: 'network-stop-tour',
      contributor: 'network-stop-tour'
    }
  },
  'GPUNetworkStopTour over the 2-opt stop cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'stopCount (matrix.rowCount)',
      received: 129,
      expected: {minimum: 2, maximum: 128},
      id: 'network-stop-tour',
      contributor: 'network-stop-tour'
    }
  },
  'GPUNetworkCostTable lane count 1, 600 nodes, default rounds, over the command node budget': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 42002,
      expected: {
        maximum: 32768
      },
      id: 'network-cost-table',
      contributor: 'network-cost-table'
    }
  },
  'GPULocationAllocation p-median, 11,000 greedy steps, over the command node budget': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 33005,
      expected: {
        maximum: 32768
      },
      id: 'location-allocation',
      contributor: 'location-allocation'
    }
  },
  'GPUPointCloudNormalScale scale count one above 32': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radii.length',
      received: 33,
      expected: {
        minimum: 1,
        maximum: 32
      },
      id: 'gpu-pointcloud-normal-scale',
      contributor: 'gpu-pointcloud-normal-scale'
    }
  },
  'GPUPointCloudChange unindexed scan one core above the work limit': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'cores',
      received: false,
      expected:
        'cores x (reference + comparison) is 134234112, above the 134217728 limit of a scan without an index; pass grid',
      id: 'gpu-pointcloud-change',
      contributor: 'gpu-pointcloud-change'
    }
  },
  'GPUPointCloudChange sampling covariance one point above 32768 per cloud': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'samplingCovariance points per cloud',
      received: 32769,
      expected: {
        maximum: 32768
      },
      id: 'gpu-pointcloud-change',
      contributor: 'gpu-pointcloud-change'
    }
  },
  'GPUPointCloudNeighborhoods capacity one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'capacity',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'gpu-pointcloud-neighborhoods',
      contributor: 'gpu-pointcloud-neighborhoods'
    }
  },
  'GPUPointCloudNeighborhoods unindexed search one query above the work limit': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'queries',
      received: false,
      expected:
        'queries x positions is 134283264, above the 134217728 limit of a search without an index; pass grid',
      id: 'gpu-pointcloud-neighborhoods',
      contributor: 'gpu-pointcloud-neighborhoods'
    }
  },
  'GPUPointCloudNeighborhoods grid axis one above 16777216 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'gpu-pointcloud-neighborhoods',
      contributor: 'gpu-pointcloud-neighborhoods'
    }
  },
  'GPUPointCloudFeatures capacity one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'capacity',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'gpu-pointcloud-features',
      contributor: 'gpu-pointcloud-features'
    }
  },
  'GPUPointCloudStatisticalFilter capacity one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'capacity',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'gpu-pointcloud-statistical-filter',
      contributor: 'gpu-pointcloud-statistical-filter'
    }
  },
  'GPUPointCloudGround thirty-three radii': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radii.length',
      received: 33,
      expected: {
        minimum: 1,
        maximum: 32
      },
      id: 'gpu-pointcloud-ground',
      contributor: 'gpu-pointcloud-ground'
    }
  },
  'GPUPointCloudGround radius one above 32 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'radii[0]',
      received: 33,
      expected: {
        minimum: 1,
        maximum: 32
      },
      id: 'gpu-pointcloud-ground',
      contributor: 'gpu-pointcloud-ground'
    }
  },
  'GPUPointCloudSMRF window one above 64 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'window in cells',
      received: 65,
      expected: {
        minimum: 1,
        maximum: 64
      },
      id: 'gpu-pointcloud-smrf',
      contributor: 'gpu-pointcloud-smrf'
    }
  },
  'GPUPointCloudSMRF cut one above 32 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'cut in cells',
      received: 33,
      expected: {
        minimum: 0,
        maximum: 32
      },
      id: 'gpu-pointcloud-smrf',
      contributor: 'gpu-pointcloud-smrf'
    }
  },
  'GPUPointCloudICP maximumIterations one above 100': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 101,
      expected: {
        minimum: 1,
        maximum: 100
      },
      id: 'gpu-pointcloud-icp',
      contributor: 'gpu-pointcloud-icp'
    }
  },
  'GPUPointCloudICP unindexed search one source point above the work limit': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'source',
      received: false,
      expected:
        'source x target is 134225920, above the 134217728 limit of a search without an index; pass targetGrid',
      id: 'gpu-pointcloud-icp',
      contributor: 'gpu-pointcloud-icp'
    }
  },
  'GPUPointCloudHeight inverse-distance power one above 8': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'interpolation.power',
      received: false,
      expected:
        'interpolation.power must be positive in float32 and at most GPU_POINT_CLOUD_MAXIMUM_IDW_POWER (8)',
      id: 'gpu-pointcloud-height',
      contributor: 'gpu-pointcloud-height'
    }
  },
  'GPUPointCloudChange indexed cylinder visiting 102 cells per axis': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'each',
      received: false,
      expected:
        'each core would visit 1061208 grid cells, above the 1048576 limit; enlarge the grid cellSize',
      id: 'gpu-pointcloud-change',
      contributor: 'gpu-pointcloud-change'
    }
  },
  'GPUPointCloudNeighborhoods grid of more than 4294967294 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 4294967296,
      expected: {
        maximum: 4294967294
      },
      id: 'gpu-pointcloud-neighborhoods',
      contributor: 'gpu-pointcloud-neighborhoods'
    }
  },
  'GPUPointCloudHeight inverse-distance reach one above 64 cells': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'interpolation.radius in cells',
      received: 65,
      expected: {
        maximum: 64
      },
      id: 'gpu-pointcloud-height',
      contributor: 'gpu-pointcloud-height'
    }
  },
  'GPUMultipleTestingAdjustment none one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binding 0 chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'multiple-testing-adjustment',
      contributor: 'multiple-testing-adjustment'
    }
  },
  'GPUMultipleTestingAdjustment bonferroni one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binding 0 chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'multiple-testing-adjustment',
      contributor: 'multiple-testing-adjustment'
    }
  },
  'GPUMultipleTestingAdjustment holm one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binding 0 chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'multiple-testing-adjustment',
      contributor: 'multiple-testing-adjustment'
    }
  },
  'GPUMultipleTestingAdjustment benjamini-hochberg one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binding 0 chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'multiple-testing-adjustment',
      contributor: 'multiple-testing-adjustment'
    }
  },
  'GPUMultipleTestingAdjustment benjamini-yekutieli one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'binding 0 chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'multiple-testing-adjustment',
      contributor: 'multiple-testing-adjustment'
    }
  },
  'GPUGlobalPermutationTest moran permutations x row blocks above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutations x row blocks',
      received: 16777232,
      expected: {
        maximum: 16777215
      },
      id: 'global-moran',
      contributor: 'global-moran'
    }
  },
  'GPUGlobalPermutationTest geary permutations x row blocks above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutations x row blocks',
      received: 16777232,
      expected: {
        maximum: 16777215
      },
      id: 'global-geary',
      contributor: 'global-geary'
    }
  },
  'GPUGlobalPermutationTest getisOrdG permutations x row blocks above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutations x row blocks',
      received: 16777232,
      expected: {
        maximum: 16777215
      },
      id: 'global-getisOrdG',
      contributor: 'global-getisOrdG'
    }
  },
  'GPUGlobalPermutationTest bivariateMoran permutations x row blocks above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutations x row blocks',
      received: 16777232,
      expected: {
        maximum: 16777215
      },
      id: 'global-bivariateMoran',
      contributor: 'global-bivariateMoran'
    }
  },
  'GPUGlobalPermutationTest leesL permutations x row blocks above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'permutations x row blocks',
      received: 16777232,
      expected: {
        maximum: 16777215
      },
      id: 'global-leesL',
      contributor: 'global-leesL'
    }
  },
  'GPUSpatialRegressionDiagnostics restandardize false rows above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rows x (predictorCount + 3)',
      received: 33554448,
      expected: {
        maximum: 33554432
      },
      id: 'spatial-regression-diagnostics',
      contributor: 'spatial-regression-diagnostics'
    }
  },
  'GPUSpatialRegressionDiagnostics restandardize true rows above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rows x (predictorCount + 3)',
      received: 33554448,
      expected: {
        maximum: 33554432
      },
      id: 'spatial-regression-diagnostics',
      contributor: 'spatial-regression-diagnostics'
    }
  },
  'GPUForcingSchedule timestamps above the maximum knot count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'timestamps rows',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'forcing-schedule',
      contributor: 'forcing-schedule'
    }
  },
  'GPUForcingSchedule gridded stack above the maximum value count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values rows',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432},
      id: 'forcing-schedule',
      contributor: 'forcing-schedule'
    }
  },
  'GPUForcingSchedule grid above the maximum output cell count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432},
      id: 'forcing-schedule',
      contributor: 'forcing-schedule'
    }
  },
  'GPURasterTracerTransport grid above the maximum cell count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 4194305,
      expected: {maximum: 4194304},
      id: 'GPURasterTracerTransport',
      contributor: 'GPURasterTracerTransport'
    }
  },
  'GPURasterTracerTransport iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'GPURasterTracerTransport',
      contributor: 'GPURasterTracerTransport'
    }
  },
  'GPUTerrainSedimentTransport grid above the maximum cell count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 2097153,
      expected: {maximum: 2097152},
      id: 'GPUTerrainSedimentTransport',
      contributor: 'GPUTerrainSedimentTransport'
    }
  },
  'GPUTerrainSedimentTransport step count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'flowSteps.length',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'GPUTerrainSedimentTransport',
      contributor: 'GPUTerrainSedimentTransport'
    }
  },
  'GPUTerrainDEMDifference grid above the maximum cell count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 8388609,
      expected: {maximum: 8388608, source: 'GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT'},
      id: 'terrain-dem-difference',
      contributor: 'terrain-dem-difference'
    }
  },
  'GPUTerrainRunoffMultilevelMonteCarlo runoff observations above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'observations.length',
      received: 5,
      expected: {minimum: 1, maximum: 4},
      id: 'terrain-runoff-multilevel-monte-carlo coarse',
      contributor: 'terrain-runoff-multilevel-monte-carlo coarse'
    }
  },
  'GPUTerrainRunoffMultilevelMonteCarlo runoff production capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumSampleCount',
      received: 9,
      expected: {minimum: 2, maximum: 8},
      id: 'terrain-runoff-multilevel-monte-carlo',
      contributor: 'terrain-runoff-multilevel-monte-carlo'
    }
  },
  'GPUTerrainRunoffMultilevelMonteCarlo runoff paths above the shared command limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'estimated command node count',
      received: 33_432,
      expected: {maximum: 32_768},
      id: 'terrain-runoff-multilevel-monte-carlo',
      contributor: 'terrain-runoff-multilevel-monte-carlo'
    }
  },
  'GPUTerrainRunoffEnsemble runoff worlds above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'worlds.length',
      received: 129,
      expected: {minimum: 1, maximum: 128},
      id: 'terrain-runoff-ensemble',
      contributor: 'terrain-runoff-ensemble'
    }
  },
  'GPUTerrainShallowWaterRunoff predicted cell edges above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'predicted cell edges',
      received: 32896,
      expected: {
        maximum: 32768,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'use smaller terrain tiles'
      },
      id: 'terrain-shallow-water-runoff',
      contributor: 'terrain-shallow-water-runoff'
    }
  },
  'GPUVegetationStandModel grid above the maximum cell count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 1049600,
      expected: {maximum: 1048576},
      id: 'vegetation-stand-model',
      contributor: 'vegetation-stand-model'
    }
  },
  'GPUVegetationStandModel species count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.species.length',
      received: 9,
      expected: {minimum: 1, maximum: 8},
      id: 'vegetation-stand-model',
      contributor: 'vegetation-stand-model'
    }
  },
  'GPUVegetationStandModel iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 129,
      expected: {minimum: 0, maximum: 128},
      id: 'vegetation-stand-model',
      contributor: 'vegetation-stand-model'
    }
  },
  'GPUTerrainAdaptiveMesh grid side above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.width',
      received: 1026,
      expected: {minimum: 2, maximum: 1025},
      id: 'terrain-adaptive-mesh',
      contributor: 'terrain-adaptive-mesh'
    }
  },
  'GPULabelConflictGraph candidate count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'boxes length',
      received: 16385,
      expected: {minimum: 0, maximum: 16384},
      id: 'label-conflict-graph',
      contributor: 'label-conflict-graph'
    }
  },
  'GPULabelConflictGraph pair capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumPairs',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'label-conflict-graph',
      contributor: 'label-conflict-graph'
    }
  },
  'GPUFeatureDisplacement positions above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'feature-displacement',
      contributor: 'feature-displacement'
    }
  },
  'GPUFeatureDisplacement grid side above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'gridSide',
      received: 513,
      expected: {minimum: 3, maximum: 512},
      id: 'feature-displacement',
      contributor: 'feature-displacement'
    }
  },
  'GPUFeatureDisplacement candidate capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidateCapacity',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'feature-displacement',
      contributor: 'feature-displacement'
    }
  },
  'GPUFeatureDisplacement iteration budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'feature-displacement',
      contributor: 'feature-displacement'
    }
  },
  'GPUFootprintRegularization position capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.positions length',
      received: 1310721,
      expected: {minimum: 0, maximum: 1310720},
      id: 'footprint-regularization',
      contributor: 'footprint-regularization'
    }
  },
  'GPUFootprintRegularization ring offsets above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.ringOffsets length',
      received: 262146,
      expected: {minimum: 1, maximum: 262145},
      id: 'footprint-regularization',
      contributor: 'footprint-regularization'
    }
  },
  'GPUFootprintRegularization polygon offsets above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.polygonOffsets length',
      received: 262146,
      expected: {minimum: 1, maximum: 262145},
      id: 'footprint-regularization',
      contributor: 'footprint-regularization'
    }
  },
  'GPUFootprintRegularization parameter view shorter than three words': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 2,
      expected: {rows: 3},
      id: 'footprint-regularization',
      contributor: 'footprint-regularization'
    }
  },
  'GPUPredictionReconciliation live prediction count above one row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'predictionCount',
      received: 2,
      expected: {rows: 1},
      id: 'GPUPredictionReconciliation',
      contributor: 'GPUPredictionReconciliation'
    }
  },
  'GPUPredictionReconciliation candidate capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidateCapacity',
      received: 262145,
      expected: {minimum: 1, maximum: 262144},
      id: 'GPUPredictionReconciliation',
      contributor: 'GPUPredictionReconciliation'
    }
  },
  'GPUPredictionReconciliation vertex bound above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumVerticesPerFeature',
      received: 65,
      expected: {minimum: 3, maximum: 64},
      id: 'GPUPredictionReconciliation',
      contributor: 'GPUPredictionReconciliation'
    }
  },
  'GPUPredictionReconciliation insufficient storage bindings': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'storage bindings per pass',
      received: 8,
      expected: {maximum: 7},
      id: 'GPUPredictionReconciliation',
      contributor: 'GPUPredictionReconciliation'
    }
  },
  'GPUObjectAgreement prediction capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'reconciliation.prediction.matchRows.length',
      received: 16385,
      expected: {minimum: 0, maximum: 16384},
      id: 'object-agreement',
      contributor: 'object-agreement'
    }
  },
  'GPUObjectAgreement threshold view above one row': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 2,
      expected: {rows: 1},
      id: 'object-agreement',
      contributor: 'object-agreement'
    }
  },
  'GPUBinaryExtentAgreement event class index above one': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positiveClassIndex',
      received: 2,
      expected: {minimum: 0, maximum: 1},
      id: 'binary-extent-agreement',
      contributor: 'binary-extent-agreement'
    }
  },
  'GPUWindingNumber triangle count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'triangles.length',
      received: 16385,
      expected: {minimum: 0, maximum: 16384},
      id: 'winding-number',
      contributor: 'winding-number'
    }
  },
  'GPUWindingNumber ring vertex count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 16385,
      expected: {minimum: 3, maximum: 16384},
      id: 'winding-number',
      contributor: 'winding-number'
    }
  },
  'GPUWindingNumber tile budget above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 257,
      expected: {minimum: 0, maximum: 256},
      id: 'winding-number',
      contributor: 'winding-number'
    }
  },
  'GPUMeshSimplification input vertex capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.positions.length',
      received: 131073,
      expected: {minimum: 0, maximum: 131072},
      id: 'mesh-simplification',
      contributor: 'mesh-simplification'
    }
  },
  'GPUMeshSampling vertex capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'mesh.positions.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608},
      id: 'mesh-sampling',
      contributor: 'mesh-sampling'
    }
  },
  'GPUMeshSampling triangle capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'mesh.triangles.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608},
      id: 'mesh-sampling',
      contributor: 'mesh-sampling'
    }
  },
  'GPUMeshSampling output capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.ids.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608},
      id: 'mesh-sampling',
      contributor: 'mesh-sampling'
    }
  },
  'GPUMeshSampling sample count above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sampleCount',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608},
      id: 'mesh-sampling',
      contributor: 'mesh-sampling'
    }
  },
  'GPUMeshSampling overlapping aligned count bindings': {
    phase: 'construction',
    validation: {
      code: 'REQUIREMENT',
      path: 'output.status.count',
      received: false,
      expected:
        'output.status.count chunk 0 and output.status.requiredCount chunk 0 aligned binding byte ranges must not overlap',
      id: 'mesh-sampling',
      contributor: 'mesh-sampling'
    }
  },
  'GPUMeshMeasures position capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'mesh.positions.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608},
      id: 'mesh-measures',
      contributor: 'mesh-measures'
    }
  },
  'GPUMeshMeasures triangle capacity above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'mesh.triangles.length',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576},
      id: 'mesh-measures',
      contributor: 'mesh-measures'
    }
  },
  'GPUProbabilisticGeometry scalar probability interval destination': {
    phase: 'construction',
    validation: {
      code: 'VIEW_FORMAT',
      path: 'output.probabilityInterval',
      received: 'float32',
      expected: {formats: ['float32x2'], packed: true, byteAlignment: 4},
      id: 'probabilistic-geometry',
      contributor: 'GPUProbabilisticGeometry'
    }
  },
  'GPUSegmentIntersection vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'left.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'segment-intersection',
      contributor: 'segment-intersection'
    }
  },
  'GPUGeometryPredicates polygons above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'geometry.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'geometry-predicates',
      contributor: 'geometry-predicates'
    }
  },
  'GPULineNoding vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'line-noding',
      contributor: 'line-noding'
    }
  },
  'GPULineNoding piece bound above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines + 4 x intersectionCapacity',
      received: 4194308,
      expected: {
        maximum: 4194304
      },
      id: 'line-noding',
      contributor: 'line-noding'
    }
  },
  'GPUPolygonize vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'polygonize',
      contributor: 'polygonize'
    }
  },
  'GPUMakeValid vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'make-valid',
      contributor: 'make-valid'
    }
  },
  'GPUGeometryValidity polygons above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'polygons.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'geometry-validity',
      contributor: 'geometry-validity'
    }
  },
  'GPULineClipByPolygon line vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows + 2 x intersectionCapacity',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'line-clip-by-polygon',
      contributor: 'line-clip-by-polygon'
    }
  },
  'GPULineClipByPolygon polygon vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'polygons.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'line-clip-by-polygon',
      contributor: 'line-clip-by-polygon'
    }
  },
  'GPULineClipByPolygon sub-piece bound above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows + 2 x intersectionCapacity',
      received: 4194306,
      expected: {
        maximum: 4194304
      },
      id: 'line-clip-by-polygon',
      contributor: 'line-clip-by-polygon'
    }
  },
  'GPUSharedPaths vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'left.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'shared-paths',
      contributor: 'shared-paths'
    }
  },
  'GPUSharedPaths intersections above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'intersectionCapacity',
      received: 2796203,
      expected: {
        minimum: 1,
        maximum: 2796202
      },
      id: 'shared-paths',
      contributor: 'shared-paths'
    }
  },
  'GPULineSplit vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'line-split',
      contributor: 'line-split'
    }
  },
  'GPULineSplit piece bound above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'lines + 4 x intersectionCapacity',
      received: 4194308,
      expected: {
        maximum: 4194304
      },
      id: 'line-split',
      contributor: 'line-split'
    }
  },
  'GPUPolygonOverlay vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'hotPixelSegmentTables',
      received: 600871040,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce capacities or split input features'
      },
      id: 'polygon-overlay',
      contributor: 'polygon-overlay'
    }
  },
  'GPUPolygonOverlay hot pixels above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'hotPixelSegmentTables',
      received: 134217856,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce capacities or split input features'
      },
      id: 'polygon-overlay',
      contributor: 'polygon-overlay'
    }
  },
  'GPUCoverageSimplification vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'coverage-simplification',
      contributor: 'coverage-simplification'
    }
  },
  'GPUCoverageValidity vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'segmentTable',
      received: 134217760,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'split the input or reduce capacity'
      },
      id: 'coverage-validity',
      contributor: 'coverage-validity'
    }
  },
  'GPULineDensity grid above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columns x rows',
      received: 16777216,
      expected: {
        maximum: 16777215
      },
      id: 'line-density',
      contributor: 'line-density'
    }
  },
  'GPULineLengthPerPolygon positions above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'line-length-per-polygon',
      contributor: 'line-length-per-polygon'
    }
  },
  'GPULinearReferencing planar queries above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'queryPositions chunk rows',
      received: 3728271,
      expected: {
        maximum: 3728270
      },
      id: 'linear-referencing',
      contributor: 'linear-referencing'
    }
  },
  'GPULineLocate events above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'eventLineIndices chunk rows',
      received: 5592406,
      expected: {
        maximum: 5592405
      },
      id: 'line-locate',
      contributor: 'line-locate'
    }
  },
  'GPUBufferSurface polygons above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'hotPixelSegmentTables',
      received: 134221952,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce capacities or split input features'
      },
      id: 'buffer-surface',
      contributor: 'buffer-surface'
    }
  },
  'GPUPolygonTriangulation vertices above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scratch nodes',
      received: 4793497,
      expected: {
        maximum: 4793490
      },
      id: 'polygon-triangulation',
      contributor: 'polygon-triangulation'
    }
  },
  'GPUMinimumClearance polygons above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'geometry.positions rows',
      received: 4194305,
      expected: {
        maximum: 4194304
      },
      id: 'minimum-clearance',
      contributor: 'minimum-clearance'
    }
  },
  'GPULineLengthPerPolygon every output, maximum crossings 1025': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCrossingCount',
      received: 1025,
      expected: {
        minimum: 1,
        maximum: 1024
      },
      id: 'line-length-per-polygon',
      contributor: 'line-length-per-polygon'
    }
  },
  'GPULineLengthPerPolygon every output, maximum crossings 4294967295': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCrossingCount',
      received: 4294967295,
      expected: {
        minimum: 1,
        maximum: 1024
      },
      id: 'line-length-per-polygon',
      contributor: 'line-length-per-polygon'
    }
  },
  'GPUOffsetCurve one vertex with quadSegments above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'quadSegments',
      received: 257,
      expected: {
        minimum: 1,
        maximum: 256
      },
      id: 'offset-curve',
      contributor: 'offset-curve'
    }
  },
  'GPURandomPointsInPolygon triangulation scratch above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scratch nodes',
      received: 4793504,
      expected: {
        maximum: 4793490
      },
      id: 'random-points-in-polygon',
      contributor: 'random-points-in-polygon'
    }
  },
  'GPULineLengthPerPolygon pairs above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pairCapacity',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'line-length-per-polygon',
      contributor: 'line-length-per-polygon'
    }
  },
  'GPULinearReferencing great-circle positions above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows',
      received: 2097153,
      expected: {
        maximum: 2097152
      },
      id: 'linear-referencing',
      contributor: 'linear-referencing'
    }
  },
  'GPUBufferSurface lines above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'hotPixelSegmentTables',
      received: 134219520,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce capacities or split input features'
      },
      id: 'buffer-surface',
      contributor: 'buffer-surface'
    }
  },
  'GPUPolygonTriangulation vertices above the maximum without z-order hash': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scratch nodes',
      received: 8388610,
      expected: {
        maximum: 8388608
      },
      id: 'polygon-triangulation',
      contributor: 'polygon-triangulation'
    }
  },
  'GPULinearReferencing planar positions above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'linear-referencing',
      contributor: 'linear-referencing'
    }
  },
  'GPUCellCover quadbin candidateCapacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'candidateCapacity',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'cell-cover',
      contributor: 'cell-cover'
    }
  },
  'GPUCellCover quadbin edge slab entries above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions rows + edgeSlabEntryCapacity',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'cell-cover',
      contributor: 'cell-cover'
    }
  },
  'GPUCellWeights radius-eight rows above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'cells.length',
      received: 77315,
      expected: {minimum: 1, maximum: 77314},
      id: 'cell-weights',
      contributor: 'cell-weights'
    }
  },
  'GPUCellWeights CSR slots above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.neighbors.length',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432},
      id: 'cell-weights',
      contributor: 'cell-weights'
    }
  },
  'GPUNeighborSearch radius gridSize above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'REQUIREMENT',
      path: 'gridSize',
      received: false,
      expected:
        'gridSize cells needs 134217732 bytes, above the device limit of 134217728; reduce rows, grid size or neighborCount, or use smaller independent queries',
      id: 'neighbor-search',
      contributor: 'neighbor-search'
    }
  },
  'GPUNearestFeatureJoin neighbors node table above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'node table words (leafCapacity, queries)',
      received: 41943037,
      expected: {
        maximum: 33554432
      },
      id: 'nearest-feature-join',
      contributor: 'nearest-feature-join'
    }
  },
  'GPUSpatialJoinCandidates polygons pair capacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.leftRows.length',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'spatial-join-candidates',
      contributor: 'spatial-join-candidates'
    }
  },
  'GPUTrackSimilarity pairs above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pairA.length',
      received: 16777216,
      expected: {
        minimum: 0,
        maximum: 16777215
      },
      id: 'track-similarity',
      contributor: 'track-similarity'
    }
  },
  'GPUTrajectoryEncounters lattice above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columns x rows x bucketCount',
      received: 33556232,
      expected: {
        maximum: 33554431
      },
      id: 'trajectory-encounters',
      contributor: 'trajectory-encounters'
    }
  },
  'GPUTrajectoryConvoys trackCount above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'trackCount',
      received: 33,
      expected: {minimum: 2, maximum: 32},
      id: 'trajectory-convoys',
      contributor: 'trajectory-convoys'
    }
  },
  'GPUTrajectoryConvoys bucketCount above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'bucketCount',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'trajectory-convoys',
      contributor: 'trajectory-convoys'
    }
  },
  'GPUTrajectoryPlayhead tracks above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tracks',
      received: 6710887,
      expected: {
        maximum: 6710886
      },
      id: 'trajectory-playhead',
      contributor: 'trajectory-playhead'
    }
  },
  'GPUHuffTradeAreas normalization scratch one row above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'normalization scratch',
      received: 134217744,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce row or group counts'
      },
      id: 'huff-trade-areas',
      contributor: 'huff-trade-areas'
    }
  },
  'GPUKernelDensity index grid above the maximum gaussian': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'indexGridSize cells',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'kernel-density',
      contributor: 'kernel-density'
    }
  },
  'GPUKernelDensity index grid above the maximum epanechnikov': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'indexGridSize cells',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'kernel-density',
      contributor: 'kernel-density'
    }
  },
  'GPUArealInterpolation cells above the maximum, pairs at the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sourceZones rows',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'areal-interpolation',
      contributor: 'areal-interpolation'
    }
  },
  'GPUArealInterpolation cells at the maximum, pairs above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'pair slots (output.weights.neighbors rows, cells)',
      received: 33554431,
      expected: {
        maximum: 16777215
      },
      id: 'areal-interpolation',
      contributor: 'areal-interpolation'
    }
  },
  'GPUDotDensity capacity above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.positions rows',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'dot-density',
      contributor: 'dot-density'
    }
  },
  'GPULocationAllocation facilities above the maximum set-covering': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'facilityCount',
      received: 16777217,
      expected: {
        minimum: 1,
        maximum: 16777216
      },
      id: 'location-allocation',
      contributor: 'location-allocation'
    }
  },
  'GPULocationAllocation sparse entries above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sparseCosts entries',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'location-allocation',
      contributor: 'location-allocation'
    }
  },
  'GPUSimilarLocations columns above the maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'columnCount',
      received: 16777216,
      expected: {
        minimum: 1,
        maximum: 16777215
      },
      id: 'similar-locations',
      contributor: 'similar-locations'
    }
  },
  'GPUDBSCAN rows and clusters, index grid above the maximum atomic': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'gridSize cells',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'spatial-clustering',
      contributor: 'spatial-clustering'
    }
  },
  'GPUDBSCAN rows and clusters, index grid at the maximum sorted, clusters above the sorted maximum':
    {
      phase: 'construction',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'clusters.ids rows with sorted centroid sums',
        received: 16777216,
        expected: {
          maximum: 16777215
        },
        id: 'spatial-clustering',
        contributor: 'spatial-clustering'
      }
    },
  'GPUDBSCAN rows and clusters, index grid above the maximum sorted, clusters above the sorted maximum':
    {
      phase: 'construction',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'clusters.ids rows with sorted centroid sums',
        received: 16777216,
        expected: {
          maximum: 16777215
        },
        id: 'spatial-clustering',
        contributor: 'spatial-clustering'
      }
    },
  'GPUDBSCAN rows and clusters, index grid above the maximum sorted below the segment-sum dispatch limit':
    {
      phase: 'declaration',
      validation: {
        code: 'INTEGER_RANGE',
        path: 'gridSize cells',
        received: 33554432,
        expected: {
          maximum: 33554431
        },
        id: 'spatial-clustering',
        contributor: 'spatial-clustering'
      }
    },
  'GPUInverseDistanceWeighting index grid above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'indexGridSize cells',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'inverse-distance-weighting',
      contributor: 'inverse-distance-weighting'
    }
  },
  'GPUKriging index grid above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'indexGridSize cells',
      received: 33554432,
      expected: {
        maximum: 33554431
      },
      id: 'kriging',
      contributor: 'kriging'
    }
  },
  'GPUSkaterRegions slots 16 columns above the maximum 1024 regions': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'weights.neighbors rows x (2 + columnCount)',
      received: 33554448,
      expected: {
        maximum: 33554432
      },
      id: 'skater-regions',
      contributor: 'skater-regions'
    }
  },
  'GPURegionPartitionEvaluation rows above the maximum 1 columns': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'labels rows',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'region-partition-evaluation',
      contributor: 'region-partition-evaluation'
    }
  },
  'GPUAZPRegions slots above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'weights.neighbors rows',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'azp-regions',
      contributor: 'azp-regions'
    }
  },
  'GPUWardRegions slots above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'weights.neighbors rows',
      received: 16777217,
      expected: {
        maximum: 16777216
      },
      id: 'ward-regions',
      contributor: 'ward-regions'
    }
  },
  'GPUMaxPRegions slots above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'weights.neighbors rows',
      received: 8388609,
      expected: {
        maximum: 8388608
      },
      id: 'max-p-regions',
      contributor: 'max-p-regions'
    }
  },
  'addSparseResistanceConnectivityRecipe vertices above the maximum': {
    phase: 'declaration'
  },
  'addSparseResistanceConnectivityRecipe edges above the maximum': {
    phase: 'declaration'
  },
  'addRasterResistanceConnectivityRecipe grid cells above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cells (width * height)',
      received: 1049600,
      expected: {
        maximum: 1048576
      },
      id: 'raster-resistance-connectivity',
      contributor: 'raster-resistance-connectivity'
    }
  },
  'addRasterResistanceConnectivityRecipe edge slots above the maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'edge slots (grid cells * 4 for neighborhood 8)',
      received: 2101248,
      expected: {
        maximum: 2097152
      },
      id: 'raster-resistance-connectivity',
      contributor: 'raster-resistance-connectivity'
    }
  },
  'GPUSplatAttributeRaster width-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatAttributeRaster height-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatAttributeRaster tileSize-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatAttributeRaster maximumTileSplats-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatAttributeRaster components-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'components',
      received: 5,
      expected: {minimum: 1, maximum: 4, source: 'MAXIMUM_ATTRIBUTE_COMPONENTS'},
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatAttributeRaster first raster row above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'values chunk 0',
      received: 134348800,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-attribute-raster',
      contributor: 'gpu-splat-attribute-raster'
    }
  },
  'GPUSplatPrincipalAxes scene row count one above the binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 5592406,
      expected: {minimum: 0, maximum: 5592405, source: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS'},
      id: 'gpu-splat-principal-axes',
      contributor: 'gpu-splat-principal-axes'
    }
  },
  'GPUSplatChangeDetection width-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-change-detection',
      contributor: 'gpu-splat-change-detection'
    }
  },
  'GPUSplatChangeDetection height-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-change-detection',
      contributor: 'gpu-splat-change-detection'
    }
  },
  'GPUSplatChangeDetection pixels-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width * height',
      received: 4194305,
      expected: {minimum: 1, maximum: 4194304, source: 'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS'},
      id: 'gpu-splat-change-detection',
      contributor: 'gpu-splat-change-detection'
    }
  },
  'GPUSplatClustering scene row count one above the edge binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS'},
      id: 'gpu-splat-clustering',
      contributor: 'gpu-splat-clustering'
    }
  },
  'GPUSplatClustering neighbor capacity one above the walk cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-clustering',
      contributor: 'gpu-splat-clustering'
    }
  },
  'GPUSplatClustering iteration count one above the unroll cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 65,
      expected: {minimum: 0, maximum: 64, source: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS'},
      id: 'gpu-splat-clustering',
      contributor: 'gpu-splat-clustering'
    }
  },
  'GPUSplatClustering minimum cluster size one above the scene cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'minimumClusterSize',
      received: 524289,
      expected: {minimum: 1, maximum: 524288, source: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS'},
      id: 'gpu-splat-clustering',
      contributor: 'gpu-splat-clustering'
    }
  },
  'GPUSplatSemanticComponents rows above the page cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'input.labels.length',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS'},
      id: 'gpu-splat-semantic-components',
      contributor: 'GPUSplatSemanticComponents'
    }
  },
  'GPUSplatSemanticComponents neighbor stride above the cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-semantic-components',
      contributor: 'gpu-splat-semantic-components'
    }
  },
  'GPUSplatSemanticComponents round budget above the cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 65,
      expected: {
        minimum: 0,
        maximum: 64,
        source: 'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS'
      },
      id: 'gpu-splat-semantic-components',
      contributor: 'gpu-splat-semantic-components'
    }
  },
  'GPUSplatSemanticComponents literal score cutoff above one': {
    phase: 'construction',
    validation: {
      code: 'NUMBER_RANGE',
      path: 'minimumSimilarity',
      received: 2,
      expected: {minimum: -1, maximum: 1, precision: 'float32'},
      id: 'gpu-splat-semantic-components',
      contributor: 'gpu-splat-semantic-components'
    }
  },
  'GPUSplatTrainingStep width one above 256': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'gpu-splat-training-step',
      contributor: 'gpu-splat-training-step'
    }
  },
  'GPUSplatTrainingStep height one above 256': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'gpu-splat-training-step',
      contributor: 'gpu-splat-training-step'
    }
  },
  'GPUSplatTrainingStep splat count one above 256': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'depths.length',
      received: 257,
      expected: {minimum: 1, maximum: 256},
      id: 'gpu-splat-training-step',
      contributor: 'gpu-splat-training-step'
    }
  },
  'GPUSplatTrainingStep tile candidate cap one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65,
      expected: {minimum: 1, maximum: 64},
      id: 'gpu-splat-training-step',
      contributor: 'gpu-splat-training-step'
    }
  },
  'GPUSplatTrainingStep maximumIterations one above 10000': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumIterations',
      received: 10001,
      expected: {minimum: 1, maximum: 10000},
      id: 'gpu-splat-training-step',
      contributor: 'gpu-splat-training-step'
    }
  },
  'GPUSplatTrainingProjection splat count one above 256': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 257,
      expected: {minimum: 1, maximum: 256, source: 'GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS'},
      id: 'gpu-splat-training-projection',
      contributor: 'gpu-splat-training-projection'
    }
  },
  'GPUSplatTrainingProjection appearance one row short': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'appearance',
      received: 255,
      expected: {rows: 256},
      id: 'gpu-splat-training-projection',
      contributor: 'gpu-splat-training-projection'
    }
  },
  'GPUSplatTrainingProjectionAdjoint splat count one above 256': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'positions.length',
      received: 257,
      expected: {minimum: 1, maximum: 256, source: 'GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS'},
      id: 'gpu-splat-training-projection-adjoint',
      contributor: 'gpu-splat-training-projection-adjoint'
    }
  },
  'GPUSplatTrainingProjectionAdjoint projection validity one row short': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'projectionValidity',
      received: 255,
      expected: {rows: 256},
      id: 'gpu-splat-training-projection-adjoint',
      contributor: 'gpu-splat-training-projection-adjoint'
    }
  },
  'GPUSplatCoverage width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatCoverage height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatCoverage tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatCoverage walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatCoverage first raster row above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.validity chunk 0',
      received: 134250496,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatContribution width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution frame count one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame count',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution term count one above uint32': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sum of frame width * height',
      received: 4294967296,
      expected: {
        minimum: 1,
        maximum: 4294967295,
        source: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT'
      },
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatContribution row count one above core frame binding': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene rowCount',
      received: 4194305,
      expected: {minimum: 0, maximum: 4194304, source: 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'},
      id: 'gpu-splat-contribution',
      contributor: 'gpu-splat-contribution'
    }
  },
  'GPUSplatDensity scene row count one above the binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_DENSITY_MAXIMUM_ROWS'},
      id: 'gpu-splat-density',
      contributor: 'gpu-splat-density'
    }
  },
  'GPUSplatDensity neighbor capacity one above the serial walk cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-density',
      contributor: 'gpu-splat-density'
    }
  },
  'GPUSplatDensity literal neighborCount one above the neighbor capacity': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighborCount',
      received: 3,
      expected: {minimum: 1, maximum: 2, source: 'neighbors.capacity'},
      id: 'gpu-splat-density',
      contributor: 'gpu-splat-density'
    }
  },
  'GPUSplatDepth width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth',
      contributor: 'gpu-splat-depth'
    }
  },
  'GPUSplatDepth height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth',
      contributor: 'gpu-splat-depth'
    }
  },
  'GPUSplatDepth tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-depth',
      contributor: 'gpu-splat-depth'
    }
  },
  'GPUSplatDepth walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-depth',
      contributor: 'gpu-splat-depth'
    }
  },
  'GPUSplatDepth first raster row above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'depth scratch',
      received: 134348800,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the image size or select fewer depth products'
      },
      id: 'gpu-splat-depth',
      contributor: 'gpu-splat-depth'
    }
  },
  'GPUSplatToDSM width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-to-dsm',
      contributor: 'gpu-splat-to-dsm'
    }
  },
  'GPUSplatToDSM height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-to-dsm',
      contributor: 'gpu-splat-to-dsm'
    }
  },
  'GPUSplatToDSM tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-to-dsm',
      contributor: 'gpu-splat-to-dsm'
    }
  },
  'GPUSplatToDSM walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-to-dsm',
      contributor: 'gpu-splat-to-dsm'
    }
  },
  'GPUSplatToDSM first height above the 128 MiB core raster binding': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.elevations chunk 0',
      received: 134250496,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-to-dsm',
      contributor: 'gpu-splat-to-dsm'
    }
  },
  'GPUSplatFrame width-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatFrame height-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatFrame tileSize-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatFrame tileCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'tile count',
      received: 33554432,
      expected: {maximum: 33554431, source: 'GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatFrame rowCount-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene rowCount',
      received: 4194305,
      expected: {minimum: 0, maximum: 4194304, source: 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatFrame pairCapacity-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.sceneRows.length',
      received: 33554433,
      expected: {minimum: 0, maximum: 33554432, source: 'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT'},
      id: 'gpu-splat-frame',
      contributor: 'gpu-splat-frame'
    }
  },
  'GPUSplatSimulateLiDAR ray cells one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRayCells',
      received: 24577,
      expected: {minimum: 1, maximum: 24576, source: 'GPU_SPLAT_MAXIMUM_RAY_CELLS'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR cell list one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellSplats',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR ordered responses one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellResponses',
      received: 129,
      expected: {minimum: 1, maximum: 128, source: 'GPU_SPLAT_MAXIMUM_CELL_RESPONSES'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR ray count one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'ray count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR scene rows one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR grid axis one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR grid volume one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR channelCount one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'channelCount',
      received: 2097153,
      expected: {minimum: 1, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR azimuthStepCount one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'azimuthStepCount',
      received: 2097153,
      expected: {minimum: 1, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR width one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 2097153,
      expected: {minimum: 1, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatSimulateLiDAR height one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 2097153,
      expected: {minimum: 1, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatVoxelMerge scene one above the row limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576, source: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS'},
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatVoxelMerge output capacity one above the row limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'outputCapacity',
      received: 1048577,
      expected: {
        minimum: 0,
        maximum: 1048576,
        source: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY'
      },
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatVoxelMerge voxel walk one above the retained source limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRowsPerVoxel',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL'},
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatVoxelMerge grid axis one above the cell limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatVoxelMerge grid volume one above the cell limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatVoxelMerge fit scratch one byte above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fit scratch',
      received: 120,
      expected: {
        maximum: 119,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce scene row count or outputCapacity'
      },
      id: 'gpu-splat-voxel-merge',
      contributor: 'gpu-splat-voxel-merge'
    }
  },
  'GPUSplatMeasurement grid cell count above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 524288,
      expected: {maximum: 262144},
      id: 'gpu-splat-measurement',
      contributor: 'gpu-splat-measurement'
    }
  },
  'GPUSplatMeasurement triangle capacity one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTriangles',
      received: 65537,
      expected: {minimum: 1, maximum: 65536},
      id: 'gpu-splat-measurement',
      contributor: 'gpu-splat-measurement'
    }
  },
  'GPUSplatMeasurement visit budget one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumVisitedNodes',
      received: 131072,
      expected: {minimum: 1, maximum: 131071},
      id: 'gpu-splat-measurement',
      contributor: 'gpu-splat-measurement'
    }
  },
  'GPUSplatMeasurement voxel reach one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumReachCells',
      received: 9,
      expected: {minimum: 1, maximum: 8},
      id: 'gpu-splat-measurement',
      contributor: 'gpu-splat-measurement'
    }
  },
  'GPUSplatToMesh voxel axis one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-to-mesh',
      contributor: 'gpu-splat-to-mesh'
    }
  },
  'GPUSplatToMesh voxel volume one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-to-mesh',
      contributor: 'gpu-splat-to-mesh'
    }
  },
  'GPUSplatToMesh triangle capacity one above maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.positions.length / 3 (triangle capacity)',
      received: 3728271,
      expected: {minimum: 0, maximum: 3728270, source: 'GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES'},
      id: 'gpu-splat-to-mesh',
      contributor: 'gpu-splat-to-mesh'
    }
  },
  'GPUSplatNormals covariance width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals covariance height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals covariance tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals covariance walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals depth width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals depth height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals covariance output one pixel above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.normals chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatNormals depth output one pixel above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.normals chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-normals',
      contributor: 'gpu-splat-normals'
    }
  },
  'GPUSplatOrthomosaic width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-orthomosaic',
      contributor: 'gpu-splat-orthomosaic'
    }
  },
  'GPUSplatOrthomosaic height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-orthomosaic',
      contributor: 'gpu-splat-orthomosaic'
    }
  },
  'GPUSplatOrthomosaic tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-orthomosaic',
      contributor: 'gpu-splat-orthomosaic'
    }
  },
  'GPUSplatOrthomosaic walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-orthomosaic',
      contributor: 'gpu-splat-orthomosaic'
    }
  },
  'GPUSplatOrthomosaic one raster row above the core RGBA binding maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'colors chunk 0',
      received: 134348800,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-orthomosaic',
      contributor: 'gpu-splat-orthomosaic'
    }
  },
  'GPUSplatOutlierDetection row count one above the list binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS'},
      id: 'gpu-splat-outlier-detection',
      contributor: 'gpu-splat-outlier-detection'
    }
  },
  'GPUSplatOutlierDetection list capacity one above nearest 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-outlier-detection',
      contributor: 'gpu-splat-outlier-detection'
    }
  },
  'GPUSplatOutlierDetection literal neighborCount one above nearest 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighborCount',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-outlier-detection',
      contributor: 'gpu-splat-outlier-detection'
    }
  },
  'GPUSplatOutlierDetection literal radius count threshold one above the row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'minimumNeighbors',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS'},
      id: 'gpu-splat-outlier-detection',
      contributor: 'gpu-splat-outlier-detection'
    }
  },
  'GPUSplatOverlap scene row count one above the binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 524289,
      expected: {minimum: 0, maximum: 524288, source: 'GPU_SPLAT_OVERLAP_MAXIMUM_ROWS'},
      id: 'gpu-splat-overlap',
      contributor: 'gpu-splat-overlap'
    }
  },
  'GPUSplatOverlap neighbor capacity one above the walk cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'},
      id: 'gpu-splat-overlap',
      contributor: 'gpu-splat-overlap'
    }
  },
  'GPUSplatElevationProfile width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatElevationProfile height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatElevationProfile tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatElevationProfile walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatElevationProfile row count one above 4194304': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.rowCount',
      received: 4194305,
      expected: {minimum: 0, maximum: 4194304, source: 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'},
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatElevationProfile station count one above 1048576': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'stations.length',
      received: 1048577,
      expected: {
        minimum: 0,
        maximum: 1048576,
        source: 'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT'
      },
      id: 'gpu-splat-elevation-profile',
      contributor: 'gpu-splat-elevation-profile'
    }
  },
  'GPUSplatRaycast ray cells one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRayCells',
      received: 24577,
      expected: {minimum: 1, maximum: 24576, source: 'GPU_SPLAT_MAXIMUM_RAY_CELLS'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast cell list one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellSplats',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast ordered responses one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellResponses',
      received: 129,
      expected: {minimum: 1, maximum: 128, source: 'GPU_SPLAT_MAXIMUM_CELL_RESPONSES'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast ray count one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'ray count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast scene rows one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast grid axis one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRaycast grid volume one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatRayGrid columns-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid rows-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[1]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid layers-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[2]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid cell-count-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'dimensions cell count',
      received: 33554432,
      expected: {maximum: 33554431, source: 'GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid scene-rows-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene rowCount',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid pair-capacity-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.sceneRows.length',
      received: 33554433,
      expected: {minimum: 0, maximum: 33554432, source: 'GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatRayGrid row-cell-cap-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRowCells',
      received: 65537,
      expected: {minimum: 0, maximum: 65536, source: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS'},
      id: 'gpu-splat-ray-grid',
      contributor: 'gpu-splat-ray-grid'
    }
  },
  'GPUSplatToPointCloud one sample per splat above the sampling cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'samplesPerSplat',
      received: 4097,
      expected: {
        minimum: 1,
        maximum: 4096,
        source: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT'
      },
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatToPointCloud one point above the maximum request': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count * samplesPerSplat',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS'},
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatToPointCloud one sigma above the support cap': {
    phase: 'construction',
    validation: {
      code: 'NUMBER_RANGE',
      path: 'maximumSigma',
      received: 9,
      expected: {minimum: 0, maximum: 8, precision: 'float32'},
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatToPointCloud seed one above the key word limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'seed',
      received: 4294967296,
      expected: {minimum: 0, maximum: 4294967295, source: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED'},
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatToPointCloud opacity threshold one above the normalized limit': {
    phase: 'construction',
    validation: {
      code: 'NUMBER_RANGE',
      path: 'minimumOpacity',
      received: 2,
      expected: {minimum: 0, maximum: 1, precision: 'float32'},
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatToPointCloud fallback flags one byte above the device binding size': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fallback flag scratch',
      received: 32,
      expected: {
        maximum: 31,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce samplesPerSplat or the scene row count'
      },
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatCrossSection width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-cross-section',
      contributor: 'gpu-splat-cross-section'
    }
  },
  'GPUSplatCrossSection height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-cross-section',
      contributor: 'gpu-splat-cross-section'
    }
  },
  'GPUSplatCrossSection tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-cross-section',
      contributor: 'gpu-splat-cross-section'
    }
  },
  'GPUSplatCrossSection walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-cross-section',
      contributor: 'gpu-splat-cross-section'
    }
  },
  'GPUSplatCrossSection first raster row above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.colors chunk 0',
      received: 134348800,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-cross-section',
      contributor: 'gpu-splat-cross-section'
    }
  },
  'GPUSplatShapeStatistics scene row count one above the binding cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS'},
      id: 'gpu-splat-shape-statistics',
      contributor: 'gpu-splat-shape-statistics'
    }
  },
  'GPUSplatSimplify scene one above the row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 1048577,
      expected: {minimum: 0, maximum: 1048576, source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify output one above the row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'outputCapacity',
      received: 1048577,
      expected: {
        minimum: 0,
        maximum: 1048576,
        source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY'
      },
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify fit walk one above the group cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRowsPerGroup',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify colour one above the bin cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'key.colorLevels',
      received: 257,
      expected: {minimum: 1, maximum: 256, source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify normal one above the bin cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'key.normalLevels',
      received: 257,
      expected: {minimum: 1, maximum: 256, source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify composite key one above the packed bit cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'key combined bit count',
      received: 63,
      expected: {minimum: 0, maximum: 62, source: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify grid axis one above the cell cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify grid volume one above the cell cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSimplify fit scratch one byte above the binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'fit scratch',
      received: 320,
      expected: {
        maximum: 319,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce scene row count or outputCapacity'
      },
      id: 'gpu-splat-simplify',
      contributor: 'gpu-splat-simplify'
    }
  },
  'GPUSplatSkyViewFactor directions one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'directionCount',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor sectors one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'sectorCount',
      received: 33,
      expected: {minimum: 1, maximum: 32, source: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor pairs one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targets.length * directionCount',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor ray cells one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRayCells',
      received: 24577,
      expected: {minimum: 1, maximum: 24576, source: 'GPU_SPLAT_MAXIMUM_RAY_CELLS'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor cell candidates one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellSplats',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor scene rows one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor grid axis one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor grid volume one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSkyViewFactor one target above the openness output binding': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'openness chunk 0',
      received: 134217856,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSolarExposure direction count one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'directionCount',
      received: 8193,
      expected: {minimum: 0, maximum: 8192, source: 'GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure target-direction count one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targets.length * directionCount',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_COUNT'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure ray cells one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumRayCells',
      received: 24577,
      expected: {minimum: 1, maximum: 24576, source: 'GPU_SPLAT_MAXIMUM_RAY_CELLS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure cell list one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumCellSplats',
      received: 4097,
      expected: {minimum: 1, maximum: 4096, source: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure scene rows one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 2097153,
      expected: {minimum: 0, maximum: 2097152, source: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure grid axis one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatSolarExposure grid volume one above cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatViewColor degree 3 one row above the portable cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'coefficients.length / 16 (Gaussian rows)',
      received: 699051,
      expected: {
        minimum: 0,
        maximum: 699050,
        source: 'degree-dependent packed storage binding row limit'
      },
      id: 'gpu-splat-view-color',
      contributor: 'gpu-splat-view-color'
    }
  },
  'GPUSplatSHRotation degree 3 one row above the portable cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'coefficients.length / 16 (Gaussian rows)',
      received: 699051,
      expected: {
        minimum: 0,
        maximum: 699050,
        source: 'degree-dependent packed storage binding row limit'
      },
      id: 'gpu-splat-sh-rotation',
      contributor: 'gpu-splat-sh-rotation'
    }
  },
  'GPUSplatTransform one row above the portable row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS'},
      id: 'gpu-splat-transform',
      contributor: 'gpu-splat-transform'
    }
  },
  'GPUSplatToTriplet one row above the portable row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 3728271,
      expected: {minimum: 0, maximum: 3728270},
      id: 'gpu-splat-to-triplet',
      contributor: 'gpu-splat-to-triplet'
    }
  },
  'GPUSplatFromTriplet one row above the portable row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'triplets.sourceIds.length',
      received: 3728271,
      expected: {minimum: 0, maximum: 3728270},
      id: 'gpu-splat-from-triplet',
      contributor: 'gpu-splat-from-triplet'
    }
  },
  'GPUSplatSelection one row above the portable row cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS'},
      id: 'gpu-splat-selection',
      contributor: 'gpu-splat-selection'
    }
  },
  'GPUSplatSelection one entry above the semantic class cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'criteria.classes.capacity',
      received: 33,
      expected: {minimum: 0, maximum: 32, source: 'GPU_SPLAT_SELECTION_MAXIMUM_CLASSES'},
      id: 'gpu-splat-selection',
      contributor: 'gpu-splat-selection'
    }
  },
  'GPUSplatTSDFFusion image width one above the axis cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-tsdf-fusion',
      contributor: 'gpu-splat-tsdf-fusion'
    }
  },
  'GPUSplatTSDFFusion image height one above the axis cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-tsdf-fusion',
      contributor: 'gpu-splat-tsdf-fusion'
    }
  },
  'GPUSplatTSDFFusion grid axis one above the voxel axis cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-tsdf-fusion',
      contributor: 'gpu-splat-tsdf-fusion'
    }
  },
  'GPUSplatTSDFFusion grid volume one above the voxel cell cap': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-tsdf-fusion',
      contributor: 'gpu-splat-tsdf-fusion'
    }
  },
  'GPUSplatDepthToPointCloud width-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthToPointCloud height-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthToPointCloud stride-above-maximum': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'stride',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthToPointCloud capacity-above-sampled-count': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.positions.length',
      received: 5,
      expected: {minimum: 0, maximum: 4, source: 'sampled pixel count'},
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthToPointCloud camera-parameters-one-word-above-length': {
    phase: 'construction',
    validation: {
      code: 'VIEW_LENGTH',
      path: 'cameraParameters',
      received: 25,
      expected: {rows: 24},
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthToPointCloud rgba-binding-one-word-above-maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'colors chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  },
  'GPUSplatDepthVariance width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatDepthVariance height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatDepthVariance tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatDepthVariance row count one above uint32': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.rowCount',
      received: 4294967296,
      expected: {minimum: 0, maximum: 4294967295},
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatDepthVariance walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatDepthVariance first raster row above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.variance chunk 0',
      received: 134250496,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-depth-variance',
      contributor: 'gpu-splat-depth-variance'
    }
  },
  'GPUSplatViewshed target count one above 8388608': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'targets.length',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT'},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatViewshed width one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'width',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatViewshed height one above 8192': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'height',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatViewshed tile edge one above 64': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.tileSize',
      received: 65,
      expected: {minimum: 1, maximum: 64, source: 'GPU_SPLAT_MAXIMUM_TILE_SIZE'},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatViewshed row count one above uint32': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.rowCount',
      received: 4294967296,
      expected: {minimum: 0, maximum: 4294967295},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatViewshed walk cap one above 65536': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumTileSplats',
      received: 65537,
      expected: {minimum: 1, maximum: 65536, source: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS'},
      id: 'gpu-splat-viewshed',
      contributor: 'gpu-splat-viewshed'
    }
  },
  'GPUSplatToVoxelGrid grid axis one above the cell limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid.dimensions[0]',
      received: 8193,
      expected: {minimum: 1, maximum: 8192, source: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'},
      id: 'gpu-splat-to-voxel-grid',
      contributor: 'gpu-splat-to-voxel-grid'
    }
  },
  'GPUSplatToVoxelGrid grid volume one above the cell limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: 33554433,
      expected: {minimum: 1, maximum: 33554432, source: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'},
      id: 'gpu-splat-to-voxel-grid',
      contributor: 'gpu-splat-to-voxel-grid'
    }
  },
  'GPUSplatToVoxelGrid reach one above the per-axis limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'maximumReachCells',
      received: 9,
      expected: {minimum: 1, maximum: 8, source: 'GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS'},
      id: 'gpu-splat-to-voxel-grid',
      contributor: 'gpu-splat-to-voxel-grid'
    }
  },
  'GPUSplatToVoxelGrid scene one above the row limit': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'scene row count',
      received: 8388609,
      expected: {minimum: 0, maximum: 8388608, source: 'GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS'},
      id: 'gpu-splat-to-voxel-grid',
      contributor: 'gpu-splat-to-voxel-grid'
    }
  },
  'GPUSplatToVoxelGrid scratch one byte above the device binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'voxel scratch',
      received: 56,
      expected: {
        maximum: 55,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce grid.dimensions or request fewer voxel fields'
      },
      id: 'gpu-splat-to-voxel-grid',
      contributor: 'gpu-splat-to-voxel-grid'
    }
  },
  'GPUSplatCoverage frame records one row above the core binding maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'records chunk 0',
      received: 134217760,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatCoverage frame row count metadata one above uint32': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'frame.rowCount',
      received: 4294967296,
      expected: {minimum: 0, maximum: 4294967295},
      id: 'gpu-splat-coverage',
      contributor: 'gpu-splat-coverage'
    }
  },
  'GPUSplatSimulateLiDAR CSR offset sentinel one word above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'offsets chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-simulate-lidar',
      contributor: 'gpu-splat-simulate-lidar'
    }
  },
  'GPUSplatRaycast CSR offset sentinel one word above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'offsets chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-raycast',
      contributor: 'gpu-splat-raycast'
    }
  },
  'GPUSplatToPointCloud compact capacity one above a single requested sample': {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'output.positions.length',
      received: 2,
      expected: {minimum: 0, maximum: 1},
      id: 'gpu-splat-to-point-cloud',
      contributor: 'gpu-splat-to-point-cloud'
    }
  },
  'GPUSplatSkyViewFactor CSR offset sentinel one word above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.cellOffsets chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-sky-view-factor',
      contributor: 'gpu-splat-sky-view-factor'
    }
  },
  'GPUSplatSolarExposure CSR offset sentinel one word above the core binding limit': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'rayGrid.cellOffsets chunk 0',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce the chunk row count or output capacity'
      },
      id: 'gpu-splat-solar-exposure',
      contributor: 'gpu-splat-solar-exposure'
    }
  },
  'GPUSplatDepthToPointCloud compact positions one sampled pixel above the core scratch maximum': {
    phase: 'declaration',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'projected position scratch',
      received: 134217732,
      expected: {
        maximum: 134217728,
        source: 'device.limits.maxStorageBufferBindingSize',
        hint: 'reduce width or height or increase stride'
      },
      id: 'gpu-splat-depth-to-point-cloud',
      contributor: 'gpu-splat-depth-to-point-cloud'
    }
  }
} satisfies Record<string, Pick<KernelAuditRejection, 'phase' | 'validation'>>;
