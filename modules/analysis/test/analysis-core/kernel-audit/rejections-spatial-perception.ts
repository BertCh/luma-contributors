// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

// The audit runner normalizes structured validation errors to `Error: <message>`.
export const SPATIAL_PERCEPTION_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUObjectBoxes3D',
    name: 'object count above the maximum',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: gpu-object-boxes-3d objectCount must be at most 256$/
  },
  {
    exportName: 'GPUObjectBoxes3D',
    name: 'pixel count above the maximum',
    kind: 'binding',
    limit: 2097152,
    rejects: /^Error: gpu-object-boxes-3d grid\.width \* grid\.height must be at most 2097152$/
  },
  {
    exportName: 'GPUObjectRelations',
    name: 'object count above the maximum',
    kind: 'binding',
    limit: 128,
    rejects: /^Error: gpu-object-relations boxes object count must be at most 128$/
  },
  {
    exportName: 'GPUObjectTracks3D',
    name: 'frame count above the maximum',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: gpu-object-tracks-3d frameCount must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUObjectTracks3D',
    name: 'sample count above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: gpu-object-tracks-3d labels\.length \+ pointTracks\.queryCount × frameCount must be at most 4194304$/
  },
  {
    exportName: 'GPUObjectBoxTransform',
    name: 'merge count above the maximum',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: gpu-object-box-transform objectCount with merge enabled must be at most 256$/
  },
  {
    exportName: 'GPUMultiCameraAssociation',
    name: 'track capacity above the maximum',
    kind: 'binding',
    limit: 64,
    rejects: /^Error: multi-camera-association trackCapacity must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUPointAttributeSample',
    name: 'search radius above the maximum',
    kind: 'binding',
    limit: 8,
    rejects: /^Error: point-attribute-sample searchRadius must be an integer in \[0, 8\]$/
  },
  {
    exportName: 'GPUCrossViewPointQuery',
    name: 'first grid width above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: cross-view-point-query firstGrid\.width must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUCrossViewPointQuery',
    name: 'query count above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects:
      /^Error: cross-view-point-query queryPixels length must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUCrossViewPointQuery',
    name: 'provenance without second depth validity',
    kind: 'binding',
    limit: 'secondDepthPropagatedFraction requires secondDepth.validity',
    rejects:
      /^Error: cross-view-point-query secondDepthPropagatedFraction requires secondDepth\.validity$/
  },
  {
    exportName: 'GPUEpipolarFeatureSearch',
    name: 'step count above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: epipolar-feature-search maximumSteps must be an integer in \[2, 128\]$/
  },
  {
    exportName: 'GPUDepthReprojection',
    name: 'grid axis above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: depth-reprojection grid\.width must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUDepthReprojection',
    name: 'grid pixel count above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: depth-reprojection grid pixel count must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPUDepthReprojection',
    name: 'fill radius above the maximum',
    kind: 'dispatch',
    limit: 4,
    rejects: /^Error: depth-reprojection fillRadius must be an integer in \[0, 4\]$/
  },
  {
    exportName: 'GPUDepthUnprojection',
    name: 'distortion iterations above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: depth-unprojection maximumIterations must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUPoseGraphOptimization',
    name: 'edge count above the maximum',
    kind: 'binding',
    limit: 8192,
    rejects: /^Error: pose-graph-optimization edgeCount must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUPoseGraphOptimization',
    name: 'linear iterations above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects:
      /^Error: pose-graph-optimization maximumLinearIterations must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUPoseRecordConvert',
    name: 'pose count above the maximum',
    kind: 'binding',
    limit: 2796202,
    rejects: /^Error: pose-record-convert poseCount must be an integer in \[0, 2796202\]$/
  },
  {
    exportName: 'GPUNeuralKeyValueCache',
    name: 'append count above cache capacity',
    kind: 'binding',
    limit: 257,
    rejects: /^Error: neural-key-value-cache tokenCount must be an integer in \[1, 257\]$/
  },
  {
    exportName: 'GPUNeuralDecodeAttention',
    name: 'query head count not divisible by cache heads',
    kind: 'binding',
    limit: 'queryHeadCount must be a multiple of cache.keyValueHeadCount',
    rejects:
      /^Error: neural-decode-attention queryHeadCount must be a multiple of cache\.keyValueHeadCount$/
  },
  {
    exportName: 'GPUNeuralMatVec',
    name: 'biased input width above the maximum',
    kind: 'binding',
    limit: 65536,
    rejects: /^Error: neural-mat-vec inputWidth must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUNeuralRMSNorm',
    name: 'channel width above the maximum',
    kind: 'binding',
    limit: 65536,
    rejects: /^Error: neural-rms-norm width must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUNeuralSwiGLU',
    name: 'up projection one row short',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: neural-swi-glu up must have 33554432 rows$/
  },
  {
    exportName: 'GPUNeuralTokenSampling',
    name: 'vocabulary above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects: /^Error: neural-token-sampling vocabularySize must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'GPUSmolVLM',
    name: 'released model initial budget above the command limit',
    kind: 'dispatch',
    limit: 12,
    rejects:
      /^Error: smolvlm maximumNewTokens for this prompt and tile configuration must be an integer in \[1, 12\]$/
  },
  {
    exportName: 'GPUSmolVLM',
    name: 'wrong prepared image tensor format',
    kind: 'binding',
    limit: 'tiles[0].tensor must supply packed float32 NCHW pixels',
    rejects: /^Error: smolvlm tiles\[0\]\.tensor must supply packed float32 NCHW pixels$/
  },
  {
    exportName: 'GPUFlorence2',
    name: 'image axis above the maximum',
    kind: 'binding',
    limit: 768,
    rejects: /^Error: florence2 imageSize must be an integer in \[1, 768\]$/
  },
  {
    exportName: 'GPUTextPointing',
    name: 'proposal count above the maximum',
    kind: 'binding',
    limit: 300,
    rejects:
      /^Error: text-pointing detections\.pixelBoxes\.length must be an integer in \[0, 300\]$/
  },
  {
    exportName: 'GPUObjectPropagation',
    name: 'object count above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: object-propagation objectCount must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUObjectPropagation',
    name: 'pixel count above the maximum',
    kind: 'binding',
    limit: 2097152,
    rejects: /^Error: object-propagation grid pixel count must be at most 2097152$/
  },
  {
    exportName: 'GPUDepthScaleConsistency',
    name: 'affine sample count above the maximum',
    kind: 'binding',
    limit: 256,
    rejects:
      /^Error: depth-scale-consistency affine reference sample count must be an integer in \[3, 256\]$/
  },
  {
    exportName: 'GPUDepthScaleConsistency',
    name: 'scale-only sample count above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects:
      /^Error: depth-scale-consistency reference sample count must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUVideoFrameTensor',
    name: 'frame stamp without identity destination',
    kind: 'binding',
    limit: 'frameStamp and output.frameIdentity must be supplied together',
    rejects:
      /^Error: video-frame-tensor frameStamp and output\.frameIdentity must be supplied together$/
  },
  {
    exportName: 'GPUCameraRigFrames',
    name: 'camera count above the maximum',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: camera-rig-frames cameras\.length must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUPerceptionMetrics',
    name: 'compact prediction count above the maximum',
    kind: 'binding',
    limit: 300,
    rejects:
      /^Error: perception-metrics compactPrediction\.points\.length must be an integer in \[0, 300\]$/
  },
  {
    exportName: 'GPUDepthTSDFFusion',
    name: 'image width above the maximum',
    kind: 'binding',
    limit: 8192,
    rejects: /^Error: depth-tsdf-fusion image\.width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUTSDFESDF',
    name: 'radius above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: tsdf-esdf maximumDistanceInVoxels must be an integer in \[1, 32\]$/
  },
  {
    exportName: 'GPUPlaceRecognition',
    name: 'keyframe capacity above the maximum',
    kind: 'binding',
    limit: 2048,
    rejects: /^Error: place-recognition database\.capacity must be an integer in \[1, 2048\]$/
  },
  {
    exportName: 'GPURigExtrinsicCalibration',
    name: 'camera count above the maximum',
    kind: 'binding',
    limit: 6,
    rejects: /^Error: rig-extrinsic-calibration cameraCount must be an integer in \[2, 6\]$/
  },
  {
    exportName: 'GPURigExtrinsicCalibration',
    name: 'observation count above the maximum',
    kind: 'binding',
    limit: 32,
    rejects:
      /^Error: rig-extrinsic-calibration observations\.length must be an integer in \[1, 32\]$/
  },
  {
    exportName: 'GPURigExtrinsicCalibration',
    name: 'match count above the maximum',
    kind: 'binding',
    limit: 256,
    rejects:
      /^Error: rig-extrinsic-calibration observations\[0\]\.matches\.leftRows\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUBirdsEyeViewFusion',
    name: 'class count above the maximum',
    kind: 'binding',
    limit: 32,
    rejects: /^Error: birds-eye-view-fusion classCount must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUDepthScaleConsistency',
    name: 'grid axis above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: depth-scale-consistency grid\.width must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUEpipolarFeatureSearch',
    name: 'short per-query line view',
    kind: 'binding',
    limit: 5,
    rejects: /^Error: epipolar-feature-search epipolarLines must have 5 rows$/
  },
  {
    exportName: 'GPUPlaceRecognition',
    name: 'patch count above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: place-recognition patchCount must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUPlaceRecognition',
    name: 'embedding width above the maximum',
    kind: 'binding',
    limit: 1024,
    rejects: /^Error: place-recognition embeddingWidth must be an integer in \[1, 1024\]$/
  },
  {
    exportName: 'GPUPlaceRecognition',
    name: 'result count above the maximum',
    kind: 'binding',
    limit: 32,
    rejects: /^Error: place-recognition output\.ids length must be an integer in \[1, 32\]$/
  },
  {
    exportName: 'GPURigExtrinsicCalibration',
    name: 'views from a different graph',
    kind: 'binding',
    limit: 'target graph',
    rejects: /^Error: rig-extrinsic-calibration views must belong to the target graph$/
  }
];
