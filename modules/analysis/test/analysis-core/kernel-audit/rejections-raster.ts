// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CROWD_SIMULATION_AUDIT_REJECTIONS} from '../../gpu-raster/crowd-simulation/crowd-simulation-kernel-audit';
import {RASTER_QUALITY_MASK_AUDIT_REJECTIONS} from '../../gpu-raster/quality-mask/raster-quality-mask-kernel-audit';
import {RASTER_DIFFUSION_AUDIT_REJECTIONS} from '../../gpu-raster/raster-diffusion/raster-diffusion-kernel-audit';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the raster cases. */
export const RASTER_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPURasterBackscatter',
    name: 'grid above the pixel maximum',
    kind: 'dispatch',
    phase: 'construction',
    limit: 16777216,
    rejects: /^Error: raster-backscatter grid pixel count must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUGalileoRadarNormalize',
    name: 'grid above the pixel maximum',
    kind: 'dispatch',
    phase: 'construction',
    limit: 16777216,
    rejects:
      /^Error: galileo-radar-normalize grid pixel count must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPURasterLeeSpeckleFilter',
    name: 'radius above the maximum',
    kind: 'dispatch',
    phase: 'construction',
    limit: 8,
    rejects: /^Error: lee-speckle-filter radius must be an integer in \[0, 8\]$/
  },
  {
    exportName: 'GPUTesseraRadarPack',
    name: 'calendar shorter than acquisition count',
    kind: 'binding',
    phase: 'construction',
    limit: 2,
    rejects: /^Error: tessera-radar-pack dayOfYear must have 2 rows$/
  },
  {
    exportName: 'GPUPolygonAttributeBurn',
    name: 'zone raster shorter than the grid',
    kind: 'binding',
    limit: 200,
    rejects: /^Error: polygon-attribute-burn source\.rasterization\.zones must have 200 rows$/
  },
  {
    exportName: 'GPUPolygonAttributeBurn',
    name: 'crossing capacity below the minimum',
    kind: 'binding',
    limit: 2,
    rejects:
      /^Error: polygon-attribute-burn source\.crossingCapacity must be an integer in \[2, 2147483648\]$/
  },
  {
    exportName: 'GPURPC00BForward',
    name: 'packed camera shorter than the declared shape',
    kind: 'binding',
    phase: 'construction',
    limit: 121,
    rejects: /^Error: rpc00b-forward parameters must have 121 rows$/,
    validation: {
      code: 'VIEW_LENGTH',
      path: 'parameters',
      received: 120,
      expected: {rows: 121},
      id: 'rpc00b-forward',
      contributor: 'GPURPC00BForward'
    }
  },
  {
    exportName: 'GPURoadEndpointStitching',
    name: 'retracing window above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects:
      /^Error: road-endpoint-stitching tiles\[0\] retracing window cells must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'GPURoadEndpointStitching',
    name: 'packed affine shorter than the declared shape',
    kind: 'binding',
    limit: 10,
    rejects: /^Error: road-endpoint-stitching parameters must have 10 rows$/
  },
  {
    exportName: 'GPUDifferentiableFieldSampling',
    name: 'queries above the maximum',
    kind: 'dispatch',
    limit: 1048576,
    rejects:
      /^Error: differentiable-field-sampling positions\.length must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUFlowParameterInverse',
    name: 'observations above the maximum',
    kind: 'dispatch',
    limit: 16384,
    rejects: /^Error: flow-parameter-inverse positions\.length must be an integer in \[1, 16384\]$/
  },
  {
    exportName: 'GPUFlowParameterInverse',
    name: 'trials above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: flow-parameter-inverse maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPUVariationalHyperbolicLCS',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: variational-hyperbolic-lcs maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPURasterBlockCodec',
    name: 'grid cell count above the maximum',
    kind: 'dispatch',
    limit: 1073741823,
    rejects: /^Error: raster-block-codec-decode grid cell count must be at most 1073741823$/
  },
  {
    exportName: 'GPURasterBlockCodec',
    name: 'compressed view shorter than one complete stream',
    kind: 'binding',
    limit: 16,
    rejects:
      /^Error: raster-block-codec-decode compressed length must be an integer in \[16, 4294967295\]$/
  },
  {
    exportName: 'GPURasterGaussianExceedance',
    name: 'grid cell count above the maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8388608,
    rejects: /^Error: gpu-raster-gaussian-exceedance grid cellCount must be at most 8388608$/
  },
  {
    exportName: 'GPURasterChangeSignificance',
    name: 'grid cell count above the maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8388608,
    rejects: /^Error: gpu-raster-change-significance grid cellCount must be at most 8388608$/
  },
  {
    exportName: 'GPURasterToPoints',
    name: 'positions view longer than ID capacity',
    kind: 'binding',
    limit: 4,
    rejects: /^Error: raster-to-points output\.positions must have 4 rows$/
  },
  {
    exportName: 'GPURasterToPoints',
    name: 'placement view shorter than six words',
    kind: 'binding',
    limit: 6,
    rejects: /^Error: raster-to-points parameters must have 6 rows$/
  },
  {
    exportName: 'GPURasterPrithviEncoder',
    name: 'acquisition count above the maximum',
    kind: 'dispatch',
    limit: 4,
    rejects: /^Error: raster-prithvi-encoder frames\.length must be an integer in \[1, 4\]$/
  },
  {
    exportName: 'GPURasterPrithviEncoder',
    name: 'grid axis above the maximum',
    kind: 'binding',
    limit: 224,
    rejects:
      /^Error: raster-prithvi-encoder grid width and height must be multiples of 16 in \[16, 224\]$/
  },
  {
    exportName: 'GPURasterBlockCompressedStatistics',
    name: 'focal radius above the maximum',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: raster-block-compressed-statistics radius must be an integer in \[0, 8\]$/
  },
  {
    exportName: 'GPURasterBlockCompressedStatistics',
    name: 'compressed view shorter than one complete stream',
    kind: 'binding',
    limit: 16,
    rejects:
      /^Error: raster-block-compressed-statistics compressed length must be an integer in \[16, 4294967295\]$/
  },
  {
    exportName: 'GPURasterWindowReduction',
    name: 'histogram edges above the maximum',
    kind: 'binding',
    phase: 'construction',
    limit: 257,
    rejects:
      /^Error: raster-window-reduction histogramEdges length must be an integer in \[2, 257\]$/
  },
  {
    exportName: 'GPURasterWindowReduction',
    name: 'float sum output shorter than the digit layout',
    kind: 'binding',
    phase: 'construction',
    limit: 40,
    rejects: /^Error: raster-window-reduction output\.sum must have 40 rows$/
  },
  {
    exportName: 'GPURasterWindowReduction',
    name: 'integer preparation exceeds available storage bindings',
    kind: 'binding',
    phase: 'declaration',
    limit: 7,
    rejects:
      /^Error: raster-window-reduction device\.limits\.maxStorageBuffersPerShaderStage must be at least 7$/
  },
  {
    exportName: 'GPURepresentationErrorReport',
    name: 'tile side above the maximum',
    kind: 'binding',
    limit: 64,
    rejects: /^Error: representation-error-report tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPURepresentationErrorReport',
    name: 'tile count above the maximum',
    kind: 'dispatch',
    limit: 67108863,
    rejects: /^Error: representation-error-report tileCount must be at most 67108863\b/
  },
  {
    exportName: 'GPUImageFeatureMatch',
    name: 'image width above the maximum',
    kind: 'binding',
    limit: 512,
    rejects: /^Error: image-feature-match first\.grid\.width must be an integer in \[32, 512\]$/
  },
  {
    exportName: 'GPUImageFeatureMatch',
    name: 'affine hypotheses above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: image-feature-match maximumIterations must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUDepthOdometry',
    name: 'first grid width above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: depth-odometry first\.grid\.width must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUDepthOdometry',
    name: 'match capacity above the maximum',
    kind: 'binding',
    limit: 4096,
    rejects: /^Error: depth-odometry matches\.leftRows length must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUImageHeightSurface',
    name: 'relative oblique with ground controls above the maximum',
    kind: 'binding',
    limit: 32,
    rejects: /^Error: gpu-image-height-surface anchors\.length must be an integer in \[2, 32\]$/
  },
  {
    exportName: 'GPUImageSkyline',
    name: 'RGB scratch above the core binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: image-skyline grid RGB scratch needs 134217984 bytes in one binding \(limit 134217728\); reduce grid dimensions$/
  },
  {
    exportName: 'GPURasterOrthorectification',
    name: 'destination cell count above the maximum',
    kind: 'binding',
    limit: 11184789,
    rejects:
      /^Error: raster-orthorectification destinationGrid cell count must be at most 11184789$/
  },
  {
    exportName: 'GPURasterOrthorectification',
    name: 'parameter view one word short',
    kind: 'binding',
    limit: 149,
    rejects: /^Error: raster-orthorectification parameters must have 149 rows$/
  },
  {
    exportName: 'GPUVideoSegmentAnything2',
    name: 'memory capacity above the maximum',
    kind: 'binding',
    limit: 7,
    rejects: /^Error: video-segment-anything-2 memoryCapacity must be an integer in \[1, 7\]$/
  },
  {
    exportName: 'addPromptExtractionRecipe',
    name: 'grid cell count above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects: /^Error: prompt-extraction grid cell count must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'addPromptExtractionRecipe',
    name: 'point count above the maximum',
    kind: 'binding',
    limit: 32,
    rejects: /^Error: prompt-extraction pointCount must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'addPromptExtractionRecipe',
    name: 'prompt view shorter than the declared shape',
    kind: 'binding',
    limit: 102,
    rejects: /^Error: prompt-extraction parameters must have 102 rows$/
  },
  {
    exportName: 'addRasterObjectClassificationRecipe',
    name: 'band count above the maximum',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: raster-object-classification bands\.length must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUTinyCLIPEncoder',
    name: 'text context above the maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 77,
    rejects: /^Error: tinyclip-encoder tower\.contextLength must be an integer in \[2, 77\]$/
  },
  {
    exportName: 'GPUTinyCLIPDetectionSelection',
    name: 'detector capacity above the maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 8,
    rejects:
      /^Error: tinyclip-detection-selection detections\.boxes\.length must be an integer in \[1, 8\]$/
  },
  {
    exportName: 'GPUTinyCLIPDetectionSelection',
    name: 'pixel box view shorter than the declared shape',
    phase: 'construction',
    kind: 'binding',
    limit: 8,
    rejects: /^Error: tinyclip-detection-selection detections\.pixelBoxes must have 8 rows$/
  },
  {
    exportName: 'addTinyCLIPPromptExtractionRecipe',
    name: 'total prompt slots above the maximum',
    phase: 'declaration',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: tinyclip-grounding-audit total prompt slots must be an integer in \[1, 8\]$/
  },
  {
    exportName: 'GPUEmbeddingFewShotClassifier',
    name: 'edit capacity above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: embedding-few-shot-classifier editCapacity must be an integer in \[1, 32\]$/
  },
  {
    exportName: 'GPUEmbeddingFewShotClassifier',
    name: 'kNN search work above the maximum',
    kind: 'dispatch',
    limit: 268435456,
    rejects:
      /^Error: embedding-few-shot-classifier pixelCount times labelCapacity times dimensions must be at most 268435456$/
  },
  ...CROWD_SIMULATION_AUDIT_REJECTIONS,
  {
    exportName: 'GPUMPPIController',
    name: 'one step above the maximum horizon',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: mppi-controller stepCount must be an integer in \[1, 128\]$/
  },
  {
    exportName: 'GPUMPPIController',
    name: 'one rollout above the maximum batch',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: mppi-controller rolloutCount must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUMPPIController',
    name: 'contribution scratch one byte above the device binding limit',
    kind: 'binding',
    limit: 8486911,
    rejects:
      /^Error: mppi-controller contribution scratch needs 8486912 bytes in one binding \(limit 8486911\); reduce stepCount or rolloutCount$/
  },
  {
    exportName: 'GPUTensorFieldStreetTracing',
    name: 'basis row count above the maximum',
    kind: 'binding',
    limit: 64,
    rejects:
      /^Error: tensor-street-tracing basis row count \(eight float32 words per row\) must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUTensorFieldStreetTracing',
    name: 'pruning rounds above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: tensor-street-tracing maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPURasterSceneFlow',
    name: 'grid width above the maximum',
    kind: 'binding',
    limit: 8192,
    rejects: /^Error: raster-scene-flow grid\.width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPURasterSceneFlow',
    name: 'grid pixel count above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: raster-scene-flow grid pixel count must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPURasterTrainingSamples',
    name: 'patch radius above the maximum',
    kind: 'dispatch',
    limit: 7,
    phase: 'construction',
    rejects: /^Error: raster-training-samples patchRadius must be an integer in \[0, 7\]$/
  },
  {
    exportName: 'GPURasterTrainingFold',
    name: 'bin count above the maximum',
    kind: 'dispatch',
    limit: 32,
    phase: 'construction',
    rejects: /^Error: raster-training-fold binning\.binCount must be an integer in \[2, 32\]$/
  },
  {
    exportName: 'GPUVideoPointTracking',
    name: 'model axis is not a multiple of sixteen',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: video-point-tracking initialGrid\.width must be a multiple of 16$/
  },
  {
    exportName: 'GPUVideoPointTracking',
    name: 'round budget above the configured schedule',
    kind: 'dispatch',
    limit: 4,
    rejects: /^Error: video-point-tracking maximumIterations must be an integer in \[0, 4\]$/
  },
  {
    exportName: 'GPUVideoPointTracking',
    name: 'backbone activation scratch above the core binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: video-point-tracking backbone activation scratch needs 136323072 bytes in one binding \(limit 134217728\); reduce the clip, model grid or query count$/
  },
  ...RASTER_DIFFUSION_AUDIT_REJECTIONS,
  {
    exportName: 'GPUSemanticVoxelFusion',
    name: 'feature count above the maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 1024,
    rejects: /^Error: semantic-voxel-fusion featureCount must be an integer in \[1, 1024\]$/
  },
  {
    exportName: 'GPUSemanticVoxelFusion',
    name: 'dense scratch above the binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: 33554432,
    rejects:
      /^Error: semantic-voxel-fusion grid\.dimensions accumulation byte length must be at most 33554432$/
  },
  ...RASTER_QUALITY_MASK_AUDIT_REJECTIONS,
  {
    exportName: 'GPUEmptySpaceSkipField',
    name: 'volume axis above the maximum',
    kind: 'binding',
    limit: 8192,
    rejects:
      /^Error: empty-space-skip-field input\.dimensions\[1\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUEmptySpaceSkipField',
    name: 'volume cell count above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: empty-space-skip-field input grid cellCount must be at most 4194304$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'grid axis above the maximum',
    kind: 'binding',
    limit: 8192,
    rejects:
      /^Error: nested-empty-space-skip-traversal input\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'grid cell count above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: nested-empty-space-skip-traversal input\.dimensions cellCount must be at most 4194304$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'brick table one octet above the maximum',
    kind: 'binding',
    limit: 8388601,
    rejects:
      /^Error: nested-empty-space-skip-traversal input\.bricks length must be an integer in \[1, 8388601\]$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'atlas one word above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: nested-empty-space-skip-traversal input\.brickCells length must be an integer in \[1, 4194304\]$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'ray count above the maximum',
    kind: 'dispatch',
    limit: 1048576,
    rejects: /^Error: nested-empty-space-skip-traversal rayStarts length must be at most 1048576$/
  },
  {
    exportName: 'GPUNestedEmptySpaceSkipTraversal',
    name: 'iteration budget above the grid extent sum',
    kind: 'dispatch',
    limit: 8705,
    rejects:
      /^Error: nested-empty-space-skip-traversal maximumIterations must be an integer in \[0, 8705\]$/
  },
  {
    exportName: 'GPURasterPansharpen',
    name: 'grid cell count above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: raster-pansharpen grid cells must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPURasterPansharpen',
    name: 'HPF box side above the maximum',
    kind: 'dispatch',
    limit: 17,
    rejects: /^Error: raster-pansharpen boxFilterSize must be an integer in \[1, 17\]$/
  },
  {
    exportName: 'GPURasterDenseDisplacement',
    name: 'radius above the maximum',
    kind: 'dispatch',
    limit: 15,
    rejects: /^Error: GPURasterDenseDisplacement radius must be an integer in \[1, 15\]$/
  },
  {
    exportName: 'GPURasterDenseDisplacement',
    name: 'warp budget above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: GPURasterDenseDisplacement maximumIterations must be an integer in \[0, 64\]$/
  },
  {
    exportName: 'GPURasterDenseDisplacement',
    name: 'moment scratch above the device binding limit',
    kind: 'binding',
    limit: 117440508,
    rejects:
      /^Error: GPURasterDenseDisplacement grid moment scratch needs 117440512 bytes in one binding \(limit 117440508\); reduce grid\.width or grid\.height$/
  },
  {
    exportName: 'GPURasterEndmemberDiscovery',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: raster-endmember-discovery maximumIterations must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPURasterSpectralISRA',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 512,
    rejects: /^Error: raster-spectral-isra maximumIterations must be an integer in \[0, 512\]$/
  },
  {
    exportName: 'GPURasterSpectralNMF',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: raster-spectral-nmf maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPURasterSimilarityRegistration',
    name: 'grid width above the maximum',
    kind: 'binding',
    limit: 512,
    rejects:
      /^Error: GPURasterSimilarityRegistration grid\.width must be a power of two in \[32, 512\]$/
  },
  {
    exportName: 'GPURasterSimilarityRegistration',
    name: 'pyramid depth above the short-side maximum',
    kind: 'dispatch',
    limit: 1,
    rejects:
      /^Error: GPURasterSimilarityRegistration maximumPyramidLevels must be an integer in \[1, 1\]$/
  },
  {
    exportName: 'GPURasterSimilarityRegistration',
    name: 'tile width is not a power of two',
    kind: 'binding',
    limit: 512,
    rejects:
      /^Error: GPURasterSimilarityRegistration tiles\[0\]\.width must be a power of two in \[16, 512\]$/
  },
  {
    exportName: 'GPURasterSimilarityRegistration',
    name: 'tile count above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects:
      /^Error: GPURasterSimilarityRegistration tiles\.length must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPURasterGCPWarp',
    name: 'image controls lose design rank',
    kind: 'dispatch',
    limit: 3,
    rejects: /^Error: raster-gcp-warp controlPoints\.image must have design rank 3/
  },
  {
    exportName: 'GPURasterGCPWarp',
    name: 'ground controls lose transform rank',
    kind: 'dispatch',
    limit: 2,
    rejects: /^Error: raster-gcp-warp controlPoints\.ground must yield a transform of rank 2/
  },
  {
    exportName: 'GPURasterMaskWarp',
    name: 'grid width above the maximum',
    kind: 'dispatch',
    limit: 8388608,
    rejects: /^Error: raster-mask-warp grid\.width must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPURasterMaskWarp',
    name: 'grid height above the maximum',
    kind: 'dispatch',
    limit: 8388608,
    rejects: /^Error: raster-mask-warp grid\.height must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPURasterMaskWarp',
    name: 'grid pixel count above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: raster-mask-warp grid pixel count must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUImagePlaneSweepDepth',
    name: 'view count above the maximum',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: image-plane-sweep-depth viewCount must be an integer in \[2, 8\]$/
  },
  {
    exportName: 'GPUImagePlaneSweepDepth',
    name: 'plane count above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: image-plane-sweep-depth planeCount must be an integer in \[2, 64\]$/
  },
  {
    exportName: 'GPUImagePlaneSweepDepth',
    name: 'hypothesis count above the maximum',
    kind: 'binding',
    limit: 2_097_152,
    rejects:
      /^Error: image-plane-sweep-depth grid\.width × grid\.height × planeCount must be at most 2097152$/
  },
  {
    exportName: 'GPUImagePlaneSweepDepth',
    name: 'grid width above the maximum',
    kind: 'binding',
    limit: 2048,
    rejects: /^Error: image-plane-sweep-depth grid\.width must be an integer in \[1, 2048\]$/
  },
  {
    exportName: 'GPUImageHazeFit',
    name: 'sample scratch above the core binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: image-haze-fit grid sample scratch needs 134225920 bytes in one binding \(limit 134217728\); use a device with a larger limit or reduce grid dimensions$/
  },
  {
    exportName: 'GPUImageHazeFit',
    name: 'robust rounds above the iteration limit',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: image-haze-fit maximumIterations must be an integer in \[1, 32\]$/
  },
  {
    exportName: 'GPUScalarFieldPersistence',
    name: 'grid cell count above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects:
      /^Error: scalar-field-persistence grid\.width \* grid\.height must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'GPUScalarFieldPersistence',
    name: 'label view below the grid cell count',
    kind: 'binding',
    limit: 262144,
    rejects: /^Error: scalar-field-persistence output\.labels must have 262144 rows$/
  },
  {
    exportName: 'GPUScalarFieldPersistence',
    name: 'status view longer than one row',
    kind: 'binding',
    limit: 1,
    rejects: /^Error: scalar-field-persistence output\.pairs\.status\.complete must have 1 rows$/
  },
  {
    exportName: 'GPUScalarFieldPersistence',
    name: 'child table above the device binding limit',
    kind: 'binding',
    limit: 10485759,
    rejects:
      /^Error: scalar-field-persistence grid merge-tree scratch needs 10485760 bytes in one binding \(limit 10485759\); reduce grid\.width or grid\.height$/
  },
  {
    exportName: 'GPUVectorFieldTopology',
    name: 'interpolation cells above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: vector-field-topology grid interpolation cell count must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPUVectorFieldTopology',
    name: 'critical point capacity above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects:
      /^Error: vector-field-topology output\.criticalPoints\.ids capacity must be an integer in \[0, 16777216\]$/
  },
  {
    exportName: 'GPUSignedDistanceField',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 65536,
    rejects: /^Error: signed-distance-field positions\.length must be an integer in \[0, 65536\]$/
  },
  {
    exportName: 'GPUSignedDistanceField',
    name: 'cells above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: signed-distance-field grid cells must be an integer in \[1, 4194304\]$/
  },
  {
    exportName: 'GPUSplineTrajectoryFit',
    name: 'controls above the maximum',
    kind: 'binding',
    limit: 32,
    rejects:
      /^Error: spline-trajectory-fit initialControlPoints\.length must be an integer in \[4, 32\]$/
  },
  {
    exportName: 'GPUSplineTrajectoryFit',
    name: 'samples per span above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects: /^Error: spline-trajectory-fit samplesPerSpan must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUSplineTrajectoryFit',
    name: 'iterations above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: spline-trajectory-fit maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPUMeshSignedDistanceField',
    name: 'triangle count above the maximum',
    kind: 'binding',
    limit: 16384,
    rejects:
      /^Error: mesh-signed-distance-field triangles\.length must be an integer in \[0, 16384\]$/
  },
  {
    exportName: 'GPUMeshSignedDistanceField',
    name: 'tile budget above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: mesh-signed-distance-field maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPUMeshSignedDistanceField',
    name: 'sample-triangle pairs above the maximum',
    kind: 'dispatch',
    limit: 16777216,
    rejects:
      /^Error: mesh-signed-distance-field grid cellCount × processed triangles\.length \(set a lower maximumIterations or reduce inputs\) must be an integer in \[0, 16777216\]$/
  },
  ...['maximum grid, levels and capacities with polylines', 'maximum grid, segments only'].map(
    name => ({
      exportName: 'GPUIsolines',
      name,
      kind: 'dispatch' as const,
      limit: 4294967295,
      rejects:
        /^Error: isolines owned cells \* levels\.length \* 2 required segments must be at most 4294967295$/
    })
  ),
  {
    exportName: 'GPUIsobandRings',
    name: 'edge capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: isoband-rings edgeCapacity must be an integer in \[1, 8388608\]$/
  },
  {
    exportName: 'GPUIsobandRings',
    name: 'ring capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: isoband-rings ring capacity \(output\.ringOffsets\.length - 1\) must be at most 8388608$/
  },
  {
    exportName: 'GPURasterJoin',
    name: 'zones above the maximum with sums, every output',
    kind: 'binding',
    limit: 16777215,
    rejects: /^Error: raster-join zoneCount must be an integer in \[1, 16777215\]$/
  },
  {
    exportName: 'GPURasterJoin',
    name: 'zones above the maximum, counts only',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: raster-join zoneCount must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterProfile',
    name: 'paths above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: raster-profile line count \(lineOffsets\.length - 1\) must be at most 8388608$/
  },
  {
    exportName: 'GPURasterZonalDistribution',
    name: 'zones above the maximum',
    kind: 'binding',
    limit: 33554431,
    rejects: /^Error: raster-zonal-distribution zoneCapacity must be an integer in \[1, 33554431\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum, atomic sums, uniform cells',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum without moments, atomic sums, uniform cells',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum, atomic sums, geographic cells',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum without moments, atomic sums, geographic cells',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum, sorted sums, uniform cells',
    kind: 'binding',
    limit: 16777215,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 16777215\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum without moments, sorted sums, uniform cells',
    kind: 'binding',
    limit: 16777215,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 16777215\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum, sorted sums, geographic cells',
    kind: 'binding',
    limit: 16777215,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 16777215\]$/
  },
  {
    exportName: 'GPURasterZonalStatistics',
    name: 'zones above the maximum without moments, sorted sums, geographic cells',
    kind: 'binding',
    limit: 16777215,
    rejects: /^Error: raster-zonal-statistics zoneCapacity must be an integer in \[1, 16777215\]$/
  }
];
