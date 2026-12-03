// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CROWD_SIMULATION_AUDIT_REJECTIONS} from '../../gpu-raster/crowd-simulation/crowd-simulation-kernel-audit';
import {RASTER_DIFFUSION_AUDIT_REJECTIONS} from '../../gpu-raster/raster-diffusion/raster-diffusion-kernel-audit';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the raster cases. */
export const RASTER_REJECTIONS: readonly KernelAuditRejection[] = [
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
