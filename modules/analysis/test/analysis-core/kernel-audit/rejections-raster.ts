// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_DIFFUSION_AUDIT_REJECTIONS} from '../../gpu-raster/raster-diffusion/raster-diffusion-kernel-audit';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the raster cases. */
export const RASTER_REJECTIONS: readonly KernelAuditRejection[] = [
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
    exportName: 'GPUImageSkyline',
    name: 'RGB scratch above the core binding limit',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: image-skyline grid RGB scratch needs 134217984 bytes in one binding \(limit 134217728\); reduce grid dimensions$/
  },
  ...RASTER_DIFFUSION_AUDIT_REJECTIONS,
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
