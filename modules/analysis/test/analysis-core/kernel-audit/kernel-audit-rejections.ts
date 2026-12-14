// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {KERNEL_AUDIT_REJECTION_CONTRACTS} from './kernel-audit-rejection-contracts';
import {NEARSHORE_WAVES_REJECTIONS} from './cases-nearshore-waves';
import {COREGIONALIZATION_FIT_REJECTIONS} from './rejections-coregionalization-fit';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';
import {CELLS_AND_JOINS_REJECTIONS} from './rejections-cells-and-joins';
import {DATAFRAME_REJECTIONS} from './rejections-dataframe';
import {GEOMETRY_REJECTIONS} from './rejections-geometry';
import {GEOMETRY_LINES_REJECTIONS} from './rejections-geometry-lines';
import {NETWORK_REJECTIONS} from './rejections-network';
import {POINTCLOUD_REJECTIONS} from './rejections-pointcloud';
import {POINTS_AND_REGIONS_REJECTIONS} from './rejections-points-and-regions';
import {RASTER_REJECTIONS} from './rejections-raster';
import {RTS_TIME_SERIES_REJECTIONS} from './rejections-rts-time-series';
import {RTS04_RTS07_MONITORING_EOF_REJECTIONS} from './rejections-rts04-rts07-monitoring-eof';
import {RTS05_COMPOSITING_REJECTIONS} from './rejections-rts05-compositing';
import {RTS_01_03_EMBEDDING_FDR_REJECTIONS} from './rejections-rts-01-03-embedding-fdr';
import {SPATIAL_PERCEPTION_REJECTIONS} from './rejections-spatial-perception';
import {STATISTICS_REJECTIONS} from './rejections-statistics';
import {TERRAIN_REJECTIONS} from './rejections-terrain';
import {MOVEMENT_SEMANTICS_REJECTIONS} from './rejections-movement-semantics';
import {TIME_GLUE_REJECTIONS} from './rejections-time-glue';
import {STX06_CHANGE_POINTS_STX07_SCAN_REJECTIONS} from './rejections-stx06-change-points-stx07-scan';
import {STM08_STM09_HAWKES_AND_SINKHORN_REJECTIONS} from './rejections-stm08-stm09-hawkes-and-sinkhorn';
import {STX04_STX05_SPACE_TIME_DENSITY_AND_K_REJECTIONS} from './rejections-stx04-stx05-space-time-density-and-k';
import {VALUE_CUBE_REJECTIONS} from './rejections-value-cube';
import {URBAN_ECOLOGY_REJECTIONS} from './rejections-urban-ecology';

import {SPLAT_ATTRIBUTE_REJECTIONS} from './rejections-splat-attribute';
import {SPLAT_AXES_REJECTIONS} from './rejections-splat-axes';
import {SPLAT_CHANGE_REJECTIONS} from './rejections-splat-change';
import {SPLAT_CLUSTER_REJECTIONS} from './rejections-splat-cluster';
import {SPLAT_COMPOSITE_REJECTIONS} from './rejections-splat-composite';
import {SPLAT_CONTRIBUTION_REJECTIONS} from './rejections-splat-contribution';
import {SPLAT_DENSITY_REJECTIONS} from './rejections-splat-density';
import {SPLAT_DEPTH_REJECTIONS} from './rejections-splat-depth';
import {SPLAT_DSM_REJECTIONS} from './rejections-splat-dsm';
import {SPLAT_FRAME_REJECTIONS} from './rejections-splat-frame';
import {SPLAT_LIDAR_REJECTIONS} from './rejections-splat-lidar';
import {SPLAT_MEASUREMENT_REJECTIONS} from './rejections-splat-measurement';
import {SPLAT_MERGE_REJECTIONS} from './rejections-splat-merge';
import {SPLAT_MESH_REJECTIONS} from './rejections-splat-mesh';
import {SPLAT_NORMALS_REJECTIONS} from './rejections-splat-normals';
import {SPLAT_ORTHOMOSAIC_REJECTIONS} from './rejections-splat-orthomosaic';
import {SPLAT_OUTLIER_REJECTIONS} from './rejections-splat-outlier';
import {SPLAT_OVERLAP_REJECTIONS} from './rejections-splat-overlap';
import {SPLAT_PROFILE_REJECTIONS} from './rejections-splat-profile';
import {SPLAT_RAYCAST_REJECTIONS} from './rejections-splat-raycast';
import {SPLAT_RAYGRID_REJECTIONS} from './rejections-splat-raygrid';
import {SPLAT_SAMPLE_REJECTIONS} from './rejections-splat-sample';
import {SPLAT_SECTION_REJECTIONS} from './rejections-splat-section';
import {SPLAT_SHAPE_REJECTIONS} from './rejections-splat-shape';
import {SPLAT_SIMPLIFY_REJECTIONS} from './rejections-splat-simplify';
import {SPLAT_SKYVIEW_REJECTIONS} from './rejections-splat-skyview';
import {SPLAT_SOLAR_REJECTIONS} from './rejections-splat-solar';
import {SPLAT_TRANSFORM_REJECTIONS} from './rejections-splat-transform';
import {SPLAT_VIEW_COLOR_REJECTIONS} from './rejections-splat-view-color';
import {SPLAT_TSDF_REJECTIONS} from './rejections-splat-tsdf';
import {SPLAT_UNPROJECT_REJECTIONS} from './rejections-splat-unproject';
import {SPLAT_VARIANCE_REJECTIONS} from './rejections-splat-variance';
import {SPLAT_VIEWSHED_REJECTIONS} from './rejections-splat-viewshed';
import {SPLAT_VOXEL_REJECTIONS} from './rejections-splat-voxel';

export type {KernelAuditRejection} from './kernel-audit-rejection-type';

/**
 * Cases one step above a contributor's documented maximum: rule 16 asks that they fail at
 * declaration with a short `${id}`-prefixed message naming the prop and the limit, before anything
 * compiles. Each has a passing companion case at exactly the documented maximum. The maxima are
 * sized to the core limits (128 MiB storage bindings, `capacity x lanes <= 2^32 - 1`).
 */
const rejectionTables: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPURasterMapDisagreement',
    name: 'radius above the maximum',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: raster-map-disagreement radius must be an integer in \[1, 8\]$/
  },
  {
    exportName: 'GPURasterMapDisagreement',
    name: 'one cell above the storage binding limit',
    kind: 'binding',
    limit: 134_217_728,
    rejects:
      /^Error: raster-map-disagreement grid cell plane needs 134217732 bytes in one binding \(limit 134217728\); tile the input grid$/
  },
  {
    exportName: 'GPURasterPenmanMonteith',
    name: 'one cell above the storage binding limit',
    kind: 'binding',
    limit: 134_217_728,
    rejects:
      /^Error: raster-penman-monteith grid cell plane needs 134217732 bytes in one binding \(limit 134217728\); tile the input grid$/
  },
  {
    exportName: 'GPUCertifiedDecision',
    name: 'threshold rows above the maximum',
    kind: 'binding',
    limit: 4_194_304,
    rejects:
      /^Error: certified-decision parameters\.length \/ 4 \(threshold row count\) must be an integer in \[0, 4194304\]$/
  },
  {
    exportName: 'GPUPoseLeastSquares',
    name: 'batchCount-above-maximum',
    kind: 'dispatch',
    limit: 4096,
    rejects: /^Error: pose-least-squares batchCount must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUPoseLeastSquares',
    name: 'observationCount-above-maximum',
    kind: 'binding',
    limit: 64,
    rejects: /^Error: pose-least-squares observationCount must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'particle count above the maximum',
    kind: 'dispatch',
    limit: 4096,
    rejects: /^Error: particle-filter-localization particleCount must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUParticleFilterLocalization',
    name: 'occupancy cell count above the maximum',
    kind: 'binding',
    limit: 16_777_216,
    rejects:
      /^Error: particle-filter-localization observation\.grid\.width \* height must be an integer in \[1, 16777216\]$/
  },
  ...DATAFRAME_REJECTIONS,
  ...COREGIONALIZATION_FIT_REJECTIONS,
  ...NEARSHORE_WAVES_REJECTIONS,
  ...STX06_CHANGE_POINTS_STX07_SCAN_REJECTIONS,
  ...STX04_STX05_SPACE_TIME_DENSITY_AND_K_REJECTIONS,
  ...STM08_STM09_HAWKES_AND_SINKHORN_REJECTIONS,
  ...TIME_GLUE_REJECTIONS,
  ...VALUE_CUBE_REJECTIONS,
  ...MOVEMENT_SEMANTICS_REJECTIONS,
  ...RASTER_REJECTIONS,
  ...SPATIAL_PERCEPTION_REJECTIONS,
  ...RTS_TIME_SERIES_REJECTIONS,
  ...RTS04_RTS07_MONITORING_EOF_REJECTIONS,
  ...RTS05_COMPOSITING_REJECTIONS,
  ...RTS_01_03_EMBEDDING_FDR_REJECTIONS,
  ...TERRAIN_REJECTIONS,
  ...NETWORK_REJECTIONS,
  ...POINTCLOUD_REJECTIONS,
  ...STATISTICS_REJECTIONS,
  ...GEOMETRY_REJECTIONS,
  ...GEOMETRY_LINES_REJECTIONS,
  ...CELLS_AND_JOINS_REJECTIONS,
  ...POINTS_AND_REGIONS_REJECTIONS,
  ...URBAN_ECOLOGY_REJECTIONS,
  ...SPLAT_ATTRIBUTE_REJECTIONS,
  ...SPLAT_AXES_REJECTIONS,
  ...SPLAT_CHANGE_REJECTIONS,
  ...SPLAT_CLUSTER_REJECTIONS,
  ...SPLAT_COMPOSITE_REJECTIONS,
  ...SPLAT_CONTRIBUTION_REJECTIONS,
  ...SPLAT_DENSITY_REJECTIONS,
  ...SPLAT_DEPTH_REJECTIONS,
  ...SPLAT_DSM_REJECTIONS,
  ...SPLAT_FRAME_REJECTIONS,
  ...SPLAT_LIDAR_REJECTIONS,
  ...SPLAT_MEASUREMENT_REJECTIONS,
  ...SPLAT_MERGE_REJECTIONS,
  ...SPLAT_MESH_REJECTIONS,
  ...SPLAT_NORMALS_REJECTIONS,
  ...SPLAT_ORTHOMOSAIC_REJECTIONS,
  ...SPLAT_OUTLIER_REJECTIONS,
  ...SPLAT_OVERLAP_REJECTIONS,
  ...SPLAT_PROFILE_REJECTIONS,
  ...SPLAT_RAYCAST_REJECTIONS,
  ...SPLAT_RAYGRID_REJECTIONS,
  ...SPLAT_SAMPLE_REJECTIONS,
  ...SPLAT_SECTION_REJECTIONS,
  ...SPLAT_SHAPE_REJECTIONS,
  ...SPLAT_SIMPLIFY_REJECTIONS,
  ...SPLAT_SKYVIEW_REJECTIONS,
  ...SPLAT_SOLAR_REJECTIONS,
  ...SPLAT_TRANSFORM_REJECTIONS,
  ...SPLAT_TSDF_REJECTIONS,
  ...SPLAT_UNPROJECT_REJECTIONS,
  ...SPLAT_VARIANCE_REJECTIONS,
  ...SPLAT_VIEW_COLOR_REJECTIONS,
  ...SPLAT_VIEWSHED_REJECTIONS,
  ...SPLAT_VOXEL_REJECTIONS
];

/** Explicit contracts cover every rejection; adding a case requires a reviewed phase. */
export const KERNEL_AUDIT_REJECTIONS: readonly KernelAuditRejection[] = rejectionTables.map(
  rejection => {
    const key = `${rejection.exportName} ${rejection.name}`;
    const contract = (
      KERNEL_AUDIT_REJECTION_CONTRACTS as Record<
        string,
        Pick<KernelAuditRejection, 'phase' | 'validation'>
      >
    )[key];
    if (!contract) throw new Error(`Missing rejection contract: ${key}`);
    return {...rejection, ...contract};
  }
);

/**
 * Messages of the generic declaration guards (`createWGSLKernelNode`, `GPUCommandGraph` buffers,
 * dispatch layout). They are backstops: a documented maximum that only they refuse is a finding,
 * because their message names neither the contributor ID nor the prop.
 */
export const GENERIC_REFUSAL_PATTERNS: readonly RegExp[] = [
  /: kernel \S+ binding \w+ needs \d+ bytes/,
  /GPUCommandGraph buffer "[^"]+" exceeds/,
  /element count must be a non-negative uint32/,
  /exceeds (one bounded|bounded one-dimensional|device dispatch)/
];
