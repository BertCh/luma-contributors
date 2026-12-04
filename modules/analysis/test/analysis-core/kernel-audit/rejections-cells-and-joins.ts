// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the cells-and-joins cases. */
export const CELLS_AND_JOINS_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUCellCover',
    name: 'quadbin candidateCapacity above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: cell-cover candidateCapacity must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUCellCover',
    name: 'quadbin edge slab entries above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects: /^Error: cell-cover positions rows \+ edgeSlabEntryCapacity must be at most 16777216$/
  },
  {
    exportName: 'GPUCellWeights',
    name: 'radius-eight rows above the maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 77314,
    rejects: /^Error: cell-weights cells\.length must be an integer in \[1, 77314\]$/
  },
  {
    exportName: 'GPUCellWeights',
    name: 'CSR slots above the maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: cell-weights output\.neighbors\.length must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPURasterToH3',
    name: 'candidateCapacity above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: raster-to-h3 candidateCapacity must be an integer in \[0, 4194304\]$/
  },
  {
    exportName: 'GPURasterToH3',
    name: 'tupleCapacity above the maximum',
    kind: 'binding',
    limit: 65536,
    rejects: /^Error: raster-to-h3 tupleCapacity must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUH3ToRaster',
    name: 'crossingCapacity above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: h3-to-raster crossingCapacity must be an integer in \[2, 4194304\]$/
  },
  {
    exportName: 'GPUNeighborSearch',
    name: 'radius gridSize above the maximum',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: neighbor-search gridSize cells needs 134217732 bytes, above the device limit of 134217728; reduce rows, grid size or neighborCount, or use smaller independent queries$/
  },
  {
    exportName: 'GPUNearestFeatureJoin',
    name: 'neighbors node table above the maximum',
    kind: 'binding',
    limit: 33554432,
    rejects:
      /^Error: nearest-feature-join node table words \(leafCapacity, queries\) must be at most 33554432$/
  },
  {
    exportName: 'GPUSpatialJoinCandidates',
    name: 'polygons pair capacity above the maximum',
    kind: 'binding',
    limit: 16777216,
    rejects:
      /^Error: spatial-join-candidates output.leftRows.length must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUTrackSimilarity',
    name: 'pairs above the maximum',
    kind: 'dispatch',
    limit: 16777215,
    rejects: /^Error: track-similarity pairA.length must be an integer in \[0, 16777215\]$/
  },
  {
    exportName: 'GPUTrajectoryEncounters',
    name: 'lattice above the maximum',
    kind: 'binding',
    limit: 33554431,
    rejects: /^Error: trajectory-encounters columns x rows x bucketCount must be at most 33554431$/
  },
  {
    exportName: 'GPUTrajectoryConvoys',
    name: 'trackCount above the maximum',
    kind: 'binding',
    limit: 32,
    rejects: /^Error: trajectory-convoys trackCount must be an integer in \[2, 32\]$/
  },
  {
    exportName: 'GPUTrajectoryConvoys',
    name: 'bucketCount above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: trajectory-convoys bucketCount must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUTrajectoryPlayhead',
    name: 'tracks above the maximum',
    kind: 'binding',
    limit: 6710886,
    rejects: /^Error: trajectory-playhead tracks must be at most 6710886$/
  }
];
