// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the dataframe cases. */
export const DATAFRAME_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'row count above the maximum',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: embedding-mixture rowCount must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'dimensions above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: embedding-mixture dimensions must be an integer in \[1, 128\]$/
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'component count above the maximum',
    kind: 'dispatch',
    limit: 16,
    rejects: /^Error: embedding-mixture componentCount must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: embedding-mixture maximumIterations must be an integer in \[0, 64\]$/
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'sweep terms above the maximum',
    kind: 'dispatch',
    limit: 16777216,
    rejects:
      /^Error: embedding-mixture rowCount \* dimensions \* componentCount must be an integer in \[1, 16777216\]$/
  },
  {
    exportName: 'GPUColumnCorrelation',
    name: 'columns above the maximum',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: column-correlation columnCount must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUColumnCorrelation',
    name: 'rows above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects:
      /^Error: column-correlation rowCount \(values\.length \/ columnCount\) must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: 'GPUColumnPCA',
    name: 'columns above the maximum',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: column-pca columnCount must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUColumnPCA',
    name: 'rows above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects:
      /^Error: column-pca rowCount \(values\.length \/ columnCount\) must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: 'GPUColumnPCA',
    name: 'components above the maximum',
    kind: 'binding',
    limit: 16,
    rejects: /^Error: column-pca componentCount must be an integer in \[1, 16\]$/
  },
  {
    exportName: 'GPUColumnPCA',
    name: 'sweeps above the maximum',
    kind: 'dispatch',
    limit: 32,
    rejects: /^Error: column-pca maximumIterations must be an integer in \[0, 32\]$/
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'response rows above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: global-poisson-glm response\.length must be an integer in \[1, 1048576\]$/
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'predictor count above the maximum',
    kind: 'binding',
    limit: 8,
    rejects: /^Error: global-poisson-glm predictorCount must be an integer in \[0, 8\]$/
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'update budget above the maximum',
    kind: 'dispatch',
    limit: 128,
    rejects: /^Error: global-poisson-glm maximumIterations must be an integer in \[0, 128\]$/
  },
  {
    exportName: 'GPUEnsembleReliability',
    name: 'one cell above the core ensemble binding limit at maximum members',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: ensemble-reliability ensemble chunk 0 needs 134218240 bytes in one binding \(limit 134217728\); reduce the chunk row count or output capacity$/
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'numeric rows one above the storage binding maximum',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: column-profile columns\[0\]\.values chunk 0 needs 134217732 bytes in one binding \(limit 134217728\); reduce the chunk row count or output capacity$/
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'row metadata one above uint32 addressing',
    kind: 'binding',
    limit: 4294967295,
    rejects:
      /^Error: column-profile columns\[0\] length must be at most 4294967295: row indices and counts use uint32$/
  },

  {
    exportName: 'GPUColumnProfile',
    name: 'category total one above the maximum, 16 columns',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: column-profile category columns categoryCount total must be at most 33554432$/
  },
  {
    exportName: 'GPUTemporalReduction',
    name: 'word times, slots one cell row above the binding limit',
    kind: 'binding',
    limit: 16777216,
    rejects:
      /^Error: temporal-reduction cellCount \* bucketCount must be at most 16777216 with uint32x2 times$/
  },
  {
    exportName: 'GPUInequality',
    name: 'zone count one above the maximum, per-zone views only',
    kind: 'binding',
    limit: 3050402,
    rejects: /^Error: inequality zoneCount must be an integer in \[1, 3050402\]$/
  },
  {
    exportName: 'GPUInequality',
    name: 'zones x 1025 knots one zone above the maximum',
    kind: 'binding',
    limit: 33554432,
    rejects: /^Error: inequality zoneCount x lorenzKnotCount must be at most 33554432$/
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'uint32x2 keys, groups one above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: group-statistics output.keys rows must be at most 8388608$/
  },
  ...[
    ['GPUColumnQuantiles', 'column-quantiles', 'values length'],
    ['GPUClassBreaks', 'class-breaks', 'values length']
  ].map(
    ([exportName, id, property]): KernelAuditRejection => ({
      exportName,
      name: 'one row above the maximum (2^24 + 1), float32 counts',
      kind: 'binding',
      limit: 16777216,
      rejects: new RegExp(
        `^Error: ${id} ${property} must be .*16777216\\]? \\(2\\^24\\): .*float32 and are exact only up to 2\\^24$`
      )
    })
  ),
  ...[
    ['GPUVariogram', 'variogram', 'maximum rows and lattice, 409 bins with robust channel'],
    [
      'GPUSpatialCorrelogram',
      'spatial-correlogram',
      'cumulative bands, maximum rows, lattice and bands'
    ],
    [
      'GPUSpatialCorrelogram',
      'spatial-correlogram',
      'annulus bands, maximum rows, lattice and bands'
    ],
    ['GPURipley', 'ripley', 'maximum rows and lattice, 256 radii, every output'],
    [
      'GPURipleyEnvelope',
      'ripley-envelope',
      'maximum rows and lattice, 199 simulations, 256 radii'
    ],
    ['GPUPointPatternIndices', 'point-pattern-indices', 'maximum rows and lattice, every output'],
    [
      'GPURipleyDistanceFunctions',
      'ripley-distance-functions',
      'maximum rows, lattice and reference grid (2^24)'
    ]
  ].map(
    ([exportName, id, name]): KernelAuditRejection => ({
      exportName,
      name: `${name} (points above the maximum)`,
      kind: 'binding',
      limit: 11184810,
      rejects: new RegExp(`^Error: ${id} positions length must be an integer in \\[1, 11184810\\]$`)
    })
  )
];
