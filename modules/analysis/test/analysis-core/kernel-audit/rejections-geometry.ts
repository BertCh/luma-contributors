// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the geometry cases, one step above each documented maximum. */
export const GEOMETRY_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUAdaptiveS2PredicateFilter',
    name: 'crossing row count above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects: /^Error: adaptive-s2-predicate-filter rowCount must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'GPUAdaptiveS2PredicateFilter',
    name: 'aligned fourth binding above the device limit',
    kind: 'binding',
    limit: 36,
    rejects:
      /^Error: adaptive-s2-predicate-filter fourth chunk 0 needs 40 bytes in one binding \(limit 36\)/
  },
  {
    exportName: 'GPULabelConflictGraph',
    name: 'candidate count above the maximum',
    kind: 'binding',
    limit: 16384,
    rejects: /^Error: label-conflict-graph boxes length must be an integer in \[0, 16384\]$/
  },
  {
    exportName: 'GPULabelConflictGraph',
    name: 'pair capacity above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: label-conflict-graph maximumPairs must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: 'GPUFeatureDisplacement',
    name: 'positions above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: feature-displacement positions rows must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: 'GPUFeatureDisplacement',
    name: 'grid side above the maximum',
    kind: 'binding',
    limit: 512,
    rejects: /^Error: feature-displacement gridSide must be an integer in \[3, 512\]$/
  },
  {
    exportName: 'GPUFeatureDisplacement',
    name: 'candidate capacity above the maximum',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: feature-displacement candidateCapacity must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUFeatureDisplacement',
    name: 'iteration budget above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: feature-displacement maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPUPredictionReconciliation',
    name: 'live prediction count above one row',
    kind: 'binding',
    limit: 1,
    rejects: /^Error: GPUPredictionReconciliation predictionCount must have 1 rows$/
  },
  {
    exportName: 'GPUPredictionReconciliation',
    name: 'candidate capacity above the maximum',
    kind: 'binding',
    limit: 262144,
    rejects:
      /^Error: GPUPredictionReconciliation candidateCapacity must be an integer in \[1, 262144\]$/
  },
  {
    exportName: 'GPUPredictionReconciliation',
    name: 'vertex bound above the maximum',
    kind: 'binding',
    limit: 64,
    rejects:
      /^Error: GPUPredictionReconciliation maximumVerticesPerFeature must be an integer in \[3, 64\]$/
  },
  {
    exportName: 'GPUPredictionReconciliation',
    name: 'insufficient storage bindings',
    kind: 'binding',
    limit: 7,
    rejects: /^Error: GPUPredictionReconciliation storage bindings per pass must be at most 7$/
  },
  {
    exportName: 'GPUWindingNumber',
    name: 'triangle count above the maximum',
    kind: 'binding',
    limit: 16384,
    rejects: /^Error: winding-number triangles\.length must be an integer in \[0, 16384\]$/
  },
  {
    exportName: 'GPUWindingNumber',
    name: 'ring vertex count above the maximum',
    kind: 'binding',
    limit: 16384,
    rejects: /^Error: winding-number positions\.length must be an integer in \[3, 16384\]$/
  },
  {
    exportName: 'GPUWindingNumber',
    name: 'tile budget above the maximum',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: winding-number maximumIterations must be an integer in \[0, 256\]$/
  },
  {
    exportName: 'GPUProbabilisticGeometry',
    name: 'scalar probability interval destination',
    kind: 'binding',
    limit: 32,
    rejects:
      /^Error: probabilistic-geometry output\.probabilityInterval must be packed, uint32-aligned float32x2 GPU data; received float32$/
  },
  {
    exportName: 'GPUSegmentIntersection',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: segment-intersection left\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPUGeometryPredicates',
    name: 'polygons above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: geometry-predicates geometry\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPULineNoding',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: line-noding lines\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPULineNoding',
    name: 'piece bound above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: line-noding lines \+ 4 x intersectionCapacity must be at most 4194304$/
  },
  {
    exportName: 'GPUPolygonize',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: polygonize lines\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPUMakeValid',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: make-valid lines\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPUGeometryValidity',
    name: 'polygons above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: geometry-validity polygons\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPULineClipByPolygon',
    name: 'line vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: line-clip-by-polygon lines\.positions rows \+ 2 x intersectionCapacity must be at most 4194304$/
  },
  {
    exportName: 'GPULineClipByPolygon',
    name: 'polygon vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: line-clip-by-polygon polygons\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPULineClipByPolygon',
    name: 'sub-piece bound above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: line-clip-by-polygon lines\.positions rows \+ 2 x intersectionCapacity must be at most 4194304$/
  },
  {
    exportName: 'GPUSharedPaths',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: shared-paths left\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPUSharedPaths',
    name: 'intersections above the maximum',
    kind: 'binding',
    limit: 2796202,
    rejects: /^Error: shared-paths intersectionCapacity must be an integer in \[1, 2796202\]$/
  },
  {
    exportName: 'GPULineSplit',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: line-split lines\.positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPULineSplit',
    name: 'piece bound above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: line-split lines \+ 4 x intersectionCapacity must be at most 4194304$/
  },
  {
    exportName: 'GPUPolygonOverlay',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: polygon-overlay hotPixelSegmentTables needs 600871040 bytes in one binding \(limit 134217728\); reduce capacities or split input features$/
  },
  {
    exportName: 'GPUPolygonOverlay',
    name: 'hot pixels above the maximum',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: polygon-overlay hotPixelSegmentTables needs 134217856 bytes in one binding \(limit 134217728\); reduce capacities or split input features$/
  },
  {
    exportName: 'GPUCoverageSimplification',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 4194304,
    rejects: /^Error: coverage-simplification positions rows must be at most 4194304$/
  },
  {
    exportName: 'GPUCoverageValidity',
    name: 'vertices above the maximum',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: coverage-validity segmentTable needs 134217760 bytes in one binding \(limit 134217728\); split the input or reduce capacity$/
  }
];
