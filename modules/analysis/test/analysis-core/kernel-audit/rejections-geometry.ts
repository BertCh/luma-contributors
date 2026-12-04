// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected declaration refusals of the geometry cases, one step above each documented maximum. */
export const GEOMETRY_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'addLocalFrameRecipe',
    name: 'inverse rectangle beyond the nearby pole radius',
    phase: 'declaration',
    kind: 'binding',
    limit: 90,
    rejects: /^Error: local-frame-recipe planarBounds corner radius must be at most .*nearer pole/
  },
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
    exportName: 'GPUFootprintRegularization',
    name: 'position capacity above the maximum',
    kind: 'binding',
    limit: 1310720,
    rejects:
      /^Error: footprint-regularization input\.positions length must be an integer in \[0, 1310720\]$/
  },
  {
    exportName: 'GPUFootprintRegularization',
    name: 'ring offsets above the maximum',
    kind: 'binding',
    limit: 262145,
    rejects:
      /^Error: footprint-regularization input\.ringOffsets length must be an integer in \[1, 262145\]$/
  },
  {
    exportName: 'GPUFootprintRegularization',
    name: 'polygon offsets above the maximum',
    kind: 'binding',
    limit: 262145,
    rejects:
      /^Error: footprint-regularization input\.polygonOffsets length must be an integer in \[1, 262145\]$/
  },
  {
    exportName: 'GPUFootprintRegularization',
    name: 'parameter view shorter than three words',
    kind: 'binding',
    limit: 3,
    rejects: /^Error: footprint-regularization parameters must have 3 rows$/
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
    exportName: 'GPUObjectAgreement',
    name: 'prediction capacity above the maximum',
    kind: 'binding',
    limit: 16384,
    rejects:
      /^Error: object-agreement reconciliation\.prediction\.matchRows\.length must be an integer in \[0, 16384\]$/
  },
  {
    exportName: 'GPUObjectAgreement',
    name: 'threshold view above one row',
    kind: 'binding',
    limit: 1,
    rejects: /^Error: object-agreement parameters must have 1 rows$/
  },
  {
    exportName: 'GPUBinaryExtentAgreement',
    name: 'event class index above one',
    kind: 'binding',
    limit: 1,
    rejects: /^Error: binary-extent-agreement positiveClassIndex must be an integer in \[0, 1\]$/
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
    exportName: 'GPUMeshSimplification',
    name: 'input vertex capacity above the maximum',
    kind: 'binding',
    limit: 131072,
    rejects:
      /^Error: mesh-simplification input\.positions\.length must be an integer in \[0, 131072\]$/
  },
  {
    exportName: 'GPUMeshSampling',
    name: 'vertex capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: mesh-sampling mesh\.positions\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUMeshSampling',
    name: 'triangle capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: mesh-sampling mesh\.triangles\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUMeshSampling',
    name: 'output capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: mesh-sampling output\.ids\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUMeshSampling',
    name: 'sample count above the maximum',
    kind: 'dispatch',
    limit: 8388608,
    rejects: /^Error: mesh-sampling sampleCount must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUMeshSampling',
    name: 'overlapping aligned count bindings',
    kind: 'binding',
    limit: 'aligned binding byte ranges must not overlap',
    rejects:
      /^Error: mesh-sampling output\.status\.count chunk 0 and output\.status\.requiredCount chunk 0 aligned binding byte ranges must not overlap$/
  },
  {
    exportName: 'GPUMeshMeasures',
    name: 'position capacity above the maximum',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: mesh-measures mesh\.positions\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUMeshMeasures',
    name: 'triangle capacity above the maximum',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: mesh-measures mesh\.triangles\.length must be an integer in \[0, 1048576\]$/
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
