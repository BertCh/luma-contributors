// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_POINT_CLOUD_COVERAGE_ANY_POINT,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  type GPUPointCloudSurfacesOutput,
  type PointCloudRasterGrid
} from '../../pointcloud-analysis/operations/gpu-pointcloud-surfaces';
import {GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW} from '../../pointcloud-analysis/operations/gpu-pointcloud-coverage-validity';
import type {GPUPointCloudTreeCrownsOutput} from './tree-crowns-recipe';
import {
  CROWN_POINT_PARAMETER_INDEX,
  TREE_CROWN_PARAMETER_INDEX,
  TREE_CROWNS_ID
} from './tree-crown-parameters';

const MISSING_LABEL = '0xffffffffu';
/** Three uint32 words per marker cell: cell count, point count and raw canopy maximum bits. */
export const CROWN_AGGREGATE_WORD_COUNT = 3;

export function createCrownParameterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: GraphDataView<'float32'>,
  {
    groundClass,
    pointParameters
  }: {
    groundClass: GraphDataView<'uint32'>;
    pointParameters: GraphDataView<'uint32'>;
  },
  summitParameters: GraphDataView<'float32'>,
  summitGridValues: Float32Array,
  locationParameters: GraphDataView<'float32'>,
  grid: PointCloudRasterGrid,
  code: GraphDataView<'uint32'>
) {
  const fixedSummitWords = Array.from(
    summitGridValues.slice(2),
    (value, index) =>
      `summitParameters[summitParametersOffset + ${index + 2}u] = ${getWGSLFloatLiteral(value)};`
  );
  const fixedLocationWords = [...grid.origin, grid.cellSize].map(
    (value, index) =>
      `locationParameters[locationParametersOffset + ${index}u] = ${getWGSLFloatLiteral(Math.fround(value))};`
  );
  return createWGSLKernelNode(graph, {
    id: `${id}-parameters`,
    operation: TREE_CROWNS_ID,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('groundClass', groundClass),
      getWGSLKernelBinding('pointParameters', pointParameters, 'read_write'),
      getWGSLKernelBinding('summitParameters', summitParameters, 'read_write'),
      getWGSLKernelBinding('locationParameters', locationParameters, 'read_write'),
      getWGSLKernelBinding('code', code, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `
let minimumHeight = parameters[parametersOffset + ${TREE_CROWN_PARAMETER_INDEX.minimumHeight}u];
let radius = parameters[parametersOffset + ${TREE_CROWN_PARAMETER_INDEX.radius}u];
let minimumDrop = parameters[parametersOffset + ${TREE_CROWN_PARAMETER_INDEX.minimumDrop}u];
let valid = isFiniteValue(minimumHeight) && minimumHeight > 0.0 &&
            isFiniteValue(radius) && radius > 0.0 &&
            isFiniteValue(minimumDrop) && minimumDrop >= 0.0;
code[codeOffset] = u32(!valid);
pointParameters[pointParametersOffset + ${CROWN_POINT_PARAMETER_INDEX.groundClass}u] = groundClass[groundClassOffset];
pointParameters[pointParametersOffset + ${CROWN_POINT_PARAMETER_INDEX.minimumHeightBits}u] = bitcast<u32>(minimumHeight);
// Supply a harmless radius when setup failed. The domain is empty in that case.
summitParameters[summitParametersOffset] = select(${getWGSLFloatLiteral(summitGridValues[2])}, radius, valid);
summitParameters[summitParametersOffset + 1u] = select(0.0, minimumDrop, valid);
${fixedSummitWords.join('\n')}
${fixedLocationWords.join('\n')}`
  });
}

export function createCrownCanopyMaskNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  surfaces: GPUPointCloudSurfacesOutput,
  parameters: GraphDataView<'float32'>,
  code: GraphDataView<'uint32'>,
  validity: GraphDataView<'uint32'>
) {
  const coverageRequired = GPU_POINT_CLOUD_COVERAGE_ANY_POINT | GPU_POINT_CLOUD_COVERAGE_GROUND;
  const coverageMask = coverageRequired | GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW;
  return createWGSLKernelNode(graph, {
    id: `${id}-canopy-domain`,
    operation: TREE_CROWNS_ID,
    invocationCount: validity.length,
    bindings: [
      getWGSLKernelBinding('canopy', surfaces.canopy),
      getWGSLKernelBinding('coverage', surfaces.coverage),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('code', code),
      getWGSLKernelBinding('validity', validity, 'read_write')
    ],
    body: `
let covered = (coverage[coverageOffset + index] & ${coverageMask}u) == ${coverageRequired}u;
let tallEnough = canopy[canopyOffset + index] >= parameters[parametersOffset + ${TREE_CROWN_PARAMETER_INDEX.minimumHeight}u];
validity[validityOffset + index] = u32(code[codeOffset] == 0u && covered && tallEnough);`
  });
}

export function createCrownWatershedInputNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  smoothed: GraphDataView<'float32'>,
  validity: GraphDataView<'uint32'>,
  summitMask: GraphDataView<'uint32'>,
  inverted: GraphDataView<'float32'>,
  markers: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-watershed-input`,
    operation: TREE_CROWNS_ID,
    invocationCount: smoothed.length,
    bindings: [
      getWGSLKernelBinding('smoothed', smoothed),
      getWGSLKernelBinding('validity', validity),
      getWGSLKernelBinding('summitMask', summitMask),
      getWGSLKernelBinding('inverted', inverted, 'read_write'),
      getWGSLKernelBinding('markers', markers, 'read_write')
    ],
    body: `
let valid = validity[validityOffset + index] != 0u;
inverted[invertedOffset + index] = select(0.0, -smoothed[smoothedOffset + index], valid);
markers[markersOffset + index] = select(0u, index + 1u, valid && summitMask[summitMaskOffset + index] != 0u);`
  });
}

export function createCrownCellNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  watershedLabels: GraphDataView<'uint32'>,
  canopy: GraphDataView<'float32'>,
  crowns: GPUPointCloudTreeCrownsOutput['crowns'],
  aggregates: GraphDataView<'uint32'>
) {
  return [
    createFillNode(graph, {
      id: `${id}-clear-aggregates`,
      operation: TREE_CROWNS_ID,
      view: aggregates,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-crown-cells`,
      operation: TREE_CROWNS_ID,
      invocationCount: watershedLabels.length,
      bindings: [
        getWGSLKernelBinding('watershedLabels', watershedLabels),
        getWGSLKernelBinding('canopy', canopy),
        getWGSLKernelBinding('crownLabels', crowns.labels, 'read_write'),
        getWGSLKernelBinding('crownValidity', crowns.validity, 'read_write'),
        getWGSLKernelBinding('aggregates', aggregates, 'atomic')
      ],
      body: `
let label = watershedLabels[watershedLabelsOffset + index];
// The watershed writes zero for background and a reserved high word on exhaustion.
let assigned = label > 0u && label <= ${watershedLabels.length}u;
crownLabels[crownLabelsOffset + index] = select(${MISSING_LABEL}, label, assigned);
crownValidity[crownValidityOffset + index] = u32(assigned);
if (assigned) {
  let aggregate = aggregatesOffset + ${CROWN_AGGREGATE_WORD_COUNT}u * (label - 1u);
  atomicAdd(&aggregates[aggregate], 1u);
  // Eligible raw canopy is positive and finite, so the unsigned float words have height order.
  atomicMax(&aggregates[aggregate + 2u], bitcast<u32>(canopy[canopyOffset + index]));
}`
    })
  ];
}

export function createCrownPointNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: {
    positions: GraphDataView<'float32x3'>;
    classifications: GraphDataView<'uint32'>;
    pointParameters: GraphDataView<'uint32'>;
    terrain: GraphDataView<'float32'>;
    sortedKeys: GraphDataView<'uint32'>;
    sortedIndices: GraphDataView<'uint32'>;
    crownLabels: GraphDataView<'uint32'>;
  },
  points: GPUPointCloudTreeCrownsOutput['points'],
  aggregates: GraphDataView<'uint32'>
) {
  const {
    positions,
    classifications,
    pointParameters,
    terrain,
    sortedKeys,
    sortedIndices,
    crownLabels
  } = input;
  if (positions.length === 0) return [];
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-gather-points`,
      operation: TREE_CROWNS_ID,
      invocationCount: positions.length,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('classifications', classifications),
        getWGSLKernelBinding('pointParameters', pointParameters),
        getWGSLKernelBinding('terrain', terrain),
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('crownLabels', crownLabels),
        getWGSLKernelBinding('pointLabels', points.labels, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: `
let cell = sortedKeys[sortedKeysOffset + index];
let pointRow = sortedIndices[sortedIndicesOffset + index];
pointLabels[pointLabelsOffset + pointRow] = ${MISSING_LABEL};
let groundClass = pointParameters[pointParametersOffset + ${CROWN_POINT_PARAMETER_INDEX.groundClass}u];
if (cell == ${MISSING_LABEL} || classifications[classificationsOffset + pointRow] == groundClass) { return; }
let label = crownLabels[crownLabelsOffset + cell];
if (label == ${MISSING_LABEL}) { return; }
let height = positions[positionsOffset + pointRow * 3u + 2u] - terrain[terrainOffset + cell];
let minimumHeight = bitcast<f32>(pointParameters[pointParametersOffset + ${CROWN_POINT_PARAMETER_INDEX.minimumHeightBits}u]);
if (isFiniteValue(height) && height >= minimumHeight) {
  pointLabels[pointLabelsOffset + pointRow] = label;
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-points`,
      operation: TREE_CROWNS_ID,
      invocationCount: positions.length,
      bindings: [
        getWGSLKernelBinding('pointLabels', points.labels),
        getWGSLKernelBinding('pointValidity', points.validity, 'read_write'),
        getWGSLKernelBinding('aggregates', aggregates, 'atomic')
      ],
      body: `
let label = pointLabels[pointLabelsOffset + index];
let assigned = label != ${MISSING_LABEL};
pointValidity[pointValidityOffset + index] = u32(assigned);
if (assigned) {
  atomicAdd(&aggregates[aggregatesOffset + ${CROWN_AGGREGATE_WORD_COUNT}u * (label - 1u) + 1u], 1u);
}`
    })
  ];
}

export function createCrownTreeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: PointCloudRasterGrid,
  summitIds: GraphDataView<'uint32'>,
  locationParameters: GraphDataView<'float32'>,
  smoothed: GraphDataView<'float32'>,
  aggregates: GraphDataView<'uint32'>,
  trees: GPUPointCloudTreeCrownsOutput['trees']
) {
  if (summitIds.length === 0) return [];
  const {
    ids,
    positions,
    cellCount,
    pointCount,
    maximum,
    status: {count}
  } = trees;
  const northRow = grid.rowDirection === 'north' ? 'row' : `${grid.height - 1}u - row`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-tree-statistics`,
      operation: TREE_CROWNS_ID,
      invocationCount: summitIds.length,
      bindings: [
        getWGSLKernelBinding('summitIds', summitIds),
        getWGSLKernelBinding('treeCount', count),
        getWGSLKernelBinding('aggregates', aggregates),
        getWGSLKernelBinding('treeIds', ids, 'read_write'),
        getWGSLKernelBinding('cellCount', cellCount, 'read_write'),
        getWGSLKernelBinding('pointCount', pointCount, 'read_write'),
        getWGSLKernelBinding('maximum', maximum, 'read_write')
      ],
      body: `
if (index >= treeCount[treeCountOffset]) { return; }
let summitCell = summitIds[summitIdsOffset + index];
let aggregate = aggregatesOffset + summitCell * ${CROWN_AGGREGATE_WORD_COUNT}u;
treeIds[treeIdsOffset + index] = summitCell + 1u;
cellCount[cellCountOffset + index] = aggregates[aggregate];
pointCount[pointCountOffset + index] = aggregates[aggregate + 1u];
maximum[maximumOffset + index] = bitcast<f32>(aggregates[aggregate + 2u]);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-tree-positions`,
      operation: TREE_CROWNS_ID,
      invocationCount: summitIds.length,
      bindings: [
        getWGSLKernelBinding('summitIds', summitIds),
        getWGSLKernelBinding('treeCount', count),
        getWGSLKernelBinding('locationParameters', locationParameters),
        getWGSLKernelBinding('smoothed', smoothed),
        getWGSLKernelBinding('treePositions', positions, 'read_write')
      ],
      body: `
if (index >= treeCount[treeCountOffset]) { return; }
let summitCell = summitIds[summitIdsOffset + index];
let row = summitCell / ${grid.width}u;
let column = summitCell % ${grid.width}u;
let northRow = ${northRow};
let cellSize = locationParameters[locationParametersOffset + 2u];
let positionOffset = treePositionsOffset + 3u * index;
treePositions[positionOffset] = fma(f32(column) + 0.5, cellSize, locationParameters[locationParametersOffset]);
treePositions[positionOffset + 1u] = fma(f32(northRow) + 0.5, cellSize, locationParameters[locationParametersOffset + 1u]);
treePositions[positionOffset + 2u] = smoothed[smoothedOffset + summitCell];`
    })
  ];
}

export function createCrownCompleteNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {trees, status}: GPUPointCloudTreeCrownsOutput
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-complete`,
    operation: TREE_CROWNS_ID,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('code', status.code),
      getWGSLKernelBinding('radiusClamped', status.radiusClamped),
      getWGSLKernelBinding('converged', status.converged),
      getWGSLKernelBinding('overflow', trees.status.overflow),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    body: `
complete[completeOffset] = u32(code[codeOffset] == 0u && radiusClamped[radiusClampedOffset] == 0u &&
                              converged[convergedOffset] == 1u && overflow[overflowOffset] == 0u);`
  });
}
