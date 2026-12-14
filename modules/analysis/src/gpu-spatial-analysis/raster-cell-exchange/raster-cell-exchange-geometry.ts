// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createExchangeScratchFactory,
  type GPUH3RasterExchangeCells
} from './raster-cell-exchange-layout';
import {
  EXCHANGE_CELL_ROW_MODE,
  getExchangeAffineValidityWGSL,
  getExchangeCellKeyWGSL,
  getExchangePixelCoordinatesWGSL,
  getPrepareExchangeRingWGSL
} from './raster-cell-exchange-kernels';

/** Four layout kernels and the bounded hierarchy of one packed uint32 scan. */
export const EXCHANGE_GEOMETRY_NODE_ALLOWANCE = 16;

type ExchangePolygonPlan = {
  id: string;
  operation: string;
  geometry: GPUH3RasterExchangeCells;
  boundaryStride: number;
  parameters: GraphDataView<'float32'>;
  grid: {width: number; height: number; pixelInterpretation: 'area' | 'point'};
} & (
  | {
      direction: 'aggregate';
      centerSampleMask?: GraphDataView<'uint32'>;
      approximation: GraphDataView<'uint32'>;
      cellArea: GraphDataView<'float32'>;
    }
  | {
      direction: 'burn';
      unresolvedCount: GraphDataView<'uint32'>;
      values: GraphDataView<'float32'>;
      mask?: GraphDataView<'uint32'>;
      inputComplete?: GraphDataView<'uint32'>;
    }
);

/**
 * Converts original H3 rows to one polygon/ring slot each, with compact vertex offsets.
 * Empty rings preserve row identity and contribute no candidates or scanline crossings.
 */
export function getExchangePolygonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ExchangePolygonPlan
) {
  const {id, operation, geometry, boundaryStride} = plan;
  const rowCount = geometry.cells.length;
  const vertexCapacity = geometry.boundaries.length;
  const scratch = createExchangeScratchFactory(graph, id);
  const positions = scratch('positions', 'float32x2', vertexCapacity);
  const prepared = scratch('prepared-positions', 'float32x2', vertexCapacity);
  const counts = scratch('ring-counts', 'uint32', rowCount + 1);
  const featureOffsets = scratch('feature-offsets', 'uint32', rowCount + 1);
  const polygonOffsets = scratch('polygon-offsets', 'uint32', rowCount + 1);
  const ringOffsets = scratch('ring-offsets', 'uint32', rowCount + 1);
  const rowModes = scratch('row-modes', 'uint32', rowCount);
  const affineValid = scratch('affine-valid', 'uint32', 1);
  const aggregate = plan.direction === 'aggregate' ? plan : undefined;
  const burn = plan.direction === 'burn' ? plan : undefined;
  const identityParameters = scratch('pixel-affine', 'float32', aggregate ? 8 : 4);
  const probability = aggregate ? scratch('median-probability', 'float32', 1) : undefined;

  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-layout`,
      operation,
      invocationCount: rowCount + 1,
      bindings: [
        {name: 'features', view: featureOffsets, type: 'u32', access: 'read_write'},
        {name: 'polygons', view: polygonOffsets, type: 'u32', access: 'read_write'},
        {name: 'identity', view: identityParameters, type: 'f32', access: 'read_write'},
        {name: 'settings', view: plan.parameters, type: 'f32', access: 'read'},
        {name: 'affineValid', view: affineValid, type: 'u32', access: 'read_write'},
        ...(aggregate && probability
          ? [
              {
                name: 'probability',
                view: probability,
                type: 'f32' as const,
                access: 'read_write' as const
              },
              {
                name: 'approximation',
                view: aggregate.approximation,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : []),
        ...(burn
          ? [
              {
                name: 'unresolvedCount',
                view: burn.unresolvedCount,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      declarations: getExchangeAffineValidityWGSL(),
      body: /* wgsl */ `
features[featuresOffset + index] = index;
polygons[polygonsOffset + index] = index;
if (index != 0u) { return; }
affineValid[affineValidOffset] = u32(usableAffine());
identity[identityOffset] = 0.0;
identity[identityOffset + 1u] = 0.0;
identity[identityOffset + 2u] = 1.0;
${
  aggregate
    ? `
identity[identityOffset + 3u] = 0.0;
identity[identityOffset + 4u] = 0.0;
identity[identityOffset + 5u] = 1.0;
identity[identityOffset + 6u] = 1.0;
identity[identityOffset + 7u] = 0.0;
probability[probabilityOffset] = 0.5;
approximation[approximationOffset] = 0u;`
    : `
identity[identityOffset + 3u] = 1.0;
unresolvedCount[unresolvedCountOffset] = 0u;`
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-select-cell-rows`,
      operation,
      invocationCount: rowCount,
      bindings: [
        {name: 'cells', view: geometry.cells, type: 'u32', access: 'read'},
        ...(burn || aggregate?.centerSampleMask
          ? [
              {
                name: 'affineValid',
                view: affineValid,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'modes', view: rowModes, type: 'u32', access: 'read_write'},
        ...(aggregate?.centerSampleMask
          ? [
              {
                name: 'sampleMask',
                view: aggregate.centerSampleMask,
                type: 'u32' as const,
                access: 'read' as const
              },
              {
                name: 'approximation',
                view: aggregate.approximation,
                type: 'atomic<u32>' as const,
                access: 'read_write' as const
              }
            ]
          : []),
        ...(burn
          ? [{name: 'cellValues', view: burn.values, type: 'f32' as const, access: 'read' as const}]
          : []),
        ...(burn?.mask
          ? [{name: 'mask', view: burn.mask, type: 'u32' as const, access: 'read' as const}]
          : []),
        ...(burn?.inputComplete
          ? [
              {
                name: 'inputComplete',
                view: burn.inputComplete,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : [])
      ],
      declarations: `${getExchangeCellKeyWGSL(geometry.wordOrder ?? 'little-endian')}
${burn ? IS_FINITE_VALUE_WGSL : ''}`,
      body: /* wgsl */ `
let eligible = validCellKey(index)
  ${burn ? '&& affineValid[affineValidOffset] != 0u && isFiniteValue(cellValues[cellValuesOffset + index])' : ''}
  ${burn?.mask ? '&& mask[maskOffset + index] != 0u' : ''}
  ${burn?.inputComplete ? '&& inputComplete[inputCompleteOffset] == 1u' : ''};
var mode = u32(eligible);
${
  aggregate?.centerSampleMask
    ? `
if (eligible && sampleMask[sampleMaskOffset + index] != 0u) {
  mode = 0u;
  if (affineValid[affineValidOffset] != 0u) {
    mode = ${EXCHANGE_CELL_ROW_MODE.sampleCenter}u;
    atomicOr(&approximation[approximationOffset], 1u);
  }
}`
    : ''
}
modes[modesOffset + index] = mode;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-cell-rings`,
      operation,
      invocationCount: rowCount + 1,
      bindings: [
        {name: 'positions', view: geometry.boundaries, type: 'f32', access: 'read'},
        {name: 'counts', view: geometry.boundaryCounts, type: 'u32', access: 'read'},
        {name: 'settings', view: plan.parameters, type: 'f32', access: 'read'},
        {name: 'modes', view: rowModes, type: 'u32', access: aggregate ? 'read_write' : 'read'},
        {name: 'prepared', view: prepared, type: 'f32', access: 'read_write'},
        {name: 'liveCounts', view: counts, type: 'u32', access: 'read_write'},
        ...(aggregate
          ? [
              {
                name: 'cellArea',
                view: aggregate.cellArea,
                type: 'f32' as const,
                access: 'read_write' as const
              },
              {
                name: 'affineValid',
                view: affineValid,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(burn
          ? [
              {
                name: 'unresolvedCount',
                view: burn.unresolvedCount,
                type: 'atomic<u32>' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      declarations: `${getExchangePixelCoordinatesWGSL(plan.grid.pixelInterpretation)}
${getPrepareExchangeRingWGSL(boundaryStride, Boolean(aggregate), plan.grid.width, plan.grid.height)}`,
      body: /* wgsl */ `
liveCounts[liveCountsOffset + index] = 0u;
if (index == ${rowCount}u) { return; }
${aggregate ? 'cellArea[cellAreaOffset + index] = getNaN();' : ''}
if (modes[modesOffset + index] == ${EXCHANGE_CELL_ROW_MODE.polygon}u) {
  ${aggregate ? 'modes[modesOffset + index] = 0u;' : ''}
  liveCounts[liveCountsOffset + index] = prepareRing(index);
}
`
    }),
    ...new GPUScan({
      id: `${id}-internal-ring-scan`,
      input: counts,
      output: ringOffsets,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-pack-cell-rings`,
      operation,
      invocationCount: vertexCapacity,
      bindings: [
        {name: 'prepared', view: prepared, type: 'f32', access: 'read'},
        {name: 'rings', view: ringOffsets, type: 'u32', access: 'read'},
        {name: 'ringPositions', view: positions, type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let row = index / ${boundaryStride}u;
let corner = index % ${boundaryStride}u;
let start = rings[ringsOffset + row];
let end = rings[ringsOffset + row + 1u];
// Live writers are strictly below the terminal offset. The unused tail has disjoint writers.
if (corner < end - start) {
  let destination = ringPositionsOffset + 2u * (start + corner);
  ringPositions[destination] = prepared[preparedOffset + 2u * index];
  ringPositions[destination + 1u] = prepared[preparedOffset + 2u * index + 1u];
}
if (index >= rings[ringsOffset + ${rowCount}u]) {
  ringPositions[ringPositionsOffset + 2u * index] = 0.0;
  ringPositions[ringPositionsOffset + 2u * index + 1u] = 0.0;
}
`
    })
  ];
  return {
    nodes,
    positions,
    featureOffsets,
    polygonOffsets,
    ringOffsets,
    rowModes,
    affineValid,
    identityParameters,
    probability
  };
}
