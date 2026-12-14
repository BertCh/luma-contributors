// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  GPURasterFractionalCoverage,
  getGPURasterFractionalCoverageParameterValues
} from '../../raster-analysis/gpu-raster-fractional-coverage';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {FlowAreaGeometry} from './flow-cartogram-area-nodes';

// Bound dense fractional-coverage scratch and triangulation work. Larger problems use scan conversion.
export const MAXIMUM_FRACTIONAL_FLOW_CELLS = 16;
export const MAXIMUM_FRACTIONAL_FLOW_FEATURES = 8;
export const MAXIMUM_FRACTIONAL_FLOW_VERTICES = 128;

export function createFlowFractionalDensityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    width: number;
    height: number;
    geometry: FlowAreaGeometry;
    areas: GraphDataView<'float32'>;
    weights: GraphDataView<'float32'>;
    totals: GraphDataView<'float32'>;
    density: GraphDataView<'float32'>;
    rasterOverflow: GraphDataView<'uint32'>;
    unresolvedCount: GraphDataView<'uint32'>;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    geometry,
    areas,
    weights,
    totals,
    density,
    rasterOverflow,
    unresolvedCount
  } = props;
  const cellCount = width * height;
  const featureCount = weights.length;
  const capacity = featureCount * cellCount;
  const scratch = <Format extends 'uint32' | 'uint32x2' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-fractional-${name}`, format, length);
  const grid = {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'} as const;
  const parameterValues = getGPURasterFractionalCoverageParameterValues(grid);
  const placement = scratch('placement', 'float32', parameterValues.length);
  const zoneIds = scratch('features', 'uint32', capacity);
  const cellIds = scratch('cells', 'uint32', capacity);
  const fractions = scratch('fractions', 'float32', capacity);
  const zoneValidity = scratch('zone-validity', 'uint32', featureCount);
  const count = scratch('count', 'uint32', 1);
  const requiredCount = scratch('required-count', 'uint32', 1);
  const covered = scratch('dense-cells', 'float32', capacity);
  const supports = scratch('supports', 'uint32x2', featureCount);
  const unresolved = scratch('unresolved', 'uint32', featureCount);
  const bind = getWGSLKernelBinding;
  const raster = new GPURasterFractionalCoverage({
    id: `${id}-fractional-coverage`,
    grid,
    zones: geometry,
    parameters: placement,
    searchStructure: 'brute-force',
    output: {
      zoneIds,
      cellIds,
      fractions,
      zoneValidity,
      status: {count, requiredCount, overflow: rasterOverflow}
    }
  });
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-fractional-placement`,
      operation: 'GPUFlowCartogram',
      invocationCount: 1,
      bindings: [bind('placement', placement, 'read_write')],
      body: Array.from(
        parameterValues,
        (value, word) => `placement[placementOffset + ${word}u] = ${getWGSLFloatLiteral(value)};`
      ).join('\n')
    }),
    ...raster.getCommandNodes(graph),
    createFillNode(graph, {
      id: `${id}-fractional-clear`,
      operation: 'GPUFlowCartogram',
      view: covered,
      type: 'f32',
      value: '0.0'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fractional-scatter`,
      operation: 'GPUFlowCartogram',
      invocationCount: capacity,
      bindings: [
        bind('zoneIds', zoneIds),
        bind('cellIds', cellIds),
        bind('fractions', fractions),
        bind('count', count),
        bind('covered', covered, 'read_write')
      ],
      body: `if (index < count[countOffset]) {
  let feature = zoneIds[zoneIdsOffset + index];
  let cell = cellIds[cellIdsOffset + index];
  covered[coveredOffset + feature * ${cellCount}u + cell] = max(0.0, fractions[fractionsOffset + index]);
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fractional-mix`,
      operation: 'GPUFlowCartogram',
      invocationCount: cellCount,
      bindings: [
        bind('covered', covered),
        bind('areas', areas),
        bind('weights', weights),
        bind('totals', totals),
        bind('density', density, 'read_write')
      ],
      body: `var mixture = 1.0;
let totalArea = totals[totalsOffset + 2u];
let totalWeight = totals[totalsOffset + 1u];
if (totalArea > 0.0 && totalWeight > 0.0) {
  for (var feature = 0u; feature < ${MAXIMUM_FRACTIONAL_FLOW_FEATURES}u; feature++) {
    if (feature >= ${featureCount}u) { break; }
    let area = areas[areasOffset + feature];
    let weight = weights[weightsOffset + feature];
    let fraction = covered[coveredOffset + feature * ${cellCount}u + index];
    if (area > 0.0 && weight > 0.0 && fraction > 0.0) {
      mixture += fraction * ((weight / totalWeight) / (area / totalArea) - 1.0);
    }
  }
}
density[densityOffset + index] = mixture;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fractional-support`,
      operation: 'GPUFlowCartogram',
      invocationCount: featureCount,
      bindings: [bind('covered', covered), bind('supports', supports, 'read_write')],
      body: `var supportedCells = 0u;
var lastCell = 0u;
for (var cell = 0u; cell < ${MAXIMUM_FRACTIONAL_FLOW_CELLS}u; cell++) {
  if (cell >= ${cellCount}u) { break; }
  if (covered[coveredOffset + index * ${cellCount}u + cell] > 0.0) {
    supportedCells += 1u;
    lastCell = cell;
  }
}
supports[supportsOffset + 2u * index] = supportedCells;
supports[supportsOffset + 2u * index + 1u] = lastCell;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fractional-unresolved`,
      operation: 'GPUFlowCartogram',
      invocationCount: featureCount,
      bindings: [
        bind('supports', supports),
        bind('weights', weights),
        bind('zoneValidity', zoneValidity),
        bind('rasterOverflow', rasterOverflow),
        bind('unresolved', unresolved, 'read_write')
      ],
      body: `let cells = supports[supportsOffset + 2u * index];
let lastCell = supports[supportsOffset + 2u * index + 1u];
var missing = cells == 0u || zoneValidity[zoneValidityOffset + index] == 0u;
// Two features with the same sole sample have no independently resolvable raster signal.
if (cells == 1u) {
  for (var other = 0u; other < ${MAXIMUM_FRACTIONAL_FLOW_FEATURES}u; other++) {
    if (other >= ${featureCount}u) { break; }
    if (other != index && weights[weightsOffset + other] > 0.0 &&
        supports[supportsOffset + 2u * other] == 1u &&
        supports[supportsOffset + 2u * other + 1u] == lastCell) {
      missing = true;
    }
  }
}
unresolved[unresolvedOffset + index] = u32(rasterOverflow[rasterOverflowOffset] == 0u &&
  weights[weightsOffset + index] > 0.0 && missing);`
    }),
    ...new GPUReduction({
      id: `${id}-fractional-count-unresolved`,
      input: unresolved,
      output: unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
}
