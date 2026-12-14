// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createPointNeighborGridIndexNodes,
  POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL
} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getPackedPredictionAccessors} from '../../analysis-core/kernels/gpu-prediction-utils';
import {createNeighborSearchDerivedParameterNodes} from '../neighbor-search/neighbor-search-derived-parameters';
import {getNeighborSearchLatticeWGSL} from '../neighbor-search/neighbor-search-kernels';

/** Marks a query whose grid extent cannot certify the search. @internal */
export const INTERPOLATION_GRID_RESCAN_WGSL = 'const GRID_RESCAN: u32 = 0xfffffffeu;';

/** Check spans before readLattice subtracts the endpoints in grid preparation and walking. @internal */
export const INTERPOLATION_GRID_LATTICE_WGSL = /* wgsl */ `
fn isGridSpanRepresentable(minimum: f32, maximum: f32) -> bool {
  if (minimum >= 0.0 || maximum <= 0.0) { return true; }
  let largerMagnitude = max(-minimum, maximum);
  let smallerMagnitude = min(-minimum, maximum);
  return smallerMagnitude <= 3.4028234663852886e38 - largerMagnitude;
}
fn readKrigingGridLattice() -> Lattice {
  if (!isGridSpanRepresentable(readParameter(0u), readParameter(2u)) ||
      !isGridSpanRepresentable(readParameter(1u), readParameter(3u))) {
    var invalid: Lattice;
    return invalid;
  }
  return readLattice();
}`;

/** Farther over-fetched candidates must clear the retained distance by this relative margin. @internal */
export const INTERPOLATION_GRID_TIE_TOLERANCE = 1e-6;

/** Bounds nodes for the shared grid and bounds reduction, including their published primitive stages. @internal */
export const INTERPOLATION_GRID_COMMAND_NODE_ALLOWANCE = 2048;

/** Shared grid surfaces; sorted targets retain the original sample row. @internal */
export type InterpolationSampleIndex<Parameters> = {
  nodes: readonly GPUCommandNode<Parameters>[];
  sortedTargets: GraphDataView<'uint32'>;
  cellOffsets: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  gridSize: readonly [number, number];
};

/** Build a shared grid over GPU-filtered samples, with stable original row identities. @internal */
export function createInterpolationSampleIndex<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    positions: GraphDataView<'float32x2'>;
    sampleBindings: readonly WGSLKernelBinding[];
    sampleDeclarations: string;
    /** Kriging shares its candidate binding with a tail copy of the original positions. */
    candidatesWithPositions?: GraphDataView<'uint32'>;
  }
): InterpolationSampleIndex<Parameters> {
  const {id, operation, positions, sampleBindings, sampleDeclarations, candidatesWithPositions} =
    props;
  const sampleCount = positions.length;
  const parameters = createNeighborSearchDerivedParameterNodes(graph, {
    id: `${id}-parameters`,
    operation,
    positions,
    radius: Infinity
  });
  const gridPositions = createTransientView(
    graph,
    `${id}-unit-positions`,
    'float32x2',
    sampleCount
  );
  const latticeWGSL = getNeighborSearchLatticeWGSL('knn', parameters.gridSize);
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare`,
    operation,
    variant: 'sample-index-prepare',
    invocationCount: sampleCount,
    bindings: [
      {name: 'positions', view: positions, type: 'f32', access: 'read'},
      ...sampleBindings,
      {name: 'parameters', view: parameters.parameters, type: 'f32', access: 'read'},
      {name: 'gridPositions', view: gridPositions, type: 'f32', access: 'read_write'}
    ],
    // Index assignment and the walk share the same cell rule.
    declarations: `${getPackedPredictionAccessors({positions: 2})}\n${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${latticeWGSL}\n${INTERPOLATION_GRID_LATTICE_WGSL}\n${sampleDeclarations}\n${POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL}`,
    body: `let lattice = readKrigingGridLattice(); var unitPosition = vec2<f32>(getNaN());
if (lattice.valid && isUsableSample(index)) { unitPosition = getGridUnitPosition(lattice, read_positions(index).x, read_positions(index).y); }
gridPositions[gridPositionsOffset + index * 2u] = unitPosition.x;
gridPositions[gridPositionsOffset + index * 2u + 1u] = unitPosition.y;`
  });
  const index = createPointNeighborGridIndexNodes(graph, {
    id,
    positions: gridPositions,
    gridSize: parameters.gridSize,
    rowCount: sampleCount
  });
  const sortedTargets = createTransientView(
    graph,
    `${id}-sorted-targets`,
    'uint32',
    sampleCount * 3
  );
  const pack = createWGSLKernelNode(graph, {
    id: `${id}-pack-targets`,
    operation,
    variant: 'sample-index-pack-targets',
    invocationCount: sampleCount,
    bindings: [
      {name: 'positions', view: positions, type: 'u32', access: 'read'},
      {name: 'rows', view: index.sortedRows, type: 'u32', access: 'read'},
      {name: 'count', view: index.gridCount, type: 'u32', access: 'read'},
      {name: 'sortedTargets', view: sortedTargets, type: 'u32', access: 'read_write'},
      ...(candidatesWithPositions
        ? [
            {
              name: 'candidates',
              view: candidatesWithPositions,
              type: 'u32' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ],
    body: `if (index < count[countOffset]) {
  let row = rows[rowsOffset + index];
  sortedTargets[sortedTargetsOffset + index * 3u] = positions[positionsOffset + row * 2u];
  sortedTargets[sortedTargetsOffset + index * 3u + 1u] = positions[positionsOffset + row * 2u + 1u];
  sortedTargets[sortedTargetsOffset + index * 3u + 2u] = row;
}
${
  candidatesWithPositions
    ? `let positionsBase = arrayLength(&candidates) - ${sampleCount * 2}u;
candidates[positionsBase + index * 2u] = positions[positionsOffset + index * 2u];
candidates[positionsBase + index * 2u + 1u] = positions[positionsOffset + index * 2u + 1u];`
    : ''
}`
  });
  return {
    nodes: [...parameters.nodes, prepare, ...index.nodes, pack],
    sortedTargets,
    cellOffsets: index.cellOffsets,
    parameters: parameters.parameters,
    gridSize: parameters.gridSize
  };
}
