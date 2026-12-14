// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUCostDistanceRepair} from './cost-distance-repair-parameters';
import {createContributorTransientView} from './raster-grid-utils';
import {
  createRasterTiledRelaxation,
  createRasterTiledRelaxationNodes,
  getRasterRelaxationTileWGSL,
  type RasterTiledRelaxationProps
} from './raster-relaxation';

/**
 * At 89.95° the cosine is about 8.73e-4. Even allowing 0.001° for float32 row interpolation and
 * conversion to radians, its magnitude exceeds WGSL's permitted absolute cos error of 2^-11.
 * The bounded row ratio, mix and conversion incur far less than 0.001° in their f32 operations.
 */
const MAXIMUM_REPAIR_LATITUDE = 89.95;

/** Builds the conservative invalidation pass and initializes the regular cost relaxation. @internal */
export function createCostDistanceRepairNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Omit<RasterTiledRelaxationProps, 'continuation'> & {
    repair: GPUCostDistanceRepair;
    costs: GraphDataView<'float32'>;
    tileStamps: GraphDataView<'uint32'>;
    settings: GraphDataView<'float32'>;
    sweepAfterIteration: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    operation,
    width,
    height,
    cellSizeMode,
    repair,
    costs,
    tileStamps,
    settings,
    sweepAfterIteration
  } = props;
  const cellCount = width * height;
  const invalidationProps = {...props, id: `${id}-invalidate`};
  const {relaxation, resetNodes} = createRasterTiledRelaxation(graph, invalidationProps, false);
  const invalidated = createContributorTransientView(
    graph,
    `${id}-invalidated`,
    'float32',
    cellCount
  );
  const previousBindings: WGSLKernelBinding[] = [
    {name: 'previousCosts', view: repair.previousCosts, type: 'u32', access: 'read'},
    {name: 'previousConverged', view: repair.previousConverged, type: 'u32', access: 'read'},
    {name: 'editBounds', view: repair.editBounds, type: 'u32', access: 'read'},
    {name: 'settings', view: settings, type: 'f32', access: 'read'}
  ];
  const checkGeography =
    cellSizeMode === 'geographic'
      ? /* wgsl */ `
  let northEdge = settings[settingsOffset + 2u];
  let southEdge = settings[settingsOffset + 3u];
  if (!isFiniteValue(northEdge) || !isFiniteValue(southEdge) ||
      max(abs(northEdge), abs(southEdge)) > ${MAXIMUM_REPAIR_LATITUDE}) { return false; }`
      : '';
  const declarations = /* wgsl */ `
${getRasterRelaxationTileWGSL(width)}
${IS_FINITE_VALUE_WGSL}
const REPAIR_GRID_SIZE = vec2<u32>(${width}u, ${height}u);
const INFINITY_BITS: u32 = 0x7f800000u;

fn getEditBounds() -> vec4<u32> {
  return vec4<u32>(editBounds[editBoundsOffset], editBounds[editBoundsOffset + 1u],
    editBounds[editBoundsOffset + 2u], editBounds[editBoundsOffset + 3u]);
}

fn canReuse(bounds: vec4<u32>) -> bool {
  if (previousConverged[previousConvergedOffset] != 1u || any(bounds.xy > REPAIR_GRID_SIZE)) {
    return false;
  }
  let columnSize = settings[settingsOffset];
  let rowSize = settings[settingsOffset + 1u];
  if (!isFiniteValue(columnSize) || !isFiniteValue(rowSize) ||
      !(columnSize > 0.0 && rowSize > 0.0)) { return false; }${checkGeography}
  // Subtract only after checking the origin, so invalid rectangles cannot wrap around.
  return all(bounds.zw <= REPAIR_GRID_SIZE - bounds.xy);
}

fn isEdited(cell: u32, bounds: vec4<u32>) -> bool {
  let position = vec2<u32>(cell % REPAIR_GRID_SIZE.x, cell / REPAIR_GRID_SIZE.x);
  return all(position >= bounds.xy) && all(position - bounds.xy < bounds.zw);
}`;
  return [
    ...resetNodes,
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-invalidate-seed`,
      operation,
      variant: 'invalidate-seed',
      bindings: [
        ...previousBindings,
        {name: 'invalidated', view: invalidated, type: 'u32', access: 'read_write'},
        {name: 'tileStamps', view: relaxation.tileStamps, type: 'atomic<u32>', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations,
      body: `let bounds = getEditBounds();
  var marker = INFINITY_BITS;
  if (canReuse(bounds) && isEdited(index, bounds)) {
    if (previousCosts[previousCostsOffset + index] < INFINITY_BITS) {
      marker = 0u;
      atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(index)], 1u);
    }
  }
  invalidated[invalidatedOffset + index] = marker;`
    }),
    ...createRasterTiledRelaxationNodes(graph, {
      ...invalidationProps,
      relaxation,
      sweepAfterIteration,
      values: invalidated,
      auxiliary: repair.previousCosts,
      settings,
      // Non-negative moves make every old shortest-path prefix nondecreasing, even when the
      // f32 sum rounds back to its input. Mark a superset of dependents without testing floating
      // edge equality or following a single published back-link across a plateau.
      declarations: /* wgsl */ `
fn getRelaxationCandidate(neighborValue: f32, neighborAuxiliary: f32, centerAuxiliary: f32,
                          centerRow: u32, direction: u32) -> f32 {
  let center = bitcast<u32>(centerAuxiliary);
  let neighbor = bitcast<u32>(neighborAuxiliary);
  return select(getInfinity(), neighborValue, center < 0x7f800000u && neighbor <= center);
}`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-initialize`,
      operation,
      variant: 'repair-initialize',
      bindings: [
        ...previousBindings,
        {name: 'invalidated', view: invalidated, type: 'u32', access: 'read'},
        {name: 'invalidationStatus', view: relaxation.state.status, type: 'u32', access: 'read'},
        {name: 'costs', view: costs, type: 'u32', access: 'read_write'},
        {name: 'tileStamps', view: tileStamps, type: 'atomic<u32>', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations,
      body: `let bounds = getEditBounds();
  var cost = INFINITY_BITS;
  // An incomplete invalidation may leave stale low labels, so fall back to ordinary seeding.
  if (canReuse(bounds) && invalidationStatus[invalidationStatusOffset + 3u] == 1u) {
    let edited = isEdited(index, bounds);
    let dirty = invalidated[invalidatedOffset + index] == 0u;
    if (edited || dirty) {
      atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(index)], 1u);
    } else {
      cost = previousCosts[previousCostsOffset + index];
    }
  }
  costs[costsOffset + index] = cost;`
    })
  ];
}
