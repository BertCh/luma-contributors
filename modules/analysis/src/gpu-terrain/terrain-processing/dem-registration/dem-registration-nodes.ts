// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphComputeNode as GPUComputeCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {TERRAIN_FINITE_WGSL, terrainBinding} from '../terrain-processing-utils';
import {
  DEM_REGISTRATION_CELL_COORDINATES_WGSL,
  DEM_REGISTRATION_GRADIENT_WGSL,
  DEM_REGISTRATION_GRID_WGSL,
  DEM_REGISTRATION_INTERCEPT_WORD,
  DEM_REGISTRATION_MOMENT_COUNT,
  DEM_REGISTRATION_MOMENTS_WGSL,
  DEM_REGISTRATION_RESAMPLE_WGSL,
  DEM_REGISTRATION_SOLVE_WGSL,
  DEM_REGISTRATION_STATE_WGSL,
  DEM_REGISTRATION_STATE_WORD_COUNT,
  MEDIAN_MIDPOINT_WGSL,
  NUTH_KAAB_CONVERGENCE_WGSL
} from './dem-registration-kernels';
import {
  DEM_REGISTRATION_DEFAULT_ITERATIONS,
  DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS,
  DEM_REGISTRATION_HORIZONTAL_SPACING,
  DEM_REGISTRATION_NUTH_KAAB_TOLERANCE,
  type GPUTerrainDEMRegistrationOptions,
  type GPUTerrainDEMRegistrationStatus
} from './dem-registration-parameters';

const OPERATION = 'GPUTerrainDEMCoregistration';
const PRIMITIVE_WORKGROUP_SIZE = 256;
const CENTER_MOMENT_COUNT = 3;
const SEARCH_WIDTH = 2 * DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS + 1;
const SEARCH_COUNT = SEARCH_WIDTH ** 2;
// Conservative allowance for legacy masks, kernels, volume sums and the two auto sorts at the
// registration grid cap. The new stages use the exact documented packed primitive shapes below.
const LEGACY_COMMAND_NODE_ALLOWANCE = 1024;

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type DispatchShape = [invocationCount: number, workgroupSize?: number];
type Gate<Parameters> = ReturnType<typeof createWGSLDispatchGate<Parameters>>;
type Kernel<Parameters> = (props: Omit<WGSLKernelProps<Parameters>, 'operation'>) => void;

const MEDIAN_WGSL = /* wgsl */ `
override CELL_COUNT: u32;
${getBinarySearchWGSL('sortedKeys')}
${DECODE_ORDERED_KEY_WGSL}
${MEDIAN_MIDPOINT_WGSL}
fn getRankedMedian(count: u32) -> f32 {
  if (count == 0u) { return getNaN(); }
  let lower = decodeOrderedKey(sortedKeys[sortedKeysOffset + (count - 1u) / 2u]);
  let upper = decodeOrderedKey(sortedKeys[sortedKeysOffset + count / 2u]);
  return getMedianMidpoint(lower, upper);
}
`;

function getSortShapes(cellCount: number): DispatchShape[] {
  const levels = Math.ceil(Math.log2(cellCount));
  const padded = 2 ** levels;
  if (padded <= PRIMITIVE_WORKGROUP_SIZE) return [[padded, padded]];
  return [
    ...Array.from(
      {length: 1 + (levels * (levels + 1)) / 2},
      (): DispatchShape => [padded, PRIMITIVE_WORKGROUP_SIZE]
    ),
    [cellCount, PRIMITIVE_WORKGROUP_SIZE]
  ];
}

function getReductionShapes(cellCount: number): DispatchShape[] {
  const shapes: DispatchShape[] = [];
  do {
    shapes.push([cellCount, PRIMITIVE_WORKGROUP_SIZE]);
    cellCount = Math.ceil(cellCount / PRIMITIVE_WORKGROUP_SIZE);
  } while (cellCount > 1);
  // The scalar finalizer needs one workgroup. Use the gate's default workgroup size
  // to compute that indirect grid since the layout helper rejects a size of one.
  shapes.push([1]);
  return shapes;
}

export function getDEMRegistrationCommandNodeCount(
  cellCount: number,
  options: GPUTerrainDEMRegistrationOptions
): number {
  const sortPassCount = getSortShapes(cellCount).length;
  const reductionPassCount = getReductionShapes(cellCount).length * DEM_REGISTRATION_MOMENT_COUNT;
  // Initialize state and covariance flag, apply correction, inspect covariance rows,
  // publish transform and publish named status.
  const base = LEGACY_COMMAND_NODE_ALLOWANCE + 6;
  switch (options.model) {
    case 'horizontal':
      return base + 2 + SEARCH_COUNT * (4 + 2 * sortPassCount);
    case 'nuth-kaab':
      return (
        base +
        (options.maximumIterations ?? DEM_REGISTRATION_DEFAULT_ITERATIONS) *
          (4 + sortPassCount + reductionPassCount)
      );
    case 'tilt':
      return (
        base + 3 + reductionPassCount + CENTER_MOMENT_COUNT * getReductionShapes(cellCount).length
      );
  }
}

/** Four entries of the affine linear part, or the centered plane coefficient conversion. */
export function getDEMRegistrationAffine(
  grid: GPURasterMetadata,
  tilt: boolean
): readonly [number, number, number, number] {
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  if (!tilt) return [columnX, rowX, columnY, rowY];
  const determinant = columnX * rowY - rowX * columnY;
  return [rowY / determinant, -columnY / determinant, -rowX / determinant, columnX / determinant];
}

function isUngatedComputeNode<Parameters>(
  node: GPUCommandNode<Parameters>
): node is GPUComputeCommandNode<Parameters> {
  return node.type === 'compute' && !node.condition;
}

function appendPrimitive<Parameters>(
  nodes: GPUCommandNode<Parameters>[],
  primitive: readonly GPUComputeCommandNode<Parameters>[],
  gate: Gate<Parameters> | undefined,
  firstSlot: number
): void {
  if (!gate) {
    nodes.push(...primitive);
    return;
  }
  for (const [index, node] of primitive.entries()) {
    const {condition, extraResources} = gate.getGate(firstSlot + index);
    nodes.push({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
  }
}

function createRanker<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  nodes: GPUCommandNode<Parameters>[],
  gate?: Gate<Parameters>
) {
  const keys = createTransientView(graph, `${id}-keys`, 'uint32', cellCount);
  const rows = createTransientView(graph, `${id}-rows`, 'uint32', cellCount);
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', cellCount);
  const sortedRows = createTransientView(graph, `${id}-sorted-rows`, 'uint32', cellCount);
  const median = createTransientView(graph, `${id}-median`, 'float32', 1);
  const addSort = (name: string) => {
    const sort = new GPUSort({
      id: name,
      keys,
      values: rows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      algorithm: 'bitonic'
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      sort.length === getSortShapes(cellCount).length && sort.every(isUngatedComputeNode),
      'registration sort must match the packed bitonic dispatch schedule'
    );
    appendPrimitive(nodes, sort, gate, 2);
  };
  return {keys, rows, sortedKeys, median, addSort};
}

function createMoments<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  nodes: GPUCommandNode<Parameters>[],
  gate?: Gate<Parameters>,
  firstSlot = 0
) {
  const moments = createTransientView(
    graph,
    `${id}-moments`,
    'float32',
    cellCount * DEM_REGISTRATION_MOMENT_COUNT
  );
  const totals = createTransientView(
    graph,
    `${id}-totals`,
    'float32',
    DEM_REGISTRATION_MOMENT_COUNT
  );
  const addReductions = (name: string, destination = totals) => {
    for (let moment = 0; moment < destination.length; moment++) {
      const reduction = new GPUReduction({
        id: `${name}-${moment}`,
        input: graph.createDataView(moments.buffer, {
          format: 'float32',
          length: cellCount,
          byteOffset: moment * cellCount * 4
        }),
        output: graph.createDataView(destination.buffer, {
          format: 'float32',
          length: 1,
          byteOffset: moment * 4
        }),
        operation: 'sum'
      }).getCommandNodes(graph);
      validateRequirement(
        id,
        reduction.length === getReductionShapes(cellCount).length &&
          reduction.every(isUngatedComputeNode),
        'registration reduction must match the packed 256-row hierarchy and finalizer'
      );
      appendPrimitive(nodes, reduction, gate, firstSlot);
    }
  };
  return {moments, totals, addReductions};
}

type ModelInputs<Parameters> = {
  graph: GPUCommandGraph<Parameters>;
  id: string;
  nodes: GPUCommandNode<Parameters>[];
  addKernel: Kernel<Parameters>;
  grid: GPURasterMetadata;
  reference: FloatView;
  moving: FloatView;
  stableMask: WordView;
  state: WordView;
  readSetting: string;
};

function appendHorizontalNodes<Parameters>(inputs: ModelInputs<Parameters>): void {
  const {graph, id, nodes, addKernel, grid, reference, moving, stableMask, state, readSetting} =
    inputs;
  const cellCount = reference.length;
  const commonSupport = createTransientView(graph, `${id}-common-support`, 'uint32', cellCount);
  const residuals = createTransientView(graph, `${id}-residuals`, 'float32', cellCount);
  const ranks = createRanker(graph, id, cellCount, nodes);
  const searchShift = /* wgsl */ `
fn getSearchShift(candidate: u32) -> vec2<f32> {
  let offset = vec2<i32>(i32(candidate % ${SEARCH_WIDTH}u), i32(candidate / ${SEARCH_WIDTH}u)) -
    vec2<i32>(${DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS});
  return vec2<f32>(offset) * ${readSetting};
}
`;
  const declarations =
    TERRAIN_FINITE_WGSL +
    DEM_REGISTRATION_GRID_WGSL +
    DEM_REGISTRATION_STATE_WGSL +
    DEM_REGISTRATION_RESAMPLE_WGSL +
    searchShift;
  const gridConstants = {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height};
  addKernel({
    id: `${id}-common-support`,
    invocationCount: cellCount,
    constants: gridConstants,
    declarations,
    bindings: [
      terrainBinding('reference', reference),
      terrainBinding('moving', moving),
      terrainBinding('stable', stableMask),
      terrainBinding('state', state),
      terrainBinding('support', commonSupport, 'read_write')
    ],
    body: /* wgsl */ `
let base = reference[referenceOffset + index];
var usable = state[stateOffset + USABLE] != 0u && stable[stableOffset + index] != 0u && isFiniteValue(base);
if (usable) {
  for (var candidate = 0u; candidate < ${SEARCH_COUNT}u; candidate++) {
    if (!isFiniteValue(sampleMoving(index, getSearchShift(candidate)) - base)) {
      usable = false;
      break;
    }
  }
}
support[supportOffset + index] = u32(usable);
`
  });
  for (let candidate = 0; candidate < SEARCH_COUNT; candidate++) {
    const candidateId = `${id}-candidate-${candidate}`;
    addKernel({
      id: `${candidateId}-residual-rank`,
      invocationCount: cellCount,
      constants: {...gridConstants, CANDIDATE: candidate},
      declarations: declarations + GET_ORDERED_KEY_WGSL + 'override CANDIDATE: u32;',
      bindings: [
        terrainBinding('reference', reference),
        terrainBinding('moving', moving),
        terrainBinding('state', state),
        terrainBinding('support', commonSupport),
        terrainBinding('keys', ranks.keys, 'read_write'),
        terrainBinding('rows', ranks.rows, 'read_write'),
        terrainBinding('residuals', residuals, 'read_write')
      ],
      body: /* wgsl */ `
var residual = getNaN();
if (support[supportOffset + index] != 0u) {
  residual = sampleMoving(index, getSearchShift(CANDIDATE)) - reference[referenceOffset + index];
}
residuals[residualsOffset + index] = residual;
keys[keysOffset + index] = select(0xffffffffu, getOrderedKey(residual), isFiniteValue(residual));
rows[rowsOffset + index] = index;
`
    });
    ranks.addSort(`${candidateId}-residual-sort`);
    addMedianNode(addKernel, `${candidateId}-median`, cellCount, ranks.sortedKeys, ranks.median);
    addKernel({
      id: `${candidateId}-deviation-rank`,
      invocationCount: cellCount,
      declarations: TERRAIN_FINITE_WGSL + GET_ORDERED_KEY_WGSL,
      bindings: [
        terrainBinding('median', ranks.median),
        terrainBinding('residuals', residuals),
        terrainBinding('keys', ranks.keys, 'read_write'),
        terrainBinding('rows', ranks.rows, 'read_write')
      ],
      body: /* wgsl */ `
let residual = residuals[residualsOffset + index];
let deviation = abs(residual - median[medianOffset]);
let deviationKey = getOrderedKey(select(infinity(), deviation, isFiniteValue(deviation)));
keys[keysOffset + index] = select(0xffffffffu, deviationKey, isFiniteValue(residual));
rows[rowsOffset + index] = index;
`
    });
    ranks.addSort(`${candidateId}-deviation-sort`);
    addKernel({
      id: `${candidateId}-compare`,
      invocationCount: 1,
      constants: {CELL_COUNT: cellCount, CANDIDATE: candidate},
      declarations:
        TERRAIN_FINITE_WGSL +
        DEM_REGISTRATION_STATE_WGSL +
        MEDIAN_WGSL +
        searchShift +
        'override CANDIDATE: u32;',
      bindings: [
        terrainBinding('sortedKeys', ranks.sortedKeys),
        terrainBinding('state', state, 'read_write')
      ],
      body: /* wgsl */ `
let count = lowerBoundSortedKeys(0u, CELL_COUNT, 0xffffffffu);
if (count < 3u) { return; }
// NMAD's positive scale is constant for all candidates, so compare the raw MAD.
let score = getRankedMedian(count);
if (!isFiniteValue(score)) { return; }
let previous = getStateFloat(BEST_SCORE);
let shift = getSearchShift(CANDIDATE);
state[stateOffset + WORST_SCORE] = bitcast<u32>(max(getStateFloat(WORST_SCORE), score));
if (score < previous) {
  state[stateOffset + BEST_SCORE] = bitcast<u32>(score);
  state[stateOffset + COLUMN_SHIFT] = bitcast<u32>(shift.x);
  state[stateOffset + ROW_SHIFT] = bitcast<u32>(shift.y);
  state[stateOffset + CONVERGED] = 1u;
} else if (score == previous) {
  state[stateOffset + CONVERGED] = 0u;
}
`
    });
  }
  addKernel({
    id: `${id}-finish-search`,
    invocationCount: 1,
    declarations: TERRAIN_FINITE_WGSL + DEM_REGISTRATION_STATE_WGSL,
    bindings: [terrainBinding('state', state, 'read_write')],
    body: /* wgsl */ `
let distinct = state[stateOffset + CONVERGED] != 0u;
let usable = distinct && isFiniteValue(getStateFloat(BEST_SCORE)) &&
  getStateFloat(BEST_SCORE) < getStateFloat(WORST_SCORE);
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + CONVERGED] = u32(usable);
`
  });
}

function addMedianNode<Parameters>(
  addKernel: Kernel<Parameters>,
  id: string,
  cellCount: number,
  sortedKeys: WordView,
  median: FloatView,
  gate?: Gate<Parameters>
): void {
  addKernel({
    id,
    invocationCount: 1,
    constants: {CELL_COUNT: cellCount},
    declarations: TERRAIN_FINITE_WGSL + MEDIAN_WGSL,
    bindings: [
      terrainBinding('sortedKeys', sortedKeys),
      terrainBinding('median', median, 'read_write')
    ],
    body: 'median[medianOffset] = getRankedMedian(lowerBoundSortedKeys(0u, CELL_COUNT, 0xffffffffu));',
    ...gate?.getGate(1)
  });
}

function appendNuthKaabNodes<Parameters>(
  inputs: ModelInputs<Parameters>,
  maximumIterations: number,
  gate: Gate<Parameters>
): void {
  const {graph, id, nodes, addKernel, grid, reference, moving, stableMask, state, readSetting} =
    inputs;
  const cellCount = reference.length;
  const ranks = createRanker(graph, id, cellCount, nodes, gate);
  const {moments, totals, addReductions} = createMoments(
    graph,
    id,
    cellCount,
    nodes,
    gate,
    2 + getSortShapes(cellCount).length
  );
  const residuals = createTransientView(graph, `${id}-residuals`, 'float32', cellCount);
  const constants = {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height};
  const gradientDeclarations =
    TERRAIN_FINITE_WGSL + DEM_REGISTRATION_GRID_WGSL + DEM_REGISTRATION_GRADIENT_WGSL;
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const iterationId = `${id}-iteration-${iteration}`;
    addKernel({
      id: `${iterationId}-rank`,
      invocationCount: cellCount,
      constants,
      bindings: [
        terrainBinding('reference', reference),
        terrainBinding('moving', moving),
        terrainBinding('stable', stableMask),
        terrainBinding('state', state),
        terrainBinding('keys', ranks.keys, 'read_write'),
        terrainBinding('rows', ranks.rows, 'read_write'),
        terrainBinding('residuals', residuals, 'read_write')
      ],
      declarations:
        gradientDeclarations +
        DEM_REGISTRATION_STATE_WGSL +
        DEM_REGISTRATION_RESAMPLE_WGSL +
        GET_ORDERED_KEY_WGSL,
      body: /* wgsl */ `
var residual = getNaN();
if (stable[stableOffset + index] != 0u) {
  let slopeTangent = length(getReferenceGradient(index));
  if (isFiniteValue(slopeTangent) && slopeTangent > 1e-8) {
    residual = sampleMoving(index, getPullShift()) - reference[referenceOffset + index];
  }
}
residuals[residualsOffset + index] = residual;
keys[keysOffset + index] = select(0xffffffffu, getOrderedKey(residual), isFiniteValue(residual));
rows[rowsOffset + index] = index;
`,
      ...gate.getGate(0)
    });
    ranks.addSort(`${iterationId}-sort`);
    addMedianNode(
      addKernel,
      `${iterationId}-median`,
      cellCount,
      ranks.sortedKeys,
      ranks.median,
      gate
    );
    addKernel({
      id: `${iterationId}-moments`,
      invocationCount: cellCount,
      constants: {...constants, CELL_COUNT: cellCount},
      bindings: [
        terrainBinding('reference', reference),
        terrainBinding('median', ranks.median),
        terrainBinding('residuals', residuals),
        terrainBinding('moments', moments, 'read_write')
      ],
      declarations: gradientDeclarations + DEM_REGISTRATION_MOMENTS_WGSL,
      body: /* wgsl */ `
let residual = residuals[residualsOffset + index];
if (!isFiniteValue(residual)) {
  storeMoments(index, vec2<f32>(0.0), getNaN());
  return;
}
let gradient = getReferenceGradient(index);
let slopeTangent = length(gradient);
// The two component directions are the pixel-coordinate cosine/sine basis,
// up to orientation. The coefficient of a unit gradient measures pull-offset error.
storeMoments(index, gradient / slopeTangent, (residual - median[medianOffset]) / slopeTangent);
`,
      ...gate.getGate(0)
    });
    addReductions(`${iterationId}-reduce`);
    addKernel({
      id: `${iterationId}-update`,
      invocationCount: 1,
      constants,
      bindings: [
        terrainBinding('totals', totals),
        terrainBinding('median', ranks.median),
        terrainBinding('state', state, 'read_write'),
        gate.binding
      ],
      declarations:
        TERRAIN_FINITE_WGSL +
        DEM_REGISTRATION_STATE_WGSL +
        DEM_REGISTRATION_GRID_WGSL +
        DEM_REGISTRATION_SOLVE_WGSL +
        NUTH_KAAB_CONVERGENCE_WGSL,
      body: /* wgsl */ `
if (state[stateOffset + USABLE] == 0u || state[stateOffset + CONVERGED] != 0u) { return; }
state[stateOffset + ITERATIONS] += 1u;
let fit = solveFit();
let correction = -fit.yz;
let shift = getPullShift() + correction;
if (!isFiniteValue(fit.x) || !isFiniteValue(shift.x) || !isFiniteValue(shift.y) ||
    any(abs(shift) >= vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT)))) {
  state[stateOffset + USABLE] = 0u;
  ${gate.disarmWGSL}
  return;
}
state[stateOffset + COLUMN_SHIFT] = bitcast<u32>(shift.x);
state[stateOffset + ROW_SHIFT] = bitcast<u32>(shift.y);
state[stateOffset + INTERCEPT] = bitcast<u32>(median[medianOffset]);
if (hasNuthKaabConverged(state[stateOffset + ITERATIONS], length(correction), ${readSetting})) {
  state[stateOffset + CONVERGED] = 1u;
  ${gate.disarmWGSL}
}
`
    });
  }
}

function appendTiltNodes<Parameters>(inputs: ModelInputs<Parameters>): void {
  const {graph, id, nodes, addKernel, grid, reference, moving, stableMask, state} = inputs;
  const cellCount = reference.length;
  const {moments, totals, addReductions} = createMoments(graph, id, cellCount, nodes);
  const centerTotals = createTransientView(
    graph,
    `${id}-center-totals`,
    'float32',
    CENTER_MOMENT_COUNT
  );
  const constants = {GRID_WIDTH: grid.width, CELL_COUNT: cellCount};
  const declarations =
    TERRAIN_FINITE_WGSL +
    DEM_REGISTRATION_CELL_COORDINATES_WGSL +
    /* wgsl */ `
fn getStableResidual(cell: u32) -> f32 {
  if (stable[stableOffset + cell] == 0u) { return getNaN(); }
  return moving[movingOffset + cell] - reference[referenceOffset + cell];
}
`;
  const centerDeclarations = /* wgsl */ `
fn getStableCenter() -> vec2<f32> {
  let count = max(centerTotals[centerTotalsOffset], 1.0);
  return vec2<f32>(centerTotals[centerTotalsOffset + 1u], centerTotals[centerTotalsOffset + 2u]) / count;
}
`;
  const bindings = [
    terrainBinding('reference', reference),
    terrainBinding('moving', moving),
    terrainBinding('stable', stableMask),
    terrainBinding('moments', moments, 'read_write')
  ];
  addKernel({
    id: `${id}-center-moments`,
    invocationCount: cellCount,
    constants,
    bindings,
    declarations: declarations + 'override CELL_COUNT: u32;',
    body: /* wgsl */ `
let valid = isFiniteValue(getStableResidual(index));
let coordinates = vec2<f32>(getCellCoordinates(index));
moments[momentsOffset + index] = f32(valid);
moments[momentsOffset + CELL_COUNT + index] = select(0.0, coordinates.x, valid);
moments[momentsOffset + 2u * CELL_COUNT + index] = select(0.0, coordinates.y, valid);
`
  });
  addReductions(`${id}-reduce-center`, centerTotals);
  addKernel({
    id: `${id}-moments`,
    invocationCount: cellCount,
    constants,
    bindings: [...bindings, terrainBinding('centerTotals', centerTotals)],
    declarations: declarations + centerDeclarations + DEM_REGISTRATION_MOMENTS_WGSL,
    body: /* wgsl */ `
let coordinates = vec2<f32>(getCellCoordinates(index)) - getStableCenter();
storeMoments(index, coordinates, getStableResidual(index));
`
  });
  addReductions(`${id}-reduce`);
  addKernel({
    id: `${id}-solve-plane`,
    invocationCount: 1,
    constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height},
    bindings: [
      terrainBinding('totals', totals),
      terrainBinding('centerTotals', centerTotals),
      terrainBinding('state', state, 'read_write')
    ],
    declarations:
      TERRAIN_FINITE_WGSL +
      DEM_REGISTRATION_STATE_WGSL +
      DEM_REGISTRATION_GRID_WGSL +
      DEM_REGISTRATION_SOLVE_WGSL +
      centerDeclarations,
    body: /* wgsl */ `
let plane = solveFit();
let slopes = mapAffine(plane.yz);
let intercept = plane.x + dot(getRasterCenter() - getStableCenter(), plane.yz);
let usable = isFiniteValue(intercept) && isFiniteValue(slopes.x) && isFiniteValue(slopes.y);
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + CONVERGED] = u32(usable);
state[stateOffset + INTERCEPT] = bitcast<u32>(intercept);
state[stateOffset + COLUMN_TILT] = bitcast<u32>(plane.y);
state[stateOffset + ROW_TILT] = bitcast<u32>(plane.z);
`
  });
}

export function appendDEMRegistration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  grid: GPURasterMetadata,
  options: GPUTerrainDEMRegistrationOptions,
  reference: FloatView,
  moving: FloatView,
  stableMask: WordView
) {
  const cellCount = reference.length;
  const addKernel: Kernel<Parameters> = kernel => {
    nodes.push(createWGSLKernelNode(graph, {...kernel, operation: OPERATION}));
  };
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    DEM_REGISTRATION_STATE_WORD_COUNT
  );
  const residuals = createTransientView(graph, `${id}-aligned-residuals`, 'float32', cellCount);
  const tilt = options.model === 'tilt';
  const horizontal = options.model === 'horizontal';
  const limits = horizontal
    ? DEM_REGISTRATION_HORIZONTAL_SPACING
    : DEM_REGISTRATION_NUTH_KAAB_TOLERANCE;
  const maximumIterations =
    options.model === 'nuth-kaab'
      ? (options.maximumIterations ?? DEM_REGISTRATION_DEFAULT_ITERATIONS)
      : 0;
  const gate =
    maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-dispatch`,
          operation: OPERATION,
          shapes: [[cellCount], [1], ...getSortShapes(cellCount), ...getReductionShapes(cellCount)]
        })
      : undefined;
  const [firstFirst, firstSecond, secondFirst, secondSecond] = getDEMRegistrationAffine(grid, tilt);
  addKernel({
    id: `${id}-initialize`,
    invocationCount: 1,
    constants: {
      MAP_FIRST_FIRST: Math.fround(firstFirst),
      MAP_FIRST_SECOND: Math.fround(firstSecond),
      MAP_SECOND_FIRST: Math.fround(secondFirst),
      MAP_SECOND_SECOND: Math.fround(secondSecond)
    },
    bindings: [
      terrainBinding('state', state, 'read_write'),
      ...(options.parameters ? [terrainBinding('parameters', options.parameters)] : []),
      ...(gate ? [gate.binding] : [])
    ],
    declarations:
      TERRAIN_FINITE_WGSL +
      DEM_REGISTRATION_STATE_WGSL +
      /* wgsl */ `
override MAP_FIRST_FIRST: f32;
override MAP_FIRST_SECOND: f32;
override MAP_SECOND_FIRST: f32;
override MAP_SECOND_SECOND: f32;
`,
    body: /* wgsl */ `
let setting = ${options.parameters ? 'parameters[parametersOffset]' : getWGSLFloatLiteral(limits.defaultValue)};
let usable = ${
      tilt
        ? 'true'
        : `isFiniteValue(setting) && setting >= ${getWGSLFloatLiteral(limits.minimum)} &&
      setting <= ${getWGSLFloatLiteral(limits.maximum)}`
    };
state[stateOffset + COLUMN_SHIFT] = 0u;
state[stateOffset + ROW_SHIFT] = 0u;
state[stateOffset + INTERCEPT] = 0u;
state[stateOffset + COLUMN_TILT] = 0u;
state[stateOffset + ROW_TILT] = 0u;
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + ITERATIONS] = 0u;
state[stateOffset + CONVERGED] = 0u;
state[stateOffset + BEST_SCORE] = bitcast<u32>(infinity());
state[stateOffset + WORST_SCORE] = bitcast<u32>(-infinity());
state[stateOffset + SETTING] = bitcast<u32>(setting);
state[stateOffset + MAP_00] = bitcast<u32>(MAP_FIRST_FIRST);
state[stateOffset + MAP_01] = bitcast<u32>(MAP_FIRST_SECOND);
state[stateOffset + MAP_10] = bitcast<u32>(MAP_SECOND_FIRST);
state[stateOffset + MAP_11] = bitcast<u32>(MAP_SECOND_SECOND);
${gate ? `if (usable) { ${gate.armWGSL} } else { ${gate.disarmWGSL} }` : ''}
`
  });
  const modelInputs = {
    graph,
    id,
    nodes,
    addKernel,
    grid,
    reference,
    moving,
    stableMask,
    state,
    readSetting: 'getStateFloat(SETTING)'
  };
  if (horizontal) appendHorizontalNodes(modelInputs);
  if (gate) appendNuthKaabNodes(modelInputs, maximumIterations, gate);
  if (tilt) appendTiltNodes(modelInputs);

  addKernel({
    id: `${id}-apply-model`,
    invocationCount: cellCount,
    constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height},
    bindings: [
      terrainBinding('state', state),
      terrainBinding('reference', reference),
      terrainBinding('moving', moving),
      terrainBinding('residuals', residuals, 'read_write')
    ],
    declarations:
      TERRAIN_FINITE_WGSL +
      DEM_REGISTRATION_GRID_WGSL +
      DEM_REGISTRATION_STATE_WGSL +
      (tilt ? '' : DEM_REGISTRATION_RESAMPLE_WGSL),
    body: /* wgsl */ `
var residual = getNaN();
if (state[stateOffset + USABLE] != 0u) {
  ${
    tilt
      ? `
  let coordinates = vec2<f32>(getCellCoordinates(index)) - getRasterCenter();
  let plane = getStateFloat(INTERCEPT) + dot(coordinates,
    vec2<f32>(getStateFloat(COLUMN_TILT), getStateFloat(ROW_TILT)));
  residual = (moving[movingOffset + index] - reference[referenceOffset + index]) - plane;`
      : 'residual = sampleMoving(index, getPullShift()) - reference[referenceOffset + index];'
  }
}
residuals[residualsOffset + index] = residual;
`
  });
  const iterationMedian =
    maximumIterations > 0
      ? graph.createDataView(state.buffer, {
          format: 'float32',
          length: 1,
          byteOffset: state.byteOffset + 4 * DEM_REGISTRATION_INTERCEPT_WORD
        })
      : undefined;
  return {residuals, state, iterationMedian};
}

export function appendDEMRegistrationOutput<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  options: GPUTerrainDEMRegistrationOptions,
  state: WordView,
  fit: FloatView,
  volume: FloatView,
  validCount: WordView,
  transform: FloatView,
  status: GPUTerrainDEMRegistrationStatus | undefined,
  usesIterationMedian: boolean,
  usesMeanArea: boolean
): void {
  const tilt = options.model === 'tilt';
  const horizontal = options.model === 'horizontal';
  const disposition = createTransientView(graph, `${id}-disposition`, 'uint32', 2);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-transform`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: TERRAIN_FINITE_WGSL + DEM_REGISTRATION_STATE_WGSL,
      bindings: [
        terrainBinding('state', state),
        terrainBinding('fit', fit),
        terrainBinding('volume', volume),
        terrainBinding('validCount', validCount),
        terrainBinding('transform', transform, 'read_write'),
        terrainBinding('disposition', disposition, 'read_write')
      ],
      body: /* wgsl */ `
let hasDifferences = state[stateOffset + USABLE] != 0u && validCount[validCountOffset] > 0u;
let horizontal = ${tilt ? 'vec2<f32>(0.0)' : '-mapAffine(getPullShift())'};
let vertical = ${tilt || usesIterationMedian ? '-getStateFloat(INTERCEPT)' : '-fit[fitOffset]'};
let slopes = ${tilt ? '-mapAffine(vec2<f32>(getStateFloat(COLUMN_TILT), getStateFloat(ROW_TILT)))' : 'vec2<f32>(0.0)'};
let usable = hasDifferences && isFiniteValue(horizontal.x) && isFiniteValue(horizontal.y) && isFiniteValue(vertical);
let complete = usable && isFiniteValue(volume[volumeOffset]) && isFiniteValue(volume[volumeOffset + 1u]) &&
  isFiniteValue(volume[volumeOffset + 2u]) && state[stateOffset + CONVERGED] != 0u;
disposition[dispositionOffset] = u32(usable);
disposition[dispositionOffset + 1u] = u32(complete);
transform[transformOffset] = select(getNaN(), horizontal.x, usable);
transform[transformOffset + 1u] = select(getNaN(), horizontal.y, usable);
transform[transformOffset + 2u] = select(getNaN(), vertical, usable);
transform[transformOffset + 3u] = select(getNaN(), slopes.x, usable);
transform[transformOffset + 4u] = select(getNaN(), slopes.y, usable);
`
    })
  );
  const expressions = {
    validity: 'disposition[dispositionOffset]',
    converged: 'u32(usable && finished)',
    iterationCount: 'state[stateOffset + ITERATIONS]',
    iterationLimitReached: `u32(usable && !finished && ${options.model === 'nuth-kaab'})`,
    complete: 'disposition[dispositionOffset + 1u]',
    approximation: `u32(usable && ${horizontal || usesMeanArea})`
  };
  const ports = Object.entries(expressions).flatMap(([name, expression]) => {
    const view = status?.[name as keyof typeof expressions];
    return view ? [{name, view, expression}] : [];
  });
  if (ports.length === 0) return;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: DEM_REGISTRATION_STATE_WGSL,
      bindings: [
        terrainBinding('state', state),
        terrainBinding('disposition', disposition),
        ...ports.map(({name, view}) => terrainBinding(name, view, 'read_write'))
      ],
      body: /* wgsl */ `
let usable = disposition[dispositionOffset] != 0u;
let finished = state[stateOffset + CONVERGED] != 0u;
${ports.map(({name, expression}) => `${name}[${name}Offset] = ${expression};`).join('\n')}
`
    })
  );
}

export function preflightDEMRegistration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  count: number,
  model: GPUTerrainDEMRegistrationOptions['model']
): void {
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    model === 'horizontal' ? 'registration sort plane' : 'registration moment planes',
    count * (model === 'horizontal' ? 1 : DEM_REGISTRATION_MOMENT_COUNT) * 4,
    'reduce grid size'
  );
}
