// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  isRecordingWGSLKernelNodes
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {Device} from '@luma.gl/core/api';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  getStorageBindingElementLimit,
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createSegmentSumNode,
  getSortKeyBits
} from '../../analysis-core/kernels/sorted-segment-sums';
import type {GPUPolygonStudyWindowViews} from '../../analysis-core/contracts/study-window';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {EXACT_GEOMETRY_WGSL} from '../../analysis-core/kernels/exact-geometry-wgsl';
import {
  getStudyWindowBinding,
  getStudyWindowWGSL,
  getStudyWindowWGSLOptions
} from '../../analysis-core/kernels/study-window-wgsl';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';

/**
 * Number of leading float32 parameter slots shared by every pair-statistics contributor:
 * `[minX, minY, maxX, maxY, maximumDistance]`. Contributor-specific slots follow.
 *
 * @internal
 */
export const PAIR_STATISTICS_SHARED_PARAMETER_LENGTH = 5;

/**
 * Number of float32 moments appended after the centered values in the `statistics` view of
 * {@link getPairStatisticsInputNodes}: `[n, mean, sumOfSquares, minimum, maximum,
 * maximumAbsoluteCentered]`.
 *
 * @internal
 */
export const PAIR_STATISTICS_MOMENT_LENGTH = 6;

/**
 * Largest `positions` row count of every pair-statistics contributor ({@link GPUVariogram},
 * {@link GPUSpatialCorrelogram}, {@link GPURipley}, {@link GPURipleyEnvelope},
 * {@link GPUPointPatternIndices}, {@link GPURipleyDistanceFunctions}) on `device`: the cell-sorted
 * points table holds 12 bytes per row (x, y and row index) in one storage binding, so 11184810 on a
 * default device (128 MiB bindings). Row counts are also compared as f32, which stays exact below
 * `2^24`, so the result never exceeds `2^24 - 1`.
 */
export function getGPUPairStatisticsMaximumRowCount(device: Device): number {
  return Math.min(getStorageBindingElementLimit(device, 12), 2 ** 24 - 1);
}

/** Throws when `rows` exceeds {@link getGPUPairStatisticsMaximumRowCount}. @internal */
export function validatePairStatisticsRowCount(id: string, device: Device, rows: number): void {
  validateCapacity(id, 'positions length', rows, 1, getGPUPairStatisticsMaximumRowCount(device));
}

/** Rows reduced by one workgroup in the first level of the deterministic global sums. */
const BLOCK_ROWS = 4096;

/** Inputs of {@link getPairStatisticsInputNodes}. @internal */
export type PairStatisticsInputProps = {
  id: string;
  operation: string;
  positions: GraphDataView<'float32x2'>;
  /** Per-frame parameters starting with the shared slots. */
  parameters: GraphDataView<'float32'>;
  /** Maximum `[columns, rows]` of the cell lattice. */
  gridSize: readonly [number, number];
  /** Legacy variograms keep finite inputs when the radius square or bounds extent overflows. */
  legacyLattice?: boolean;
  /** A nearest-neighbor index cell-size hint is not a finite squared pair-search radius. */
  cellSizeHintOnly?: boolean;
  /** Keep the point-pattern rectangle shaders byte-identical. */
  legacyIndex?: boolean;
  /** Optional values: rows with a non-finite value are excluded and moments are computed. */
  values?: GraphDataView<'float32'>;
  /** Private moments for a contributor with a public statistics port. */
  statisticsScratch?: {ownerId: string; recordedGraphId?: string};
  /** Optional row selection: nonzero includes the row. */
  mask?: GraphDataView<'uint32'>;
  /** Polygon inclusion filter; parameters must come from getPairStatisticsWindowParameterNodes. */
  studyWindow?: GPUPolygonStudyWindowViews;
};

/** Views produced by {@link getPairStatisticsInputNodes}. @internal */
export type PairStatisticsInputs<Parameters> = {
  nodes: GPUCommandNode<Parameters>[];
  /** Included row indices grouped by cell (ascending row order within a cell), excluded rows last. */
  sortedRows: GraphDataView<'uint32'>;
  /** `cellCount + 1` exclusive offsets; `cellOffsets[cellCount]` is the included row count `n`. */
  cellOffsets: GraphDataView<'uint32'>;
  /** Per-row cell key, `cellCount` for excluded rows. */
  cellKeys: GraphDataView<'uint32'>;
  /**
   * Only with `values`: `rows + PAIR_STATISTICS_MOMENT_LENGTH` floats, the centered values
   * `x - mean` (quiet NaN for excluded rows) followed by `[n, mean, sumOfSquares, minimum,
   * maximum, maximumAbsoluteCentered]`.
   */
  statistics?: GraphDataView<'float32'>;
};

/**
 * Validates positions, parameters, grid size, optional values and mask, and returns the row count.
 *
 * @internal
 */
export function validatePairStatisticsInputs(
  id: string,
  props: {
    positions: GraphDataView<'float32x2'>;
    parameters: GraphDataView<'float32'>;
    parameterLength: number;
    gridSize: readonly [number, number];
    values?: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
  }
): number {
  validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
  validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
  const rows = props.positions.length;
  // The device-dependent maximum is checked at declaration by validatePairStatisticsRowCount.
  validateCapacity(id, 'positions length', rows, 1, 2 ** 24 - 1);
  validateRequirement(
    id,
    props.parameters.length >= props.parameterLength,
    `parameters length ${props.parameters.length} must hold at least ${props.parameterLength} float32 values`
  );
  const [columns, gridRows] = props.gridSize;
  validateRequirement(
    id,
    Number.isInteger(columns) &&
      Number.isInteger(gridRows) &&
      columns >= 1 &&
      gridRows >= 1 &&
      columns * gridRows < 2 ** 24,
    'gridSize must be two positive integers with columns * rows < 2^24 (16777216)'
  );
  if (props.values) {
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    validateRequirement(
      id,
      props.values.length === rows,
      `values length ${props.values.length} must equal positions length (${rows})`
    );
  }
  if (props.mask) {
    validateAnalysisIndexView(props.mask, `${id} mask`);
    validateRequirement(
      id,
      props.mask.length === rows,
      `mask length ${props.mask.length} must equal positions length (${rows})`
    );
  }
  return rows;
}

/**
 * Parameter-free WGSL helpers: finiteness test (`isFiniteValue`), runtime quiet NaN
 * (`getQuietNaN(seed)`), both from `analysis-core`, and order-preserving `u32` keys of f32 values
 * for deterministic integer `atomicMin`/`atomicMax`. Kernels that include it must not include
 * `IS_FINITE_VALUE_WGSL` or `GET_QUIET_NAN_SEEDED_WGSL` again.
 *
 * @internal
 */
export const PAIR_STATISTICS_FLOAT_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
// A runtime operand keeps the quiet-NaN bit pattern out of constant evaluation.
${GET_QUIET_NAN_SEEDED_WGSL}

fn getOrderedFloatKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn getOrderedFloatValue(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}
`;

/**
 * WGSL shared by every pair-statistics kernel that reads the parameters: the lattice derivation,
 * validity tests and cell lookup. Kernels that include it must bind `parameters` as `array<f32>`.
 *
 * Each encoding derives the active lattice from the per-frame bounds and maximum distance so every
 * cell is at least `maximumDistance` wide (with a 2^-10 relative margin against rounding). The 3x3
 * cell neighborhood of a point then holds every point within `maximumDistance`, so the distance
 * can change every frame without rebuilding the graph. When `maximumDistance` exceeds the extent,
 * the lattice collapses to one cell and the pair loop becomes a plain all-pairs loop.
 * `legacyLattice` also uses one cell when finite bounds overflow on subtraction, or a finite
 * radius overflows on squaring. Such callers must retain a finite pair-distance filter.
 *
 * @internal
 */
export function getPairStatisticsSharedWGSL(
  gridSize: readonly [number, number],
  legacyLattice: boolean = false,
  cellSizeHintOnly: boolean = false
): string {
  // The default WGSL text, including whitespace and assignment order, is pinned by the legacy
  // point-pattern kernel hashes. Keep route-specific changes inside the opt-in fragments.
  return /* wgsl */ `
const COLUMNS: u32 = ${gridSize[0]}u;
const ROWS: u32 = ${gridSize[1]}u;
const CELL_COUNT: u32 = ${gridSize[0] * gridSize[1]}u;
const CELL_MARGIN: f32 = 1.0009765625;

struct Lattice {
  valid: bool,
  minimumX: f32,
  minimumY: f32,
  maximumX: f32,
  maximumY: f32,
  cellWidth: f32,
  cellHeight: f32,
  columns: u32,
  rows: u32,
  maximumDistance: f32,
  radiusSquared: f32
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn readLattice() -> Lattice {
  var lattice: Lattice;
  lattice.cellWidth = 1.0;
  lattice.cellHeight = 1.0;
  lattice.columns = 1u;
  lattice.rows = 1u;
  lattice.radiusSquared = 0.0;
  let minimumX = readParameter(0u);
  let minimumY = readParameter(1u);
  let maximumX = readParameter(2u);
  let maximumY = readParameter(3u);
  let radius = readParameter(4u);
  let width = maximumX - minimumX;
  let height = maximumY - minimumY;
  let radiusSquared = ${cellSizeHintOnly ? '0.0' : 'radius * radius'};
  let cellRadius = ${cellSizeHintOnly ? 'radius' : 'radius * CELL_MARGIN'};
  lattice.valid =
    isFiniteValue(minimumX) && isFiniteValue(minimumY) && isFiniteValue(maximumX) &&
    ${
      legacyLattice
        ? 'isFiniteValue(maximumY) && isFiniteValue(radius) &&'
        : `isFiniteValue(maximumY) && isFiniteValue(radius) && isFiniteValue(width) &&
    isFiniteValue(height) && isFiniteValue(radiusSquared) && isFiniteValue(cellRadius) &&`
    }
    radius > 0.0 && width >= 0.0 && height >= 0.0;
  if (!lattice.valid) {
    return lattice;
  }
  lattice.minimumX = minimumX;
  lattice.minimumY = minimumY;
  lattice.maximumX = maximumX;
  lattice.maximumY = maximumY;${
    legacyLattice
      ? `
  lattice.maximumDistance = radius;
  lattice.radiusSquared = radiusSquared;
  // Keep all candidates when a finite-input lattice cannot represent its extent or radius.
  // Single-cell lookups below avoid subtracting the overflowing bounds again.
  if (!isFiniteValue(width) || !isFiniteValue(height) || !isFiniteValue(radiusSquared)) {
    return lattice;
  }`
      : ''
  }
  lattice.cellWidth = max(width / f32(COLUMNS), cellRadius);
  lattice.cellHeight = max(height / f32(ROWS), cellRadius);
  lattice.columns = min(COLUMNS - 1u, u32(floor(width / lattice.cellWidth))) + 1u;
  lattice.rows = min(ROWS - 1u, u32(floor(height / lattice.cellHeight))) + 1u;
${
  legacyLattice
    ? ''
    : `  lattice.maximumDistance = radius;
  lattice.radiusSquared = radiusSquared;
`
}  return lattice;
}

fn isPointValid(lattice: Lattice, x: f32, y: f32) -> bool {
  return lattice.valid && isFiniteValue(x) && isFiniteValue(y) &&
    x >= lattice.minimumX && x <= lattice.maximumX &&
    y >= lattice.minimumY && y <= lattice.maximumY;
}

fn getCellColumn(lattice: Lattice, x: f32) -> u32 {
${legacyLattice ? '  if (lattice.columns == 1u) { return 0u; }\n' : ''}  return min(u32(floor((x - lattice.minimumX) / lattice.cellWidth)), lattice.columns - 1u);
}

fn getCellRow(lattice: Lattice, y: f32) -> u32 {
${legacyLattice ? '  if (lattice.rows == 1u) { return 0u; }\n' : ''}  return min(u32(floor((y - lattice.minimumY) / lattice.cellHeight)), lattice.rows - 1u);
}

${PAIR_STATISTICS_FLOAT_WGSL}
`;
}

/**
 * Copies every per-frame parameter slot bit for bit (including uint32 seeds stored as float bits),
 * replacing slots 0-3 with the prepared polygon bbox.
 * Unusable windows write NaN bounds so the unchanged lattice excludes every row. Consumers must
 * validate the window views against the graph, prepend these nodes, and bind the returned parameters
 * to every downstream kernel (including getPairStatisticsInputNodes). The caller's view is untouched.
 *
 * @internal
 */
export function getPairStatisticsWindowParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    parameters: GraphDataView<'float32'>;
    parameterLength: number;
    window: GPUPolygonStudyWindowViews;
  }
): {nodes: GPUCommandNode<Parameters>[]; parameters: GraphDataView<'float32'>} {
  const parameters = createTransientView(
    graph,
    `${props.id}-window-parameters`,
    'float32',
    props.parameterLength
  );
  return {
    parameters,
    nodes: [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${props.id}-window-parameters`,
        operation: props.operation,
        variant: 'window-parameters',
        bindings: [
          {name: 'sourceParameters', view: props.parameters, type: 'u32', access: 'read'},
          getStudyWindowBinding(props.window),
          {name: 'parameters', view: parameters, type: 'u32', access: 'read_write'}
        ],
        invocationCount: props.parameterLength,
        declarations: `${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${getStudyWindowWGSL(getStudyWindowWGSLOptions(props.window))}`,
        body: `var value = sourceParameters[sourceParametersOffset + index];
  if (index < 4u) {
    value = select(0x7fc00000u, bitcast<u32>(studyWindowSummaryValue(index)), isStudyWindowUsable());
  }
  parameters[parametersOffset + index] = value;`
      })
    ]
  };
}

/**
 * Builds the shared front end of the pair-statistics contributors: per-row validity and cell keys, the
 * cell index (counts, exclusive offsets and a stable sort of rows by cell) and, with `values`, the
 * global value moments.
 *
 * A row is included when its mask is nonzero (if any), its value is finite (if any) and its
 * position is finite and inside the per-frame bounds and optional polygon window. Moments come
 * from fixed-order two-level
 * workgroup tree sums (no float atomics): first the mean, then the sum of squared centered values.
 * Minimum and maximum use integer atomics on order-preserving keys, so all of it is bitwise
 * reproducible.
 *
 * @internal
 */
export function getPairStatisticsInputNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PairStatisticsInputProps
): PairStatisticsInputs<Parameters> {
  const {id, operation, positions, values, parameters, gridSize, mask, studyWindow} = props;
  const rows = positions.length;
  const cellCount = gridSize[0] * gridSize[1];
  const sharedWGSL = getPairStatisticsSharedWGSL(
    gridSize,
    props.legacyLattice,
    props.cellSizeHintOnly
  );
  const nodes: GPUCommandNode<Parameters>[] = [];

  const cellKeys = createTransientView(graph, `${id}-cell-keys`, 'uint32', rows);
  const rowIds = createTransientView(graph, `${id}-row-ids`, 'uint32', rows);
  const sharedIndex = props.legacyIndex
    ? undefined
    : createPointNeighborGridIndexNodes<Parameters>(graph, {
        id,
        cellKeys,
        sourceRows: rowIds,
        cellCount,
        rowCount: rows
      });
  const cellOffsets =
    sharedIndex?.cellOffsets ??
    createTransientView(graph, `${id}-cell-offsets`, 'uint32', cellCount + 1);
  const sortedRows =
    sharedIndex?.sortedRows ?? createTransientView(graph, `${id}-sorted-rows`, 'uint32', rows);
  const valueTerms = values
    ? createTransientView(graph, `${id}-value-terms`, 'float32', rows)
    : undefined;

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-cell-keys`,
      operation,
      variant: 'cell-keys',
      bindings: [
        ...(studyWindow ? [getStudyWindowBinding(studyWindow)] : []),
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        ...(values
          ? [
              {
                name: 'values',
                view: values,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(mask
          ? [
              {
                name: 'mask',
                view: mask,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'cellKeys', view: cellKeys, type: 'u32', access: 'read_write'},
        {name: 'rowIds', view: rowIds, type: 'u32', access: 'read_write'},
        ...(valueTerms
          ? [
              {
                name: 'valueTerms',
                view: valueTerms,
                type: 'f32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      invocationCount: rows,
      declarations: studyWindow
        ? `${sharedWGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${getStudyWindowWGSL(getStudyWindowWGSLOptions(studyWindow))}`
        : sharedWGSL,
      body: `let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let included = ${mask ? 'mask[maskOffset + index] != 0u' : 'true'};
  ${values ? 'let value = values[valuesOffset + index];' : ''}
  let valid = included && ${values ? 'isFiniteValue(value) &&' : ''} isPointValid(lattice, x, y)${studyWindow ? ' && isInsideStudyWindow(vec2f(x, y))' : ''};
  var key = CELL_COUNT;
  if (valid) {
    key = getCellRow(lattice, y) * lattice.columns + getCellColumn(lattice, x);
  }
  cellKeys[cellKeysOffset + index] = key;
  rowIds[rowIdsOffset + index] = index;
  ${values ? 'valueTerms[valueTermsOffset + index] = select(0.0, value, valid);' : ''}`
    }),
    ...(sharedIndex?.nodes ??
      (() => {
        const cellCounts = createTransientView(graph, `${id}-cell-counts`, 'uint32', cellCount);
        const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', rows);
        return [
          // Excluded rows carry the key CELL_COUNT, which the aggregation ignores and the sort puts last.
          ...new GPUGroupAggregation({
            id: `${id}-cell-counts`,
            keys: cellKeys,
            output: cellCounts
          }).getCommandNodes(graph),
          ...new GPUScan({
            id: `${id}-cell-scan`,
            input: cellCounts,
            output: cellOffsets,
            mode: 'exclusive'
          }).getCommandNodes(graph),
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-cell-total`,
            operation,
            variant: 'cell-total',
            bindings: [
              {name: 'counts', view: cellCounts, type: 'u32', access: 'read'},
              {
                name: 'cellOffsets',
                view: cellOffsets,
                type: 'u32',
                access: 'read_write'
              }
            ],
            invocationCount: 1,
            declarations: `const LAST_CELL: u32 = ${cellCount - 1}u;`,
            body: `cellOffsets[cellOffsetsOffset + LAST_CELL + 1u] =
    cellOffsets[cellOffsetsOffset + LAST_CELL] + counts[countsOffset + LAST_CELL];`
          }),
          ...new GPUSort({
            id: `${id}-cell-sort`,
            keys: cellKeys,
            values: rowIds,
            outputKeys: sortedKeys,
            outputValues: sortedRows,
            keyBits: getSortKeyBits(cellCount)
          }).getCommandNodes(graph)
        ];
      })())
  );

  if (!values || !valueTerms) {
    return {nodes, sortedRows, cellOffsets, cellKeys};
  }

  const blockCount = Math.ceil(rows / BLOCK_ROWS);
  const blockOffsets = createTransientView(graph, `${id}-block-offsets`, 'uint32', blockCount + 1);
  const totalOffsets = createTransientView(graph, `${id}-total-offsets`, 'uint32', 2);
  const valuePartials = createTransientView(graph, `${id}-value-partials`, 'float32', blockCount);
  const valueTotal = createTransientView(graph, `${id}-value-total`, 'float32', 1);
  const squareTerms = createTransientView(graph, `${id}-square-terms`, 'float32', rows);
  const squarePartials = createTransientView(graph, `${id}-square-partials`, 'float32', blockCount);
  const squareTotal = createTransientView(graph, `${id}-square-total`, 'float32', 1);
  const extremes = createTransientView(graph, `${id}-extremes`, 'uint32', 2);
  const statisticsLength = rows + PAIR_STATISTICS_MOMENT_LENGTH;
  const {statisticsScratch} = props;
  const statistics =
    statisticsScratch === undefined
      ? createTransientView(graph, `${id}-statistics`, 'float32', statisticsLength)
      : createContributorTransientView(
          graph,
          `${statisticsScratch.ownerId}-internal-statistics`,
          'float32',
          statisticsLength,
          {
            recordedId:
              graph.id === statisticsScratch.recordedGraphId && isRecordingWGSLKernelNodes(graph)
                ? `${statisticsScratch.ownerId}-statistics`
                : undefined
          }
        );
  const momentsWGSL = `const MOMENTS: u32 = ${rows}u;
const CELL_COUNT: u32 = ${cellCount}u;`;

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-block-offsets`,
      operation,
      variant: 'block-offsets',
      bindings: [
        {
          name: 'blockOffsets',
          view: blockOffsets,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'totalOffsets',
          view: totalOffsets,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'extremes', view: extremes, type: 'u32', access: 'read_write'}
      ],
      invocationCount: blockCount + 1,
      declarations: `const ROW_COUNT: u32 = ${rows}u;
const BLOCK_ROWS: u32 = ${BLOCK_ROWS}u;
const BLOCK_COUNT: u32 = ${blockCount}u;`,
      body: `blockOffsets[blockOffsetsOffset + index] = min(index * BLOCK_ROWS, ROW_COUNT);
  if (index == 0u) {
    totalOffsets[totalOffsetsOffset] = 0u;
    totalOffsets[totalOffsetsOffset + 1u] = BLOCK_COUNT;
    // Ordered keys: 0xffffffff is above every finite key, 0 below every finite key.
    extremes[extremesOffset] = 0xffffffffu;
    extremes[extremesOffset + 1u] = 0u;
  }`
    }),
    ...getTotalSumNodes<Parameters>(graph, {
      id: `${id}-value-sum`,
      operation,
      input: valueTerms,
      partials: valuePartials,
      output: valueTotal,
      blockOffsets,
      totalOffsets
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-moments-mean`,
      operation,
      variant: 'moments-mean',
      bindings: [
        {name: 'cellOffsets', view: cellOffsets, type: 'u32', access: 'read'},
        {name: 'valueTotal', view: valueTotal, type: 'f32', access: 'read'},
        {
          name: 'statistics',
          view: statistics,
          type: 'f32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      declarations: `${momentsWGSL}
${PAIR_STATISTICS_FLOAT_WGSL}`,
      body: `let count = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  statistics[statisticsOffset + MOMENTS] = count;
  statistics[statisticsOffset + MOMENTS + 1u] =
    select(getQuietNaN(index), valueTotal[valueTotalOffset] / count, count >= 1.0);`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-center`,
      operation,
      variant: 'center',
      bindings: [
        {name: 'values', view: values, type: 'f32', access: 'read'},
        {name: 'cellKeys', view: cellKeys, type: 'u32', access: 'read'},
        {
          name: 'statistics',
          view: statistics,
          type: 'f32',
          access: 'read_write'
        },
        {
          name: 'squareTerms',
          view: squareTerms,
          type: 'f32',
          access: 'read_write'
        },
        {
          name: 'extremes',
          view: extremes,
          type: 'atomic<u32>',
          access: 'read_write'
        }
      ],
      invocationCount: rows,
      declarations: `${momentsWGSL}
${PAIR_STATISTICS_FLOAT_WGSL}`,
      body: `let valid = cellKeys[cellKeysOffset + index] < CELL_COUNT;
  let value = values[valuesOffset + index];
  let centered = value - statistics[statisticsOffset + MOMENTS + 1u];
  // Excluded rows store quiet NaN, which every later kernel reads as "not included".
  statistics[statisticsOffset + index] = select(getQuietNaN(index), centered, valid);
  squareTerms[squareTermsOffset + index] = select(0.0, centered * centered, valid);
  if (valid) {
    let key = getOrderedFloatKey(value);
    atomicMin(&extremes[extremesOffset], key);
    atomicMax(&extremes[extremesOffset + 1u], key);
  }`
    }),
    ...getTotalSumNodes<Parameters>(graph, {
      id: `${id}-square-sum`,
      operation,
      input: squareTerms,
      partials: squarePartials,
      output: squareTotal,
      blockOffsets,
      totalOffsets
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-moments`,
      operation,
      variant: 'moments',
      bindings: [
        {name: 'squareTotal', view: squareTotal, type: 'f32', access: 'read'},
        {name: 'extremes', view: extremes, type: 'u32', access: 'read'},
        {
          name: 'statistics',
          view: statistics,
          type: 'f32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      declarations: `${momentsWGSL}
${PAIR_STATISTICS_FLOAT_WGSL}`,
      body: `let count = statistics[statisticsOffset + MOMENTS];
  let mean = statistics[statisticsOffset + MOMENTS + 1u];
  let hasRows = count >= 1.0;
  let minimum = select(getQuietNaN(index), getOrderedFloatValue(extremes[extremesOffset]), hasRows);
  let maximum = select(getQuietNaN(index), getOrderedFloatValue(extremes[extremesOffset + 1u]), hasRows);
  statistics[statisticsOffset + MOMENTS + 2u] = select(getQuietNaN(index), squareTotal[squareTotalOffset], hasRows);
  statistics[statisticsOffset + MOMENTS + 3u] = minimum;
  statistics[statisticsOffset + MOMENTS + 4u] = maximum;
  statistics[statisticsOffset + MOMENTS + 5u] = max(maximum - mean, mean - minimum);`
    })
  );
  return {nodes, sortedRows, cellOffsets, cellKeys, statistics};
}

/**
 * Gathers the included rows into cell order as `[x bits, y bits, row]` `u32` triples, so pair
 * loops read each candidate with three consecutive loads instead of a `sortedRows` load followed
 * by a dependent gather from `positions`. The gather runs once per row; the pair loops read each
 * row once per neighboring focus.
 *
 * @internal
 */
export function getPairStatisticsSortedPointsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    positions: GraphDataView<'float32x2'>;
    sortedRows: GraphDataView<'uint32'>;
    cellOffsets: GraphDataView<'uint32'>;
    /** Maximum `[columns, rows]` of the cell lattice, as passed to the input nodes. */
    gridSize: readonly [number, number];
  }
): {nodes: GPUCommandNode<Parameters>[]; sortedPoints: GraphDataView<'uint32'>} {
  const {id, operation, positions, sortedRows, cellOffsets, gridSize} = props;
  const rows = positions.length;
  const sortedPoints = createTransientView(graph, `${id}-sorted-points`, 'uint32', rows * 3);
  return {
    sortedPoints,
    nodes: [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sorted-points`,
        operation,
        variant: 'sorted-points',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read'},
          {name: 'cellOffsets', view: cellOffsets, type: 'u32', access: 'read'},
          {name: 'sortedPoints', view: sortedPoints, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: `const CELL_COUNT: u32 = ${gridSize[0] * gridSize[1]}u;`,
        // Excluded rows sort last and are never visited, so their slots stay unwritten.
        body: `if (index >= cellOffsets[cellOffsetsOffset + CELL_COUNT]) {
    return;
  }
  let row = sortedRows[sortedRowsOffset + index];
  sortedPoints[sortedPointsOffset + index * 3u] = bitcast<u32>(positions[positionsOffset + row * 2u]);
  sortedPoints[sortedPointsOffset + index * 3u + 1u] = bitcast<u32>(positions[positionsOffset + row * 2u + 1u]);
  sortedPoints[sortedPointsOffset + index * 3u + 2u] = row;`
      })
    ]
  };
}

/** Two fixed-order tree-sum levels: one workgroup per block of rows, then one over the blocks. */
function getTotalSumNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    input: GraphDataView<'float32'>;
    partials: GraphDataView<'float32'>;
    output: GraphDataView<'float32'>;
    blockOffsets: GraphDataView<'uint32'>;
    totalOffsets: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  return [
    createSegmentSumNode<Parameters>(graph, {
      id: `${props.id}-blocks`,
      operation: props.operation,
      segmentCount: props.partials.length,
      input: props.input,
      segmentOffsets: props.blockOffsets,
      output: props.partials
    }),
    createSegmentSumNode<Parameters>(graph, {
      id: `${props.id}-total`,
      operation: props.operation,
      segmentCount: 1,
      input: props.partials,
      segmentOffsets: props.totalOffsets,
      output: props.output
    })
  ];
}

/**
 * Deterministic total of a float32 row view into a one-element output: fixed-order two-level
 * workgroup tree sums (4096-row blocks, then one sum over the block partials), bitwise
 * reproducible. Creates its own graph transients under `id`.
 *
 * @internal
 */
export function getPairStatisticsTotalSumNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    input: GraphDataView<'float32'>;
    output: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, operation, input, output} = props;
  const rows = input.length;
  const blockCount = Math.max(1, Math.ceil(rows / BLOCK_ROWS));
  const blockOffsets = createTransientView(graph, `${id}-block-offsets`, 'uint32', blockCount + 1);
  const totalOffsets = createTransientView(graph, `${id}-total-offsets`, 'uint32', 2);
  const partials = createTransientView(graph, `${id}-partials`, 'float32', blockCount);
  return [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-block-offsets`,
      operation,
      variant: 'block-offsets',
      bindings: [
        {
          name: 'blockOffsets',
          view: blockOffsets,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'totalOffsets',
          view: totalOffsets,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: blockCount + 1,
      declarations: `const ROW_COUNT: u32 = ${rows}u;
const BLOCK_ROWS: u32 = ${BLOCK_ROWS}u;
const BLOCK_COUNT: u32 = ${blockCount}u;`,
      body: `blockOffsets[blockOffsetsOffset + index] = min(index * BLOCK_ROWS, ROW_COUNT);
  if (index == 0u) {
    totalOffsets[totalOffsetsOffset] = 0u;
    totalOffsets[totalOffsetsOffset + 1u] = BLOCK_COUNT;
  }`
    }),
    ...getTotalSumNodes<Parameters>(graph, {
      id: `${id}-sum`,
      operation,
      input,
      partials,
      output,
      blockOffsets,
      totalOffsets
    })
  ];
}

/**
 * Builds one node that clears `view` to zero. Re-exported so contributors in this directory need not
 * import the shared kernels for it.
 *
 * @internal
 */
export function createPairStatisticsClearNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  view: GraphDataView
): GPUCommandNode<Parameters> {
  return createFillNode<Parameters>(graph, {
    id,
    operation,
    view,
    type: 'u32',
    value: '0u'
  });
}
