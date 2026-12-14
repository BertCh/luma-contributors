// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  COLUMN_COMPONENTS_EXTENT_WORDS,
  COLUMN_COMPONENTS_MEAN_UNIT_EXPONENT,
  COLUMN_COMPONENTS_MERGE_FAN_IN,
  COLUMN_COMPONENTS_TILE_ROWS,
  MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT,
  MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT
} from './column-components-parameters';
import {
  COLUMN_COMPONENTS_FINITE_WGSL,
  COLUMN_EXTENT_WGSL,
  COLUMN_FRAME_WGSL,
  COLUMN_MOMENT_WGSL,
  WRITE_COLUMN_EXTENT_WGSL,
  WRITE_COLUMN_MOMENT_WGSL,
  WRITE_COLUMN_SUM_WGSL,
  getColumnMomentStorageWGSL,
  getColumnMomentTileWordCount,
  getColumnPairWGSL,
  getReadColumnExtentWGSL,
  getReadColumnMomentWGSL,
  getReadColumnSumWGSL,
  READ_COMPLETE_COLUMN_EXTENT_WGSL
} from './column-components-wgsl';

export type ColumnMomentInputs = {
  values: GraphDataView<'float32'>;
  columnCount: number;
  mask?: GraphDataView<'uint32'>;
};

export function validateColumnComponentView(
  id: string,
  path: string,
  view: GraphDataView,
  formats: readonly GraphDataView['format'][],
  length: number
): void {
  validateSinglePackedView(view, formats, `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

export function validateColumnMomentInputs(id: string, props: ColumnMomentInputs): number {
  const {values, mask, columnCount} = props;
  validateCapacity(id, 'columnCount', columnCount, 1, MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT);
  validateSinglePackedView(values, ['float32'], `${id} values`, id);
  validateRequirement(
    id,
    values.length % columnCount === 0,
    'values.length must be a multiple of columnCount'
  );
  const rowCount = values.length / columnCount;
  validateCapacity(
    id,
    'rowCount (values.length / columnCount)',
    rowCount,
    0,
    MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT
  );
  if (mask) validateColumnComponentView(id, 'mask', mask, ['uint32'], values.length);
  return rowCount;
}

/**
 * Summarizes a nonempty table. Pairwise uses a separate support and numeric frame for each pair.
 * Complete-case uses a row certificate produced once, so both columns of every pair see the
 * same observations, tile boundaries, merge order and arithmetic as their respective diagonals.
 */
export function createColumnMomentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  inputs: ColumnMomentInputs,
  rowCount: number,
  tileCounts: readonly number[],
  completeCase: boolean
) {
  const {values, mask, columnCount} = inputs;
  const pairCount = (columnCount * (columnCount + 1)) / 2;
  const firstTileCount = tileCounts[0];
  const momentTileWords = getColumnMomentTileWordCount(columnCount, completeCase);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'column moment scratch',
    firstTileCount * momentTileWords * Uint32Array.BYTES_PER_ELEMENT,
    'reduce rowCount or columnCount'
  );
  if (completeCase) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'complete-case row scratch',
      rowCount * Uint32Array.BYTES_PER_ELEMENT,
      'reduce rowCount'
    );
  }

  const nodes: GPUCommandNode<Parameters>[] = [];
  const completeRows = completeCase
    ? createContributorTransientView(graph, `${id}-internal-complete-rows`, 'uint32', rowCount)
    : undefined;
  const valuesBinding = getWGSLKernelBinding('values', values);
  const maskBindings = mask ? [getWGSLKernelBinding('maskWords', mask)] : [];
  const pairWGSL = getColumnPairWGSL(columnCount);
  if (completeRows) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-complete-rows`,
        operation,
        invocationCount: rowCount,
        bindings: [
          valuesBinding,
          ...maskBindings,
          getWGSLKernelBinding('completeRows', completeRows, 'read_write')
        ],
        declarations: COLUMN_COMPONENTS_FINITE_WGSL + pairWGSL,
        body: /* wgsl */ `
var keep = true;
for (var column = 0u; column < COLUMN_COUNT; column++) {
  let cell = index * COLUMN_COUNT + column;
  if (!isFiniteValue(values[valuesOffset + cell]) ${mask ? '|| maskWords[maskWordsOffset + cell] == 0u' : ''}) {
    keep = false;
    break;
  }
}
completeRows[completeRowsOffset + index] = select(0u, 1u, keep);`
      })
    );
  }

  const tileBindings = [
    valuesBinding,
    ...(completeRows ? [getWGSLKernelBinding('completeRows', completeRows)] : maskBindings)
  ];
  // Only pairwise deletion needs a different extent for every pair. For complete rows,
  // scan adjacent columns together, repeating the last column if the width is odd.
  const extentCount = completeCase ? Math.ceil(columnCount / 2) : pairCount;
  const tileSetup = /* wgsl */ `
let pairIndex = index % PAIR_COUNT;
let columns = getColumnPair(pairIndex);
let firstRow = (index / PAIR_COUNT) * ${COLUMN_COMPONENTS_TILE_ROWS}u;
let endRow = min(firstRow + ${COLUMN_COMPONENTS_TILE_ROWS}u, ROW_COUNT);`;
  const extentSetup = completeCase
    ? /* wgsl */ `
let column = (index % ${extentCount}u) * 2u;
let columns = vec2<u32>(column, min(column + 1u, COLUMN_COUNT - 1u));
let firstRow = (index / ${extentCount}u) * ${COLUMN_COMPONENTS_TILE_ROWS}u;
let endRow = min(firstRow + ${COLUMN_COMPONENTS_TILE_ROWS}u, ROW_COUNT);`
    : tileSetup;
  const loadPair = /* wgsl */ `
  ${completeRows ? 'if (completeRows[completeRowsOffset + row] == 0u) { continue; }' : ''}
  let firstCell = row * COLUMN_COUNT + columns.x;
  let secondCell = row * COLUMN_COUNT + columns.y;
  let pairValues = vec2<f32>(values[valuesOffset + firstCell], values[valuesOffset + secondCell]);
  ${
    completeRows
      ? ''
      : `if (!isFiniteValue(pairValues.x) || !isFiniteValue(pairValues.y)
    ${mask ? '|| maskWords[maskWordsOffset + firstCell] == 0u || maskWords[maskWordsOffset + secondCell] == 0u' : ''}) {
    continue;
  }`
  }`;

  let extents = createContributorTransientView(
    graph,
    `${id}-internal-extents-0`,
    'float32',
    firstTileCount * extentCount * COLUMN_COMPONENTS_EXTENT_WORDS
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-tile-extents`,
      operation,
      invocationCount: firstTileCount * extentCount,
      bindings: [...tileBindings, getWGSLKernelBinding('extentOutput', extents, 'read_write')],
      declarations:
        COLUMN_COMPONENTS_FINITE_WGSL +
        pairWGSL +
        COLUMN_EXTENT_WGSL +
        WRITE_COLUMN_EXTENT_WGSL +
        'override ROW_COUNT: u32;',
      constants: {ROW_COUNT: rowCount},
      body: /* wgsl */ `${extentSetup}
var extent = getEmptyExtent();
for (var row = firstRow; row < endRow; row++) {
  ${loadPair}
  extent = mergeColumnExtent(extent, vec4<f32>(pairValues, pairValues));
}
writeColumnExtent(index, extent);`
    })
  );
  for (let level = 1; level < tileCounts.length; level++) {
    const next = createContributorTransientView(
      graph,
      `${id}-internal-extents-${level}`,
      'float32',
      tileCounts[level] * extentCount * COLUMN_COMPONENTS_EXTENT_WORDS
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-merge-extents-${level}`,
        operation,
        invocationCount: tileCounts[level] * extentCount,
        bindings: [
          getWGSLKernelBinding('extentInput', extents),
          getWGSLKernelBinding('extentOutput', next, 'read_write')
        ],
        declarations:
          COLUMN_EXTENT_WGSL +
          getReadColumnExtentWGSL('extentInput') +
          WRITE_COLUMN_EXTENT_WGSL +
          getMergeColumnTilesWGSL(extentCount),
        constants: {PREVIOUS_TILE_COUNT: tileCounts[level - 1]},
        body: /* wgsl */ `
var extent = getEmptyExtent();
${MERGE_TILES_LOOP_WGSL}
  extent = mergeColumnExtent(extent, readColumnExtent(tile * PAIR_COUNT + pairIndex));
}
writeColumnExtent(index, extent);`
      })
    );
    extents = next;
  }

  let moments = createContributorTransientView(
    graph,
    `${id}-internal-moments-0`,
    'uint32',
    firstTileCount * momentTileWords
  );
  const momentStorageWGSL =
    COLUMN_MOMENT_WGSL + getColumnMomentStorageWGSL(columnCount, completeCase);
  const writeSumsWGSL = completeCase ? FIXED_POINT_WGSL + WRITE_COLUMN_SUM_WGSL : '';
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-tile-moments`,
      operation,
      invocationCount: firstTileCount * pairCount,
      bindings: [
        ...tileBindings,
        getWGSLKernelBinding('extents', extents),
        getWGSLKernelBinding('momentOutput', moments, 'read_write')
      ],
      declarations:
        COLUMN_COMPONENTS_FINITE_WGSL +
        pairWGSL +
        COLUMN_EXTENT_WGSL +
        (completeCase ? READ_COMPLETE_COLUMN_EXTENT_WGSL : getReadColumnExtentWGSL('extents')) +
        COLUMN_FRAME_WGSL +
        momentStorageWGSL +
        WRITE_COLUMN_MOMENT_WGSL +
        writeSumsWGSL +
        'override ROW_COUNT: u32;',
      constants: {ROW_COUNT: rowCount},
      body: /* wgsl */ `${tileSetup}
let extent = ${completeCase ? 'readCompleteColumnExtent(columns)' : 'readColumnExtent(pairIndex)'};
let firstFrame = getColumnFrame(extent.x, extent.z);
let secondFrame = getColumnFrame(extent.y, extent.w);
var moment: ColumnMoment;
${completeCase ? 'var sum = vec3<u32>(0u);' : ''}
for (var row = firstRow; row < endRow; row++) {
  ${loadPair}
  let shifted = vec2<f32>(shiftColumnValue(pairValues.x, firstFrame),
    shiftColumnValue(pairValues.y, secondFrame));
  moment = mergeColumnMoments(moment, ColumnMoment(1.0, shifted, vec3<f32>(0.0)));
  ${
    completeCase
      ? /* wgsl */ `if (columns.x == columns.y) {
    sum = addFixedPoint(sum, quantizeFixedPoint(shifted.x, ${COLUMN_COMPONENTS_MEAN_UNIT_EXPONENT}i));
  }`
      : ''
  }
}
writeColumnMoment(index, moment);
${
  completeCase
    ? /* wgsl */ `if (columns.x == columns.y) {
  writeColumnSum(index / PAIR_COUNT, columns.x, sum);
}`
    : ''
}`
    })
  );
  for (let level = 1; level < tileCounts.length; level++) {
    const next = createContributorTransientView(
      graph,
      `${id}-internal-moments-${level}`,
      'uint32',
      tileCounts[level] * momentTileWords
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-merge-moments-${level}`,
        operation,
        invocationCount: tileCounts[level] * pairCount,
        bindings: [
          getWGSLKernelBinding('momentInput', moments),
          getWGSLKernelBinding('momentOutput', next, 'read_write')
        ],
        declarations:
          momentStorageWGSL +
          getReadColumnMomentWGSL('momentInput') +
          WRITE_COLUMN_MOMENT_WGSL +
          writeSumsWGSL +
          pairWGSL +
          (completeCase ? getReadColumnSumWGSL('momentInput') : '') +
          'override PREVIOUS_TILE_COUNT: u32;',
        constants: {PREVIOUS_TILE_COUNT: tileCounts[level - 1]},
        body: /* wgsl */ `
var moment: ColumnMoment;
${
  completeCase
    ? /* wgsl */ `let columns = getColumnPair(index % PAIR_COUNT);
var sum = vec3<u32>(0u);`
    : ''
}
${MERGE_TILES_LOOP_WGSL}
  moment = mergeColumnMoments(moment, readColumnMoment(tile * PAIR_COUNT + pairIndex));
  ${
    completeCase
      ? /* wgsl */ `if (columns.x == columns.y) {
    sum = addFixedPoint(sum, readColumnSum(tile, columns.x));
  }`
      : ''
  }
}
writeColumnMoment(index, moment);
${
  completeCase
    ? /* wgsl */ `if (columns.x == columns.y) {
  writeColumnSum(index / PAIR_COUNT, columns.x, sum);
}`
    : ''
}`
      })
    );
    moments = next;
  }
  return {nodes, extents, moments, completeRows, pairCount};
}

function getMergeColumnTilesWGSL(pairCount: number): string {
  return /* wgsl */ `
const PAIR_COUNT: u32 = ${pairCount}u;
override PREVIOUS_TILE_COUNT: u32;
`;
}

const MERGE_TILES_LOOP_WGSL = /* wgsl */ `
let pairIndex = index % PAIR_COUNT;
let firstTile = (index / PAIR_COUNT) * ${COLUMN_COMPONENTS_MERGE_FAN_IN}u;
let endTile = min(firstTile + ${COLUMN_COMPONENTS_MERGE_FAN_IN}u, PREVIOUS_TILE_COUNT);
for (var tile = firstTile; tile < endTile; tile++) {`;
