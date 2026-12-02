// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {NEURAL_WORKGROUP_SIZE} from './neural-kernel';

const TILE_THREADS_PER_AXIS = 8;
const TILE_INNER = 8;

export type NeuralGemmTile = {
  rowsPerLane: number;
  columnsPerLane: number;
  tileRows: number;
  tileColumns: number;
  tileInner: number;
  workgroupStorageBytes: number;
};

/** Small or narrow outputs favor fewer tail lanes. Larger grids reuse both workgroup tiles more. */
export function selectNeuralGemmTile(
  rows: number,
  columns: number,
  storageByteLimit: number,
  trackInvalidRight = false
): NeuralGemmTile {
  const columnsPerLane = columns <= 16 ? 2 : columns >= 128 && rows >= 32 ? 8 : 4;
  const rowsPerLane = rows <= 16 ? 2 : 4;
  const tileRows = rowsPerLane * TILE_THREADS_PER_AXIS;
  const tileColumns = columnsPerLane * TILE_THREADS_PER_AXIS;
  const bytesPerInner = 4 * (tileRows + tileColumns * (trackInvalidRight ? 2 : 1));
  // A smaller inner block retains the output register block on devices with less shared memory.
  const tileInner = Math.max(1, Math.min(TILE_INNER, Math.floor(storageByteLimit / bytesPerInner)));
  return {
    rowsPerLane,
    columnsPerLane,
    tileRows,
    tileColumns,
    tileInner,
    workgroupStorageBytes: bytesPerInner * tileInner
  };
}

type NeuralGemmShape = {
  rows: number;
  columns: number;
  inner: number;
  matrices: number;
};

/** The layout-specific hooks generate the two operands and the fused output store. */
export function getNeuralGemmShader(
  shape: NeuralGemmShape,
  tile: NeuralGemmTile,
  layoutWGSL: string,
  trackInvalidRight = false
) {
  const {rows, columns, inner, matrices} = shape;
  const {rowsPerLane, columnsPerLane, tileRows, tileColumns, tileInner, workgroupStorageBytes} =
    tile;
  const columnTiles = Math.ceil(columns / tileColumns);
  const rowTiles = Math.ceil(rows / tileRows);
  const matrixTiles = rowTiles * columnTiles;
  const workgroups = matrices * matrixTiles;
  const rowRegisters = Array.from({length: rowsPerLane}, (_, row) => row);
  const columnRegisters = Array.from({length: columnsPerLane}, (_, column) => column);
  const registers = rowRegisters.flatMap(row => columnRegisters.map(column => ({row, column})));
  return {
    invocationCount: workgroups * NEURAL_WORKGROUP_SIZE,
    workgroupStorageBytes,
    guardIndex: false,
    variant: `register-blocked-${tileRows}x${tileColumns}x${tileInner}`,
    declarations: `
var<workgroup> leftTile: array<f32, ${tileRows * tileInner}>;
var<workgroup> rightTile: array<f32, ${tileColumns * tileInner}>;
${trackInvalidRight ? `var<workgroup> rightInvalidTile: array<u32, ${tileColumns * tileInner}>;` : ''}
${layoutWGSL}
`,
    body: `
  if (workgroupIndex >= ${workgroups}u) { return; }
  let matrix = workgroupIndex / ${matrixTiles}u;
  let tile = workgroupIndex % ${matrixTiles}u;
  let firstRow = (tile / ${columnTiles}u) * ${tileRows}u;
  let firstColumn = (tile % ${columnTiles}u) * ${tileColumns}u;
  let laneRow = (localInvocationIndex / ${TILE_THREADS_PER_AXIS}u) * ${rowsPerLane}u;
  let laneColumn = (localInvocationIndex % ${TILE_THREADS_PER_AXIS}u) * ${columnsPerLane}u;
  ${registers.map(({row, column}) => `var sum_${row}_${column} = 0.0;`).join('\n  ')}
  ${trackInvalidRight ? columnRegisters.map(column => `var invalid_${column} = 0u;`).join('\n  ') : ''}
  for (var start = 0u; start < ${inner}u; start += ${tileInner}u) {
    for (var slot = localInvocationIndex; slot < ${tileRows * tileInner}u; slot += ${NEURAL_WORKGROUP_SIZE}u) {
      let row = firstRow + slot / ${tileInner}u;
      let channel = start + slot % ${tileInner}u;
      var value = 0.0;
      if (row < ${rows}u && channel < ${inner}u) { value = loadLeft(matrix, row, channel); }
      leftTile[slot] = value;
    }
    for (var slot = localInvocationIndex; slot < ${tileColumns * tileInner}u; slot += ${NEURAL_WORKGROUP_SIZE}u) {
      let channel = start + slot / ${tileColumns}u;
      let column = firstColumn + slot % ${tileColumns}u;
      var value = 0.0;
      ${
        trackInvalidRight
          ? `var invalid = 0u;
      if (channel < ${inner}u && column < ${columns}u) {
        let loaded = loadRight(matrix, channel, column);
        value = loaded.value;
        invalid = loaded.invalid;
      }
      rightInvalidTile[slot] = invalid;`
          : `if (channel < ${inner}u && column < ${columns}u) { value = loadRight(matrix, channel, column); }`
      }
      rightTile[slot] = value;
    }
    workgroupBarrier();
    for (var channel = 0u; channel < ${tileInner}u; channel++) {
      ${rowRegisters.map(row => `let left_${row} = leftTile[(laneRow + ${row}u) * ${tileInner}u + channel];`).join('\n      ')}
      ${columnRegisters.map(column => `let right_${column} = rightTile[channel * ${tileColumns}u + laneColumn + ${column}u];`).join('\n      ')}
      ${trackInvalidRight ? columnRegisters.map(column => `invalid_${column} |= rightInvalidTile[channel * ${tileColumns}u + laneColumn + ${column}u];`).join('\n      ') : ''}
      ${registers.map(({row, column}) => `sum_${row}_${column} += left_${row} * right_${column};`).join('\n      ')}
    }
    workgroupBarrier();
  }
  ${rowRegisters
    .map(
      row => `{
    let row = firstRow + laneRow + ${row}u;
    if (row < ${rows}u) {
      ${columnRegisters
        .map(
          column => `{
        let column = firstColumn + laneColumn + ${column}u;
        if (column < ${columns}u) { storeResult(matrix, row, column, sum_${row}_${column}${trackInvalidRight ? `, invalid_${column}` : ''}); }
      }`
        )
        .join('\n      ')}
    }
  }`
    )
    .join('\n  ')}
`
  };
}
