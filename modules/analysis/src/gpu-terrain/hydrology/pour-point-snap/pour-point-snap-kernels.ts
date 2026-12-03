// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS,
  POUR_POINT_SNAP_PARAMETER,
  POUR_POINT_SNAP_WORDS_PER_OFFSET
} from './pour-point-snap-parameters';

const MAXIMUM_WINDOW_EDGE = 2 * GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS + 1;

export const POUR_POINT_SNAP_DECLARATIONS_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override OFFSET_COUNT: u32;
const MAXIMUM_PIXEL_RADIUS: u32 = ${GPU_TERRAIN_POUR_POINT_SNAP_MAXIMUM_PIXEL_RADIUS}u;
const MAXIMUM_OFFSET_COUNT: u32 = ${MAXIMUM_WINDOW_EDGE ** 2}u;
const MISSING_CELL: u32 = 0xffffffffu;
const MISSING_DISTANCE_BITS: u32 = 0x7fc00000u;
`;

export function getPourPointSnapBody(
  hasValidity: boolean,
  hasAccumulationConverged: boolean
): string {
  return /* wgsl */ `
  let outlet = outlets[outletsOffset + index];
  var bestCell = MISSING_CELL;
  var bestScore = 0u;
  var bestDistanceBits = MISSING_DISTANCE_BITS;
  if (outlet < WIDTH * HEIGHT${hasAccumulationConverged ? ' && accumulationConverged[accumulationConvergedOffset] == 1u' : ''}) {
    let outletColumn = outlet % WIDTH;
    let outletRow = outlet / WIDTH;
    let minimumColumnDelta = -i32(min(outletColumn, MAXIMUM_PIXEL_RADIUS));
    let maximumColumnDelta = i32(min(WIDTH - 1u - outletColumn, MAXIMUM_PIXEL_RADIUS));
    let minimumRowDelta = -i32(min(outletRow, MAXIMUM_PIXEL_RADIUS));
    let maximumRowDelta = i32(min(HEIGHT - 1u - outletRow, MAXIMUM_PIXEL_RADIUS));
    let minimumKey = parameters[parametersOffset + ${POUR_POINT_SNAP_PARAMETER.minimumRankedKey}u];
    let maximumKey = parameters[parametersOffset + ${POUR_POINT_SNAP_PARAMETER.maximumRankedKey}u];
    let rankInversion = parameters[parametersOffset + ${POUR_POINT_SNAP_PARAMETER.rankInversion}u];
    let scoreMask = parameters[parametersOffset + ${POUR_POINT_SNAP_PARAMETER.scoreMask}u];
    let noDataKey = parameters[parametersOffset + ${POUR_POINT_SNAP_PARAMETER.noDataKey}u];
    for (var candidate = 0u; candidate < MAXIMUM_OFFSET_COUNT; candidate++) {
      if (candidate >= OFFSET_COUNT) { break; }
      let word = parametersOffset + ${POUR_POINT_SNAP_PARAMETER.firstOffset}u + candidate * ${POUR_POINT_SNAP_WORDS_PER_OFFSET}u;
      let packedOffset = parameters[word];
      let columnDelta = i32(packedOffset & 0xffu) - i32(MAXIMUM_PIXEL_RADIUS);
      let rowDelta = i32(packedOffset >> 8u) - i32(MAXIMUM_PIXEL_RADIUS);
      if (columnDelta < minimumColumnDelta || columnDelta > maximumColumnDelta ||
          rowDelta < minimumRowDelta || rowDelta > maximumRowDelta) { continue; }
      // Unsigned addition of the checked signed displacements preserves large grid indices.
      let row = outletRow + bitcast<u32>(rowDelta);
      let column = outletColumn + bitcast<u32>(columnDelta);
      let cell = row * WIDTH + column;
      ${hasValidity ? 'if (sourceValidity[sourceValidityOffset + cell] == 0u) { continue; }' : ''}
      let rawBits = sourceAccumulation[sourceAccumulationOffset + cell];
      // Order the float32 words in integer space so subnormal values and both zeros are stable.
      let bits = select(rawBits, 0u, (rawBits & 0x7fffffffu) == 0u);
      let rawKey = bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
      let rankedKey = rawKey ^ rankInversion;
      if (rawKey == noDataKey || rankedKey < minimumKey || rankedKey > maximumKey) { continue; }
      let score = rankedKey & scoreMask;
      // Equal scores retain the first offset, ordered by exact distance then raster position.
      if (bestCell == MISSING_CELL || score > bestScore) {
        bestCell = cell;
        bestScore = score;
        bestDistanceBits = parameters[word + 1u];
      }
    }
  }
  snappedCells[snappedCellsOffset + index] = bestCell;
  validity[validityOffset + index] = select(0u, 1u, bestCell != MISSING_CELL);
  distance[distanceOffset + index] = bestDistanceBits;`;
}
