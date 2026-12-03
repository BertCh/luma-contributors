// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getA5KeyLayout} from './a5-key-layout';

/** Specializes the suffix comparison without a shader shift by 32 or more. */
export function getA5KeyValidationWGSL(resolution: number): string {
  const {markerBit, suffixBitCount, headerLimit} = getA5KeyLayout(resolution);
  const wordOffset = markerBit < 32 ? 0 : 32;
  const marker = 2 ** (markerBit - wordOffset);
  const suffixMask = 2 ** (suffixBitCount - wordOffset) - 1;
  const suffix =
    markerBit < 32
      ? `(low & ${suffixMask}u) == ${marker}u`
      : `low == 0u && (high & ${suffixMask}u) == ${marker}u`;
  return `fn isA5Key(low: u32, high: u32) -> bool {
  return (high >> 26u) < ${headerLimit}u && ${suffix};
}`;
}

/** The first excluded row, or the final accepted row, is the only writer of both totals. */
export const A5_AGGREGATION_TOTALS_WGSL = `
  let row = sortedItems[sortedItemsOffset + index];
  let isAccepted = highKeys[highKeysOffset + row] != 0xffffffffu;
  if (!isAccepted) {
    if (index == 0u) {
      totals[totalsOffset] = 0u;
      totals[totalsOffset + 1u] = 0u;
    } else {
      let previous = sortedItems[sortedItemsOffset + index - 1u];
      if (highKeys[highKeysOffset + previous] != 0xffffffffu) {
        totals[totalsOffset] = index;
        totals[totalsOffset + 1u] = groupIndex[groupIndexOffset + index - 1u];
      }
    }
  } else if (index + 1u == INVOCATION_COUNT) {
    totals[totalsOffset] = index + 1u;
    totals[totalsOffset + 1u] = groupIndex[groupIndexOffset + index];
  }`;

/** Adds the clamped table's final offset even when the next group was dropped by capacity. */
export const A5_AGGREGATION_TABLE_WGSL = `
  let keptRows = totals[totalsOffset];
  let requiredCount = totals[totalsOffset + 1u];
  var begin = keptRows;
  if (index < requiredCount) {
    begin = groupStarts[groupStartsOffset + index];
  }
  segmentOffsets[segmentOffsetsOffset + index] = begin;
  if (index < CAPACITY) {
    var key = vec2u(0u);
    var length = 0u;
    if (index < requiredCount) {
      let row = sortedItems[sortedItemsOffset + begin];
      key = vec2u(cells[cellsOffset + 2u * row], cells[cellsOffset + 2u * row + 1u]);
      var end = keptRows;
      if (index + 1u < requiredCount) {
        end = groupStarts[groupStartsOffset + index + 1u];
      }
      length = end - begin;
    }
    cellsOut[cellsOutOffset + 2u * index] = key.x;
    cellsOut[cellsOutOffset + 2u * index + 1u] = key.y;
    rowCountOut[rowCountOutOffset + index] = length;
  }`;
