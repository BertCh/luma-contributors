// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {dggs} from '@luma.gl/shaders';
import {S2_TOPOLOGY_WGSL} from './s2-topology-wgsl';

/** Layout of the graph-owned result summary consumed by both publication kernels. */
export const S2_COVERING_MINIMIZATION_RESULT_WORD_COUNT = 4;

export const S2_COVERING_MINIMIZATION_RESULT_WGSL = /* wgsl */ `
const REQUIRED_COUNT_WORD: u32 = 0u;
const APPROXIMATION_WORD: u32 = 1u;
const INPUT_INCOMPLETE_WORD: u32 = 2u;
const INVALID_COUNT_WORD: u32 = 3u;
`;

export const S2_COVERING_MINIMIZATION_WGSL = /* wgsl */ `
${dggs.source}
${S2_TOPOLOGY_WGSL}
${S2_COVERING_MINIMIZATION_RESULT_WGSL}

override INPUT_CAPACITY: u32;
override MAXIMUM_CELL_COUNT: u32;
override MINIMUM_LEVEL: u32;
override EXTERIOR_MODE: u32;

struct S2CoveringQuartetMerge {
  cell: vec2u,
  prefixCount: u32,
  suffixStart: u32,
}

struct S2CoveringNormalization {
  cellCount: u32,
  invalidCount: u32,
  deepestLevel: u32,
}

fn readS2CoveringCell(row: u32) -> vec2u {
  let word = workingCellsOffset + row * 2u;
  return vec2u(workingCells[word + 1u], workingCells[word]);
}

fn writeS2CoveringCell(row: u32, cell: vec2u) {
  let word = workingCellsOffset + row * 2u;
  workingCells[word] = cell.y;
  workingCells[word + 1u] = cell.x;
}

// The half-open interval [cell - marker, cell + marker) contains precisely this cell's
// odd leaf IDs. Adjacent cells (including different faces) have disjoint intervals.
fn getS2CoveringMarker(cell: vec2u) -> vec2u {
  return dggs_u64_shift_left(vec2u(0u, 1u), dggs_u64_count_trailing_zeros(cell));
}

fn getS2CoveringStart(cell: vec2u) -> vec2u {
  return dggs_u64_subtract(cell, getS2CoveringMarker(cell));
}

fn getS2CoveringEnd(cell: vec2u) -> vec2u {
  return dggs_u64_add(cell, getS2CoveringMarker(cell));
}

fn mergeS2CoveringQuartets(
  cell: vec2u, prefixCount: u32, suffixStart: u32, suffixEnd: u32
) -> S2CoveringQuartetMerge {
  var merged = S2CoveringQuartetMerge(cell, prefixCount, suffixStart);
  for (var level = dggs_s2_get_level(cell); level > MINIMUM_LEVEL; level--) {
    let parent = cellTopologyS2GetParent(merged.cell, level - 1u);
    let leftCount = dggs_s2_get_child_position(merged.cell, level);
    let rightCount = 3u - leftCount;
    if (merged.prefixCount < leftCount || suffixEnd - merged.suffixStart < rightCount) { break; }
    var completeQuartet = true;
    for (var slot = 0u; slot < 4u; slot++) {
      if (slot == leftCount) { continue; }
      var sibling: vec2u;
      if (slot < leftCount) {
        sibling = readS2CoveringCell(merged.prefixCount - leftCount + slot);
      } else {
        sibling = readS2CoveringCell(merged.suffixStart + slot - leftCount - 1u);
      }
      if (!dggs_u64_equal(sibling, cellTopologyS2GetChild(parent, level, 1u, slot))) {
        completeQuartet = false;
        break;
      }
    }
    if (!completeQuartet) { break; }
    merged = S2CoveringQuartetMerge(
      parent, merged.prefixCount - leftCount, merged.suffixStart + rightCount
    );
  }
  return merged;
}

fn normalizeS2Covering(written: u32) -> S2CoveringNormalization {
  var cellCount = 0u;
  var invalidCount = 0u;
  var deepestLevel = MINIMUM_LEVEL;
  for (var row = 0u; row < written; row++) {
    let inputRow = sortedRows[sortedRowsOffset + row];
    let word = inputCellsOffset + inputRow * 2u;
    let cell = vec2u(inputCells[word + 1u], inputCells[word]);
    let level = dggs_s2_get_level(cell);
    if (!dggs_s2_is_valid_cell_id(cell) || level < MINIMUM_LEVEL) {
      invalidCount++;
      continue;
    }

    // Center-ID order can place an ancestor after its left descendants. Pop that
    // covered suffix, or skip the new cell if the surviving top already contains it.
    let firstBoundary = getS2CoveringStart(cell);
    let lastBoundary = getS2CoveringEnd(cell);
    var covered = false;
    while (cellCount > 0u) {
      let previous = readS2CoveringCell(cellCount - 1u);
      let previousEnd = getS2CoveringEnd(previous);
      if (!dggs_u64_less(firstBoundary, previousEnd)) { break; }
      if (!dggs_u64_less(firstBoundary, getS2CoveringStart(previous)) &&
          !dggs_u64_less(previousEnd, lastBoundary)) {
        covered = true;
        break;
      }
      cellCount--;
    }
    if (covered) { continue; }

    // Exact merges can only decrease depth. No deeper level can contain a group.
    deepestLevel = max(deepestLevel, level);
    let merged = mergeS2CoveringQuartets(cell, cellCount, 0u, 0u);
    writeS2CoveringCell(merged.prefixCount, merged.cell);
    cellCount = merged.prefixCount + 1u;
  }
  return S2CoveringNormalization(cellCount, invalidCount, deepestLevel);
}

fn coarsenS2Covering(normalized: S2CoveringNormalization) -> u32 {
  var cellCount = normalized.cellCount;
  for (var level = normalized.deepestLevel; level > MINIMUM_LEVEL && cellCount > MAXIMUM_CELL_COUNT; level--) {
    let parentLevel = level - 1u;
    var readRow = 0u;
    var writeRow = 0u;
    while (readRow < cellCount) {
      let first = readS2CoveringCell(readRow);
      // [0, writeRow) and [readRow, cellCount) together are the current union.
      let liveCount = writeRow + (cellCount - readRow);
      if (liveCount > MAXIMUM_CELL_COUNT && dggs_s2_get_level(first) > parentLevel) {
        let parent = cellTopologyS2GetParent(first, parentLevel);
        let parentEnd = getS2CoveringEnd(parent);
        var groupEnd = readRow + 1u;
        while (groupEnd < cellCount) {
          if (dggs_u64_less(parentEnd, getS2CoveringEnd(readS2CoveringCell(groupEnd)))) { break; }
          groupEnd++;
        }
        if (groupEnd - readRow > 1u) {
          let merged = mergeS2CoveringQuartets(parent, writeRow, groupEnd, cellCount);
          readRow = merged.suffixStart;
          writeS2CoveringCell(merged.prefixCount, merged.cell);
          writeRow = merged.prefixCount + 1u;
          continue;
        }
      }
      if (writeRow != readRow) { writeS2CoveringCell(writeRow, first); }
      readRow++;
      writeRow++;
    }
    cellCount = writeRow;
  }
  return cellCount;
}

fn writeS2CoveringResult(requiredCount: u32, approximation: u32, inputIncomplete: u32, invalidCount: u32) {
  resultWords[resultWordsOffset + REQUIRED_COUNT_WORD] = requiredCount;
  resultWords[resultWordsOffset + APPROXIMATION_WORD] = approximation;
  resultWords[resultWordsOffset + INPUT_INCOMPLETE_WORD] = inputIncomplete;
  resultWords[resultWordsOffset + INVALID_COUNT_WORD] = invalidCount;
}
`;

export const MINIMIZE_S2_COVERING_WGSL = /* wgsl */ `
  let written = inputCounts[inputCountsOffset];
  let required = inputCounts[inputCountsOffset + 1u];
  if (written > INPUT_CAPACITY || written != required || inputStatus[inputStatusOffset] != 0u) {
    writeS2CoveringResult(0u, 0u, 1u, 0u);
    return;
  }
  let normalized = normalizeS2Covering(written);
  if (normalized.invalidCount != 0u) {
    writeS2CoveringResult(0u, 0u, 0u, normalized.invalidCount);
    return;
  }
  var selectedCount = normalized.cellCount;
  if (EXTERIOR_MODE != 0u) { selectedCount = coarsenS2Covering(normalized); }
  writeS2CoveringResult(selectedCount, u32(selectedCount < normalized.cellCount), 0u, 0u);
`;
