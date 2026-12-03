// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {RASTER_BLOCK_CODEC_SAMPLE_WGSL} from '../block-codec/block-codec-sample-wgsl';
import {GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS} from './block-compressed-statistics-parameters';

/** Sixteen memberships per leaf amortize seven words of scratch over multiple decoded cells. */
export const BLOCK_COMPRESSED_STATISTICS_LEAF_SIZE = 16;
/** Packed summary: ordered extrema, scaled sum and correction, scale shift, error, and count. */
export const BLOCK_COMPRESSED_STATISTICS_SUMMARY_WORDS = 7;
/** With at most 2^24 memberships and 16 per leaf, there are at most 21 levels. */
export const BLOCK_COMPRESSED_STATISTICS_MAXIMUM_LEVELS = 21;

const COMPRESSION_NODATA = '0x7fc00000u';

const BLEND_COMPRESSED_VALUES_WGSL = /* wgsl */ `
// Preserve untouched binary32 payloads on a singleton or constant footprint. For like signs
// the difference is finite. Anchor at the more heavily weighted value so the correction uses
// the smaller weight and does not erase a tiny contribution by subtraction. Opposite signs
// are weighted independently, so their addition cannot overflow.
fn blendCompressedValues(
  firstBits: u32, secondBits: u32, firstWeight: f32, secondWeight: f32
) -> u32 {
  if (firstBits == secondBits || secondWeight == 0.0) { return firstBits; }
  if (firstWeight == 0.0) { return secondBits; }
  let firstValue = bitcast<f32>(firstBits);
  let secondValue = bitcast<f32>(secondBits);
  if (((firstBits ^ secondBits) & 0x80000000u) != 0u) {
    return bitcast<u32>(firstValue * firstWeight + secondValue * secondWeight);
  }
  if (firstWeight >= secondWeight) {
    return bitcast<u32>(firstValue + (secondValue - firstValue) * secondWeight);
  }
  return bitcast<u32>(secondValue + (firstValue - secondValue) * firstWeight);
}
`;

const READ_COMPRESSED_CELL_WGSL = /* wgsl */ `
${RASTER_BLOCK_CODEC_SAMPLE_WGSL}
override BLOCK_COLUMNS: u32;

struct CompressedCell {
  valueBits: u32,
  errorBits: u32,
  validity: u32,
}

fn readCompressedCell(column: u32, row: u32) -> CompressedCell {
  let address = getRasterBlockCodecAddress(column, row, BLOCK_COLUMNS);
  let base = compressedOffset + 4u * address.x;
  let decoded = sampleRasterBlockCodec(vec4u(
    compressed[base], compressed[base + 1u], compressed[base + 2u], compressed[base + 3u]
  ), address.y);
  return CompressedCell(decoded.valueBits, blockError[blockErrorOffset + address.x], decoded.validity);
}
`;

const SUMMARY_WGSL = /* wgsl */ `
${COMPENSATED_SUM_WGSL}
struct CompressedSummary {
  minimumKey: u32,
  maximumKey: u32,
  sumBits: u32,
  correctionBits: u32,
  sumShift: u32,
  errorBits: u32,
  validCount: u32,
}
const SUMMARY_WORDS: u32 = ${BLOCK_COMPRESSED_STATISTICS_SUMMARY_WORDS}u;

fn emptyCompressedSummary() -> CompressedSummary {
  return CompressedSummary(0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

fn rescaleCompressedSum(summary: CompressedSummary, sumShift: u32) -> vec2f {
  let terms = vec2f(bitcast<f32>(summary.sumBits), bitcast<f32>(summary.correctionBits));
  if (sumShift == summary.sumShift) { return terms; }
  let difference = i32(summary.sumShift) - i32(sumShift);
  return vec2f(ldexp(terms.x, difference), ldexp(terms.y, difference));
}
`;

const MERGE_SUMMARIES_WGSL = /* wgsl */ `
fn mergeCompressedSummaries(first: CompressedSummary, second: CompressedSummary) -> CompressedSummary {
  if (second.validCount == 0u) { return first; }
  if (first.validCount == 0u) { return second; }
  let sumShift = max(first.sumShift, second.sumShift);
  let firstSum = rescaleCompressedSum(first, sumShift);
  let secondSum = rescaleCompressedSum(second, sumShift);
  var merged = addCompensatedValue(firstSum, secondSum.x);
  if (secondSum.y != 0.0) {
    merged = addCompensatedValue(merged, secondSum.y);
  }
  return CompressedSummary(
    min(first.minimumKey, second.minimumKey),
    max(first.maximumKey, second.maximumKey),
    bitcast<u32>(merged.x), bitcast<u32>(merged.y), sumShift,
    max(first.errorBits, second.errorBits),
    first.validCount + second.validCount
  );
}
`;

const UPDATE_SUMMARY_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_WGSL}
fn includeCompressedCell(summary: CompressedSummary, cell: CompressedCell) -> CompressedSummary {
  if (cell.validity == 0u) { return summary; }
  let value = bitcast<f32>(cell.valueBits);
  let key = getOrderedKey(value);
  // Scale an exponent above 99 down to 99. At most 2^24 such terms sum to less than 2^124.
  let biasedExponent = (cell.valueBits >> 23u) & 255u;
  let sumShift = max(biasedExponent, 226u) - 226u;
  var sumBits = cell.valueBits;
  if (sumShift != 0u) { sumBits = bitcast<u32>(ldexp(value, -i32(sumShift))); }
  return mergeCompressedSummaries(
    summary, CompressedSummary(key, key, sumBits, 0u, sumShift, cell.errorBits, 1u)
  );
}
`;

const DECODE_STATISTICS_WGSL = /* wgsl */ `
${DECODE_ORDERED_KEY_WGSL}
fn getMeanBits(summary: CompressedSummary) -> u32 {
  if (summary.validCount == 0u) { return ${COMPRESSION_NODATA}; }
  let lower = decodeOrderedKey(summary.minimumKey);
  if (summary.minimumKey == summary.maximumKey) { return bitcast<u32>(lower); }
  let upper = decodeOrderedKey(summary.maximumKey);
  let estimate = getCompensated(rescaleCompressedSum(summary, summary.sumShift)) /
    f32(summary.validCount);
  let shift = i32(summary.sumShift);
  // Clip on the scaled lattice before restoring it, including at the largest finite endpoint.
  if (estimate <= ldexp(lower, -shift)) { return bitcast<u32>(lower); }
  if (estimate >= ldexp(upper, -shift)) { return bitcast<u32>(upper); }
  return bitcast<u32>(ldexp(estimate, shift));
}

fn writeStatistics(row: u32, summary: CompressedSummary) {
  let valid = summary.validCount != 0u;
  minimum[minimumOffset + row] = select(${COMPRESSION_NODATA}, bitcast<u32>(decodeOrderedKey(summary.minimumKey)), valid);
  maximum[maximumOffset + row] = select(${COMPRESSION_NODATA}, bitcast<u32>(decodeOrderedKey(summary.maximumKey)), valid);
  mean[meanOffset + row] = getMeanBits(summary);
  maximumError[maximumErrorOffset + row] = select(${COMPRESSION_NODATA}, summary.errorBits, valid);
  validCount[validCountOffset + row] = summary.validCount;
  validity[validityOffset + row] = u32(valid);
}
`;

export const BLOCK_COMPRESSED_FOCAL_DECLARATIONS = /* wgsl */ `
${READ_COMPRESSED_CELL_WGSL}
${SUMMARY_WGSL}
${MERGE_SUMMARIES_WGSL}
${UPDATE_SUMMARY_WGSL}
${DECODE_STATISTICS_WGSL}
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override RADIUS: u32;
`;

export const BLOCK_COMPRESSED_FOCAL_BODY = /* wgsl */ `
let centerColumn = index % RASTER_WIDTH;
let centerRow = index / RASTER_WIDTH;
let firstColumn = max(0i, i32(centerColumn) - i32(RADIUS));
let firstRow = max(0i, i32(centerRow) - i32(RADIUS));
let lastColumn = min(RASTER_WIDTH - 1u, centerColumn + RADIUS);
let lastRow = min(RASTER_HEIGHT - 1u, centerRow + RADIUS);
const MAXIMUM_WINDOW_EDGE: u32 = ${2 * GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS + 1}u;
var summary = emptyCompressedSummary();
for (var rowOffset = 0u; rowOffset < MAXIMUM_WINDOW_EDGE; rowOffset += 1u) {
  let row = u32(firstRow) + rowOffset;
  if (row > lastRow) { break; }
  for (var columnOffset = 0u; columnOffset < MAXIMUM_WINDOW_EDGE; columnOffset += 1u) {
    let column = u32(firstColumn) + columnOffset;
    if (column > lastColumn) { break; }
    summary = includeCompressedCell(summary, readCompressedCell(column, row));
  }
}
writeStatistics(index, summary);
`;

const ZONE_MEMBERSHIP_WGSL = /* wgsl */ `
${READ_COMPRESSED_CELL_WGSL}
${SUMMARY_WGSL}
${MERGE_SUMMARIES_WGSL}
${UPDATE_SUMMARY_WGSL}
override RASTER_WIDTH: u32;
override RASTER_CELL_COUNT: u32;
const LEAF_SIZE: u32 = ${BLOCK_COMPRESSED_STATISTICS_LEAF_SIZE}u;

fn includeMembership(summary: CompressedSummary, membership: u32) -> CompressedSummary {
  let cell = cellIndices[cellIndicesOffset + membership];
  if (cell >= RASTER_CELL_COUNT) { return summary; }
  return includeCompressedCell(summary, readCompressedCell(cell % RASTER_WIDTH, cell / RASTER_WIDTH));
}

// A range with no full leaf may straddle one leaf boundary. Its length is at most 2*(LEAF_SIZE-1).
fn summarizeMembershipEdge(begin: u32, end: u32) -> CompressedSummary {
  var summary = emptyCompressedSummary();
  for (var offset = 0u; offset < 2u * LEAF_SIZE; offset += 1u) {
    if (offset >= end - begin) { break; }
    summary = includeMembership(summary, begin + offset);
  }
  return summary;
}
`;

const LOAD_SUMMARY_WGSL = /* wgsl */ `
fn loadCompressedSummary(row: u32) -> CompressedSummary {
  let base = summariesOffset + row * SUMMARY_WORDS;
  return CompressedSummary(
    summaries[base], summaries[base + 1u], summaries[base + 2u],
    summaries[base + 3u], summaries[base + 4u], summaries[base + 5u], summaries[base + 6u]
  );
}
`;

function getStoreSummaryWGSL(binding: 'summaries' | 'zoneResults'): string {
  return /* wgsl */ `
fn storeCompressedSummary(row: u32, summary: CompressedSummary) {
  let base = ${binding}Offset + row * SUMMARY_WORDS;
  ${binding}[base] = summary.minimumKey;
  ${binding}[base + 1u] = summary.maximumKey;
  ${binding}[base + 2u] = summary.sumBits;
  ${binding}[base + 3u] = summary.correctionBits;
  ${binding}[base + 4u] = summary.sumShift;
  ${binding}[base + 5u] = summary.errorBits;
  ${binding}[base + 6u] = summary.validCount;
}
`;
}

export const BLOCK_COMPRESSED_ZONE_LEAF_DECLARATIONS = `
${ZONE_MEMBERSHIP_WGSL}
${getStoreSummaryWGSL('summaries')}
`;

export const BLOCK_COMPRESSED_ZONE_LEAF_BODY = /* wgsl */ `
let begin = index * LEAF_SIZE;
storeCompressedSummary(index, summarizeMembershipEdge(begin, begin + LEAF_SIZE));
`;

export const BLOCK_COMPRESSED_ZONE_PARENT_DECLARATIONS = /* wgsl */ `
${SUMMARY_WGSL}
${MERGE_SUMMARIES_WGSL}
${LOAD_SUMMARY_WGSL}
${getStoreSummaryWGSL('summaries')}
override CHILD_OFFSET: u32;
override PARENT_OFFSET: u32;
`;

export const BLOCK_COMPRESSED_ZONE_PARENT_BODY = /* wgsl */ `
let first = CHILD_OFFSET + 2u * index;
let merged = mergeCompressedSummaries(loadCompressedSummary(first), loadCompressedSummary(first + 1u));
storeCompressedSummary(PARENT_OFFSET + index, merged);
`;

export const BLOCK_COMPRESSED_ZONE_QUERY_DECLARATIONS = /* wgsl */ `
${ZONE_MEMBERSHIP_WGSL}
${LOAD_SUMMARY_WGSL}
${getStoreSummaryWGSL('zoneResults')}
override MEMBERSHIP_COUNT: u32;
override LEAF_COUNT: u32;
const MAXIMUM_LEVELS: u32 = ${BLOCK_COMPRESSED_STATISTICS_MAXIMUM_LEVELS}u;

fn summarizeZone(begin: u32, end: u32) -> CompressedSummary {
  if (end < begin || end > MEMBERSHIP_COUNT) { return emptyCompressedSummary(); }
  var first = (begin + LEAF_SIZE - 1u) / LEAF_SIZE;
  var last = end / LEAF_SIZE;
  if (first >= last) { return summarizeMembershipEdge(begin, end); }

  // Exclude partial leaves from the tree and decode only their memberships.
  var summary = mergeCompressedSummaries(
    summarizeMembershipEdge(begin, first * LEAF_SIZE), summarizeMembershipEdge(last * LEAF_SIZE, end)
  );
  var levelOffset = 0u;
  var levelLength = LEAF_COUNT;
  // Both ends are exclusive of the already-consumed leaves. Peel incomplete pairs, then move
  // the remaining full pairs to the parent level. Odd trailing leaves need no padded sibling.
  for (var level = 0u; level < MAXIMUM_LEVELS; level += 1u) {
    if (first >= last) { break; }
    if ((first & 1u) != 0u) {
      summary = mergeCompressedSummaries(summary, loadCompressedSummary(levelOffset + first));
      first += 1u;
    }
    if ((last & 1u) != 0u) {
      last -= 1u;
      summary = mergeCompressedSummaries(summary, loadCompressedSummary(levelOffset + last));
    }
    first /= 2u;
    last /= 2u;
    levelOffset += levelLength;
    levelLength /= 2u;
  }
  return summary;
}
`;

export const BLOCK_COMPRESSED_ZONE_QUERY_BODY = /* wgsl */ `
let begin = zoneOffsets[zoneOffsetsOffset + index];
let end = zoneOffsets[zoneOffsetsOffset + index + 1u];
storeCompressedSummary(index, summarizeZone(begin, end));
`;

export const BLOCK_COMPRESSED_ZONE_OUTPUT_DECLARATIONS = /* wgsl */ `
${SUMMARY_WGSL}
${LOAD_SUMMARY_WGSL}
${DECODE_STATISTICS_WGSL}
`;

export const BLOCK_COMPRESSED_ZONE_OUTPUT_BODY = /* wgsl */ `
writeStatistics(index, loadCompressedSummary(index));
`;

export const BLOCK_COMPRESSED_BILINEAR_DECLARATIONS = /* wgsl */ `
${READ_COMPRESSED_CELL_WGSL}
${BLEND_COMPRESSED_VALUES_WGSL}
${IS_FINITE_VALUE_WGSL}
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override PIXEL_CENTER_SHIFT: f32;

fn blendBilinearTaps(first: CompressedCell, second: CompressedCell, fraction: f32) -> CompressedCell {
  if (first.validity == 0u || second.validity == 0u) {
    return CompressedCell(${COMPRESSION_NODATA}, ${COMPRESSION_NODATA}, 0u);
  }
  return CompressedCell(
    blendCompressedValues(first.valueBits, second.valueBits, 1.0 - fraction, fraction),
    max(first.errorBits, second.errorBits),
    1u
  );
}

fn readBilinearRow(column: u32, row: u32, columnFraction: f32) -> CompressedCell {
  let first = readCompressedCell(column, row);
  if (columnFraction == 0.0) { return first; }
  return blendBilinearTaps(first, readCompressedCell(column + 1u, row), columnFraction);
}

fn readBilinearPoint(position: vec2f) -> CompressedCell {
  let invalid = CompressedCell(${COMPRESSION_NODATA}, ${COMPRESSION_NODATA}, 0u);
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return invalid; }
  let world = position - vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let columnX = parameters[parametersOffset + 2u];
  let rowX = parameters[parametersOffset + 3u];
  let columnY = parameters[parametersOffset + 4u];
  let rowY = parameters[parametersOffset + 5u];
  let determinant = parameters[parametersOffset + 6u];
  if (determinant == 0.0 || !isFiniteValue(determinant)) { return invalid; }
  let affinePixel = vec2f(rowY * world.x - rowX * world.y, columnX * world.y - columnY * world.x) /
    determinant;
  let firstCorner = vec2f(PIXEL_CENTER_SHIFT - 0.5);
  let lastCorner = firstCorner + vec2f(f32(RASTER_WIDTH), f32(RASTER_HEIGHT));
  if (!isFiniteValue(affinePixel.x) || !isFiniteValue(affinePixel.y) ||
      any(affinePixel < firstCorner) || any(affinePixel > lastCorner)) {
    return invalid;
  }
  let lastCenter = vec2f(f32(RASTER_WIDTH - 1u), f32(RASTER_HEIGHT - 1u));
  let pixel = clamp(affinePixel - vec2f(PIXEL_CENTER_SHIFT), vec2f(0.0), lastCenter);
  let foot = floor(pixel);
  let column = u32(foot.x);
  let row = u32(foot.y);
  let fraction = pixel - foot;
  let first = readBilinearRow(column, row, fraction.x);
  if (fraction.y == 0.0) { return first; }
  return blendBilinearTaps(first, readBilinearRow(column, row + 1u, fraction.x), fraction.y);
}
`;

export const BLOCK_COMPRESSED_BILINEAR_BODY = /* wgsl */ `
let base = positionsOffset + 2u * index;
let result = readBilinearPoint(vec2f(positions[base], positions[base + 1u]));
values[valuesOffset + index] = select(${COMPRESSION_NODATA}, result.valueBits, result.validity != 0u);
maximumError[maximumErrorOffset + index] = select(${COMPRESSION_NODATA}, result.errorBits, result.validity != 0u);
validity[validityOffset + index] = result.validity;
`;
