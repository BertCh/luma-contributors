// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TRAJECTORY_SATURATED_COUNT_WGSL} from '../trajectory-analysis/trajectory-counts-wgsl';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TIME_WORDS_WGSL} from '../../dataframe-analysis/time-window-filter/time-words';
import {getTimestampSourceWGSL} from '../trajectory-analysis/trajectory-common';
import {TRAJECTORY_WORD_GAP_WGSL} from '../trajectory-analysis/trajectory-word-gap-wgsl';
import {TRAJECTORY_CIRCLE_INTERVAL_WGSL} from './trajectory-circle-interval-wgsl';
import {
  getTrajectoryTimestampOrderWGSL,
  getWideTrajectoryTimeWGSL,
  TRAJECTORY_OVERLAP_POSITION_WGSL
} from './trajectory-overlap-clock-wgsl';

const OPERATION = 'GPUTrajectoryClosestApproach';

/** u32 words per segment record: box `x0, y0, t0, x1, y1, t1` (f32 bits), track, track first row. @internal */
export const CLOSEST_APPROACH_SEGMENT_WORDS = 8;
/** u32 words per cell entry: segment row and the cell's `x, y, t` coordinates (i32 bits). @internal */
export const CLOSEST_APPROACH_ENTRY_WORDS = 4;
/** u32 words per hit: two tracks, then five f32 values stored as bits. @internal */
export const CLOSEST_APPROACH_HIT_WORDS = 7;
/** Sorted f32 hit values: enter, exit, minimum distance, closest time, recovered duration (-1 on the ordinary route). @internal */
export const CLOSEST_APPROACH_HIT_VALUE_WORDS = CLOSEST_APPROACH_HIT_WORDS - 2;
/** Largest number of space-time cells one segment may cover; more raises `entryOverflow`. @internal */
export const CLOSEST_APPROACH_MAXIMUM_CELLS_PER_SEGMENT = 4096;

/** Sizes shared by the closest-approach kernels. @internal */
export type ClosestApproachShape = {
  rowCount: number;
  trackCount: number;
  cellSize: number;
  timeCellSize: number;
  entryCapacity: number;
  hitCapacity: number;
  pairCapacity: number;
  isWordMode: boolean;
};

/** State words: `[hit count, entry total, entry overflow flag]`. @internal */
export const CLOSEST_APPROACH_STATE_WORDS = 3;

function getShapeConstants(shape: ClosestApproachShape): string {
  return `const ROW_COUNT: u32 = ${shape.rowCount}u;
const TRACK_COUNT: u32 = ${shape.trackCount}u;
const CELL_SIZE: f32 = ${getWGSLFloatLiteral(shape.cellSize)};
const TIME_CELL_SIZE: f32 = ${getWGSLFloatLiteral(shape.timeCellSize)};
const ENTRY_CAPACITY: u32 = ${shape.entryCapacity}u;
const HIT_CAPACITY: u32 = ${shape.hitCapacity}u;
const PAIR_CAPACITY: u32 = ${shape.pairCapacity}u;
const SEGMENT_WORDS: u32 = ${CLOSEST_APPROACH_SEGMENT_WORDS}u;
const ENTRY_WORDS: u32 = ${CLOSEST_APPROACH_ENTRY_WORDS}u;
const HIT_WORDS: u32 = ${CLOSEST_APPROACH_HIT_WORDS}u;
const HIT_VALUE_WORDS: u32 = ${CLOSEST_APPROACH_HIT_VALUE_WORDS}u;
const MAXIMUM_CELLS_PER_SEGMENT: u32 = ${CLOSEST_APPROACH_MAXIMUM_CELLS_PER_SEGMENT}u;
const NONE: u32 = 0xffffffffu;
// Cell coordinates are clamped to +-2^30 so ordered differences fit in u32.
const CELL_LIMIT: f32 = 1073741824.0;
fn getCellCoordinate(value: f32, size: f32) -> i32 {
  return i32(clamp(floor(value / size), -CELL_LIMIT, CELL_LIMIT));
}
// Hash of a space-time cell. Different cells may share a hash; every user compares coordinates.
fn getCellHash(cell: vec3<i32>) -> u32 {
  return (bitcast<u32>(cell.x) * 73856093u) ^ (bitcast<u32>(cell.y) * 19349663u) ^
    (bitcast<u32>(cell.z) * 83492791u);
}`;
}

const CELL_EXTENT_WGSL = /* wgsl */ `
fn getCellExtent(first: i32, last: i32) -> u32 {
  // Ordered coordinates can be 2^31 apart. Subtract as u32 before adding the inclusive cell.
  let difference = bitcast<u32>(last) - bitcast<u32>(first);
  if (difference >= MAXIMUM_CELLS_PER_SEGMENT) { return 0u; }
  return difference + 1u;
}
fn getCellExtents(firstCell: vec3<i32>, lastCell: vec3<i32>) -> vec3<u32> {
  return vec3<u32>(getCellExtent(firstCell.x, lastCell.x), getCellExtent(firstCell.y, lastCell.y),
    getCellExtent(firstCell.z, lastCell.z));
}
`;

function getTimestampBinding(
  timestamps: GraphDataView<'float32'> | GraphDataView<'uint32x2'>,
  isWordMode: boolean
): WGSLKernelBinding {
  return {name: 'timestamps', view: timestamps, type: isWordMode ? 'u32' : 'f32', access: 'read'};
}

/**
 * Per row: the segment to the next row of the same track as a padded space-time box (`x`, `y`
 * expanded by half the distance, so two segments within the distance at one instant have
 * overlapping boxes; time relative to row 0, padded for f32 rounding) and the number of cells it
 * covers. Rows that start no segment (last row of a track, an invalid track, a non-finite position,
 * a zero or negative duration, a segment longer than the optional `maximumGap`) and segments over
 * the per-segment cell cap get 0 cells; the cap raises the entry overflow word. @internal
 */
export function createClosestApproachSegmentsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    positions: GraphDataView<'float32x2'>;
    timestamps: GraphDataView<'float32'> | GraphDataView<'uint32x2'>;
    trackOffsets: GraphDataView<'uint32'>;
    trackValid?: GraphDataView<'uint32'>;
    distance: GraphDataView<'float32'>;
    /** Rows skipped as a data gap or an invalid track; replaces `trackValid` when present. */
    rowSkip?: GraphDataView<'uint32'>;
    segmentRecords: GraphDataView<'uint32'>;
    segmentCounts: GraphDataView<'uint32'>;
    state: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const {shape} = props;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `${shape.isWordMode ? 'segments-words' : 'segments'}${props.trackValid ? '-valid' : ''}${props.rowSkip ? '-gap' : ''}`,
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      getTimestampBinding(props.timestamps, shape.isWordMode),
      {name: 'trackOffsets', view: props.trackOffsets, type: 'u32', access: 'read'},
      ...(props.trackValid && !props.rowSkip
        ? [
            {
              name: 'trackValid',
              view: props.trackValid,
              type: 'u32' as const,
              access: 'read' as const
            }
          ]
        : []),
      ...(props.rowSkip
        ? [
            {
              name: 'rowSkip',
              view: props.rowSkip,
              type: 'u32' as const,
              access: 'read' as const
            }
          ]
        : []),
      {name: 'distance', view: props.distance, type: 'f32', access: 'read'},
      {name: 'segmentRecords', view: props.segmentRecords, type: 'u32', access: 'read_write'},
      {name: 'segmentCounts', view: props.segmentCounts, type: 'u32', access: 'read_write'},
      {name: 'state', view: props.state, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: shape.rowCount,
    declarations: `${getShapeConstants(shape)}
${CELL_EXTENT_WGSL}
${getTimestampSourceWGSL(shape.isWordMode)}
${getTrajectoryTimestampOrderWGSL(shape.isWordMode)}
fn findTrack(row: u32) -> u32 {
  if (row < trackOffsets[trackOffsetsOffset] || row >= trackOffsets[trackOffsetsOffset + TRACK_COUNT]) {
    return NONE;
  }
  var low = 0u;
  var high = TRACK_COUNT;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (trackOffsets[trackOffsetsOffset + middle] > row) { high = middle; } else { low = middle + 1u; }
  }
  return low - 1u;
}
fn isFiniteNumber(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}`,
    body: `segmentCounts[segmentCountsOffset + index] = 0u;
  let base = segmentRecordsOffset + index * SEGMENT_WORDS;
  segmentRecords[base + 6u] = NONE;
  let track = findTrack(index);
  if (track == NONE || index + 1u >= trackOffsets[trackOffsetsOffset + track + 1u]) { return; }
  ${
    props.rowSkip
      ? 'if (rowSkip[rowSkipOffset + index] != 0u) { return; }'
      : props.trackValid
        ? 'if (trackValid[trackValidOffset + track] == 0u) { return; }'
        : ''
  }
  let radius = distance[distanceOffset];
  if (!(isFiniteNumber(radius) && radius >= 0.0)) { return; }
  let start = vec2<f32>(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  let end = vec2<f32>(positions[positionsOffset + index * 2u + 2u], positions[positionsOffset + index * 2u + 3u]);
  if (!(isFiniteNumber(start.x) && isFiniteNumber(start.y) && isFiniteNumber(end.x) && isFiniteNumber(end.y))) {
    return;
  }
  if (!isIntervalTimestampFinite(index) || !isIntervalTimestampFinite(index + 1u) ||
      !intervalTimestampPrecedes(index, index + 1u)) { return; }
  // Saturation is monotone and only coarsens the broad phase. It also keeps the pad from
  // producing Inf - Inf for segments entirely beyond the finite range relative to row 0.
  let startTime = clamp(rowTimeDifference(index, 0u), -3.402823466e+38, 3.402823466e+38);
  let endTime = clamp(rowTimeDifference(index + 1u, 0u), -3.402823466e+38, 3.402823466e+38);
  // Half the distance on each box (plus a relative margin for the f32 corners); the time pad
  // covers the rounding of times measured from row 0 (two roundings of 2^-24 relative).
  let halfDistance = 0.5 * radius;
  let spatialPad = halfDistance + 1.0e-6 * max(max(abs(start.x), abs(end.x)), max(abs(start.y), abs(end.y)));
  let minimum = min(start, end) - vec2<f32>(spatialPad);
  let maximum = max(start, end) + vec2<f32>(spatialPad);
  let timePad = 1.0e-6 * max(abs(startTime), abs(endTime)) + 1.0e-6 * TIME_CELL_SIZE;
  let minimumTime = min(startTime, endTime) - timePad;
  let maximumTime = max(startTime, endTime) + timePad;
  let firstCell = vec3<i32>(getCellCoordinate(minimum.x, CELL_SIZE), getCellCoordinate(minimum.y, CELL_SIZE),
    getCellCoordinate(minimumTime, TIME_CELL_SIZE));
  let lastCell = vec3<i32>(getCellCoordinate(maximum.x, CELL_SIZE), getCellCoordinate(maximum.y, CELL_SIZE),
    getCellCoordinate(maximumTime, TIME_CELL_SIZE));
  let extent = getCellExtents(firstCell, lastCell);
  if (any(extent == vec3<u32>(0u)) || extent.x > MAXIMUM_CELLS_PER_SEGMENT / extent.y) {
    atomicStore(&state[stateOffset + 2u], 1u);
    return;
  }
  let spatialCount = extent.x * extent.y;
  if (spatialCount > MAXIMUM_CELLS_PER_SEGMENT / extent.z) {
    atomicStore(&state[stateOffset + 2u], 1u);
    return;
  }
  let cellCount = spatialCount * extent.z;
  segmentRecords[base] = bitcast<u32>(minimum.x);
  segmentRecords[base + 1u] = bitcast<u32>(minimum.y);
  segmentRecords[base + 2u] = bitcast<u32>(minimumTime);
  segmentRecords[base + 3u] = bitcast<u32>(maximum.x);
  segmentRecords[base + 4u] = bitcast<u32>(maximum.y);
  segmentRecords[base + 5u] = bitcast<u32>(maximumTime);
  segmentRecords[base + 6u] = track;
  segmentRecords[base + 7u] = trackOffsets[trackOffsetsOffset + track];
  segmentCounts[segmentCountsOffset + index] = cellCount;`
  });
}

/**
 * Per-row skip flags of the segments pass: 1 for a data gap (the segment starting at the row is
 * longer than `maximumGap`) or an invalid track. A separate pass keeps the segments kernel inside
 * the core binding limit while still skipping before the per-segment cell cap. @internal
 */
export function createClosestApproachRowSkipNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    timestamps: GraphDataView<'float32'> | GraphDataView<'uint32x2'>;
    trackOffsets: GraphDataView<'uint32'>;
    trackValid?: GraphDataView<'uint32'>;
    maximumGap: GraphDataView<'float32'>;
    rowSkip: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const {shape} = props;
  const bindings: WGSLKernelBinding[] = [
    getTimestampBinding(props.timestamps, shape.isWordMode),
    {name: 'trackOffsets', view: props.trackOffsets, type: 'u32', access: 'read'},
    // Read the float32 view's bytes directly in word mode, including positive subnormals.
    {
      name: 'maximumGap',
      view: props.maximumGap,
      type: shape.isWordMode ? 'u32' : 'f32',
      access: 'read'
    },
    {name: 'rowSkip', view: props.rowSkip, type: 'u32', access: 'read_write'}
  ];
  if (props.trackValid) {
    bindings.push({name: 'trackValid', view: props.trackValid, type: 'u32', access: 'read'});
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `row-skip${shape.isWordMode ? '-words' : ''}${props.trackValid ? '-valid' : ''}`,
    bindings,
    invocationCount: shape.rowCount,
    declarations: `${getShapeConstants(shape)}
${
  shape.isWordMode
    ? `${TIME_WORDS_WGSL}${getTrajectoryTimestampOrderWGSL(true)}${TRAJECTORY_WORD_GAP_WGSL}`
    : getTimestampSourceWGSL(false)
}
fn findTrack(row: u32) -> u32 {
  if (row < trackOffsets[trackOffsetsOffset] || row >= trackOffsets[trackOffsetsOffset + TRACK_COUNT]) {
    return NONE;
  }
  var low = 0u;
  var high = TRACK_COUNT;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (trackOffsets[trackOffsetsOffset + middle] > row) { high = middle; } else { low = middle + 1u; }
  }
  return low - 1u;
}`,
    body: `rowSkip[rowSkipOffset + index] = 1u;
  let track = findTrack(index);
  if (track == NONE || index + 1u >= trackOffsets[trackOffsetsOffset + track + 1u]) { return; }
  ${props.trackValid ? 'if (trackValid[trackValidOffset + track] == 0u) { return; }' : ''}
  let gapLimit = maximumGap[maximumGapOffset];
  // A segment longer than the limit is a data gap, not linear motion; equal is still a segment.
  ${
    shape.isWordMode
      ? 'if (exceedsTrajectoryWordGap(getIntervalTimestampWords(index), getIntervalTimestampWords(index + 1u), gapLimit)) { return; }'
      : 'if (gapLimit > 0.0 && rowTimeDifference(index + 1u, index) > gapLimit) { return; }'
  }
  rowSkip[rowSkipOffset + index] = 0u;`
  });
}

/** Writes the sentinel key `0xffffffff` and the identity value of every entry slot. @internal */
export function createClosestApproachEntryClearNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    entryKeys: GraphDataView<'uint32'>;
    entryIdentity: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'entry-clear',
    bindings: [
      {name: 'entryKeys', view: props.entryKeys, type: 'u32', access: 'read_write'},
      {name: 'entryIdentity', view: props.entryIdentity, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.entryKeys.length,
    body: `entryKeys[entryKeysOffset + index] = 0xffffffffu;
  entryIdentity[entryIdentityOffset + index] = index;`
  });
}

/** Per segment: one `(cell hash, segment, cell)` entry per covered cell, up to the entry capacity. @internal */
export function createClosestApproachEntriesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    segmentRecords: GraphDataView<'uint32'>;
    segmentCounts: GraphDataView<'uint32'>;
    segmentStarts: GraphDataView<'uint32'>;
    entryKeys: GraphDataView<'uint32'>;
    entryRecords: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'entries',
    bindings: [
      {name: 'segmentRecords', view: props.segmentRecords, type: 'u32', access: 'read'},
      {name: 'segmentCounts', view: props.segmentCounts, type: 'u32', access: 'read'},
      {name: 'segmentStarts', view: props.segmentStarts, type: 'u32', access: 'read'},
      {name: 'entryKeys', view: props.entryKeys, type: 'u32', access: 'read_write'},
      {name: 'entryRecords', view: props.entryRecords, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.shape.rowCount,
    declarations: `${getShapeConstants(props.shape)}
${CELL_EXTENT_WGSL}`,
    body: `let count = segmentCounts[segmentCountsOffset + index];
  let start = segmentStarts[segmentStartsOffset + index];
  if (count == 0u || start >= ENTRY_CAPACITY) { return; }
  // Bound the number of writes before adding the offset. The scan saturates later starts.
  let retainedCount = min(count, ENTRY_CAPACITY - start);
  let base = segmentRecordsOffset + index * SEGMENT_WORDS;
  let firstCell = vec3<i32>(
    getCellCoordinate(bitcast<f32>(segmentRecords[base]), CELL_SIZE),
    getCellCoordinate(bitcast<f32>(segmentRecords[base + 1u]), CELL_SIZE),
    getCellCoordinate(bitcast<f32>(segmentRecords[base + 2u]), TIME_CELL_SIZE));
  let lastCell = vec3<i32>(
    getCellCoordinate(bitcast<f32>(segmentRecords[base + 3u]), CELL_SIZE),
    getCellCoordinate(bitcast<f32>(segmentRecords[base + 4u]), CELL_SIZE),
    getCellCoordinate(bitcast<f32>(segmentRecords[base + 5u]), TIME_CELL_SIZE));
  let extent = getCellExtents(firstCell, lastCell);
  for (var cellIndex = 0u; cellIndex < retainedCount; cellIndex++) {
    let slot = start + cellIndex;
    let offset = vec3<u32>(cellIndex % extent.x, (cellIndex / extent.x) % extent.y, cellIndex / (extent.x * extent.y));
    let cell = firstCell + vec3<i32>(offset);
    entryKeys[entryKeysOffset + slot] = getCellHash(cell);
    let entry = entryRecordsOffset + slot * ENTRY_WORDS;
    entryRecords[entry] = index;
    entryRecords[entry + 1u] = bitcast<u32>(cell.x);
    entryRecords[entry + 2u] = bitcast<u32>(cell.y);
    entryRecords[entry + 3u] = bitcast<u32>(cell.z);
  }`
  });
}

/**
 * Per cell entry in hash order: tests every later entry of the same hash run that is in the same
 * cell and belongs to another track. A segment pair is tested once, in the cell holding the minimum
 * corner of the intersection of the two boxes (both segments have an entry there). Inside the
 * common time interval both positions are linear, so the separation is `D + V tau` and the squared
 * distance is the quadratic `|V|^2 tau^2 + 2 (D . V) tau + |D|^2`: the closest approach is at
 * `tau = -(D . V) / |V|^2` clamped to the interval, and the time within the distance is the
 * interval between the roots of `quadratic - distance^2`, clamped (MobilityDB `tdwithin`). Times
 * are intersected in their source encoding and reported relative to the first sample of the lower
 * track. Ill-scaled cases recover geometry and duration on a clock local to the overlap boundary.
 * @internal
 */
export function createClosestApproachPairsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    sortedEntries: GraphDataView<'uint32'>;
    entryRecords: GraphDataView<'uint32'>;
    segmentRecords: GraphDataView<'uint32'>;
    positions: GraphDataView<'float32x2'>;
    timestamps: GraphDataView<'float32'> | GraphDataView<'uint32x2'>;
    distance: GraphDataView<'float32'>;
    state: GraphDataView<'uint32'>;
    hits: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const {shape} = props;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: shape.isWordMode ? 'pairs-words' : 'pairs',
    bindings: [
      {name: 'sortedEntries', view: props.sortedEntries, type: 'u32', access: 'read'},
      {name: 'entryRecords', view: props.entryRecords, type: 'u32', access: 'read'},
      {name: 'segmentRecords', view: props.segmentRecords, type: 'u32', access: 'read'},
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      getTimestampBinding(props.timestamps, shape.isWordMode),
      {name: 'distance', view: props.distance, type: 'f32', access: 'read'},
      {name: 'state', view: props.state, type: 'atomic<u32>', access: 'read_write'},
      {name: 'hits', view: props.hits, type: 'u32', access: 'read_write'}
    ],
    invocationCount: shape.entryCapacity,
    declarations: `${TRAJECTORY_SATURATED_COUNT_WGSL}
${getShapeConstants(shape)}
${getTimestampSourceWGSL(shape.isWordMode)}
${getTrajectoryTimestampOrderWGSL(shape.isWordMode)}
${TRAJECTORY_CIRCLE_INTERVAL_WGSL}
${getWideTrajectoryTimeWGSL(shape.isWordMode ? 'words' : 'float32', 'getIntervalTimestampWords')}
${TRAJECTORY_OVERLAP_POSITION_WGSL}
// Leave two significand bits of headroom before a difference or publication can swallow a span.
const CLOCK_RESOLUTION_RATIO: f32 = 4194304.0;
fn getEntryCell(entry: u32) -> vec3<i32> {
  let base = entryRecordsOffset + entry * ENTRY_WORDS;
  return vec3<i32>(bitcast<i32>(entryRecords[base + 1u]), bitcast<i32>(entryRecords[base + 2u]),
    bitcast<i32>(entryRecords[base + 3u]));
}
fn getBoxMinimum(segment: u32) -> vec3<f32> {
  let base = segmentRecordsOffset + segment * SEGMENT_WORDS;
  return vec3<f32>(bitcast<f32>(segmentRecords[base]), bitcast<f32>(segmentRecords[base + 1u]),
    bitcast<f32>(segmentRecords[base + 2u]));
}
fn getBoxMaximum(segment: u32) -> vec3<f32> {
  let base = segmentRecordsOffset + segment * SEGMENT_WORDS;
  return vec3<f32>(bitcast<f32>(segmentRecords[base + 3u]), bitcast<f32>(segmentRecords[base + 4u]),
    bitcast<f32>(segmentRecords[base + 5u]));
}
fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
}
// Position of segment row 'row' at time 'time' measured from row 'origin'.
fn getSegmentPosition(row: u32, origin: u32, time: f32) -> vec2<f32> {
  let startTime = rowTimeDifference(row, origin);
  let duration = rowTimeDifference(row + 1u, row);
  let fraction = clamp((time - startTime) / duration, 0.0, 1.0);
  return mix(getPosition(row), getPosition(row + 1u), fraction);
}
fn publishSegmentHit(low: u32, high: u32, values: vec4<f32>, duration: f32) {
  let slot = reserveTrajectoryCount();
  if (slot >= HIT_CAPACITY) { return; }
  let hit = hitsOffset + slot * HIT_WORDS;
  hits[hit] = segmentRecords[segmentRecordsOffset + low * SEGMENT_WORDS + 6u];
  hits[hit + 1u] = segmentRecords[segmentRecordsOffset + high * SEGMENT_WORDS + 6u];
  hits[hit + 2u] = bitcast<u32>(values.x);
  hits[hit + 3u] = bitcast<u32>(values.y);
  hits[hit + 4u] = bitcast<u32>(values.z);
  hits[hit + 5u] = bitcast<u32>(values.w);
  hits[hit + 6u] = bitcast<u32>(duration);
}
fn recoverSegmentHit(low: u32, high: u32, start: u32, end: u32, trackStart: u32, radius: f32) {
  let lowSpan = getWideTrajectoryTimeDifference(low + 1u, low);
  let highSpan = getWideTrajectoryTimeDifference(high + 1u, high);
  let denominator = multiplyIntervalNumbers(lowSpan, highSpan);
  let result = recoverTrajectoryCircle(getOverlapSeparation(low, high, start, lowSpan, highSpan),
    getOverlapSeparation(low, high, end, lowSpan, highSpan), denominator, radius,
    getWideTrajectoryTimeDifference(end, start));
  if (result.hit == 0u) { return; }
  let base = getWideTrajectoryTimeDifference(start, trackStart);
  let entry = max(addIntervalClock(base, result.enter), 0.0);
  var closest = addIntervalClock(base, result.closest);
  if (result.closestAtEnd != 0u) {
    closest = addIntervalClock(getWideTrajectoryTimeDifference(end, trackStart), PlanarDistanceValue(0.0, 0));
  }
  publishSegmentHit(low, high, vec4<f32>(entry, entry, convertPlanarDistanceValue(result.minimum), max(closest, 0.0)),
    convertPlanarDistanceValue(result.duration));
}
fn needsSegmentPositionRecovery(row: u32, start: u32, end: u32, radius: f32) -> bool {
  let interiorStart = intervalTimestampPrecedes(row, start) && intervalTimestampPrecedes(start, row + 1u);
  let interiorEnd = intervalTimestampPrecedes(row, end) && intervalTimestampPrecedes(end, row + 1u);
  if (!(interiorStart || interiorEnd)) { return false; }
  let first = getPosition(row);
  let next = getPosition(row + 1u);
  let magnitude = max(abs(first), abs(next));
  // Allow for several float32 roundings in an interior mix. At a fix there is no such error.
  let error = magnitude * 9.5367431640625e-7;
  return (first.x != next.x && error.x >= radius) ||
    (first.y != next.y && error.y >= radius);
}
// Tests segments 'first' and 'second' of different tracks and appends a hit when they come within
// the distance during their common time interval.
fn testSegments(first: u32, second: u32, radius: f32) {
  let firstTrack = segmentRecords[segmentRecordsOffset + first * SEGMENT_WORDS + 6u];
  let secondTrack = segmentRecords[segmentRecordsOffset + second * SEGMENT_WORDS + 6u];
  let lowIsFirst = firstTrack < secondTrack;
  let low = select(second, first, lowIsFirst);
  let high = select(first, second, lowIsFirst);
  let start = select(low, high, intervalTimestampPrecedes(low, high));
  let end = select(low + 1u, high + 1u, intervalTimestampPrecedes(high + 1u, low + 1u));
  if (intervalTimestampPrecedes(end, start)) { return; }
  let lowFirstRow = segmentRecords[segmentRecordsOffset + low * SEGMENT_WORDS + 7u];
  let directSpan = rowTimeDifference(end, start);
  let directBase = rowTimeDifference(start, lowFirstRow);
  // Retain the ordinary rebase and arithmetic where it resolves the overlap, interpolation
  // and publication. The raw timestamp rows decide admission on both paths.
  let lowEnd = rowTimeDifference(low + 1u, low);
  let highStart = rowTimeDifference(high, low);
  let highEnd = rowTimeDifference(high + 1u, low);
  let commonStart = select(0.0, highStart, start == high);
  let commonEnd = select(lowEnd, highEnd, end == high + 1u);
  let span = commonEnd - commonStart;
  let base = rowTimeDifference(low, lowFirstRow) + commonStart;
  let clockExtent = max(max(abs(highStart), abs(highEnd)),
    max(max(lowEnd, rowTimeDifference(high + 1u, high)), abs(base)));
  let motion = max(getTrajectoryIntervalExtent(getPosition(low + 1u) - getPosition(low)),
    getTrajectoryIntervalExtent(getPosition(high + 1u) - getPosition(high)));
  if (!isTrajectoryIntervalFinite(clockExtent) || !isTrajectoryIntervalFinite(span) ||
      (span <= 0.0 && intervalTimestampPrecedes(start, end)) ||
      (directSpan > 0.0 && clockExtent >= CLOCK_RESOLUTION_RATIO * directSpan) ||
      span != directSpan || base != directBase ||
      !isTrajectoryIntervalFinite(motion) ||
      needsSegmentPositionRecovery(low, start, end, radius) ||
      needsSegmentPositionRecovery(high, start, end, radius)) {
    recoverSegmentHit(low, high, start, end, lowFirstRow, radius);
    return;
  }
  let separationStart = getSegmentPosition(high, low, commonStart) - getSegmentPosition(low, low, commonStart);
  let separationEnd = getSegmentPosition(high, low, commonEnd) - getSegmentPosition(low, low, commonEnd);
  let extent = max(getTrajectoryIntervalExtent(separationStart), getTrajectoryIntervalExtent(separationEnd));
  if (needsTrajectoryCircleRecovery(extent, motion, radius) ||
      (motion > 0.0 && (span > 1.152921504606847e+18 || (span > 0.0 && span < 8.673617379884035e-19)))) {
    recoverSegmentHit(low, high, start, end, lowFirstRow, radius);
    return;
  }
  var velocity = vec2<f32>(0.0);
  if (span > 0.0) { velocity = (separationEnd - separationStart) / span; }
  let a = dot(velocity, velocity);
  let b = dot(separationStart, velocity);
  let radiusSquared = radius * radius;
  let c = dot(separationStart, separationStart) - radiusSquared;
  if (!isTrajectoryIntervalFinite(a) || !isTrajectoryIntervalFinite(b) || !isTrajectoryIntervalFinite(c) ||
      (a == 0.0 && (isTrajectoryRadiusAmbiguous(c, radiusSquared) ||
        (span > 0.0 && any(separationStart != separationEnd))))) {
    recoverSegmentHit(low, high, start, end, lowFirstRow, radius);
    return;
  }
  var enter = 0.0;
  var exit = span;
  var closest = 0.0;
  if (a > 0.0) {
    closest = clamp(-b / a, 0.0, span);
    let discriminant = b * b - a * c;
    if (isTrajectoryDiscriminantAmbiguous(discriminant, b * b, a * c)) {
      recoverSegmentHit(low, high, start, end, lowFirstRow, radius);
      return;
    }
    if (discriminant < 0.0) { return; }
    let root = sqrt(discriminant);
    enter = max((-b - root) / a, 0.0);
    exit = min((-b + root) / a, span);
    if (enter > exit) { return; }
  } else if (c > 0.0) {
    return;
  }
  if (exit > enter && base >= CLOCK_RESOLUTION_RATIO * (exit - enter)) {
    recoverSegmentHit(low, high, start, end, lowFirstRow, radius);
    return;
  }
  let nearest = separationStart + velocity * closest;
  publishSegmentHit(low, high, vec4<f32>(max(base + enter, 0.0), max(base + exit, 0.0),
    length(nearest), max(base + closest, 0.0)), -1.0);
}`,
    body: `let entryTotal = min(atomicLoad(&state[stateOffset + 1u]), ENTRY_CAPACITY);
  if (index >= entryTotal) { return; }
  let radius = distance[distanceOffset];
  let entry = sortedEntries[sortedEntriesOffset + index];
  let cell = getEntryCell(entry);
  let hash = getCellHash(cell);
  let segment = entryRecords[entryRecordsOffset + entry * ENTRY_WORDS];
  let track = segmentRecords[segmentRecordsOffset + segment * SEGMENT_WORDS + 6u];
  let boxMinimum = getBoxMinimum(segment);
  let boxMaximum = getBoxMaximum(segment);
  for (var next = index + 1u; next < entryTotal; next++) {
    let other = sortedEntries[sortedEntriesOffset + next];
    let otherCell = getEntryCell(other);
    if (getCellHash(otherCell) != hash) { break; }
    if (any(otherCell != cell)) { continue; }
    let otherSegment = entryRecords[entryRecordsOffset + other * ENTRY_WORDS];
    if (segmentRecords[segmentRecordsOffset + otherSegment * SEGMENT_WORDS + 6u] == track) { continue; }
    let corner = max(boxMinimum, getBoxMinimum(otherSegment));
    let farCorner = min(boxMaximum, getBoxMaximum(otherSegment));
    if (any(corner > farCorner)) { continue; }
    let referenceCell = vec3<i32>(getCellCoordinate(corner.x, CELL_SIZE), getCellCoordinate(corner.y, CELL_SIZE),
      getCellCoordinate(corner.z, TIME_CELL_SIZE));
    if (any(referenceCell != cell)) { continue; }
    testSegments(segment, otherSegment, radius);
  }`
  });
}

/**
 * Sort keys of the stable hit chain: enter time, then high track, then low track, giving
 * `(low, high, enter)` order. Slots at and after the hit count sort last. @internal
 */
export function createClosestApproachSortKeyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    variant: 'enter' | 'high' | 'low';
    state: GraphDataView<'uint32'>;
    hits: GraphDataView<'uint32'>;
    /** Previous sort order; absent for the first (enter) pass, which writes the identity. */
    order?: GraphDataView<'uint32'>;
    identity?: GraphDataView<'uint32'>;
    keys: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const word = props.variant === 'enter' ? 2 : props.variant === 'high' ? 1 : 0;
  const sentinel = props.variant === 'low' ? 'TRACK_COUNT' : '0u';
  const bindings: WGSLKernelBinding[] = [
    {name: 'state', view: props.state, type: 'u32', access: 'read'},
    {name: 'hits', view: props.hits, type: 'u32', access: 'read'}
  ];
  if (props.order) {
    bindings.push({name: 'order', view: props.order, type: 'u32', access: 'read'});
  }
  if (props.identity) {
    bindings.push({name: 'identity', view: props.identity, type: 'u32', access: 'read_write'});
  }
  bindings.push({name: 'keys', view: props.keys, type: 'u32', access: 'read_write'});
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: `sort-key-${props.variant}`,
    bindings,
    invocationCount: props.shape.hitCapacity,
    declarations: getShapeConstants(props.shape),
    body: `let activeCount = min(state[stateOffset], HIT_CAPACITY);
  ${props.identity ? 'identity[identityOffset + index] = index;' : ''}
  let slot = ${props.order ? 'order[orderOffset + index]' : 'index'};
  keys[keysOffset + index] = select(${sentinel}, hits[hitsOffset + slot * HIT_WORDS + ${word}u], slot < activeCount);`
  });
}

/** Gathers the sorted hit columns. Slots at and after the hit count get sentinels. @internal */
export function createClosestApproachSortedHitsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    state: GraphDataView<'uint32'>;
    order: GraphDataView<'uint32'>;
    hits: GraphDataView<'uint32'>;
    sortedHigh: GraphDataView<'uint32'>;
    sortedValues: GraphDataView<'float32'>;
    flags: GraphDataView<'uint32'>;
    rowIds: GraphDataView<'uint32'>;
    sortedLow: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: 'sorted-hits',
    bindings: [
      {name: 'state', view: props.state, type: 'u32', access: 'read'},
      {name: 'order', view: props.order, type: 'u32', access: 'read'},
      {name: 'hits', view: props.hits, type: 'u32', access: 'read'},
      {name: 'sortedLow', view: props.sortedLow, type: 'u32', access: 'read'},
      {name: 'sortedHigh', view: props.sortedHigh, type: 'u32', access: 'read_write'},
      {name: 'sortedValues', view: props.sortedValues, type: 'f32', access: 'read_write'},
      {name: 'flags', view: props.flags, type: 'u32', access: 'read_write'},
      {name: 'rowIds', view: props.rowIds, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.shape.hitCapacity,
    declarations: getShapeConstants(props.shape),
    body: `rowIds[rowIdsOffset + index] = index;
  let activeCount = min(state[stateOffset], HIT_CAPACITY);
  if (index >= activeCount) {
    sortedHigh[sortedHighOffset + index] = NONE;
    for (var word = 0u; word < HIT_VALUE_WORDS; word++) {
      sortedValues[sortedValuesOffset + index * HIT_VALUE_WORDS + word] = 0.0;
    }
    flags[flagsOffset + index] = 0u;
    return;
  }
  let hit = hitsOffset + order[orderOffset + index] * HIT_WORDS;
  let high = hits[hit + 1u];
  sortedHigh[sortedHighOffset + index] = high;
  for (var word = 0u; word < HIT_VALUE_WORDS; word++) {
    sortedValues[sortedValuesOffset + index * HIT_VALUE_WORDS + word] = bitcast<f32>(hits[hit + 2u + word]);
  }
  // The first hit of each (low, high) run starts a pair. The previous high is read from the hit
  // table, not from sortedHigh, which other invocations are writing.
  var isStart = index == 0u;
  if (!isStart) {
    let previous = hitsOffset + order[orderOffset + index - 1u] * HIT_WORDS;
    isStart = sortedLow[sortedLowOffset + index] != sortedLow[sortedLowOffset + index - 1u] ||
      hits[previous + 1u] != high;
  }
  flags[flagsOffset + index] = select(0u, 1u, isStart);`
  });
}

/** Per-pair output columns of {@link createClosestApproachReduceNodes}. @internal */
export type ClosestApproachPairColumns = {
  ids: GraphDataView<'uint32'>;
  partners?: GraphDataView<'uint32'>;
  minimumDistances?: GraphDataView<'float32'>;
  closestTimes?: GraphDataView<'float32'>;
  firstTimes?: GraphDataView<'float32'>;
  durations?: GraphDataView<'float32'>;
};

/**
 * Writes the per-pair columns from the sorted runs: ids and partners, then the minimum distance,
 * its time (ties to the earliest), the first enter time and the summed time within the distance
 * (the segment pairs of one track pair split time at sample instants, so their intervals only
 * share end points). Every slot is rewritten. @internal
 */
export function createClosestApproachReduceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    state: GraphDataView<'uint32'>;
    runStarts: GraphDataView<'uint32'>;
    runCount: GraphDataView<'uint32'>;
    sortedLow: GraphDataView<'uint32'>;
    sortedHigh: GraphDataView<'uint32'>;
    sortedValues: GraphDataView<'float32'>;
    columns: ClosestApproachPairColumns;
  }
): GPUCommandNode<Parameters>[] {
  const {columns} = props;
  const declarations = getShapeConstants(props.shape);
  const live = `let isLive = index < min(runCount[runCountOffset], PAIR_CAPACITY);
  let start = select(0u, runStarts[runStartsOffset + index], isLive);`;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-identity`,
      operation: OPERATION,
      variant: 'reduce-identity',
      bindings: [
        {name: 'runStarts', view: props.runStarts, type: 'u32', access: 'read'},
        {name: 'runCount', view: props.runCount, type: 'u32', access: 'read'},
        {name: 'sortedLow', view: props.sortedLow, type: 'u32', access: 'read'},
        {name: 'sortedHigh', view: props.sortedHigh, type: 'u32', access: 'read'},
        {name: 'ids', view: columns.ids, type: 'u32', access: 'read_write'},
        ...(columns.partners
          ? [
              {
                name: 'partners',
                view: columns.partners,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      invocationCount: props.shape.pairCapacity,
      declarations,
      body: `${live}
  ids[idsOffset + index] = select(NONE, sortedLow[sortedLowOffset + start], isLive);
  ${columns.partners ? 'partners[partnersOffset + index] = select(NONE, sortedHigh[sortedHighOffset + start], isLive);' : ''}`
    })
  ];
  const statistics = (
    [
      ['minimumDistances', columns.minimumDistances, 'minimumDistance'],
      ['closestTimes', columns.closestTimes, 'closestTime'],
      ['firstTimes', columns.firstTimes, 'firstTime'],
      ['durations', columns.durations, 'duration']
    ] as const
  ).filter(([, view]) => view);
  if (statistics.length > 0) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${props.id}-statistics`,
        operation: OPERATION,
        variant: `reduce-statistics-${statistics.map(([name]) => name).join('-')}`,
        bindings: [
          {name: 'state', view: props.state, type: 'u32', access: 'read'},
          {name: 'runStarts', view: props.runStarts, type: 'u32', access: 'read'},
          {name: 'runCount', view: props.runCount, type: 'u32', access: 'read'},
          {name: 'sortedValues', view: props.sortedValues, type: 'f32', access: 'read'},
          ...statistics.map(
            ([name, view]): WGSLKernelBinding => ({
              name,
              view: view as GraphDataView,
              type: 'f32',
              access: 'read_write'
            })
          )
        ],
        invocationCount: props.shape.pairCapacity,
        declarations,
        body: `${live}
  var end = start;
  if (isLive) {
    end = min(state[stateOffset], HIT_CAPACITY);
    // Compaction retains the boundary of the next run even when its output pair is omitted.
    if (index + 1u < runCount[runCountOffset]) { end = runStarts[runStartsOffset + index + 1u]; }
  }
  // Hits of one pair are in enter-time order.
  var firstTime = 0.0;
  var minimumDistance = 0.0;
  var closestTime = 0.0;
  var duration = 0.0;
  if (isLive) {
    firstTime = sortedValues[sortedValuesOffset + start * HIT_VALUE_WORDS];
    minimumDistance = 3.402823466e+38;
  }
  for (var hit = start; hit < end; hit++) {
    let base = sortedValuesOffset + hit * HIT_VALUE_WORDS;
    let hitDistance = sortedValues[base + 2u];
    let hitClosest = sortedValues[base + 3u];
    if (hitDistance < minimumDistance ||
        (hitDistance == minimumDistance && (hit == start || hitClosest < closestTime))) {
      minimumDistance = hitDistance;
      closestTime = hitClosest;
    }
    let recoveredDuration = sortedValues[base + 4u];
    duration = duration + select(sortedValues[base + 1u] - sortedValues[base], recoveredDuration,
      recoveredDuration >= 0.0);
  }
  ${statistics.map(([name, , value]) => `${name}[${name}Offset + index] = ${value};`).join('\n  ')}`
      })
    );
  }
  return nodes;
}

/** Writes the two status words: entry scratch overflow (or a segment over the cell cap) and hit scratch overflow. @internal */
export function createClosestApproachStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    shape: ClosestApproachShape;
    state: GraphDataView<'uint32'>;
    entryOverflow: GraphDataView<'uint32'>;
    hitOverflow: GraphDataView<'uint32'>;
    /** Optional: 1 when either overflow flag is 1. */
    candidateOverflow?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: OPERATION,
    variant: props.candidateOverflow ? 'status-candidate' : 'status',
    bindings: [
      {name: 'state', view: props.state, type: 'u32', access: 'read'},
      {name: 'entryOverflow', view: props.entryOverflow, type: 'u32', access: 'read_write'},
      {name: 'hitOverflow', view: props.hitOverflow, type: 'u32', access: 'read_write'},
      ...(props.candidateOverflow
        ? [
            {
              name: 'candidateOverflow',
              view: props.candidateOverflow,
              type: 'u32',
              access: 'read_write'
            } as const
          ]
        : [])
    ],
    invocationCount: 1,
    declarations: getShapeConstants(props.shape),
    body: `let entryOverflowed = state[stateOffset + 1u] > ENTRY_CAPACITY || state[stateOffset + 2u] != 0u;
  let hitOverflowed = state[stateOffset] > HIT_CAPACITY;
  entryOverflow[entryOverflowOffset] = select(0u, 1u, entryOverflowed);
  hitOverflow[hitOverflowOffset] = select(0u, 1u, hitOverflowed);${
    props.candidateOverflow
      ? `
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, entryOverflowed || hitOverflowed);`
      : ''
  }`
  });
}
