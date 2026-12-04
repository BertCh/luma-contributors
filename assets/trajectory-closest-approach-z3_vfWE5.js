import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./trajectory-counts-wgsl-CVOZcx6G.js";import{a as r,n as i,r as a}from"./trajectory-binding-validation-wnXxmVgH.js";import{c as o,d as s,n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./gpu-compaction-By9Qv3eQ.js";import{t as d}from"./gpu-sort-DJW-ayr2.js";import{r as f,s as p,t as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as g}from"./scan-total-B7xJNn_n.js";import{C as _,D as v,P as y,_ as b,j as x,w as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as C,s as w}from"./spatial-context-DmS4L1rK.js";import{t as T}from"./time-words-C7J95AWO.js";import{a as E,i as D,o as O,r as ee}from"./trajectory-common-pdQAJP1C.js";import{t as k}from"./trajectory-word-gap-wgsl-CRRBQJm3.js";import{i as A,n as j,r as M,t as N}from"./trajectory-overlap-clock-wgsl-Dk_RWBOD.js";import{n as P}from"./define-run-CmSjKmXo.js";import{z as F}from"./pointer-overlay-BrluZLp7.js";import{c as I,r as L}from"./text-fVlFSh6m.js";import{r as R,t as z}from"./fleet-Cm7PfbI5.js";import{n as B}from"./pair-links-DMOUX8BH.js";import{i as V,n as H,r as U,t as W}from"./track-lookup-BmWUBj6r.js";import{wa as te}from"./entry-preview-BpX85BBF.js";var G=`GPUTrajectoryClosestApproach`,ne=4096;function K(e){return`const ROW_COUNT: u32 = ${e.rowCount}u;
const TRACK_COUNT: u32 = ${e.trackCount}u;
const CELL_SIZE: f32 = ${h(e.cellSize)};
const TIME_CELL_SIZE: f32 = ${h(e.timeCellSize)};
const ENTRY_CAPACITY: u32 = ${e.entryCapacity}u;
const HIT_CAPACITY: u32 = ${e.hitCapacity}u;
const PAIR_CAPACITY: u32 = ${e.pairCapacity}u;
const SEGMENT_WORDS: u32 = 8u;
const ENTRY_WORDS: u32 = 4u;
const HIT_WORDS: u32 = 7u;
const HIT_VALUE_WORDS: u32 = 5u;
const MAXIMUM_CELLS_PER_SEGMENT: u32 = ${ne}u;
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
}`}var q=`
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
`;function J(e,t){return{name:`timestamps`,view:e,type:t?`u32`:`f32`,access:`read`}}function re(e,t){let{shape:n}=t;return p(e,{id:t.id,operation:G,variant:`${n.isWordMode?`segments-words`:`segments`}${t.trackValid?`-valid`:``}${t.rowSkip?`-gap`:``}`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},J(t.timestamps,n.isWordMode),{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},...t.trackValid&&!t.rowSkip?[{name:`trackValid`,view:t.trackValid,type:`u32`,access:`read`}]:[],...t.rowSkip?[{name:`rowSkip`,view:t.rowSkip,type:`u32`,access:`read`}]:[],{name:`distance`,view:t.distance,type:`f32`,access:`read`},{name:`segmentRecords`,view:t.segmentRecords,type:`u32`,access:`read_write`},{name:`segmentCounts`,view:t.segmentCounts,type:`u32`,access:`read_write`},{name:`state`,view:t.state,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.rowCount,declarations:`${K(n)}
${q}
${D(n.isWordMode)}
${j(n.isWordMode)}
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
}`,body:`segmentCounts[segmentCountsOffset + index] = 0u;
  let base = segmentRecordsOffset + index * SEGMENT_WORDS;
  segmentRecords[base + 6u] = NONE;
  let track = findTrack(index);
  if (track == NONE || index + 1u >= trackOffsets[trackOffsetsOffset + track + 1u]) { return; }
  ${t.rowSkip?`if (rowSkip[rowSkipOffset + index] != 0u) { return; }`:t.trackValid?`if (trackValid[trackValidOffset + track] == 0u) { return; }`:``}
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
  segmentCounts[segmentCountsOffset + index] = cellCount;`})}function Y(e,t){let{shape:n}=t,r=[J(t.timestamps,n.isWordMode),{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`maximumGap`,view:t.maximumGap,type:n.isWordMode?`u32`:`f32`,access:`read`},{name:`rowSkip`,view:t.rowSkip,type:`u32`,access:`read_write`}];return t.trackValid&&r.push({name:`trackValid`,view:t.trackValid,type:`u32`,access:`read`}),p(e,{id:t.id,operation:G,variant:`row-skip${n.isWordMode?`-words`:``}${t.trackValid?`-valid`:``}`,bindings:r,invocationCount:n.rowCount,declarations:`${K(n)}
${n.isWordMode?`${T}${j(!0)}${k}`:D(!1)}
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
}`,body:`rowSkip[rowSkipOffset + index] = 1u;
  let track = findTrack(index);
  if (track == NONE || index + 1u >= trackOffsets[trackOffsetsOffset + track + 1u]) { return; }
  ${t.trackValid?`if (trackValid[trackValidOffset + track] == 0u) { return; }`:``}
  let gapLimit = maximumGap[maximumGapOffset];
  // A segment longer than the limit is a data gap, not linear motion; equal is still a segment.
  ${n.isWordMode?`if (exceedsTrajectoryWordGap(getIntervalTimestampWords(index), getIntervalTimestampWords(index + 1u), gapLimit)) { return; }`:`if (gapLimit > 0.0 && rowTimeDifference(index + 1u, index) > gapLimit) { return; }`}
  rowSkip[rowSkipOffset + index] = 0u;`})}function ie(e,t){return p(e,{id:t.id,operation:G,variant:`entry-clear`,bindings:[{name:`entryKeys`,view:t.entryKeys,type:`u32`,access:`read_write`},{name:`entryIdentity`,view:t.entryIdentity,type:`u32`,access:`read_write`}],invocationCount:t.entryKeys.length,body:`entryKeys[entryKeysOffset + index] = 0xffffffffu;
  entryIdentity[entryIdentityOffset + index] = index;`})}function ae(e,t){return p(e,{id:t.id,operation:G,variant:`entries`,bindings:[{name:`segmentRecords`,view:t.segmentRecords,type:`u32`,access:`read`},{name:`segmentCounts`,view:t.segmentCounts,type:`u32`,access:`read`},{name:`segmentStarts`,view:t.segmentStarts,type:`u32`,access:`read`},{name:`entryKeys`,view:t.entryKeys,type:`u32`,access:`read_write`},{name:`entryRecords`,view:t.entryRecords,type:`u32`,access:`read_write`}],invocationCount:t.shape.rowCount,declarations:`${K(t.shape)}
${q}`,body:`let count = segmentCounts[segmentCountsOffset + index];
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
  }`})}function oe(e,n){let{shape:r}=n;return p(e,{id:n.id,operation:G,variant:r.isWordMode?`pairs-words`:`pairs`,bindings:[{name:`sortedEntries`,view:n.sortedEntries,type:`u32`,access:`read`},{name:`entryRecords`,view:n.entryRecords,type:`u32`,access:`read`},{name:`segmentRecords`,view:n.segmentRecords,type:`u32`,access:`read`},{name:`positions`,view:n.positions,type:`f32`,access:`read`},J(n.timestamps,r.isWordMode),{name:`distance`,view:n.distance,type:`f32`,access:`read`},{name:`state`,view:n.state,type:`atomic<u32>`,access:`read_write`},{name:`hits`,view:n.hits,type:`u32`,access:`read_write`}],invocationCount:r.entryCapacity,declarations:`${t}
${K(r)}
${D(r.isWordMode)}
${j(r.isWordMode)}
${A}
${M(r.isWordMode?`words`:`float32`,`getIntervalTimestampWords`)}
${N}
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
}`,body:`let entryTotal = min(atomicLoad(&state[stateOffset + 1u]), ENTRY_CAPACITY);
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
  }`})}function se(e,t){let n=t.variant===`enter`?2:+(t.variant===`high`),r=t.variant===`low`?`TRACK_COUNT`:`0u`,i=[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`hits`,view:t.hits,type:`u32`,access:`read`}];return t.order&&i.push({name:`order`,view:t.order,type:`u32`,access:`read`}),t.identity&&i.push({name:`identity`,view:t.identity,type:`u32`,access:`read_write`}),i.push({name:`keys`,view:t.keys,type:`u32`,access:`read_write`}),p(e,{id:t.id,operation:G,variant:`sort-key-${t.variant}`,bindings:i,invocationCount:t.shape.hitCapacity,declarations:K(t.shape),body:`let activeCount = min(state[stateOffset], HIT_CAPACITY);
  ${t.identity?`identity[identityOffset + index] = index;`:``}
  let slot = ${t.order?`order[orderOffset + index]`:`index`};
  keys[keysOffset + index] = select(${r}, hits[hitsOffset + slot * HIT_WORDS + ${n}u], slot < activeCount);`})}function ce(e,t){return p(e,{id:t.id,operation:G,variant:`sorted-hits`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`order`,view:t.order,type:`u32`,access:`read`},{name:`hits`,view:t.hits,type:`u32`,access:`read`},{name:`sortedLow`,view:t.sortedLow,type:`u32`,access:`read`},{name:`sortedHigh`,view:t.sortedHigh,type:`u32`,access:`read_write`},{name:`sortedValues`,view:t.sortedValues,type:`f32`,access:`read_write`},{name:`flags`,view:t.flags,type:`u32`,access:`read_write`},{name:`rowIds`,view:t.rowIds,type:`u32`,access:`read_write`}],invocationCount:t.shape.hitCapacity,declarations:K(t.shape),body:`rowIds[rowIdsOffset + index] = index;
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
  flags[flagsOffset + index] = select(0u, 1u, isStart);`})}function le(e,t){let{columns:n}=t,r=K(t.shape),i=`let isLive = index < min(runCount[runCountOffset], PAIR_CAPACITY);
  let start = select(0u, runStarts[runStartsOffset + index], isLive);`,a=[p(e,{id:`${t.id}-identity`,operation:G,variant:`reduce-identity`,bindings:[{name:`runStarts`,view:t.runStarts,type:`u32`,access:`read`},{name:`runCount`,view:t.runCount,type:`u32`,access:`read`},{name:`sortedLow`,view:t.sortedLow,type:`u32`,access:`read`},{name:`sortedHigh`,view:t.sortedHigh,type:`u32`,access:`read`},{name:`ids`,view:n.ids,type:`u32`,access:`read_write`},...n.partners?[{name:`partners`,view:n.partners,type:`u32`,access:`read_write`}]:[]],invocationCount:t.shape.pairCapacity,declarations:r,body:`${i}
  ids[idsOffset + index] = select(NONE, sortedLow[sortedLowOffset + start], isLive);
  ${n.partners?`partners[partnersOffset + index] = select(NONE, sortedHigh[sortedHighOffset + start], isLive);`:``}`})],o=[[`minimumDistances`,n.minimumDistances,`minimumDistance`],[`closestTimes`,n.closestTimes,`closestTime`],[`firstTimes`,n.firstTimes,`firstTime`],[`durations`,n.durations,`duration`]].filter(([,e])=>e);return o.length>0&&a.push(p(e,{id:`${t.id}-statistics`,operation:G,variant:`reduce-statistics-${o.map(([e])=>e).join(`-`)}`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`runStarts`,view:t.runStarts,type:`u32`,access:`read`},{name:`runCount`,view:t.runCount,type:`u32`,access:`read`},{name:`sortedValues`,view:t.sortedValues,type:`f32`,access:`read`},...o.map(([e,t])=>({name:e,view:t,type:`f32`,access:`read_write`}))],invocationCount:t.shape.pairCapacity,declarations:r,body:`${i}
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
  ${o.map(([e,,t])=>`${e}[${e}Offset + index] = ${t};`).join(`
  `)}`})),a}function ue(e,t){return p(e,{id:t.id,operation:G,variant:t.candidateOverflow?`status-candidate`:`status`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`entryOverflow`,view:t.entryOverflow,type:`u32`,access:`read_write`},{name:`hitOverflow`,view:t.hitOverflow,type:`u32`,access:`read_write`},...t.candidateOverflow?[{name:`candidateOverflow`,view:t.candidateOverflow,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:K(t.shape),body:`let entryOverflowed = state[stateOffset + 1u] > ENTRY_CAPACITY || state[stateOffset + 2u] != 0u;
  let hitOverflowed = state[stateOffset] > HIT_CAPACITY;
  entryOverflow[entryOverflowOffset] = select(0u, 1u, entryOverflowed);
  hitOverflow[hitOverflowOffset] = select(0u, 1u, hitOverflowed);${t.candidateOverflow?`
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, entryOverflowed || hitOverflowed);`:``}`})}var X=Object.freeze({...w,measure:`distance`}),Z=`GPUTrajectoryClosestApproach`,de=class{id;props;spatialContext;trackCount;constructor(t){let i=c(t,[`id`,`positions`,`timestamps`,`trackOffsets`,`spatialContext`,`temporalContext`,`mask`,`distance`,`maximumGap`,`cellSize`,`timeCellSize`,`entryCapacity`,`hitCapacity`,`output`]),s=i.id??`trajectory-closest-approach`,{pairs:u,status:d}=c(i.output,[`pairs`,`status`]);e(s,!!u,`output.pairs is required`);let{status:f,...p}=c(u,[`ids`,`partners`,`minimumDistances`,`closestTimes`,`firstTimes`,`durations`,`status`]);e(s,!!f&&typeof f==`object`,`output.pairs.status must contain count and overflow uint32 views`,{code:`MISSING_PROP`,path:`output.pairs.status`,received:f,expected:{required:[`count`,`overflow`]}}),e(s,!!d,`output.status is required`);let m={...i,spatialContext:i.spatialContext&&o(i.spatialContext),temporalContext:O(i.temporalContext),output:{pairs:{...p,status:l(s,f,[`count`,`overflow`,`candidateOverflow`,`requiredCount`],`output.pairs.status`)},status:l(s,d,[`entryOverflow`,`hitOverflow`,`candidateOverflow`])}};if(this.id=s,this.props=m,this.spatialContext=C(s,m.spatialContext,X),x(m.positions,[`float32x2`],`${s} positions`),x(m.timestamps,[`float32`,`uint32x2`],`${s} timestamps`),x(m.trackOffsets,[`uint32`],`${s} trackOffsets`),m.timestamps.length!==m.positions.length)throw Error(`${s} timestamps length must equal positions length`);if(m.trackOffsets.length<2)throw Error(`${s} trackOffsets must contain at least two rows`);if(this.trackCount=m.trackOffsets.length-1,m.mask&&(x(m.mask,[`uint32`],`${s} mask`),m.mask.length!==this.trackCount))throw Error(`${s} mask length must equal the track count`);if(x(m.distance,[`float32`],`${s} distance`),m.distance.length<1)throw Error(`${s} distance must contain one float32 row`);m.maximumGap&&(x(m.maximumGap,[`float32`],`${s} maximumGap`,s),e(s,m.maximumGap.length>=1,`maximumGap must contain at least one row`)),E(s,m.timestamps,m.temporalContext);for(let[e,t]of[[`cellSize`,m.cellSize],[`timeCellSize`,m.timeCellSize]])if(!(Number.isFinite(Math.fround(t))&&Math.fround(t)>0))throw Error(`${s} ${e} must be a positive finite number`);b(s,`entryCapacity`,m.entryCapacity,1,n),b(s,`hitCapacity`,m.hitCapacity,1,n);let{pairs:h,status:g}=m.output;for(let[t,n,r]of[[`output.status.entryOverflow`,g.entryOverflow,!0],[`output.status.hitOverflow`,g.hitOverflow,!0],[`output.status.candidateOverflow`,g.candidateOverflow,!1],[`output.pairs.status.count`,h.status.count,!0],[`output.pairs.status.overflow`,h.status.overflow,!0],[`output.pairs.status.candidateOverflow`,h.status.candidateOverflow,!1],[`output.pairs.status.requiredCount`,h.status.requiredCount,!1]])(r||n!==void 0)&&(e(s,n?.format===`uint32`&&n.length===1,`${t} must contain exactly one uint32 row`),x(n,[`uint32`],`${s} ${t}`));x(h.ids,[`uint32`],{id:s,contributor:s},`output.pairs.ids`);let _=h.ids.length;for(let[e,t,n]of[[`partners`,h.partners,`uint32`],[`minimumDistances`,h.minimumDistances,`float32`],[`closestTimes`,h.closestTimes,`float32`],[`firstTimes`,h.firstTimes,`float32`],[`durations`,h.durations,`float32`]])if(t&&(x(t,[n],`${s} pairs.${e}`),t.length!==_))throw Error(`${s} pairs.${e} length must equal the capacity`);let v={"output.pairs.status.count":h.status.count,"output.pairs.status.overflow":h.status.overflow,"output.pairs.status.candidateOverflow":h.status.candidateOverflow,"output.pairs.status.requiredCount":h.status.requiredCount};y(s,v,{"output.status.candidateOverflow":h.status.candidateOverflow?g.candidateOverflow:void 0}),a(this.id,this.props.output),r(s,[{ids:h.ids,partners:h.partners},{minimumDistances:h.minimumDistances,closestTimes:h.closestTimes,firstTimes:h.firstTimes,durations:h.durations},{...m.output.status},v]),S(s,this.getOutputs(),this.getInputs())}getInputs(){let{props:e}=this;return[e.positions,e.timestamps,e.trackOffsets,e.mask,e.distance,e.maximumGap]}getOutputs(){let{pairs:e,status:t}=this.props.output;return[e.ids,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.requiredCount,e.partners,e.minimumDistances,e.closestTimes,e.firstTimes,e.durations,t.entryOverflow,t.hitOverflow,t.candidateOverflow]}getCommandNodes(e){i(e,this.id,this.props);let{id:t,props:n,trackCount:r}=this,{pairs:a,status:o}=n.output;v(t,e,[...this.getInputs(),...this.getOutputs()]);let c=n.positions.length;for(let[r,i,a]of[[`segment records`,c*8*4,`split the tracks`],[`cell entries`,n.entryCapacity*4*4,`lower entryCapacity`],[`segment-pair hits`,n.hitCapacity*7*4,`lower hitCapacity`]])_(e.device,t,r,i,a);let l={rowCount:c,trackCount:r,cellSize:n.cellSize,timeCellSize:n.timeCellSize,entryCapacity:n.entryCapacity,hitCapacity:n.hitCapacity,pairCapacity:a.ids.length,isWordMode:n.timestamps.format===`uint32x2`},p=(n,r)=>s(e,`${t}-${n}`,`uint32`,Math.max(r,1)),h=(n,r)=>s(e,`${t}-${n}`,`float32`,Math.max(r,1)),y=p(`state`,3),b=o.candidateOverflow??p(`candidate-overflow`,1),x=p(`segment-records`,c*8),S=p(`segment-counts`,c),C=p(`segment-starts`,c),w=p(`entry-keys`,n.entryCapacity),T=p(`entry-identity`,n.entryCapacity),E=p(`entry-records`,n.entryCapacity*4),D=p(`sorted-entry-keys`,n.entryCapacity),O=p(`sorted-entries`,n.entryCapacity),k=p(`hits`,n.hitCapacity*7),A=n.maximumGap?p(`row-skip`,c):void 0,j=[...n.maximumGap&&A?[Y(e,{id:`${t}-row-skip`,shape:l,timestamps:n.timestamps,trackOffsets:n.trackOffsets,trackValid:n.mask,maximumGap:n.maximumGap,rowSkip:A})]:[],m(e,{id:`${t}-clear`,operation:Z,view:y,type:`u32`,value:`0u`}),re(e,{id:`${t}-segments`,shape:l,positions:n.positions,timestamps:n.timestamps,trackOffsets:n.trackOffsets,trackValid:n.mask,distance:n.distance,rowSkip:A,segmentRecords:x,segmentCounts:S,state:y}),...g(e,{id:`${t}-entry`,operation:Z,counts:S,offsets:C,rowCount:c,total:y,totalRow:1}),ie(e,{id:`${t}-entry-clear`,entryKeys:w,entryIdentity:T}),ae(e,{id:`${t}-entries`,shape:l,segmentRecords:x,segmentCounts:S,segmentStarts:C,entryKeys:w,entryRecords:E}),...new d({id:`${t}-entry-sort`,keys:w,values:T,outputKeys:D,outputValues:O}).getCommandNodes(e),oe(e,{id:`${t}-pairs`,shape:l,sortedEntries:O,entryRecords:E,segmentRecords:x,positions:n.positions,timestamps:n.timestamps,distance:n.distance,state:y,hits:k})],M=n.hitCapacity,N=p(`hit-identity`,M),P=ee(r),F,I;for(let[n,r]of[[`enter`,32],[`high`,P],[`low`,P]]){let i=p(`${n}-keys`,M),a=p(`${n}-sorted-keys`,M),o=p(`${n}-order`,M);j.push(se(e,{id:`${t}-${n}-keys`,shape:l,variant:n,state:y,hits:k,order:F,identity:F?void 0:N,keys:i}),...new d({id:`${t}-${n}-sort`,keys:i,values:F??N,outputKeys:a,outputValues:o,keyBits:r}).getCommandNodes(e)),F=o,I=a}let L=F,R=I,z=p(`sorted-high`,M),B=h(`sorted-values`,M*5),V=p(`run-flags`,M),H=p(`row-ids`,M),U=p(`run-starts`,M),W=p(`run-count`,1);return j.push(ce(e,{id:`${t}-sorted-hits`,shape:l,state:y,order:L,hits:k,sortedLow:R,sortedHigh:z,sortedValues:B,flags:V,rowIds:H}),...new u({id:`${t}-runs`,input:H,flags:V,output:U,count:W}).getCommandNodes(e),...le(e,{id:`${t}-reduce`,shape:l,state:y,runStarts:U,runCount:W,sortedLow:R,sortedHigh:z,sortedValues:B,columns:{ids:a.ids,partners:a.partners,minimumDistances:a.minimumDistances,closestTimes:a.closestTimes,firstTimes:a.firstTimes,durations:a.durations}}),ue(e,{id:`${t}-status`,shape:l,state:y,entryOverflow:o.entryOverflow,hitOverflow:o.hitOverflow,candidateOverflow:b}),f(e,{id:`${t}-publish`,operation:Z,requiredCount:W,output:a,candidateOverflowSources:a.status.candidateOverflow?[b]:[]})),j}},Q=64,$=[.06,.05,.94,.38],fe=P({parameters:te,caption:`Exact time spent within the distance, per pair of tracks.`,createInputs:({world:e})=>{let t=R(z(e,{trackCount:14,skipTracks:4,minimumFixes:24,maximumFixes:34}),.42);return{...t,busiestFix:W(t,.12)}},build(e,t){let n=e.allocate(`distance`,`float32`,1),r=e.allocate(`pair-ids`,`uint32`,Q),i=e.allocate(`pair-count`,`uint32`,1),a=e.allocate(`pair-overflow`,`uint32`,1),o=e.allocate(`durations`,`float32`,Q),s=e.allocate(`partners`,`uint32`,Q),c=e.allocate(`closest-times`,`float32`,Q),l=e.allocate(`entry-overflow`,`uint32`,1),u=e.allocate(`hit-overflow`,`uint32`,1),d=e.upload(`positions`,`float32x2`,t.positions),f=e.upload(`timestamps`,`float32`,t.timestamps),p=e.upload(`offsets`,`uint32`,t.trackOffsets);e.graph.add(new de({positions:d.view,timestamps:f.view,trackOffsets:p.view,distance:n.view,cellSize:.16,timeCellSize:60,entryCapacity:65536,hitCapacity:65536,output:{pairs:{ids:r.view,status:{count:i.view,overflow:a.view},partners:s.view,closestTimes:c.view,durations:o.view},status:{entryOverflow:l.view,hitOverflow:u.view}}}));let m=B(e,{ids:r,partners:s,closestTimes:c,count:i,positions:d,timestamps:f,trackOffsets:p,pairCapacity:Q});return{outputs:{links:m.links,linkEnds:m.ends,ids:r,count:i,partners:s,closestTimes:c,durations:o,nodes:e.upload(`nodes`,`float32x2`,t.positions),segments:e.upload(`segments`,`float32x4`,t.segments)},update:e=>n.write(Float32Array.of(e.distance))}},interaction:{kind:`probe`,hint:`hover a track`,rest:({toUnit:e,inputs:t})=>e(t.busiestFix),resolve(e,{inputs:t,outputs:n,values:r,peek:i,world:a}){let{track:o}=H(t,e.x,e.y),s=i(n.ids),c=i(n.partners),l=i(n.closestTimes),u=i(n.durations),d=i(n.count),f=[{shape:`polyline`,points:V(t,o)}];if(!s||!c||!l||!u||!d)return{glyphs:f};let p=-1;for(let e=0;e<Math.min(d[0],s.length);e++)(s[e]===o||c[e]===o)&&(p<0||u[e]>u[p])&&(p=e);if(p<0)return{glyphs:f,readout:`track ${o} · none within ${r.distance}`};let m=s[p]===o?c[p]:s[p];f.push({shape:`polyline`,points:V(t,m),dashed:!0});let h=U(t,o,l[p]);h&&f.push({shape:`ring`,at:h,radius:r.distance});let g=F($,a,(p+.5)/Q);return f.push({shape:`dot`,at:[g,($[1]-.025)*a.height]}),{glyphs:f,readout:`tracks ${o} & ${m} · ${Math.round(u[p])} s within ${r.distance}`}}},draw:({inputs:e,outputs:t,theme:n,world:r})=>[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},{layer:`dots`,context:!0,positions:t.nodes,radius:3},{layer:`lines`,segments:t.links,radius:2.6,color:[...n.categories[1],1]},{layer:`dots`,positions:t.linkEnds,radius:6,color:[...n.categories[1],1]},{layer:`chart`,kind:`bars`,values:t.durations,ramp:`sequential`,rectangle:[...$]},{layer:`text`,...I({labels:[{text:`bars: time each pair spent within the distance, one bar per pair`,at:[.06*r.width,.385],anchor:`bottom-left`,role:`title`}]},L({corner:`top-left`,entries:[{label:`raw fix`,swatch:[...n.muted]},{label:`closest approach of a pair (between fixes)`,swatch:1}]}))}]});export{fe as default};