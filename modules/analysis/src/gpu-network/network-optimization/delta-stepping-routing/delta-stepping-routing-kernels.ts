// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DELTA_STEPPING_BATCH_WORD_COUNT = 5;
export const DELTA_STEPPING_TELEMETRY_WORD_COUNT = 9;

export const DELTA_STEPPING_COMMON_WGSL = /* wgsl */ `
const NONE: u32 = 0xffffffffu;
const INFINITY_BITS: u32 = 0x7f800000u;

const PHASE_INVALID: u32 = 0u;
const PHASE_LIGHT: u32 = 1u;
const PHASE_HEAVY: u32 = 2u;
const PHASE_DONE: u32 = 3u;
const PHASE_OVERFLOW: u32 = 4u;
const BATCH_WORDS: u32 = ${DELTA_STEPPING_BATCH_WORD_COUNT}u;
const BATCH_PHASE: u32 = 0u;
const BATCH_BUCKET: u32 = 1u;
const BATCH_SOURCE: u32 = 2u;
const BATCH_PATH_LIMIT: u32 = 3u;
const BATCH_ARITHMETIC_OVERFLOW: u32 = 4u;

const LABEL_WORDS: u32 = 4u;
const LABEL_DISTANCE: u32 = 0u;
const LABEL_LAST_LIGHT: u32 = 1u;
const LABEL_REMOVED_BUCKET: u32 = 2u;
const LABEL_FRONTIER: u32 = 3u;
const PATH_WORDS: u32 = 2u;
const PATH_HOPS: u32 = 0u;
const PATH_EDGE: u32 = 1u;
const EDGE_WORDS: u32 = 3u;
const EDGE_PARENT: u32 = 0u;
const EDGE_NEIGHBOR: u32 = 1u;
const EDGE_COST: u32 = 2u;

const INVALID_TOPOLOGY: u32 = 0u;
const DISTANCE_ACTIVE: u32 = 1u;
const PATH_ACTIVE: u32 = 2u;
const PATH_DEPTH: u32 = 3u;
const ITERATION_COUNT: u32 = 4u;
const INVALID_COUNT: u32 = 5u;
const CANDIDATE_OVERFLOW: u32 = 6u;
const ITERATION_LIMIT_REACHED: u32 = 7u;
const HAS_LIVE_EDGES: u32 = 8u;

fn hasDistanceWork(phase: u32) -> bool {
  return phase == PHASE_LIGHT || phase == PHASE_HEAVY;
}
`;

/** Exact floor of the quotient of two binary32 values, clamped to the bucket overflow word. */
export const DELTA_STEPPING_BUCKET_WGSL = /* wgsl */ `
fn getBucket(distanceBits: u32, deltaBits: u32) -> u32 {
  if (distanceBits == NONE) { return NONE; }
  if (distanceBits < deltaBits) { return 0u; }
  let shift = (distanceBits >> 23u) - (deltaBits >> 23u);
  // The mantissa ratio is strictly greater than 1/2; a higher shift cannot fit.
  if (shift > 24u) { return BUCKET_COUNT; }
  let numerator = 0x800000u | (distanceBits & 0x7fffffu);
  let denominator = 0x800000u | (deltaBits & 0x7fffffu);
  var quotient = numerator / denominator;
  var remainder = numerator % denominator;
  // Append at most 24 quotient bits without constructing a wide numerator.
  for (var bitIndex = 0u; bitIndex < 24u; bitIndex++) {
    if (bitIndex == shift) { break; }
    remainder <<= 1u;
    quotient <<= 1u;
    if (remainder >= denominator) {
      remainder -= denominator;
      quotient += 1u;
    }
  }
  return min(quotient, BUCKET_COUNT);
}
`;

/** Round a nonnegative route extension to binary32 with ties to even. */
export const DELTA_STEPPING_DISTANCE_WGSL = /* wgsl */ `
fn addRouteCost(distanceBits: u32, costBits: u32) -> u32 {
  let larger = max(distanceBits, costBits);
  let smaller = min(distanceBits, costBits);
  if (smaller == 0u) { return larger; }
  let fractionMask = 0x7fffffu;
  let hiddenBit = 0x800000u;
  // Subnormal and smallest normal significands share the same unit (2^-149).
  var exponent = max(1u, larger >> 23u);
  let smallerExponent = max(1u, smaller >> 23u);
  let largerSignificand = (larger & fractionMask) | select(0u, hiddenBit, larger >= hiddenBit);
  let smallerSignificand = (smaller & fractionMask) | select(0u, hiddenBit, smaller >= hiddenBit);
  // Append guard, round and sticky bits. At a gap of 27 or more, only sticky survives.
  let shift = min(exponent - smallerExponent, 27u);
  let extendedSmaller = smallerSignificand << 3u;
  let discardedMask = (1u << shift) - 1u;
  let alignedSmaller = (extendedSmaller >> shift) |
    select(0u, 1u, (extendedSmaller & discardedMask) != 0u);
  var extendedSum = (largerSignificand << 3u) + alignedSmaller;
  if (extendedSum >= (hiddenBit << 4u)) {
    extendedSum = (extendedSum >> 1u) | (extendedSum & 1u);
    exponent += 1u;
  }
  var significand = extendedSum >> 3u;
  let trailing = extendedSum & 7u;
  significand += select(0u, 1u, trailing > 4u || (trailing == 4u && (significand & 1u) != 0u));
  if (significand == (hiddenBit << 1u)) {
    significand >>= 1u;
    exponent += 1u;
  }
  if (exponent >= 255u) { return INFINITY_BITS; }
  if (significand < hiddenBit) { return significand; }
  return (exponent << 23u) | (significand & fractionMask);
}
`;

export const DELTA_STEPPING_PREPARE_OFFSETS_WGSL = /* wgsl */ `
if (index <= NODE_COUNT) {
  let offset = offsets[offsetsOffset + index];
  var invalid = offset > EDGE_COUNT;
  if (index == 0u) {
    invalid = invalid || offset != 0u;
  } else {
    invalid = invalid || offset < offsets[offsetsOffset + index - 1u];
  }
  if (invalid) { atomicOr(&telemetry[telemetryOffset + INVALID_TOPOLOGY], 1u); }
}
`;

export const DELTA_STEPPING_PREPARE_EDGES_WGSL = /* wgsl */ `
if (index < EDGE_COUNT) {
  let edgeWord = edgesOffset + EDGE_WORDS * index;
  edges[edgeWord + EDGE_PARENT] = NONE;
  let neighbor = neighbors[neighborsOffset + index];
  if (neighbor >= NODE_COUNT || index >= offsets[offsetsOffset + NODE_COUNT]) { return; }
  let weightBits = weights[weightsOffset + index];
  let magnitude = weightBits & 0x7fffffffu;
  if (magnitude >= INFINITY_BITS || (magnitude != 0u && weightBits != magnitude)) {
    return;
  }
  // Upper bound skips empty rows and gives the original CSR source without a degree-sized walk.
  let upper = upperBoundOffsets(0u, NODE_COUNT + 1u, index);
  if (upper == 0u || upper > NODE_COUNT) { return; }
  edges[edgeWord + EDGE_PARENT] = upper - 1u;
  edges[edgeWord + EDGE_NEIGHBOR] = neighbor;
  edges[edgeWord + EDGE_COST] = magnitude;
  if (atomicLoad(&telemetry[telemetryOffset + HAS_LIVE_EDGES]) == 0u) {
    atomicStore(&telemetry[telemetryOffset + HAS_LIVE_EDGES], 1u);
  }
}
`;

export const DELTA_STEPPING_INITIALIZE_BATCHES_WGSL = /* wgsl */ `
segments[segmentsOffset + index] = index * NODE_COUNT;
if (index == BATCH_COUNT) { return; }
let batchWord = batchesOffset + BATCH_WORDS * index;
let sourceNode = sources[sourcesOffset + index];
let deltaBits = parameters[parametersOffset];
let valid = sourceNode < NODE_COUNT && deltaBits >= 0x00800000u &&
  deltaBits < INFINITY_BITS && atomicLoad(&telemetry[telemetryOffset + INVALID_TOPOLOGY]) == 0u;
let hasLiveEdges = atomicLoad(&telemetry[telemetryOffset + HAS_LIVE_EDGES]) != 0u;
let initialPhase = select(PHASE_DONE, PHASE_LIGHT, hasLiveEdges);
batches[batchWord + BATCH_PHASE] = select(PHASE_INVALID, initialPhase, valid);
batches[batchWord + BATCH_BUCKET] = 0u;
batches[batchWord + BATCH_SOURCE] = select(NONE, sourceNode, valid);
batches[batchWord + BATCH_PATH_LIMIT] = 0u;
batches[batchWord + BATCH_ARITHMETIC_OVERFLOW] = 0u;
if (valid && hasLiveEdges) {
  atomicOr(&telemetry[telemetryOffset + DISTANCE_ACTIVE], 1u);
  atomicOr(&telemetry[telemetryOffset + PATH_ACTIVE], 1u);
}
`;

export const DELTA_STEPPING_INITIALIZE_VERTICES_WGSL = /* wgsl */ `
let batchRow = index / NODE_COUNT;
let node = index % NODE_COUNT;
let root = node == batches[batchesOffset + BATCH_WORDS * batchRow + BATCH_SOURCE];
let labelWord = labelsOffset + LABEL_WORDS * index;
labels[labelWord + LABEL_DISTANCE] = select(NONE, 0u, root);
labels[labelWord + LABEL_LAST_LIGHT] = NONE;
labels[labelWord + LABEL_REMOVED_BUCKET] = NONE;
labels[labelWord + LABEL_FRONTIER] = NONE;
let pathWord = pathsOffset + PATH_WORDS * index;
paths[pathWord + PATH_HOPS] = select(NONE, 0u, root);
paths[pathWord + PATH_EDGE] = NONE;
`;

export const DELTA_STEPPING_SNAPSHOT_WGSL = /* wgsl */ `
let batchWord = batchesOffset + BATCH_WORDS * (index / NODE_COUNT);
let phase = batches[batchWord + BATCH_PHASE];
if (!hasDistanceWork(phase)) { return; }
let bucket = batches[batchWord + BATCH_BUCKET];
let labelWord = labelsOffset + LABEL_WORDS * index;
let distanceBits = labels[labelWord + LABEL_DISTANCE];
var frontier = NONE;
if (phase == PHASE_LIGHT) {
  if (distanceBits < labels[labelWord + LABEL_LAST_LIGHT] &&
      getBucket(distanceBits, parameters[parametersOffset]) == bucket) {
    labels[labelWord + LABEL_LAST_LIGHT] = distanceBits;
    labels[labelWord + LABEL_REMOVED_BUCKET] = bucket;
    frontier = distanceBits;
  }
} else if (labels[labelWord + LABEL_REMOVED_BUCKET] == bucket) {
  labels[labelWord + LABEL_REMOVED_BUCKET] = NONE;
  frontier = distanceBits;
}
labels[labelWord + LABEL_FRONTIER] = frontier;
`;

const DELTA_STEPPING_EDGE_WORDS_WGSL = /* wgsl */ `
let batchRow = index / EDGE_COUNT;
let edgeSlot = index % EDGE_COUNT;
let edgeWord = edgesOffset + EDGE_WORDS * edgeSlot;
let parent = edges[edgeWord + EDGE_PARENT];
if (parent == NONE) { return; }
let neighbor = edges[edgeWord + EDGE_NEIGHBOR];
let weightBits = edges[edgeWord + EDGE_COST];
let parentRow = batchRow * NODE_COUNT + parent;
let neighborRow = batchRow * NODE_COUNT + neighbor;
`;

export const DELTA_STEPPING_RELAX_WGSL = /* wgsl */ `
${DELTA_STEPPING_EDGE_WORDS_WGSL}
let batchWord = batchesOffset + BATCH_WORDS * batchRow;
let phase = atomicLoad(&batches[batchWord + BATCH_PHASE]);
let light = weightBits <= parameters[parametersOffset];
if (!hasDistanceWork(phase) || (phase == PHASE_LIGHT && !light)) { return; }
let frontier = atomicLoad(&labels[labelsOffset + LABEL_WORDS * parentRow + LABEL_FRONTIER]);
if (frontier >= INFINITY_BITS) { return; }
// Only large light operands need checking again after the bucket drains. Two values
// below 2^127 cannot produce an overflowing binary32 sum.
if (phase == PHASE_HEAVY && light && max(frontier, weightBits) < 0x7f000000u) { return; }
let distanceBits = addRouteCost(frontier, weightBits);
if (distanceBits == INFINITY_BITS) {
  // Report an overflowing full edge from its drained label, even when the destination
  // has a finite alternative. A provisional light label can still decrease.
  if (phase == PHASE_HEAVY) {
    atomicOr(&batches[batchWord + BATCH_ARITHMETIC_OVERFLOW], 1u);
  }
  return;
}
if (phase == PHASE_HEAVY && light) { return; }
// Nonnegative finite binary32 bit patterns are ordered as uint32.
atomicMin(&labels[labelsOffset + LABEL_WORDS * neighborRow + LABEL_DISTANCE], distanceBits);
`;

export const DELTA_STEPPING_PENDING_WGSL = /* wgsl */ `
let labelWord = labelsOffset + LABEL_WORDS * index;
let distanceBits = labels[labelWord + LABEL_DISTANCE];
pending[pendingOffset + index] = select(NONE, distanceBits, distanceBits < labels[labelWord + LABEL_LAST_LIGHT]);
`;

export const DELTA_STEPPING_ADVANCE_WGSL = /* wgsl */ `
let batchWord = batchesOffset + BATCH_WORDS * index;
let phase = batches[batchWord + BATCH_PHASE];
if (!hasDistanceWork(phase)) { return; }
let nextBucket = getBucket(minimum[minimumOffset + index], parameters[parametersOffset]);
if (phase == PHASE_LIGHT) {
  if (nextBucket != batches[batchWord + BATCH_BUCKET]) {
    batches[batchWord + BATCH_PHASE] = PHASE_HEAVY;
  }
} else if (nextBucket == NONE) {
  batches[batchWord + BATCH_PHASE] = PHASE_DONE;
} else if (nextBucket == BUCKET_COUNT) {
  batches[batchWord + BATCH_PHASE] = PHASE_OVERFLOW;
} else {
  batches[batchWord + BATCH_BUCKET] = nextBucket;
  batches[batchWord + BATCH_PHASE] = PHASE_LIGHT;
}
if (hasDistanceWork(batches[batchWord + BATCH_PHASE])) {
  atomicOr(&telemetry[telemetryOffset + DISTANCE_ACTIVE], 1u);
}
`;

const DELTA_STEPPING_TIGHT_EDGE_WGSL = /* wgsl */ `
${DELTA_STEPPING_EDGE_WORDS_WGSL}
let parentCost = labels[labelsOffset + LABEL_WORDS * parentRow + LABEL_DISTANCE];
let neighborCost = labels[labelsOffset + LABEL_WORDS * neighborRow + LABEL_DISTANCE];
if (parentCost >= INFINITY_BITS || neighborCost >= INFINITY_BITS ||
    addRouteCost(parentCost, weightBits) != neighborCost) { return; }
let parentPath = pathsOffset + PATH_WORDS * parentRow;
let neighborPath = pathsOffset + PATH_WORDS * neighborRow;
`;

export const DELTA_STEPPING_PATH_WAVE_WGSL = /* wgsl */ `
${DELTA_STEPPING_TIGHT_EDGE_WGSL}
let depth = atomicLoad(&telemetry[telemetryOffset + PATH_DEPTH]);
// A hop written by this dispatch equals depth and cannot join this wave.
if (atomicLoad(&paths[parentPath + PATH_HOPS]) != depth - 1u) { return; }
let oldDepth = atomicMin(&paths[neighborPath + PATH_HOPS], depth);
if (oldDepth >= depth) {
  // CSR slots are ordered by parent, then by original slot within that parent.
  atomicMin(&paths[neighborPath + PATH_EDGE], edgeSlot);
}
if (oldDepth > depth) {
  atomicOr(&telemetry[telemetryOffset + PATH_ACTIVE], 1u);
}
`;

export const DELTA_STEPPING_CHECK_PATH_LIMIT_WGSL = /* wgsl */ `
${DELTA_STEPPING_TIGHT_EDGE_WGSL}
if (paths[parentPath + PATH_HOPS] != NONE && paths[neighborPath + PATH_HOPS] == NONE) {
  atomicOr(&batches[batchesOffset + BATCH_WORDS * batchRow + BATCH_PATH_LIMIT], 1u);
}
`;

export const DELTA_STEPPING_PUBLISH_VERTICES_WGSL = /* wgsl */ `
let distanceBits = labels[labelsOffset + LABEL_WORDS * index + LABEL_DISTANCE];
costs[costsOffset + index] = min(distanceBits, INFINITY_BITS);
predecessorEdges[predecessorEdgesOffset + index] = paths[pathsOffset + PATH_WORDS * index + PATH_EDGE];
`;

export const DELTA_STEPPING_PUBLISH_SOURCES_WGSL = /* wgsl */ `
let batchWord = batchesOffset + BATCH_WORDS * index;
let phase = batches[batchWord + BATCH_PHASE];
let exhausted = hasDistanceWork(phase) || batches[batchWord + BATCH_PATH_LIMIT] != 0u;
var code = ROUTING_COMPLETE;
if (exhausted) {
  atomicOr(&telemetry[telemetryOffset + ITERATION_LIMIT_REACHED], 1u);
  code = ROUTING_ITERATION_LIMIT;
}
if (phase == PHASE_OVERFLOW) {
  atomicOr(&telemetry[telemetryOffset + CANDIDATE_OVERFLOW], 1u);
  code = ROUTING_OVERFLOW;
}
if (phase == PHASE_INVALID || batches[batchWord + BATCH_ARITHMETIC_OVERFLOW] != 0u) {
  atomicAdd(&telemetry[telemetryOffset + INVALID_COUNT], 1u);
  code = ROUTING_INVALID;
}
routingStatus[routingStatusOffset + index] = code;
`;
