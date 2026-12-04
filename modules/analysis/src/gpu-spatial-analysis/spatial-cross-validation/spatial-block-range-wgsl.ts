// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  BLOCK_POLYGON_CELL_OFFSET,
  BLOCK_POLYGON_CELL_STRIDE,
  BLOCK_POLYGON_ORIGIN_OFFSET,
  MISSING_BLOCK_POLYGON_FOLD
} from './spatial-block-polygon-parameters';
import {
  MAXIMUM_BLOCK_RANGE,
  MINIMUM_BLOCK_RANGE,
  RANGE_CELL_ORDINAL_LIMIT,
  RANGE_KS_TAIL_DENOMINATOR,
  RANGE_STATE_WORD
} from './spatial-block-range-parameters';

const READ_POSITIONS_WGSL = /* wgsl */ `
fn readPosition(row: u32) -> vec2f {
  let offset = positionsOffset + 2u * row;
  return vec2f(positions[offset], positions[offset + 1u]);
}
`;

export function getSpatialBlockRangeDistancesWGSL(rowCount: number) {
  return {
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_BITS_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${READ_POSITIONS_WGSL}
const ROW_COUNT = ${rowCount}u;
fn isFinitePosition(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y);
}
fn coordinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}
`,
    body: /* wgsl */ `
let query = index / ROW_COUNT;
let reference = readPosition(index % ROW_COUNT);
var point: vec2f;
if (query < ROW_COUNT) {
  point = readPosition(query);
} else {
  let offset = predictionPositionsOffset + 2u * (query - ROW_COUNT);
  point = vec2f(predictionPositions[offset], predictionPositions[offset + 1u]);
}
var separation = getNaN();
if (isFinitePosition(point) && isFinitePosition(reference)) {
  let difference = getPlanarDistanceVector(point, reference);
  separation = convertPlanarDistanceValue(getPlanarDistanceVectorLength(difference));
  if (separation == 0.0 &&
    (coordinateKey(point.x) != coordinateKey(reference.x) ||
      coordinateKey(point.y) != coordinateKey(reference.y))) {
    separation = getNaN();
  }
}
distances[distancesOffset + index] = separation;
`
  };
}

export function getSpatialBlockRangeSearchWGSL(
  rowCount: number,
  predictionCount: number,
  foldCount: number,
  maximumIterations: number,
  hasMask: boolean,
  hasPolygons = false
) {
  const declarations = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_BITS_WGSL}
${PHILOX_WGSL}
${UINT64_WGSL}
${READ_POSITIONS_WGSL}
const ROW_COUNT = ${rowCount}u;
const PREDICTION_COUNT = ${predictionCount}u;
const FOLD_COUNT = ${foldCount}u;
const MAXIMUM_ITERATIONS = ${maximumIterations}u;
const POOLED_COUNT = ROW_COUNT + PREDICTION_COUNT;
const CDF_DENOMINATOR = f32(ROW_COUNT * PREDICTION_COUNT);
const MAXIMUM_DISTANCE = bitcast<f32>(0x7f7fffffu);
const MISSING_FOLD = 0xffffffffu;
const MINIMUM_RANGE = ${getWGSLFloatLiteral(MINIMUM_BLOCK_RANGE)};
const MAXIMUM_RANGE = ${getWGSLFloatLiteral(MAXIMUM_BLOCK_RANGE)};

alias RowDistances = array<f32, ROW_COUNT>;
alias PredictionDistances = array<f32, PREDICTION_COUNT>;
alias FoldAssignments = array<u32, ROW_COUNT>;
alias GridOffsets = array<vec2f, ROW_COUNT>;
alias TieGroupEnds = array<u32, POOLED_COUNT>;
${hasPolygons ? 'alias RangeCells = array<vec2u, ROW_COUNT>;' : ''}

fn insertRowDistance(values: ptr<function, RowDistances>, count: u32, value: f32) {
  var insertion = count;
  while (insertion > 0u) {
    if ((*values)[insertion - 1u] <= value) { break; }
    (*values)[insertion] = (*values)[insertion - 1u];
    insertion--;
  }
  (*values)[insertion] = value;
}

fn insertPredictionDistance(values: ptr<function, PredictionDistances>, count: u32, value: f32) {
  var insertion = count;
  while (insertion > 0u) {
    if ((*values)[insertion - 1u] <= value) { break; }
    (*values)[insertion] = (*values)[insertion - 1u];
    insertion--;
  }
  (*values)[insertion] = value;
}

fn cdfNumerator(counts: vec2u) -> i32 {
  return i32(counts.x * PREDICTION_COUNT) - i32(counts.y * ROW_COUNT);
}

fn advanceCDF(
  first: ptr<function, RowDistances>,
  second: ptr<function, PredictionDistances>,
  counts: ptr<function, vec2u>
) -> f32 {
  var distance = MAXIMUM_DISTANCE;
  if ((*counts).x < ROW_COUNT) { distance = (*first)[(*counts).x]; }
  if ((*counts).y < PREDICTION_COUNT) { distance = min(distance, (*second)[(*counts).y]); }
  while ((*counts).x < ROW_COUNT) {
    if ((*first)[(*counts).x] != distance) { break; }
    (*counts).x += 1u;
  }
  while ((*counts).y < PREDICTION_COUNT) {
    if ((*second)[(*counts).y] != distance) { break; }
    (*counts).y += 1u;
  }
  return distance;
}

// Every feasible prefix can extend to a full labeling, so its count is bounded by
// C(320, 64) <= (5e)^64 < 2^242. Eight words suffice even after multiplying by 20.
const KS_COUNT_WORDS = 8u;
alias PermutationCount = array<u32, KS_COUNT_WORDS>;

struct KSPathCounts {
  below: PermutationCount,
  crossed: PermutationCount,
}

struct KSTail {
  pValue: f32,
  useFallback: bool,
}

fn addPermutationCounts(first: PermutationCount, second: PermutationCount) -> PermutationCount {
  var sum: PermutationCount;
  var carry = 0u;
  for (var word = 0u; word < KS_COUNT_WORDS; word++) {
    let low = first[word] + second[word];
    sum[word] = low + carry;
    carry = u32(low < first[word] || sum[word] < low);
  }
  return sum;
}

fn scalePermutationCountForThreshold(count: PermutationCount) -> PermutationCount {
  var scaled: PermutationCount;
  var carry = 0u;
  for (var word = 0u; word < KS_COUNT_WORDS; word++) {
    let product = addUint64(multiplyUint32Wide(count[word], ${RANGE_KS_TAIL_DENOMINATOR}u), vec2u(0u, carry));
    scaled[word] = product.y;
    carry = product.x;
  }
  return scaled;
}

fn permutationCountAtLeast(first: PermutationCount, second: PermutationCount) -> bool {
  for (var remaining = KS_COUNT_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (first[word] != second[word]) { return first[word] > second[word]; }
  }
  return true;
}

fn getPermutationCountScale(count: PermutationCount) -> vec2f {
  for (var remaining = KS_COUNT_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (count[word] != 0u) {
      var significand = f32(count[word]);
      if (word > 0u) { significand += ldexp(f32(count[word - 1u]), -32); }
      return vec2f(significand, f32(32u * word));
    }
  }
  return vec2f(0.0);
}

fn getKSTail(ends: ptr<function, TieGroupEnds>, groupCount: u32, observed: i32) -> KSTail {
  if (observed == 0) { return KSTail(1.0, true); }
  var paths: array<KSPathCounts, ROW_COUNT + 1u>;
  paths[0].below[0] = 1u;
  var rank = 0u;
  for (var group = 0u; group < groupCount; group++) {
    let pooledEnd = (*ends)[group];
    while (rank < pooledEnd) {
      rank++;
      let lower = rank - min(rank, PREDICTION_COUNT);
      // Descending counts keep both predecessors live until read. Each path labels
      // the next rank as a member of one sample and contributes one distinct labeling.
      for (var first = min(ROW_COUNT, rank); ; first--) {
        let second = rank - first;
        var current: KSPathCounts;
        if (first > 0u) {
          current = paths[first - 1u];
        }
        if (second > 0u) {
          current.below = addPermutationCounts(current.below, paths[first].below);
          current.crossed = addPermutationCounts(current.crossed, paths[first].crossed);
        }
        if (rank == pooledEnd && cdfNumerator(vec2u(first, second)) >= observed) {
          current.crossed = addPermutationCounts(current.crossed, current.below);
          current.below = PermutationCount();
        }
        paths[first] = current;
        if (first == lower) { break; }
      }
    }
  }
  let tail = paths[ROW_COUNT].crossed;
  let total = addPermutationCounts(tail, paths[ROW_COUNT].below);
  let tailScale = getPermutationCountScale(tail);
  let totalScale = getPermutationCountScale(total);
  let pValue = ldexp(tailScale.x / totalScale.x, i32(tailScale.y - totalScale.y));
  return KSTail(pValue, permutationCountAtLeast(scalePermutationCountForThreshold(tail), total));
}

fn getObjective(
  assigned: ptr<function, FoldAssignments>,
  predictions: ptr<function, PredictionDistances>
) -> f32 {
  var nearest: RowDistances;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var distance = MAXIMUM_DISTANCE;
    for (var other = 0u; other < ROW_COUNT; other++) {
      if ((*assigned)[row] != (*assigned)[other]) {
        distance = min(distance, distances[distancesOffset + row * ROW_COUNT + other]);
      }
    }
    insertRowDistance(&nearest, row, distance);
  }
  var counts = vec2u(0u);
  var previous = 0.0;
  var objective = 0.0;
  while (counts.x + counts.y < POOLED_COUNT) {
    let fraction = f32(abs(cdfNumerator(counts))) / CDF_DENOMINATOR;
    let distance = advanceCDF(&nearest, predictions, &counts);
    objective += fraction * (distance - previous);
    previous = distance;
  }
  return objective;
}

fn precedesCell(first: vec2u, second: vec2u) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn assignRangeFolds(
  offsets: ptr<function, GridOffsets>,
  range: f32,
  maximumFoldSize: u32,
  assigned: ptr<function, FoldAssignments>${
    hasPolygons
      ? ', selectedCells: ptr<function, RangeCells>, selectedOwners: ptr<function, FoldAssignments>'
      : ''
  }
) -> bool {
  var cells: array<vec2u, ROW_COUNT>;
  var owners: array<u32, ROW_COUNT>;
  var sizes: array<u32, ROW_COUNT>;
  var blockCount = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    let cell = vec2u(floor((*offsets)[row] / range));
    cells[row] = cell;
    var owner = row;
    for (var other = 0u; other < row; other++) {
      if (all(cells[other] == cell)) {
        owner = other;
        break;
      }
    }
    owners[row] = owner;
    sizes[owner]++;
    blockCount += u32(owner == row);
  }
  if (blockCount < FOLD_COUNT) { return false; }
  var loads: array<u32, FOLD_COUNT>;
  var blockFolds: array<u32, ROW_COUNT>;
  for (var placed = 0u; placed < blockCount; placed++) {
    var chosen = 0u;
    var chosenSize = 0u;
    for (var row = 0u; row < ROW_COUNT; row++) {
      let size = sizes[row];
      if (size > chosenSize ||
        (size == chosenSize && size > 0u && precedesCell(cells[row], cells[chosen]))) {
        chosen = row;
        chosenSize = size;
      }
    }
    var lightest = 0u;
    for (var fold = 1u; fold < FOLD_COUNT; fold++) {
      if (loads[fold] < loads[lightest]) { lightest = fold; }
    }
    loads[lightest] += chosenSize;
    if (loads[lightest] > maximumFoldSize) { return false; }
    blockFolds[chosen] = lightest;
    sizes[chosen] = 0u;
  }
  for (var row = 0u; row < ROW_COUNT; row++) {
    (*assigned)[row] = blockFolds[owners[row]];
  }
  ${hasPolygons ? '(*selectedCells) = cells; (*selectedOwners) = owners;' : ''}
  return true;
}

fn publishFolds(assigned: ptr<function, FoldAssignments>) {
  for (var row = 0u; row < ROW_COUNT; row++) {
    folds[foldsOffset + row] = (*assigned)[row];
  }
}
`;
  const body = /* wgsl */ `
state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 1.0;
state[stateOffset + ${RANGE_STATE_WORD.iterationCount}u] = 0.0;
state[stateOffset + ${RANGE_STATE_WORD.objective}u] = getNaN();
state[stateOffset + ${RANGE_STATE_WORD.range}u] = getNaN();
state[stateOffset + ${RANGE_STATE_WORD.ksStatistic}u] = getNaN();
state[stateOffset + ${RANGE_STATE_WORD.ksPValue}u] = getNaN();
state[stateOffset + ${RANGE_STATE_WORD.converged}u] = 0.0;
state[stateOffset + ${RANGE_STATE_WORD.iterationLimitReached}u] = 0.0;
state[stateOffset + ${RANGE_STATE_WORD.approximation}u] = 0.0;
for (var row = 0u; row < ROW_COUNT; row++) {
  folds[foldsOffset + row] = MISSING_FOLD;
}
let minimumRange = bitcast<f32>(parameters[parametersOffset]);
let maximumRange = bitcast<f32>(parameters[parametersOffset + 1u]);
let rangeTolerance = bitcast<f32>(parameters[parametersOffset + 2u]);
let maximumFoldSize = parameters[parametersOffset + 4u];
if (!isFiniteBits(minimumRange) || !isFiniteBits(maximumRange) || !isFiniteBits(rangeTolerance) ||
  minimumRange < MINIMUM_RANGE || maximumRange > MAXIMUM_RANGE || minimumRange > maximumRange ||
  rangeTolerance < MINIMUM_RANGE || rangeTolerance > MAXIMUM_RANGE ||
  maximumFoldSize == 0u || maximumFoldSize >= ROW_COUNT) { return; }
${
  hasMask
    ? /* wgsl */ `
for (var row = 0u; row < ROW_COUNT; row++) {
  if (mask[maskOffset + row] == 0u) { return; }
}
`
    : ''
}

var leaveOneOut: RowDistances;
var predictions: PredictionDistances;
for (var query = 0u; query < POOLED_COUNT; query++) {
  var nearest = MAXIMUM_DISTANCE;
  for (var other = 0u; other < ROW_COUNT; other++) {
    let separation = distances[distancesOffset + query * ROW_COUNT + other];
    if (!isFiniteBits(separation)) { return; }
    if (other != query) { nearest = min(nearest, separation); }
  }
  if (query < ROW_COUNT) {
    insertRowDistance(&leaveOneOut, query, nearest);
  } else {
    insertPredictionDistance(&predictions, query - ROW_COUNT, nearest);
  }
}
var ends: TieGroupEnds;
var groupCount = 0u;
var counts = vec2u(0u);
var observed = 0;
while (counts.x + counts.y < POOLED_COUNT) {
  advanceCDF(&leaveOneOut, &predictions, &counts);
  ends[groupCount] = counts.x + counts.y;
  groupCount++;
  observed = max(observed, cdfNumerator(counts));
}
let tail = getKSTail(&ends, groupCount, observed);
state[stateOffset + ${RANGE_STATE_WORD.ksStatistic}u] = f32(observed) / CDF_DENOMINATOR;
state[stateOffset + ${RANGE_STATE_WORD.ksPValue}u] = tail.pValue;

state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 2.0;
if ((ROW_COUNT + FOLD_COUNT - 1u) / FOLD_COUNT > maximumFoldSize) { return; }
var assigned: FoldAssignments;
if (tail.useFallback) {
  let seed = parameters[parametersOffset + 3u];
  var keys: array<u32, ROW_COUNT>;
  for (var row = 0u; row < ROW_COUNT; row++) {
    keys[row] = philox4x32(vec4u(row, 0u, 0u, 0u),
      vec2u(seed, ${PHILOX_PURPOSES.spatialCrossValidationBlockOrder.id}u)).x;
  }
  for (var row = 0u; row < ROW_COUNT; row++) {
    var rank = 0u;
    for (var other = 0u; other < ROW_COUNT; other++) {
      rank += u32(keys[other] < keys[row] || (keys[other] == keys[row] && other < row));
    }
    assigned[row] = rank % FOLD_COUNT;
  }
  let objective = getObjective(&assigned, &predictions);
  if (!isFiniteBits(objective)) { state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 1.0; return; }
  publishFolds(&assigned);
  state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 0.0;
  state[stateOffset + ${RANGE_STATE_WORD.objective}u] = objective;
  state[stateOffset + ${RANGE_STATE_WORD.converged}u] = 1.0;
  return;
}

var origin = readPosition(0u);
for (var row = 1u; row < ROW_COUNT; row++) {
  origin = min(origin, readPosition(row));
}
var offsets: GridOffsets;
for (var row = 0u; row < ROW_COUNT; row++) {
  let offset = readPosition(row) - origin;
  if (any(offset / minimumRange >= vec2f(${RANGE_CELL_ORDINAL_LIMIT}.0))) {
    state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 1.0;
    return;
  }
  offsets[row] = offset;
}

let span = maximumRange - minimumRange;
var iterationCount = 0u;
var intervalCount = 1u;
var interval = 0u;
var best = MAXIMUM_DISTANCE;
var bestRange = 0.0;
var bestFolds: FoldAssignments;
${
  hasPolygons
    ? /* wgsl */ `
var candidateCells: RangeCells;
var candidateOwners: FoldAssignments;
var bestCells: RangeCells;
var bestOwners: FoldAssignments;
`
    : ''
}
for (var evaluation = 0u; evaluation < MAXIMUM_ITERATIONS; evaluation++) {
  var range = minimumRange;
  if (evaluation == 1u) {
    if (span == 0.0) { break; }
    range = maximumRange;
  } else if (evaluation > 1u) {
    if (span / f32(intervalCount) <= rangeTolerance) { break; }
    let fraction = f32(2u * interval + 1u) / f32(2u * intervalCount);
    range = min(maximumRange, minimumRange + span * fraction);
    interval++;
    if (interval == intervalCount) {
      intervalCount *= 2u;
      interval = 0u;
    }
  }
  iterationCount++;
  if (!assignRangeFolds(&offsets, range, maximumFoldSize, &assigned${
    hasPolygons ? ', &candidateCells, &candidateOwners' : ''
  })) { continue; }
  let objective = getObjective(&assigned, &predictions);
  if (!isFiniteBits(objective)) {
    state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 1.0;
    state[stateOffset + ${RANGE_STATE_WORD.iterationCount}u] = f32(iterationCount);
    return;
  }
  if (bestRange == 0.0 || objective < best || (objective == best && range < bestRange)) {
    best = objective;
    bestRange = range;
    bestFolds = assigned;
    ${hasPolygons ? 'bestCells = candidateCells; bestOwners = candidateOwners;' : ''}
  }
}
let converged = span / f32(intervalCount) <= rangeTolerance;
state[stateOffset + ${RANGE_STATE_WORD.iterationCount}u] = f32(iterationCount);
state[stateOffset + ${RANGE_STATE_WORD.converged}u] = f32(converged);
state[stateOffset + ${RANGE_STATE_WORD.iterationLimitReached}u] = f32(!converged);
state[stateOffset + ${RANGE_STATE_WORD.approximation}u] = f32(span > 0.0);
if (bestRange != 0.0) {
  publishFolds(&bestFolds);
  state[stateOffset + ${RANGE_STATE_WORD.outcome}u] = 0.0;
  state[stateOffset + ${RANGE_STATE_WORD.objective}u] = best;
  state[stateOffset + ${RANGE_STATE_WORD.range}u] = bestRange;
  ${
    hasPolygons
      ? /* wgsl */ `
  polygonScratch[polygonScratchOffset + ${BLOCK_POLYGON_ORIGIN_OFFSET}u] = bitcast<u32>(origin.x);
  polygonScratch[polygonScratchOffset + ${BLOCK_POLYGON_ORIGIN_OFFSET + 1}u] = bitcast<u32>(origin.y);
  for (var row = 0u; row < ROW_COUNT; row++) {
    let base = polygonScratchOffset + ${BLOCK_POLYGON_CELL_OFFSET}u + ${BLOCK_POLYGON_CELL_STRIDE}u * row;
    polygonScratch[base] = bestCells[row].x;
    polygonScratch[base + 1u] = bestCells[row].y;
    polygonScratch[base + 2u] = select(${MISSING_BLOCK_POLYGON_FOLD}u, bestFolds[row], bestOwners[row] == row);
    polygonScratch[base + 3u] = bestOwners[row];
  }
  `
      : ''
  }
}
`;
  return {declarations, body};
}
