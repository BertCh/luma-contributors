// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/index';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getNetworkMetricWGSL} from '../network-spatial-context';
import {
  SYNTHETIC_ROAD_MAXIMUM_NOISE_FRACTION,
  SYNTHETIC_ROAD_MAXIMUM_SPACING,
  SYNTHETIC_ROAD_MINIMUM_SPACING,
  SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS as parameterWords
} from './synthetic-road-scene-parameters';

const MAXIMUM_ROAD_DEGREE = 8;
const MAXIMUM_NOISE_FRACTION_WORD = new Uint32Array(
  new Float32Array([SYNTHETIC_ROAD_MAXIMUM_NOISE_FRACTION]).buffer
)[0];

export const ROAD_SCENE_RANDOM_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
const DIAGONAL_DRAW: u32 = 0x524f4100u;
const ORIGIN_DRAW: u32 = 0x524f4101u;
const TURN_DRAW: u32 = 0x524f4102u;
const FIRST_AXIS_NOISE_DRAW: u32 = 0x524f4103u;
const SECOND_AXIS_NOISE_DRAW: u32 = 0x524f4104u;

fn getRoadRandomKey(identity: u32, step: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(
    parameters[parametersOffset + ${parameterWords.seed}u],
    parameters[parametersOffset + ${parameterWords.scenario}u],
    identity, step, draw
  );
}
`;

export const ROAD_SCENE_PARAMETER_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
const MINIMUM_SPACING: f32 = ${getWGSLFloatLiteral(SYNTHETIC_ROAD_MINIMUM_SPACING)};
const MAXIMUM_SPACING: f32 = ${getWGSLFloatLiteral(SYNTHETIC_ROAD_MAXIMUM_SPACING)};
const MAXIMUM_NOISE_FRACTION_WORD: u32 = ${MAXIMUM_NOISE_FRACTION_WORD}u;

fn getRoadSpacing() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + ${parameterWords.roadSpacing}u]);
}

fn getTimeStepSeconds() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + ${parameterWords.timeStepSeconds}u]);
}

fn getObservationNoiseWord() -> u32 {
  return parameters[parametersOffset + ${parameterWords.observationNoiseFraction}u];
}

fn isRoadSpacingValid(value: f32) -> bool {
  return isFiniteValue(value) && value >= MINIMUM_SPACING && value <= MAXIMUM_SPACING;
}

fn hasValidRoadParameters() -> bool {
  // Inspect the raw encoding so a negative subnormal cannot be flushed to zero during validation.
  let noiseWord = getObservationNoiseWord();
  return isRoadSpacingValid(getRoadSpacing()) && isRoadSpacingValid(getTimeStepSeconds()) &&
    (noiseWord <= MAXIMUM_NOISE_FRACTION_WORD || noiseWord == 0x80000000u);
}
`;

export const ROAD_SCENE_NEIGHBORS_WGSL = /* wgsl */ `
${ROAD_SCENE_RANDOM_WGSL}
override COLUMN_COUNT: u32;
override ROW_COUNT: u32;
const MAXIMUM_ROAD_DEGREE: u32 = ${MAXIMUM_ROAD_DEGREE}u;

struct RoadNeighbors {
  rows: array<u32, MAXIMUM_ROAD_DEGREE>,
  degree: u32
}

fn hasRisingDiagonal(column: u32, row: u32) -> bool {
  let blockRow = row * (COLUMN_COUNT - 1u) + column;
  return (counterRandomUint32(getRoadRandomKey(blockRow, 0u, DIAGONAL_DRAW)) & 1u) != 0u;
}

fn getRoadNeighbors(nodeRow: u32) -> RoadNeighbors {
  let column = nodeRow % COLUMN_COUNT;
  let row = nodeRow / COLUMN_COUNT;
  let hasWest = column > 0u;
  let hasEast = column + 1u < COLUMN_COUNT;
  let hasSouth = row > 0u;
  let hasNorth = row + 1u < ROW_COUNT;
  var result: RoadNeighbors;

  // Emit node rows in ascending order, including the matching end of each diagonal.
  if (hasSouth) {
    if (hasWest && hasRisingDiagonal(column - 1u, row - 1u)) {
      result.rows[result.degree] = nodeRow - COLUMN_COUNT - 1u;
      result.degree += 1u;
    }
    result.rows[result.degree] = nodeRow - COLUMN_COUNT;
    result.degree += 1u;
    if (hasEast && !hasRisingDiagonal(column, row - 1u)) {
      result.rows[result.degree] = nodeRow - COLUMN_COUNT + 1u;
      result.degree += 1u;
    }
  }
  if (hasWest) {
    result.rows[result.degree] = nodeRow - 1u;
    result.degree += 1u;
  }
  if (hasEast) {
    result.rows[result.degree] = nodeRow + 1u;
    result.degree += 1u;
  }
  if (hasNorth) {
    if (hasWest && !hasRisingDiagonal(column - 1u, row)) {
      result.rows[result.degree] = nodeRow + COLUMN_COUNT - 1u;
      result.degree += 1u;
    }
    result.rows[result.degree] = nodeRow + COLUMN_COUNT;
    result.degree += 1u;
    if (hasEast && hasRisingDiagonal(column, row)) {
      result.rows[result.degree] = nodeRow + COLUMN_COUNT + 1u;
      result.degree += 1u;
    }
  }
  return result;
}
`;

export const ROAD_SCENE_DEGREE_BODY_WGSL = /* wgsl */ `
  var degree = 0u;
  if (index < NODE_COUNT) {
    degree = getRoadNeighbors(index).degree;
  }
  degrees[degreesOffset + index] = degree;
`;

const ROAD_NODE_POSITION_WGSL = /* wgsl */ `
fn getRoadNodePosition(nodeRow: u32, spacing: f32) -> vec2<f32> {
  return vec2<f32>(f32(nodeRow % COLUMN_COUNT), f32(nodeRow / COLUMN_COUNT)) * spacing;
}
`;

export const ROAD_SCENE_EDGES_WGSL = /* wgsl */ `
${ROAD_SCENE_NEIGHBORS_WGSL}
${ROAD_SCENE_PARAMETER_WGSL}
${getNetworkMetricWGSL(undefined)}
${ROAD_NODE_POSITION_WGSL}
`;

export const ROAD_SCENE_EDGES_BODY_WGSL = /* wgsl */ `
  var adjacent = getRoadNeighbors(index);
  let firstEdge = offsets[offsetsOffset + index];
  let spacing = getRoadSpacing();
  let valid = hasValidRoadParameters();
  var position = vec2<f32>(getNaN());
  if (valid) {
    position = getRoadNodePosition(index, spacing);
  }
  nodePositions[nodePositionsOffset + 2u * index] = position.x;
  nodePositions[nodePositionsOffset + 2u * index + 1u] = position.y;
  for (var slot = 0u; slot < MAXIMUM_ROAD_DEGREE; slot += 1u) {
    if (slot >= adjacent.degree) { break; }
    let neighbor = adjacent.rows[slot];
    let edgeRow = firstEdge + slot;
    neighbors[neighborsOffset + edgeRow] = neighbor;
    var weight = getNaN();
    if (valid) {
      weight = networkDistance(position, getRoadNodePosition(neighbor, spacing));
    }
    weights[weightsOffset + edgeRow] = weight;
  }
`;

export const ROAD_SCENE_WALK_WGSL = /* wgsl */ `
${ROAD_SCENE_RANDOM_WGSL}
override TRACK_COUNT: u32;
override NODE_COUNT: u32;
override STEPS_PER_TRACK: u32;
const MAXIMUM_ROAD_DEGREE: u32 = ${MAXIMUM_ROAD_DEGREE}u;
const MISSING_NODE: u32 = 0xffffffffu;
`;

export const ROAD_SCENE_WALK_BODY_WGSL = /* wgsl */ `
  let trackId = trackIds[trackIdsOffset + index];
  let origin = counterRandomUint32(getRoadRandomKey(trackId, 0u, ORIGIN_DRAW)) % NODE_COUNT;
  let firstTraversal = index * STEPS_PER_TRACK;
  var currentNode = origin;
  var previousNode = MISSING_NODE;
  for (var step = 0u; step < STEPS_PER_TRACK; step += 1u) {
    let firstEdge = offsets[offsetsOffset + currentNode];
    let lastEdge = offsets[offsetsOffset + currentNode + 1u];
    let choiceCount = lastEdge - firstEdge - select(0u, 1u, previousNode != MISSING_NODE);
    let word = counterRandomUint32(getRoadRandomKey(trackId, step, TURN_DRAW));
    var edgeRow = firstEdge + word % choiceCount;
    if (previousNode != MISSING_NODE) {
      // The reverse arc exists. Skip its slot if it is at or before the chosen rank.
      for (var slot = 0u; slot < MAXIMUM_ROAD_DEGREE; slot += 1u) {
        let candidateEdge = firstEdge + slot;
        if (candidateEdge > edgeRow) { break; }
        if (neighbors[neighborsOffset + candidateEdge] == previousNode) {
          edgeRow += 1u;
          break;
        }
      }
    }
    edgeRows[edgeRowsOffset + firstTraversal + step] = edgeRow;
    previousNode = currentNode;
    currentNode = neighbors[neighborsOffset + edgeRow];
  }
  odPairs[odPairsOffset + 2u * index] = origin;
  odPairs[odPairsOffset + 2u * index + 1u] = currentNode;
  counts[countsOffset + index] = STEPS_PER_TRACK;
  trackOffsets[trackOffsetsOffset + index] = 2u * firstTraversal;
  if (index == 0u) {
    trackOffsets[trackOffsetsOffset + TRACK_COUNT] = 2u * TRACK_COUNT * STEPS_PER_TRACK;
  }
`;

export const ROAD_SCENE_OBSERVATIONS_WGSL = /* wgsl */ `
${ROAD_SCENE_RANDOM_WGSL}
${ROAD_SCENE_PARAMETER_WGSL}
${getNetworkMetricWGSL(undefined)}
override COLUMN_COUNT: u32;
override STEPS_PER_TRACK: u32;
${ROAD_NODE_POSITION_WGSL}
`;

export const ROAD_SCENE_OBSERVATIONS_BODY_WGSL = /* wgsl */ `
  var cleanPosition = vec2<f32>(getNaN());
  var observedPosition = cleanPosition;
  var time = getNaN();
  if (hasValidRoadParameters()) {
    let traversalRow = index / 2u;
    let track = traversalRow / STEPS_PER_TRACK;
    let step = traversalRow % STEPS_PER_TRACK;
    let fix = index % 2u;
    let fixWithinTrack = step * 2u + fix;
    var start = odPairs[odPairsOffset + 2u * track];
    if (step != 0u) {
      let previousEdge = edgeRows[edgeRowsOffset + traversalRow - 1u];
      start = neighbors[neighborsOffset + previousEdge];
    }
    let edgeRow = edgeRows[edgeRowsOffset + traversalRow];
    let end = neighbors[neighborsOffset + edgeRow];
    let fraction = select(0.25, 0.75, fix == 1u);
    let spacing = getRoadSpacing();
    cleanPosition = networkInterpolate(
      getRoadNodePosition(start, spacing), getRoadNodePosition(end, spacing), fraction
    );
    observedPosition = cleanPosition;
    let noiseAmplitude = spacing * bitcast<f32>(getObservationNoiseWord());
    if (noiseAmplitude > 0.0) {
      let trackId = trackIds[trackIdsOffset + track];
      let noiseFractions = vec2<f32>(
        counterRandomUniform(getRoadRandomKey(trackId, fixWithinTrack, FIRST_AXIS_NOISE_DRAW)),
        counterRandomUniform(getRoadRandomKey(trackId, fixWithinTrack, SECOND_AXIS_NOISE_DRAW))
      );
      observedPosition += noiseAmplitude * (2.0 * noiseFractions - vec2<f32>(1.0));
    }
    time = f32(fixWithinTrack) * getTimeStepSeconds();
  }
  cleanPositions[cleanPositionsOffset + 2u * index] = cleanPosition.x;
  cleanPositions[cleanPositionsOffset + 2u * index + 1u] = cleanPosition.y;
  positions[positionsOffset + 2u * index] = observedPosition.x;
  positions[positionsOffset + 2u * index + 1u] = observedPosition.y;
  timestamps[timestampsOffset + index] = time;
`;
