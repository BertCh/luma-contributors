// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH,
  CELLULAR_AUTOMATON_PROBABILITY_SCALE,
  MAXIMUM_CELLULAR_AUTOMATON_STATES,
  type GPURasterCellularAutomatonBoundary,
  type GPURasterCellularAutomatonNeighborAggregation,
  type GPURasterCellularAutomatonNeighborhood
} from './cellular-automaton-parameters';

export function getCellularAutomatonStateDeclarations(
  stateCount: number,
  hasValidity: boolean
): string {
  return /* wgsl */ `
const STATE_COUNT = ${stateCount}u;
fn isCellEnabled(cellIndex: u32) -> bool {
  return ${hasValidity ? 'cellValidity[cellValidityOffset + cellIndex] != 0u' : 'true'};
}
`;
}

export function getCellularAutomatonInitBody(
  stateCount: number,
  transitionColumns: number,
  maximumSteps: number,
  armDispatch: string
): string {
  return /* wgsl */ `
let requestedSteps = parameters[parametersOffset];
let countedState = parameters[parametersOffset + 2u];
let fixedState = parameters[parametersOffset + 3u];
var valid = requestedSteps <= ${maximumSteps}u &&
  countedState < ${stateCount}u && fixedState < ${stateCount}u;
// This is the small rule table (at most 16 states by 121 columns), independent of raster size.
for (var entry = 0u; entry < ${stateCount * transitionColumns}u; entry++) {
  let ruleWord = parameters[parametersOffset + ${CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH}u + entry];
  valid = valid && ruleWord % ${MAXIMUM_CELLULAR_AUTOMATON_STATES}u < ${stateCount}u &&
    ruleWord / ${MAXIMUM_CELLULAR_AUTOMATON_STATES}u <= ${CELLULAR_AUTOMATON_PROBABILITY_SCALE}u;
}
let steps = select(0u, requestedSteps, valid);
runInfo[runInfoOffset] = steps;
runInfo[runInfoOffset + 1u] = u32(valid);
${armDispatch}
for (var stepIndex = steps; stepIndex < ${maximumSteps}u; stepIndex++) {
  dispatch[dispatchOffset + 3u * stepIndex] = 0u;
}
if ((steps & 1u) == 0u) { dispatch[dispatchOffset + ${maximumSteps * 3}u] = 0u; }
`;
}

export function getCellularAutomatonStepDeclarations(
  width: number,
  height: number,
  stateCount: number,
  hasValidity: boolean,
  boundaryMode: GPURasterCellularAutomatonBoundary,
  neighborAggregation: GPURasterCellularAutomatonNeighborAggregation
): string {
  const boundary = {
    fixed: `if (column < 0 || column >= WIDTH || row < 0 || row >= HEIGHT) {
    return getNeighborContribution(parameters[parametersOffset + 3u], countedState);
  }
  let sampleColumn = column;
  let sampleRow = row;`,
    wrap: `let sampleColumn = wrapCoordinate(column, WIDTH);
  let sampleRow = wrapCoordinate(row, HEIGHT);`,
    clamp: `let sampleColumn = clamp(column, 0, WIDTH - 1);
  let sampleRow = clamp(row, 0, HEIGHT - 1);`
  }[boundaryMode];
  return /* wgsl */ `
${PHILOX_WGSL}
${getCellularAutomatonStateDeclarations(stateCount, hasValidity)}
const WIDTH = ${width}i;
const HEIGHT = ${height}i;
override STEP_INDEX: u32;
fn wrapCoordinate(coordinate: i32, length: i32) -> i32 {
  if (coordinate < 0) { return length - 1; }
  if (coordinate == length) { return 0; }
  return coordinate;
}
fn getNeighborContribution(sampleState: u32, countedState: u32) -> u32 {
  return ${neighborAggregation === 'sum' ? 'sampleState' : 'u32(sampleState == countedState)'};
}
fn getNeighborValue(column: i32, row: i32, countedState: u32) -> u32 {
  ${boundary}
  let neighborIndex = u32(sampleRow) * u32(WIDTH) + u32(sampleColumn);
  let sampleState = source[sourceOffset + neighborIndex];
  return select(0u, getNeighborContribution(sampleState, countedState),
    isCellEnabled(neighborIndex) && sampleState < STATE_COUNT);
}
`;
}

export function getCellularAutomatonStepBody(
  transitionColumns: number,
  neighborhood: GPURasterCellularAutomatonNeighborhood
): string {
  return /* wgsl */ `
let previousState = source[sourceOffset + index];
var nextState = previousState;
if (isCellEnabled(index) && previousState < STATE_COUNT) {
  let column = i32(index % u32(WIDTH));
  let row = i32(index / u32(WIDTH));
  let countedState = parameters[parametersOffset + 2u];
  var neighborAggregate = getNeighborValue(column - 1, row, countedState)
    + getNeighborValue(column + 1, row, countedState)
    + getNeighborValue(column, row - 1, countedState)
    + getNeighborValue(column, row + 1, countedState);
  ${
    neighborhood === 'moore'
      ? `neighborAggregate += getNeighborValue(column - 1, row - 1, countedState)
    + getNeighborValue(column + 1, row - 1, countedState)
    + getNeighborValue(column - 1, row + 1, countedState)
    + getNeighborValue(column + 1, row + 1, countedState);`
      : ''
  }
  let ruleIndex = previousState * ${transitionColumns}u + neighborAggregate;
  let ruleWord = parameters[parametersOffset + ${CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH}u + ruleIndex];
  let threshold = ruleWord / ${MAXIMUM_CELLULAR_AUTOMATON_STATES}u;
  let targetState = ruleWord % ${MAXIMUM_CELLULAR_AUTOMATON_STATES}u;
  if (threshold == ${CELLULAR_AUTOMATON_PROBABILITY_SCALE}u) {
    nextState = targetState;
  } else if (threshold != 0u && targetState != previousState) {
    let counter = vec4<u32>(index, generation[generationOffset] + STEP_INDEX, 0u, 0u);
    let key = vec2<u32>(parameters[parametersOffset + 1u], ${PHILOX_PURPOSES.cellularAutomaton.id}u);
    let draw = philox4x32(counter, key).x >> 8u;
    nextState = select(previousState, targetState, draw < threshold);
  }
}
destination[destinationOffset + index] = nextState;
changes[changesOffset + index] += u32(nextState != previousState);
`;
}
