// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getFieldSamplingWGSL} from '../vector-field-common/vector-field-sampling';
import {
  FLOW_PATHLINES_END_TIME,
  FLOW_PATHLINES_GRID_WORD_COUNT,
  FLOW_PATHLINES_MINIMUM_NORMAL,
  FLOW_PATHLINES_RELEASE_END_TIME,
  FLOW_PATHLINES_START_TIME,
  FLOW_PATHLINES_TIMES_START,
  FLOW_PATHLINES_TIME_STEP,
  GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT
} from './flow-pathlines-parameters';

/** Termination codes for the first word of each trace diagnostic. */
export enum GPUFlowPathlinesTermination {
  ReachedEndTime = 0,
  OutsideDomain = 1,
  MissingData = 2,
  NumericalFailure = 3,
  IterationLimitReached = 4,
  InvalidParameters = 5
}

const FINITE_VECTOR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isFiniteVector(value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
`;

type VelocityBandEncoding = {
  hasValidity: boolean;
  scale: number;
  offset: number;
  noDataValue?: number;
};

export function getVelocityStackBody(
  velocityX: VelocityBandEncoding,
  velocityY: VelocityBandEncoding
): string {
  const invalidComponent = (name: string, encoding: VelocityBandEncoding) => {
    const conditions = [`!isFiniteValue(raw${name})`];
    if (encoding.hasValidity) {
      conditions.push(`validity${name}[validity${name}Offset + index] == 0u`);
    }
    if (encoding.noDataValue !== undefined && Number.isFinite(encoding.noDataValue)) {
      conditions.push(`raw${name} == ${getWGSLFloatLiteral(encoding.noDataValue)}`);
    }
    return conditions.join(' || ');
  };
  return /* wgsl */ `
  let rawX = velocityX[velocityXOffset + index];
  let rawY = velocityY[velocityYOffset + index];
  var velocity = vec2<f32>(getNaN());
  if (!(${invalidComponent('X', velocityX)} || ${invalidComponent('Y', velocityY)})) {
    let decoded = vec2<f32>(
      rawX * ${getWGSLFloatLiteral(velocityX.scale)} + ${getWGSLFloatLiteral(velocityX.offset)},
      rawY * ${getWGSLFloatLiteral(velocityY.scale)} + ${getWGSLFloatLiteral(velocityY.offset)}
    );
    if (isFiniteVector(decoded)) { velocity = decoded; }
  }
  let address = fieldOffset + 2u * index;
  field[address] = velocity.x;
  field[address + 1u] = velocity.y;
`;
}

export const FLOW_PATHLINES_NUMERIC_WGSL = GET_NAN_WGSL + FINITE_VECTOR_WGSL;

function getTimingDeclarations(snapshotCount: number): string {
  return /* wgsl */ `
const START_TIME: u32 = ${FLOW_PATHLINES_START_TIME}u;
const END_TIME: u32 = ${FLOW_PATHLINES_END_TIME}u;
const TIME_STEP: u32 = ${FLOW_PATHLINES_TIME_STEP}u;
const RELEASE_END_TIME: u32 = ${FLOW_PATHLINES_RELEASE_END_TIME}u;
const FIRST_SNAPSHOT_TIME: u32 = ${FLOW_PATHLINES_TIMES_START}u;
const SNAPSHOT_COUNT: u32 = ${snapshotCount}u;
const GRID_START: u32 = FIRST_SNAPSHOT_TIME + SNAPSHOT_COUNT;
const FRAME_VALIDITY: u32 = GRID_START + ${FLOW_PATHLINES_GRID_WORD_COUNT}u;
const RELEASE_TIMES_START: u32 = FRAME_VALIDITY + 1u;
const MINIMUM_NORMAL: f32 = ${getWGSLFloatLiteral(FLOW_PATHLINES_MINIMUM_NORMAL)};
`;
}

export function getFlowPathlinesPlanWGSL(snapshotCount: number, releaseCount: number): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getTimingDeclarations(snapshotCount)}
var<workgroup> planInvalid: atomic<u32>;

fn readTiming(slot: u32) -> f32 {
  let value = timing[timingOffset + slot];
  // The shared float binary search orders negative zero separately. Canonicalize zero.
  return select(value, 0.0, value == 0.0);
}
${
  releaseCount > 0
    ? `
const RELEASE_COUNT: u32 = ${releaseCount}u;
const PLAN_WORKGROUP_SIZE: u32 = ${GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT}u;

fn getReleaseTime(slot: u32, first: f32, last: f32, span: f32) -> f32 {
  if (slot == 0u) { return first; }
  if (slot == RELEASE_COUNT - 1u) { return last; }
  let fraction = f32(slot) / f32(RELEASE_COUNT - 1u);
  return clamp(first + fraction * span, first, last);
}
`
    : ''
}
`;
}

export function getFlowPathlinesPlanBody(streakline: boolean): string {
  return /* wgsl */ `
  // A single workgroup. Each lane validates one snapshot and its preceding interval.
  if (index < SNAPSHOT_COUNT) {
    let slot = FIRST_SNAPSHOT_TIME + index;
    let timestamp = readTiming(slot);
    frame[frameOffset + slot] = timestamp;
    if (!isFiniteValue(timestamp)) { atomicOr(&planInvalid, 1u); }
    if (index > 0u) {
      let span = timestamp - readTiming(slot - 1u);
      if (!isFiniteValue(span) || span < MINIMUM_NORMAL) { atomicOr(&planInvalid, 1u); }
    }
  }
  if (index == 0u) {
    let startTime = readTiming(START_TIME);
    let endTime = readTiming(END_TIME);
    let timeStep = readTiming(TIME_STEP);
    let releaseEndTime = readTiming(RELEASE_END_TIME);
    if (!isFiniteValue(startTime) || !isFiniteValue(endTime) ||
        !isFiniteValue(timeStep) || timeStep < MINIMUM_NORMAL ||
        startTime > endTime || startTime < readTiming(FIRST_SNAPSHOT_TIME) ||
        endTime > readTiming(GRID_START - 1u)) {
      atomicOr(&planInvalid, 1u);
    }
    frame[frameOffset + START_TIME] = startTime;
    frame[frameOffset + END_TIME] = endTime;
    frame[frameOffset + TIME_STEP] = timeStep;
    frame[frameOffset + RELEASE_END_TIME] = releaseEndTime;
  }
  if (index < ${FLOW_PATHLINES_GRID_WORD_COUNT}u) {
    frame[frameOffset + GRID_START + index] = gridParameters[gridParametersOffset + index];
  }
  ${
    streakline
      ? `
  let firstRelease = readTiming(START_TIME);
  let lastRelease = readTiming(RELEASE_END_TIME);
  let releaseSpan = lastRelease - firstRelease;
  let releaseSpanValid = isFiniteValue(releaseSpan) && releaseSpan >= MINIMUM_NORMAL &&
    lastRelease <= readTiming(END_TIME);
  let releaseBase = frameOffset + RELEASE_TIMES_START;
  if (releaseSpanValid) {
    // At most MAXIMUM_RELEASE_COUNT / PLAN_WORKGROUP_SIZE (32) slots per lane.
    for (var slot = index; slot < RELEASE_COUNT; slot += PLAN_WORKGROUP_SIZE) {
      frame[releaseBase + slot] = getReleaseTime(slot, firstRelease, lastRelease, releaseSpan);
    }
  } else if (index == 0u) {
    atomicOr(&planInvalid, 1u);
  }
  storageBarrier();
  if (releaseSpanValid) {
    // Check the stored float32 values that all seed traces will actually consume.
    for (var slot = index + 1u; slot < RELEASE_COUNT; slot += PLAN_WORKGROUP_SIZE) {
      if (frame[releaseBase + slot] <= frame[releaseBase + slot - 1u]) {
        atomicOr(&planInvalid, 1u);
      }
    }
  }
  `
      : ''
  }
  workgroupBarrier();
  if (index == 0u) {
    let isValid = u32(atomicLoad(&planInvalid) == 0u);
    frame[frameOffset + FRAME_VALIDITY] = f32(isValid);
    approximation[approximationOffset] = isValid;
  }
`;
}

export function getClearFlowPathlinesBody(ribbon: boolean): string {
  const positionComponents = ribbon ? 4 : 2;
  const clearComponents = Array.from(
    {length: positionComponents},
    (_, component) => `positions[positionBase + ${component}u] = missing;`
  ).join('\n  ');
  return /* wgsl */ `
  let missing = getNaN();
  let positionBase = positionsOffset + ${positionComponents}u * index;
  ${clearComponents}
  let timeBase = timesOffset + 2u * index;
  times[timeBase] = missing;
  times[timeBase + 1u] = missing;
  validity[validityOffset + index] = 0u;
`;
}

export function getFlowPathlinesTraceWGSL(options: {
  width: number;
  height: number;
  snapshotCount: number;
  maximumIterations: number;
  slots: number;
  ribbon: boolean;
  streakline: boolean;
}): string {
  const {width, height, snapshotCount, maximumIterations, slots, ribbon, streakline} = options;
  // Use the particle-advection sampler unchanged except for the velocity-stack slice offset.
  const sampling = getFieldSamplingWGSL('field', width, height).replace(
    'fieldOffset + 2u',
    'fieldOffset + snapshotWordOffset + 2u'
  );
  return /* wgsl */ `
${FINITE_VECTOR_WGSL}
${streakline ? GET_NAN_WGSL : ''}
${ADDITION_ROUNDING_ERROR_WGSL}
${getTimingDeclarations(snapshotCount)}
${getBinarySearchWGSL('frame', 'f32', 'SnapshotTimes')}
var<private> snapshotWordOffset: u32;
${sampling}
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
const SLOTS: u32 = ${slots}u;
const CELL_COUNT: u32 = ${width * height}u;
const REACHED_END_TIME: u32 = ${GPUFlowPathlinesTermination.ReachedEndTime}u;
const OUTSIDE_DOMAIN: u32 = ${GPUFlowPathlinesTermination.OutsideDomain}u;
const MISSING_DATA: u32 = ${GPUFlowPathlinesTermination.MissingData}u;
const NUMERICAL_FAILURE: u32 = ${GPUFlowPathlinesTermination.NumericalFailure}u;
const ITERATION_LIMIT_REACHED: u32 = ${GPUFlowPathlinesTermination.IterationLimitReached}u;
const INVALID_PARAMETERS: u32 = ${GPUFlowPathlinesTermination.InvalidParameters}u;

struct FlowSample {
  value: vec2<f32>,
  code: u32,
}

struct FlowInterval {
  upperSnapshot: u32,
  anchor: f32,
  boundary: f32,
  duration: f32,
  durationCorrection: f32,
  snapshotSpan: f32,
  anchorOffset: f32,
  endsAtSnapshot: bool,
}

fn readFrame(slot: u32) -> f32 {
  return frame[frameOffset + slot];
}

fn readSnapshotTime(snapshot: u32) -> f32 {
  return readFrame(FIRST_SNAPSHOT_TIME + snapshot);
}

fn getUpperSnapshot(time: f32) -> u32 {
  let key = select(time, 0.0, time == 0.0);
  let upper = upperBoundSnapshotTimes(FIRST_SNAPSHOT_TIME + 1u, GRID_START, key);
  return min(upper - FIRST_SNAPSHOT_TIME, SNAPSHOT_COUNT - 1u);
}

fn getFlowInterval(anchor: f32, upper: u32, endTime: f32) -> FlowInterval {
  let lowerTime = readSnapshotTime(upper - 1u);
  let upperTime = readSnapshotTime(upper);
  let boundary = min(endTime, upperTime);
  let duration = boundary - anchor;
  let correction = getAdditionRoundingError(boundary, -anchor, duration);
  return FlowInterval(upper, anchor, boundary, duration, correction,
    upperTime - lowerTime, anchor - lowerTime, boundary == upperTime);
}

fn getGridOrigin() -> vec2<f32> {
  return vec2<f32>(readFrame(GRID_START + 4u), readFrame(GRID_START + 5u));
}

fn getPixel(position: vec2<f32>) -> vec2<f32> {
  let axisColumn = vec2<f32>(readFrame(GRID_START), readFrame(GRID_START + 1u));
  let axisRow = vec2<f32>(readFrame(GRID_START + 2u), readFrame(GRID_START + 3u));
  return vec2<f32>(dot(axisColumn, position), dot(axisRow, position));
}

fn sampleSnapshot(pixel: vec2<f32>, snapshot: u32) -> FlowSample {
  snapshotWordOffset = 2u * snapshot * CELL_COUNT;
  let result = sampleField(pixel, vec4<f32>(0.0, 0.0, 1.0, 1.0));
  if (result.z == 0.0) { return FlowSample(vec2<f32>(0.0), MISSING_DATA); }
  if (!isFiniteVector(result.xy)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  return FlowSample(result.xy, REACHED_END_TIME);
}

fn sampleVelocity(position: vec2<f32>, interval: FlowInterval, elapsed: f32, atUpper: bool) -> FlowSample {
  let pixel = getPixel(position);
  if (!isFiniteVector(pixel)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  if (any(pixel < vec2<f32>(0.0)) ||
      any(pixel >= vec2<f32>(f32(FIELD_WIDTH), f32(FIELD_HEIGHT)))) {
    return FlowSample(vec2<f32>(0.0), OUTSIDE_DOMAIN);
  }
  let upper = interval.upperSnapshot;
  if (atUpper) { return sampleSnapshot(pixel, upper); }
  if (elapsed == 0.0 && interval.anchorOffset == 0.0) { return sampleSnapshot(pixel, upper - 1u); }
  let lowerSample = sampleSnapshot(pixel, upper - 1u);
  if (lowerSample.code != REACHED_END_TIME) { return lowerSample; }
  let upperSample = sampleSnapshot(pixel, upper);
  if (upperSample.code != REACHED_END_TIME) { return upperSample; }
  let weight = clamp((interval.anchorOffset + elapsed) / interval.snapshotSpan, 0.0, 1.0);
  let blended = lowerSample.value * (1.0 - weight) + upperSample.value * weight;
  if (!isFiniteVector(blended)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  return FlowSample(blended, REACHED_END_TIME);
}

// The GPUParticleAdvection midpoint rule, with the stage velocity sampled at stage time.
fn advanceParticle(
  position: vec2<f32>,
  interval: FlowInterval,
  elapsed: f32,
  step: f32,
  nextElapsed: f32,
  atUpper: bool
) -> FlowSample {
  let first = sampleVelocity(position, interval, elapsed, false);
  if (first.code != REACHED_END_TIME) { return first; }
  let halfStep = 0.5 * step;
  let middle = sampleVelocity(position + halfStep * first.value, interval, elapsed + halfStep, false);
  if (middle.code != REACHED_END_TIME) { return middle; }
  let landing = position + step * middle.value;
  if (!isFiniteVector(landing + getGridOrigin())) { return FlowSample(landing, NUMERICAL_FAILURE); }
  let support = sampleVelocity(landing, interval, nextElapsed, atUpper);
  return FlowSample(landing, support.code);
}

fn writeVertex(row: u32, position: vec2<f32>, partner: vec2<f32>, time: f32, releaseTime: f32) {
  let origin = getGridOrigin();
  let published = position + origin;
  let positionBase = positionsOffset + ${ribbon ? 4 : 2}u * row;
  positions[positionBase] = published.x;
  positions[positionBase + 1u] = published.y;
  ${
    ribbon
      ? `
  let publishedPartner = partner + origin;
  positions[positionBase + 2u] = publishedPartner.x;
  positions[positionBase + 3u] = publishedPartner.y;`
      : '_ = partner;'
  }
  let timeBase = timesOffset + 2u * row;
  times[timeBase] = time;
  times[timeBase + 1u] = releaseTime;
  validity[validityOffset + row] = 1u;
}

fn writeDiagnostics(row: u32, code: u32, iterationCount: u32) {
  let word = traceDiagnosticsOffset + 4u * row;
  traceDiagnostics[word] = code;
  traceDiagnostics[word + 1u] = iterationCount;
  traceDiagnostics[word + 2u] = u32(code == ITERATION_LIMIT_REACHED);
  traceDiagnostics[word + 3u] = u32(code == REACHED_END_TIME);
}

${
  streakline
    ? `
fn writeLastAcceptedState(row: u32, published: vec2<f32>, time: f32, releaseTime: f32) {
  let word = lastAcceptedStateOffset + 4u * row;
  lastAcceptedState[word] = published.x;
  lastAcceptedState[word + 1u] = published.y;
  lastAcceptedState[word + 2u] = time;
  lastAcceptedState[word + 3u] = releaseTime;
}
`
    : ''
}
`;
}

export function getFlowPathlinesTraceBody(ribbon: boolean, streakline: boolean): string {
  return /* wgsl */ `
  ${
    streakline
      ? `
  let missing = getNaN();
  writeLastAcceptedState(index, vec2<f32>(missing), missing, missing);
  `
      : ''
  }
  if (readFrame(FRAME_VALIDITY) == 0.0) {
    writeDiagnostics(index, INVALID_PARAMETERS, 0u);
    return;
  }
  let endTime = readFrame(END_TIME);
  let nominalStep = readFrame(TIME_STEP);
  ${
    streakline
      ? `
  let seedIndex = index / SLOTS;
  let releaseSlot = index % SLOTS;
  let releaseTime = readFrame(RELEASE_TIMES_START + releaseSlot);
  `
      : `
  let seedIndex = index;
  let releaseTime = readFrame(START_TIME);
  let vertexBase = index * SLOTS;
  `
  }
  let origin = getGridOrigin();
  let seedBase = seedsOffset + 2u * seedIndex;
  var position = vec2<f32>(seeds[seedBase], seeds[seedBase + 1u]) - origin;
  var partner = vec2<f32>(0.0);
  let releaseUpper = getUpperSnapshot(releaseTime);
  var interval = getFlowInterval(releaseTime, releaseUpper, endTime);
  let releaseAtUpper = releaseTime == readSnapshotTime(releaseUpper);
  var code = sampleVelocity(position, interval, 0.0, releaseAtUpper).code;
  ${
    ribbon
      ? `
  let partnerBase = ribbonSeedsOffset + 2u * seedIndex;
  partner = vec2<f32>(ribbonSeeds[partnerBase], ribbonSeeds[partnerBase + 1u]) - origin;
  if (code == REACHED_END_TIME) {
    code = sampleVelocity(partner, interval, 0.0, releaseAtUpper).code;
  }
  `
      : ''
  }
  if (code != REACHED_END_TIME) {
    writeDiagnostics(index, code, 0u);
    return;
  }

  var publishedTime = releaseTime;
  var reachedEndTime = releaseTime == endTime;
  var elapsed = 0.0;
  var clockCorrection = 0.0;
  var iterationCount = 0u;
  ${!streakline ? 'writeVertex(vertexBase, position, partner, publishedTime, releaseTime);' : ''}
  // At most MAXIMUM_ITERATIONS steps per invocation, with no work after termination.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (reachedEndTime) { break; }
    // Take a physical step on the interval-local clock. The rounded output timestamp
    // never controls duration, interpolation or completion.
    let remaining = (interval.duration - elapsed) + (interval.durationCorrection - clockCorrection);
    let step = min(nominalStep, remaining);
    if (step < MINIMUM_NORMAL || !isFiniteValue(step)) {
      code = NUMERICAL_FAILURE;
      break;
    }
    let finishesInterval = step == remaining;
    let nextElapsed = elapsed + step;
    let nextCorrection = clockCorrection + getAdditionRoundingError(elapsed, step, nextElapsed);
    let fromElapsed = elapsed + clockCorrection;
    let toElapsed = nextElapsed + nextCorrection;
    let landsAtSnapshot = finishesInterval && interval.endsAtSnapshot;
    let next = advanceParticle(position, interval, fromElapsed, step, toElapsed, landsAtSnapshot);
    if (next.code != REACHED_END_TIME) {
      code = next.code;
      break;
    }
    ${
      ribbon
        ? `
    let nextPartner = advanceParticle(partner, interval, fromElapsed, step, toElapsed, landsAtSnapshot);
    if (nextPartner.code != REACHED_END_TIME) {
      code = nextPartner.code;
      break;
    }
    partner = nextPartner.value;
    `
        : ''
    }
    position = next.value;
    iterationCount += 1u;
    if (finishesInterval) {
      publishedTime = interval.boundary;
      reachedEndTime = interval.boundary == endTime;
      if (!reachedEndTime) {
        interval = getFlowInterval(interval.boundary, interval.upperSnapshot + 1u, endTime);
        elapsed = 0.0;
        clockCorrection = 0.0;
      }
    } else {
      elapsed = nextElapsed;
      clockCorrection = nextCorrection;
      publishedTime = min(interval.anchor + toElapsed, interval.boundary);
    }
    ${!streakline ? 'writeVertex(vertexBase + iterationCount, position, partner, publishedTime, releaseTime);' : ''}
  }

  if (code == REACHED_END_TIME && !reachedEndTime) { code = ITERATION_LIMIT_REACHED; }
  ${
    streakline
      ? `
  writeLastAcceptedState(index, position + origin, publishedTime, releaseTime);
  if (code == REACHED_END_TIME) { writeVertex(index, position, partner, publishedTime, releaseTime); }
  `
      : ''
  }
  writeDiagnostics(index, code, iterationCount);
`;
}

export function getFlowPathlinesRibbonWGSL(slots: number): string {
  return /* wgsl */ `
${FLOW_PATHLINES_NUMERIC_WGSL}
${GUARDED_ATAN2_WGSL}
const RIBBON_SLOTS: u32 = ${slots}u;

fn readCrossSection(row: u32) -> vec2<f32> {
  let word = positionsOffset + 4u * row;
  return vec2<f32>(positions[word + 2u] - positions[word], positions[word + 3u] - positions[word + 1u]);
}

fn getCrossSectionScale(crossSection: vec2<f32>) -> f32 {
  let scale = max(abs(crossSection.x), abs(crossSection.y));
  return select(0.0, scale, isFiniteVector(crossSection) && scale >= ${getWGSLFloatLiteral(FLOW_PATHLINES_MINIMUM_NORMAL)});
}
`;
}

export const FLOW_PATHLINES_RIBBON_BODY = /* wgsl */ `
  var width = getNaN();
  var twist = getNaN();
  if (validity[validityOffset + index] != 0u) {
    let crossSection = readCrossSection(index);
    let scale = getCrossSectionScale(crossSection);
    if (all(crossSection == vec2<f32>(0.0))) { width = 0.0; }
    if (scale > 0.0) {
      let direction = crossSection / scale;
      let lengthValue = scale * length(direction);
      if (isFiniteValue(lengthValue)) { width = lengthValue; }
      if (index % RIBBON_SLOTS == 0u) {
        twist = 0.0;
      } else if (validity[validityOffset + index - 1u] != 0u) {
        let previous = readCrossSection(index - 1u);
        let previousScale = getCrossSectionScale(previous);
        if (previousScale > 0.0) {
          let previousDirection = previous / previousScale;
          let cross = previousDirection.x * direction.y - previousDirection.y * direction.x;
          twist = guardedAtan2(cross, dot(previousDirection, direction));
        }
      }
    }
  }
  let word = ribbonGeometryOffset + 2u * index;
  ribbonGeometry[word] = width;
  ribbonGeometry[word + 1u] = twist;
`;
