// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {ROCKFALL_PARAMETER_PREFIX} from './terrain-rockfall-ensemble-parameters';
import {getRockfallSegmentWGSL, ROCKFALL_CELL_WORDS} from './terrain-rockfall-segments';
import {
  ROCKFALL_SWEEP_HEADER_WORDS,
  ROCKFALL_SWEEP_ROW_WORDS,
  ROCKFALL_SWEEP_WGSL,
  ROCKFALL_SWEPT_CONTACT_OUTCOME_WGSL
} from './terrain-rockfall-swept-contact';

export const ROCKFALL_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'unresolvedCount',
  'invalidCount',
  'approximation'
] as const;

// State header: active realizations, terminal unresolved, invalid subset, attempted steps.
export const ROCKFALL_STATE_PREFIX = 4;
// Per realization: outcome, previous cell, raw XYZ, energy, supported quiet time, native quiet time.
export const ROCKFALL_TRAJECTORY_WORDS = 8;

export function getRockfallStateWordCount(realizationCount: number, swept: boolean): number {
  const stateWords = ROCKFALL_STATE_PREFIX + ROCKFALL_TRAJECTORY_WORDS * realizationCount;
  return swept
    ? stateWords + ROCKFALL_SWEEP_HEADER_WORDS + ROCKFALL_SWEEP_ROW_WORDS * realizationCount
    : stateWords;
}

const SWEEP_STATE_BASE = `stateOffset + ${ROCKFALL_STATE_PREFIX}u + ${ROCKFALL_TRAJECTORY_WORDS}u * REALIZATION_COUNT`;
const SWEEP_ROW = `sweepState + ${ROCKFALL_SWEEP_HEADER_WORDS}u + index * ${ROCKFALL_SWEEP_ROW_WORDS}u`;

export function getRockfallStateInitializeBody(swept: boolean): string {
  return /* wgsl */ `
  if (index == 0u) {
    state[stateOffset] = REALIZATION_COUNT;
    state[stateOffset + 1u] = 0u;
    state[stateOffset + 2u] = 0u;
    state[stateOffset + 3u] = 0u;
  }
  let rowWord = stateOffset + ${ROCKFALL_STATE_PREFIX}u + index * ${ROCKFALL_TRAJECTORY_WORDS}u;
  state[rowWord] = 0u;
  state[rowWord + 1u] = 0xffffffffu;
  state[rowWord + 6u] = 0u;
  ${
    swept
      ? /* wgsl */ `
  let sweepState = ${SWEEP_STATE_BASE};
  let contactWord = ${SWEEP_ROW};
  if (index == 0u) { state[sweepState] = 0u; }
  state[contactWord + 5u] = 0u;`
      : ''
  }
`;
}

export function getRockfallSampleDeclarations(swept: boolean): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override VISIT_WORDS_PER_CELL: u32;
override INITIAL_SAMPLE: u32;
${getRockfallSegmentWGSL(swept)}
${swept ? `override REALIZATION_COUNT: u32;\n${ROCKFALL_SWEEP_WGSL}` : ''}

fn finishTrajectory(trajectoryWord: u32, bodyWord: u32, outcome: u32) {
  atomicStore(&state[trajectoryWord], outcome);
  atomicSub(&state[stateOffset], 1u);
  if (outcome >= MISSING_TERRAIN) {
    atomicAdd(&state[stateOffset + 1u], 1u);
  }
  if (outcome == INVALID_MOTION) {
    atomicAdd(&state[stateOffset + 2u], 1u);
  }
  // Published rigid-body sleep buffer: each realization owns one sphere. Freezing that
  // sphere prevents further integration and lets the ensemble scheduler retire its world.
  sleepStates[sleepStatesOffset + bodyWord + 1u] = 1.0;
}

fn motionAxisStalled(previous: f32, current: f32, velocity: f32, timeStep: f32) -> bool {
  let binade = bitcast<f32>(bitcast<u32>(previous) & 0x7f800000u);
  let halfSpacing = binade * 0.000000059604644775390625;
  // Suppress round-off in a quiet supported body's residual velocities.
  return current == previous && abs(velocity) >= 0.04 && abs(velocity * timeStep) <= halfSpacing;
}
`;
}

function getRockfallDiscreteValidationWGSL(stopTime: string): string {
  return /* wgsl */ `
  // Validate the entire observable part before publishing any of this step's energy. A
  // suspect underground endpoint could otherwise contaminate every earlier interval.
  let checked = walkSegment(segment, index, previousCell, false${stopTime});
  if (checked.outcome >= UNSAFE_CROSSING ||
      (INITIAL_SAMPLE != 0u && checked.outcome == EXITED)) {
    finishTrajectory(trajectoryWord, bodyWord, max(checked.outcome, MISSING_TERRAIN));
    return;
  }
`;
}

const ROCKFALL_SWEEP_CHECK_WGSL = /* wgsl */ `
  let sweepState = ${SWEEP_STATE_BASE};
  let contactWord = ${SWEEP_ROW};
  // The initial sample and repeated poses have no swept path. A rolled-back step
  // exposes the same position and follows the existing stationary-sample route.
  if (INITIAL_SAMPLE == 0u && any(position != worldFirst)) {
    let worldDelta = position - worldFirst;
    if (!isFiniteValue(dot(worldDelta, worldDelta))) {
      finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
      return;
    }
    let swept = walkSweptSegment(segment, worldFirst, position, previousCell);
    if (swept.outcome == SWEPT_CONTACT) {
      let contactTime = swept.hit.time;
      if (contactTime > 0.0) {
        _ = walkSegment(segment, index, previousCell, true, contactTime);
      }
      let attemptedSlots = atomicLoad(&state[contactWord + 5u]);
      let attemptedSlotTime = (f32(attemptedSlots) + contactTime) * timeStep;
      let energyAtContact = clamp(
        segment.firstEnergy + (segment.lastEnergy - segment.firstEnergy) * contactTime,
        min(segment.firstEnergy, segment.lastEnergy), max(segment.firstEnergy, segment.lastEnergy)
      );
      atomicStore(&state[contactWord], bitcast<u32>(swept.hit.point.x));
      atomicStore(&state[contactWord + 1u], bitcast<u32>(swept.hit.point.y));
      atomicStore(&state[contactWord + 2u], bitcast<u32>(swept.hit.point.z));
      atomicStore(&state[contactWord + 3u], bitcast<u32>(attemptedSlotTime));
      atomicStore(&state[contactWord + 4u], bitcast<u32>(energyAtContact));
      finishTrajectory(trajectoryWord, bodyWord, SWEPT_CONTACT);
      return;
    }
    if (swept.outcome >= UNSAFE_CROSSING) {
      if (swept.outcome == WALK_LIMIT) {
        atomicStore(&state[sweepState], 1u);
        if (swept.verifiedTime > 0.0) {
          _ = walkSegment(segment, index, previousCell, true, swept.verifiedTime);
        }
      }
      finishTrajectory(trajectoryWord, bodyWord, swept.outcome);
      return;
    }
  } else {
    ${getRockfallDiscreteValidationWGSL(', 1.0')}
  }
`;

export function getRockfallSampleBody(swept: boolean): string {
  return /* wgsl */ `
  if (INITIAL_SAMPLE == 0u && index == 0u) {
    atomicAdd(&state[stateOffset + 3u], 1u);
  }
  let trajectoryWord = stateOffset + ${ROCKFALL_STATE_PREFIX}u + index * ${ROCKFALL_TRAJECTORY_WORDS}u;
  if (atomicLoad(&state[trajectoryWord]) != IN_PROGRESS) { return; }

  // Two vec4 rows per upstream realization, sphere first.
  let bodyWord = index * 8u;
  let position = vec3f(
    positions[positionsOffset + bodyWord],
    positions[positionsOffset + bodyWord + 1u],
    positions[positionsOffset + bodyWord + 2u]
  );
  let translation = vec3f(
    velocities[velocitiesOffset + bodyWord],
    velocities[velocitiesOffset + bodyWord + 1u],
    velocities[velocitiesOffset + bodyWord + 2u]
  );
  let rotation = vec3f(
    angularVelocities[angularVelocitiesOffset + bodyWord],
    angularVelocities[angularVelocitiesOffset + bodyWord + 1u],
    angularVelocities[angularVelocitiesOffset + bodyWord + 2u]
  );
  let energy = 0.5 * (
    parameters[parametersOffset + 4u] * dot(translation, translation) +
    parameters[parametersOffset + 5u] * dot(rotation, rotation)
  );
  let gridPosition = toGrid(position);
  if (!isFiniteValue(gridPosition.x) || !isFiniteValue(gridPosition.y) ||
      !isFiniteValue(gridPosition.z) || !isFiniteValue(energy)) {
    finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
    return;
  }

  let previousCell = atomicLoad(&state[trajectoryWord + 1u]);
  let timeStep = parameters[parametersOffset + 11u];
  var segment = Segment(gridPosition, vec3f(0.0), energy, energy);
  ${swept ? 'var worldFirst = position;' : ''}
  if (INITIAL_SAMPLE == 0u) {
    let previous = vec3f(
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 2u])),
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 3u])),
      bitcast<f32>(atomicLoad(&state[trajectoryWord + 4u]))
    );
    if (motionAxisStalled(previous.x, position.x, translation.x, timeStep) ||
        motionAxisStalled(previous.y, position.y, translation.y, timeStep) ||
        motionAxisStalled(previous.z, position.z, translation.z, timeStep)) {
      finishTrajectory(trajectoryWord, bodyWord, INVALID_MOTION);
      return;
    }
    let start = toGrid(previous);
    let previousEnergy = bitcast<f32>(atomicLoad(&state[trajectoryWord + 5u]));
    segment = Segment(start, gridPosition - start, previousEnergy, energy);
    ${swept ? 'worldFirst = previous;' : ''}
  }

  ${swept ? ROCKFALL_SWEEP_CHECK_WGSL : getRockfallDiscreteValidationWGSL('')}
  let recorded = walkSegment(segment, index, previousCell, true${swept ? ', 1.0' : ''});
  if (recorded.outcome != IN_PROGRESS) {
    finishTrajectory(trajectoryWord, bodyWord, recorded.outcome);
    return;
  }

  atomicStore(&state[trajectoryWord + 1u], recorded.cell);
  atomicStore(&state[trajectoryWord + 2u], bitcast<u32>(position.x));
  atomicStore(&state[trajectoryWord + 3u], bitcast<u32>(position.y));
  atomicStore(&state[trajectoryWord + 4u], bitcast<u32>(position.z));
  atomicStore(&state[trajectoryWord + 5u], bitcast<u32>(energy));
  ${swept ? 'if (INITIAL_SAMPLE == 0u) { atomicAdd(&state[contactWord + 5u], 1u); }' : ''}

  let sleepAfter = parameters[parametersOffset + 12u];
  let nativeQuietTime = sleepStates[sleepStatesOffset + bodyWord];
  if (INITIAL_SAMPLE != 0u) {
    atomicStore(&state[trajectoryWord + 7u], bitcast<u32>(nativeQuietTime));
  } else if (sleepAfter > 0.0) {
    var quietTime = 0.0;
    let previousQuietTime = bitcast<f32>(atomicLoad(&state[trajectoryWord + 7u]));
    // Upstream advances this timer for a quiet accepted pose and restores it on rollback.
    if (nativeQuietTime > previousQuietTime &&
        dot(translation, translation) < 0.0016 && dot(rotation, rotation) < 0.0016 &&
        hasTerrainSupport(gridPosition)) {
      quietTime = bitcast<f32>(atomicLoad(&state[trajectoryWord + 6u])) + timeStep;
    }
    atomicStore(&state[trajectoryWord + 7u], bitcast<u32>(nativeQuietTime));
    atomicStore(&state[trajectoryWord + 6u], bitcast<u32>(quietTime));
    if (quietTime >= sleepAfter) {
      let cellWord = cellLedgerOffset + ${ROCKFALL_CELL_WORDS}u * recorded.cell;
      atomicAdd(&cellLedger[cellWord + 3u], 1u);
      finishTrajectory(trajectoryWord, bodyWord, STOPPED);
    }
  }
`;
}

export const ROCKFALL_SAMPLE_BODY = getRockfallSampleBody(false);

export const ROCKFALL_CONTACT_PUBLISH_BODY = /* wgsl */ `
  let sweepState = ${SWEEP_STATE_BASE};
  let contactWord = ${SWEEP_ROW};
  let trajectoryWord = stateOffset + ${ROCKFALL_STATE_PREFIX}u + index * ${ROCKFALL_TRAJECTORY_WORDS}u;
  let destination = positionAndTimeOffset + 4u * index;
  var contactData = vec4f(getNaN());
  var energy = getNaN();
  if (state[trajectoryWord] == SWEPT_CONTACT) {
    contactData = vec4f(
      bitcast<f32>(state[contactWord]), bitcast<f32>(state[contactWord + 1u]),
      bitcast<f32>(state[contactWord + 2u]), bitcast<f32>(state[contactWord + 3u])
    );
    energy = bitcast<f32>(state[contactWord + 4u]);
  }
  positionAndTime[destination] = contactData.x;
  positionAndTime[destination + 1u] = contactData.y;
  positionAndTime[destination + 2u] = contactData.z;
  positionAndTime[destination + 3u] = contactData.w;
  kineticEnergy[kineticEnergyOffset + index] = energy;
`;

export const ROCKFALL_CONTACT_PUBLISH_DECLARATIONS = /* wgsl */ `
${GET_NAN_WGSL}
override REALIZATION_COUNT: u32;
${ROCKFALL_SWEPT_CONTACT_OUTCOME_WGSL}
`;

export const ROCKFALL_RASTER_DECLARATIONS = /* wgsl */ `
${GET_NAN_WGSL}
override REALIZATION_COUNT: u32;
`;

export const ROCKFALL_RASTER_BODY = /* wgsl */ `
  let cellWord = cellLedgerOffset + ${ROCKFALL_CELL_WORDS}u * index;
  let usable = parameters[parametersOffset + ${ROCKFALL_PARAMETER_PREFIX}u + index] != 0.0;
  validity[validityOffset + index] = select(0u, 1u, usable);
  reachProbability[reachProbabilityOffset + index] =
    select(getNaN(), f32(cellLedger[cellWord]) / f32(REALIZATION_COUNT), usable);
  maximumKineticEnergy[maximumKineticEnergyOffset + index] =
    select(getNaN(), bitcast<f32>(cellLedger[cellWord + 2u]), usable);
  passageCounts[passageCountsOffset + index] = cellLedger[cellWord + 1u];
  stoppingCounts[stoppingCountsOffset + index] = cellLedger[cellWord + 3u];
`;

export function getRockfallStatusBody(swept: boolean): string {
  return /* wgsl */ `
  let activeCount = state[stateOffset];
  let terminalUnresolved = state[stateOffset + 1u];
  let closed = select(0u, 1u, activeCount == 0u && terminalUnresolved == 0u);
  complete[completeOffset] = closed;
  converged[convergedOffset] = closed;
  iterationCount[iterationCountOffset] = state[stateOffset + 3u];
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, 1u, activeCount != 0u${swept ? ` || state[${SWEEP_STATE_BASE}] != 0u` : ''});
  unresolvedCount[unresolvedCountOffset] = activeCount + terminalUnresolved;
  invalidCount[invalidCountOffset] = state[stateOffset + 2u];
  approximation[approximationOffset] = 1u;
`;
}

export const ROCKFALL_STATUS_BODY = getRockfallStatusBody(false);
