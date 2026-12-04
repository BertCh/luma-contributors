// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {MAXIMUM_TRANSIT_CLOCK_SECOND} from '../network-optimization/time-routing-schedule/feed/network-transit-feed-parameters';
import type {
  NetworkMultimodalTransition,
  NetworkMultimodalTransferResult
} from './multimodal-transfer-parameters';

const MISSING_STATE = 0xffffffff;

export type NetworkMultimodalRoutingReadback = {
  arrivals: Float32Array;
  predecessorTransitions: Uint32Array;
  /** Router summary [valid, converged, destination state, arrival time bits]. */
  summary: Uint32Array;
};

export type NetworkMultimodalJourneyLeg = {
  transition: NetworkMultimodalTransition;
  /** Actual start of this leg after any timetable wait. */
  departureTime: number;
  arrivalTime: number;
  /** Idle time before boarding a transit leg. Static legs report zero. */
  waitSeconds: number;
};

export type NetworkMultimodalJourney = {
  /** Destination arrival on the route clock, or Infinity when no label was published. */
  arrivalTime: number;
  legs: NetworkMultimodalJourneyLeg[];
  status: {
    /** One when the route is settled, including a certified unreachable result. */
    complete: 0 | 1;
    invalidCount: 0 | 1;
    iterationLimitReached: 0 | 1;
  };
};

/**
 * Decode a caller's readback from the unchanged prepared graph, using the same endpoints.
 * An unconverged route may have a finite incumbent arrival. Only a valid, converged
 * readback certifies a journey or proves that the destination is unreachable.
 * @throws If the routing summary contradicts the destination label or a settled parent
 *   chain disagrees with the prepared topology or journey times.
 */
export function readGPUNetworkMultimodalJourney(
  prepared: NetworkMultimodalTransferResult,
  readback: NetworkMultimodalRoutingReadback
): NetworkMultimodalJourney {
  const id = 'readGPUNetworkMultimodalJourney';
  const {arrivals, predecessorTransitions, summary} = readback;
  validateViewLength(id, 'readback.arrivals', arrivals, prepared.stateCount);
  validateViewLength(
    id,
    'readback.predecessorTransitions',
    predecessorTransitions,
    prepared.stateCount
  );
  validateViewLength(id, 'readback.summary', summary, 4);

  const valid = summary[0] === 1;
  const converged = summary[1] === 1;
  const status: NetworkMultimodalJourney['status'] = {
    complete: valid && converged ? 1 : 0,
    invalidCount: valid ? 0 : 1,
    iterationLimitReached: valid && !converged ? 1 : 0
  };
  const legs: NetworkMultimodalJourneyLeg[] = [];
  const destinationState = summary[2];
  if (!valid) return {arrivalTime: Infinity, legs, status};
  const [originState, expectedDestinationState] = prepared.endpoints;
  const arrivalTime = arrivals[expectedDestinationState];
  validateRequirement(
    id,
    destinationState === MISSING_STATE
      ? arrivalTime === Infinity
      : destinationState === expectedDestinationState && Number.isFinite(arrivalTime),
    'readback.summary destination state must match the destination label and prepared.endpoints'
  );
  const arrivalWords = new Uint32Array(arrivals.buffer, arrivals.byteOffset, arrivals.length);
  validateRequirement(
    id,
    summary[3] === arrivalWords[expectedDestinationState],
    'readback.summary arrival bits must match the destination label'
  );
  if (!status.complete || destinationState === MISSING_STATE) return {arrivalTime, legs, status};

  let state = destinationState;
  while (state !== originState && legs.length < prepared.stateCount) {
    const transitionRow = predecessorTransitions[state];
    const offset = 2 * transitionRow;
    const sourceState = prepared.transitions[offset];
    const transition = prepared.transitionDetails[transitionRow];
    validateRequirement(
      id,
      transition !== undefined &&
        sourceState < prepared.stateCount &&
        prepared.transitions[offset + 1] === state,
      'readback.predecessorTransitions must identify directed transitions into each journey state'
    );
    const readyTime = arrivals[sourceState];
    const legArrival = arrivals[state];
    const departureTime = transition.kind === 'transit' ? transition.departureTime : readyTime;
    if (transition.kind === 'transit') {
      validateRequirement(
        id,
        readyTime >= 0 && readyTime <= departureTime && legArrival === transition.arrivalTime,
        'readback.predecessorTransitions transit legs must be boardable and match the scheduled arrival'
      );
    } else {
      const duration =
        transition.walkSeconds +
        (transition.kind === 'direct-walk' ? 0 : transition.modeChangeSeconds);
      validateRequirement(
        id,
        readyTime >= 0 &&
          readyTime <= MAXIMUM_TRANSIT_CLOCK_SECOND - duration &&
          legArrival === Math.fround(readyTime + duration),
        'readback.predecessorTransitions walking legs must match the walk and mode-change duration'
      );
    }
    legs.push({
      transition,
      departureTime,
      arrivalTime: legArrival,
      waitSeconds: departureTime - readyTime
    });
    state = sourceState;
  }
  validateRequirement(
    id,
    state === originState,
    'readback.predecessorTransitions must reach the origin within stateCount steps'
  );
  legs.reverse();
  return {arrivalTime, legs, status};
}
