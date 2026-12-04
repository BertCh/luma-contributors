// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_RELAXATIONS,
  MAXIMUM_TRANSITION_COUNT,
  snapshotNetworkTimeRoutingSchedule,
  validateNetworkTimeRoutingOptions
} from '../network-optimization/network-time-routing-parameters';
import {MAXIMUM_TRANSIT_CLOCK_SECOND} from '../network-optimization/time-routing-schedule/feed/network-transit-feed-parameters';
import {
  MAXIMUM_MULTIMODAL_STOP_COUNT,
  MULTIMODAL_TRANSFER_ID,
  type NetworkMultimodalTransition,
  type NetworkMultimodalTransferProps,
  type NetworkMultimodalTransferResult
} from './multimodal-transfer-parameters';

/**
 * Join a prepared transit timetable and directed static costs on one whole-second clock. Upload
 * the result to GPUNetworkTimeRouting, its named operation or its CPU twin. For scheduled travel
 * time percentiles, use endpoints[0] as the initial state and read the row for endpoints[1].
 *
 * Boarding and alighting use separate states, so every change between rides requires an explicit
 * transfer link. A ride already spanning multiple stops keeps the traveler aboard. The clock
 * ends inclusively at 2^24 seconds; costs and queries in this interval retain whole-second
 * precision. Each successful preparation returns fresh arrays. Keep the uploaded graph and
 * transitionDetails together for path decoding. uploadGPUNetworkMultimodalTransfer provides
 * storage for the zero-row transition and cost views when the graph has no edges.
 */
export function prepareGPUNetworkMultimodalTransfer(
  inputProps: NetworkMultimodalTransferProps
): NetworkMultimodalTransferResult {
  const id = MULTIMODAL_TRANSFER_ID;
  validateRequirement(
    id,
    !!inputProps && typeof inputProps === 'object',
    'props must supply timetable and directed walking links'
  );
  const fields = captureConstructionFields(inputProps, [
    'timetable',
    'access',
    'egress',
    'transfers',
    'directWalkSeconds',
    'maximumIterations'
  ]);
  const {access, egress, transfers = [], directWalkSeconds, maximumIterations} = fields;
  validateRequirement(
    id,
    !!fields.timetable && typeof fields.timetable === 'object',
    'timetable must be a prepared transit timetable'
  );
  const timetable = captureConstructionFields(fields.timetable, [
    'stopIds',
    'transitions',
    'costs',
    'schedule'
  ]);
  const {transitions: timetableTransitions, costs: timetableCosts} = timetable;
  validateRequirement(
    id,
    timetable.schedule?.kind === 'transit-timetable',
    'timetable.schedule.kind must be transit-timetable'
  );
  const schedule = {
    ...snapshotNetworkTimeRoutingSchedule(id, {
      kind: 'time-windows',
      temporalContext: timetable.schedule.temporalContext,
      maximumIterations
    }),
    kind: 'time-windows' as const
  };
  validateNetworkTimeRoutingOptions(id, {schedule});
  validateRequirement(
    id,
    schedule.temporalContext.unit === 'second',
    'timetable.schedule.temporalContext.unit must be second'
  );
  validateRequirement(id, Array.isArray(timetable.stopIds), 'timetable.stopIds must be an array');
  validateRequirement(
    id,
    timetableTransitions instanceof Uint32Array && timetableTransitions.length % 2 === 0,
    'timetable.transitions must be packed uint32x2 pairs'
  );
  validateRequirement(
    id,
    timetableCosts instanceof Float32Array,
    'timetable.costs must be packed float32x2 pairs'
  );
  validateViewLength(
    id,
    'timetable.costs (scalar words)',
    timetableCosts,
    timetableTransitions.length
  );
  validateRequirement(id, Array.isArray(access), 'access must be an array of stop links');
  validateRequirement(id, Array.isArray(egress), 'egress must be an array of stop links');
  validateRequirement(id, Array.isArray(transfers), 'transfers must be an array of transfer links');

  // Capture membership before reading link fields, which can be getters on caller objects.
  const stopIds = [...timetable.stopIds];
  const accessLinks = [...access];
  const egressLinks = [...egress];
  const transferLinks = [...transfers];
  validateCapacity(id, 'timetable.stopIds count', stopIds.length, 1, MAXIMUM_MULTIMODAL_STOP_COUNT);
  const timetableRowCount = timetableTransitions.length / 2;
  const transitionCount =
    timetableRowCount +
    accessLinks.length +
    egressLinks.length +
    transferLinks.length +
    Number(directWalkSeconds !== undefined);
  validateCapacity(id, 'combined transitionCount', transitionCount, 0, MAXIMUM_TRANSITION_COUNT);

  const originState = 0;
  const destinationState = 2 * stopIds.length + 1;
  const stateCount = destinationState + 1;
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations === undefined ? stateCount : maximumIterations,
    0,
    MAXIMUM_RELAXATIONS
  );

  const stopRows = new Map<string, number>();
  for (const [stopRow, stopId] of stopIds.entries()) {
    validateRequirement(
      id,
      typeof stopId === 'string' && stopId.length > 0 && !stopRows.has(stopId),
      'timetable.stopIds must contain unique nonempty strings'
    );
    stopRows.set(stopId, stopRow);
  }

  const transitions = new Uint32Array(2 * transitionCount);
  const costs = new Float32Array(4 * transitionCount);
  const transitionDetails: NetworkMultimodalTransition[] = [];

  // The router keeps the first equally early predecessor. Put the direct walk first.
  if (directWalkSeconds !== undefined) {
    validateCapacity(id, 'directWalkSeconds', directWalkSeconds, 0, MAXIMUM_TRANSIT_CLOCK_SECOND);
    appendWalk(originState, destinationState, directWalkSeconds, {
      kind: 'direct-walk',
      walkSeconds: directWalkSeconds
    });
  }
  for (const [linkRow, link] of accessLinks.entries()) {
    const path = `access[${linkRow}]`;
    validateRequirement(id, !!link && typeof link === 'object', `${path} must be a stop link`);
    const {stopId, walkSeconds, modeChangeSeconds = 0} = link;
    const stopRow = getStopRow(stopId, `${path}.stopId`);
    appendWalk(
      originState,
      getBoardingState(stopRow),
      getDuration(path, walkSeconds, modeChangeSeconds),
      {kind: 'access', stopId, walkSeconds, modeChangeSeconds}
    );
  }
  for (let timetableRow = 0; timetableRow < timetableRowCount; timetableRow++) {
    const offset = 2 * timetableRow;
    const fromStopRow = timetableTransitions[offset];
    const toStopRow = timetableTransitions[offset + 1];
    const departureTime = timetableCosts[offset];
    const arrivalTime = timetableCosts[offset + 1];
    validateRequirement(
      id,
      fromStopRow < stopIds.length && toStopRow < stopIds.length,
      `timetable.transitions[${timetableRow}] must index timetable.stopIds`
    );
    validateCapacity(
      id,
      `timetable.costs[${timetableRow}].departureTime`,
      departureTime,
      0,
      MAXIMUM_TRANSIT_CLOCK_SECOND
    );
    validateCapacity(
      id,
      `timetable.costs[${timetableRow}].arrivalTime`,
      arrivalTime,
      departureTime,
      MAXIMUM_TRANSIT_CLOCK_SECOND
    );
    appendTransition(
      getBoardingState(fromStopRow),
      getAlightingState(toStopRow),
      [departureTime, arrivalTime, departureTime, arrivalTime],
      {
        kind: 'transit',
        timetableRow,
        fromStopId: stopIds[fromStopRow],
        toStopId: stopIds[toStopRow],
        departureTime,
        arrivalTime
      }
    );
  }
  for (const [linkRow, link] of transferLinks.entries()) {
    const path = `transfers[${linkRow}]`;
    validateRequirement(id, !!link && typeof link === 'object', `${path} must be a transfer link`);
    const {fromStopId, toStopId, walkSeconds, modeChangeSeconds = 0} = link;
    const fromStopRow = getStopRow(fromStopId, `${path}.fromStopId`);
    const toStopRow = getStopRow(toStopId, `${path}.toStopId`);
    appendWalk(
      getAlightingState(fromStopRow),
      getBoardingState(toStopRow),
      getDuration(path, walkSeconds, modeChangeSeconds),
      {kind: 'transfer', fromStopId, toStopId, walkSeconds, modeChangeSeconds}
    );
  }
  for (const [linkRow, link] of egressLinks.entries()) {
    const path = `egress[${linkRow}]`;
    validateRequirement(id, !!link && typeof link === 'object', `${path} must be a stop link`);
    const {stopId, walkSeconds, modeChangeSeconds = 0} = link;
    const stopRow = getStopRow(stopId, `${path}.stopId`);
    appendWalk(
      getAlightingState(stopRow),
      destinationState,
      getDuration(path, walkSeconds, modeChangeSeconds),
      {kind: 'egress', stopId, walkSeconds, modeChangeSeconds}
    );
  }

  return {
    stateCount,
    transitionCount,
    formats: {
      stateVertices: 'uint32',
      transitions: 'uint32x2',
      costs: 'float32x2',
      endpoints: 'uint32'
    },
    stateVertices: Uint32Array.from({length: stateCount}, (_, state) => state),
    transitions,
    costs,
    endpoints: Uint32Array.of(originState, destinationState),
    schedule: Object.freeze(schedule),
    transitionDetails: Object.freeze(transitionDetails)
  };

  function getStopRow(stopId: string, path: string): number {
    const stopRow = stopRows.get(stopId);
    validateRequirement(id, stopRow !== undefined, `${path} must reference timetable.stopIds`);
    return stopRow;
  }

  function appendWalk(
    sourceState: number,
    destination: number,
    duration: number,
    detail: NetworkMultimodalTransition
  ): void {
    // Both endpoint pairs have duration d. Ending at the last feasible departure keeps all
    // four words exact, even when d is large or the query reaches the end of the clock.
    appendTransition(
      sourceState,
      destination,
      [0, duration, MAXIMUM_TRANSIT_CLOCK_SECOND - duration, MAXIMUM_TRANSIT_CLOCK_SECOND],
      detail
    );
  }

  function appendTransition(
    sourceState: number,
    destination: number,
    window: readonly [number, number, number, number],
    detail: NetworkMultimodalTransition
  ): void {
    const transitionRow = transitionDetails.length;
    transitions[2 * transitionRow] = sourceState;
    transitions[2 * transitionRow + 1] = destination;
    costs.set(window, 4 * transitionRow);
    transitionDetails.push(Object.freeze(detail));
  }
}

function getBoardingState(stopRow: number): number {
  return 2 * stopRow + 1;
}

function getAlightingState(stopRow: number): number {
  return 2 * stopRow + 2;
}

function getDuration(path: string, walkSeconds: number, modeChangeSeconds: number): number {
  const id = MULTIMODAL_TRANSFER_ID;
  validateCapacity(id, `${path}.walkSeconds`, walkSeconds, 0, MAXIMUM_TRANSIT_CLOCK_SECOND);
  validateCapacity(
    id,
    `${path}.modeChangeSeconds`,
    modeChangeSeconds,
    0,
    MAXIMUM_TRANSIT_CLOCK_SECOND
  );
  const duration = walkSeconds + modeChangeSeconds;
  validateCapacity(id, `${path} total seconds`, duration, 0, MAXIMUM_TRANSIT_CLOCK_SECOND);
  return duration;
}
