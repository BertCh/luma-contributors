// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {NetworkTimeRoutingOperationProps} from './gpu-network-time-routing-operation';

/** Cooperative reference routing bounds; CPU twins retain their independent size contract. */
export const MAXIMUM_STATE_COUNT = 256;
export const MAXIMUM_TRANSITION_COUNT = 4096;
export const MAXIMUM_SAMPLES_PER_TRANSITION = 256;
export const MAXIMUM_RELAXATIONS = 65536;

/** Cost rows are pairs of nonnegative times on one shared relative clock. */
export type NetworkTimeRoutingSchedule = {
  /** Two endpoint pairs per closed window, or one exactly timed departure/arrival pair per leg. */
  kind: 'time-windows' | 'transit-timetable';
  /** Shared clock for the schedule, query departure and reported arrivals. */
  temporalContext: GPUTemporalContext;
  /** Transition sweeps, including a final sweep with no improvements. Defaults to state count. */
  maximumIterations?: number;
};

const SCHEDULE_TEMPORAL_SUPPORT: GPUTemporalContextSupport = {
  encodings: ['float32-relative'],
  axisKinds: ['irregular']
};

type RoutingOptions = Pick<
  NetworkTimeRoutingOperationProps,
  'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'maximumRelaxations'
> & {schedule?: NetworkTimeRoutingSchedule};

/** Keep schedule controls and the clock description fixed while GPU view contents stay live. */
export function snapshotNetworkTimeRoutingSchedule(
  id: string,
  schedule: NetworkTimeRoutingSchedule
): NetworkTimeRoutingSchedule {
  validateRequirement(
    id,
    !!schedule && typeof schedule === 'object',
    'schedule must declare a kind and temporalContext'
  );
  const fields = captureConstructionFields(schedule, [
    'kind',
    'temporalContext',
    'maximumIterations'
  ]);
  validateRequirement(
    id,
    !!fields.temporalContext && typeof fields.temporalContext === 'object',
    'schedule.temporalContext must declare a float32-relative clock'
  );
  const context = captureConstructionFields(fields.temporalContext, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const {axis} = context;
  return Object.freeze({
    ...fields,
    temporalContext: Object.freeze({
      ...context,
      axis: axis?.kind === 'irregular' ? captureConstructionFields(axis, ['kind']) : axis
    })
  });
}

/** Model and waiting-policy semantics; each form applies its own sample and sweep bounds. */
export function validateNetworkTimeRoutingOptions(id: string, props: RoutingOptions): void {
  if (props.schedule !== undefined) {
    validateRequirement(
      id,
      !!props.schedule && typeof props.schedule === 'object',
      'schedule must declare a kind and temporalContext'
    );
    validateRequirement(
      id,
      props.schedule.kind === 'time-windows' || props.schedule.kind === 'transit-timetable',
      'schedule.kind must be time-windows or transit-timetable'
    );
    validateRequirement(
      id,
      props.costModel === undefined &&
        props.samplesPerTransition === undefined &&
        props.waitingPolicy === undefined &&
        props.maximumRelaxations === undefined,
      'schedule requires costModel, samplesPerTransition, waitingPolicy and maximumRelaxations to be omitted; use schedule.maximumIterations for the budget'
    );
    validateRequirement(
      id,
      !!props.schedule.temporalContext && typeof props.schedule.temporalContext === 'object',
      'schedule.temporalContext must declare a float32-relative clock'
    );
    resolveGPUTemporalContext(
      `${id} schedule.temporalContext`,
      props.schedule.temporalContext,
      SCHEDULE_TEMPORAL_SUPPORT
    );
    return;
  }
  validateRequirement(
    id,
    props.costModel === undefined ||
      props.costModel === 'affine-duration' ||
      props.costModel === 'piecewise-arrival',
    'costModel must be affine-duration or piecewise-arrival'
  );
  validateRequirement(
    id,
    props.waitingPolicy === undefined || props.waitingPolicy === 'wait-until-first-sample',
    'waitingPolicy must be wait-until-first-sample'
  );
  if (props.costModel !== 'piecewise-arrival')
    validateRequirement(
      id,
      props.samplesPerTransition === undefined && props.waitingPolicy === undefined,
      'samplesPerTransition and waitingPolicy require costModel piecewise-arrival'
    );
}

export function getNetworkTimeRoutingCostRowsPerTransition(props: RoutingOptions): number {
  if (props.schedule?.kind === 'time-windows') return 2;
  return props.costModel === 'piecewise-arrival' ? props.samplesPerTransition! : 1;
}

export function getNetworkTimeRoutingScheduleCostRequirement(
  kind: NetworkTimeRoutingSchedule['kind']
): string {
  return kind === 'time-windows'
    ? 'costs must hold 2 rows per transition for schedule.kind time-windows'
    : 'costs must hold 1 row per transition for schedule.kind transit-timetable';
}

export function validateNetworkTimeRoutingBudget(
  id: string,
  props: RoutingOptions,
  stateCount: number,
  maximum: number
): void {
  const scheduledBudget = props.schedule?.maximumIterations;
  validateCapacity(
    id,
    props.schedule ? 'schedule.maximumIterations' : 'maximumRelaxations',
    props.schedule
      ? scheduledBudget === undefined
        ? stateCount
        : scheduledBudget
      : (props.maximumRelaxations ?? stateCount),
    0,
    maximum
  );
}

/** Validate declarations without requiring bound graph views or constructing a contributor. */
export function validateGPUNetworkTimeRoutingDeclarations(
  id: string,
  props: RoutingOptions & {stateCount: number; transitionCount: number}
): void {
  validateNetworkTimeRoutingOptions(id, props);
  validateCapacity(id, 'stateCount', props.stateCount, 1, MAXIMUM_STATE_COUNT);
  validateCapacity(id, 'transitionCount', props.transitionCount, 0, MAXIMUM_TRANSITION_COUNT);
  if (props.costModel === 'piecewise-arrival')
    validateCapacity(
      id,
      'samplesPerTransition',
      props.samplesPerTransition as number,
      2,
      MAXIMUM_SAMPLES_PER_TRANSITION
    );
  validateNetworkTimeRoutingBudget(id, props, props.stateCount, MAXIMUM_RELAXATIONS);
}

/** Resolved view lengths are row counts, including the two-component transition format. */
export function validateNetworkTimeRoutingResolvedRows(
  id: string,
  props: {stateCount: number; transitionCount: number},
  stateRows: number,
  transitionRows: number
): void {
  validateRequirement(
    id,
    stateRows === props.stateCount,
    'stateVertices rows must equal stateCount'
  );
  validateRequirement(
    id,
    transitionRows === props.transitionCount,
    'transitions rows must equal transitionCount'
  );
}
