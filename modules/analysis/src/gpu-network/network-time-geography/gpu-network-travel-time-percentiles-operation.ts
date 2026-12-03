// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import type {NetworkTimeRoutingOperationProps} from '../network-optimization/gpu-network-time-routing-operation';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUNetworkTimeRoutingDeclarations,
  validateNetworkTimeRoutingResolvedRows,
  type NetworkTimeRoutingSchedule
} from '../network-optimization/network-time-routing-parameters';
import {
  GPUNetworkTravelTimePercentiles,
  GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_DEPARTURE_COUNT,
  GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_PERCENTILE_COUNT
} from './gpu-network-travel-time-percentiles';
import {getNetworkTravelTimePercentilesOperationPorts} from './network-travel-time-percentiles-operation-ports';

/** Shared graph-value names and compile-time shape for travel-time percentile twins. */
export type NetworkTravelTimePercentilesOperationProps = Omit<
  NetworkTimeRoutingOperationProps,
  'endpoints' | 'departure' | 'output'
> & {
  /** Closed departure windows or timetable legs. Use `schedule.maximumIterations` for the budget. */
  schedule?: NetworkTimeRoutingSchedule;
  vertexCount: number;
  departureCount: number;
  /** Percentages in (0, 100], not fractions: probability .95 is percentile 95. */
  percentiles: readonly number[];
  /** uint32, one row. */
  initialState: string;
  /** Float32 first departure and signed step. Schedule mode rounds the step product and sum separately. */
  window: string;
  output: {
    travelTimes: string;
    reachedCounts?: string;
    status?: string;
    /** CPU operation only: uint32 mask in the vertex-major selected percentile row domain. */
    unrepresentable?: string;
  };
};

/**
 * GPU operation form. Graph contents are per-frame; all properties are compile-time.
 * Declarations require positive vertexCount, 1–60 departures and 1–16 ascending finite
 * percentiles in (0,100]. Each departure allows 1–256 states, 0–4096 transitions,
 * 0–65536 sweeps and 2–256 samples per piecewise transition. Resolved state/transition
 * rows must match declarations before the contributor is constructed.
 */
export class GPUNetworkTravelTimePercentilesOperation extends GPUContributorOperation {
  constructor(inputProps: NetworkTravelTimePercentilesOperationProps) {
    const {props, inputs, outputs} = getNetworkTravelTimePercentilesOperationPorts(inputProps);
    const id = props.id ?? 'network-travel-time-percentiles';
    validateGPUNetworkTimeRoutingDeclarations(id, props);
    validateRequirement(
      id,
      props.output.unrepresentable === undefined,
      'output.unrepresentable requires CPUNetworkTravelTimePercentilesOperation'
    );
    validateCapacity(id, 'vertexCount', props.vertexCount);
    validateCapacity(
      id,
      'departureCount',
      props.departureCount,
      1,
      GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_DEPARTURE_COUNT
    );
    validateCapacity(
      id,
      'percentiles rows',
      props.percentiles.length,
      1,
      GPU_NETWORK_TRAVEL_TIME_PERCENTILES_MAXIMUM_PERCENTILE_COUNT
    );
    validateRequirement(
      id,
      props.percentiles.every(
        (percentile, index) =>
          Number.isFinite(percentile) &&
          percentile > 0 &&
          percentile <= 100 &&
          (index === 0 || percentile >= props.percentiles[index - 1])
      ),
      'percentiles must be ascending numbers in (0, 100]'
    );
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const stateVertices = getView('stateVertices', 'uint32');
        const transitions = getView('transitions', 'uint32x2');
        validateNetworkTimeRoutingResolvedRows(id, props, stateVertices.length, transitions.length);
        return new GPUNetworkTravelTimePercentiles({
          id: props.id,
          vertexCount: props.vertexCount,
          departureCount: props.departureCount,
          percentiles: props.percentiles,
          costModel: props.costModel,
          samplesPerTransition: props.samplesPerTransition,
          waitingPolicy: props.waitingPolicy,
          schedule: props.schedule,
          maximumRelaxations: props.maximumRelaxations,
          stateVertices,
          transitions,
          costs: getView('costs', 'float32x2'),
          initialState: getView('initialState', 'uint32'),
          window: getView('window', 'float32'),
          output: {
            travelTimes: getView('travelTimes', 'float32'),
            reachedCounts:
              props.output.reachedCounts === undefined
                ? undefined
                : getView('reachedCounts', 'uint32'),
            status: props.output.status === undefined ? undefined : getView('status', 'uint32')
          }
        });
      }
    });
  }
}
