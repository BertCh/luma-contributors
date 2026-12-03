// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkOptimizationStatusValues} from './network-optimization-status';
import {
  validateGPUNetworkTimeRoutingDeclarations,
  validateNetworkTimeRoutingResolvedRows
} from './network-time-routing-parameters';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkTimeRouting, type GPUNetworkTimeRoutingProps} from './gpu-network-time-routing';
import {getNetworkTimeRoutingOperationPorts} from './network-time-routing-operation-ports';

/** Shared shapes, model choices and graph-value names for FIFO routing operations. */
export type NetworkTimeRoutingOperationProps = Pick<
  GPUNetworkTimeRoutingProps,
  'id' | 'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'maximumRelaxations'
> & {
  stateCount: number;
  transitionCount: number;
  /** uint32 physical vertex per expanded state. */
  stateVertices: string;
  /** uint32x2 expanded-state endpoints per transition. */
  transitions: string;
  /** float32x2 affine costs, or transition-major piecewise samples. */
  costs: string;
  /** uint32, two rows: initial state, physical destination. */
  endpoints: string;
  /** float32, one relative departure. */
  departure: string;
  output: {
    arrivals: string;
    /** Relative seconds since departure, one per expanded state. */
    elapsedTimes?: string;
    predecessorTransitions: string;
    summary: string;
    status?: NetworkOptimizationStatusValues;
    /** CPU operation only: one representability word per state. */
    unrepresentable?: string;
  };
};

/** Graph-value names and schedule settings for bounded routing with waiting. */
export type NetworkScheduledRoutingOperationProps = Omit<
  NetworkTimeRoutingOperationProps,
  'costModel' | 'samplesPerTransition' | 'waitingPolicy' | 'maximumRelaxations'
> & {schedule: NonNullable<GPUNetworkTimeRoutingProps['schedule']>};

/**
 * GPU operation form. Every property is compile-time; graph contents are per-frame.
 * Declarations require 1–256 states, 0–4096 transitions, 0–65536 sweeps per solve and
 * 2–256 samples per piecewise transition. Resolved state/transition rows must match declarations.
 */
export class GPUNetworkTimeRoutingOperation extends GPUContributorOperation {
  constructor(
    inputProps: NetworkTimeRoutingOperationProps | NetworkScheduledRoutingOperationProps
  ) {
    const {props, inputs, outputs} = getNetworkTimeRoutingOperationPorts(inputProps);
    const id = props.id ?? 'network-time-routing';
    validateGPUNetworkTimeRoutingDeclarations(id, props);
    validateRequirement(
      id,
      props.output.unrepresentable === undefined,
      'output.unrepresentable requires CPUNetworkTimeRoutingOperation'
    );
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const stateVertices = getView('stateVertices', 'uint32');
        const transitions = getView('transitions', 'uint32x2');
        validateNetworkTimeRoutingResolvedRows(id, props, stateVertices.length, transitions.length);
        return new GPUNetworkTimeRouting({
          id: props.id,
          costModel: props.costModel,
          samplesPerTransition: props.samplesPerTransition,
          waitingPolicy: props.waitingPolicy,
          schedule: props.schedule,
          maximumRelaxations: props.maximumRelaxations,
          stateVertices,
          transitions,
          costs: getView('costs', 'float32x2'),
          endpoints: getView('endpoints', 'uint32'),
          departure: getView('departure', 'float32'),
          output: {
            arrivals: getView('arrivals', 'float32'),
            ...(props.output.elapsedTimes !== undefined
              ? {elapsedTimes: getView('elapsedTimes', 'float32')}
              : {}),
            predecessorTransitions: getView('predecessorTransitions', 'uint32'),
            summary: getView('summary', 'uint32'),
            status: Object.fromEntries(
              Object.entries(props.output.status ?? {}).flatMap(([name, value]) =>
                value === undefined ? [] : [[name, getView(name, 'uint32')]]
              )
            )
          }
        });
      }
    });
  }
}
