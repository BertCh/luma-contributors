// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {GPUNetworkCostMatrixResult} from '../../analysis-core/contracts/network-cost-matrix-result';
import {
  GPUNetworkStopTour,
  STOP_TOUR_STATUS_FIELDS,
  type GPUNetworkStopTourStatus
} from './gpu-network-stop-tour';
import {
  resolveGPUStopTourOptions,
  STOP_TOUR_DEFAULT_ID,
  type GPUNetworkStopTourMethod
} from './stop-tour-parameters';

/** Shared graph-value props for the GPU operation and CPU twin. */
export type NetworkStopTourOperationProps = {
  id?: string;
  stopCount: number;
  direction?: GPUNetworkCostMatrixResult['direction'];
  method?: GPUNetworkStopTourMethod;
  maximumIterations?: number;
  costs: string;
  startNodes: string;
  targetNodes: string;
  matrixConverged?: string;
  /** Optional matrix search budget failure, separate from the tour's output iteration flag. */
  matrixIterationLimitReached?: string;
  sourceComplete?: string;
  initialOrder?: string;
  stopIds?: string;
  output: {
    stopRows: string;
    stopNodes: string;
    sourceStopIds: string;
    cost: string;
    validity: string;
    status: Record<keyof GPUNetworkStopTourStatus, string>;
  };
};

/** Captures and validates the common logical ports independently of backend limits. @internal */
export function getStopTourOperationPorts(originalProps: NetworkStopTourOperationProps) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'stopCount',
    'direction',
    'method',
    'maximumIterations',
    'costs',
    'startNodes',
    'targetNodes',
    'matrixConverged',
    'matrixIterationLimitReached',
    'sourceComplete',
    'initialOrder',
    'stopIds',
    'output'
  ]);
  const {stopCount} = props;
  const id = props.id ?? STOP_TOUR_DEFAULT_ID;
  const direction = props.direction ?? 'start-to-target';
  validateRequirement(
    id,
    direction === 'start-to-target' || direction === 'target-to-start',
    "direction must be 'start-to-target' or 'target-to-start'"
  );
  validateRequirement(id, props.output != null, 'output must supply graph value destinations');
  const output = captureConstructionFields(props.output, [
    'stopRows',
    'stopNodes',
    'sourceStopIds',
    'cost',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    output.status != null,
    'output.status must supply all five status destinations'
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    STOP_TOUR_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  const inputs: Record<string, string> = {
    costs: props.costs,
    startNodes: props.startNodes,
    targetNodes: props.targetNodes
  };
  for (const port of [
    'matrixConverged',
    'matrixIterationLimitReached',
    'sourceComplete',
    'initialOrder',
    'stopIds'
  ] as const) {
    const value = props[port];
    if (value !== undefined) inputs[port] = value;
  }
  const outputs: Record<string, GPUContributorOperationOutput> = {
    stopRows: {value: output.stopRows, length: stopCount, format: 'uint32'},
    stopNodes: {value: output.stopNodes, length: stopCount, format: 'uint32'},
    sourceStopIds: {value: output.sourceStopIds, length: stopCount, format: 'uint32'},
    cost: {value: output.cost, length: 1, format: 'float32'},
    validity: {value: output.validity, length: 1, format: 'uint32'}
  };
  for (const port of STOP_TOUR_STATUS_FIELDS) {
    outputs[port] = {value: status[port], length: 1, format: 'uint32'};
  }
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
  );
  return {props, id, direction, inputs, outputs};
}

/** Vector graph form of the resident tour contributor. */
export class GPUNetworkStopTourOperation extends GPUContributorOperation {
  constructor(originalProps: NetworkStopTourOperationProps) {
    const {props, id, direction, inputs, outputs} = getStopTourOperationPorts(originalProps);
    const {stopCount} = props;
    resolveGPUStopTourOptions(
      id,
      stopCount,
      props.method,
      props.maximumIterations,
      props.initialOrder !== undefined
    );

    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUNetworkStopTour({
          id,
          method: props.method,
          maximumIterations: props.maximumIterations,
          initialOrder:
            props.initialOrder === undefined ? undefined : getView('initialOrder', 'uint32'),
          stopIds: props.stopIds === undefined ? undefined : getView('stopIds', 'uint32'),
          matrix: {
            values: getView('costs', 'float32'),
            startNodes: getView('startNodes', 'uint32'),
            targetNodes: getView('targetNodes', 'uint32'),
            converged:
              props.matrixConverged === undefined
                ? undefined
                : getView('matrixConverged', 'uint32'),
            iterationLimitReached:
              props.matrixIterationLimitReached === undefined
                ? undefined
                : getView('matrixIterationLimitReached', 'uint32'),
            sourceComplete:
              props.sourceComplete === undefined ? undefined : getView('sourceComplete', 'uint32'),
            startsPerRow: 1,
            rowCount: stopCount,
            columnCount: stopCount,
            direction
          },
          output: {
            stopRows: getView<'uint32'>('stopRows'),
            stopNodes: getView<'uint32'>('stopNodes'),
            sourceStopIds: getView<'uint32'>('sourceStopIds'),
            cost: getView<'float32'>('cost'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              converged: getView<'uint32'>('converged'),
              iterationCount: getView<'uint32'>('iterationCount'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        })
    });
  }
}
