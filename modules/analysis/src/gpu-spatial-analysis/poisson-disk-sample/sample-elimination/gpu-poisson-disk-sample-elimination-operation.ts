// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {POISSON_STATUS_FIELDS, validatePoissonStatusFields} from '../gpu-poisson-disk-sample';
import {POISSON_MAXIMUM_CELL_COUNT} from '../poisson-disk-sample-parameters';
import {
  GPUPoissonDiskSampleElimination,
  type GPUPoissonDiskSampleEliminationProps,
  type GPUPoissonDiskSampleEliminationStatus
} from './gpu-poisson-disk-sample-elimination';
import {
  POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT,
  resolveSampleEliminationSettings,
  SAMPLE_ELIMINATION_ID
} from './sample-elimination-parameters';

/** Named graph ports shared by the GPU and CPU sample-elimination operations. */
export type PoissonDiskSampleEliminationOperationProps = Omit<
  GPUPoissonDiskSampleEliminationProps,
  'candidatePositions' | 'parameters' | 'output'
> & {
  candidatePositions: string;
  parameters?: string;
  capacity: number;
  output: {
    ids: string;
    positions: string;
    status: Record<keyof GPUPoissonDiskSampleEliminationStatus, string>;
  };
};

/** Snapshot graph names and compile-time props before the executor lowers the operation. */
export function captureSampleEliminationOperation(
  input: PoissonDiskSampleEliminationOperationProps
) {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'candidatePositions',
    'domainArea',
    'sampleCount',
    'maximumIterations',
    'seed',
    'parameters',
    'capacity',
    'output'
  ]);
  const id = props.id ?? SAMPLE_ELIMINATION_ID;
  validateCapacity(id, 'capacity', props.capacity, 0, POISSON_MAXIMUM_CELL_COUNT);
  const spatialContext = props.spatialContext
    ? snapshotConstructionSpatialContext(props.spatialContext)
    : undefined;
  validateRequirement(
    id,
    props.output && typeof props.output === 'object',
    'output must name positions, ids and status graph values'
  );
  const output = captureConstructionFields(props.output, ['ids', 'positions', 'status']);
  validateRequirement(
    id,
    output.status && typeof output.status === 'object',
    'output.status must contain the named graph values'
  );
  validatePoissonStatusFields(id, output.status);
  const status = captureConstructionFields(output.status, POISSON_STATUS_FIELDS);
  const inputs = {
    candidatePositions: props.candidatePositions,
    ...(props.parameters !== undefined ? {parameters: props.parameters} : {})
  };
  validateOperationGraphNames(id, inputs, {
    ids: output.ids,
    positions: output.positions,
    ...Object.fromEntries(POISSON_STATUS_FIELDS.map(field => [field, status[field]] as const))
  });
  return {props, id, spatialContext, output, status, inputs};
}

/** Weighted sample elimination as a named-value GPUGraph operation. */
export class GPUPoissonDiskSampleEliminationOperation extends GPUContributorOperation {
  constructor(input: PoissonDiskSampleEliminationOperationProps) {
    const {props, id, spatialContext, output, status, inputs} =
      captureSampleEliminationOperation(input);
    const settings = resolveSampleEliminationSettings(
      id,
      {...props, spatialContext},
      POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT
    );
    super({
      id,
      inputs,
      outputs: {
        ids: {value: output.ids, format: 'uint32', length: props.capacity},
        positions: {value: output.positions, format: 'float32x2', length: props.capacity},
        ...Object.fromEntries(
          POISSON_STATUS_FIELDS.map(
            field => [field, {value: status[field], format: 'uint32', length: 1}] as const
          )
        )
      },
      emptyOutputPorts: ['ids', 'positions'],
      createContributor: getView =>
        new GPUPoissonDiskSampleElimination({
          id,
          ...settings,
          parameters: inputs.parameters === undefined ? undefined : getView('parameters', 'uint32'),
          candidatePositions: getView('candidatePositions', 'float32x2'),
          output: {
            ids: getView('ids', 'uint32'),
            positions: getView('positions', 'float32x2'),
            status: {
              count: getView('count', 'uint32'),
              requiredCount: getView('requiredCount', 'uint32'),
              overflow: getView('overflow', 'uint32'),
              complete: getView('complete', 'uint32'),
              unresolvedCount: getView('unresolvedCount', 'uint32'),
              iterationCount: getView('iterationCount', 'uint32'),
              converged: getView('converged', 'uint32'),
              iterationLimitReached: getView('iterationLimitReached', 'uint32'),
              approximation: getView('approximation', 'uint32')
            }
          }
        })
    });
  }
}
