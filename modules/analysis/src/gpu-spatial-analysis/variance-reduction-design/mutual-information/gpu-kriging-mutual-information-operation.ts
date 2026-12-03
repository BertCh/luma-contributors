// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {resolveKrigingVarianceReductionSpatialContext} from '../gpu-kriging-variance-reduction';
import {
  GPUKrigingMutualInformation,
  type GPUKrigingMutualInformationProps
} from './gpu-kriging-mutual-information';
import {
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT
} from '../variance-reduction-parameters';

/** Graph value names for the GPU contributor operation and CPU twin. */
export type KrigingMutualInformationOperationProps = Pick<
  GPUKrigingMutualInformationProps,
  'id' | 'maximumIterations' | 'spatialContext'
> & {
  observationPositions: string;
  candidatePositions: string;
  targetPositions: string;
  parameters: string;
  observationCount: number;
  candidateCount: number;
  targetCount: number;
  output: {
    mutualInformation: string;
    selectedCandidateRows: string;
    selectedMutualInformation: string;
    validity: string;
    status: {iterationCount: string; converged: string; iterationLimitReached: string};
  };
};

/** Captures common graph ports for the two operation forms. @internal */
export function captureMutualInformationOperation(props: KrigingMutualInformationOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'spatialContext',
    'maximumIterations',
    'observationCount',
    'candidateCount',
    'targetCount',
    'observationPositions',
    'candidatePositions',
    'targetPositions',
    'parameters',
    'output'
  ]);
  const id = snapshot.id ?? 'kriging-mutual-information';
  validateRequirement(id, Boolean(snapshot.output), 'output must supply the graph value names');
  const ports = captureConstructionFields(snapshot.output, [
    'mutualInformation',
    'selectedCandidateRows',
    'selectedMutualInformation',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(ports.status),
    'output.status must supply the three iteration scalars'
  );
  const status = captureWritableStatusFields(
    id,
    ports.status,
    ['iterationCount', 'converged', 'iterationLimitReached'],
    'output.status',
    'resource-names'
  );
  const spatialContext = resolveKrigingVarianceReductionSpatialContext(id, snapshot.spatialContext);
  return {
    id,
    spatialContext,
    maximumIterations: snapshot.maximumIterations,
    observationCount: snapshot.observationCount,
    candidateCount: snapshot.candidateCount,
    targetCount: snapshot.targetCount,
    inputs: {
      observationPositions: snapshot.observationPositions,
      candidatePositions: snapshot.candidatePositions,
      targetPositions: snapshot.targetPositions,
      parameters: snapshot.parameters
    },
    outputs: {
      mutualInformation: {
        value: ports.mutualInformation,
        format: 'float32',
        length: snapshot.candidateCount
      },
      selectedCandidateRows: {
        value: ports.selectedCandidateRows,
        format: 'uint32',
        length: snapshot.maximumIterations
      },
      selectedMutualInformation: {
        value: ports.selectedMutualInformation,
        format: 'float32',
        length: snapshot.maximumIterations
      },
      validity: {value: ports.validity, format: 'uint32', length: 1},
      iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
      converged: {value: status.converged, format: 'uint32', length: 1},
      iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1}
    } as const
  };
}

/** Runs GPUKrigingMutualInformation through the mixed graph's command-operation lowerer. */
export class GPUKrigingMutualInformationOperation extends GPUContributorOperation {
  constructor(props: KrigingMutualInformationOperationProps) {
    const operation = captureMutualInformationOperation(props);
    const {
      id,
      spatialContext,
      maximumIterations,
      observationCount,
      candidateCount,
      targetCount,
      inputs,
      outputs
    } = operation;
    validateCapacity(
      id,
      'observationCount',
      observationCount,
      0,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE
    );
    validateCapacity(
      id,
      'candidateCount',
      candidateCount,
      1,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT
    );
    validateCapacity(
      id,
      'targetCount',
      targetCount,
      1,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      Math.min(candidateCount, GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS)
    );
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: ['selectedCandidateRows', 'selectedMutualInformation'],
      createContributor: getView => {
        const observationPositions = getView('observationPositions', 'float32x2');
        const candidatePositions = getView('candidatePositions', 'float32x2');
        const targetPositions = getView('targetPositions', 'float32x2');
        validateViewLength(id, 'observationPositions', observationPositions, observationCount);
        validateViewLength(id, 'candidatePositions', candidatePositions, candidateCount);
        validateViewLength(id, 'targetPositions', targetPositions, targetCount);
        return new GPUKrigingMutualInformation({
          id,
          spatialContext,
          maximumIterations,
          observationPositions,
          candidatePositions,
          targetPositions,
          parameters: getView('parameters', 'float32'),
          output: {
            mutualInformation: getView<'float32'>('mutualInformation'),
            selectedCandidateRows: getView<'uint32'>('selectedCandidateRows'),
            selectedMutualInformation: getView<'float32'>('selectedMutualInformation'),
            validity: getView<'uint32'>('validity'),
            status: {
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        });
      }
    });
  }
}
