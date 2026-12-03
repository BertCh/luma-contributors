// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUKrigingVarianceReduction,
  resolveKrigingVarianceReductionSpatialContext,
  type GPUKrigingVarianceReductionProps
} from './gpu-kriging-variance-reduction';
import {
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT
} from './variance-reduction-parameters';

/** Graph value names for the GPU contributor operation and CPU twin. */
export type KrigingVarianceReductionOperationProps = Pick<
  GPUKrigingVarianceReductionProps,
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
    varianceReduction: string;
    selectedCandidateRows: string;
    selectedVarianceReduction: string;
    validity: string;
    status: {iterationCount: string; converged: string; iterationLimitReached: string};
  };
};

/** Captures common graph ports for the two operation forms. @internal */
export function captureVarianceReductionOperation(props: KrigingVarianceReductionOperationProps) {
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
  const id = snapshot.id ?? 'kriging-variance-reduction';
  validateRequirement(id, Boolean(snapshot.output), 'output must supply the graph value names');
  const ports = captureConstructionFields(snapshot.output, [
    'varianceReduction',
    'selectedCandidateRows',
    'selectedVarianceReduction',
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
      varianceReduction: {
        value: ports.varianceReduction,
        format: 'float32',
        length: snapshot.candidateCount
      },
      selectedCandidateRows: {
        value: ports.selectedCandidateRows,
        format: 'uint32',
        length: snapshot.maximumIterations
      },
      selectedVarianceReduction: {
        value: ports.selectedVarianceReduction,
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

/** Runs GPUKrigingVarianceReduction through the mixed graph's command-operation lowerer. */
export class GPUKrigingVarianceReductionOperation extends GPUContributorOperation {
  constructor(props: KrigingVarianceReductionOperationProps) {
    const operation = captureVarianceReductionOperation(props);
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
      emptyOutputPorts: ['selectedCandidateRows', 'selectedVarianceReduction'],
      createContributor: getView => {
        const observationPositions = getView('observationPositions', 'float32x2');
        const candidatePositions = getView('candidatePositions', 'float32x2');
        const targetPositions = getView('targetPositions', 'float32x2');
        validateViewLength(id, 'observationPositions', observationPositions, observationCount);
        validateViewLength(id, 'candidatePositions', candidatePositions, candidateCount);
        validateViewLength(id, 'targetPositions', targetPositions, targetCount);
        return new GPUKrigingVarianceReduction({
          id,
          spatialContext,
          maximumIterations,
          observationPositions,
          candidatePositions,
          targetPositions,
          parameters: getView('parameters', 'float32'),
          output: {
            varianceReduction: getView<'float32'>('varianceReduction'),
            selectedCandidateRows: getView<'uint32'>('selectedCandidateRows'),
            selectedVarianceReduction: getView<'float32'>('selectedVarianceReduction'),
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
