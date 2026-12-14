// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../operations/cpu-analysis-operation';
import {validateRequirement, validateViewLength} from '../kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../operations/cpu-operation-rows';
import {evaluateEnsembleCMAESModelOnCPU} from './cpu-ensemble-cma-es';
import {ENSEMBLE_CMA_ES_ID} from './ensemble-cma-es-parameters';
import {
  captureEnsembleBatchOperationProps,
  type CPUEnsembleCMAESBatchModel,
  type EnsembleCMAESBatchOperationProps
} from './gpu-ensemble-cma-es-batch-operation';
import {validateEnsembleBatchShape} from './gpu-ensemble-cma-es-batch';

/**
 * Score one packed candidate population. Unwritten lanes contain NaN.
 *
 * What differs from the GPU contributor:
 * - The CPU callback writes scores synchronously. Its numerical precision depends on the model.
 * - The CPU scorer has no GPU command-node or device binding budget.
 */
export function computeEnsembleCMAESBatchOnCPU(
  parameterCount: number,
  populationSize: number,
  parameters: Readonly<Float32Array>,
  seed: Readonly<Uint32Array>,
  evaluateModel: CPUEnsembleCMAESBatchModel
): Float32Array {
  validateEnsembleBatchShape(parameterCount, populationSize);
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    typeof evaluateModel === 'function',
    'evaluateModel must supply a CPU model adapter'
  );
  validateViewLength(ENSEMBLE_CMA_ES_ID, 'parameters', parameters, parameterCount * populationSize);
  validateViewLength(ENSEMBLE_CMA_ES_ID, 'seed', seed, 1);
  const scores = new Float32Array(populationSize).fill(NaN);
  evaluateEnsembleCMAESModelOnCPU(evaluateModel, {
    parameterCount,
    populationSize,
    parameters,
    seed: seed[0],
    scores
  });
  return scores;
}

/** CPU twin of the named GPU forward-batch operation. Uses the same port lengths and formats. */
export class CPUEnsembleCMAESBatchOperation extends CPUAnalysisOperation {
  constructor(props: EnsembleCMAESBatchOperationProps) {
    const {id, inputs, scores, parameterCount, populationSize, evaluateModel} =
      captureEnsembleBatchOperationProps(props);
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      typeof evaluateModel === 'function',
      'evaluateModel must supply a CPU model adapter'
    );
    super({
      id,
      inputs,
      outputs: {[scores]: {type: 'vector', format: 'float32', length: populationSize}},
      execute: ({inputs: inputRows}) => ({
        [scores]: computeEnsembleCMAESBatchOnCPU(
          parameterCount,
          populationSize,
          getCPUOperationFloat32Rows(ENSEMBLE_CMA_ES_ID, inputRows, 'parameters'),
          getCPUOperationUint32Rows(ENSEMBLE_CMA_ES_ID, inputRows, 'seed'),
          evaluateModel
        )
      })
    });
  }
}
