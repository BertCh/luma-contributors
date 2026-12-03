// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCommandNodeBudget} from '../kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../operations/gpu-contributor-operation';
import type {CPUEnsembleCMAESModelContext} from './cpu-ensemble-cma-es';
import {ENSEMBLE_CMA_ES_BATCH_ID, ENSEMBLE_CMA_ES_ID} from './ensemble-cma-es-parameters';
import {
  GPUEnsembleCMAESBatch,
  validateEnsembleBatchShape,
  validateEnsembleModelAdapter,
  type GPUEnsembleCMAESModel
} from './gpu-ensemble-cma-es-batch';

export type CPUEnsembleCMAESBatchModel = (
  context: Omit<CPUEnsembleCMAESModelContext, 'iterationIndex'>
) => void;

/** Logical ports shared by both forward-batch operations. Supply the adapter for each route used. */
export type EnsembleCMAESBatchOperationProps = {
  readonly id?: string;
  readonly parameterCount: number;
  readonly populationSize: number;
  readonly parameters: string;
  readonly seed: string;
  readonly scores: string;
  readonly maximumModelCommandNodes: number;
  readonly addModelNodes?: GPUEnsembleCMAESModel;
  readonly evaluateModel?: CPUEnsembleCMAESBatchModel;
};

export function captureEnsembleBatchOperationProps(props: EnsembleCMAESBatchOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'parameterCount',
    'populationSize',
    'parameters',
    'seed',
    'scores',
    'maximumModelCommandNodes',
    'addModelNodes',
    'evaluateModel'
  ]);
  const {id = ENSEMBLE_CMA_ES_BATCH_ID, parameters, seed, scores} = snapshot;
  validateEnsembleBatchShape(snapshot.parameterCount, snapshot.populationSize);
  validateOperationGraphNames(ENSEMBLE_CMA_ES_ID, {parameters, seed}, {scores});
  return {...snapshot, id, inputs: {parameters, seed}};
}

/** Score one candidate population on the GPU using named graph ports. */
export class GPUEnsembleCMAESBatchOperation extends GPUContributorOperation {
  constructor(props: EnsembleCMAESBatchOperationProps) {
    const {
      id,
      inputs,
      scores,
      parameterCount,
      populationSize,
      addModelNodes,
      maximumModelCommandNodes
    } = captureEnsembleBatchOperationProps(props);
    validateEnsembleModelAdapter(maximumModelCommandNodes, addModelNodes);
    validateCommandNodeBudget(ENSEMBLE_CMA_ES_ID, 1 + maximumModelCommandNodes);
    super({
      id,
      inputs,
      outputs: {scores: {value: scores, format: 'float32', length: populationSize}},
      createContributor: getView =>
        new GPUEnsembleCMAESBatch({
          id,
          parameterCount,
          populationSize,
          maximumModelCommandNodes,
          addModelNodes,
          parameters: getView('parameters', 'float32'),
          seed: getView('seed', 'uint32'),
          scores: getView<'float32'>('scores')
        })
    });
  }
}
