// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {GLOBAL_POISSON_GLM_STATUS_FIELDS, GPUGlobalPoissonGLM} from './gpu-global-poisson-glm';
import {
  GLOBAL_POISSON_GLM_ID,
  validateGlobalPoissonGLMOptions,
  type GlobalPoissonGLMOptions
} from './global-poisson-glm-parameters';

/** Same shape and logical graph value names for the GPU and CPU operations. */
export type GlobalPoissonGLMOperationProps = GlobalPoissonGLMOptions & {
  id?: string;
  rowCount: number;
  response: string;
  predictors?: string;
  offset?: string;
  mask?: string;
  parameters: string;
  output: {
    fittedMeans: string;
    coefficients: string;
    validity: string;
    status: {
      validCount: string;
      invalidCount: string;
      iterationCount: string;
      converged: string;
      iterationLimitReached: string;
      code: string;
    };
  };
};

/** @internal Capture both graph forms' shapes and port maps before deferred execution. */
export function getGlobalPoissonGLMOperationPorts(
  props: GlobalPoissonGLMOperationProps,
  gpu: boolean
) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'rowCount',
    'predictorCount',
    'maximumIterations',
    'response',
    'predictors',
    'offset',
    'mask',
    'parameters',
    'output'
  ]);
  const id = snapshot.id ?? GLOBAL_POISSON_GLM_ID;
  const {rowCount, predictorCount, maximumIterations} = snapshot;
  const shape = {predictorCount, maximumIterations};
  validateGlobalPoissonGLMOptions(id, shape, rowCount, gpu);
  validateRequirement(
    id,
    (predictorCount === 0) === (snapshot.predictors === undefined),
    'predictors must be supplied exactly when predictorCount is positive'
  );
  validateRequirement(
    id,
    snapshot.output != null,
    'output must supply all result graph value names'
  );
  const output = captureConstructionFields(snapshot.output, [
    'fittedMeans',
    'coefficients',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    output.status != null,
    'output.status must supply all status graph value names'
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    GLOBAL_POISSON_GLM_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  const inputs = {
    response: snapshot.response,
    parameters: snapshot.parameters,
    ...(snapshot.predictors === undefined ? {} : {predictors: snapshot.predictors}),
    ...(snapshot.offset === undefined ? {} : {offset: snapshot.offset}),
    ...(snapshot.mask === undefined ? {} : {mask: snapshot.mask})
  };
  const outputNames = {
    fittedMeans: output.fittedMeans,
    coefficients: output.coefficients,
    validity: output.validity,
    validCount: status.validCount,
    invalidCount: status.invalidCount,
    iterationCount: status.iterationCount,
    converged: status.converged,
    iterationLimitReached: status.iterationLimitReached,
    code: status.code
  };
  validateOperationGraphNames(id, inputs, outputNames);
  const outputs = Object.fromEntries(
    Object.entries(outputNames).map(([port, value]) => {
      const numeric = port === 'fittedMeans' || port === 'coefficients';
      return [
        port,
        {
          value,
          format: numeric ? 'float32' : 'uint32',
          length:
            port === 'fittedMeans' ? rowCount : port === 'coefficients' ? predictorCount + 1 : 1
        }
      ] as const;
    })
  );
  return {id, inputs, outputNames, outputs, rowCount, shape};
}

/** Global Poisson fit as a GPUGraph command operation. */
export class GPUGlobalPoissonGLMOperation extends GPUContributorOperation {
  constructor(props: GlobalPoissonGLMOperationProps) {
    const {id, inputs, outputs, rowCount, shape} = getGlobalPoissonGLMOperationPorts(props, true);
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const response = getView('response', 'float32');
        validateViewLength(id, 'response', response, rowCount);
        return new GPUGlobalPoissonGLM({
          ...shape,
          id,
          response,
          predictors:
            inputs.predictors === undefined ? undefined : getView('predictors', 'float32'),
          offset: inputs.offset === undefined ? undefined : getView('offset', 'float32'),
          mask: inputs.mask === undefined ? undefined : getView('mask', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            fittedMeans: getView<'float32'>('fittedMeans'),
            coefficients: getView<'float32'>('coefficients'),
            validity: getView<'uint32'>('validity'),
            status: {
              validCount: getView<'uint32'>('validCount'),
              invalidCount: getView<'uint32'>('invalidCount'),
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              code: getView<'uint32'>('code')
            }
          }
        });
      }
    });
  }
}
