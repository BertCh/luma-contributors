// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  DYNAMIC_PANEL_OUTPUT_STATUS_FIELDS,
  GPUDynamicSpatialPanelRegression
} from './gpu-dynamic-spatial-panel-regression';
import {
  DYNAMIC_PANEL_ID,
  DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS,
  validateDynamicPanelOptions,
  type DynamicPanelOptions
} from './dynamic-panel-parameters';

export type DynamicPanelWeightStatus<Value> = Partial<
  Record<(typeof DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS)[number], Value>
>;

export type DynamicSpatialPanelRegressionOperationProps = DynamicPanelOptions & {
  id?: string;
  response: string;
  predictors?: string;
  instruments: string;
  weights: {
    offsets: string;
    neighbors: string;
    weights: string;
    status?: DynamicPanelWeightStatus<string>;
  };
  output: {
    coefficients: string;
    rowCount: string;
    /** Row-major entity-clustered CR0 matrix and a separate one-row uint32 validity. */
    clusteredCovariance?: {matrix: string; validity: string};
    status: {code: string; validity: string};
  };
};

export function getDynamicPanelOperationPorts(
  input: DynamicSpatialPanelRegressionOperationProps,
  gpu: boolean
) {
  const props = captureConstructionFields(input, [
    'id',
    'periodCount',
    'predictorCount',
    'instrumentCount',
    'response',
    'predictors',
    'instruments',
    'weights',
    'output'
  ]);
  const id = props.id ?? DYNAMIC_PANEL_ID;
  validateDynamicPanelOptions(id, props, gpu);
  validateRequirement(
    id,
    (props.predictors !== undefined) === props.predictorCount > 0,
    'predictors must be supplied exactly when predictorCount is positive'
  );
  validateRequirement(
    id,
    Boolean(props.weights) && typeof props.weights === 'object',
    'weights must contain the three CSR input names'
  );
  validateRequirement(
    id,
    Boolean(props.output) && typeof props.output === 'object',
    'output must contain coefficients, rowCount and status names'
  );
  const weights = captureConstructionFields(props.weights, [
    'offsets',
    'neighbors',
    'weights',
    'status'
  ]);
  const output = captureConstructionFields(props.output, [
    'coefficients',
    'rowCount',
    'status',
    'clusteredCovariance'
  ]);
  const clusteredCovariance = output.clusteredCovariance;
  validateRequirement(
    id,
    clusteredCovariance === undefined ||
      (clusteredCovariance !== null && typeof clusteredCovariance === 'object'),
    'output.clusteredCovariance must be omitted or contain matrix and validity names'
  );
  const covariance =
    clusteredCovariance === undefined
      ? undefined
      : captureConstructionFields(clusteredCovariance, ['matrix', 'validity']);
  validateRequirement(
    id,
    Boolean(output.status) && typeof output.status === 'object',
    'output.status must contain code and validity names'
  );
  const outputStatus = captureWritableStatusFields(
    id,
    output.status,
    DYNAMIC_PANEL_OUTPUT_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  const weightStatus =
    weights.status &&
    captureWritableStatusFields(
      id,
      weights.status,
      DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS,
      'weights.status',
      'resource-names'
    );
  const weightStatusEntries = DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.flatMap(name => {
    const value = weightStatus?.[name];
    return value === undefined ? [] : [[name, value] as const];
  });
  const inputs = {
    response: props.response,
    instruments: props.instruments,
    ...(props.predictors !== undefined ? {predictors: props.predictors} : {}),
    offsets: weights.offsets,
    neighbors: weights.neighbors,
    weights: weights.weights,
    ...Object.fromEntries(weightStatusEntries)
  };
  const outputNames = {
    coefficients: output.coefficients,
    rowCount: output.rowCount,
    code: outputStatus.code,
    validity: outputStatus.validity,
    ...(covariance ? {covariance: covariance.matrix, covarianceValidity: covariance.validity} : {})
  };
  validateOperationGraphNames(id, inputs, outputNames);
  const coefficientLength = props.predictorCount + 2;
  const covarianceLength = coefficientLength ** 2;
  if (covariance)
    validateCapacity(id, 'output.clusteredCovariance.matrix length', covarianceLength);
  const outputs = {
    coefficients: {value: outputNames.coefficients, format: 'float32', length: coefficientLength},
    rowCount: {value: outputNames.rowCount, format: 'uint32', length: 1},
    code: {value: outputNames.code, format: 'uint32', length: 1},
    validity: {value: outputNames.validity, format: 'uint32', length: 1},
    ...(covariance
      ? {
          covariance: {
            value: covariance.matrix,
            format: 'float32' as const,
            length: covarianceLength
          },
          covarianceValidity: {value: covariance.validity, format: 'uint32' as const, length: 1}
        }
      : {})
  } as const;
  const {periodCount, predictorCount, instrumentCount} = props;
  return {
    id,
    options: {periodCount, predictorCount, instrumentCount},
    inputs,
    outputs,
    weightStatusNames: weightStatusEntries.map(([name]) => name)
  };
}

/** Dynamic spatial panel fit as a GPU graph operation over packed vectors. */
export class GPUDynamicSpatialPanelRegressionOperation extends GPUContributorOperation {
  constructor(props: DynamicSpatialPanelRegressionOperationProps) {
    const {id, options, inputs, outputs, weightStatusNames} = getDynamicPanelOperationPorts(
      props,
      true
    );
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUDynamicSpatialPanelRegression({
          id,
          ...options,
          response: getView('response', 'float32'),
          predictors: options.predictorCount > 0 ? getView('predictors', 'float32') : undefined,
          instruments: getView('instruments', 'float32'),
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            status: Object.fromEntries(
              weightStatusNames.map(name => [name, getView(name, 'uint32')])
            )
          },
          output: {
            coefficients: getView<'float32'>('coefficients'),
            rowCount: getView<'uint32'>('rowCount'),
            status: {code: getView<'uint32'>('code'), validity: getView<'uint32'>('validity')},
            ...(outputs.covariance
              ? {
                  clusteredCovariance: {
                    matrix: getView<'float32'>('covariance'),
                    validity: getView<'uint32'>('covarianceValidity')
                  }
                }
              : {})
          }
        })
    });
  }
}
