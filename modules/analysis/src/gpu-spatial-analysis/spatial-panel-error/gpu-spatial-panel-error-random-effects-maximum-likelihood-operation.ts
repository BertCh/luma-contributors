// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput,
  validateOperationGraphNames
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUSpatialPanelErrorRandomEffectsMaximumLikelihood} from './gpu-spatial-panel-error-random-effects-maximum-likelihood';
import {
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH,
  PANEL_ERROR_RANDOM_EFFECTS_ID,
  PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS,
  validatePanelErrorRandomEffectsDimensions
} from './spatial-panel-error-random-effects-parameters';

export const PANEL_ERROR_WEIGHT_STATUS_FIELDS = [
  'complete',
  'overflow',
  'candidateOverflow',
  'count',
  'requiredCount'
] as const;

type WeightStatusField = (typeof PANEL_ERROR_WEIGHT_STATUS_FIELDS)[number];
type SolverStatusField = (typeof PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS)[number];

/** Named packed values shared by the GPU operation and the float64 CPU operation. */
export type SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps = {
  id?: string;
  entityCount: number;
  periodCount: number;
  predictorCount: number;
  maximumIterations?: number;
  predictors: string;
  response: string;
  parameters: string;
  weights: {
    offsets: string;
    neighbors: string;
    weights: string;
    status?: Partial<Record<WeightStatusField, string>>;
  };
  output: {
    coefficients: string;
    summary: string;
    residuals?: string;
    clusteredCovariance?: {
      axis: 'entity' | 'time';
      matrix: string;
      validity: string;
    };
    status: Record<SolverStatusField, string>;
  };
};

/** Capture and validate both operation forms against the same port declarations. @internal */
export function getPanelErrorRandomEffectsOperationPorts(
  input: SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps
) {
  const fields = captureConstructionFields(input, [
    'id',
    'entityCount',
    'periodCount',
    'predictorCount',
    'maximumIterations',
    'predictors',
    'response',
    'parameters',
    'weights',
    'output'
  ]);
  const id = fields.id ?? PANEL_ERROR_RANDOM_EFFECTS_ID;
  const maximumIterations = fields.maximumIterations ?? 5;
  validatePanelErrorRandomEffectsDimensions(
    id,
    fields.entityCount,
    fields.periodCount,
    fields.predictorCount,
    maximumIterations
  );
  validateRequirement(id, Boolean(fields.weights), 'weights must name the entity CSR values');
  validateRequirement(id, Boolean(fields.output), 'output must name the destination values');
  const weights = captureConstructionFields(fields.weights, [
    'offsets',
    'neighbors',
    'weights',
    'status'
  ]);
  const output = captureConstructionFields(fields.output, [
    'coefficients',
    'summary',
    'residuals',
    'clusteredCovariance',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(output.status),
    'output.status must name the five scalar destinations'
  );
  validateStatusFields(
    id,
    output.status,
    PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS,
    name => `output.status.${String(name)} is not a supported status field`
  );
  if (weights.status) {
    validateStatusFields(
      id,
      weights.status,
      PANEL_ERROR_WEIGHT_STATUS_FIELDS,
      name => `weights.status.${String(name)} is not a supported status field`
    );
  }
  const weightStatus =
    weights.status && captureConstructionFields(weights.status, PANEL_ERROR_WEIGHT_STATUS_FIELDS);
  const cluster =
    output.clusteredCovariance &&
    captureConstructionFields(output.clusteredCovariance, ['axis', 'matrix', 'validity']);
  validateRequirement(
    id,
    cluster === undefined || cluster.axis === 'entity' || cluster.axis === 'time',
    "output.clusteredCovariance.axis must be 'entity' or 'time'"
  );
  const status = captureConstructionFields(output.status, PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS);
  const inputs: Record<string, string> = {
    predictors: fields.predictors,
    response: fields.response,
    parameters: fields.parameters,
    offsets: weights.offsets,
    neighbors: weights.neighbors,
    weights: weights.weights
  };
  const statusFields: WeightStatusField[] = [];
  for (const field of PANEL_ERROR_WEIGHT_STATUS_FIELDS) {
    const value = weightStatus?.[field];
    if (value !== undefined) {
      inputs[field] = value;
      statusFields.push(field);
    }
  }
  const outputs: Record<string, GPUContributorOperationOutput> = {
    coefficients: {
      value: output.coefficients,
      format: 'float32',
      length: fields.predictorCount + 1
    },
    summary: {
      value: output.summary,
      format: 'float32',
      length: GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH
    },
    ...(output.residuals !== undefined
      ? {
          residuals: {
            value: output.residuals,
            format: 'float32',
            length: fields.entityCount * fields.periodCount
          }
        }
      : {}),
    ...(cluster
      ? {
          covariance: {
            value: cluster.matrix,
            format: 'float32',
            length: (fields.predictorCount + 1) ** 2
          },
          covarianceValidity: {value: cluster.validity, format: 'uint32', length: 1}
        }
      : {}),
    ...Object.fromEntries(
      PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS.map(field => [
        field,
        {value: status[field], format: 'uint32' as const, length: 1}
      ])
    )
  };
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(
      Object.entries(outputs).map(([port, descriptor]) => [port, descriptor.value])
    )
  );
  return {
    id,
    inputs,
    outputs,
    entityCount: fields.entityCount,
    periodCount: fields.periodCount,
    predictorCount: fields.predictorCount,
    maximumIterations,
    clusterAxis: cluster?.axis,
    hasResiduals: output.residuals !== undefined,
    statusFields
  };
}

/** Random-effects panel ML as a GPU command operation. */
export class GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation extends GPUContributorOperation {
  constructor(props: SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps) {
    const ports = getPanelErrorRandomEffectsOperationPorts(props);
    const {id, inputs, outputs, entityCount, periodCount, predictorCount, maximumIterations} =
      ports;
    super({
      id,
      inputs,
      outputs,
      createContributor(getView) {
        const offsets = getView('offsets', 'uint32');
        validateViewLength(id, 'weights.offsets', offsets, entityCount + 1);
        return new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood({
          id,
          periodCount,
          predictorCount,
          maximumIterations,
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          parameters: getView('parameters', 'float32'),
          weights: {
            offsets,
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            status: Object.fromEntries(
              ports.statusFields.map(field => [field, getView(field, 'uint32')])
            )
          },
          output: {
            coefficients: getView('coefficients', 'float32'),
            summary: getView('summary', 'float32'),
            residuals: ports.hasResiduals ? getView('residuals', 'float32') : undefined,
            clusteredCovariance: ports.clusterAxis
              ? {
                  axis: ports.clusterAxis,
                  matrix: getView('covariance', 'float32'),
                  validity: getView('covarianceValidity', 'uint32')
                }
              : undefined,
            status: {
              code: getView('code', 'uint32'),
              approximation: getView('approximation', 'uint32'),
              converged: getView('converged', 'uint32'),
              iterationCount: getView('iterationCount', 'uint32'),
              iterationLimitReached: getView('iterationLimitReached', 'uint32')
            }
          }
        });
      }
    });
  }
}
