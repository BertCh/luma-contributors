// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {validateGWRPositiveShaderFloat} from '../spatial-regression/gwr-scalability-utils';
import {
  GPULocalRegressionPrediction,
  type GPULocalRegressionPredictionModel,
  type GPULocalRegressionPredictionProps
} from './gpu-local-regression-prediction';

type SingleScaleModel = Extract<GPULocalRegressionPredictionModel, {kind: 'gwr'}>;
type MultiscaleModel = Extract<GPULocalRegressionPredictionModel, {kind: 'mgwr'}>;

export type LocalRegressionPredictionOperationProps = Pick<
  GPULocalRegressionPredictionProps,
  'id' | 'predictorCount' | 'spatialContext' | 'gaussianCutoff'
> & {
  positions: string;
  predictors: string;
  trainingRowCount: number;
  queryPositions: string;
  queryPredictors: string;
  queryRowCount: number;
  model:
    | (Pick<SingleScaleModel, 'kind' | 'maximumNeighborCount'> & {
        response: string;
        mask?: string;
        parameters: string;
        selectedBandwidth: string;
      })
    | (Pick<MultiscaleModel, 'kind' | 'kernel'> & {
        selectedBandwidths: string;
        partialResponses: string;
        codes: string;
      });
  output: {
    predictions: string;
    validity: string;
    status?: {approximation?: string; iterationLimitReached?: string};
  };
};

/** Snapshot the shared named GPU and CPU prediction configuration. @internal */
export function captureLocalPredictionOperation(input: LocalRegressionPredictionOperationProps) {
  const captured = captureConstructionFields(input, [
    'id',
    'predictorCount',
    'spatialContext',
    'gaussianCutoff',
    'positions',
    'predictors',
    'trainingRowCount',
    'queryPositions',
    'queryPredictors',
    'queryRowCount',
    'model',
    'output'
  ]);
  const id = captured.id ?? 'local-regression-prediction';
  validateCapacity(id, 'trainingRowCount', captured.trainingRowCount);
  validateCapacity(id, 'queryRowCount', captured.queryRowCount);
  validateCapacity(id, 'predictorCount', captured.predictorCount);
  const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
    ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
    measure: 'distance'
  });
  if (spatialContext.metric === 'great-circle') {
    validateGWRPositiveShaderFloat(
      id,
      'spatialContext.sphereRadius',
      getGPUSphereRadius(spatialContext)
    );
  }
  if (captured.gaussianCutoff !== undefined) {
    validateGWRPositiveShaderFloat(id, 'gaussianCutoff', captured.gaussianCutoff);
  }
  const model = captured.model;
  validateRequirement(
    id,
    model !== undefined && model !== null,
    'model must supply a gwr or mgwr descriptor'
  );
  const kind = model.kind;
  validateRequirement(id, kind === 'gwr' || kind === 'mgwr', 'model.kind must be gwr or mgwr');
  validateRequirement(
    id,
    Boolean(captured.output),
    'output must name predictions and validity graph values'
  );
  const output = captureConstructionFields(captured.output, ['predictions', 'validity', 'status']);
  return Object.freeze({
    ...captured,
    id,
    spatialContext,
    model:
      kind === 'gwr'
        ? Object.freeze({
            ...captureConstructionFields(model, [
              'response',
              'mask',
              'parameters',
              'selectedBandwidth',
              'maximumNeighborCount'
            ]),
            kind
          })
        : Object.freeze({
            ...captureConstructionFields(model, [
              'kernel',
              'selectedBandwidths',
              'partialResponses',
              'codes'
            ]),
            kind
          }),
    output: Object.freeze({
      ...output,
      status:
        output.status &&
        captureWritableStatusFields(
          id,
          output.status,
          ['approximation', 'iterationLimitReached'],
          'output.status',
          'resource-names'
        )
    })
  });
}

/** Named graph operation for GPU GWR and MGWR prediction. */
export class GPULocalRegressionPredictionOperation extends GPUContributorOperation {
  constructor(input: LocalRegressionPredictionOperationProps) {
    const props = captureLocalPredictionOperation(input);
    const {id, model, output, queryRowCount, trainingRowCount} = props;
    const {approximation, iterationLimitReached} = output.status ?? {};
    const modelInputs: Record<string, string> =
      model.kind === 'gwr'
        ? {
            response: model.response,
            ...(model.mask !== undefined ? {mask: model.mask} : {}),
            parameters: model.parameters,
            selectedBandwidth: model.selectedBandwidth
          }
        : {
            selectedBandwidths: model.selectedBandwidths,
            partialResponses: model.partialResponses,
            codes: model.codes
          };
    super({
      id,
      inputs: {
        positions: props.positions,
        predictors: props.predictors,
        queryPositions: props.queryPositions,
        queryPredictors: props.queryPredictors,
        ...modelInputs
      },
      outputs: {
        predictions: {value: output.predictions, format: 'float32', length: queryRowCount},
        validity: {value: output.validity, format: 'uint32', length: queryRowCount},
        ...(approximation !== undefined
          ? {approximation: {value: approximation, format: 'uint32' as const, length: 1}}
          : {}),
        ...(iterationLimitReached !== undefined
          ? {
              iterationLimitReached: {
                value: iterationLimitReached,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {})
      },
      createContributor: getView => {
        const positions = getView('positions', 'float32x2');
        const queryPositions = getView('queryPositions', 'float32x2');
        validateRequirement(
          id,
          positions.length === trainingRowCount,
          'positions must have trainingRowCount rows'
        );
        validateRequirement(
          id,
          queryPositions.length === queryRowCount,
          'queryPositions must have queryRowCount rows'
        );
        return new GPULocalRegressionPrediction({
          id,
          positions,
          predictors: getView('predictors', 'float32'),
          predictorCount: props.predictorCount,
          queryPositions,
          queryPredictors: getView('queryPredictors', 'float32'),
          spatialContext: props.spatialContext,
          gaussianCutoff: props.gaussianCutoff,
          model:
            model.kind === 'gwr'
              ? {
                  kind: model.kind,
                  response: getView('response', 'float32'),
                  mask: model.mask !== undefined ? getView('mask', 'uint32') : undefined,
                  parameters: getView('parameters', 'float32'),
                  selectedBandwidth: getView('selectedBandwidth', 'float32'),
                  maximumNeighborCount: model.maximumNeighborCount
                }
              : {
                  kind: model.kind,
                  kernel: model.kernel,
                  selectedBandwidths: getView('selectedBandwidths', 'float32'),
                  partialResponses: getView('partialResponses', 'float32'),
                  codes: getView('codes', 'uint32')
                },
          output: {
            predictions: getView<'float32'>('predictions'),
            validity: getView<'uint32'>('validity'),
            status: {
              approximation:
                approximation !== undefined ? getView('approximation', 'uint32') : undefined,
              iterationLimitReached:
                iterationLimitReached !== undefined
                  ? getView('iterationLimitReached', 'uint32')
                  : undefined
            }
          }
        });
      }
    });
  }
}
