// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_PREDICTOR_COUNT,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_PARAMETER_HEADER_LENGTH,
  type GPUGeographicallyWeightedRegressionKernel
} from '../spatial-regression/geographically-weighted-regression-parameters';
import {GPU_LOCAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT} from '../spatial-regression/gpu-generalized-geographically-weighted-regression';
import {GPU_GTWR_MAXIMUM_PREDICTOR_COUNT} from '../spatial-regression/gpu-geographically-temporally-weighted-regression';
import {validateGWRPositiveShaderFloat} from '../spatial-regression/gwr-scalability-utils';
import {
  captureGTWRPredictionOptions,
  GTWR_PREDICTION_PARAMETER_LENGTH,
  GTWR_PREDICTION_SPATIAL_SUPPORT,
  GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT,
  GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_QUERY_ROW_COUNT,
  GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT,
  type GTWRPredictionOptions
} from './local-regression-prediction-parameters';
import {getLocalRegressionPredictionWGSL} from './local-regression-prediction-wgsl';

const OPERATION = 'GPULocalRegressionPrediction';

export type GPULocalRegressionPredictionModel =
  | {
      kind: 'gwr';
      response: GraphDataView<'float32'>;
      mask?: GraphDataView<'uint32'>;
      /** Original GWR parameters. The kernel and bandwidth mode are read from the header. */
      parameters: GraphDataView<'float32'>;
      /** GWR output [candidate index, distance or neighbor count]. */
      selectedBandwidth: GraphDataView<'float32'>;
      /** Bounds the adaptive neighbor array. Defaults to the GWR maximum of 128. */
      maximumNeighborCount?: number;
    }
  | (GTWRPredictionOptions & {
      kind: 'gtwr';
      response: GraphDataView<'float32'>;
      mask?: GraphDataView<'uint32'>;
      /** Training and query times are float32 ticks in the same temporalContext. */
      times: GraphDataView<'float32'>;
      queryTimes: GraphDataView<'float32'>;
      /** [bandwidth, timeScale] prefix of the fit parameters or output.selectedParameters. */
      parameters: GraphDataView<'float32'>;
    })
  | {
      kind: 'mgwr';
      /** Match the fitted model. Omitted means Gaussian, as in MGWR. */
      kernel?: GPUGeographicallyWeightedRegressionKernel;
      /** Final MGWR distance bandwidths, intercept first. */
      selectedBandwidths: GraphDataView<'float32'>;
      /** Final MGWR component update inputs, observation-major and intercept first. */
      partialResponses: GraphDataView<'float32'>;
      /** MGWR output.status.codes, one code per training row. */
      codes: GraphDataView<'uint32'>;
    };

export type GPULocalRegressionPredictionOutput = {
  /** One prediction per query. Invalid queries or unsolved local systems yield NaN. */
  predictions: GraphDataView<'float32'>;
  /** One uint32 per query. One means the prediction is finite and all required components solved. */
  validity: GraphDataView<'uint32'>;
  status?: Partial<
    GPUApproximationStatusPort & Pick<GPUIterationStatusPort, 'iterationLimitReached'>
  >;
};

export type GPULocalRegressionPredictionProps = {
  id?: string;
  /** Training positions and design, in the original observation order. */
  positions: GraphDataView<'float32x2'>;
  predictors: GraphDataView<'float32'>;
  predictorCount: number;
  queryPositions: GraphDataView<'float32x2'>;
  /** Row-major query predictors in the same order as training predictors, without an intercept. */
  queryPredictors: GraphDataView<'float32'>;
  /** Match the fitted model's distance context. Defaults to planar Euclidean. */
  spatialContext?: GPUSpatialContext;
  /** Match the fit's Gaussian cutoff in bandwidth multiples. Omitted means full support. */
  gaussianCutoff?: number;
  model: GPULocalRegressionPredictionModel;
  output: GPULocalRegressionPredictionOutput;
};

/**
 * Predicts at locations separate from the training set. GWR solves a centered local weighted
 * regression per query. Adaptive GWR ranks only retained training rows and uses the fitted k.
 * GTWR solves the same local model over planar space-time distances, using the GTWR kernel,
 * bandwidth and time scale. Training rows with invalid times are excluded, and invalid query
 * times yield NaN and validity zero, including when the time scale is zero.
 * GTWR Gaussian weights are relative to the closest eligible training row and respect the stated
 * cutoff. For GTWR, predictor differences must remain distinguishable when subtracted from the
 * first maximum-weight row's predictors at the working precision.
 * MGWR applies each scalar smoother to the partial response captured at its last component update.
 *
 * Bounded reference tier. The dense route visits up to 4096 training rows per query and caps total
 * pairs at 8,388,608. Contexts, cutoff, model kind, GTWR and MGWR kernels, GTWR adaptive mode,
 * predictor count, adaptive capacity, and view shapes/presence are compile-time.
 * All view contents are per-frame, including times and GTWR bandwidth and time scale.
 * The optional scalar approximation reports Gaussian truncation. The optional scalar
 * iterationLimitReached propagates MGWR backfit exhaustion and is zero for GWR and GTWR.
 */
export class GPULocalRegressionPrediction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPULocalRegressionPredictionProps>;
  private readonly sphereRadius: number | null;
  private readonly trainingStride: number;

  constructor(input: GPULocalRegressionPredictionProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'positions',
      'predictors',
      'predictorCount',
      'queryPositions',
      'queryPredictors',
      'spatialContext',
      'gaussianCutoff',
      'model',
      'output'
    ]);
    this.id = captured.id ?? 'local-regression-prediction';
    const id = this.id;
    const identity = {id, contributor: OPERATION};
    const source = captured.model;
    validateRequirement(
      id,
      source !== undefined && source !== null,
      'model must supply a gwr, mgwr or gtwr descriptor'
    );
    const kind = source.kind;
    validateRequirement(
      id,
      kind === 'gwr' || kind === 'mgwr' || kind === 'gtwr',
      'model.kind must be gwr, mgwr or gtwr'
    );
    const model: GPULocalRegressionPredictionModel =
      kind === 'gwr'
        ? Object.freeze({
            ...captureConstructionFields(source, [
              'response',
              'mask',
              'parameters',
              'selectedBandwidth',
              'maximumNeighborCount'
            ]),
            kind
          })
        : kind === 'gtwr'
          ? Object.freeze({
              ...captureConstructionFields(source, [
                'response',
                'mask',
                'times',
                'queryTimes',
                'parameters'
              ]),
              ...captureGTWRPredictionOptions(id, source),
              kind
            })
          : Object.freeze({
              ...captureConstructionFields(source, [
                'kernel',
                'selectedBandwidths',
                'partialResponses',
                'codes'
              ]),
              kind
            });
    validateRequirement(
      id,
      Boolean(captured.output),
      'output must supply predictions and validity views'
    );
    const output = captureConstructionFields(captured.output, [
      'predictions',
      'validity',
      'status'
    ]);
    const spatialContext = resolveGPUSpatialContext(
      id,
      captured.spatialContext,
      kind === 'gtwr'
        ? GTWR_PREDICTION_SPATIAL_SUPPORT
        : {...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT, measure: 'distance'}
    );
    this.sphereRadius =
      spatialContext.metric === 'great-circle' ? getGPUSphereRadius(spatialContext) : null;
    if (this.sphereRadius !== null) {
      validateGWRPositiveShaderFloat(id, 'spatialContext.sphereRadius', this.sphereRadius);
    }
    const props = Object.freeze({
      ...captured,
      spatialContext,
      model,
      output: Object.freeze({
        ...output,
        status:
          output.status &&
          captureWritableStatusFields(id, output.status, ['approximation', 'iterationLimitReached'])
      })
    });
    this.props = props;
    const predictorCount = props.predictorCount;
    validateCapacity(
      id,
      'predictorCount',
      predictorCount,
      1,
      model.kind === 'gwr'
        ? GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_PREDICTOR_COUNT
        : model.kind === 'gtwr'
          ? GPU_GTWR_MAXIMUM_PREDICTOR_COUNT
          : GPU_LOCAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT
    );
    if (props.gaussianCutoff !== undefined) {
      validateGWRPositiveShaderFloat(id, 'gaussianCutoff', props.gaussianCutoff);
    }
    validateSinglePackedView(props.positions, ['float32x2'], identity, 'positions');
    validateSinglePackedView(props.queryPositions, ['float32x2'], identity, 'queryPositions');
    const trainingRows = props.positions.length;
    const queryRows = props.queryPositions.length;
    validateCapacity(
      id,
      'positions.length',
      trainingRows,
      1,
      GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT
    );
    validateCapacity(
      id,
      'queryPositions.length',
      queryRows,
      1,
      GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_QUERY_ROW_COUNT
    );
    validateMaximumCount(
      id,
      'positions.length * queryPositions.length',
      trainingRows * queryRows,
      GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT
    );

    const coefficientCount = predictorCount + 1;
    for (const [name, view, length] of [
      ['predictors', props.predictors, trainingRows * predictorCount],
      ['queryPredictors', props.queryPredictors, queryRows * predictorCount],
      ['output.predictions', output.predictions, queryRows]
    ] as const) {
      validateSinglePackedView(view, ['float32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, queryRows);
    for (const [name, view] of Object.entries(props.output.status ?? {})) {
      if (!view) continue;
      const path = `output.status.${name}`;
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }
    if (model.kind !== 'mgwr') {
      validateSinglePackedView(model.response, ['float32'], identity, 'model.response');
      validateViewLength(id, 'model.response', model.response, trainingRows);
      if (model.mask !== undefined) {
        validateSinglePackedView(model.mask, ['uint32'], identity, 'model.mask');
        validateViewLength(id, 'model.mask', model.mask, trainingRows);
      }
      validateSinglePackedView(model.parameters, ['float32'], identity, 'model.parameters');
      validateCapacity(
        id,
        'model.parameters.length',
        model.parameters.length,
        model.kind === 'gtwr'
          ? GTWR_PREDICTION_PARAMETER_LENGTH
          : GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_PARAMETER_HEADER_LENGTH
      );
      if (model.kind === 'gtwr') {
        validateSinglePackedView(model.times, ['float32'], identity, 'model.times');
        validateViewLength(id, 'model.times', model.times, trainingRows);
        validateSinglePackedView(model.queryTimes, ['float32'], identity, 'model.queryTimes');
        validateViewLength(id, 'model.queryTimes', model.queryTimes, queryRows);
      } else {
        validateSinglePackedView(
          model.selectedBandwidth,
          ['float32'],
          identity,
          'model.selectedBandwidth'
        );
        validateCapacity(id, 'model.selectedBandwidth.length', model.selectedBandwidth.length, 2);
        validateCapacity(
          id,
          'model.maximumNeighborCount',
          model.maximumNeighborCount ??
            GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT,
          1,
          GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT
        );
      }
    } else {
      validateRequirement(
        id,
        model.kernel === undefined || model.kernel === 'gaussian' || model.kernel === 'bisquare',
        'model.kernel must be gaussian or bisquare'
      );
      validateSinglePackedView(
        model.selectedBandwidths,
        ['float32'],
        identity,
        'model.selectedBandwidths'
      );
      validateViewLength(
        id,
        'model.selectedBandwidths',
        model.selectedBandwidths,
        coefficientCount
      );
      validateSinglePackedView(
        model.partialResponses,
        ['float32'],
        identity,
        'model.partialResponses'
      );
      validateViewLength(
        id,
        'model.partialResponses',
        model.partialResponses,
        trainingRows * coefficientCount
      );
      validateSinglePackedView(model.codes, ['uint32'], identity, 'model.codes');
      validateViewLength(id, 'model.codes', model.codes, trainingRows);
    }
    const payloadWidth = model.kind === 'mgwr' ? coefficientCount : model.kind === 'gtwr' ? 2 : 1;
    this.trainingStride = 3 + predictorCount + payloadWidth;
    const outputs = getOutputViews(props.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, getInputViews(props));
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.predictions': output.predictions,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.status.approximation': props.output.status?.approximation,
      'output.status.iterationLimitReached': props.output.status?.iterationLimitReached
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, trainingStride, sphereRadius} = this;
    const {model, predictorCount, output} = props;
    const inputViews = getInputViews(props);
    validateGraphChunkBindingRanges(graph, id, {...inputViews, ...getOutputViews(output)});
    const trainingRowCount = props.positions.length;
    const trainingLength = trainingRowCount * trainingStride;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'packed training rows',
      trainingLength * 4,
      'reduce positions.length or predictorCount'
    );
    const training = createTransientView(graph, `${id}-training`, 'float32', trainingLength);
    const isMultiscale = model.kind === 'mgwr';
    const isSpatiotemporal = model.kind === 'gtwr';
    const nodes = [
      createWGSLKernelNode(graph, {
        id: `${id}-prepare`,
        operation: OPERATION,
        variant: model.kind + '-prepare',
        invocationCount: trainingRowCount,
        bindings: [
          read('positions', props.positions),
          read('predictors', props.predictors),
          read('responses', isMultiscale ? model.partialResponses : model.response),
          ...(isSpatiotemporal ? [read('times', model.times)] : []),
          ...(isMultiscale
            ? [read('codes', model.codes, 'u32')]
            : model.mask
              ? [read('mask', model.mask, 'u32')]
              : []),
          write('training', training)
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `let base = trainingOffset + index * ${trainingStride}u;
let positionX = positions[positionsOffset + 2u * index];
let positionY = positions[positionsOffset + 2u * index + 1u];
var finiteRow = isFiniteValue(positionX) && isFiniteValue(positionY)${sphereRadius === null ? '' : ' && abs(positionY) <= 90.0'};
training[base + 1u] = positionX;
training[base + 2u] = positionY;
for (var column = 0u; column < ${predictorCount}u; column++) {
  let value = predictors[predictorsOffset + index * ${predictorCount}u + column];
  finiteRow = finiteRow && isFiniteValue(value);
  training[base + 3u + column] = value;
}
for (var column = 0u; column < ${isMultiscale ? predictorCount + 1 : 1}u; column++) {
  let value = responses[responsesOffset + index * ${isMultiscale ? predictorCount + 1 : 1}u + column];
  finiteRow = finiteRow && isFiniteValue(value);
  training[base + ${3 + predictorCount}u + column] = value;
}
${
  isSpatiotemporal
    ? `let time = times[timesOffset + index];
finiteRow = finiteRow && isFiniteValue(time);
training[base + ${trainingStride - 1}u] = time;`
    : ''
}
${
  isMultiscale
    ? `let code = codes[codesOffset + index];
training[base] = f32(select(4u, code, code == 1u || ((code == 0u || code == 3u) && finiteRow)));`
    : `training[base] = select(0.0, 1.0, finiteRow${model.mask ? ' && mask[maskOffset + index] != 0u' : ''});`
}`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-predict`,
        operation: OPERATION,
        variant: model.kind,
        invocationCount: props.queryPositions.length,
        bindings: [
          read('training', training),
          read('queryPositions', props.queryPositions),
          read('queryPredictors', props.queryPredictors),
          ...(isSpatiotemporal
            ? [read('queryTimes', model.queryTimes)]
            : [
                read(
                  'bandwidths',
                  isMultiscale ? model.selectedBandwidths : model.selectedBandwidth
                )
              ]),
          ...(!isMultiscale ? [read('parameters', model.parameters)] : []),
          write('predictions', output.predictions),
          write('validity', output.validity, 'u32')
        ],
        // contract-allow: single-invocation -- reference tier; at most 4096 training rows per query.
        declarations: `${getLocalRegressionPredictionWGSL({
          trainingRowCount,
          trainingStride,
          predictorCount,
          sphereRadius,
          gaussianCutoff: props.gaussianCutoff ?? null,
          isMultiscale,
          spatiotemporal: isSpatiotemporal ? model : undefined,
          maximumNeighborCount:
            model.kind === 'gwr'
              ? (model.maximumNeighborCount ??
                GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT)
              : 1
        })}\n${isMultiscale ? `const IS_BISQUARE = ${model.kernel === 'bisquare'};` : ''}`,
        body: `let origin = queryPosition(index);
var prediction = getNaN();
if (queryIsValid(index, origin)) { prediction = predict(index, origin); }
let valid = isFiniteValue(prediction);
predictions[predictionsOffset + index] = select(getNaN(), prediction, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`
      })
    ];
    const {approximation, iterationLimitReached} = output.status ?? {};
    if (approximation || iterationLimitReached) {
      const gaussianCutoff = props.gaussianCutoff !== undefined;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-status`,
          operation: OPERATION,
          variant: model.kind + '-status',
          // contract-allow: single-invocation -- reference tier; scans at most 4096 training status words.
          invocationCount: 1,
          bindings: [
            ...(approximation ? [write('approximation', approximation, 'u32')] : []),
            ...(iterationLimitReached
              ? [write('iterationLimitReached', iterationLimitReached, 'u32')]
              : []),
            ...(approximation && gaussianCutoff && model.kind === 'gwr'
              ? [read('parameters', model.parameters)]
              : []),
            ...(iterationLimitReached && isMultiscale ? [read('codes', model.codes, 'u32')] : [])
          ],
          body: `${
            approximation
              ? `approximation[approximationOffset] = ${
                  !gaussianCutoff
                    ? '0u'
                    : model.kind === 'gwr'
                      ? 'select(0u, 1u, parameters[parametersOffset] == 0.0)'
                      : (model.kernel === 'bisquare' ? '0u' : '1u')
                };`
              : ''
          }
${
  iterationLimitReached
    ? `var exhausted = 0u;
${
  isMultiscale
    ? `for (var row = 0u; row < ${trainingRowCount}u; row++) {
  if (codes[codesOffset + row] == 3u) { exhausted = 1u; break; }
}`
    : ''
}
iterationLimitReached[iterationLimitReachedOffset] = exhausted;`
    : ''
}`
        })
      );
    }
    return nodes;
  }
}

function read(name: string, view: GraphDataView, type: 'f32' | 'u32' = 'f32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(name: string, view: GraphDataView, type: 'f32' | 'u32' = 'f32'): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

function getInputViews({
  positions,
  predictors,
  queryPositions,
  queryPredictors,
  model
}: GPULocalRegressionPredictionProps) {
  return {
    positions,
    predictors,
    queryPositions,
    queryPredictors,
    ...(model.kind === 'mgwr'
      ? {
          'model.partialResponses': model.partialResponses,
          'model.selectedBandwidths': model.selectedBandwidths,
          'model.codes': model.codes
        }
      : {
          'model.response': model.response,
          'model.mask': model.mask,
          'model.parameters': model.parameters,
          ...(model.kind === 'gtwr'
            ? {'model.times': model.times, 'model.queryTimes': model.queryTimes}
            : {'model.selectedBandwidth': model.selectedBandwidth})
        })
  };
}

function getOutputViews({predictions, validity, status}: GPULocalRegressionPredictionOutput) {
  return {
    'output.predictions': predictions,
    'output.validity': validity,
    'output.status.approximation': status?.approximation,
    'output.status.iterationLimitReached': status?.iterationLimitReached
  };
}
