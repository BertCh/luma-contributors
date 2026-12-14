// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGraphOutputViews,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUOrdinaryLeastSquares,
  type GPUOrdinaryLeastSquaresProps
} from '../spatial-regression/gpu-ordinary-least-squares';
import {
  GPUSpatialErrorMaximumLikelihood,
  type GPUSpatialErrorMaximumLikelihoodProps
} from '../spatial-regression/gpu-spatial-error-maximum-likelihood';
import {
  GPUSpatialLagMaximumLikelihood,
  type GPUSpatialLagMaximumLikelihoodProps
} from '../spatial-regression/gpu-spatial-lag-maximum-likelihood';
import {
  GPU_SPATIAL_ERROR_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT,
  GPU_SPATIAL_LAG_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT
} from '../spatial-regression/spatial-maximum-likelihood-parameters';
import {SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT} from '../spatial-regression/spatial-regression-solve';
import {
  getGPUSpatialWeightsChunks,
  getGPUSpatialWeightsLossViews,
  getGPUSpatialWeightsOrChunksViews,
  type GPUChunkedSpatialWeights
} from '../spatial-weights/gpu-chunked-spatial-weights';
import {GPUSpatialLag} from '../spatial-weights/gpu-spatial-lag';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import {snapshotWeightsDescription} from '../spatial-weights/weights-construction-snapshot';

const OPERATION = 'GPUSpatialLaggedRegression';

type SuppliedFitFields = 'id' | 'weights' | 'predictors' | 'response' | 'predictorCount';

export type GPUSpatialLaggedRegressionModel =
  | ({kind: 'slx'} & Omit<GPUOrdinaryLeastSquaresProps, SuppliedFitFields>)
  | ({kind: 'durbin'} & Omit<GPUSpatialLagMaximumLikelihoodProps, SuppliedFitFields>)
  | ({kind: 'sdem'} & Omit<GPUSpatialErrorMaximumLikelihoodProps, SuppliedFitFields>);

export type GPUSpatialLaggedRegressionOutput = {
  /** The raw lag of every original predictor, same shape as predictors. */
  laggedPredictors: GraphDataView<'float32'>;
  /** Original predictors followed by the selected lagged predictors, row-major. */
  design: GraphDataView<'float32'>;
};

export type GPUSpatialLaggedRegressionProps = {
  id?: string;
  /** Validated square CSR weights. The same supplied W defines all lag and dependence terms. */
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  predictors: GraphDataView<'float32'>;
  predictorCount: number;
  response: GraphDataView<'float32'>;
  /** Unique zero-based predictor indices in desired coefficient order. Defaults to all predictors. */
  laggedPredictorColumns?: readonly number[];
  model: GPUSpatialLaggedRegressionModel;
  output: GPUSpatialLaggedRegressionOutput;
};

const ML_FIELDS = [
  'output',
  'maximumPower',
  'traceMode',
  'tailExtrapolation',
  'logDeterminant',
  'eigenvalues',
  'traceProbeCount',
  'traceParameters',
  'tileRowCount'
] as const;
const ML_OUTPUT_FIELDS = ['table', 'summary', 'residuals', 'powerTraceStandardErrors'] as const;

/**
 * Fits SLX, spatial Durbin or spatial Durbin error regression. The design is [X, WX_selected],
 * with one implicit intercept inserted by the selected fit. The existing fit owns coefficient
 * inference, likelihood and solver status. For Durbin and SDEM the dependence parameter is last.
 *
 * Per-frame inputs are buffer contents. Compile-time settings are the row and column counts,
 * lagged column selection, weights layout, optional view presence, and the model's fit options.
 * W is applied as supplied. For SLX, the OLS mask selects regression rows after computing WX.
 * Supply finite neighbor values and validate CSR with GPUSpatialWeightsValidation before fitting.
 */
export class GPUSpatialLaggedRegression implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly lag: GPUSpatialLag;
  private readonly fit:
    | GPUOrdinaryLeastSquares
    | GPUSpatialLagMaximumLikelihood
    | GPUSpatialErrorMaximumLikelihood;
  private readonly output: Readonly<GPUSpatialLaggedRegressionOutput>;
  private readonly laggedPredictorColumns: readonly number[];
  private readonly predictors: GraphDataView<'float32'>;

  constructor(input: GPUSpatialLaggedRegressionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'weights',
      'predictors',
      'response',
      'predictorCount',
      'laggedPredictorColumns',
      'model',
      'output'
    ]);
    this.id = props.id ?? 'spatial-lagged-regression';
    const id = this.id;
    const identity = {id, contributor: OPERATION};
    const {model, predictorCount, predictors, response} = props;
    validateRequirement(
      id,
      model !== undefined && model !== null,
      'model must supply an slx, durbin or sdem descriptor'
    );
    const kind = model.kind;
    validateRequirement(
      id,
      kind === 'slx' || kind === 'durbin' || kind === 'sdem',
      'model.kind must be slx, durbin or sdem'
    );
    const maximumPredictorCount =
      kind === 'durbin'
        ? GPU_SPATIAL_LAG_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT
        : kind === 'sdem'
          ? GPU_SPATIAL_ERROR_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT
          : SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT - 1;
    validateCapacity(id, 'predictorCount', predictorCount, 1, maximumPredictorCount - 1);
    const requested = props.laggedPredictorColumns;
    validateRequirement(
      id,
      requested === undefined || Array.isArray(requested),
      'laggedPredictorColumns must be an array of predictor indices'
    );
    const laggedColumns = Object.freeze(
      requested === undefined
        ? Array.from({length: predictorCount}, (_, column) => column)
        : Array.from(requested)
    );
    validateCapacity(
      id,
      'laggedPredictorColumns.length',
      laggedColumns.length,
      1,
      Math.min(predictorCount, maximumPredictorCount - predictorCount)
    );
    for (const column of laggedColumns) {
      validateCapacity(id, 'laggedPredictorColumns entry', column, 0, predictorCount - 1);
    }
    validateRequirement(
      id,
      new Set(laggedColumns).size === laggedColumns.length,
      'laggedPredictorColumns must contain unique indices'
    );
    this.laggedPredictorColumns = laggedColumns;

    validateSinglePackedView(response, ['float32'], identity, 'response');
    validateSinglePackedView(predictors, ['float32'], identity, 'predictors');
    this.predictors = predictors;
    const rows = response.length;
    validateCapacity(id, 'response.length', rows);
    validateViewLength(id, 'predictors', predictors, rows * predictorCount);
    validateRequirement(
      id,
      typeof props.weights === 'object' && props.weights !== null,
      'weights must supply square CSR weights'
    );
    const weights = snapshotWeightsDescription(props.weights);
    const weightRows = 'chunks' in weights ? weights.rowCount : (weights.offsets?.length ?? 0) - 1;
    validateCapacity(id, 'weights row count', weightRows, rows, rows);
    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply laggedPredictors and design views'
    );
    const output = captureConstructionFields(props.output, ['laggedPredictors', 'design']);
    this.output = output;
    const designPredictorCount = predictorCount + laggedColumns.length;
    validateSinglePackedView(
      output.laggedPredictors,
      ['float32'],
      identity,
      'output.laggedPredictors'
    );
    validateSinglePackedView(output.design, ['float32'], identity, 'output.design');
    validateViewLength(id, 'output.laggedPredictors', output.laggedPredictors, predictors.length);
    validateViewLength(id, 'output.design', output.design, rows * designPredictorCount);
    validateCapacity(id, 'output.design.length', output.design.length);

    this.lag = new GPUSpatialLag({
      id: `${id}-lag`,
      weights,
      values: predictors,
      columnCount: predictorCount,
      output: output.laggedPredictors
    });
    const checkedWeights = this.lag.props.weights;
    const fitFields = {
      id: `${id}-${kind}`,
      weights: checkedWeights,
      predictors: output.design,
      predictorCount: designPredictorCount,
      response
    };
    const fit =
      kind === 'slx'
        ? new GPUOrdinaryLeastSquares({
            ...captureModelOutput(
              id,
              captureConstructionFields(model, ['mask', 'parameters', 'tileRowCount', 'output']),
              [
                'coefficients',
                'standardErrors',
                'tStatistics',
                'summary',
                'residuals',
                'fitted',
                'predictions'
              ],
              false
            ),
            ...fitFields
          })
        : kind === 'durbin'
          ? new GPUSpatialLagMaximumLikelihood({
              ...captureModelOutput(
                id,
                captureConstructionFields(model, ML_FIELDS),
                [...ML_OUTPUT_FIELDS, 'powerTraces', 'powerSums', 'infinityNorm'],
                true
              ),
              ...fitFields
            })
          : new GPUSpatialErrorMaximumLikelihood({
              ...captureModelOutput(
                id,
                captureConstructionFields(model, ML_FIELDS),
                ML_OUTPUT_FIELDS,
                true
              ),
              ...fitFields
            });
    this.fit = fit;

    const fitInputs =
      fit instanceof GPUOrdinaryLeastSquares
        ? [fit.props.mask, fit.props.parameters]
        : [fit.props.eigenvalues, fit.props.traceParameters];
    const outputs = getGraphOutputViews(fit.props.output);
    const chunks = getGPUSpatialWeightsChunks(checkedWeights);
    const weightViews = [
      ...getGPUSpatialWeightsOrChunksViews(checkedWeights),
      ...[checkedWeights, ...chunks.map(chunk => chunk.weights)].flatMap(part =>
        Object.values(part.status ?? {})
      )
    ];
    validateGraphOutputsDisjointFromInputs(id, output, [
      predictors,
      response,
      ...weightViews,
      ...fitInputs
    ]);
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.design': output.design},
      {'output.laggedPredictors': output.laggedPredictors}
    );
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      predictors,
      output.laggedPredictors,
      ...weightViews
    ]);
    // Unnormalized float32 lag uses two sum nodes per chunk and one suppression node per loss.
    this.estimatedCommandNodeCount =
      1 +
      2 * chunks.length +
      getGPUSpatialWeightsLossViews(checkedWeights).length +
      fit.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, lag, fit, output, laggedPredictorColumns, predictors} = this;
    const predictorCount = fit.props.predictorCount - laggedPredictorColumns.length;
    const designPredictorCount = predictorCount + laggedPredictorColumns.length;
    validateGraphChunkBindingRanges(graph, id, {predictors, ...output});
    return [
      ...lag.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-design`,
        operation: OPERATION,
        variant: 'design',
        invocationCount: output.design.length,
        bindings: [
          {name: 'predictors', view: predictors, type: 'f32', access: 'read'},
          {name: 'lags', view: output.laggedPredictors, type: 'f32', access: 'read'},
          {name: 'design', view: output.design, type: 'f32', access: 'read_write'}
        ],
        declarations: `const LAGGED_COLUMNS = array<u32, ${laggedPredictorColumns.length}>(${laggedPredictorColumns.map(column => `${column}u`).join(', ')});`,
        body: `let column = index % ${designPredictorCount}u;
let rowBase = (index / ${designPredictorCount}u) * ${predictorCount}u;
if (column < ${predictorCount}u) {
  design[designOffset + index] = predictors[predictorsOffset + rowBase + column];
} else {
  design[designOffset + index] = lags[lagsOffset + rowBase + LAGGED_COLUMNS[column - ${predictorCount}u]];
}`
      }),
      ...fit.getCommandNodes(graph)
    ];
  }
}

function captureModelOutput<
  Settings extends {
    output: {status: {code: GraphDataView<'uint32'>; converged?: GraphDataView<'uint32'>}};
  },
  const Fields extends readonly Exclude<keyof Settings['output'], 'status'>[]
>(
  id: string,
  settings: Settings,
  fields: Fields & (number extends Fields['length'] ? never : unknown),
  writesConverged: boolean
) {
  validateRequirement(
    id,
    Boolean(settings.output),
    'model.output must supply the selected fit output views'
  );
  const source = settings.output.status;
  const path = 'model.output.status';
  validateRequirement(id, Boolean(source), `${path} must supply the solver code view`);
  const status: {code: GraphDataView<'uint32'>; converged?: GraphDataView<'uint32'>} =
    writesConverged
      ? captureWritableStatusFields(id, source, ['code', 'converged'], path)
      : captureWritableStatusFields(id, source, ['code'], path);
  const identity = {id, contributor: OPERATION};
  validateSinglePackedView(status.code, ['uint32'], identity, `${path}.code`);
  validateViewLength(id, `${path}.code`, status.code, 1);
  if (status.converged !== undefined) {
    validateSinglePackedView(status.converged, ['uint32'], identity, `${path}.converged`);
    validateViewLength(id, `${path}.converged`, status.converged, 1);
  }
  const output = captureConstructionFields<Settings['output'], Fields>(settings.output, fields);
  return {...settings, output: {...output, status}};
}
