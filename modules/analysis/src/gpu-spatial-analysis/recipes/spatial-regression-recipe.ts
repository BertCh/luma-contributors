// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRequirement,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createTransientView} from '@luma.gl/graph/api';
import {
  createWeightsLossNodes,
  getWeightsLossSources,
  validateWeightsLossSources
} from '../spatial-weights/spatial-weights-loss';
import {resolveRecipeDestinations} from './recipe-utils';

import {addPreparedRecipe, writeRecipeParameters} from './prepared-recipe';

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUInferenceMetadata,
  GPUSpatialContext,
  GPURecipeStageStatusPort
} from '../../analysis-core/contracts/index';
import {GPUParameterBuffer} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUSpatialAutocorrelationParameterValues,
  GPULocalMoran,
  GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH,
  GPU_SPATIAL_AUTOCORRELATION_PARAMETER_SCHEMA,
  type GPUSpatialAutocorrelationSettings
} from '../spatial-autocorrelation/index';
import {
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_SUMMARY_LENGTH,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_ERROR,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_LAG,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_ERROR,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_LAG,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_STRIDE,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH,
  GPUGeographicallyWeightedRegression,
  GPUOrdinaryLeastSquares,
  SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT,
  GPUSpatialRegressionDiagnostics
} from '../spatial-regression/index';
import {resolveOrdinaryLeastSquaresPredictorCount} from '../spatial-regression/ordinary-least-squares-parameters';
import type {GPUNeighborSearchOutput} from '../neighbor-search/gpu-neighbor-search';
import type {GPUSpatialWeights} from '../spatial-weights/index';
import {
  assertRecipe,
  getOrCreateView,
  RecipeBuilder,
  type GPURecipeOverrides,
  type GPURecipeResult
} from './recipe-utils';
import {IS_NAN_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';

/** Specification search outcome: no spatial dependence detected, OLS is adequate. */
export const GPU_SPATIAL_REGRESSION_SPECIFICATION_OLS = 0;
/** Specification search outcome: estimate a spatial lag model. */
export const GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG = 1;
/** Specification search outcome: estimate a spatial error model. */
export const GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR = 2;
/** Specification search outcome: both robust tests are significant (SARMA or a richer model). */
export const GPU_SPATIAL_REGRESSION_SPECIFICATION_LAG_AND_ERROR = 3;
/** Specification search outcome: the diagnostics failed or a needed p-value is NaN. */
export const GPU_SPATIAL_REGRESSION_SPECIFICATION_UNDETERMINED = 4;

/**
 * Anselin's (2005) specification search rule, as a pure function. `tests` holds the six
 * `[statistic, degrees of freedom, p-value]` rows of `GPUSpatialRegressionDiagnostics`; the GPU
 * node of the recipe evaluates exactly this rule. With significance level `alpha` and
 * "significant" meaning `p <= alpha`:
 *
 * 1. If `status` is not 0 or a needed p-value is NaN: `UNDETERMINED` (4). A failed diagnostic is
 *    never reported as "OLS adequate".
 * 2. Neither LM-lag nor LM-error significant: `OLS` (0).
 * 3. Only LM-lag significant: `SPATIAL_LAG` (1). Only LM-error significant: `SPATIAL_ERROR` (2).
 * 4. Both significant: look at the robust tests. Only robust LM-lag significant: lag (1). Only
 *    robust LM-error significant: error (2). Both significant: `LAG_AND_ERROR` (3), where Anselin
 *    advises taking the model with the larger robust statistic or a SARMA specification. Neither
 *    significant: the model whose classic LM statistic is larger (lag on a tie).
 *
 * Source: L. Anselin (2005), "Exploring Spatial Data with GeoDa: A Workbook", section on the
 * spatial regression decision process (the decision tree from the LM tests).
 */
export function getSpatialRegressionSpecification(
  tests: ArrayLike<number>,
  status: number,
  significanceLevel = 0.05
): number {
  const stride = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_STRIDE;
  const statistic = (row: number) => tests[row * stride];
  const pValue = (row: number) => tests[row * stride + 2];
  const lag = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_LAG;
  const error = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_ERROR;
  const robustLag = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_LAG;
  const robustError = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_ERROR;
  if (status !== 0 || Number.isNaN(pValue(lag)) || Number.isNaN(pValue(error))) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_UNDETERMINED;
  }
  const lagSignificant = pValue(lag) <= significanceLevel;
  const errorSignificant = pValue(error) <= significanceLevel;
  if (!lagSignificant && !errorSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_OLS;
  }
  if (lagSignificant && !errorSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG;
  }
  if (!lagSignificant && errorSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR;
  }
  if (Number.isNaN(pValue(robustLag)) || Number.isNaN(pValue(robustError))) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_UNDETERMINED;
  }
  const robustLagSignificant = pValue(robustLag) <= significanceLevel;
  const robustErrorSignificant = pValue(robustError) <= significanceLevel;
  if (robustLagSignificant && robustErrorSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_LAG_AND_ERROR;
  }
  if (robustLagSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG;
  }
  if (robustErrorSignificant) {
    return GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR;
  }
  return statistic(lag) >= statistic(error)
    ? GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG
    : GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR;
}

/** Word of the significance level in the spatial autocorrelation parameters. */
const SIGNIFICANCE_LEVEL_WORD = GPU_SPATIAL_AUTOCORRELATION_PARAMETER_SCHEMA.fields.find(
  field => field.name === 'significanceLevel'
)!.wordOffset;

/**
 * Single-invocation GPU evaluation of {@link getSpatialRegressionSpecification}. The significance
 * level is read per frame from the spatial autocorrelation `parameters` (the same word the residual
 * local Moran reads), never baked into the kernel.
 * @internal
 */
class SpatialRegressionSpecificationSearch implements GPUCommandNodeProducer<never> {
  constructor(
    readonly props: {
      id: string;
      tests: GraphDataView<'float32'>;
      status: GraphDataView<'uint32'>;
      parameters: GraphDataView<'float32'>;
      decision: GraphDataView<'uint32'>;
    }
  ) {}

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props} = this;
    const stride = GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_STRIDE;
    const row = (name: string, test: number) =>
      `let ${name}Statistic = tests[testsOffset + ${test * stride}u];
  let ${name}P = tests[testsOffset + ${test * stride + 2}u];`;
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${props.id}-specification`,
        operation: 'GPUSpatialRegressionSpecificationSearch',
        bindings: [
          {name: 'tests', view: props.tests, type: 'f32', access: 'read'},
          {name: 'diagnosticsStatus', view: props.status, type: 'u32', access: 'read'},
          {name: 'searchParameters', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'decisionOut', view: props.decision, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        declarations: IS_NAN_VALUE_WGSL,
        body: `let ALPHA = searchParameters[searchParametersOffset + ${SIGNIFICANCE_LEVEL_WORD}u];
  ${row('lag', GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_LAG)}
  ${row('error', GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_LM_ERROR)}
  ${row('robustLag', GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_LAG)}
  ${row('robustError', GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_ROBUST_LM_ERROR)}
  var decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_UNDETERMINED}u;
  if (diagnosticsStatus[diagnosticsStatusOffset] == 0u && !isNanValue(lagP) && !isNanValue(errorP)) {
    let lagSignificant = lagP <= ALPHA;
    let errorSignificant = errorP <= ALPHA;
    if (!lagSignificant && !errorSignificant) {
      decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_OLS}u;
    } else if (lagSignificant && !errorSignificant) {
      decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG}u;
    } else if (!lagSignificant && errorSignificant) {
      decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR}u;
    } else if (!isNanValue(robustLagP) && !isNanValue(robustErrorP)) {
      let robustLagSignificant = robustLagP <= ALPHA;
      let robustErrorSignificant = robustErrorP <= ALPHA;
      if (robustLagSignificant && robustErrorSignificant) {
        decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_LAG_AND_ERROR}u;
      } else if (robustLagSignificant) {
        decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG}u;
      } else if (robustErrorSignificant) {
        decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR}u;
      } else if (lagStatistic >= errorStatistic) {
        decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_LAG}u;
      } else {
        decision = ${GPU_SPATIAL_REGRESSION_SPECIFICATION_SPATIAL_ERROR}u;
      }
    }
  }
  decisionOut[decisionOutOffset] = decision;`
      })
    ];
  }
}

/** Optional geographically weighted fits added to the regression recipe. */
export type GPUSpatialRegressionLocalFitOptions = {
  /** Positions in the coordinates of `spatialContext`, one per row. */
  positions: GraphDataView<'float32x2'>;
  /** Context of `positions`; bandwidths use its length unit. Omitted means native planar. */
  spatialContext?: GPUSpatialContext;
  /** `getGPUGeographicallyWeightedRegressionParameterValues` view. */
  parameters: GraphDataView<'float32'>;
  /** Compile-time ladder capacity (default of the contributor: 32). */
  maximumBandwidthCount?: number;
  /** Compile-time adaptive neighbor bound (default of the contributor: 128). */
  maximumNeighborCount?: number;
  /**
   * Compile-time bandwidth refinement passes after the caller ladder (`false` or 0 for a fixed
   * ladder). Defaults to the contributor's default, 2 passes.
   */
  refinement?: boolean | number;
};

/** Properties for {@link addSpatialRegressionRecipe}. */
export type GPUSpatialRegressionRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    ols?: {
      coefficients?: GraphDataView<'float32'>;
      standardErrors?: GraphDataView<'float32'>;
      tStatistics?: GraphDataView<'float32'>;
      summary?: GraphDataView<'float32'>;
      /** Solver `code` (0 on success). */
      status?: {code?: GraphDataView<'uint32'>};
      residuals?: GraphDataView<'float32'>;
      fitted?: GraphDataView<'float32'>;
    };
    diagnostics?: {
      tests?: GraphDataView<'float32'>;
      summary?: GraphDataView<'float32'>;
      /** Diagnostics `code` (0 on success). */
      status?: {code?: GraphDataView<'uint32'>};
    };
    specification?: {decision?: GraphDataView<'uint32'>};
    residualMoran?: {
      zScores?: GraphDataView<'float32'>;
      localI?: GraphDataView<'float32'>;
      quadrants?: GraphDataView<'uint32'>;
      pValues?: GraphDataView<'float32'>;
    };
    localFits?: {
      coefficients?: GraphDataView<'float32'>;
      localR2?: GraphDataView<'float32'>;
      residuals?: GraphDataView<'float32'>;
      selectedBandwidth?: GraphDataView<'float32'>;
      localStatus?: GraphDataView<'uint32'>;
      summary?: GraphDataView<'float32'>;
    };
  }
> & {
  /** Prefix for every node and transient ID. Defaults to `'spatial-regression'`. */
  id?: string;
  /** Row-major `row * predictorCount + column` predictors, without intercept. */
  predictors: GraphDataView<'float32'>;
  /** Response, one per row. */
  response: GraphDataView<'float32'>;
  /**
   * Optional row mask of the OLS fit (zero excludes the row), also given to the diagnostics and
   * the residual local Moran, which analyze the fitted rows only (see
   * `GPUSpatialRegressionDiagnostics`). Not applied to `localFits`.
   */
  mask?: GraphDataView<'uint32'>;
  /**
   * Passed to the diagnostics: rescale each fitted row's remaining weights to sum to 1 (default
   * false). Use it after masking when `weights` were row-standardized.
   */
  restandardizeRows?: boolean;

  /** Number of predictor columns, inferred from predictors.length / response.length when omitted.
   * At most 15 for OLS and diagnostics, 11 with `localFits`. Zero-row layouts require an explicit count.
   */
  predictorCount?: number;
  /**
   * Square weights of the diagnostics and the residual local Moran. Any sparsity pattern is
   * accepted, including asymmetric ones such as plain k-nearest-neighbor weights (the diagnostics
   * count one-way links exactly as the dense definitions do). Built by the caller or by an earlier
   * contributor in the same graph.
   */
  weights: GPUSpatialWeights;
  /**
   * Per-frame settings: `significanceLevel` (default 0.05) of both the specification search and
   * the residual local Moran, optional fixed moments of the latter. The recipe packs them into
   * `parameters` and derives `result.inference` from the same object; change them per frame with
   * `result.setSettings`.
   */
  settings?: GPUSpatialRegressionRecipeSettings;
  /**
   * A `GPUParameterBuffer` of at least `GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH` float32
   * values that the recipe fills from `settings`.
   */
  parameters: GPUParameterBuffer<'float32'>;
  /** Optional OLS ridge parameters (`getGPUOrdinaryLeastSquaresParameterValues`). */
  olsParameters?: GraphDataView<'float32'>;
  /** Rows per tile of the OLS and diagnostics reductions. */
  tileRowCount?: number;
  /** Geographically weighted local fits; skipped when absent. */
  localFits?: GPUSpatialRegressionLocalFitOptions;
};

/** Per-frame settings of {@link addSpatialRegressionRecipe} (the spatial autocorrelation settings). */
export type GPUSpatialRegressionRecipeSettings = GPUSpatialAutocorrelationSettings;

/** Named outputs of {@link addSpatialRegressionRecipe}. */
export type GPUSpatialRegressionRecipeOutputs = Pick<
  GPUSpatialRegressionRecipeViews,
  'ols' | 'diagnostics' | 'specification' | 'residualMoran' | 'localFits'
>;

/** Spatial-regression outputs and top-level convenience fields; no intermediate ports. */
export type GPUSpatialRegressionRecipeResult = Omit<
  GPURecipeResult<GPUSpatialRegressionRecipeOutputs, Record<never, never>>,
  'status'
> & {
  status: {
    stages: readonly (GPURecipeStageStatusPort & {
      /** Per-observation GWR codes, present only for the geographically-weighted-regression stage.
       * Uses the contributor's localStatus codes; this is not a one-row stage code or count.
       */
      rowCodes?: GraphDataView<'uint32'>;
    })[];
  };
} & GPUSpatialRegressionRecipeViews;

type GPUSpatialRegressionRecipeViews = {
  rowCount: number;
  ols: {
    coefficients: GraphDataView<'float32'>;
    standardErrors: GraphDataView<'float32'>;
    tStatistics: GraphDataView<'float32'>;
    summary: GraphDataView<'float32'>;
    /** Solver `code` (0 on success). */
    status: {code: GraphDataView<'uint32'>};
    residuals: GraphDataView<'float32'>;
    fitted: GraphDataView<'float32'>;
  };
  diagnostics: {
    tests: GraphDataView<'float32'>;
    summary: GraphDataView<'float32'>;
    /** Diagnostics `code` (0 on success). */
    status: {code: GraphDataView<'uint32'>};
  };
  residualMoran: {
    zScores: GraphDataView<'float32'>;
    localI: GraphDataView<'float32'>;
    quadrants: GraphDataView<'uint32'>;
    pValues: GraphDataView<'float32'>;
  };
  /**
   * GPU-written specification search outcome (one `uint32`): one of the
   * `GPU_SPATIAL_REGRESSION_SPECIFICATION_*` constants, from {@link getSpatialRegressionSpecification}.
   */
  specification: {decision: GraphDataView<'uint32'>};
  /** How the residual local Moran p-values and quadrants were produced, from the packed settings. */
  inference: GPUInferenceMetadata;
  /**
   * Writes `settings` into `parameters` for the next submitted encoding and updates `inference`.
   * Throws, writing nothing, on invalid settings.
   */
  setSettings: (settings: GPUSpatialRegressionRecipeSettings) => void;
  /** Present when `localFits` was requested. */
  localFits?: {
    coefficients: GraphDataView<'float32'>;
    localR2: GraphDataView<'float32'>;
    residuals: GraphDataView<'float32'>;
    selectedBandwidth: GraphDataView<'float32'>;
    localStatus: GraphDataView<'uint32'>;
    summary: GraphDataView<'float32'>;
  };
};

/**
 * Spatial regression recipe: OLS, spatial dependence diagnostics on its residuals, a GPU-written
 * specification decision, a residual local Moran map, and optionally geographically weighted local
 * fits.
 *
 * Chain: `GPUOrdinaryLeastSquares` -> `GPUSpatialRegressionDiagnostics` (LM tests, residual
 * Moran) -> specification search (Anselin's rule, see {@link getSpatialRegressionSpecification}:
 * 0 OLS adequate, 1 spatial lag, 2 spatial error, 3 both robust tests significant, 4 undetermined,
 * at `significanceLevel`) and `GPULocalMoran` of the OLS residuals;
 * `GPUGeographicallyWeightedRegression` runs on the same inputs. A `mask` (or non-finite rows)
 * is handled end to end: the diagnostics analyze the fitted rows with `W` restricted to them
 * (`restandardizeRows` rescales the remaining weights), and `diagnostics.summary` reports the
 * excluded row count. The recipe stops at the decision and does not estimate the lag or error
 * model; follow the decision with `GPUSpatialTwoStageLeastSquares` or `GPUSpatialErrorGM`.
 *
 * Stages `ordinary-least-squares` and `spatial-diagnostics` expose one solver word as `code`
 * (0 on success) and one excluded-row count as `status.invalidCount`. OLS subtracts the
 * summary's included-row count from the input row count. Diagnostics uses its summary's
 * excluded-row count, which also accounts for unusable OLS residuals. Both counts are
 * available after failed fits. Optional `geographically-weighted-regression` publishes
 * `rowCodes`, one GWR `localStatus` code per observation.
 */
export function addSpatialRegressionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSpatialRegressionRecipeProps
): GPUSpatialRegressionRecipeResult {
  return addPreparedRecipe(graph, props, declareSpatialRegressionRecipe);
}

function declareSpatialRegressionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSpatialRegressionRecipeProps
): GPUSpatialRegressionRecipeResult {
  const destinations = resolveRecipeDestinations(props.id ?? 'spatial-regression', props);
  validateRequirement(
    props.id ?? 'spatial-regression',
    destinations?.localFits === undefined || Boolean(props.localFits),
    'output.localFits requires localFits; received a destination for a disabled stage'
  );
  const captured = captureConstructionFields(props, [
    'id',
    'weights',
    'predictors',
    'response',
    'predictorCount',
    'parameters',
    'settings',
    'mask',
    'restandardizeRows',
    'olsParameters',
    'tileRowCount',
    'localFits'
  ]);
  const suppliedWeights: typeof captured.weights & Pick<GPUNeighborSearchOutput, 'neighborCounts'> =
    captured.weights;
  const weights = captureConstructionFields(suppliedWeights, [
    'offsets',
    'neighbors',
    'weights',
    'distances',
    'spatialContext',
    'information',
    'status',
    'neighborCounts'
  ]);
  const output = captureConstructionFields(destinations ?? {}, [
    'ols',
    'diagnostics',
    'specification',
    'residualMoran',
    'localFits'
  ]);
  const olsPorts = captureConstructionFields(output.ols ?? {}, [
    'coefficients',
    'standardErrors',
    'tStatistics',
    'summary',
    'status',
    'residuals',
    'fitted'
  ]);
  const diagnosticsPorts = captureConstructionFields(output.diagnostics ?? {}, [
    'tests',
    'summary',
    'status'
  ]);
  props = {
    ...captured,
    weights: {
      ...weights,
      ...(weights.status
        ? {
            status: captureConstructionFields(weights.status, [
              'count',
              'requiredCount',
              'overflow',
              'candidateOverflow',
              'complete',
              'invalidCount',
              'uncertainCount',
              'iterationCount',
              'converged',
              'iterationLimitReached',
              'approximation',
              'unresolvedCount'
            ])
          }
        : {})
    },
    output: {
      ols: {
        ...olsPorts,
        ...(olsPorts.status ? {status: captureConstructionFields(olsPorts.status, ['code'])} : {})
      },
      diagnostics: {
        ...diagnosticsPorts,
        ...(diagnosticsPorts.status
          ? {status: captureConstructionFields(diagnosticsPorts.status, ['code'])}
          : {})
      },
      ...(output.specification
        ? {specification: captureConstructionFields(output.specification, ['decision'])}
        : {}),
      ...(output.residualMoran
        ? {
            residualMoran: captureConstructionFields(output.residualMoran, [
              'zScores',
              'localI',
              'quadrants',
              'pValues'
            ])
          }
        : {}),
      ...(output.localFits
        ? {
            localFits: captureConstructionFields(output.localFits, [
              'coefficients',
              'localR2',
              'residuals',
              'selectedBandwidth',
              'localStatus',
              'summary'
            ])
          }
        : {})
    },
    ...(captured.localFits
      ? {
          localFits: captureConstructionFields(captured.localFits, [
            'positions',
            'spatialContext',
            'parameters',
            'maximumBandwidthCount',
            'maximumNeighborCount',
            'refinement'
          ])
        }
      : {})
  };
  const id = props.id ?? 'spatial-regression';
  const writes: Record<string, GraphDataView | undefined> = {};
  for (const [stage, ports] of Object.entries(props.output ?? {}))
    for (const [name, view] of Object.entries(ports)) {
      if (!view) continue;
      if (name === 'status') {
        for (const [statusName, statusView] of Object.entries(view))
          writes[`${stage}.status.${statusName}`] =
            statusName === 'code'
              ? getStatusRows(graph, statusView as GraphDataView<'uint32'>, 1)
              : (statusView as GraphDataView);
      } else writes[`${stage}.${name}`] = view as GraphDataView;
    }
  const lossInputs = {
    'weights.status.count': props.weights.status?.count,
    'weights.status.requiredCount': props.weights.status?.requiredCount,
    'weights.status.overflow': props.weights.status?.overflow,
    'weights.status.candidateOverflow': props.weights.status?.candidateOverflow,
    'weights.status.complete': props.weights.status?.complete
  };
  for (const [inputName, input] of Object.entries(lossInputs))
    for (const [outputName, outputView] of Object.entries(writes))
      if (input && outputView)
        validateDisjointWritableViews(
          id,
          {[inputName]: input, [outputName]: outputView},
          {separateDispatches: true}
        );
  const builder = new RecipeBuilder(graph);
  let spatialWeights = props.weights;
  if (props.weights.status?.complete) {
    const sources = getWeightsLossSources([props.weights], id, true);
    validateGraphViewsBelongToGraph(
      id,
      graph,
      validateWeightsLossSources(id, [props.weights], true)
    );
    const loss = createTransientView(graph, `${id}-weights-input-loss`, 'uint32', 1);
    builder.addGlue(
      'weights-input-completeness',
      createWeightsLossNodes(
        graph,
        `${id}-weights-input`,
        [...sources.overflow, ...sources.candidateOverflow],
        loss,
        false,
        sources.complete
      )
    );
    // Convert positive certificates into the shared negative-loss vocabulary before consumers
    // whose snapshots may not yet preserve the positive word. Keep count evidence independent.
    spatialWeights = {
      ...props.weights,
      status: {...props.weights.status, complete: undefined, overflow: loss}
    };
  }
  const outputOverrides = props.output ?? {};
  const rowCount = props.response.length;
  const predictorCount = resolveOrdinaryLeastSquaresPredictorCount(
    id,
    props.predictors.length,
    rowCount,
    props.predictorCount,
    SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT - 1
  );
  validateRequirement(
    id,
    props.predictors.length === rowCount * predictorCount,
    `predictors.length must equal response.length * predictorCount (${rowCount * predictorCount}); received ${props.predictors.length}`
  );
  assertRecipe(
    'addSpatialRegressionRecipe',
    props.parameters.length >= GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH,
    `parameters needs ${GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH} values`
  );
  const parameters = props.parameters.importToGraph(graph, `${id}-parameters`);

  const olsInput = outputOverrides.ols ?? {};
  const ols = {
    coefficients: getOrCreateView(
      graph,
      `${id}-coefficients`,
      'float32',
      predictorCount + 1,
      olsInput.coefficients
    ),
    standardErrors: getOrCreateView(
      graph,
      `${id}-standard-errors`,
      'float32',
      predictorCount + 1,
      olsInput.standardErrors
    ),
    tStatistics: getOrCreateView(
      graph,
      `${id}-t-statistics`,
      'float32',
      predictorCount + 1,
      olsInput.tStatistics
    ),
    summary: getOrCreateView(
      graph,
      `${id}-ols-summary`,
      'float32',
      GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
      olsInput.summary
    ),
    status: {code: getOrCreateView(graph, `${id}-ols-status`, 'uint32', 1, olsInput.status?.code)},
    residuals: getOrCreateView(graph, `${id}-residuals`, 'float32', rowCount, olsInput.residuals),
    fitted: getOrCreateView(graph, `${id}-fitted`, 'float32', rowCount, olsInput.fitted)
  };
  builder.add(
    new GPUOrdinaryLeastSquares({
      id: `${id}-ols`,
      predictors: props.predictors,
      response: props.response,
      parameters: props.olsParameters,
      mask: props.mask,
      predictorCount,
      tileRowCount: props.tileRowCount,
      output: ols
    })
  );

  const diagnosticsInput = outputOverrides.diagnostics ?? {};
  const diagnostics = {
    tests: getOrCreateView(
      graph,
      `${id}-tests`,
      'float32',
      GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH,
      diagnosticsInput.tests
    ),
    summary: getOrCreateView(
      graph,
      `${id}-diagnostics-summary`,
      'float32',
      GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH,
      diagnosticsInput.summary
    ),
    status: {
      code: getOrCreateView(
        graph,
        `${id}-diagnostics-status`,
        'uint32',
        1,
        diagnosticsInput.status?.code
      )
    }
  };
  builder.add(
    new GPUSpatialRegressionDiagnostics({
      id: `${id}-diagnostics`,
      weights: spatialWeights,
      predictors: props.predictors,
      response: props.response,
      residuals: ols.residuals,
      mask: props.mask,
      restandardizeRows: props.restandardizeRows,
      predictorCount,
      tileRowCount: props.tileRowCount,
      output: diagnostics
    })
  );

  const olsInvalidCount = createTransientView(graph, `${id}-ols-excluded-count`, 'uint32', 1);
  const diagnosticsInvalidCount = createTransientView(
    graph,
    `${id}-diagnostics-excluded-count`,
    'uint32',
    1
  );
  builder.addGlue(
    'excluded-row-counts',
    createWGSLKernelNode(graph, {
      id: `${id}-excluded-row-counts`,
      operation: 'addSpatialRegressionRecipe',
      invocationCount: 2,
      bindings: [
        {name: 'olsSummary', view: ols.summary, type: 'f32', access: 'read'},
        {name: 'diagnosticsSummary', view: diagnostics.summary, type: 'f32', access: 'read'},
        {name: 'olsInvalidCount', view: olsInvalidCount, type: 'u32', access: 'read_write'},
        {
          name: 'diagnosticsInvalidCount',
          view: diagnosticsInvalidCount,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: `if (index == 0u) {
  olsInvalidCount[olsInvalidCountOffset] =
    ${rowCount}u - u32(olsSummary[olsSummaryOffset + ${GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT}u]);
} else {
  diagnosticsInvalidCount[diagnosticsInvalidCountOffset] =
    u32(diagnosticsSummary[diagnosticsSummaryOffset + ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT}u]);
}`
    })
  );

  const specification = {
    decision: getOrCreateView(
      graph,
      `${id}-specification-decision`,
      'uint32',
      1,
      outputOverrides.specification?.decision
    )
  };
  builder.add(
    new SpatialRegressionSpecificationSearch({
      id,
      tests: diagnostics.tests,
      status: diagnostics.status.code,
      parameters,
      decision: specification.decision
    }) as unknown as GPUCommandNodeProducer<Parameters>
  );

  const moranInput = outputOverrides.residualMoran ?? {};
  const residualMoran = {
    zScores: getOrCreateView(graph, `${id}-moran-z`, 'float32', rowCount, moranInput.zScores),
    localI: getOrCreateView(graph, `${id}-moran-i`, 'float32', rowCount, moranInput.localI),
    quadrants: getOrCreateView(
      graph,
      `${id}-moran-quadrants`,
      'uint32',
      rowCount,
      moranInput.quadrants
    ),
    pValues: getOrCreateView(graph, `${id}-moran-p`, 'float32', rowCount, moranInput.pValues)
  };
  const localMoran = builder.add(
    new GPULocalMoran({
      id: `${id}-residual-moran`,
      weights: spatialWeights,
      values: ols.residuals,
      mask: props.mask,
      parameters,
      output: residualMoran
    })
  );
  // One source of truth (rule 19): one packed significance level drives the specification search
  // and the residual Moran, and the metadata is derived from the same settings.
  const writeSettings = (settings: GPUSpatialRegressionRecipeSettings): GPUInferenceMetadata => {
    const values = getGPUSpatialAutocorrelationParameterValues(settings);
    const metadata = localMoran.getInferenceMetadata(settings);
    writeRecipeParameters(graph, props.parameters, values);
    return metadata;
  };

  const result: GPUSpatialRegressionRecipeResult = {
    contributors: builder.contributors,
    rowCount,
    ols,
    diagnostics,
    residualMoran,
    specification,
    inference: writeSettings(props.settings ?? {}),
    setSettings: settings => {
      result.inference = writeSettings(settings);
    },
    outputs: {ols, diagnostics, specification, residualMoran},
    intermediates: {},
    status: {
      stages: [
        {
          stage: 'ordinary-least-squares',
          status: {invalidCount: olsInvalidCount},
          code: getStatusRows(graph, ols.status.code, 1)
        },
        {
          stage: 'spatial-diagnostics',
          status: {invalidCount: diagnosticsInvalidCount},
          code: getStatusRows(graph, diagnostics.status.code, 1)
        }
      ]
    }
  };

  const local = props.localFits;
  if (local) {
    const provided = outputOverrides.localFits ?? {};
    const outputs = {
      coefficients: getOrCreateView(
        graph,
        `${id}-local-coefficients`,
        'float32',
        rowCount * (predictorCount + 1),
        provided.coefficients
      ),
      localR2: getOrCreateView(graph, `${id}-local-r2`, 'float32', rowCount, provided.localR2),
      residuals: getOrCreateView(
        graph,
        `${id}-local-residuals`,
        'float32',
        rowCount,
        provided.residuals
      ),
      selectedBandwidth: getOrCreateView(
        graph,
        `${id}-selected-bandwidth`,
        'float32',
        2,
        provided.selectedBandwidth
      ),
      localStatus: getOrCreateView(
        graph,
        `${id}-local-status`,
        'uint32',
        rowCount,
        provided.localStatus
      ),
      summary: getOrCreateView(
        graph,
        `${id}-local-summary`,
        'float32',
        GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_SUMMARY_LENGTH,
        provided.summary
      )
    };
    builder.add(
      new GPUGeographicallyWeightedRegression({
        id: `${id}-gwr`,
        positions: local.positions,
        spatialContext: local.spatialContext,
        predictors: props.predictors,
        predictorCount,
        response: props.response,
        parameters: local.parameters,
        maximumBandwidthCount: local.maximumBandwidthCount,
        maximumNeighborCount: local.maximumNeighborCount,
        refinement: local.refinement,
        output: outputs
      })
    );
    result.localFits = outputs;
    result.outputs['localFits'] = outputs;
    result.status.stages = [
      ...result.status.stages,
      {
        stage: 'geographically-weighted-regression',
        status: {},
        rowCodes: getStatusRows(graph, outputs.localStatus, rowCount)
      }
    ];
  }
  return result;
}

/** Publish only written status rows while retaining the caller's original output override. */
function getStatusRows<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<'uint32'>,
  length: number
): GraphDataView<'uint32'> {
  return view.length === length
    ? view
    : graph.createDataView(view.buffer, {
        format: view.format,
        length,
        byteOffset: view.byteOffset,
        byteStride: view.byteStride,
        rowByteLength: view.rowByteLength
      });
}
