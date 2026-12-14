// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {addPreparedRecipe} from '../../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUVariogram} from '../../../dataframe-analysis/pair-statistics/gpu-variogram';
import {GPUVariogramModelFit} from '../../../dataframe-analysis/pair-statistics/gpu-variogram-model-fit';
import {GPU_VARIOGRAM_PARAMETER_LENGTH} from '../../../dataframe-analysis/pair-statistics/variogram-parameters';
import {GPUOrdinaryLeastSquares} from '../../spatial-regression/gpu-ordinary-least-squares';
import {GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH} from '../../spatial-regression/ordinary-least-squares-parameters';
import {SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT} from '../../spatial-regression/spatial-regression-solve';
import {GPULocalKriging} from '../gpu-local-kriging';
import {validateInterpolationOutputPasses} from '../interpolation-view-validation';
import {
  getPredictionCovarianceModelCode,
  GPU_LOCAL_KRIGING_PARAMETER_LENGTH
} from '../prediction-covariance';
import {createRegressionKrigingAffineTrendNodes} from './regression-kriging-affine-trend';
import {
  createRegressionKrigingDesignNode,
  createRegressionKrigingModelNode,
  createRegressionKrigingObservationsNode,
  createRegressionKrigingPredictionNode,
  createRegressionKrigingTrendEvidenceNode
} from './regression-kriging-kernels';
import {createRegressionKrigingExactResponseNodes} from './regression-kriging-exact-response';
import type {
  GPURegressionKrigingOutput,
  GPURegressionKrigingRecipeProps
} from './regression-kriging-parameters';

/** The OLS training count is published as float32 and the empirical grid also uses 24-bit rows. */
const MAXIMUM_COMBINED_ROW_COUNT = 2 ** 24 - 1;

/** Regression kriging outputs, resident intermediate views and stage diagnostics. */
export type GPURegressionKrigingRecipeResult = GPURecipeResult<
  Required<GPURegressionKrigingOutput>,
  {
    coefficients: GraphDataView<'float32'>;
    sampleResiduals: GraphDataView<'float32'>;
    queryTrend: GraphDataView<'float32'>;
    kriging: GraphDataView<'float32x4'>;
    krigingCode: GraphDataView<'uint32'>;
  }
>;

/**
 * Fit OLS with an intercept, fit one variogram family to the sample residuals, then add
 * zero-mean local simple kriging of those residuals to each query's OLS prediction.
 *
 * The residual variance is conditional on the trend and fitted covariance. It excludes
 * uncertainty in the estimated coefficients and variogram parameters. It is a point-support
 * variance in squared response units. Exactly zero residuals use a zero residual process.
 * If the spatial fit is unusable and the empirical bins did not overflow, a single-predictor
 * recipe may also use that process when the original training rows are exactly collinear in
 * (predictor, response) space. This certifies roundoff in the stored nonzero OLS residuals and
 * sets residual-model status.approximation to 1 when the fallback is used. The certificate
 * handles zero and normal float32 inputs within the exact orientation predicate's exponent span.
 * Other unusable fits produce NaN outputs.
 *
 * The stage status preserves the raw OLS code, empirical overflow, raw fit code, and the
 * residual-model handoff code. Fit code 3 (search boundary or budget) can supply a usable finite
 * model and is visible to callers. Per-query failures, including singular local systems or
 * nonfinite coordinates/predictors, write NaN and validity 0. At a usable query that matches a
 * noiseless sample's coordinates and every predictor, the original response is copied and
 * variance is zero. Recovery requires a unique eligible sample at the site, or a one-neighbor
 * solve where the lowest original row wins a coincident tie. In the zero residual case no kriging
 * solve is needed.
 *
 * Layouts, counts and options are compile-time. Only the contents of the input views,
 * including the empirical variogram parameters, change on replay. The recipe has no readback.
 */
export function addRegressionKrigingRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURegressionKrigingRecipeProps
): GPURegressionKrigingRecipeResult {
  return addPreparedRecipe(graph, props, declareRegressionKrigingRecipe);
}

function declareRegressionKrigingRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURegressionKrigingRecipeProps
): GPURegressionKrigingRecipeResult {
  const id = props.id ?? 'regression-kriging';
  const {
    positions,
    queries,
    predictors,
    queryPredictors,
    observations: response,
    mask,
    covariance
  } = props;
  const {predictorCount, spatialContext, lagCount, neighborCount} = props;
  validateRequirement(
    id,
    Boolean(props.output),
    'output must supply values, variance and validity'
  );
  const destinations = captureConstructionFields(props.output, [
    'values',
    'variance',
    'validity',
    'fittedVariogram',
    'status'
  ]);
  const destinationStatus = destinations.status
    ? captureWritableStatusFields(id, destinations.status, ['code'])
    : undefined;
  for (const [name, view, format] of [
    ['positions', positions, 'float32x2'],
    ['queries', queries, 'float32x2'],
    ['predictors', predictors, 'float32'],
    ['queryPredictors', queryPredictors, 'float32'],
    ['observations', response, 'float32'],
    ['covariance', covariance, 'float32'],
    ['output.values', destinations.values, 'float32'],
    ['output.variance', destinations.variance, 'float32'],
    ['output.validity', destinations.validity, 'uint32']
  ] as const) {
    validateSinglePackedView(view, [format], `${id} ${name}`);
  }
  const sampleCount = positions.length;
  const queryCount = queries.length;
  const combinedCount = sampleCount + queryCount;
  validateCapacity(
    id,
    'predictorCount',
    predictorCount,
    1,
    SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT - 1
  );
  validateCapacity(
    id,
    'positions.length',
    sampleCount,
    predictorCount + 2,
    MAXIMUM_COMBINED_ROW_COUNT - 1
  );
  validateCapacity(id, 'queries.length', queryCount, 1, MAXIMUM_COMBINED_ROW_COUNT - sampleCount);
  validateCapacity(id, 'lagCount', lagCount, 1, 512);
  validateRequirement(
    id,
    Array.isArray(props.gridSize) && props.gridSize.length === 2,
    'gridSize must supply exactly two dimensions'
  );
  validateViewLength(id, 'predictors', predictors, sampleCount * predictorCount);
  validateViewLength(id, 'queryPredictors', queryPredictors, queryCount * predictorCount);
  validateViewLength(id, 'observations', response, sampleCount);
  validateCapacity(id, 'covariance.length', covariance.length, GPU_VARIOGRAM_PARAMETER_LENGTH);
  if (mask !== undefined) {
    validateSinglePackedView(mask, ['uint32'], `${id} mask`);
    validateViewLength(id, 'mask', mask, sampleCount);
  }
  for (const [name, view] of [
    ['output.values', destinations.values],
    ['output.variance', destinations.variance],
    ['output.validity', destinations.validity]
  ] as const) {
    validateCapacity(id, `${name}.length`, view.length, queryCount);
  }
  if (destinations.fittedVariogram !== undefined) {
    validateSinglePackedView(
      destinations.fittedVariogram,
      ['float32x4'],
      `${id} output.fittedVariogram`
    );
    validateCapacity(id, 'output.fittedVariogram.length', destinations.fittedVariogram.length, 1);
  }
  if (destinationStatus !== undefined) {
    validateRequirement(id, Boolean(destinationStatus.code), 'output.status must supply code');
    validateSinglePackedView(destinationStatus.code, ['uint32'], `${id} output.status.code`);
    validateViewLength(id, 'output.status.code', destinationStatus.code, 1);
  }
  const inputs = {
    positions,
    queries,
    predictors,
    queryPredictors,
    observations: response,
    mask,
    covariance
  };
  const writes = {
    'output.values': destinations.values,
    'output.variance': destinations.variance,
    'output.validity': destinations.validity,
    'output.fittedVariogram': destinations.fittedVariogram,
    'output.status.code': destinationStatus?.code
  };
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(inputs), ...Object.values(writes)]);
  validateGraphOutputsDisjointFromInputs(id, writes, inputs);
  validateInterpolationOutputPasses(id, writes, [
    {
      read: {'output.fittedVariogram': writes['output.fittedVariogram']},
      write: {'output.status.code': writes['output.status.code']}
    },
    {
      read: {'output.status.code': writes['output.status.code']},
      write: {
        'output.values': writes['output.values'],
        'output.variance': writes['output.variance'],
        'output.validity': writes['output.validity']
      }
    }
  ]);
  validateGraphChunkBindingRanges(graph, id, {...inputs, ...writes});
  for (const [name, wordCount] of [
    ['combined predictors', combinedCount * predictorCount],
    ['residual observations', sampleCount * 4],
    ['kriging results', queryCount * 4]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      wordCount * 4,
      'reduce the row counts'
    );
  }

  const scratch = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-internal-${name}`, format, length);
  const builder = new RecipeBuilder(graph);
  const design = {
    predictors: scratch('design', 'float32', combinedCount * predictorCount),
    response: scratch('response', 'float32', combinedCount),
    mask: scratch('mask', 'uint32', combinedCount)
  };
  builder.addGlue('trend-design', [
    createRegressionKrigingDesignNode(
      graph,
      `${id}-pack-samples`,
      predictorCount,
      0,
      positions,
      predictors,
      design,
      {response, mask}
    ),
    createRegressionKrigingDesignNode(
      graph,
      `${id}-pack-queries`,
      predictorCount,
      sampleCount,
      queries,
      queryPredictors,
      design
    )
  ]);
  const trend = {
    coefficients: scratch('coefficients', 'float32', predictorCount + 1),
    standardErrors: scratch('standard-errors', 'float32', predictorCount + 1),
    tStatistics: scratch('t-statistics', 'float32', predictorCount + 1),
    summary: scratch('trend-summary', 'float32', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH),
    status: {code: scratch('trend-code', 'uint32', 1)},
    residuals: scratch('residuals', 'float32', combinedCount),
    predictions: scratch('trend-predictions', 'float32', combinedCount)
  };
  builder.add(
    new GPUOrdinaryLeastSquares({
      id: `${id}-trend`,
      ...design,
      predictorCount,
      output: trend
    })
  );
  const sampleResiduals = graph.createDataView(trend.residuals.buffer, {
    format: 'float32',
    length: sampleCount
  });
  const queryTrend = graph.createDataView(trend.predictions.buffer, {
    format: 'float32',
    length: queryCount,
    byteOffset: sampleCount * 4
  });
  const observations = scratch('residual-observations', 'float32x4', sampleCount);
  const zeroFlags = scratch('zero-residual-flags', 'uint32', sampleCount);
  const zeroCount = scratch('zero-residual-count', 'uint32', 1);
  builder.addGlue(
    'residual-observations',
    createRegressionKrigingObservationsNode(graph, `${id}-pack-residuals`, {
      residuals: sampleResiduals,
      observations,
      zeroFlags
    })
  );
  builder.add(
    new GPUReduction({
      id: `${id}-count-zero-residuals`,
      input: zeroFlags,
      output: zeroCount,
      operation: 'sum'
    })
  );
  const affineCount = predictorCount === 1 ? scratch('affine-row-count', 'uint32', 1) : undefined;
  if (affineCount) {
    builder.addGlue(
      'affine-trend-certificate',
      createRegressionKrigingAffineTrendNodes(graph, `${id}-internal-affine`, {
        predictors,
        response,
        residuals: sampleResiduals,
        certifiedCount: affineCount
      })
    );
  }
  const trendEvidence = scratch('trend-evidence', 'uint32x2', 1);
  builder.addGlue(
    'trend-evidence',
    createRegressionKrigingTrendEvidenceNode(graph, `${id}-trend-evidence`, {
      trendCode: trend.status.code,
      trendSummary: trend.summary,
      zeroCount,
      affineCount,
      trendEvidence
    })
  );
  const empirical = {
    semivariances: scratch('semivariances', 'float32', lagCount),
    pairCounts: scratch('pair-counts', 'uint32', lagCount),
    meanDistances: scratch('mean-distances', 'float32', lagCount),
    status: {overflow: scratch('empirical-overflow', 'uint32', 1)}
  };
  builder.add(
    new GPUVariogram({
      id: `${id}-empirical-variogram`,
      spatialContext,
      positions,
      values: sampleResiduals,
      parameters: covariance,
      gridSize: props.gridSize,
      lagCount,
      output: empirical
    })
  );
  const fittedVariogram =
    destinations.fittedVariogram ?? scratch('fitted-variogram', 'float32x4', 1);
  const fitCode = scratch('variogram-fit-code', 'uint32', 1);
  const model = props.model ?? 'spherical';
  builder.add(
    new GPUVariogramModelFit({
      id: `${id}-variogram-model-fit`,
      distances: empirical.meanDistances,
      semivariances: empirical.semivariances,
      pairCounts: empirical.pairCounts,
      models: [model],
      weighting: props.weighting ?? 'pairs',
      rangeSteps: props.rangeSteps,
      maximumIterations: props.maximumIterations,
      output: {
        parameters: fittedVariogram,
        diagnostics: scratch('variogram-fit-diagnostics', 'float32x4', 1),
        status: fitCode
      }
    })
  );
  const residualModelCode = destinationStatus?.code ?? scratch('residual-model-code', 'uint32', 1);
  const approximation = scratch('residual-model-approximation', 'uint32', 1);
  const localParameters = scratch(
    'local-kriging-parameters',
    'float32',
    GPU_LOCAL_KRIGING_PARAMETER_LENGTH
  );
  builder.addGlue(
    'residual-model',
    createRegressionKrigingModelNode(
      graph,
      `${id}-adapt-model`,
      getPredictionCovarianceModelCode({model, sill: 1, range: 1}),
      {
        trendEvidence,
        empiricalOverflow: empirical.status.overflow,
        fitCode,
        fittedVariogram,
        localParameters,
        residualModelCode,
        approximation
      }
    )
  );
  const kriging = scratch('residual-kriging', 'float32x4', queryCount);
  const krigingCode = scratch('residual-kriging-code', 'uint32', queryCount);
  const residualKriging = builder.add(
    new GPULocalKriging({
      id: `${id}-residual-kriging`,
      spatialContext,
      positions,
      observations,
      supports: queries,
      mode: 'simple',
      parameters: localParameters,
      neighborCount,
      output: {values: kriging, status: krigingCode}
    })
  );
  const pairedTrend = scratch('paired-trend', 'float32x2', queryCount);
  builder.addGlue(
    'exact-sample-response',
    createRegressionKrigingExactResponseNodes(
      graph,
      `${id}-internal-sample-sites`,
      predictorCount,
      residualKriging.neighborCount,
      {
        positions,
        queries,
        predictors,
        queryPredictors,
        response,
        residuals: sampleResiduals,
        trend: queryTrend,
        output: pairedTrend
      }
    )
  );
  const outputs = {
    values: destinations.values,
    variance: destinations.variance,
    validity: destinations.validity,
    fittedVariogram,
    status: {code: residualModelCode}
  };
  builder.addGlue(
    'prediction',
    createRegressionKrigingPredictionNode(
      graph,
      `${id}-publish`,
      {trend: pairedTrend, kriging, krigingCode, localParameters, residualModelCode},
      outputs
    )
  );
  return {
    contributors: builder.contributors,
    outputs,
    intermediates: {
      coefficients: trend.coefficients,
      sampleResiduals,
      queryTrend,
      kriging,
      krigingCode
    },
    status: {
      stages: [
        {stage: 'ordinary-least-squares', status: {}, code: trend.status.code},
        {stage: 'empirical-variogram', status: empirical.status},
        {stage: 'variogram-model-fit', status: {}, code: fitCode},
        {stage: 'residual-model', status: {approximation}, code: residualModelCode}
      ]
    }
  };
}
