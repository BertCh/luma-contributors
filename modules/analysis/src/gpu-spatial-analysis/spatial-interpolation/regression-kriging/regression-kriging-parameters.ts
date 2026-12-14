// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {
  VariogramModelType,
  VariogramModelWeighting
} from '../../../dataframe-analysis/pair-statistics/variogram-model';

/** Codes for the residual-model stage and `output.status.code`. */
export const GPU_REGRESSION_KRIGING_STATUS = {
  /** The covariance is usable or the recipe accepted the zero residual process. */
  success: 0,
  /** The OLS solve failed. */
  trendFailure: 1,
  /** The empirical variogram reported incomplete accumulation. */
  variogramOverflow: 2,
  /** The fitted covariance is missing, nonfinite or lacks a normal positive float32 total sill. */
  invalidResidualModel: 3
} as const;

/** Caller-owned point predictions and diagnostics. */
export type GPURegressionKrigingOutput = {
  /** OLS trend plus the residual prediction, or NaN for an invalid query. */
  values: GraphDataView<'float32'>;
  /** Residual point kriging variance conditional on the fitted trend and model, or NaN. */
  variance: GraphDataView<'float32'>;
  /** One uint32 per query: 1 when prediction and variance are both usable, otherwise 0. */
  validity: GraphDataView<'uint32'>;
  /** Optional raw variogram fit row: [nugget, partial sill, effective range, weighted residual]. */
  fittedVariogram?: GraphDataView<'float32x4'>;
  /** Optional one-row uint32 residual-model code. See {@link GPU_REGRESSION_KRIGING_STATUS}. */
  status?: {code: GraphDataView<'uint32'>};
};

/** Layout and resident ports for the regression kriging recipe. */
export type GPURegressionKrigingRecipeProps = {
  /** Prefix for stages and graph scratch. Default 'regression-kriging'. */
  id?: string;
  /** One planar position per training row. A shared distance-compatible planar frame is required. */
  positions: GraphDataView<'float32x2'>;
  /** One point support per query, in the same planar frame as positions. */
  queries: GraphDataView<'float32x2'>;
  spatialContext?: GPUSpatialContext;
  /** Packed row-major training predictors, without an intercept column. */
  predictors: GraphDataView<'float32'>;
  /** Packed row-major query predictors, in the same column order. */
  queryPredictors: GraphDataView<'float32'>;
  /** One response per training row. */
  observations: GraphDataView<'float32'>;
  /** Optional training row mask. Zero excludes the row from all stages. */
  mask?: GraphDataView<'uint32'>;
  /** 1–15 predictor columns. OLS adds an intercept. */
  predictorCount: number;
  /**
   * Covariance fitting settings from `getGPUVariogramParameterValues`. Bounds and cutoff select calibration
   * pairs. They do not limit the conditioning samples available to query neighborhoods.
   */
  covariance: GraphDataView<'float32'>;
  /** Compile-time capacity of the empirical variogram grid, in columns and rows. */
  gridSize: readonly [number, number];
  /** 1–512 equal-width omnidirectional lag bins. */
  lagCount: number;
  /** A single prespecified variogram family. Defaults to 'spherical'. */
  model?: VariogramModelType;
  /** Defaults to 'pairs'. Applies to fitting, with Matheron empirical bins in every mode. */
  weighting?: VariogramModelWeighting;
  /** Number of candidate effective ranges, 3–1024. Defaults to 200. */
  rangeSteps?: number;
  /** Refinement budget per variogram fitting round, 0–64. Defaults to 32. */
  maximumIterations?: number;
  /** Retain at most this many nearest usable samples per query, 1–32. Defaults to 16. */
  neighborCount?: number;
  /** Independently bindable outputs disjoint from all input buffers. Extra capacity stays untouched. */
  output: GPURegressionKrigingOutput;
};
