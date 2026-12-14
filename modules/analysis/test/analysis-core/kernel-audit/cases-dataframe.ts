// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUGeographicallyWeightedRegressionParameterLength,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE,
  GPULocalRegressionPrediction,
  GPUSpatialLaggedRegression,
  GPUGlobalPoissonGLM,
  GPU_GLOBAL_POISSON_GLM_MAXIMUM_ITERATIONS,
  GPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT,
  GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT,
  GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT,
  type GPUGlobalPoissonGLMProps,
  GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT,
  GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT,
  GPUSegregationChange,
  getGPUSegregationChangeValueCount,
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood,
  GPUDynamicSpatialPanelRegression,
  DYNAMIC_PANEL_MAXIMUM_EDGE_CAPACITY,
  DYNAMIC_PANEL_MAXIMUM_INSTRUMENT_COUNT,
  DYNAMIC_PANEL_MAXIMUM_PERIOD_COUNT,
  DYNAMIC_PANEL_MAXIMUM_PREDICTOR_COUNT,
  DYNAMIC_PANEL_MAXIMUM_ROW_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT,
  GPU_STATION_STACK_LAG_PARAMETER_LENGTH,
  GPUStationStackLagDifference,
  GPUStationStackToRows,
  getGPUClassBreaksParameterLength,
  getGPUColumnQuantilesParameterLength,
  getGPUColumnProfileParameterLength,
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths,
  GPUAreaAdjustedAccuracy,
  GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT,
  GPUAsOfJoin,
  GPUBivariateClassification,
  GPUCalendarBuckets,
  GPUClassBreaks,
  GPUClassificationAgreement,
  GPUColorScale,
  GPUColumnCorrelation,
  GPUColumnPCA,
  GPUColumnProfile,
  GPUColumnQuantiles,
  GPUCompositeScore,
  GPUEmbeddingMixture,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT,
  type GPUEmbeddingMixtureProps,
  GPUEnsembleFold,
  GPUEnsembleReliability,
  GPUForestTraining,
  GPUGroupStatistics,
  GPUInequality,
  GPUIntervalOverlapJoin,
  GPUKeyLookup,
  GPUMinimumCountSuppression,
  GPUPartitionWindows,
  GPUPermutationImportance,
  GPUParetoRanking,
  GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT,
  GPUPointPatternIndices,
  GPUProgressiveAggregation,
  GPURipley,
  GPURipleyDistanceFunctions,
  GPURipleyEnvelope,
  GPUScalarScale,
  GPUSensitivityIndices,
  GPUSpatialCorrelogram,
  GPUSpatialInteractionGLM,
  GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_COVARIATE_COUNT,
  GPU_SPATIAL_INTERACTION_GLM_PARAMETER_COUNT,
  GPUStreamingWindowAggregation,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT,
  GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT,
  GPUTemporalReduction,
  GPUTimeWindowFilter,
  GPUVariogram,
  GPU_BIVARIATE_CLASSIFICATION_PARAMETER_LENGTH,
  GPU_CALENDAR_BUCKETS_MATRIX_LENGTH,
  GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH,
  GPU_CLARK_EVANS_LENGTH,
  GPU_CLASS_BREAKS_METHODS,
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT,
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT,
  GPU_COLOR_SCALE_PARAMETER_LENGTH,
  getGPUColumnProfileMaximumCategoryTotal,
  GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT,
  GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT,
  GPU_COLUMN_QUANTILES_MAXIMUM_QUANTILE_COUNT,
  GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE,
  GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT,
  GPU_COMPOSITE_SCORE_PARAMETER_LENGTH,
  GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH,
  GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH,
  getGPUInequalityMaximumLorenzKnotTotal,
  getGPUInequalityMaximumZoneCount,
  GPU_INEQUALITY_PARAMETER_LENGTH,
  GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH,
  GPU_QUADRAT_MAXIMUM_COUNT,
  GPU_QUADRAT_STATISTICS_LENGTH,
  GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH,
  GPU_RIPLEY_ENVELOPE_MAXIMUM_SIMULATION_COUNT,
  GPU_RIPLEY_ENVELOPE_STATISTICS_LENGTH,
  GPU_RIPLEY_PARAMETER_LENGTH,
  GPU_SCALAR_SCALE_PARAMETER_LENGTH,
  GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH,
  GPU_SPATIAL_CORRELOGRAM_STATISTICS_LENGTH,
  GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH,
  MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT,
  MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT,
  MAXIMUM_COLUMN_PCA_ITERATIONS,
  GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH,
  GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH,
  GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH,
  createLinearPermutationImportancePredictor,
  getGPUGroupStatisticsMaximumGroupCount,
  getGPUPairStatisticsMaximumRowCount,
  GPU_VARIOGRAM_PARAMETER_LENGTH,
  GPU_VARIOGRAM_STATISTICS_LENGTH,
  type GPUClassBreaksMethod,
  type GPUGroupStatistic
} from '@luma-contributors/analysis/dataframe-analysis';
import {addStationStackRecipe} from '@luma-contributors/analysis/raster-analysis';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY,
  INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT
} from '../../../src/dataframe-analysis/interval-overlap/interval-overlap-parameters';
import {createEnsembleReliabilityOutputViews} from '../../dataframe/ensemble-reliability/ensemble-reliability-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function createEmbeddingMixtureAuditProps(
  view: KernelAuditContext['view'],
  rowCount: number,
  dimensions: number,
  componentCount: number
): GPUEmbeddingMixtureProps {
  const coefficientCount = dimensions * componentCount;
  return {
    rowCount,
    dimensions,
    componentCount,
    maximumIterations: GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS,
    vectors: view('float32', rowCount * dimensions),
    mask: view('uint32', rowCount),
    initialWeights: view('float32', componentCount),
    initialMeans: view('float32', coefficientCount),
    initialVariance: view('float32', coefficientCount),
    parameters: view('float32', 2),
    output: {
      labels: view('uint32', rowCount),
      responsibilities: view('float32', rowCount * componentCount),
      weights: view('float32', componentCount),
      means: view('float32', coefficientCount),
      variance: view('float32', coefficientCount),
      logLikelihood: view('float32', 1),
      validity: view('uint32', 1),
      status: {
        invalidCount: view('uint32', 1),
        emptyComponentCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

export function createGlobalPoissonGLMAuditProps(
  {view}: Pick<KernelAuditContext, 'view'>,
  rowCount = GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT
): GPUGlobalPoissonGLMProps {
  const predictorCount = GPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT;
  const status = () => view('uint32', 1);
  return {
    response: view('float32', rowCount),
    predictors: view('float32', rowCount * predictorCount),
    predictorCount,
    offset: view('float32', rowCount),
    mask: view('uint32', rowCount),
    parameters: view('float32', GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT),
    maximumIterations: GPU_GLOBAL_POISSON_GLM_MAXIMUM_ITERATIONS,
    output: {
      fittedMeans: view('float32', rowCount),
      coefficients: view('float32', predictorCount + 1),
      validity: status(),
      status: {
        validCount: status(),
        invalidCount: status(),
        iterationCount: status(),
        converged: status(),
        iterationLimitReached: status(),
        code: status()
      }
    }
  };
}

const ROWS = 300;
/** Point count the pair cases build with, set by {@link withPairRowCount} around each build. */
let pairMaximumRows = 0;

/**
 * Wraps pair-statistics cases so they build with `offset` rows above
 * {@link getGPUPairStatisticsMaximumRowCount} of the context device.
 */
function withPairRowCount(
  cases: readonly KernelAuditCase[],
  offset: number,
  suffix: string = ''
): KernelAuditCase[] {
  return cases.map(
    (auditCase): KernelAuditCase => ({
      exportName: auditCase.exportName,
      name: `${auditCase.name}${suffix}`,
      build: context => {
        pairMaximumRows = getGPUPairStatisticsMaximumRowCount(context.device) + offset;
        try {
          auditCase.build(context);
        } finally {
          pairMaximumRows = 0;
        }
      }
    })
  );
}
/** Largest neighbor-search lattice with `columns * rows < 2^24`. */
const MAXIMUM_GRID: [number, number] = [4095, 4095];
/** Largest row count of the column-classification and profile contributors. */
const COLUMN_MAXIMUM_ROWS = 2 ** 24;

type View = KernelAuditContext['view'];

function createColumnCorrelationCase(
  name: string,
  rowCount: number,
  columnCount: number
): KernelAuditCase {
  return {
    exportName: 'GPUColumnCorrelation',
    name,
    build: ({graph, view, construct}) => {
      const cellCount = rowCount * columnCount;
      const square = columnCount ** 2;
      graph.add(
        construct(GPUColumnCorrelation, {
          columnCount,
          values: view('float32', cellCount),
          mask: view('uint32', cellCount),
          output: {
            correlation: view('float32', square),
            pairCounts: view('uint32', square),
            validity: view('uint32', square)
          }
        })
      );
    }
  };
}

function createColumnPCACase(
  name: string,
  rowCount: number,
  columnCount: number,
  componentCount: number,
  maximumIterations: number
): KernelAuditCase {
  return {
    exportName: 'GPUColumnPCA',
    name,
    build: ({graph, view, construct}) => {
      const cellCount = rowCount * columnCount;
      const status = () => view('uint32', 1);
      graph.add(
        construct(GPUColumnPCA, {
          columnCount,
          componentCount,
          maximumIterations,
          values: view('float32', cellCount),
          mask: view('uint32', cellCount),
          output: {
            covariance: view('float32', columnCount ** 2),
            mean: view('float32', columnCount),
            eigenvalues: view('float32', componentCount),
            loadings: view('float32', componentCount * columnCount),
            explainedVarianceRatio: view('float32', componentCount),
            scores: view('float32', rowCount * componentCount),
            validity: view('uint32', rowCount),
            sourceRows: view('uint32', rowCount),
            validCount: status(),
            status: {
              validity: status(),
              complete: status(),
              converged: status(),
              iterationLimitReached: status(),
              iterationCount: status()
            }
          }
        })
      );
    }
  };
}

const COLUMN_COMPONENT_CASES: KernelAuditCase[] = [
  createColumnCorrelationCase(
    'maximum rows and columns with a cell mask',
    MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT
  ),
  createColumnCorrelationCase(
    'columns above the maximum',
    1,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT + 1
  ),
  createColumnCorrelationCase('rows above the maximum', MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT + 1, 1),
  createColumnPCACase(
    'maximum rows, columns, components and sweeps with a cell mask',
    MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT,
    MAXIMUM_COLUMN_PCA_ITERATIONS
  ),
  createColumnPCACase(
    'columns above the maximum',
    1,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT + 1,
    1,
    0
  ),
  createColumnPCACase('rows above the maximum', MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT + 1, 1, 1, 0),
  createColumnPCACase(
    'components above the maximum',
    1,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT,
    MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT + 1,
    0
  ),
  createColumnPCACase('sweeps above the maximum', 1, 1, 1, MAXIMUM_COLUMN_PCA_ITERATIONS + 1)
];

/** Caller-owned compact output of `capacity` ids with every status scalar. */
function compactOutput(view: View, capacity: number) {
  return {
    ids: view('uint32', capacity),
    status: {
      count: view('uint32', 1),
      overflow: view('uint32', 1),
      requiredCount: view('uint32', 1)
    }
  };
}

const CLASS_BREAKS_CASES: KernelAuditCase[] = [
  ...GPU_CLASS_BREAKS_METHODS.map(
    (method: GPUClassBreaksMethod): KernelAuditCase => ({
      exportName: 'GPUClassBreaks',
      name: `method ${method}, 64 classes, 2048 bins`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUClassBreaks, {
            values: view('float32', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', getGPUClassBreaksParameterLength(64)),
            maximumClassCount: 64,
            methods: [method],
            naturalBreaksBinCount: 2048,
            output: {
              breaks: view('float32', 65),
              classCount: view('uint32', 1),
              classCounts: view('uint32', 64)
            }
          })
        )
    })
  ),
  ...(['uint32', 'sint32'] as const).map(
    (format): KernelAuditCase => ({
      exportName: 'GPUClassBreaks',
      name: `every method, ${format} values`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUClassBreaks, {
            values: view(format, ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', getGPUClassBreaksParameterLength(64)),
            maximumClassCount: 64,
            naturalBreaksBinCount: 2048,
            output: {
              breaks: view('float32', 65),
              classCount: view('uint32', 1),
              classCounts: view('uint32', 64)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUClassBreaks',
    name: 'every method at maximum rows (2^24), 64 classes',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUClassBreaks, {
          values: view('float32', COLUMN_MAXIMUM_ROWS),
          mask: view('uint32', COLUMN_MAXIMUM_ROWS),
          parameters: view('float32', getGPUClassBreaksParameterLength(64)),
          maximumClassCount: 64,
          naturalBreaksBinCount: 2048,
          output: {
            breaks: view('float32', 65),
            classCount: view('uint32', 1),
            classCounts: view('uint32', 64)
          }
        })
      )
  },
  {
    exportName: 'GPUClassBreaks',
    name: 'one row above the maximum (2^24 + 1), float32 counts',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUClassBreaks, {
          values: view('float32', COLUMN_MAXIMUM_ROWS + 1),
          parameters: view('float32', getGPUClassBreaksParameterLength(6)),
          maximumClassCount: 6,
          output: {breaks: view('float32', 7), classCount: view('uint32', 1)}
        })
      )
  },
  {
    exportName: 'GPUClassBreaks',
    name: 'every method, 6 classes, default bins, no optional views',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUClassBreaks, {
          values: view('float32', ROWS),
          parameters: view('float32', getGPUClassBreaksParameterLength(6)),
          maximumClassCount: 6,
          output: {breaks: view('float32', 7), classCount: view('uint32', 1)}
        })
      )
  },
  ...(
    [
      {classes: 1, bins: 2},
      {classes: 2, bins: 2},
      // Approximate natural breaks need at least as many bins as classes (DPC-120).
      {classes: 64, bins: 64}
    ] as const
  ).map(
    ({classes, bins}): KernelAuditCase => ({
      exportName: 'GPUClassBreaks',
      name: `natural-breaks only, ${classes} classes, ${bins} bins, masked`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUClassBreaks, {
            values: view('float32', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', getGPUClassBreaksParameterLength(classes)),
            maximumClassCount: classes,
            methods: ['natural-breaks'],
            naturalBreaksBinCount: bins,
            output: {breaks: view('float32', classes + 1), classCount: view('uint32', 1)}
          })
        )
    })
  )
];

const SCALAR_SCALE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUScalarScale',
    name: 'float32 values with source and output validity',
    build: ({graph, view}) =>
      graph.add(
        new GPUScalarScale({
          values: view('float32', ROWS),
          mask: view('uint32', ROWS),
          domain: view('float32', 2),
          range: view('float32', 2),
          parameters: view('float32', GPU_SCALAR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: 2,
          output: {values: view('float32', ROWS), validity: view('uint32', ROWS)}
        })
      )
  },
  {
    exportName: 'GPUScalarScale',
    name: 'uint32 point codes, values only',
    build: ({graph, view}) =>
      graph.add(
        new GPUScalarScale({
          values: view('uint32', ROWS),
          domain: view('float32', 256),
          range: view('float32', 2),
          parameters: view('float32', GPU_SCALAR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: 256,
          output: {values: view('float32', ROWS)}
        })
      )
  }
];

const COLOR_SCALE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUColorScale',
    name: 'float32 every output, classCount view',
    build: ({graph, view}) =>
      graph.add(
        new GPUColorScale({
          values: view('float32', ROWS),
          mask: view('uint32', ROWS),
          domain: view('float32', 65),
          classCount: view('uint32', 1),
          palette: view('uint32', 64),
          parameters: view('float32', GPU_COLOR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: 65,
          maximumPaletteCount: 64,
          output: {
            colors: view('uint32', ROWS),
            classIndices: view('uint32', ROWS),
            classCounts: view('uint32', 64)
          }
        })
      )
  },
  {
    exportName: 'GPUColorScale',
    name: 'float32 colors only, domainCount parameter',
    build: ({graph, view}) =>
      graph.add(
        new GPUColorScale({
          values: view('float32', ROWS),
          domain: view('float32', 8),
          palette: view('uint32', 8),
          parameters: view('float32', GPU_COLOR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: 8,
          maximumPaletteCount: 8,
          output: {colors: view('uint32', ROWS)}
        })
      )
  },
  ...(['ordinal', 'numeric'] as const).map(
    (integerValues): KernelAuditCase => ({
      exportName: 'GPUColorScale',
      name: `uint32 ${integerValues} every output`,
      build: ({graph, view}) =>
        graph.add(
          new GPUColorScale({
            values: view('uint32', ROWS),
            integerValues,
            mask: view('uint32', ROWS),
            domain: view('float32', 65),
            classCount: view('uint32', 1),
            palette: view('uint32', 64),
            parameters: view('float32', GPU_COLOR_SCALE_PARAMETER_LENGTH),
            maximumDomainCount: 65,
            maximumPaletteCount: 64,
            output: {
              colors: view('uint32', ROWS),
              classIndices: view('uint32', ROWS),
              classCounts: view('uint32', 64)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUColorScale',
    name: 'sint32 every output',
    build: ({graph, view}) =>
      graph.add(
        new GPUColorScale({
          values: view('sint32', ROWS),
          mask: view('uint32', ROWS),
          domain: view('float32', 65),
          classCount: view('uint32', 1),
          palette: view('uint32', 64),
          parameters: view('float32', GPU_COLOR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: 65,
          maximumPaletteCount: 64,
          output: {
            colors: view('uint32', ROWS),
            classIndices: view('uint32', ROWS),
            classCounts: view('uint32', 64)
          }
        })
      )
  },
  {
    exportName: 'GPUColorScale',
    name: 'rows, domain and palette at the binding limit',
    build: ({graph, view, maximumRows}) => {
      const rows = maximumRows(4);
      graph.add(
        new GPUColorScale({
          values: view('float32', rows),
          mask: view('uint32', rows),
          domain: view('float32', rows),
          classCount: view('uint32', 1),
          palette: view('uint32', rows),
          parameters: view('float32', GPU_COLOR_SCALE_PARAMETER_LENGTH),
          maximumDomainCount: rows,
          maximumPaletteCount: rows,
          output: {
            colors: view('uint32', rows),
            classIndices: view('uint32', rows),
            classCounts: view('uint32', rows)
          }
        })
      );
    }
  }
];

const DATAFRAME_COLUMN_CASES: KernelAuditCase[] = [
  ...[1, 12, 64].map(
    (quantileCount): KernelAuditCase => ({
      exportName: 'GPUColumnQuantiles',
      name: `every output, ${quantileCount} quantiles`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUColumnQuantiles, {
            values: view('float32', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', getGPUColumnQuantilesParameterLength(quantileCount)),
            quantileCount,
            output: {
              quantiles: view('float32', quantileCount),
              validCount: view('uint32', 1),
              outputMask: view('uint32', ROWS),
              filterBounds: view('float32', 2)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUColumnQuantiles',
    name: 'maximum rows (2^24), maximum quantiles',
    build: ({graph, view, construct}) => {
      const quantileCount = GPU_COLUMN_QUANTILES_MAXIMUM_QUANTILE_COUNT;
      graph.add(
        construct(GPUColumnQuantiles, {
          values: view('float32', COLUMN_MAXIMUM_ROWS),
          mask: view('uint32', COLUMN_MAXIMUM_ROWS),
          parameters: view('float32', getGPUColumnQuantilesParameterLength(quantileCount)),
          quantileCount,
          output: {
            quantiles: view('float32', quantileCount),
            validCount: view('uint32', 1),
            outputMask: view('uint32', COLUMN_MAXIMUM_ROWS),
            filterBounds: view('float32', 2)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUColumnQuantiles',
    name: 'one row above the maximum (2^24 + 1), float32 counts',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUColumnQuantiles, {
          values: view('float32', COLUMN_MAXIMUM_ROWS + 1),
          parameters: view('float32', getGPUColumnQuantilesParameterLength(3)),
          quantileCount: 3,
          output: {quantiles: view('float32', 3), validCount: view('uint32', 1)}
        })
      )
  },
  {
    exportName: 'GPUColumnQuantiles',
    name: 'required outputs only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUColumnQuantiles, {
          values: view('float32', ROWS),
          parameters: view('float32', getGPUColumnQuantilesParameterLength(3)),
          quantileCount: 3,
          output: {quantiles: view('float32', 3), validCount: view('uint32', 1)}
        })
      )
  },
  {
    exportName: 'GPUBivariateClassification',
    name: 'every option, 16 classes per axis',
    build: ({graph, view}) =>
      graph.add(
        new GPUBivariateClassification({
          valuesX: view('float32', ROWS),
          valuesY: view('float32', ROWS),
          mask: view('uint32', ROWS),
          breaksX: view('float32', 17),
          breaksY: view('float32', 17),
          palette: view('uint32', 256),
          alphaValues: view('float32', ROWS),
          parameters: view('float32', GPU_BIVARIATE_CLASSIFICATION_PARAMETER_LENGTH),
          maximumClassCount: 16,
          output: {
            classIds: view('uint32', ROWS),
            colors: view('uint32', ROWS),
            classCounts: view('uint32', 256)
          }
        })
      )
  },
  {
    exportName: 'GPUBivariateClassification',
    name: 'one output, 3 classes, no optional inputs',
    build: ({graph, view}) =>
      graph.add(
        new GPUBivariateClassification({
          valuesX: view('float32', ROWS),
          valuesY: view('float32', ROWS),
          breaksX: view('float32', 4),
          breaksY: view('float32', 4),
          palette: view('uint32', 9),
          parameters: view('float32', GPU_BIVARIATE_CLASSIFICATION_PARAMETER_LENGTH),
          maximumClassCount: 3,
          output: {colors: view('uint32', ROWS)}
        })
      )
  },
  {
    exportName: 'GPUBivariateClassification',
    name: 'rows at the binding limit',
    build: ({graph, view, maximumRows}) => {
      const rows = maximumRows(4);
      graph.add(
        new GPUBivariateClassification({
          valuesX: view('float32', rows),
          valuesY: view('float32', rows),
          mask: view('uint32', rows),
          breaksX: view('float32', 17),
          breaksY: view('float32', 17),
          palette: view('uint32', 256),
          alphaValues: view('float32', rows),
          parameters: view('float32', GPU_BIVARIATE_CLASSIFICATION_PARAMETER_LENGTH),
          maximumClassCount: 16,
          output: {
            classIds: view('uint32', rows),
            colors: view('uint32', rows),
            classCounts: view('uint32', 256)
          }
        })
      );
    }
  }
];

const CALENDAR_BUCKETS_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUCalendarBuckets',
    name: 'every output, mask and per-row offsets',
    build: ({graph, view}) =>
      graph.add(
        new GPUCalendarBuckets({
          timestamps: view('uint32x2', ROWS),
          mask: view('uint32', ROWS),
          utcOffsets: view('sint32', ROWS),
          parameters: view('sint32', GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH),
          output: {
            year: view('sint32', ROWS),
            month: view('uint32', ROWS),
            dayOfMonth: view('uint32', ROWS),
            hour: view('uint32', ROWS),
            minute: view('uint32', ROWS),
            weekday: view('uint32', ROWS),
            dayOfYear: view('uint32', ROWS),
            isoWeek: view('uint32', ROWS),
            isoWeekYear: view('sint32', ROWS),
            quarter: view('uint32', ROWS),
            hourWeekdayCounts: view('uint32', GPU_CALENDAR_BUCKETS_MATRIX_LENGTH)
          }
        })
      )
  },
  {
    exportName: 'GPUCalendarBuckets',
    name: 'every output, mask and a 4096-transition time zone table',
    build: ({graph, view}) =>
      graph.add(
        new GPUCalendarBuckets({
          timestamps: view('uint32x2', ROWS),
          mask: view('uint32', ROWS),
          timeZone: {transitions: view('uint32x2', 4096), offsets: view('sint32', 4097)},
          parameters: view('sint32', GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH),
          output: {
            year: view('sint32', ROWS),
            month: view('uint32', ROWS),
            dayOfMonth: view('uint32', ROWS),
            hour: view('uint32', ROWS),
            minute: view('uint32', ROWS),
            weekday: view('uint32', ROWS),
            dayOfYear: view('uint32', ROWS),
            isoWeek: view('uint32', ROWS),
            isoWeekYear: view('sint32', ROWS),
            quarter: view('uint32', ROWS),
            hourWeekdayCounts: view('uint32', GPU_CALENDAR_BUCKETS_MATRIX_LENGTH)
          }
        })
      )
  },
  {
    exportName: 'GPUCalendarBuckets',
    name: 'matrix only, fixed offset',
    build: ({graph, view}) =>
      graph.add(
        new GPUCalendarBuckets({
          timestamps: view('uint32x2', ROWS),
          parameters: view('sint32', GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH),
          output: {hourWeekdayCounts: view('uint32', GPU_CALENDAR_BUCKETS_MATRIX_LENGTH)}
        })
      )
  },
  {
    exportName: 'GPUCalendarBuckets',
    name: 'every output at the binding-limited row count',
    build: ({graph, view, maximumRows}) => {
      const rows = maximumRows(8);
      graph.add(
        new GPUCalendarBuckets({
          timestamps: view('uint32x2', rows),
          mask: view('uint32', rows),
          utcOffsets: view('sint32', rows),
          parameters: view('sint32', GPU_CALENDAR_BUCKETS_PARAMETER_LENGTH),
          output: {
            year: view('sint32', rows),
            month: view('uint32', rows),
            dayOfMonth: view('uint32', rows),
            hour: view('uint32', rows),
            minute: view('uint32', rows),
            weekday: view('uint32', rows),
            dayOfYear: view('uint32', rows),
            isoWeek: view('uint32', rows),
            isoWeekYear: view('sint32', rows),
            quarter: view('uint32', rows),
            hourWeekdayCounts: view('uint32', GPU_CALENDAR_BUCKETS_MATRIX_LENGTH)
          }
        })
      );
    }
  }
];

const COLUMN_PROFILE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUColumnProfile',
    name: 'every option, 16 mixed columns',
    build: ({graph, view, construct}) => {
      const columnCount = GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT;
      const binCount = 1024;
      const precision = 12;
      const topCategoryCount = 10;
      graph.add(
        construct(GPUColumnProfile, {
          columns: Array.from({length: columnCount}, (_, index) =>
            index % 2 === 0
              ? {values: view('float32', ROWS)}
              : {values: view('uint32', ROWS), kind: 'category' as const, categoryCount: 100}
          ),
          mask: view('uint32', ROWS),
          parameters: view('float32', getGPUColumnProfileParameterLength(columnCount)),
          histogramBinCount: binCount,
          hyperLogLogPrecision: precision,
          topCategoryCount,
          output: {
            statistics: view('float32', columnCount * GPU_COLUMN_PROFILE_STATISTIC_COUNT),
            counts: view('uint32', columnCount * 2),
            histograms: view('uint32', columnCount * binCount),
            hyperLogLogRegisters: view('uint32', columnCount * 2 ** precision),
            topCategories: view('uint32', columnCount * topCategoryCount),
            topCategoryCounts: view('uint32', columnCount * topCategoryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'one numeric column, statistics only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUColumnProfile, {
          columns: [{values: view('float32', ROWS)}],
          histogramBinCount: 1,
          output: {statistics: view('float32', GPU_COLUMN_PROFILE_STATISTIC_COUNT)}
        })
      )
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'maximum columns, bins, precision and top categories at 2^24 rows',
    build: ({graph, view, device, construct}) => {
      const categoryCount = getGPUColumnProfileMaximumCategoryTotal(device) / 4;
      const columnCount = GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT;
      const binCount = 2 ** 20;
      const precision = 16;
      const topCategoryCount = GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT;
      graph.add(
        construct(GPUColumnProfile, {
          columns: Array.from({length: columnCount}, (_, index) =>
            index < 12
              ? {values: view('float32', COLUMN_MAXIMUM_ROWS)}
              : {
                  values: view('uint32', COLUMN_MAXIMUM_ROWS),
                  kind: 'category' as const,
                  categoryCount
                }
          ),
          mask: view('uint32', COLUMN_MAXIMUM_ROWS),
          parameters: view('float32', getGPUColumnProfileParameterLength(columnCount)),
          histogramBinCount: binCount,
          hyperLogLogPrecision: precision,
          topCategoryCount,
          output: {
            statistics: view('float32', columnCount * GPU_COLUMN_PROFILE_STATISTIC_COUNT),
            counts: view('uint32', columnCount * 2),
            histograms: view('uint32', columnCount * binCount),
            hyperLogLogRegisters: view('uint32', columnCount * 2 ** precision),
            topCategories: view('uint32', columnCount * topCategoryCount),
            topCategoryCounts: view('uint32', columnCount * topCategoryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'uint32 counts above the former float32 boundary (2^24 + 1)',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUColumnProfile, {
          columns: [{values: view('float32', COLUMN_MAXIMUM_ROWS + 1)}],
          parameters: view('float32', getGPUColumnProfileParameterLength(1)),
          histogramBinCount: 2048,
          hyperLogLogPrecision: 12,
          topCategoryCount: 1,
          output: {statistics: view('float32', GPU_COLUMN_PROFILE_STATISTIC_COUNT)}
        })
      )
  },
  ...[false, true].map(
    (aboveLimit): KernelAuditCase => ({
      exportName: 'GPUColumnProfile',
      name: aboveLimit
        ? 'numeric rows one above the storage binding maximum'
        : 'numeric rows at the storage binding maximum',
      build: ({graph, view, maximumRows, construct}) =>
        graph.add(
          construct(GPUColumnProfile, {
            columns: [{values: view('float32', maximumRows(4) + Number(aboveLimit))}],
            histogramBinCount: 1,
            output: {
              statistics: view('float32', GPU_COLUMN_PROFILE_STATISTIC_COUNT),
              counts: view('uint32', 2)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUColumnProfile',
    name: 'row metadata one above uint32 addressing',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUColumnProfile, {
          // Metadata-only: the constructor must reject the row count before any GPU allocation.
          columns: [
            {
              values: new GraphDataView(view('float32', 1).buffer, {
                format: 'float32',
                length: 0x100000000,
                byteOffset: 0,
                byteStride: 4,
                rowByteLength: 4
              })
            }
          ],
          histogramBinCount: 1,
          output: {statistics: view('float32', GPU_COLUMN_PROFILE_STATISTIC_COUNT)}
        })
      )
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'category total one above the maximum, 16 columns',
    build: ({graph, view, device, construct}) => {
      const categoryCount = getGPUColumnProfileMaximumCategoryTotal(device) / 4 + 1;
      const columnCount = GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT;
      const binCount = 2 ** 20;
      const precision = 16;
      const topCategoryCount = GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT;
      graph.add(
        construct(GPUColumnProfile, {
          columns: Array.from({length: columnCount}, (_, index) =>
            index < 12
              ? {values: view('float32', COLUMN_MAXIMUM_ROWS)}
              : {
                  values: view('uint32', COLUMN_MAXIMUM_ROWS),
                  kind: 'category' as const,
                  categoryCount
                }
          ),
          mask: view('uint32', COLUMN_MAXIMUM_ROWS),
          parameters: view('float32', getGPUColumnProfileParameterLength(columnCount)),
          histogramBinCount: binCount,
          hyperLogLogPrecision: precision,
          topCategoryCount,
          output: {
            statistics: view('float32', columnCount * GPU_COLUMN_PROFILE_STATISTIC_COUNT),
            counts: view('uint32', columnCount * 2),
            histograms: view('uint32', columnCount * binCount),
            hyperLogLogRegisters: view('uint32', columnCount * 2 ** precision),
            topCategories: view('uint32', columnCount * topCategoryCount),
            topCategoryCounts: view('uint32', columnCount * topCategoryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'two category columns of 2^24 categories (2^25 in total)',
    build: ({graph, view, construct}) => {
      const topCategoryCount = GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT;
      graph.add(
        construct(GPUColumnProfile, {
          columns: [0, 1].map(() => ({
            values: view('uint32', COLUMN_MAXIMUM_ROWS),
            kind: 'category' as const,
            categoryCount: COLUMN_MAXIMUM_ROWS
          })),
          histogramBinCount: 256,
          topCategoryCount,
          output: {
            statistics: view('float32', 2 * GPU_COLUMN_PROFILE_STATISTIC_COUNT),
            topCategories: view('uint32', 2 * topCategoryCount),
            topCategoryCounts: view('uint32', 2 * topCategoryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUColumnProfile',
    name: 'one category column with 2^24 categories',
    build: ({graph, view, construct}) => {
      const topCategoryCount = GPU_COLUMN_PROFILE_MAXIMUM_TOP_CATEGORY_COUNT;
      graph.add(
        construct(GPUColumnProfile, {
          columns: [
            {
              values: view('uint32', COLUMN_MAXIMUM_ROWS),
              kind: 'category',
              categoryCount: COLUMN_MAXIMUM_ROWS
            }
          ],
          histogramBinCount: 256,
          topCategoryCount,
          output: {
            statistics: view('float32', GPU_COLUMN_PROFILE_STATISTIC_COUNT),
            topCategories: view('uint32', topCategoryCount),
            topCategoryCounts: view('uint32', topCategoryCount)
          }
        })
      );
    }
  }
];

const COMPOSITE_CASES: KernelAuditCase[] = [
  ...(
    [
      [false, false],
      [true, false],
      [false, true],
      [true, true]
    ] as const
  ).map(
    ([enableRank, enablePrincipalComponent]): KernelAuditCase => ({
      exportName: 'GPUCompositeScore',
      name: `16 indicators, rank ${enableRank}, principal component ${enablePrincipalComponent}`,
      build: ({graph, view}) => {
        const count = GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT;
        graph.add(
          new GPUCompositeScore({
            indicators: view('float32', ROWS * count),
            indicatorCount: count,
            mask: view('uint32', ROWS),
            parameters: view('float32', GPU_COMPOSITE_SCORE_PARAMETER_LENGTH),
            enableRank,
            enablePrincipalComponent,
            output: {
              score: view('float32', ROWS),
              scaled: view('float32', ROWS * count),
              columnStatistics: view(
                'float32',
                count * GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE
              ),
              ...(enablePrincipalComponent
                ? {
                    loadings: view('float32', count),
                    principalComponentSummary: view(
                      'float32',
                      GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH
                    )
                  }
                : {})
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUCompositeScore',
    name: 'one indicator, score only',
    build: ({graph, view}) =>
      graph.add(
        new GPUCompositeScore({
          indicators: view('float32', ROWS),
          indicatorCount: 1,
          parameters: view('float32', GPU_COMPOSITE_SCORE_PARAMETER_LENGTH),
          output: {score: view('float32', ROWS)}
        })
      )
  },
  {
    exportName: 'GPUCompositeScore',
    name: '16 indicators, everything on, rows at the binding limit',
    build: ({graph, view, maximumRows}) => {
      const count = GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT;
      const rows = maximumRows(count * 4);
      graph.add(
        new GPUCompositeScore({
          indicators: view('float32', rows * count),
          indicatorCount: count,
          mask: view('uint32', rows),
          parameters: view('float32', GPU_COMPOSITE_SCORE_PARAMETER_LENGTH),
          enableRank: true,
          enablePrincipalComponent: true,
          output: {
            score: view('float32', rows),
            scaled: view('float32', rows * count),
            columnStatistics: view('float32', count * GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE),
            loadings: view('float32', count),
            principalComponentSummary: view(
              'float32',
              GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH
            )
          }
        })
      );
    }
  }
];

const INEQUALITY_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUInequality',
    name: 'every output, weights and mask, 11 knots',
    build: ({graph, view, construct}) => {
      const zones = 40;
      graph.add(
        construct(GPUInequality, {
          values: view('float32', ROWS),
          zoneIds: view('uint32', ROWS),
          zoneCount: zones,
          weights: view('float32', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            lorenzKnots: view('float32', zones * 11),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'every output, 1025 knots, no weights',
    build: ({graph, view, construct}) => {
      const zones = 40;
      graph.add(
        construct(GPUInequality, {
          values: view('float32', ROWS),
          zoneIds: view('uint32', ROWS),
          zoneCount: zones,
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          lorenzKnotCount: 1025,
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            lorenzKnots: view('float32', zones * 1025),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'gini only, one zone',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUInequality, {
          values: view('float32', ROWS),
          zoneIds: view('uint32', ROWS),
          zoneCount: 1,
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          output: {gini: view('float32', 1)}
        })
      )
  },
  {
    exportName: 'GPUInequality',
    name: 'zones x 1025 knots at the maximum',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(4);
      const zones = Math.floor(getGPUInequalityMaximumLorenzKnotTotal(device) / 1025);
      graph.add(
        construct(GPUInequality, {
          values: view('float32', rows),
          zoneIds: view('uint32', rows),
          zoneCount: zones,
          weights: view('float32', rows),
          mask: view('uint32', rows),
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          lorenzKnotCount: 1025,
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            lorenzKnots: view('float32', zones * 1025),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'zones x 1025 knots one zone above the maximum',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(4);
      const zones = Math.floor(getGPUInequalityMaximumLorenzKnotTotal(device) / 1025) + 1;
      graph.add(
        construct(GPUInequality, {
          values: view('float32', rows),
          zoneIds: view('uint32', rows),
          zoneCount: zones,
          weights: view('float32', rows),
          mask: view('uint32', rows),
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          lorenzKnotCount: 1025,
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            lorenzKnots: view('float32', zones * 1025),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'zone count at the largest per-zone scratch binding (44 bytes per zone)',
    build: ({graph, view, maximumRows, construct}) => {
      const rows = maximumRows(4);
      const zones = maximumRows(44);
      graph.add(
        construct(GPUInequality, {
          values: view('float32', rows),
          zoneIds: view('uint32', rows),
          zoneCount: zones,
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'zone count at the maximum, per-zone views only',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(4);
      const zones = getGPUInequalityMaximumZoneCount(device);
      graph.add(
        construct(GPUInequality, {
          values: view('float32', rows),
          zoneIds: view('uint32', rows),
          zoneCount: zones,
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUInequality',
    name: 'zone count one above the maximum, per-zone views only',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(4);
      const zones = getGPUInequalityMaximumZoneCount(device) + 1;
      graph.add(
        construct(GPUInequality, {
          values: view('float32', rows),
          zoneIds: view('uint32', rows),
          zoneCount: zones,
          parameters: view('float32', GPU_INEQUALITY_PARAMETER_LENGTH),
          output: {
            gini: view('float32', zones),
            theilT: view('float32', zones),
            theilL: view('float32', zones),
            atkinson: view('float32', zones),
            hoover: view('float32', zones),
            palma: view('float32', zones),
            mean: view('float32', zones),
            counts: view('uint32', zones),
            globalSummary: view('float32', GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH)
          }
        })
      );
    }
  }
];

const ALL_GROUP_STATISTICS: readonly GPUGroupStatistic[] = [
  'count',
  'sum',
  'mean',
  'minimum',
  'maximum',
  'variance',
  'standardDeviation',
  'skewness',
  'kurtosis',
  'median',
  'percentiles',
  'mode',
  'uniqueCount',
  'zScore'
];

/** One value column requesting every statistic over `capacity` groups and `rows` rows. */
function groupStatisticsColumn(
  view: View,
  rows: number,
  capacity: number,
  percentileCount: number
) {
  return {
    values: view('float32', rows),
    statistics: ALL_GROUP_STATISTICS,
    output: {
      validCount: view('uint32', capacity),
      fixedPointSum: view('uint32x2', capacity),
      sum: view('float32', capacity),
      mean: view('float32', capacity),
      minimum: view('float32', capacity),
      maximum: view('float32', capacity),
      variance: view('float32', capacity),
      standardDeviation: view('float32', capacity),
      skewness: view('float32', capacity),
      kurtosis: view('float32', capacity),
      median: view('float32', capacity),
      quantiles: view('float32', capacity * percentileCount),
      modes: view('float32', capacity),
      uniqueCount: view('uint32', capacity),
      zScores: view('float32', rows)
    }
  };
}

const GROUP_STATISTICS_CASES: KernelAuditCase[] = [
  ...(['sample', 'population'] as const).map(
    (variance): KernelAuditCase => ({
      exportName: 'GPUGroupStatistics',
      name: `uint32 keys, 4 columns, every statistic, ${variance}`,
      build: ({graph, view, construct}) => {
        const capacity = 64;
        graph.add(
          construct(GPUGroupStatistics, {
            keys: view('uint32', ROWS),
            mask: view('uint32', ROWS),
            columns: Array.from({length: 4}, () => groupStatisticsColumn(view, ROWS, capacity, 5)),
            variance,
            probabilities: view('float32', 5),
            sumScale: 1024,
            output: {
              keys: view('uint32', capacity),
              rowCount: view('uint32', capacity),
              status: {
                count: view('uint32', 1),
                overflow: view('uint32', 1),
                requiredCount: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUGroupStatistics',
    name: 'uint32x2 keys, 4 columns, every statistic',
    build: ({graph, view, construct}) => {
      const capacity = 64;
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32x2', ROWS),
          mask: view('uint32', ROWS),
          columns: Array.from({length: 4}, () => groupStatisticsColumn(view, ROWS, capacity, 5)),
          probabilities: view('float32', 5),
          output: {
            keys: view('uint32x2', capacity),
            rowCount: view('uint32', capacity),
            status: {
              count: view('uint32', 1),
              overflow: view('uint32', 1),
              requiredCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'dense keyCount, 4 columns, every statistic',
    build: ({graph, view, construct}) => {
      const keyCount = 128;
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32', ROWS),
          mask: view('uint32', ROWS),
          keyCount,
          columns: Array.from({length: 4}, () => groupStatisticsColumn(view, ROWS, keyCount, 5)),
          probabilities: view('float32', 5),
          output: {
            keys: view('uint32', keyCount),
            rowCount: view('uint32', keyCount),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'no value columns',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32', ROWS),
          columns: [],
          output: {
            keys: view('uint32', 16),
            rowCount: view('uint32', 16),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        })
      )
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'uint32x2 keys, groups one above the maximum',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(8);
      const capacity = getGPUGroupStatisticsMaximumGroupCount(device) + 1;
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32x2', rows),
          mask: view('uint32', rows),
          columns: [
            {
              values: view('float32', rows),
              statistics: ALL_GROUP_STATISTICS.filter(statistic => statistic !== 'percentiles'),
              output: {
                validCount: view('uint32', capacity),
                fixedPointSum: view('uint32x2', capacity),
                sum: view('float32', capacity),
                mean: view('float32', capacity),
                minimum: view('float32', capacity),
                maximum: view('float32', capacity),
                variance: view('float32', capacity),
                standardDeviation: view('float32', capacity),
                skewness: view('float32', capacity),
                kurtosis: view('float32', capacity),
                median: view('float32', capacity),
                modes: view('float32', capacity),
                uniqueCount: view('uint32', capacity),
                zScores: view('float32', rows)
              }
            }
          ],
          output: {
            keys: view('uint32x2', capacity),
            rowCount: view('uint32', capacity),
            status: {
              count: view('uint32', 1),
              overflow: view('uint32', 1),
              requiredCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'uint32x2 keys, groups at the maximum',
    build: ({graph, view, maximumRows, device, construct}) => {
      const rows = maximumRows(8);
      const capacity = getGPUGroupStatisticsMaximumGroupCount(device);
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32x2', rows),
          mask: view('uint32', rows),
          columns: [
            {
              values: view('float32', rows),
              statistics: ALL_GROUP_STATISTICS.filter(statistic => statistic !== 'percentiles'),
              output: {
                validCount: view('uint32', capacity),
                fixedPointSum: view('uint32x2', capacity),
                sum: view('float32', capacity),
                mean: view('float32', capacity),
                minimum: view('float32', capacity),
                maximum: view('float32', capacity),
                variance: view('float32', capacity),
                standardDeviation: view('float32', capacity),
                skewness: view('float32', capacity),
                kurtosis: view('float32', capacity),
                median: view('float32', capacity),
                modes: view('float32', capacity),
                uniqueCount: view('uint32', capacity),
                zScores: view('float32', rows)
              }
            }
          ],
          output: {
            keys: view('uint32x2', capacity),
            rowCount: view('uint32', capacity),
            status: {
              count: view('uint32', 1),
              overflow: view('uint32', 1),
              requiredCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUGroupStatistics',
    name: 'uint32 keys, percentiles at the binding limit',
    build: ({graph, view, maximumRows, construct}) => {
      const percentileCount = 64;
      const capacity = maximumRows(4 * percentileCount);
      const rows = maximumRows(4);
      graph.add(
        construct(GPUGroupStatistics, {
          keys: view('uint32', rows),
          columns: [
            {
              values: view('float32', rows),
              statistics: ['percentiles', 'median'],
              output: {
                quantiles: view('float32', capacity * percentileCount),
                median: view('float32', capacity)
              }
            }
          ],
          probabilities: view('float32', percentileCount),
          output: {
            keys: view('uint32', capacity),
            rowCount: view('uint32', capacity),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        })
      );
    }
  }
];

const KEY_JOIN_CASES: KernelAuditCase[] = (['left', 'inner'] as const)
  .flatMap(kind =>
    (['uint32', 'uint32x2'] as const).map(
      (keyFormat): KernelAuditCase => ({
        exportName: 'GPUKeyLookup',
        name: `${kind} join, ${keyFormat} keys, every option`,
        build: ({graph, view}) => {
          const left = ROWS;
          const right = 200;
          graph.add(
            new GPUKeyLookup({
              leftKeys: view(keyFormat, left),
              rightKeys: view(keyFormat, right),
              leftMask: view('uint32', left),
              rightMask: view('uint32', right),
              compactMatchedLeftRows: kind === 'inner',
              sumScale: 1024,
              gather: [
                ...Array.from({length: 4}, () => ({
                  column: view('float32', right),
                  output: view('float32', left)
                })),
                ...Array.from({length: 4}, () => ({
                  column: view('uint32', right),
                  output: view('uint32', left)
                }))
              ],
              aggregates: [
                {operation: 'count' as const, output: view('float32', left)},
                {
                  operation: 'count' as const,
                  column: view('float32', right),
                  output: view('float32', left)
                },
                {
                  operation: 'sum' as const,
                  column: view('float32', right),
                  output: view('float32', left),
                  sums: view('uint32x2', left)
                },
                {
                  operation: 'mean' as const,
                  column: view('float32', right),
                  output: view('float32', left),
                  sums: view('uint32x2', left)
                },
                {
                  operation: 'minimum' as const,
                  column: view('float32', right),
                  output: view('float32', left)
                },
                {
                  operation: 'maximum' as const,
                  column: view('float32', right),
                  output: view('float32', left)
                }
              ],
              output: {
                rightRows: view('uint32', left),
                matchCounts: view('uint32', left),
                matched: view('uint32', left),
                rightMatched: view('uint32', right),
                ...(kind === 'inner' ? {rows: compactOutput(view, left)} : {})
              }
            })
          );
        }
      })
    )
  )
  .concat([
    {
      exportName: 'GPUKeyLookup',
      name: 'left join, matched output only',
      build: ({graph, view}) =>
        graph.add(
          new GPUKeyLookup({
            leftKeys: view('uint32', ROWS),
            rightKeys: view('uint32', ROWS),
            output: {matched: view('uint32', ROWS)}
          })
        )
    },
    ...(['left', 'inner'] as const).map(
      (kind): KernelAuditCase => ({
        exportName: 'GPUKeyLookup',
        name: `${kind} join, uint32x2 keys, rows at the binding limit`,
        build: ({graph, view, maximumRows}) => {
          const rows = maximumRows(8);
          graph.add(
            new GPUKeyLookup({
              leftKeys: view('uint32x2', rows),
              rightKeys: view('uint32x2', rows),
              leftMask: view('uint32', rows),
              rightMask: view('uint32', rows),
              compactMatchedLeftRows: kind === 'inner',
              gather: [{column: view('float32', rows), output: view('float32', rows)}],
              aggregates: [
                {
                  operation: 'sum',
                  column: view('float32', rows),
                  output: view('float32', rows),
                  sums: view('uint32x2', rows)
                }
              ],
              output: {
                rightRows: view('uint32', rows),
                matchCounts: view('uint32', rows),
                matched: view('uint32', rows),
                rightMatched: view('uint32', rows),
                ...(kind === 'inner' ? {rows: compactOutput(view, rows)} : {})
              }
            })
          );
        }
      })
    )
  ]);

const VARIOGRAM_CASES: KernelAuditCase[] = [
  ...(
    [
      [64, 4, true],
      [128, 4, false],
      [512, 1, false],
      [1, 512, false],
      [409, 1, true]
    ] as const
  ).map(
    ([lagCount, directionCount, robust]): KernelAuditCase => ({
      exportName: 'GPUVariogram',
      name: `${lagCount} lags x ${directionCount} sectors, robust ${robust}, every output`,
      build: ({graph, view, construct}) => {
        const binCount = lagCount * directionCount;
        graph.add(
          construct(GPUVariogram, {
            positions: view('float32x2', ROWS),
            values: view('float32', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', GPU_VARIOGRAM_PARAMETER_LENGTH),
            gridSize: [16, 16],
            lagCount,
            directionCount,
            output: {
              semivariances: view('float32', binCount),
              pairCounts: view('uint32', binCount),
              meanDistances: view('float32', binCount),
              ...(robust ? {robustSemivariances: view('float32', binCount)} : {}),
              statistics: view('float32', GPU_VARIOGRAM_STATISTICS_LENGTH),
              status: {overflow: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUVariogram',
    name: 'semivariances only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUVariogram, {
          positions: view('float32x2', ROWS),
          values: view('float32', ROWS),
          parameters: view('float32', GPU_VARIOGRAM_PARAMETER_LENGTH),
          gridSize: [1, 1],
          lagCount: 1,
          output: {semivariances: view('float32', 1)}
        })
      )
  },
  {
    exportName: 'GPUVariogram',
    name: 'maximum rows and lattice, 409 bins with robust channel',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUVariogram, {
          positions: view('float32x2', pairMaximumRows),
          values: view('float32', pairMaximumRows),
          mask: view('uint32', pairMaximumRows),
          parameters: view('float32', GPU_VARIOGRAM_PARAMETER_LENGTH),
          gridSize: MAXIMUM_GRID,
          lagCount: 409,
          output: {
            semivariances: view('float32', 409),
            pairCounts: view('uint32', 409),
            meanDistances: view('float32', 409),
            robustSemivariances: view('float32', 409),
            statistics: view('float32', GPU_VARIOGRAM_STATISTICS_LENGTH),
            status: {overflow: view('uint32', 1)}
          }
        })
      )
  }
];

const CORRELOGRAM_CASES: KernelAuditCase[] = [
  ...(['cumulative', 'annulus'] as const).map(
    (bandMode): KernelAuditCase => ({
      exportName: 'GPUSpatialCorrelogram',
      name: `${bandMode} bands, 64 bands, every output`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUSpatialCorrelogram, {
            positions: view('float32x2', ROWS),
            values: view('float32', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH),
            gridSize: [16, 16],
            bandCount: 64,
            bandMode,
            output: {
              moransI: view('float32', 64),
              zScores: view('float32', 64),
              pValues: view('float32', 64),
              expectedI: view('float32', 64),
              varianceI: view('float32', 64),
              pairCounts: view('uint32', 64),
              peakBands: view('uint32', 2),
              statistics: view('float32', GPU_SPATIAL_CORRELOGRAM_STATISTICS_LENGTH),
              status: {overflow: view('uint32', 1)}
            }
          })
        )
    })
  ),
  {
    exportName: 'GPUSpatialCorrelogram',
    name: 'one band, Moran I only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUSpatialCorrelogram, {
          positions: view('float32x2', ROWS),
          values: view('float32', ROWS),
          parameters: view('float32', GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH),
          gridSize: [1, 1],
          bandCount: 1,
          output: {moransI: view('float32', 1)}
        })
      )
  },
  ...(['cumulative', 'annulus'] as const).map(
    (bandMode): KernelAuditCase => ({
      exportName: 'GPUSpatialCorrelogram',
      name: `${bandMode} bands, maximum rows, lattice and bands`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUSpatialCorrelogram, {
            positions: view('float32x2', pairMaximumRows),
            values: view('float32', pairMaximumRows),
            mask: view('uint32', pairMaximumRows),
            parameters: view('float32', GPU_SPATIAL_CORRELOGRAM_PARAMETER_LENGTH),
            gridSize: MAXIMUM_GRID,
            bandCount: 64,
            bandMode,
            output: {
              moransI: view('float32', 64),
              zScores: view('float32', 64),
              pValues: view('float32', 64),
              expectedI: view('float32', 64),
              varianceI: view('float32', 64),
              pairCounts: view('uint32', 64),
              peakBands: view('uint32', 2),
              statistics: view('float32', GPU_SPATIAL_CORRELOGRAM_STATISTICS_LENGTH),
              status: {overflow: view('uint32', 1)}
            }
          })
        )
    })
  )
];

const RIPLEY_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPURipley',
    name: '256 radii, every output',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipley, {
          positions: view('float32x2', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: [16, 16],
          radiusCount: 256,
          output: {
            k: view('float32', 256),
            l: view('float32', 256),
            lMinusR: view('float32', 256),
            pairCorrelation: view('float32', 256),
            pairCounts: view('uint32', 256),
            radii: view('float32', 256)
          }
        })
      )
  },
  {
    exportName: 'GPURipley',
    name: 'one radius, K only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipley, {
          positions: view('float32x2', ROWS),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: [1, 1],
          radiusCount: 1,
          output: {k: view('float32', 1)}
        })
      )
  },
  {
    exportName: 'GPURipley',
    name: 'maximum rows and lattice, 256 radii, every output',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipley, {
          positions: view('float32x2', pairMaximumRows),
          mask: view('uint32', pairMaximumRows),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: MAXIMUM_GRID,
          radiusCount: 256,
          output: {
            k: view('float32', 256),
            l: view('float32', 256),
            lMinusR: view('float32', 256),
            pairCorrelation: view('float32', 256),
            pairCounts: view('uint32', 256),
            radii: view('float32', 256)
          }
        })
      )
  }
];

const ENVELOPE_CASES: KernelAuditCase[] = [
  ...(['k', 'l', 'l-minus-r'] as const).map(
    (statistic): KernelAuditCase => ({
      exportName: 'GPURipleyEnvelope',
      name: `statistic ${statistic}, 99 simulations, rank 5, every output`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPURipleyEnvelope, {
            positions: view('float32x2', ROWS),
            mask: view('uint32', ROWS),
            parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
            gridSize: [16, 16],
            radiusCount: 64,
            simulationCount: 99,
            rank: 5,
            statistic,
            observedK: view('float32', 64),
            output: {
              lower: view('float32', 64),
              upper: view('float32', 64),
              globalLower: view('float32', 64),
              globalUpper: view('float32', 64),
              theoretical: view('float32', 64),
              statistics: view('float32', GPU_RIPLEY_ENVELOPE_STATISTICS_LENGTH)
            }
          })
        )
    })
  ),
  {
    exportName: 'GPURipleyEnvelope',
    name: 'maximum simulations (199), rank 99, 256 radii, every output',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipleyEnvelope, {
          positions: view('float32x2', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: [16, 16],
          radiusCount: 256,
          simulationCount: GPU_RIPLEY_ENVELOPE_MAXIMUM_SIMULATION_COUNT,
          rank: 99,
          observedK: view('float32', 256),
          output: {
            lower: view('float32', 256),
            upper: view('float32', 256),
            globalLower: view('float32', 256),
            globalUpper: view('float32', 256),
            theoretical: view('float32', 256),
            statistics: view('float32', GPU_RIPLEY_ENVELOPE_STATISTICS_LENGTH)
          }
        })
      )
  },
  {
    exportName: 'GPURipleyEnvelope',
    name: 'two simulations, one radius, lower only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipleyEnvelope, {
          positions: view('float32x2', ROWS),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: [1, 1],
          radiusCount: 1,
          simulationCount: 2,
          output: {lower: view('float32', 1)}
        })
      )
  },
  {
    exportName: 'GPURipleyEnvelope',
    name: 'maximum rows and lattice, 199 simulations, 256 radii',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipleyEnvelope, {
          positions: view('float32x2', pairMaximumRows),
          mask: view('uint32', pairMaximumRows),
          parameters: view('float32', GPU_RIPLEY_PARAMETER_LENGTH),
          gridSize: MAXIMUM_GRID,
          radiusCount: 256,
          simulationCount: GPU_RIPLEY_ENVELOPE_MAXIMUM_SIMULATION_COUNT,
          rank: 99,
          observedK: view('float32', 256),
          output: {
            lower: view('float32', 256),
            upper: view('float32', 256),
            globalLower: view('float32', 256),
            globalUpper: view('float32', 256),
            theoretical: view('float32', 256),
            statistics: view('float32', GPU_RIPLEY_ENVELOPE_STATISTICS_LENGTH)
          }
        })
      )
  }
];

const POINT_PATTERN_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUPointPatternIndices',
    name: 'every output, 256 x 256 quadrats',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUPointPatternIndices, {
          positions: view('float32x2', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH),
          gridSize: [16, 16],
          quadratGrid: [256, 256],
          output: {
            nearestNeighborDistances: view('float32', ROWS),
            nearestNeighborIds: view('uint32', ROWS),
            clarkEvans: view('float32', GPU_CLARK_EVANS_LENGTH),
            quadratCounts: view('uint32', GPU_QUADRAT_MAXIMUM_COUNT),
            quadratStatistics: view('float32', GPU_QUADRAT_STATISTICS_LENGTH)
          }
        })
      )
  },
  {
    exportName: 'GPUPointPatternIndices',
    name: 'nearest neighbor outputs only',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUPointPatternIndices, {
          positions: view('float32x2', ROWS),
          parameters: view('float32', GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH),
          gridSize: [16, 16],
          output: {
            nearestNeighborDistances: view('float32', ROWS),
            nearestNeighborIds: view('uint32', ROWS),
            clarkEvans: view('float32', GPU_CLARK_EVANS_LENGTH)
          }
        })
      )
  },
  {
    exportName: 'GPUPointPatternIndices',
    name: 'quadrat statistics only, 65536 x 1 quadrats',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUPointPatternIndices, {
          positions: view('float32x2', ROWS),
          parameters: view('float32', GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH),
          gridSize: [16, 16],
          quadratGrid: [GPU_QUADRAT_MAXIMUM_COUNT, 1],
          output: {quadratStatistics: view('float32', GPU_QUADRAT_STATISTICS_LENGTH)}
        })
      )
  },
  {
    exportName: 'GPUPointPatternIndices',
    name: 'maximum rows and lattice, every output',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPUPointPatternIndices, {
          positions: view('float32x2', pairMaximumRows),
          mask: view('uint32', pairMaximumRows),
          parameters: view('float32', GPU_POINT_PATTERN_INDICES_PARAMETER_LENGTH),
          gridSize: MAXIMUM_GRID,
          quadratGrid: [256, 256],
          output: {
            nearestNeighborDistances: view('float32', pairMaximumRows),
            nearestNeighborIds: view('uint32', pairMaximumRows),
            clarkEvans: view('float32', GPU_CLARK_EVANS_LENGTH),
            quadratCounts: view('uint32', GPU_QUADRAT_MAXIMUM_COUNT),
            quadratStatistics: view('float32', GPU_QUADRAT_STATISTICS_LENGTH)
          }
        })
      )
  }
];

const DISTANCE_FUNCTIONS_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPURipleyDistanceFunctions',
    name: '256 radii, G F J and radii',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipleyDistanceFunctions, {
          positions: view('float32x2', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH),
          gridSize: [16, 16],
          referenceGrid: [64, 64],
          radiusCount: 256,
          output: {
            g: view('float32', 256),
            f: view('float32', 256),
            j: view('float32', 256),
            radii: view('float32', 256)
          }
        })
      )
  },
  ...(['g', 'f', 'j'] as const).map(
    (name): KernelAuditCase => ({
      exportName: 'GPURipleyDistanceFunctions',
      name: `${name} only, 8 radii`,
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPURipleyDistanceFunctions, {
            positions: view('float32x2', ROWS),
            parameters: view('float32', GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH),
            gridSize: [16, 16],
            referenceGrid: [8, 8],
            radiusCount: 8,
            output: {[name]: view('float32', 8)}
          })
        )
    })
  ),
  {
    exportName: 'GPURipleyDistanceFunctions',
    name: 'maximum rows, lattice and reference grid (2^24)',
    build: ({graph, view, construct}) =>
      graph.add(
        construct(GPURipleyDistanceFunctions, {
          positions: view('float32x2', pairMaximumRows),
          mask: view('uint32', pairMaximumRows),
          parameters: view('float32', GPU_RIPLEY_DISTANCE_FUNCTIONS_PARAMETER_LENGTH),
          gridSize: MAXIMUM_GRID,
          referenceGrid: [4096, 4096],
          radiusCount: 256,
          output: {
            g: view('float32', 256),
            f: view('float32', 256),
            j: view('float32', 256),
            radii: view('float32', 256)
          }
        })
      )
  }
];

/** Builds a temporal reduction with every output and `cellCount * bucketCount` slots. */
function temporalReduction(
  {view, construct}: KernelAuditContext,
  options: {
    rows: number;
    cellCount: number;
    bucketCount: number;
    words: boolean;
    capacity?: number;
    sorted?: boolean;
  }
) {
  const {rows, cellCount, bucketCount, words} = options;
  const slots = cellCount * bucketCount;
  const capacity = options.capacity ?? slots;
  return construct(GPUTemporalReduction, {
    sorted: options.sorted,
    cellIds: view('uint32', rows),
    timestamps: words ? view('uint32x2', rows) : view('float32', rows),
    values: view('float32', rows),
    mask: view('uint32', rows),
    parameters: words
      ? view('uint32', GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH)
      : view('float32', GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH),
    cellCount,
    bucketCount,
    output: {
      validCount: view('uint32', slots),
      minimum: view('float32', slots),
      maximum: view('float32', slots),
      first: view('float32', slots),
      last: view('float32', slots),
      occupiedSlots: compactOutput(view, capacity)
    }
  });
}

const TEMPORAL_REDUCTION_CASES: KernelAuditCase[] = [
  ...[false, true].flatMap(words =>
    [
      [16, 16],
      [1, 257],
      [64, 4]
    ].map(
      ([cellCount, bucketCount]): KernelAuditCase => ({
        exportName: 'GPUTemporalReduction',
        name: `${words ? 'word' : 'float'} times, ${cellCount} cells x ${bucketCount} buckets`,
        build: context =>
          context.graph.add(temporalReduction(context, {rows: ROWS, cellCount, bucketCount, words}))
      })
    )
  ),
  ...[false, true].map(
    (words): KernelAuditCase => ({
      exportName: 'GPUTemporalReduction',
      name: `${words ? 'word' : 'float'} times, slots at the binding limit`,
      build: context => {
        // Word times bind two key words per slot (8 bytes), float times one (4 bytes).
        const slots = context.maximumRows(words ? 8 : 4);
        const bucketCount = words ? 1024 : 2 ** 20;
        const cellCount = Math.floor(slots / bucketCount);
        context.graph.add(
          temporalReduction(context, {
            rows: context.maximumRows(8),
            cellCount,
            bucketCount,
            words
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUTemporalReduction',
    name: 'word times, slots one cell row above the binding limit',
    build: context => {
      const bucketCount = 1024;
      const cellCount = Math.floor(context.maximumRows(8) / bucketCount) + 1;
      context.graph.add(
        temporalReduction(context, {
          rows: context.maximumRows(8),
          cellCount,
          bucketCount,
          words: true
        })
      );
    }
  },
  ...[false, true].flatMap(words =>
    [
      [16, 16],
      [64, 64]
    ].map(
      ([cellCount, bucketCount]): KernelAuditCase => ({
        exportName: 'GPUTemporalReduction',
        name: `sorted ${words ? 'word' : 'float'} times, ${cellCount} cells x ${bucketCount} buckets`,
        build: context =>
          context.graph.add(
            temporalReduction(context, {rows: ROWS, cellCount, bucketCount, words, sorted: true})
          )
      })
    )
  ),
  ...[false, true].map(
    (words): KernelAuditCase => ({
      exportName: 'GPUTemporalReduction',
      name: `sorted ${words ? 'word' : 'float'} times, rows at the binding limit`,
      build: context =>
        context.graph.add(
          temporalReduction(context, {
            rows: context.maximumRows(8),
            cellCount: 4,
            bucketCount: 4,
            words,
            sorted: true
          })
        )
    })
  ),
  {
    exportName: 'GPUTemporalReduction',
    name: 'one cell with the maximum float bucket count (2^20)',
    build: context =>
      context.graph.add(
        temporalReduction(context, {
          rows: ROWS,
          cellCount: 1,
          bucketCount: 2 ** 20,
          words: false
        })
      )
  }
];

/** Compact output sized `capacity` plus every optional time-window output of `rows` rows. */
function timeWindowFilter(
  {view}: KernelAuditContext,
  options: {rows: number; words: boolean; interval: boolean; trackCount: number}
) {
  const {rows, words, interval, trackCount} = options;
  const time = () => (words ? view('uint32x2', rows) : view('float32', rows));
  return new GPUTimeWindowFilter({
    timestamps: time() as never,
    ...(!words ? {timestampsLow: view('float32', rows)} : {}),
    ...(interval ? {endTimestamps: time() as never} : {}),
    ...(interval && !words ? {endTimestampsLow: view('float32', rows)} : {}),
    window: words
      ? view('uint32', GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH)
      : view('float32', GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH),
    additionalPredicates: [
      {kind: 'selection', mask: view('uint32', rows)},
      {kind: ['bounds', 'lod'], mask: view('uint32', rows)}
    ],
    sourceIds: view('uint32', rows),
    trackIds: view('uint32', rows),
    output: {
      ...compactOutput(view, rows),
      rows: view('uint32', rows),
      outputMask: view('uint32', rows),
      fadeWeights: view('float32', rows),
      ...(interval ? {clipFractions: view('float32x2', rows)} : {}),
      trackVisibleCounts: view('uint32', trackCount),
      drawInstanceCount: view('uint32', 1)
    }
  } as never);
}

const TIME_WINDOW_FILTER_CASES: KernelAuditCase[] = [
  ...[false, true].flatMap(words =>
    [false, true].map(
      (interval): KernelAuditCase => ({
        exportName: 'GPUTimeWindowFilter',
        name: `${words ? 'word' : 'float'} times, ${interval ? 'interval' : 'instant'}, every option`,
        build: context =>
          context.graph.add(
            timeWindowFilter(context, {rows: ROWS, words, interval, trackCount: 50})
          )
      })
    )
  ),
  ...[false, true].map(
    (words): KernelAuditCase => ({
      exportName: 'GPUTimeWindowFilter',
      name: `sorted ${words ? 'word' : 'double-single float'} instants, every option`,
      build: ({graph, view}) => {
        const rows = ROWS;
        graph.add(
          new GPUTimeWindowFilter({
            sorted: true,
            validateOrder: true,
            timestamps: (words ? view('uint32x2', rows) : view('float32', rows)) as never,
            ...(!words ? {timestampsLow: view('float32', rows)} : {}),
            window: words
              ? view('uint32', GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH)
              : view('float32', GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH),
            sourceIds: view('uint32', rows),
            output: {
              ...compactOutput(view, rows),
              rows: view('uint32', rows),
              outputMask: view('uint32', rows),
              fadeWeights: view('float32', rows),
              drawInstanceCount: view('uint32', 1),
              rowRange: view('uint32', 2),
              drawFirstInstance: view('uint32', 1),
              orderViolations: view('uint32', 1)
            }
          } as never)
        );
      }
    })
  ),
  ...[false, true].map(
    (words): KernelAuditCase => ({
      exportName: 'GPUTimeWindowFilter',
      name: `sorted ${words ? 'word' : 'float'} instants, rows at the binding limit`,
      build: ({graph, view, maximumRows}) => {
        const rows = maximumRows(8);
        graph.add(
          new GPUTimeWindowFilter({
            sorted: true,
            timestamps: (words ? view('uint32x2', rows) : view('float32', rows)) as never,
            window: words
              ? view('uint32', GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH)
              : view('float32', GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH),
            sourceIds: view('uint32', rows),
            output: {
              ...compactOutput(view, rows),
              rows: view('uint32', rows),
              rowRange: view('uint32', 2)
            }
          } as never)
        );
      }
    })
  ),
  {
    exportName: 'GPUTimeWindowFilter',
    name: 'float instants, rows only',
    build: ({graph, view}) =>
      graph.add(
        new GPUTimeWindowFilter({
          timestamps: view('float32', ROWS),
          window: view('float32', GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH),
          output: {
            rows: view('uint32', ROWS),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        })
      )
  },
  ...[false, true].map(
    (words): KernelAuditCase => ({
      exportName: 'GPUTimeWindowFilter',
      name: `${words ? 'word' : 'float'} intervals, rows and tracks at the binding limit`,
      build: context =>
        context.graph.add(
          timeWindowFilter(context, {
            rows: context.maximumRows(8),
            words,
            interval: true,
            trackCount: context.maximumRows(4)
          })
        )
    })
  )
];

/**
 * Repeats the pair-statistics maximum-size cases one row above
 * {@link getGPUPairStatisticsMaximumRowCount}, which the contributors must refuse by name.
 */
const PAIR_ABOVE_MAXIMUM_CASES: KernelAuditCase[] = withPairRowCount(
  [
    ...VARIOGRAM_CASES,
    ...CORRELOGRAM_CASES,
    ...RIPLEY_CASES,
    ...ENVELOPE_CASES,
    ...POINT_PATTERN_CASES,
    ...DISTANCE_FUNCTIONS_CASES
  ].filter(auditCase => auditCase.name.includes('maximum rows')),
  1,
  ' (points above the maximum)'
);

/** Kernel-audit cases for dataframe. */
const ENSEMBLE_RELIABILITY_CASES: readonly KernelAuditCase[] = [
  {
    name: 'maximum members and bins at the core ensemble binding limit',
    memberCount: 128,
    cellCount: 2 ** 18
  },
  {
    name: 'maximum cells and bins at the core ensemble binding limit',
    memberCount: 32,
    cellCount: 2 ** 20
  },
  {
    name: 'one cell above the core ensemble binding limit at maximum members',
    memberCount: 128,
    cellCount: 2 ** 18 + 1
  }
].map<KernelAuditCase>(({name, memberCount, cellCount}) => ({
  exportName: 'GPUEnsembleReliability',
  name,
  build: ({graph, view, construct}) => {
    const shape = {memberCount, cellCount, spreadBinCount: 64, probabilityBinCount: 64};
    graph.add(
      construct(GPUEnsembleReliability, {
        ...shape,
        ensemble: view('float32', memberCount * cellCount),
        observations: view('float32', cellCount),
        mask: view('uint32', cellCount),
        parameters: view('uint32', ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT),
        output: createEnsembleReliabilityOutputViews(shape, (name, format, length) =>
          view(format, length, name)
        )
      })
    );
  }
}));

export const DATAFRAME_CASES: KernelAuditCase[] = [
  ...(['mean', 'first', 'last'] as const).map(
    (duplicateObservations): KernelAuditCase => ({
      exportName: 'addStationStackRecipe',
      name: `masked fixed-period stack with ${duplicateObservations} and rolling projection`,
      build: ({graph, view}) => {
        const stationCount = 2;
        const periodCount = 256;
        const rowCount = 9;
        const slotCount = stationCount * periodCount;
        addStationStackRecipe(graph, {
          stationCount,
          stationIds: view('uint32', rowCount),
          timestamps: view('uint32x2', rowCount),
          values: view('float32', rowCount),
          mask: view('uint32', rowCount),
          temporalContext: {
            encoding: 'int64-words',
            epoch: 'unix',
            unit: 'nanosecond',
            axis: {kind: 'irregular'}
          },
          periodAxis: {kind: 'fixed', origin: (1n << 55n) - 8n, width: 8n, count: periodCount},
          duplicateObservations,
          output: {
            values: view('float32', slotCount),
            validity: view('uint32', slotCount),
            validCount: view('uint32', slotCount),
            rowSlots: view('uint32', rowCount),
            status: {invalidCount: view('uint32', 1)}
          },
          rollingMean: {
            windowLength: 128,
            values: view('float32', slotCount),
            rows: {values: view('float32', rowCount), validity: view('uint32', rowCount)}
          }
        });
      }
    })
  ),
  ...[false, true].flatMap((masked): KernelAuditCase[] => [
    {
      exportName: 'GPUStationStackLagDifference',
      name: masked ? 'dense lag and difference with mask' : 'dense lag and difference without mask',
      build: ({graph, view}) => {
        const stationCount = 2;
        const periodCount = 5;
        const slotCount = stationCount * periodCount;
        graph.add(
          new GPUStationStackLagDifference({
            stationCount,
            periodCount,
            parameters: view('uint32', GPU_STATION_STACK_LAG_PARAMETER_LENGTH),
            values: view('float32', slotCount),
            ...(masked ? {mask: view('uint32', slotCount)} : {}),
            output: {
              lag: view('float32', slotCount),
              difference: view('float32', slotCount),
              validity: view('uint32', slotCount)
            }
          })
        );
      }
    },
    {
      exportName: 'GPUStationStackToRows',
      name: masked ? 'source-row projection with mask' : 'source-row projection without mask',
      build: ({graph, view}) => {
        const slotCount = 10;
        const rowCount = 11;
        graph.add(
          new GPUStationStackToRows({
            values: view('float32', slotCount),
            rowSlots: view('uint32', rowCount),
            ...(masked ? {mask: view('uint32', slotCount)} : {}),
            output: {values: view('float32', rowCount), validity: view('uint32', rowCount)}
          })
        );
      }
    }
  ]),
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'maximum rows, predictors and updates with all ports',
    build(context) {
      context.graph.add(new GPUGlobalPoissonGLM(createGlobalPoissonGLMAuditProps(context)));
    }
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'response rows above the maximum',
    build(context) {
      context.construct(
        GPUGlobalPoissonGLM,
        createGlobalPoissonGLMAuditProps(context, GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT + 1)
      );
    }
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'predictor count above the maximum',
    build(context) {
      context.construct(GPUGlobalPoissonGLM, {
        ...createGlobalPoissonGLMAuditProps(context, 16),
        predictorCount: GPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT + 1
      });
    }
  },
  {
    exportName: 'GPUGlobalPoissonGLM',
    name: 'update budget above the maximum',
    build(context) {
      context.construct(GPUGlobalPoissonGLM, {
        ...createGlobalPoissonGLMAuditProps(context, 16),
        maximumIterations: GPU_GLOBAL_POISSON_GLM_MAXIMUM_ITERATIONS + 1
      });
    }
  },
  {
    exportName: 'GPUAreaAdjustedAccuracy',
    name: 'maximum classes and strata with both count formats and agreement evidence',
    build: ({graph, view}) => {
      const classCount = 64;
      const stratumCount = GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT;
      const classOrder = Array.from({length: classCount}, (_, classIndex) => classIndex);
      graph.add(
        new GPUAreaAdjustedAccuracy({
          strata: Array.from({length: stratumCount}, (_, stratumIndex) => ({
            classOrder,
            confusionMatrix: view(stratumIndex % 2 === 0 ? 'float32' : 'uint32', classCount ** 2),
            ...(stratumIndex < 2 && {
              status: {
                complete: view('uint32', 1),
                invalidCount: view('uint32', 1),
                validCount: view('uint32', 1)
              }
            })
          })),
          mappedAreas: view('float32', stratumCount),
          output: {
            areaProportions: view('float32', classCount ** 2),
            classProportions: view('float32x4', classCount),
            classAreas: view('float32x4', classCount),
            overallAccuracy: view('float32x4', 1),
            validity: view('uint32', 1),
            status: {
              complete: view('uint32', 1),
              invalidCount: view('uint32', 1),
              inputIncomplete: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...(['gwr', 'mgwr'] as const).map(
    (kind): KernelAuditCase => ({
      exportName: 'GPULocalRegressionPrediction',
      name: kind === 'gwr' ? 'maximum-adaptive-gwr' : 'maximum-predictor-mgwr',
      build({graph, view}) {
        const trainingRows = GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT;
        const queryRows = GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT / trainingRows;
        const predictorCount = kind === 'gwr' ? 11 : 24;
        graph.add(
          new GPULocalRegressionPrediction({
            positions: view('float32x2', trainingRows),
            predictors: view('float32', trainingRows * predictorCount),
            predictorCount,
            queryPositions: view('float32x2', queryRows),
            queryPredictors: view('float32', queryRows * predictorCount),
            gaussianCutoff: 6,
            model:
              kind === 'gwr'
                ? {
                    kind,
                    response: view('float32', trainingRows),
                    mask: view('uint32', trainingRows),
                    parameters: view(
                      'float32',
                      getGPUGeographicallyWeightedRegressionParameterLength(2)
                    ),
                    selectedBandwidth: view('float32', 2),
                    maximumNeighborCount: 128
                  }
                : {
                    kind,
                    selectedBandwidths: view('float32', predictorCount + 1),
                    partialResponses: view('float32', trainingRows * (predictorCount + 1)),
                    codes: view('uint32', trainingRows)
                  },
            output: {
              predictions: view('float32', queryRows),
              validity: view('uint32', queryRows),
              status: {approximation: view('uint32', 1), iterationLimitReached: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  ...(['slx', 'durbin', 'sdem'] as const).map(
    (kind): KernelAuditCase => ({
      exportName: 'GPUSpatialLaggedRegression',
      name: `maximum-augmented-design-${kind}`,
      build({graph, view, weights}) {
        const rowCount = 64;
        const predictorCount = 8;
        const designColumnCount = kind === 'durbin' ? 14 : 15;
        const laggedPredictorColumns = Array.from(
          {length: designColumnCount - predictorCount},
          (_, column) => column
        );
        graph.add(
          new GPUSpatialLaggedRegression({
            weights: weights(rowCount, rowCount - 1),
            predictors: view('float32', rowCount * predictorCount),
            response: view('float32', rowCount),
            predictorCount,
            laggedPredictorColumns,
            model:
              kind === 'slx'
                ? {
                    kind,
                    mask: view('uint32', rowCount),
                    output: {
                      coefficients: view('float32', designColumnCount + 1),
                      standardErrors: view('float32', designColumnCount + 1),
                      tStatistics: view('float32', designColumnCount + 1),
                      summary: view('float32', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH),
                      status: {code: view('uint32', 1)}
                    }
                  }
                : {
                    kind,
                    maximumPower: 64,
                    traceMode: 'exact',
                    output: {
                      table: view(
                        'float32',
                        (designColumnCount + 2) * GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
                      ),
                      summary: view('float32', GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH),
                      status: {code: view('uint32', 1), converged: view('uint32', 1)}
                    }
                  },
            output: {
              laggedPredictors: view('float32', rowCount * predictorCount),
              design: view('float32', rowCount * designColumnCount)
            }
          })
        );
      }
    })
  ),
  ...CALENDAR_BUCKETS_CASES,
  ...DATAFRAME_COLUMN_CASES,
  ...CLASS_BREAKS_CASES,
  ...COLOR_SCALE_CASES,
  ...SCALAR_SCALE_CASES,
  ...COLUMN_PROFILE_CASES,
  ...COMPOSITE_CASES,
  ...COLUMN_COMPONENT_CASES,
  {
    exportName: 'GPUSpatialPanelErrorRandomEffectsMaximumLikelihood',
    name: 'maximum panel and search with time-clustered covariance and CSR loss words',
    build: ({graph, view, weights}) => {
      const entityCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT;
      const periodCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT;
      const predictorCount = GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT;
      const rowCount = entityCount * periodCount;
      const coefficientCount = predictorCount + 1;
      graph.add(
        new GPUSpatialPanelErrorRandomEffectsMaximumLikelihood({
          periodCount,
          predictorCount,
          maximumIterations: GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS,
          predictors: view('float32', rowCount * predictorCount),
          response: view('float32', rowCount),
          weights: {
            ...weights(entityCount, entityCount - 1),
            status: {
              complete: view('uint32', 1),
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              candidateOverflow: view('uint32', 1)
            }
          },
          parameters: view('float32', GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH),
          output: {
            coefficients: view('float32', coefficientCount),
            summary: view('float32', GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH),
            residuals: view('float32', rowCount),
            clusteredCovariance: {
              axis: 'time',
              matrix: view('float32', coefficientCount ** 2),
              validity: view('uint32', 1)
            },
            status: {
              code: view('uint32', 1),
              converged: view('uint32', 1),
              iterationCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUDynamicSpatialPanelRegression',
    name: 'maximum rows, periods, predictors, instruments and CSR slots with loss status',
    build: ({graph, view, weights}) => {
      const periodCount = DYNAMIC_PANEL_MAXIMUM_PERIOD_COUNT;
      const predictorCount = DYNAMIC_PANEL_MAXIMUM_PREDICTOR_COUNT;
      const instrumentCount = DYNAMIC_PANEL_MAXIMUM_INSTRUMENT_COUNT;
      const rowCount = DYNAMIC_PANEL_MAXIMUM_ROW_COUNT;
      const entityCount = rowCount / periodCount;
      graph.add(
        new GPUDynamicSpatialPanelRegression({
          periodCount,
          predictorCount,
          instrumentCount,
          response: view('float32', rowCount),
          predictors: view('float32', rowCount * predictorCount),
          instruments: view('float32', rowCount * instrumentCount),
          weights: {
            ...weights(entityCount, DYNAMIC_PANEL_MAXIMUM_EDGE_CAPACITY / entityCount),
            status: {
              complete: view('uint32', 1),
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          },
          output: {
            coefficients: view('float32', predictorCount + 2),
            rowCount: view('uint32', 1),
            status: {code: view('uint32', 1), validity: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUParetoRanking',
    name: 'maximum rows, objectives and weights with mask and both peeling controls',
    build: ({graph, view}) => {
      const rowCount = GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT;
      const objectiveCount = GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT;
      const weightVectorCount = GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT;
      graph.add(
        new GPUParetoRanking({
          objectives: view('float32', rowCount * objectiveCount),
          objectiveCount,
          weightVectorCount,
          maximumIterations: 2,
          mask: view('uint32', rowCount),
          parameters: view('float32', objectiveCount * (weightVectorCount + 1)),
          output: {
            rank: view('uint32', rowCount),
            crowdingDistance: view('float32', rowCount),
            dominanceCount: view('uint32', rowCount),
            validity: view('uint32', rowCount),
            bestRows: view('uint32', weightVectorCount),
            bestFraction: view('float32', rowCount),
            status: {
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...INEQUALITY_CASES,
  ...(['paired-support-label-exchange', 'pooled-row-permutation'] as const).map(
    (model): KernelAuditCase => ({
      exportName: 'GPUSegregationChange',
      name: `three groups across two scales with ${model}`,
      build: ({graph, view}) => {
        const unitCount = 4;
        const groupCount = 3;
        const replicates = 2;
        const valueCount = getGPUSegregationChangeValueCount('global', unitCount, groupCount, 2);
        graph.add(
          new GPUSegregationChange({
            populations: [
              view('float32', unitCount * groupCount),
              view('float32', unitCount * groupCount),
              view('float32', unitCount * groupCount),
              view('float32', unitCount * groupCount)
            ],
            groupCount,
            supportId: 'four-audit-units',
            counterfactualMethod: 'supplied-audit-tables',
            scales: [
              null,
              {
                offsets: view('uint32', unitCount + 1),
                neighbors: view('uint32', 5),
                weights: view('float32', 5),
                status: {candidateOverflow: view('uint32', 1)}
              }
            ],
            parameters: view('float32', 2),
            randomization: {model, replicates, seed: view('uint32', 1)},
            output: {
              indices: view('float32', 4 * valueCount),
              validity: view('uint32', 4 * valueCount),
              decomposition: view('float32x4', valueCount),
              randomization: {
                distribution: view('float32', replicates * valueCount),
                pValue: view('float32', valueCount),
                validCount: view('uint32', valueCount),
                extremeCount: view('uint32', valueCount)
              },
              status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  ...[0, 5].map(
    (resampleCount): KernelAuditCase => ({
      exportName: 'GPUSensitivityIndices',
      name: `multi-tile Sobol with ${resampleCount} bootstrap replicates`,
      build: ({graph, view}) => {
        const baseSampleCount = 71;
        const parameterCount = 2;
        const columnCount = 2;
        const resultCount = parameterCount * columnCount;
        graph.add(
          new GPUSensitivityIndices({
            method: 'sobol',
            baseSampleCount,
            parameterCount,
            columnCount,
            resampleCount,
            modelOutputs: view('float32', baseSampleCount * (parameterCount + 2) * columnCount),
            parameters: view('uint32', 2),
            output: {
              firstOrder: view('float32', resultCount),
              totalOrder: view('float32', resultCount),
              firstOrderConfidence: view('float32', resultCount),
              totalOrderConfidence: view('float32', resultCount),
              confidenceValidity: view('uint32', resultCount),
              validity: view('uint32', resultCount),
              status: {complete: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUSensitivityIndices',
    name: 'multi-tile Morris for two parameters and two response columns',
    build: ({graph, view}) => {
      const trajectoryCount = 71;
      const parameterCount = 2;
      const columnCount = 2;
      const resultCount = parameterCount * columnCount;
      graph.add(
        new GPUSensitivityIndices({
          method: 'morris',
          trajectoryCount,
          parameterCount,
          columnCount,
          modelOutputs: view('float32', trajectoryCount * (parameterCount + 1) * columnCount),
          steps: view('sint32', trajectoryCount * parameterCount),
          parameters: view('float32', 1),
          output: {
            mu: view('float32', resultCount),
            muStar: view('float32', resultCount),
            sigma: view('float32', resultCount),
            validity: view('uint32', resultCount),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  },
  ...GROUP_STATISTICS_CASES,
  ...(['sint32', 'float32'] as const).map(
    (valueFormat): KernelAuditCase => ({
      exportName: 'GPUStreamingWindowAggregation',
      name:
        valueFormat === 'float32'
          ? 'masked float32 batches and persistent state with maximum per-group capacities'
          : 'masked batches and persistent state with maximum per-group capacities',
      build: ({graph, device, view}) => {
        const groupCount = 256;
        const batchRowCapacity = 256;
        const residentRowCapacity = 256;
        const batchLength = groupCount * batchRowCapacity;
        const residentLength = groupCount * residentRowCapacity;
        const summaryWords =
          valueFormat === 'float32'
            ? GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT
            : GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT;
        const importState = <Format extends 'uint32' | 'uint32x3'>(
          name: string,
          format: Format,
          length: number
        ) =>
          importGraphBuffer(
            graph,
            name,
            device.createBuffer({
              byteLength: length * (format === 'uint32x3' ? 12 : 4),
              usage: Buffer.STORAGE
            }),
            format,
            length
          );
        const props = {
          groupCount,
          batchRowCapacity,
          residentRowCapacity,
          temporalContext: {
            encoding: 'int64-words',
            unit: 'second',
            epoch: 'unix',
            axis: {kind: 'irregular'}
          } as const,
          timestamps: view('uint32x2', batchLength),
          batchRowCounts: view('uint32', groupCount),
          mask: view('uint32', batchLength),
          parameters: view('uint32', GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH),
          state: {
            rows: importState('state-rows', 'uint32x3', residentLength),
            summary: importState('state-summary', 'uint32', groupCount * summaryWords),
            window: importState('state-window', 'uint32', 5)
          }
        };
        const status = {
          complete: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          validity: view('uint32', 1)
        };
        const output = {
          count: view('uint32', groupCount),
          validity: view('uint32', groupCount),
          status
        };
        if (valueFormat === 'float32') {
          graph.add(
            new GPUStreamingWindowAggregation({
              ...props,
              values: view('float32', batchLength),
              output: {
                ...output,
                sum: view('float32', groupCount),
                sumOfSquares: view('float32', groupCount),
                minimum: view('float32', groupCount),
                maximum: view('float32', groupCount),
                status: {...status, sumOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
              }
            })
          );
        } else {
          graph.add(
            new GPUStreamingWindowAggregation({
              ...props,
              values: view('sint32', batchLength),
              output: {
                ...output,
                sum: view('uint32x3', groupCount),
                sumOfSquares: view('uint32x3', groupCount),
                minimum: view('sint32', groupCount),
                maximum: view('sint32', groupCount)
              }
            })
          );
        }
      }
    })
  ),
  ...[
    {
      name: 'maximum population, group count and histogram cells on the global count route',
      populationRowCount: 2 ** 24,
      batchRowCount: 2 ** 24,
      groupCount: 2 ** 20,
      binCount: 4
    },
    {
      name: 'maximum bins and histogram cells',
      populationRowCount: 2 ** 24,
      batchRowCount: 2 ** 24,
      groupCount: 2 ** 14,
      binCount: 256
    },
    {
      name: 'local group and histogram count routes at 256 keys',
      populationRowCount: 4096,
      batchRowCount: 4096,
      groupCount: 16,
      binCount: 16
    },
    {
      name: 'zero-row publication at maximum histogram cells',
      populationRowCount: 2 ** 24,
      batchRowCount: 0,
      groupCount: 2 ** 14,
      binCount: 256
    }
  ].map<KernelAuditCase>(({name, populationRowCount, batchRowCount, groupCount, binCount}) => ({
    exportName: 'GPUProgressiveAggregation',
    name,
    build: ({graph, view, construct}) => {
      const histogramCount = groupCount * binCount;
      const batchKeys = view('uint32', Math.max(1, batchRowCount));
      const batchValues = view('float32', Math.max(1, batchRowCount));
      graph.add(
        construct(GPUProgressiveAggregation, {
          populationRowCount,
          rowOrder: 'uniform-random',
          rowOffset: view('uint32', 1),
          groupCount,
          binCount,
          keys: batchRowCount
            ? batchKeys
            : graph.createDataView(batchKeys.buffer, {format: 'uint32', length: 0, byteOffset: 4}),
          values: batchRowCount
            ? batchValues
            : graph.createDataView(batchValues.buffer, {
                format: 'float32',
                length: 0,
                byteOffset: 4
              }),
          parameters: view('uint32', binCount + 2),
          state: {
            progress: view('uint32', 2),
            count: view('uint32', groupCount),
            fixedPointSum: view('uint32', groupCount * 8),
            histogram: view('uint32', histogramCount)
          },
          output: {
            rowCount: view('uint32', 1),
            coverage: view('float32', 1),
            count: view('float32', groupCount),
            sum: view('float32', groupCount),
            mean: view('float32', groupCount),
            validity: view('uint32', groupCount),
            countErrorBound: view('float32', groupCount),
            sumErrorBound: view('float32', groupCount),
            meanErrorBound: view('float32', groupCount),
            histogram: view('float32', histogramCount),
            histogramErrorBound: view('float32', histogramCount),
            status: {
              complete: view('uint32', 1),
              approximation: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          }
        })
      );
    }
  })),
  {
    exportName: 'GPUMinimumCountSuppression',
    name: 'maximum-binding float publication with every evidence port',
    build: ({graph, view, construct}) => {
      const contributionCount = 520;
      const groupCount = 8;
      graph.add(
        construct(GPUMinimumCountSuppression, {
          values: view('float32', groupCount),
          groupRows: view('uint32', contributionCount),
          personIds: view('uint32', contributionCount),
          mask: view('uint32', contributionCount),
          aggregateValidity: view('uint32', groupCount),
          geometryMask: view('uint32', groupCount),
          parameters: view('uint32', 1),
          sourceStatus: {
            count: view('uint32', 1),
            complete: view('uint32', 1),
            overflow: view('uint32', 1),
            candidateOverflow: view('uint32', 1),
            pairOverflow: view('uint32', 1),
            sumOverflow: view('uint32', 1)
          },
          sourceOverflowPolicy: 'retain-exact-rows',
          output: {
            values: view('float32', groupCount),
            validity: view('uint32', groupCount),
            rowStatus: view('uint32', groupCount),
            status: {
              complete: view('uint32', 1),
              invalidCount: view('uint32', 1),
              overflow: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPermutationImportance',
    name: 'blocked radix permutations with a linear predictor and repeated MSE',
    build: ({graph, view}) => {
      const rowCount = 263;
      const featureCount = 2;
      graph.add(
        new GPUPermutationImportance({
          rowCount,
          featureCount,
          repeatCount: 2,
          metric: 'mse',
          features: view('float32', rowCount * featureCount),
          targets: view('float32', rowCount),
          blockIds: view('uint32', rowCount),
          parameters: view('uint32', 2),
          predictor: createLinearPermutationImportancePredictor({
            coefficients: view('float32', featureCount),
            intercept: view('float32', 1)
          }),
          output: {
            baselineScore: view('float32', 1),
            mean: view('float32', featureCount),
            standardDeviation: view('float32', featureCount),
            validity: view('uint32', featureCount),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  },
  ...(['explicit', 'seeded'] as const).map(
    (route): KernelAuditCase => ({
      exportName: 'GPUForestTraining',
      name: `${route} bootstrap with nonterminal and terminal 32-class histograms`,
      build: ({graph, view}) => {
        const rowCount = 131072;
        const featureCount = 32;
        const binCount = 32;
        const outputCount = 32;
        const treeCount = 32;
        const maximumDepth = 2;
        const bootstrapRowCount = 2048;
        const nodeCount = treeCount * (2 ** (maximumDepth + 1) - 1);
        const bootstrap =
          route === 'explicit'
            ? {bootstrapRows: view('uint32', treeCount * bootstrapRowCount)}
            : {parameters: view('uint32', 2)};
        graph.add(
          new GPUForestTraining({
            rowCount,
            featureCount,
            binCount,
            outputCount,
            treeCount,
            maximumDepth,
            bootstrapRowCount,
            featureBins: view('uint32', rowCount * featureCount),
            binEdges:
              route === 'explicit' ? view('float32', featureCount * (binCount - 1)) : undefined,
            labels: view('uint32', rowCount),
            ...bootstrap,
            output: {
              nodes: view('uint32', nodeCount * 6),
              trees: view('uint32', treeCount * 4),
              leafValues: view('float32', nodeCount * outputCount),
              parameters: view('float32', outputCount + 1),
              status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  ...(
    [
      {
        name: 'weighted raster bitonic with both validity views, common mask and maximum classes',
        route: 'raster',
        rowCount: 16,
        classCount: GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT
      },
      {
        name: 'weighted radix with 16 classes',
        route: 'weighted-columns',
        rowCount: 519,
        classCount: 16
      },
      {
        name: 'unweighted histogram at the row and class caps',
        route: 'columns',
        rowCount: GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_ROW_COUNT,
        classCount: GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT
      },
      {name: 'empty columns', route: 'columns', rowCount: 0, classCount: 3}
    ] as const
  ).map(
    ({name, route, rowCount, classCount}): KernelAuditCase => ({
      exportName: 'GPUClassificationAgreement',
      name,
      build: ({graph, view}) => {
        const reference = view('uint32', rowCount);
        const prediction = view('float32', rowCount);
        const classOrder = Array.from({length: classCount}, (_, label) => label);
        const output = {
          confusionMatrix: view('float32', classCount ** 2),
          support: view('float32', classCount),
          precision: view('float32', classCount),
          recall: view('float32', classCount),
          f1: view('float32', classCount),
          intersectionOverUnion: view('float32', classCount),
          validity: view('uint32', classCount),
          overallAccuracy: view('float32', 1),
          kappa: view('float32', 1),
          status: {
            validCount: view('uint32', 1),
            invalidCount: view('uint32', 1),
            complete: view('uint32', 1),
            code: view('uint32', 1)
          }
        };
        graph.add(
          new GPUClassificationAgreement({
            classOrder,
            output,
            ...(route === 'raster'
              ? {
                  rasterPair: {
                    grid: {
                      width: 4,
                      height: 4,
                      affine: [30, 3, 500, 4, -25, 1000],
                      pixelInterpretation: 'area'
                    },
                    referenceBand: {
                      id: 'reference',
                      format: 'uint32',
                      storage: {kind: 'buffer', values: reference},
                      validity: view('uint32', rowCount),
                      noDataValue: 0xffffffff
                    },
                    predictedBand: {
                      id: 'prediction',
                      format: 'float32',
                      storage: {kind: 'buffer', values: prediction},
                      validity: view('uint32', rowCount),
                      noDataValue: -999
                    }
                  },
                  mask: view('uint32', rowCount),
                  weights: view('float32', rowCount)
                }
              : {
                  columns: {
                    referenceLabels: {values: reference},
                    predictedLabels: {values: prediction}
                  },
                  weights: route === 'weighted-columns' ? view('float32', rowCount) : undefined
                })
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUEnsembleFold',
    name: 'reset, masked fold and finalize with maximum bins, thresholds and percentiles',
    build: ({graph, device, view, construct}) => {
      const configuration = {
        cellCount: 1,
        maximumIterations: 65535,
        binCount: 64,
        thresholdCount: 16
      };
      const lengths = getGPUEnsembleFoldStateLengths(configuration);
      const importWords = (name: string, words: Uint32Array) =>
        importGraphBuffer(
          graph,
          name,
          device.createBuffer({data: words, usage: Buffer.STORAGE | Buffer.COPY_DST}),
          'uint32',
          words.length
        );
      const state = {
        moments: importWords('ensemble-moments', new Uint32Array(lengths.moments)),
        histogram: importWords('ensemble-histogram', new Uint32Array(lengths.histogram)),
        exceedanceCounts: importWords('ensemble-counts', new Uint32Array(lengths.exceedanceCounts)),
        control: importWords('ensemble-control', new Uint32Array(lengths.control)),
        parameters: importWords('ensemble-settings', new Uint32Array(lengths.parameters))
      };
      const thresholds = Array.from({length: 16}, (_, index) => ({
        name: `level-${index}`,
        value: index
      }));
      const parameters = importWords(
        'reset-settings',
        getGPUEnsembleFoldParameterValues(configuration, {
          histogramRange: [0, 16],
          momentUnitExponent: -8,
          thresholds
        })
      );
      const percentileParameters = importWords(
        'percentile-queries',
        getGPUEnsembleFoldPercentileValues(Array.from({length: 16}, (_, index) => index / 15))
      );
      graph.add(
        construct(GPUEnsembleFold, {
          id: 'ensemble-reset',
          phase: 'reset',
          configuration,
          state,
          parameters
        })
      );
      graph.add(
        construct(GPUEnsembleFold, {
          id: 'ensemble-fold',
          phase: 'fold',
          configuration,
          state,
          values: view('float32', 1),
          mask: view('uint32', 1)
        })
      );
      graph.add(
        construct(GPUEnsembleFold, {
          id: 'ensemble-finalize',
          phase: 'finalize',
          configuration,
          state,
          percentileParameters,
          output: {
            validCount: view('uint32', 1),
            validity: view('uint32', 1),
            minimum: view('float32', 1),
            maximum: view('float32', 1),
            mean: view('float32', 1),
            variance: view('float32', 1),
            standardDeviation: view('float32', 1),
            exceedanceProbability: view('float32', 16),
            percentiles: view('float32', 16),
            status: {
              complete: view('uint32', 1),
              approximation: view('uint32', 1),
              iterationCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...ENSEMBLE_RELIABILITY_CASES,
  {
    exportName: 'GPUSpatialInteractionGLM',
    name: 'eight covariates with offset and pair state across two Fisher reduction levels',
    build: ({graph, view}) => {
      const pairCount = 257;
      const covariateCount = GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_COVARIATE_COUNT;
      const coefficientCount = covariateCount + 1;
      graph.add(
        new GPUSpatialInteractionGLM({
          family: 'negative-binomial',
          flows: view('float32', pairCount),
          covariateCount,
          covariates: view('float32', pairCount * covariateCount),
          offset: view('float32', pairCount),
          pairState: view('uint32', pairCount),
          parameters: view('float32', GPU_SPATIAL_INTERACTION_GLM_PARAMETER_COUNT),
          maximumIterations: 1,
          output: {
            predictions: view('float32', pairCount),
            coefficients: view('float32', coefficientCount),
            coefficientStandardErrors: view('float32', coefficientCount),
            validity: view('uint32', 1),
            status: {
              validCount: view('uint32', 1),
              invalidCount: view('uint32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...KEY_JOIN_CASES,
  {
    exportName: 'GPUAsOfJoin',
    name: 'grouped Int64 join with all ports at the timestamp binding limit',
    build: ({graph, view, maximumRows}) => {
      const rowCount = maximumRows(8);
      graph.add(
        new GPUAsOfJoin({
          leftTimestamps: view('uint32x2', rowCount),
          rightTimestamps: view('uint32x2', rowCount),
          leftGroupIds: view('uint32', rowCount),
          rightGroupIds: view('uint32', rowCount),
          leftMask: view('uint32', rowCount),
          rightMask: view('uint32', rowCount),
          leftSourceIds: view('uint32', rowCount),
          rightSourceIds: view('uint32', rowCount),
          parameters: view('uint32', 2),
          output: {
            rightRows: view('uint32', rowCount),
            validity: view('uint32', rowCount),
            leftIds: view('uint32', rowCount),
            rightIds: view('uint32', rowCount),
            status: {count: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUIntervalOverlapJoin',
    name: 'two Int64 tables, both masks and identity routes at their binding limits',
    build: ({device, graph, view, maximumRows}) => {
      const rowCount = Math.min(
        INTERVAL_OVERLAP_JOIN_MAXIMUM_ROW_COUNT,
        maximumRows(8),
        Math.floor(device.limits.maxBufferSize / 8)
      );
      const pairCapacity = Math.min(
        INTERVAL_OVERLAP_JOIN_MAXIMUM_PAIR_CAPACITY,
        maximumRows(4),
        Math.floor(device.limits.maxBufferSize / 4)
      );
      graph.add(
        new GPUIntervalOverlapJoin({
          leftStarts: view('uint32x2', rowCount),
          leftEnds: view('uint32x2', rowCount),
          rightStarts: view('uint32x2', rowCount),
          rightEnds: view('uint32x2', rowCount),
          temporalContext: {
            encoding: 'int64-words',
            epoch: 'unix',
            unit: 'nanosecond',
            axis: {kind: 'irregular'}
          },
          leftMask: view('uint32', rowCount),
          rightMask: view('uint32', rowCount),
          leftSourceIds: view('uint32', rowCount),
          rightSourceIds: view('uint32', rowCount),
          output: {
            leftRows: view('uint32', pairCapacity),
            rightRows: view('uint32', pairCapacity),
            leftIds: view('uint32', pairCapacity),
            rightIds: view('uint32', pairCapacity),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              complete: view('uint32', 1),
              maskedCount: view('uint32', 1),
              emptyCount: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPartitionWindows',
    name: '300 signed Int64 rows with both validity inputs and all outputs',
    build: ({graph, view}) => {
      const rowCount = 300;
      graph.add(
        new GPUPartitionWindows({
          partitionIds: view('uint32', rowCount),
          timestamps: view('uint32x2', rowCount),
          timestampValidity: view('uint32', rowCount),
          values: view('float32', rowCount),
          observationValidity: view('uint32', rowCount),
          temporalContext: {
            encoding: 'int64-words',
            epoch: 'unix',
            unit: 'second',
            axis: {kind: 'irregular'}
          },
          parameters: view('uint32', 2),
          output: {
            rank: view('uint32', rowCount),
            lag: view('float32', rowCount),
            lead: view('float32', rowCount),
            sum: view('float32', rowCount),
            validity: view('uint32x3', rowCount),
            status: {count: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'maximum row tree and iteration budget at the sweep limit',
    build: ({graph, view}) => {
      graph.add(
        new GPUEmbeddingMixture(
          createEmbeddingMixtureAuditProps(
            view,
            GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT,
            GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS,
            2
          )
        )
      );
    }
  },
  {
    exportName: 'GPUEmbeddingMixture',
    name: 'maximum private component array at the sweep limit',
    build: ({graph, view}) => {
      graph.add(
        new GPUEmbeddingMixture(
          createEmbeddingMixtureAuditProps(
            view,
            8192,
            GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS,
            GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT
          )
        )
      );
    }
  },
  ...[
    {
      name: 'row count above the maximum',
      shape: {rowCount: GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT + 1}
    },
    {
      name: 'dimensions above the maximum',
      shape: {dimensions: GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS + 1}
    },
    {
      name: 'component count above the maximum',
      shape: {componentCount: GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT + 1}
    },
    {
      name: 'iteration budget above the maximum',
      shape: {maximumIterations: GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS + 1}
    },
    {
      name: 'sweep terms above the maximum',
      shape: {
        rowCount: 8193,
        dimensions: GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS,
        componentCount: GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT
      }
    }
  ].map(
    ({name, shape}): KernelAuditCase => ({
      exportName: 'GPUEmbeddingMixture',
      name,
      build: ({construct, view}) => {
        construct(GPUEmbeddingMixture, {
          ...createEmbeddingMixtureAuditProps(view, 1, 1, 1),
          ...shape
        });
      }
    })
  ),
  ...withPairRowCount(VARIOGRAM_CASES, 0),
  ...withPairRowCount(CORRELOGRAM_CASES, 0),
  ...withPairRowCount(RIPLEY_CASES, 0),
  ...withPairRowCount(ENVELOPE_CASES, 0),
  ...withPairRowCount(POINT_PATTERN_CASES, 0),
  ...withPairRowCount(DISTANCE_FUNCTIONS_CASES, 0),
  ...TEMPORAL_REDUCTION_CASES,
  ...TIME_WINDOW_FILTER_CASES,
  ...PAIR_ABOVE_MAXIMUM_CASES
];

import {GPUStudyWindowPreparation} from '../../../src/gpu-spatial-analysis/study-window/gpu-study-window-preparation';

// Polygon consumers keep the default eight-storage-binding budget with every optional output.
DATAFRAME_CASES.push(
  ...(['GPURipley', 'GPUVariogram', 'GPUSpatialCorrelogram'] as const).map(
    (exportName): KernelAuditCase => ({
      exportName,
      name: 'polygon study window, every output',
      build: ({graph, view, construct}) => {
        const studyWindow = new GPUStudyWindowPreparation({
          positions: view('float32x2', 12),
          featureOffsets: view('uint32', 2),
          polygonOffsets: view('uint32', 2),
          ringOffsets: view('uint32', 3),
          samplingGrid: [8, 8]
        });
        graph.add(studyWindow);
        const common = {
          positions: view('float32x2', ROWS),
          mask: view('uint32', ROWS),
          parameters: view('float32', 8),
          gridSize: [16, 16] as const,
          studyWindow
        };
        if (exportName === 'GPURipley') {
          graph.add(
            construct(GPURipley, {
              ...common,
              radiusCount: 256,
              output: {
                k: view('float32', 256),
                l: view('float32', 256),
                lMinusR: view('float32', 256),
                pairCorrelation: view('float32', 256),
                pairCounts: view('uint32', 256),
                radii: view('float32', 256)
              }
            })
          );
        } else if (exportName === 'GPUVariogram') {
          graph.add(
            construct(GPUVariogram, {
              ...common,
              values: view('float32', ROWS),
              lagCount: 409,
              output: {
                semivariances: view('float32', 409),
                pairCounts: view('uint32', 409),
                meanDistances: view('float32', 409),
                robustSemivariances: view('float32', 409),
                statistics: view('float32', GPU_VARIOGRAM_STATISTICS_LENGTH),
                status: {overflow: view('uint32', 1)}
              }
            })
          );
        } else {
          graph.add(
            construct(GPUSpatialCorrelogram, {
              ...common,
              values: view('float32', ROWS),
              bandCount: 64,
              output: {
                moransI: view('float32', 64),
                zScores: view('float32', 64),
                pValues: view('float32', 64),
                expectedI: view('float32', 64),
                varianceI: view('float32', 64),
                pairCounts: view('uint32', 64),
                peakBands: view('uint32', 2),
                statistics: view('float32', GPU_SPATIAL_CORRELOGRAM_STATISTICS_LENGTH),
                status: {overflow: view('uint32', 1)}
              }
            })
          );
        }
      }
    })
  )
);

DATAFRAME_CASES.push({
  exportName: 'GPUPointPatternIndices',
  name: 'polygon guard and quadrats, every output',
  build: ({graph, view, construct}) => {
    const studyWindow = new GPUStudyWindowPreparation({
      positions: view('float32x2', 12),
      featureOffsets: view('uint32', 2),
      polygonOffsets: view('uint32', 2),
      ringOffsets: view('uint32', 3),
      samplingGrid: [8, 8]
    });
    graph.add(studyWindow);
    graph.add(
      construct(GPUPointPatternIndices, {
        studyWindow,
        positions: view('float32x2', ROWS),
        mask: view('uint32', ROWS),
        parameters: view('float32', 8),
        gridSize: [16, 16],
        quadratGrid: [16, 16],
        output: {
          nearestNeighborDistances: view('float32', ROWS),
          nearestNeighborIds: view('uint32', ROWS),
          clarkEvans: view('float32', 7),
          quadratCounts: view('uint32', 256),
          quadratAreas: view('float32', 256),
          quadratStatistics: view('float32', 7)
        }
      })
    );
  }
});

DATAFRAME_CASES.push(
  ...(['GPURipleyEnvelope', 'GPURipleyDistanceFunctions'] as const).map(
    (exportName): KernelAuditCase => ({
      exportName,
      name: 'polygon window, every output and maximum radius count',
      build: ({graph, view, construct}) => {
        const studyWindow = new GPUStudyWindowPreparation({
          positions: view('float32x2', 12),
          featureOffsets: view('uint32', 2),
          polygonOffsets: view('uint32', 2),
          ringOffsets: view('uint32', 3),
          samplingGrid: [8, 8]
        });
        graph.add(studyWindow);
        const common = {
          positions: view('float32x2', ROWS),
          parameters: view('float32', 8),
          mask: view('uint32', ROWS),
          gridSize: [16, 16] as const,
          radiusCount: 256,
          studyWindow
        };
        if (exportName === 'GPURipleyEnvelope') {
          graph.add(
            construct(GPURipleyEnvelope, {
              ...common,
              simulationCount: 2,
              maximumAttempts: 256,
              observedK: view('float32', 256),
              output: {
                lower: view('float32', 256),
                upper: view('float32', 256),
                globalLower: view('float32', 256),
                globalUpper: view('float32', 256),
                theoretical: view('float32', 256),
                statistics: view('float32', 6),
                unplacedCount: view('uint32', 1)
              }
            })
          );
        } else {
          graph.add(
            construct(GPURipleyDistanceFunctions, {
              ...common,
              referenceGrid: [17, 19],
              output: {
                g: view('float32', 256),
                f: view('float32', 256),
                j: view('float32', 256),
                radii: view('float32', 256)
              }
            })
          );
        }
      }
    })
  )
);
