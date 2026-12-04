// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addRegressionKrigingRecipe,
  GPULocalKriging,
  GPUIndicatorKriging,
  GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT,
  GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT,
  GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH,
  GPUKrigingVarianceReduction,
  GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
  GPUKrigingMutualInformation,
  GPULocalRBF,
  GPUGlobalRBF,
  GPU_GLOBAL_RBF_MAXIMUM_ITERATIONS,
  GPU_GLOBAL_RBF_MAXIMUM_SAMPLE_COUNT,
  GPU_GLOBAL_RBF_PARAMETER_LENGTH,
  GPUGlobalKriging,
  GPU_GLOBAL_KRIGING_MAXIMUM_ITERATIONS,
  GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY,
  GPU_GLOBAL_KRIGING_MAXIMUM_QUERY_COUNT,
  GPU_GLOBAL_KRIGING_MAXIMUM_SAMPLE_COUNT,
  GPU_GLOBAL_KRIGING_PARAMETER_LENGTH,
  GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT,
  GPU_LOCAL_RBF_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT,
  GPU_LOCAL_RBF_MAXIMUM_NEIGHBOR_COUNT,
  GPUNaturalNeighbor,
  GPUTINGrid,
  GPU_TIN_GRID_MAXIMUM_CELL_COUNT,
  GPU_TIN_GRID_MAXIMUM_POINT_COUNT,
  GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT,
  GPU_TIN_GRID_PARAMETER_LENGTH,
  GPUConditionalGaussianSimulation
} from '../../../src/gpu-spatial-analysis/index';
import {GPU_SPACE_TIME_KRIGING_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-interpolation/prediction-covariance';
import {GPUSpaceTimeKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-space-time-kriging';
import {getGPULocalKrigingParameterLength} from '../../../src/gpu-spatial-analysis/spatial-interpolation/prediction-covariance';
import {GPUVariogramModelFit} from '@luma-contributors/analysis/dataframe-analysis';
import {GPU_VARIOGRAM_PARAMETER_LENGTH} from '../../../src/dataframe-analysis/pair-statistics/variogram-parameters';
import {GAUSSIAN_RANDOM_FIELD_KERNEL_CASES} from './cases-gaussian-random-field';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const COVARIANCE = {model: 'exponential' as const, range: 1, sill: 1};

function makeIndicatorKrigingAuditProps(
  {view}: KernelAuditContext,
  {
    thresholdCount = GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT,
    neighborCount = GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT
  } = {}
) {
  const sampleCount = GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT + 1;
  const queryCount = 33;
  const outputLength = queryCount * thresholdCount;
  return {
    positions: view('float32x2', sampleCount),
    observations: view('float32', sampleCount),
    mask: view('uint32', sampleCount),
    queries: view('float32x2', queryCount),
    thresholds: Array.from({length: thresholdCount}, (_, thresholdIndex) => thresholdIndex),
    covariance: Array.from({length: thresholdCount}, () => COVARIANCE),
    neighborCount,
    output: {
      rawProbabilities: view('float32', outputLength),
      values: view('float32', outputLength),
      validity: view('uint32', outputLength)
    }
  };
}

function addTinGridAuditCase(
  {graph, view, buffer}: KernelAuditContext,
  {
    pointCount,
    triangleCapacity,
    width,
    height,
    optionalSourceStatus = false
  }: {
    pointCount: number;
    triangleCapacity: number;
    width: number;
    height: number;
    optionalSourceStatus?: boolean;
  }
): void {
  const scalar = () => view('uint32', 1);
  const triangles = triangleCapacity
    ? view('uint32x3', triangleCapacity)
    : graph.createDataView(buffer(12), {format: 'uint32x3', length: 0, byteOffset: 12});
  graph.add(
    new GPUTINGrid({
      grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
      parameters: view('float32', GPU_TIN_GRID_PARAMETER_LENGTH),
      positions: view('float32x2', pointCount),
      values: view('float32', pointCount),
      triangulation: {
        triangles,
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          invalidCount: scalar(),
          converged: scalar(),
          iterationLimitReached: scalar(),
          ...(optionalSourceStatus
            ? {
                approximation: scalar(),
                candidateOverflow: scalar(),
                unresolvedCount: scalar(),
                complete: scalar()
              }
            : {})
        }
      },
      output: {
        values: view('float32', width * height),
        validity: view('uint32', width * height),
        status: {
          complete: scalar(),
          inputIncomplete: scalar(),
          invalidCount: scalar(),
          unresolvedCount: scalar()
        }
      }
    })
  );
}

function makeKrigingMutualInformationAuditProps(
  {view}: KernelAuditContext,
  {
    observationCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
    candidateCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
    targetCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT,
    maximumIterations = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS
  } = {}
) {
  return {
    observationPositions: view('float32x2', observationCount),
    candidatePositions: view('float32x2', candidateCount),
    targetPositions: view('float32x2', targetCount),
    parameters: view('float32', GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH),
    maximumIterations,
    output: {
      mutualInformation: view('float32', candidateCount),
      selectedCandidateRows: view('uint32', maximumIterations),
      selectedMutualInformation: view('float32', maximumIterations),
      validity: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}
function makeKrigingVarianceReductionAuditProps(
  {view}: KernelAuditContext,
  {
    observationCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
    candidateCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
    targetCount = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT,
    maximumIterations = GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS
  } = {}
) {
  return {
    observationPositions: view('float32x2', observationCount),
    candidatePositions: view('float32x2', candidateCount),
    targetPositions: view('float32x2', targetCount),
    parameters: view('float32', GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH),
    maximumIterations,
    output: {
      varianceReduction: view('float32', candidateCount),
      selectedCandidateRows: view('uint32', maximumIterations),
      selectedVarianceReduction: view('float32', maximumIterations),
      validity: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

/** Maximal option combinations, including all optional output bindings and bounded private arrays. */
export const COVERAGE_INTERPOLATION_KERNEL_CASES: KernelAuditCase[] = [
  ...GAUSSIAN_RANDOM_FIELD_KERNEL_CASES,
  {
    exportName: 'GPUIndicatorKriging',
    name: 'maximum thresholds and neighbors on the automatic grid route with mask and all outputs',
    build(context) {
      context.graph.add(new GPUIndicatorKriging(makeIndicatorKrigingAuditProps(context)));
    }
  },
  ...(
    [
      ['threshold count above the maximum', {thresholdCount: 16}],
      ['neighbor count above the maximum', {neighborCount: 33}]
    ] as const
  ).map(
    ([name, dimensions]) =>
      ({
        exportName: 'GPUIndicatorKriging',
        name,
        build(context) {
          context.construct(
            GPUIndicatorKriging,
            makeIndicatorKrigingAuditProps(context, dimensions)
          );
        }
      }) satisfies KernelAuditCase
  ),
  {
    exportName: 'GPUTINGrid',
    name: 'maximum point, triangle and raster capacities with eight-binding point location',
    build(context) {
      addTinGridAuditCase(context, {
        pointCount: GPU_TIN_GRID_MAXIMUM_POINT_COUNT,
        triangleCapacity: GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT,
        width: 2048,
        height: GPU_TIN_GRID_MAXIMUM_CELL_COUNT / 2048
      });
    }
  },
  {
    exportName: 'GPUTINGrid',
    name: 'level-wise triangle BVH with all optional source status views',
    build(context) {
      addTinGridAuditCase(context, {
        pointCount: 5,
        triangleCapacity: 129,
        width: 6,
        height: 6,
        optionalSourceStatus: true
      });
    }
  },
  {
    exportName: 'GPUTINGrid',
    name: 'zero triangle capacity without a BVH',
    build(context) {
      addTinGridAuditCase(context, {pointCount: 5, triangleCapacity: 0, width: 6, height: 6});
    }
  },
  {
    exportName: 'GPUKrigingMutualInformation',
    name: 'maximum observation, candidate, target and pick bounds',
    build(context) {
      context.graph.add(
        new GPUKrigingMutualInformation(makeKrigingMutualInformationAuditProps(context))
      );
    }
  },
  ...(
    [
      ['observation count above the maximum', {observationCount: 33}],
      ['candidate count above the maximum', {candidateCount: 129}],
      ['target count above the maximum', {targetCount: 257}],
      ['pick budget above the maximum', {maximumIterations: 33}]
    ] as const
  ).map(
    ([name, dimensions]) =>
      ({
        exportName: 'GPUKrigingMutualInformation',
        name,
        build(context) {
          context.construct(
            GPUKrigingMutualInformation,
            makeKrigingMutualInformationAuditProps(context, dimensions)
          );
        }
      }) satisfies KernelAuditCase
  ),
  {
    exportName: 'GPUKrigingVarianceReduction',
    name: 'maximum observation, candidate, target and pick bounds',
    build(context) {
      context.graph.add(
        new GPUKrigingVarianceReduction(makeKrigingVarianceReductionAuditProps(context))
      );
    }
  },
  ...(
    [
      ['observation count above the maximum', {observationCount: 33}],
      ['candidate count above the maximum', {candidateCount: 129}],
      ['target count above the maximum', {targetCount: 257}],
      ['pick budget above the maximum', {maximumIterations: 33}]
    ] as const
  ).map(
    ([name, dimensions]) =>
      ({
        exportName: 'GPUKrigingVarianceReduction',
        name,
        build(context) {
          context.construct(
            GPUKrigingVarianceReduction,
            makeKrigingVarianceReductionAuditProps(context, dimensions)
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['simple', 'ordinary', 'universal', 'external-drift', 'co-kriging'] as const).map(
    mode =>
      ({
        exportName: 'GPULocalKriging',
        name: `maximum-neighborhood-and-support-${mode}`,
        build({graph, view}) {
          graph.add(
            new GPULocalKriging({
              positions: view('float32x2', 16),
              observations: view('float32x4', 16),
              supports: view('float32x2', 256),
              neighborCount: 16,
              supportCount: 16,
              mode,
              covariance: COVARIANCE,
              sampleDrift: view('float32x4', 16),
              queryDrift: view('float32x4', 16),
              driftCount: 4,
              coregionalization: [1, 0, 0.4, 0.8],
              output: {
                values: view('float32x4', 16),
                status: view('uint32', 16),
                weights: view('float32', 256)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['simple', 'ordinary', 'universal', 'external-drift', 'co-kriging'] as const).map(
    mode =>
      ({
        exportName: 'GPULocalKriging',
        name: `per-frame-parameters-${mode}`,
        build({graph, view}) {
          const isCoKriging = mode === 'co-kriging';
          graph.add(
            new GPULocalKriging({
              positions: view('float32x2', 16),
              observations: view('float32x4', 16),
              supports: view('float32x2', 16),
              neighborCount: 16,
              mode,
              parameters: view(
                'float32',
                getGPULocalKrigingParameterLength(isCoKriging ? 4 : 1, isCoKriging ? 4 : 1)
              ),
              covarianceStructureCount: isCoKriging ? 4 : undefined,
              variableCount: isCoKriging ? 4 : undefined,
              sampleDrift: view('float32x4', 16),
              queryDrift: view('float32x4', 16),
              driftCount: 4,
              output: {
                values: view('float32x4', 16),
                status: view('uint32', 16)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['simple', 'external-drift', 'co-kriging'] as const).map(
    mode =>
      ({
        exportName: 'GPULocalKriging',
        name: `grid-sample-index-${mode}`,
        build({graph, view}) {
          graph.add(
            new GPULocalKriging({
              positions: view('float32x2', 16),
              observations: view('float32x4', 16),
              supports: view('float32x4', 64),
              neighborCount: 32,
              supportCount: 4,
              sampleIndex: 'grid',
              mode,
              covariance: COVARIANCE,
              sampleDrift: view('float32', 16 * 8),
              queryDrift: view('float32', 16 * 8),
              driftCount: 8,
              coregionalization: [1, 0, 0.4, 0.8],
              // External drift with weights would need a ninth storage binding.
              output: {
                values: view('float32x4', 16),
                status: view('uint32', 16),
                ...(mode === 'external-drift' ? {} : {weights: view('float32', 16 * 32)})
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['metric', 'octant', 'staged'] as const).flatMap(neighborSearch =>
    (['simple', 'ordinary'] as const).map(
      mode =>
        ({
          exportName: 'GPUSpaceTimeKriging',
          name: `maximum-neighborhood-${neighborSearch}-${mode}`,
          build({graph, view}) {
            graph.add(
              new GPUSpaceTimeKriging({
                temporalContext: {
                  unit: 'second',
                  epoch: 0n,
                  encoding: 'float32-relative',
                  axis: {kind: 'irregular'}
                },
                positions: view('float32x2', 64),
                times: view('float32', 64),
                observations: view('float32x4', 64),
                queries: view('float32x2', 16),
                queryTimes: view('float32', 16),
                mode,
                neighborCount: 32,
                neighborSearch,
                neighborsPerOctant: 8,
                stagedCandidateCount: 64,
                parameters: view('float32', GPU_SPACE_TIME_KRIGING_PARAMETER_LENGTH),
                output: {values: view('float32x4', 16), status: view('uint32', 16)}
              })
            );
          }
        }) satisfies KernelAuditCase
    )
  ),
  ...([0.5, 1.5, 2.5] as const).map(
    smoothness =>
      ({
        exportName: 'GPULocalKriging',
        name: `matern-${smoothness}`,
        build({graph, view}) {
          graph.add(
            new GPULocalKriging({
              positions: view('float32x2', 16),
              observations: view('float32x4', 16),
              supports: view('float32x2', 16),
              neighborCount: 16,
              mode: 'ordinary',
              covariance: {model: 'matern', smoothness, range: 1, sill: 1},
              output: {
                values: view('float32x4', 16),
                status: view('uint32', 16),
                weights: view('float32', 256)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['thin-plate-spline', 'cubic', 'gaussian', 'linear'] as const).map(
    kernel =>
      ({
        exportName: 'GPULocalRBF',
        name: `maximum-neighborhood-affine-${kernel}`,
        build({graph, view}) {
          graph.add(
            new GPULocalRBF({
              positions: view('float32x2', 16),
              values: view('float32', 16),
              queries: view('float32x2', 16),
              neighborCount: 16,
              degree: 1,
              kernel,
              output: {values: view('float32x4', 16), status: view('uint32', 16)}
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  {
    exportName: 'GPUNaturalNeighbor',
    name: 'maximum-samples-and-vertices-with-weights',
    build({graph, view}) {
      graph.add(
        new GPUNaturalNeighbor({
          positions: view('float32x2', 32),
          values: view('float32', 32),
          queries: view('float32x2', 16),
          maximumVertexCount: 64,
          output: {
            values: view('float32x4', 16),
            status: view('uint32', 16),
            weights: view('float32', 512)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUConditionalGaussianSimulation',
    name: 'small-conditioning-and-joint-query-sites',
    build({graph, view}) {
      graph.add(
        new GPUConditionalGaussianSimulation({
          positions: view('float32x2', 16),
          observations: view('float32x4', 16),
          queries: view('float32x2', 16),
          covariance: COVARIANCE,
          seed: 1,
          replicateCount: 128,
          output: {
            values: view('float32', 2048),
            moments: view('float32x2', 16),
            status: view('uint32', 128)
          }
        })
      );
    }
  },
  ...(['none', 'pairs', 'cressie'] as const).map(
    weighting =>
      ({
        exportName: 'GPUVariogramModelFit',
        name: `maximum-range-search-${weighting}`,
        build({graph, view}) {
          graph.add(
            new GPUVariogramModelFit({
              distances: view('float32', 256),
              semivariances: view('float32', 256),
              pairCounts: view('uint32', 256),
              rangeSteps: 1024,
              maximumIterations: 64,
              weighting,
              output: {
                parameters: view('float32x4', 3),
                diagnostics: view('float32x4', 3),
                status: view('uint32', 3)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  )
];

COVERAGE_INTERPOLATION_KERNEL_CASES.push(
  {
    exportName: 'addRegressionKrigingRecipe',
    name: 'masked affine trend and all outputs, with eight-binding lookup and publication',
    build({graph, view}) {
      const sampleCount = 40;
      const queryCount = 8;
      addRegressionKrigingRecipe(graph, {
        positions: view('float32x2', sampleCount),
        queries: view('float32x2', queryCount),
        predictors: view('float32', sampleCount),
        queryPredictors: view('float32', queryCount),
        observations: view('float32', sampleCount),
        mask: view('uint32', sampleCount),
        predictorCount: 1,
        covariance: view('float32', GPU_VARIOGRAM_PARAMETER_LENGTH),
        gridSize: [8, 8],
        lagCount: 512,
        rangeSteps: 1024,
        maximumIterations: 64,
        neighborCount: 32,
        output: {
          values: view('float32', queryCount),
          variance: view('float32', queryCount),
          validity: view('uint32', queryCount),
          fittedVariogram: view('float32x4', 1),
          status: {code: view('uint32', 1)}
        }
      });
    }
  },
  {
    exportName: 'GPUGlobalRBF',
    name: 'maximum dense sample and PCG budgets with all outputs',
    build({graph, view}) {
      const sampleCount = GPU_GLOBAL_RBF_MAXIMUM_SAMPLE_COUNT;
      const queryCount = 128;
      graph.add(
        new GPUGlobalRBF({
          positions: view('float32x2', sampleCount),
          values: view('float32', sampleCount),
          mask: view('uint32', sampleCount),
          queries: view('float32x2', queryCount),
          parameters: view('float32', GPU_GLOBAL_RBF_PARAMETER_LENGTH),
          maximumIterations: GPU_GLOBAL_RBF_MAXIMUM_ITERATIONS,
          output: {
            values: view('float32', queryCount),
            validity: view('uint32', queryCount),
            status: {
              code: view('uint32', 1),
              complete: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUGlobalKriging',
    name: 'maximum indexed support and PCG budgets with all outputs',
    build({graph, view}) {
      const sampleCount = GPU_GLOBAL_KRIGING_MAXIMUM_SAMPLE_COUNT;
      const queryCount = GPU_GLOBAL_KRIGING_MAXIMUM_QUERY_COUNT;
      graph.add(
        new GPUGlobalKriging({
          positions: view('float32x2', sampleCount),
          observations: view('float32x2', sampleCount),
          mask: view('uint32', sampleCount),
          queries: view('float32x2', queryCount),
          parameters: view('float32', GPU_GLOBAL_KRIGING_PARAMETER_LENGTH),
          samplePairCapacity: GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY,
          queryPairCapacity: GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY,
          maximumIterations: GPU_GLOBAL_KRIGING_MAXIMUM_ITERATIONS,
          output: {
            values: view('float32', queryCount),
            validity: view('uint32', queryCount),
            residualSquared: view('float32', 1),
            status: {
              code: view('uint32', 1),
              complete: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              candidateOverflow: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPULocalKriging',
    name: 'tiled48-neighbor8-column-design with packed covariance',
    build({graph, view}) {
      const neighborCount = GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT;
      graph.add(
        new GPULocalKriging({
          positions: view('float32x2', neighborCount),
          observations: view('float32x4', neighborCount),
          supports: view('float32x4', 64),
          supportCount: 64,
          neighborCount,
          mode: 'external-drift',
          solver: 'tiled',
          driftCount: 8,
          sampleDrift: view('float32', neighborCount * 8),
          queryDrift: view('float32', 8),
          covariance: COVARIANCE,
          output: {
            values: view('float32x4', 1),
            status: view('uint32', 1),
            weights: view('float32', neighborCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPULocalRBF',
    name: 'automatic grid above the scan threshold with an uneven query tile',
    build({graph, view}) {
      const sampleCount = GPU_LOCAL_RBF_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT + 1;
      const queryCount = 1025;
      graph.add(
        new GPULocalRBF({
          positions: view('float32x2', sampleCount),
          values: view('float32', sampleCount),
          sampleSmoothing: view('float32', sampleCount),
          queries: view('float32x2', queryCount),
          kernel: 'quintic',
          degree: 2,
          neighborCount: GPU_LOCAL_RBF_MAXIMUM_NEIGHBOR_COUNT,
          output: {values: view('float32x4', queryCount), status: view('uint32', queryCount)}
        })
      );
    }
  },
  {
    exportName: 'GPULocalKriging',
    name: 'weighted64-support32-neighbor8-column-design',
    build({graph, view}) {
      graph.add(
        new GPULocalKriging({
          positions: view('float32x2', 32),
          observations: view('float32x4', 32),
          supports: view('float32x4', 64),
          supportCount: 64,
          neighborCount: 32,
          mode: 'external-drift',
          driftCount: 8,
          sampleDrift: view('float32', 256),
          queryDrift: view('float32', 8),
          covariance: COVARIANCE,
          output: {
            values: view('float32x4', 1),
            status: view('uint32', 1),
            weights: view('float32', 32)
          }
        })
      );
    }
  },
  {
    exportName: 'GPULocalKriging',
    name: 'four-variable-four-structure-unknown-mean',
    build({graph, view}) {
      graph.add(
        new GPULocalKriging({
          positions: view('float32x2', 32),
          observations: view('float32x4', 32),
          supports: view('float32x4', 64),
          supportCount: 64,
          neighborCount: 32,
          mode: 'co-kriging',
          variableCount: 4,
          coKrigingMean: 'ordinary',
          targetVariable: 3,
          coregionalizationModels: Array.from({length: 4}, () => ({
            covariance: COVARIANCE,
            loadings: Array.from({length: 16}, (_, index) => (index % 5 === 0 ? 1 : 0))
          })),
          covariance: COVARIANCE,
          output: {
            values: view('float32x4', 1),
            status: view('uint32', 1),
            weights: view('float32', 32)
          }
        })
      );
    }
  },
  {
    exportName: 'GPULocalRBF',
    name: 'eight-bindings32-neighbor-quadratic-CSR-smoothed',
    build({graph, view}) {
      graph.add(
        new GPULocalRBF({
          positions: view('float32x2', 256),
          values: view('float32', 256),
          queries: view('float32x2', 32),
          kernel: 'quintic',
          degree: 2,
          neighborCount: 32,
          neighborhoods: view('uint32', 1024),
          neighborhoodOffsets: view('uint32', 33),
          sampleSmoothing: view('float32', 256),
          output: {values: view('float32x4', 32), status: view('uint32', 32)}
        })
      );
    }
  },
  {
    exportName: 'GPUNaturalNeighbor',
    name: 'indexed64-cavity64-polygon-eight-bindings',
    build({graph, view}) {
      graph.add(
        new GPUNaturalNeighbor({
          positions: view('float32x2', 65536),
          values: view('float32', 65536),
          queries: view('float32x2', 128),
          triangles: view('uint32', 131068 * 6),
          queryTriangles: view('uint32', 128),
          maximumNeighborCount: 64,
          maximumVertexCount: 64,
          output: {
            values: view('float32x4', 128),
            status: view('uint32', 128),
            weights: view('float32x2', 128 * 64)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUConditionalGaussianSimulation',
    name: 'shared-storage128-observations128-joint-sites',
    build({graph, view}) {
      graph.add(
        new GPUConditionalGaussianSimulation({
          positions: view('float32x2', 128),
          observations: view('float32x4', 128),
          queries: view('float32x2', 128),
          covariance: COVARIANCE,
          seed: 1,
          replicateCount: 128,
          output: {
            values: view('float32', 16384),
            moments: view('float32x2', 128),
            status: view('uint32', 128)
          }
        })
      );
    }
  }
);

for (const [observationCount, queryCount, replicateCount, reusePreparation] of [
  [129, 129, 17, false],
  [129, 129, 17, true],
  [0, 129, 17, false],
  [2048, 2048, 16, false]
] as const) {
  COVERAGE_INTERPOLATION_KERNEL_CASES.push({
    exportName: 'GPUConditionalGaussianSimulation',
    name: `blocked ${observationCount} observations, ${queryCount} joint sites, retained=${reusePreparation}`,
    build({graph, view}) {
      graph.add(
        new GPUConditionalGaussianSimulation({
          positions: view('float32x2', observationCount),
          observations: view('float32x4', observationCount),
          queries: view('float32x2', queryCount),
          covariance: COVARIANCE,
          seed: 1,
          replicateCount,
          reusePreparation,
          output: {
            values: view('float32', queryCount * replicateCount),
            moments: view('float32x2', queryCount),
            status: view('uint32', replicateCount)
          }
        })
      );
    }
  });
}
