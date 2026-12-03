// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_CAPACITATED_P_MEDIAN_LIMITS} from '../../../analysis-core/contracts/capacitated-p-median-limits';
import {
  NETWORK_NEAREST_POIS_MAXIMUM_NEIGHBOR_COUNT,
  NETWORK_NEAREST_POIS_MAXIMUM_POI_COUNT
} from '../../../analysis-core/contracts/network-nearest-pois-limits';
import {
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS
} from '../../../analysis-core/contracts/network-reachability-limits';
import {GPU_MAXIMUM_COMMAND_NODE_COUNT} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUAnalysisLimit, GPUAnalysisTier} from '../spatial-analysis-ontology';

/** Audited tier, limits and role; omitted fields carry no inference about unaudited operators. */
export type OperatorAnnotation = {
  tier?: GPUAnalysisTier;
  limits?: readonly GPUAnalysisLimit[];
  limitation?: string;
  role?: 'operator' | 'helper';
};

const splatImageAxisLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS',
  maximum: 8192,
  reason: 'Bounds pixel addressing in float32.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatTileEdgeLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_TILE_SIZE',
  maximum: 64,
  reason: 'Bounds the square frame tile edge in pixels.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatTileWalkLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS',
  maximum: 65536,
  reason: 'Bounds the serial candidate walk for each pixel or query.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatFrameRowLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT',
  maximum: 4194304,
  reason: 'Fits 32-byte frame records in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
};
const splatVoxelAxisLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS',
  maximum: 8192,
  reason: 'Keeps voxel indices exactly representable in float32.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-voxel-grid.ts'
};
const splatVoxelCellLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS',
  maximum: 33554432,
  reason: 'Fits one four-byte voxel field in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-voxel-grid.ts'
};
const splatNeighborLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY',
  maximum: 64,
  reason: 'Bounds the per-row candidate walk and matches the point-cloud neighborhood capacity.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-neighbors-port.ts'
};
const splatTransformRowLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS',
  maximum: 8388608,
  reason: 'Fits the packed rotations in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-transform-validity.ts'
};
const splatSHDegreeLimit: GPUAnalysisLimit = {
  name: 'SPLAT_SH_MAXIMUM_DEGREE',
  maximum: 3,
  reason: 'Bounds the coefficient layout to 16 basis functions per Gaussian.',
  source: 'modules/analysis/src/splat-analysis/view-color/splat-sh-batch.ts'
};
const splatSHCoefficientBindingLimit: GPUAnalysisLimit = {
  name: 'GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE',
  maximum: 134217728,
  reason: 'Bounds the packed RGB coefficient column, with 12 bytes per basis function.',
  source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
};
const splatCommandNodeLimit: GPUAnalysisLimit = {
  name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
  maximum: 32768,
  reason: 'Bounds the number of command graph nodes declared by one contributor.',
  source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
};
const splatRayCountLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_COUNT',
  maximum: 2097152,
  reason: 'Bounds ray dispatch and packed ray-result scratch.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRaySceneLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS',
  maximum: 2097152,
  reason: 'Bounds packed scene scratch for ray traversal.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayWalkLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_CELLS',
  maximum: 24576,
  reason: 'Bounds the per-ray grid walk by the sum of the three maximum axes.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayCellCandidateLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS',
  maximum: 4096,
  reason: 'Bounds the serial candidate-list prefix inspected in each cell.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayCellResponseLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_CELL_RESPONSES',
  maximum: 128,
  reason: 'Bounds per-invocation storage and ordering of ray responses.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};

/**
 * Source-confirmed limits and tiers. Each `source` locates the named bound or its enforcement.
 * A `reference` operator is a single-invocation, exhaustive or small-dense design with a hard
 * maximum size. An omitted tier indicates an unaudited operator.
 */
export const OPERATOR_ANNOTATIONS: Readonly<Record<string, OperatorAnnotation>> = {
  GPUAdaptiveTimeStep: {
    tier: 'scale',
    limitation:
      'Uses first-order upwind advection on a uniform periodic line at a constant signed rate. The absolute tolerance controls one trial’s embedded local error. Durations and nonzero-rate half-Courant numbers must be normal float32 values.',
    limits: [
      {
        name: 'GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT',
        maximum: 1_048_576,
        reason: 'Keeps each row-scaled scratch plane at or below 4 MiB.',
        source:
          'modules/analysis/src/analysis-core/adaptive-time-step/adaptive-time-step-parameters.ts'
      },
      {
        name: 'GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT',
        maximum: 256,
        reason: 'Bounds the accepted-duration history and physical steps per encoding.',
        source:
          'modules/analysis/src/analysis-core/adaptive-time-step/adaptive-time-step-parameters.ts'
      },
      {
        name: 'GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT',
        maximum: 256,
        reason: 'Bounds the fixed number of declared trial slots, including rejections.',
        source:
          'modules/analysis/src/analysis-core/adaptive-time-step/adaptive-time-step-parameters.ts'
      },
      {
        name: 'GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT',
        maximum: 8,
        reason: 'Bounds the permitted halvings for one physical step.',
        source:
          'modules/analysis/src/analysis-core/adaptive-time-step/adaptive-time-step-parameters.ts'
      }
    ]
  },
  GPUNeuralKernelSet: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Shapes, view layout and optional bindings are fixed at construction. The selected kernel determines the limits.'
  },
  GPUNeuralActivation: {
    role: 'helper',
    tier: 'scale',
    limitation: 'Uses packed rows. Adds bias before activation and the residual afterward.'
  },
  GPUNeuralConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Weight groups divide both channel counts. Each padded input axis must fit signed 32-bit coordinates.'
  },
  GPUNeuralDeformableConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Offset groups divide input channels independently of weight groups. Nonfinite offsets invalidate the affected output.',
    limits: [
      {
        name: 'NEURAL_MAXIMUM_DEFORMABLE_AXIS',
        maximum: 8_388_608,
        reason: 'Bounds padded spatial extents in the bilinear sampler.',
        source: 'modules/analysis/src/analysis-core/neural-kernels/neural-convolution-parameters.ts'
      }
    ]
  },
  GPUNeuralDepthwiseConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation: 'The output channel count is a multiple of the input channel count.'
  },
  GPUNeuralFlashAttention: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Supports additive masks and rotary tables. Long key sequences require device-bounded tile summary storage.'
  },
  GPUNeuralMatMul: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Quantized right operands require transposed layout. All routes accumulate in float32.'
  },
  GPUNeuralResidualLayerNorm: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Epsilon must be finite and at least the smallest normal float32. An unpublished residual sum needs graph scratch.'
  },
  GPUNeuralRotaryEmbedding: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'The configured position interval must fit the sine and cosine tables on each replay.'
  },
  GPUCertifiedDecision: {
    tier: 'scale',
    limitation:
      'Geometry must use a planar frame. Inexact float32 coordinates, values outside the fast-path envelopes and ambiguous signs require CPU recheck. Threshold radii must include input error.',
    limits: [
      {
        name: 'MAXIMUM_CERTIFIED_DECISION_ROW_COUNT',
        maximum: 4_194_304,
        reason: 'Fits an eight-word incircle row per source row in the 128 MiB core binding.',
        source:
          'modules/analysis/src/analysis-core/certified-decision/certified-decision-parameters.ts'
      }
    ]
  },
  GPUActiveSet: {
    tier: 'scale',
    limitation:
      'Packed uint32 masks only. An indirect consumer must fit the device’s X dispatch limit and guard lanes beyond the clamped count.',
    limits: [
      {
        name: 'MAXIMUM_ACTIVE_SET_ROW_COUNT',
        maximum: 1_048_576,
        reason: 'Bounds each full-size compaction view to 4 MiB.',
        source: 'modules/analysis/src/analysis-core/active-set/active-set-parameters.ts'
      }
    ]
  },
  GPUActiveSetPropagation: {
    tier: 'scale',
    limitation:
      'Uses an index grid with four orthogonal neighbors and a fixed two-neighbor rule. The iteration budget fixes the number of encoded control rounds.',
    limits: [
      {
        name: 'MAXIMUM_ACTIVE_SET_ROW_COUNT',
        maximum: 1_048_576,
        reason: 'Bounds each full-size frontier view to 4 MiB.',
        source: 'modules/analysis/src/analysis-core/active-set/active-set-parameters.ts'
      },
      {
        name: 'MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS',
        maximum: 1_024,
        reason: 'Bounds the unrolled graph and keeps logical cell visits within uint32.',
        source: 'modules/analysis/src/analysis-core/active-set/active-set-parameters.ts'
      }
    ]
  },
  GPUCounterRandomStream: {
    tier: 'scale',
    limitation:
      'The normal and exponential samples use finite-support fixed-point approximations. Aligned views must fit the device storage-binding limit.',
    limits: [
      {
        name: 'MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT',
        maximum: 8_388_608,
        reason: 'Fits packed uint32x4 key rows in the default 128 MiB WebGPU storage binding.',
        source:
          'modules/analysis/src/analysis-core/counter-random-stream/counter-random-stream-parameters.ts'
      },
      {
        name: 'MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE',
        maximum: 256,
        reason: 'Bounds invocations in a one-dimensional workgroup, subject to device limits.',
        source:
          'modules/analysis/src/analysis-core/counter-random-stream/counter-random-stream-parameters.ts'
      }
    ]
  },
  GPUScenarioEnsemble: {
    tier: 'scale',
    limitation:
      'Requires a caller adapter and packed zero-offset buffers for aligned cells. Batch width, resource identities and adapter topology are fixed per graph. Device storage limits and the command budget further constrain the scenario count. The summary uses fixed-point moments and histogram percentiles, and its completeness covers the fold.',
    limits: [
      {
        name: 'scenarioCount',
        maximum: 65535,
        reason:
          'Bound inherited from the fixed-point fold, further restricted by the command budget.',
        source:
          'modules/analysis/src/analysis-core/scenario-ensemble/scenario-ensemble-parameters.ts'
      },
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounds the forward adapter budget and the fold commands for all live scenarios.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      },
      {
        name: 'fold.binCount',
        maximum: 64,
        reason: 'Bounds the fixed-size histogram per cell.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'fold.thresholdCount',
        maximum: 16,
        reason: 'Bounds the number of strict exceedance comparisons per cell.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'fold.percentileParameters word count',
        maximum: 16,
        reason: 'Bounds percentile queries and map storage.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      }
    ]
  },
  GPUMultilevelMonteCarlo: {
    tier: 'scale',
    limitation:
      'Uses bounded caller-supplied scalar models. Pilot noise and sample caps affect achieved precision. Estimated MSE covers sampling error about the finest model. Control variates require the exact coarse expectation. Float32 moments can overflow, and subnormal corrections can be lost.',
    limits: [
      {
        name: 'MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT',
        maximum: 8,
        reason: 'Bounds the allocation solve. Control variates use exactly two models.',
        source:
          'modules/analysis/src/analysis-core/multilevel-monte-carlo/multilevel-monte-carlo-parameters.ts'
      },
      {
        name: 'MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT',
        maximum: 262_144,
        reason: 'Bounds evaluations and partial-moment storage per term and phase.',
        source:
          'modules/analysis/src/analysis-core/multilevel-monte-carlo/multilevel-monte-carlo-parameters.ts'
      }
    ]
  },
  GPUDirtyRegionInvalidation: {
    tier: 'scale',
    limitation:
      'Requires seeded persistent caches, a complete edit rectangle and conservative radii. Caller WGSL must overwrite only its own cell and read from external inputs or earlier caches.',
    limits: [
      {
        name: 'width * height cells',
        maximum: 33_554_432,
        reason: 'Fits a packed 32-bit raster in the core 128 MiB storage binding.',
        source: 'modules/analysis/src/analysis-core/dirty-region/dirty-region-parameters.ts'
      },
      {
        name: 'stages.length',
        maximum: 64,
        reason: 'Bounds the graph at four nodes per stage.',
        source: 'modules/analysis/src/analysis-core/dirty-region/dirty-region-parameters.ts'
      },
      {
        name: 'stages[].bindings.length',
        maximum: 7,
        reason: 'Leaves one core storage binding for the dirty bounds.',
        source: 'modules/analysis/src/analysis-core/dirty-region/dirty-region-parameters.ts'
      }
    ]
  },
  TwinExperiment: {
    role: 'helper',
    tier: 'reference',
    limitation: 'Recovery depends on the caller’s forward model, inversion and noise sampler.',
    limits: [
      {
        name: 'INVERSE_PROBLEM_MAXIMUM_VECTOR_LENGTH',
        maximum: 65_536,
        reason: 'Bounds the truth, observation and recovered vectors copied by the host check.',
        source:
          'modules/analysis/src/testing/inverse-problem/inverse-problem-checks/inverse-problem-utils.ts'
      }
    ]
  },
  FiniteDifferenceGradientCheck: {
    role: 'helper',
    tier: 'reference',
    limitation:
      'Flat readbacks can make a sweep inconclusive. Weighting that erases both slopes by underflow invalidates the stencil.',
    limits: [
      {
        name: 'INVERSE_PROBLEM_MAXIMUM_GRADIENT_PARAMETER_COUNT',
        maximum: 64,
        reason: 'Bounds the coordinate directions evaluated at each step.',
        source:
          'modules/analysis/src/testing/inverse-problem/inverse-problem-checks/finite-difference-gradient-check.ts'
      },
      {
        name: 'INVERSE_PROBLEM_MAXIMUM_GRADIENT_STEP_SIZE_COUNT',
        maximum: 32,
        reason: 'Bounds the sweep at 4,097 objective calls and one gradient call.',
        source:
          'modules/analysis/src/testing/inverse-problem/inverse-problem-checks/finite-difference-gradient-check.ts'
      }
    ]
  },
  AdjointDotProductCheck: {
    role: 'helper',
    tier: 'reference',
    limitation:
      'One probe pair checks one linearization. A nonzero product below the normal float64 range makes the check incomplete.',
    limits: [
      {
        name: 'INVERSE_PROBLEM_MAXIMUM_VECTOR_LENGTH',
        maximum: 65_536,
        reason: 'Bounds the parameter and observation probe lengths.',
        source:
          'modules/analysis/src/testing/inverse-problem/inverse-problem-checks/inverse-problem-utils.ts'
      }
    ]
  },
  GPUEnsembleCMAES: {
    tier: 'reference',
    limitation:
      'Searches unconstrained coordinates with dense host covariance updates or a global-best swarm. Best candidates are evaluated as float32. A nonfinite projected candidate stops the search before the batch is submitted.',
    limits: [
      {
        name: 'initialParameters.length',
        maximum: 100,
        reason: 'Bounds the host covariance eigensolve and packed candidate width.',
        source: 'modules/analysis/src/analysis-core/cma-es/ensemble-cma-es-parameters.ts'
      },
      {
        name: 'populationSize',
        maximum: 256,
        reason: 'Bounds sampling and model scores per generation.',
        source: 'modules/analysis/src/analysis-core/cma-es/ensemble-cma-es-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Bounds forward submissions and readbacks per hosted run.',
        source: 'modules/analysis/src/analysis-core/cma-es/ensemble-cma-es-parameters.ts'
      },
      {
        name: 'maximumModelCommandNodes',
        maximum: 32766,
        reason: 'Reserves one command for score clear and one for verified publication.',
        source: 'modules/analysis/src/analysis-core/cma-es/gpu-ensemble-cma-es.ts'
      }
    ]
  },
  GPUEnsembleCMAESBatch: {
    role: 'helper',
    tier: 'reference',
    limitation:
      'Scores have one float32 value per candidate. Unwritten scores remain NaN. The model supplies its own work and must fit the graph and device limits.',
    limits: [
      {
        name: 'parameterCount',
        maximum: 100,
        reason: 'Bounds each candidate row.',
        source: 'modules/analysis/src/analysis-core/cma-es/ensemble-cma-es-parameters.ts'
      },
      {
        name: 'populationSize',
        maximum: 256,
        reason: 'Bounds the candidate and score rows per batch.',
        source: 'modules/analysis/src/analysis-core/cma-es/ensemble-cma-es-parameters.ts'
      },
      {
        name: 'maximumModelCommandNodes',
        maximum: 32767,
        reason: 'Reserves one command for score clear.',
        source: 'modules/analysis/src/analysis-core/cma-es/gpu-ensemble-cma-es-batch.ts'
      }
    ]
  },
  GPUEnsembleKalmanFilter: {
    tier: 'reference',
    limitation:
      'Uses a nonperiodic, unit-spaced grid and independent observation errors. LETKF scans all observations at each cell and retains a finite last iterate at the sweep limit. Nonidentity updates require float32-representable centered differences and increments.',
    limits: [
      {
        name: 'MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT',
        maximum: 1_048_576,
        reason: 'Bounds dispatch and packed state indexing, subject to device binding size.',
        source: 'modules/analysis/src/analysis-core/ensemble-kalman/ensemble-kalman-parameters.ts'
      },
      {
        name: 'MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT',
        maximum: 64,
        reason: 'Bounds the dense ensemble-space workspace.',
        source: 'modules/analysis/src/analysis-core/ensemble-kalman/ensemble-kalman-parameters.ts'
      },
      {
        name: 'MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT',
        maximum: 128,
        reason: 'Bounds the per-cell observation scan and global QR factorization.',
        source: 'modules/analysis/src/analysis-core/ensemble-kalman/ensemble-kalman-parameters.ts'
      },
      {
        name: 'MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS',
        maximum: 32,
        reason: 'Bounds complete cyclic Jacobi sweeps per LETKF cell.',
        source: 'modules/analysis/src/analysis-core/ensemble-kalman/ensemble-kalman-parameters.ts'
      }
    ]
  },
  GPUDenseNetwork: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Uses caller-supplied float32 weights. Shapes and layer options are fixed per graph. Gradient reductions are repeatable on the same device and compiler.',
    limits: [
      {
        name: 'layers.length',
        maximum: 32,
        reason: 'Bounds command graph depth.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      },
      {
        name: 'inputWidth and layer width',
        maximum: 1024,
        reason: 'Bounds per-row LayerNorm and loss loops.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      },
      {
        name: 'rowCount',
        maximum: 16_777_216,
        reason: 'Keeps row counts exact in float32.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'parameterCount',
        maximum: 100_000,
        reason: 'Bounds the packed model and gradient size.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'multiplyAccumulateCount',
        maximum: 5_000_000_000,
        reason: 'Bounds the work in one evaluation.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'scratchByteLength',
        maximum: 268_435_456,
        reason: 'Bounds the sum of logical graph-owned transients before lifetime reuse.',
        source: 'modules/analysis/src/analysis-core/dense-network/gpu-dense-network.ts'
      },
      {
        name: 'GPU_FITTING_MAXIMUM_BINDING_BYTES',
        maximum: 134_217_728,
        reason: 'Bounds each binding, subject to the lower device limit.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'DENSE_NETWORK_MAXIMUM_SINE_PHASE',
        maximum: 128,
        reason: 'Bounds the absolute rounded float32 phase before range reduction.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      }
    ]
  },
  GPUPolygonPrecisionReduction: {
    limitation:
      'Delegated polygonization publishes output.nodedSegments.status.requiredCount for noded edges and output.directedEdges.status.requiredCount for directed edges. Neither is an output feature requirement; geometry ring requirements remain under output.status.requiredRingCount.'
  },
  GPUSpatialWeightsTransform: {
    limitation:
      'outputWeights forwards capacity flags. A supplied input certificate enables outputWeights.status.complete, which accounts for both the certificate and capacity flags. Optional output.status.inputIncomplete reports a zero input certificate on the current submission.'
  },
  GPUSpatialWeightsAlgebra: {
    limitation:
      'candidateOverflow reports intermediate and inherited capacity loss. A supplied operand certificate enables outputWeights.status.complete. Optional output.status.inputIncomplete reports a zero operand certificate.'
  },
  GPUChunkedSpatialWeightsAlgebra: {
    limitation:
      'Matrix candidateOverflow aggregates capacity loss. A supplied root or chunk certificate enables matrix complete. Optional output.status.inputIncomplete reports a zero root or chunk operand certificate.'
  },
  GPUSpatialWeightsTranspose: {
    limitation:
      'outputWeights forwards input loss and omits count and requiredCount because a rectangular transpose can drop columns. A supplied input certificate enables outputWeights.status.complete, which accounts for both the certificate and capacity flags. Optional output.status.inputIncomplete reports a zero input certificate.'
  },
  GPUChunkedSpatialWeightsTransform: {
    limitation:
      'outputWeights preserves capacity flags at the root and in each chunk. If any root or chunk supplies a certificate, the matrix publishes complete accounting for every input certificate and capacity flag. Optional output.status.inputIncomplete reports a zero input certificate.'
  },
  GPUChunkedSpatialWeightsTranspose: {
    limitation:
      'For chunked output, outputWeights.chunks[i].weights.status publishes destination count and requiredCount. ' +
      'Matrix-level outputWeights.status.overflow aggregates destination overflow. ' +
      'Packed output without child overflow, candidateOverflow or complete views forwards the supplied root complete view by identity when there are no root capacity flags. ' +
      'Packed output with any of those child views and all chunked output aggregate inherited capacity loss in candidateOverflow. ' +
      'On both layouts, a supplied root or child certificate enables a derived complete word. ' +
      'The derived word is zero if any supplied certificate is zero or capacity loss occurred. ' +
      'Both layouts forward other supplied matrix-level diagnostics and omit input cardinalities. ' +
      'Read offsets[columnCount] for the packed retained count. ' +
      "A supplied input requiredCount needs the producer's final overflow flag. " +
      'Stopping and unresolved-work ports require a verified complete CSR without those views. ' +
      'Both layouts accept optional output.status.inputIncomplete, which reports a zero input certificate.'
  },
  GPUSpatialWeightsValidation: {
    limitation:
      'Validation computes invalidCount and preserves supplied input status views for the other kinds in outputWeights.status. The forwarded diagnostics are input evidence, not newly computed validation counters.'
  },
  GPUChunkedSpatialWeightsValidation: {
    limitation:
      'Validation computes invalidCount in outputWeights.status and preserves supplied outer diagnostics and each chunk status. Forwarded counts and loss diagnostics are input evidence, not newly computed validation counters.'
  },
  GPUCellRollup: {
    limitation:
      'Each output table publishes rowCount in the data and count, overflow and optional requiredCount in status; candidateOverflow preserves final or inherited loss from the source table.'
  },
  GPUCellPyramid: {
    limitation:
      'Each level publishes its own count, overflow and optional requiredCount; coarser levels report inherited source loss through candidateOverflow.'
  },
  GPUEmergingHotSpots: {
    limitation:
      'The optional scalar output.includedCount is the exact number of finite bins in included cells, not emitted output rows. Per-cell hot/cold slice counts are separate.'
  },
  addSpatialRegressionRecipe: {
    limitation:
      'The ordinary least squares and spatial diagnostics stages publish solver outcome in `stage.code` and excluded rows in `stage.status.invalidCount`. The optional geographically weighted regression stage publishes per-observation `rowCodes`.'
  },
  addSpaceTimeHotSpotsRecipe: {
    limitation:
      "With caller-supplied cell IDs, the weights stage preserves cells.weights.status. Its status kinds include forwarded input diagnostics as well as the other stages' computed counts and loss diagnostics."
  },

  GPUSphericalArcOverlay: {
    tier: 'reference',
    limits: [
      {
        name: 'left.positions.length + right.positions.length',
        maximum: 128,
        reason: 'Constructor enforces the total input bound of the serial reference arrangement.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      },
      {
        name: 'output.positions.length',
        maximum: 1024,
        reason: 'Constructor bounds assembled geometry and serial output vertex clearing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      },
      {
        name: 'segmentCapacity',
        maximum: 16512,
        reason:
          'Derived from L+R<=128: L+R+4LR is maximized at L=R=64. Storage binding bytes are preflighted.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      }
    ],
    limitation:
      'Bounded reference route with one arrangement invocation; parallel input-offset packing and output-offset padding. Scratch holds max(1,L+R+4LR)*7 float32 values plus packed ring offsets. Prefer CPUSphericalArcOverlayOperation when GPU graph composition is unnecessary.'
  },
  ...Object.fromEntries(
    [
      ['GPUSkaterRegions', 'gpu-skater-regions.ts'],
      ['GPUWardRegions', 'gpu-ward-regions.ts'],
      ['GPUAZPRegions', 'gpu-azp-regions.ts'],
      ['GPUMaxPRegions', 'gpu-max-p-regions.ts']
    ].map(([exportName, filename]) => [
      exportName,
      {
        limits: [
          {
            name: 'estimatedCommandNodeCount',
            maximum: 32768,
            reason:
              'GPU_MAXIMUM_COMMAND_NODE_COUNT: construction admission is checked by validateCommandNodeBudget for the selected rows, capacities and iteration/region budgets.',
            source: `modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/${filename}`
          }
        ],
        limitation:
          exportName === 'GPUSkaterRegions'
            ? 'The construction estimate must be at most 32,768 command nodes. Compiles min(maximumRegionCount - 1, rows - 1) attainable cuts; optional cut logs retain maximumRegionCount - 1 entries with sentinel/zero padding.'
            : 'The construction estimate must be at most 32,768 command nodes; admission depends on rows and the requested iteration/region budgets, not a universal row ceiling.'
      }
    ])
  ),
  GPURasterReprojection: {
    limits: [
      {
        name: 'sourceGrid axis length with cubic or Lanczos-3',
        maximum: 16777216,
        reason: 'Keeps source sample indices within the float32 integer range.',
        source:
          'modules/analysis/src/raster-analysis/raster-reprojection/raster-reprojection-filters.ts'
      }
    ],
    limitation:
      'Keys cubic and Lanczos-3 can overshoot. A participating calibrated value above 2^122 in magnitude invalidates the destination. Signed renormalization rejects near-zero weight sums.'
  },
  GPURasterTileReprojection: {
    limits: [
      {
        name: 'sources.length',
        maximum: 16382,
        reason:
          'Full-grid packing uses 3 + 2 * sources.length command nodes. The validated source plan is snapshotted at construction.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-tile-reprojection.ts'
      },
      {
        name: 'sources.length with automatic source window',
        maximum: 16371,
        reason:
          'Automatic selection reserves another 22 nodes within the same construction budget.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-tile-reprojection.ts'
      },
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason:
          'GPU_MAXIMUM_COMMAND_NODE_COUNT: validateCommandNodeBudget enforces construction admission.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-tile-reprojection.ts'
      },
      {
        name: 'sourceGrid axis length with automatic source window, cubic or Lanczos-3',
        maximum: 16777216,
        reason: 'Keeps source sample indices within the float32 integer range.',
        source:
          'modules/analysis/src/raster-analysis/raster-reprojection/raster-reprojection-filters.ts'
      },
      {
        name: 'destinationGrid cell count with automatic source window',
        maximum: 2147483647,
        reason: 'Keeps interleaved coordinate pairs addressable by uint32 before device limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-reprojection/raster-reprojection-window.ts'
      }
    ],
    limitation:
      'Construction uses 3 + 2 * sources.length estimated nodes, plus 22 with automatic selection. The filter needs resident source support. The automatic window is one clipped rectangle. Exceeding its capacity sets candidateOverflow and invalidates all destination samples. Source tiles, mosaic scratch and destination-sized planning buffers remain subject to device limits. The signed filters can overshoot and reject participating calibrated magnitudes above 2^122.'
  },
  GPURasterMosaic: {
    tier: 'scale',
    limitation:
      'Requires caller-aligned continuous bands on a common grid. Radiometric fits use direct reference overlap. Extreme float32 feather weights can round or flush to zero, and near-cancelling corrections can differ in low bits across backends.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT',
        maximum: 16,
        reason: 'Bounds the per-cell source scan and the median selector’s private arrays.',
        source: 'modules/analysis/src/raster-analysis/raster-mosaic/raster-mosaic-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_MOSAIC_BAND_COUNT',
        maximum: 16,
        reason: 'Bounds per-source graph passes and per-cell radiometric correction work.',
        source: 'modules/analysis/src/raster-analysis/raster-mosaic/raster-mosaic-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_MOSAIC_CELL_COUNT',
        maximum: 16777216,
        reason: 'Keeps overlap pixel counts exactly representable in float32.',
        source: 'modules/analysis/src/raster-analysis/raster-mosaic/raster-mosaic-parameters.ts'
      },
      {
        name: 'packed cellCount times source count times band count',
        maximum: 4294967295,
        reason: 'Bounds packed indexing before device storage and dispatch limits are checked.',
        source: 'modules/analysis/src/raster-analysis/raster-mosaic/gpu-raster-mosaic.ts'
      }
    ]
  },
  GPUTerrainDerivatives: {
    limitation:
      'Orthogonal pixel axes are required: the constructor and parameter packer reject shear (normalized axis dot product tolerance 1e-6). Rotated orthogonal grids are supported only with uniform cell sizes; latitude-dependent ground modes require axis-aligned grids.'
  },
  GPUTerrainAdaptiveMesh: {
    tier: 'scale',
    limitation:
      'Requires a square DEM with side 2^k + 1, identity band calibration and valid samples throughout. Each tile chooses boundary splits independently. Uncertified winding in rounded float32 coordinates refuses the tile.',
    limits: [
      {
        name: 'GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE',
        maximum: 1025,
        reason: 'Bounds the triangle hierarchy to 20 split levels and each scan plane to 16 MiB.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-adaptive-mesh/terrain-adaptive-mesh-parameters.ts'
      }
    ]
  },
  GPUTerrainCameraRangeImage: {
    tier: 'scale',
    limitation:
      'Presumes a local metric east/north/up frame and a shared vertical datum. Cells with an invalid corner are holes. Float32 contact geometry and the per-ray traversal budget can leave unresolved rays, reported in status.',
    limits: [
      {
        name: 'GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE',
        maximum: 150000,
        reason: 'Bounds ground distance in meters under the local curvature model.',
        source:
          'modules/analysis/src/gpu-terrain/camera-range-image/camera-range-image-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4294967295,
        reason: 'Per-ray visits and returns fit in uint32. Defaults to 16,384.',
        source:
          'modules/analysis/src/gpu-terrain/camera-range-image/gpu-terrain-camera-range-image.ts'
      },
      {
        name: 'imageWidth and imageHeight',
        maximum: 8388608,
        reason: 'Preserves half-pixel coordinates in float32.',
        source:
          'modules/analysis/src/gpu-terrain/camera-range-image/camera-range-image-parameters.ts'
      },
      {
        name: 'grid.width and grid.height',
        maximum: 16777216,
        reason:
          'Preserves integer cell bounds in float32. Device limits may further restrict dimensions.',
        source:
          'modules/analysis/src/gpu-terrain/camera-range-image/camera-range-image-parameters.ts'
      }
    ]
  },
  GPUPhotoTerrainDrape: {
    tier: 'scale',
    limitation:
      'Assumes posed linear-light photos and camera ranges matched to the DEM projection. Sampled visibility is sensitive to depth discontinuities and striding. Gain fitting requires at least 24 mutually visible, fit-eligible cells per pair and uses one sort row per declared pair per DEM cell.',
    limits: [
      {
        name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
        maximum: 32768,
        reason: 'Bounds per-photo projection and the overlap sort and gain solve.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      }
    ]
  },
  GPUSkylineCameraPose: {
    tier: 'scale',
    limitation:
      'Assumes a centered pinhole camera and a fixed observer. The GPU ranks grid cells; optional host refinement needs caller-managed readback of results from the same submission.',
    limits: [
      {
        name: 'MAXIMUM_EXACT_SKYLINE_COUNT',
        maximum: 16777216,
        reason: 'Bounds image dimensions, azimuth bins and each axis count for float32 indexing.',
        source:
          'modules/analysis/src/gpu-terrain/skyline-camera-pose/skyline-camera-pose-parameters.ts'
      },
      {
        name: 'MAXIMUM_SKYLINE_INVOCATIONS',
        maximum: 4294967295,
        reason: 'Bounds the grid cell count times the padded column count for uint32 indexing.',
        source:
          'modules/analysis/src/gpu-terrain/skyline-camera-pose/skyline-camera-pose-parameters.ts'
      }
    ]
  },
  GPUViewshedCoveragePlacement: {
    tier: 'scale',
    limitation:
      'Greedy selection approximates the global optimum. Completed cardinality-only selection has a 1 − 1/e bound. Gain per cost has no such bound. Weights are zero or in [2^-100, 2^100], and costs are positive integers.',
    limits: [
      {
        name: 'GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT',
        maximum: 4096,
        reason: 'Bounds the candidate score and argmax work per round.',
        source: 'modules/analysis/src/gpu-terrain/sensor-placement/coverage-placement-parameters.ts'
      },
      {
        name: 'GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT',
        maximum: 1048576,
        reason: 'Bounds the redundancy output and covered-weight reduction.',
        source: 'modules/analysis/src/gpu-terrain/sensor-placement/coverage-placement-parameters.ts'
      },
      {
        name: 'GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT',
        maximum: 4194304,
        reason: 'Caps the complete packed mask matrix at 16 MiB.',
        source: 'modules/analysis/src/gpu-terrain/sensor-placement/coverage-placement-parameters.ts'
      },
      {
        name: 'GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT',
        maximum: 64,
        reason: 'Bounds the greedy rounds and the redundancy loop per target.',
        source: 'modules/analysis/src/gpu-terrain/sensor-placement/coverage-placement-parameters.ts'
      },
      {
        name: 'GPU_VIEWSHED_COVERAGE_MAXIMUM_COST',
        maximum: 16777216,
        reason: 'Keeps the affordable gain-per-cost comparison in exact integer arithmetic.',
        source: 'modules/analysis/src/gpu-terrain/sensor-placement/coverage-placement-parameters.ts'
      }
    ]
  },
  addViewshedCoverageMasksRecipe: {
    tier: 'scale',
    limitation:
      'Packs only cells classified as visible by march viewsheds. Larger candidate pools can supply their own masks.',
    limits: [
      {
        name: 'GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT',
        maximum: 32,
        reason: 'Bounds the number of viewshed and packing stages.',
        source:
          'modules/analysis/src/gpu-terrain/sensor-placement/viewshed-coverage-masks-recipe.ts'
      },
      {
        name: 'GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE',
        maximum: 134217728,
        reason: 'Bounds the estimated march samples for each candidate.',
        source:
          'modules/analysis/src/gpu-terrain/sensor-placement/viewshed-coverage-masks-recipe.ts'
      }
    ]
  },
  GPUVirtualDepthCamera: {
    tier: 'scale',
    limitation:
      'Building facades are interpolated between raster samples. Missing samples leave holes, coplanar rays have no unique crossing, and the per-ray traversal budget can leave pixels unresolved.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 32768,
        reason: 'Bounds terrain indices and pixel-center coordinates for float32 traversal.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      },
      {
        name: 'grid.width * grid.height',
        maximum: 16777216,
        reason: 'Keeps each canonical raster plane at or below 64 MiB.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      },
      {
        name: 'imageWidth and imageHeight',
        maximum: 8192,
        reason: 'Bounds image rows and pinhole sample coordinates.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      },
      {
        name: 'imageWidth * imageHeight',
        maximum: 4194304,
        reason: 'Keeps each image plane and the reduction input at or below 16 MiB.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Caps the serial patch walk per ray, with corner checks sharing a step.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      },
      {
        name: 'maximumDepth',
        maximum: 10000000,
        reason: 'Bounds depth for float32 plane intersection and noise arithmetic.',
        source:
          'modules/analysis/src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-parameters.ts'
      }
    ]
  },
  GPUTerrainNoisePropagation: {
    tier: 'scale',
    limitation:
      'Uses simplified ISO 9613-2:1996 ground and single-edge screening terms with isotropic sources and straight rays. Bounded profiles can miss narrow obstacles. The model omits reflections and meteorological correction. Non-silent slant paths longer than 1,000 m are extrapolations and can be flagged in the optional outOfRange receiver surface.',
    limits: [
      {
        name: 'GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT',
        maximum: 256,
        reason: 'Bounds the number of point sources in the receiver reduction.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds the receiver and source pair workload per declaration.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      },
      {
        name: 'maximumProfileSamples',
        maximum: 256,
        reason: 'Bounds the number of interior DEM samples examined per ray.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      }
    ]
  },
  GPUTerrainRadioCoverage: {
    tier: 'scale',
    limitation:
      'Uses isotropic reception and sampled knife-edge diffraction. Coarse profiles can miss narrow obstacles. The model omits buildings, clutter and atmospheric loss.',
    limits: [
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT',
        maximum: 256,
        reason: 'Fits one receiver’s transmitter segment within one reduction workgroup.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds the exhaustive receiver-transmitter workload and scratch storage.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'maximumProfileSamples',
        maximum: 256,
        reason: 'Bounds the interior DEM samples inspected per ray.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS',
        maximum: 500000,
        reason: 'Limits link slant distance for the local terrain profile model.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      }
    ]
  },
  GPUSkyVisibilityDilution: {
    tier: 'scale',
    limitation:
      'Samples the nearest terrain horizon sector and uses one local sky frame, equal satellite weights and a shared receiver clock. Fewer than four visible satellites or ill-conditioned float32 geometry leave DOP unavailable. Producer-native horizons require an axis-aligned grid with east-increasing columns.',
    limits: [
      {
        name: 'GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES',
        maximum: 128,
        reason: 'Bounds the per-cell satellite loop and the prepared direction table.',
        source: 'modules/analysis/src/gpu-terrain/sky-visibility/sky-visibility-dilution-kernels.ts'
      },
      {
        name: 'terrain.directionCount',
        maximum: 64,
        reason: 'The shared terrain horizon layout supports 4 to 64 sectors.',
        source: 'modules/analysis/src/gpu-terrain/terrain-illumination/gpu-terrain-horizon.ts'
      },
      {
        name: 'grid cell count times terrain.directionCount',
        maximum: 4294967232,
        reason:
          'Leaves room for storage alignment in uint32 indexing. Device binding limits also apply.',
        source: 'modules/analysis/src/gpu-terrain/sky-visibility/gpu-sky-visibility-dilution.ts'
      }
    ]
  },
  GPUMeanRadiantTemperature: {
    tier: 'scale',
    limitation:
      'Uses one weather snapshot, spatially uniform sky, ground and wall temperatures, and an equivalent uniform horizon. The urban model applies wall properties to the entire blocked sky fraction in a mixed skyline. Building receivers are masked.',
    limits: [
      {
        name: 'MAXIMUM_TEMPERATURE_KELVIN',
        maximum: 1000,
        reason: 'Bounds the sky, ground and wall temperature settings in Kelvin.',
        source:
          'modules/analysis/src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters.ts'
      },
      {
        name: 'MAXIMUM_IRRADIANCE',
        maximum: 10000,
        reason: 'Bounds each open-site shortwave irradiance setting in W/m².',
        source:
          'modules/analysis/src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters.ts'
      }
    ]
  },
  addMeanRadiantTemperatureRecipe: {
    tier: 'scale',
    limitation:
      'Samples cell-center geometry with a bounded radius on an axis-aligned DSM or DEM. Standard local windows retain local sweep phase and reference geometry. Seamless oblique cast shadows and latitude-dependent horizon marching require shared source placement in the terrain stages.',
    limits: [
      {
        name: 'directionCount',
        maximum: 64,
        reason: 'The terrain horizon stage supports 4 to 64 azimuth sectors.',
        source: 'modules/analysis/src/gpu-terrain/terrain-illumination/gpu-terrain-horizon.ts'
      }
    ]
  },
  GPURasterZonalStatistics: {
    limitation:
      'Geographic cell weighting requires an axis-aligned grid. Parameter layout version 2 explicitly carries signed row placement; spare parameter capacity does not select that layout.'
  },
  GPURasterZonalDistribution: {
    tier: 'scale',
    limitation:
      'Requires dense zone IDs and aligned raster inputs. Each accepted cell has equal weight. Majority compares calibrated float32 values. An even-sample median or intermediate can flush to zero in the subnormal range. Device binding, buffer and dispatch limits also apply, including the uint32 invocation budget on the segmented majority route.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_ZONAL_DISTRIBUTION_CELLS',
        maximum: 33554432,
        reason: 'Keeps each packed cell plane within a 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/raster-zonal-distribution/raster-zonal-distribution-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_ZONAL_DISTRIBUTION_ZONES',
        maximum: 33554431,
        reason: 'Reserves one word for the final zone boundary.',
        source:
          'modules/analysis/src/raster-analysis/raster-zonal-distribution/raster-zonal-distribution-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_ZONAL_DISTRIBUTION_BINS',
        maximum: 33554431,
        reason: 'Reserves one word for the final histogram edge.',
        source:
          'modules/analysis/src/raster-analysis/raster-zonal-distribution/raster-zonal-distribution-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_ZONAL_DISTRIBUTION_HISTOGRAM_LENGTH',
        maximum: 33554432,
        reason: 'Keeps the product of zone rows and bins within one packed storage binding.',
        source:
          'modules/analysis/src/raster-analysis/raster-zonal-distribution/raster-zonal-distribution-parameters.ts'
      }
    ]
  },
  GPURasterStructureTensor: {
    tier: 'scale',
    limitation:
      'Uses planar affine units and pixel-space windows. An outer product outside float32 range invalidates every Gaussian window that assigns it positive weight, even when the exact average would fit. Integrated Harris determinants within the radius-dependent float32 rounding bound are treated as zero.',
    limits: [
      {
        name: 'MAXIMUM_STRUCTURE_TENSOR_GRID_AXIS',
        maximum: 65535,
        reason: 'Bounds each stencil dispatch axis and row-major indices.',
        source:
          'modules/analysis/src/raster-analysis/structure-tensor/structure-tensor-parameters.ts'
      },
      {
        name: 'MAXIMUM_STRUCTURE_TENSOR_CELL_COUNT',
        maximum: 1073741824,
        reason:
          'Keeps four scratch words per cell addressable in uint32. Device binding limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/structure-tensor/structure-tensor-parameters.ts'
      },
      {
        name: 'MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA',
        maximum: 8,
        reason: 'Bounds each separable Gaussian pass to 65 taps.',
        source:
          'modules/analysis/src/raster-analysis/structure-tensor/structure-tensor-parameters.ts'
      },
      {
        name: 'MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS',
        maximum: 8,
        reason: 'Bounds the square peak-suppression window to 17 by 17 cells.',
        source:
          'modules/analysis/src/raster-analysis/structure-tensor/structure-tensor-parameters.ts'
      }
    ]
  },
  GPURasterFillProvenance: {
    tier: 'scale',
    limitation:
      'Requires native planar coordinates and uniform cell sizing. Donor search and weighting use pixels, and nearest observed distance uses the full affine within the supplied grid. Affines need representable float32 displacement bounds. Extreme inputs can overflow the delegated fill and leave cells unfilled.',
    limits: [
      {
        name: 'maximumDistance',
        maximum: 256,
        reason: 'Bounds the pixel-disk scan at each missing cell.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fill-nodata.ts'
      },
      {
        name: 'MAXIMUM_TILE_COUNT',
        maximum: 1048576,
        reason: 'Bounds padded distance BVH tiles and the private traversal stack.',
        source: 'modules/analysis/src/raster-analysis/fill-provenance/fill-provenance-distance.ts'
      }
    ]
  },
  GPURasterConnectedComponents: {
    tier: 'scale',
    limitation:
      'Exhaustion publishes a partial partition with no exact component count. Extreme float32 sums can be backend-dependent, and a non-finite sum yields a NaN mean. Nonzero value calibration scales must pack as normal float32.',
    limits: [
      {
        name: 'MAXIMUM_COMPONENT_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the weak-component solver rounds.',
        source: 'modules/analysis/src/analysis-core/kernels/raster-component-forest.ts'
      },
      {
        name: 'MAXIMUM_FOREGROUND_CLASSES',
        maximum: 64,
        reason: 'Bounds the per-cell foreground allowlist check.',
        source:
          'modules/analysis/src/raster-analysis/connected-components/connected-components-parameters.ts'
      },
      {
        name: 'MAXIMUM_COMPONENT_CELL_COUNT',
        maximum: 1073741823,
        reason:
          'Keeps forward adjacency offsets in uint32. Device binding and dispatch limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/connected-components/connected-components-parameters.ts'
      }
    ]
  },
  addRoadExtractionRecipe: {
    tier: 'scale',
    limitation:
      'Processes one supplied probability raster. Zhang–Suen thinning can erase isolated 2 × 2 blocks and some two-pixel strokes. CSR costs exclude travel within contracted junctions. Grade separation, travel restrictions and cross-tile stitching require additional application work.',
    limits: [
      {
        name: 'GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS',
        maximum: 262144,
        reason: 'Bounds the per-cell thinning, labelling and trace workspace.',
        source:
          'modules/analysis/src/raster-analysis/skeleton-network/gpu-raster-skeleton-network.ts'
      },
      {
        name: 'GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS',
        maximum: 8,
        reason: 'Bounds the square neighborhood of each morphology pass.',
        source: 'modules/analysis/src/raster-analysis/road-extraction/road-extraction-recipe.ts'
      },
      {
        name: 'GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the number of eight-neighbour reconstruction rounds.',
        source: 'modules/analysis/src/raster-analysis/road-extraction/road-extraction-recipe.ts'
      }
    ]
  },
  addRoadExtractionCostMatrix: {
    role: 'helper',
    limitation:
      'Inherits the cost matrix bounds and reports the extraction certificate in sourceComplete.'
  },
  GPURasterSkeletonNetwork: {
    tier: 'scale',
    limitation:
      'Inherits Zhang–Suen thinning limits, including loss of some small strokes. Edge costs exclude travel inside contracted junctions. Ground lengths use midpoint scale on axis-aligned affines and require ground-step components bounded by 2^126. Unstable component labels yield an empty result.',
    limits: [
      {
        name: 'GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS',
        maximum: 262144,
        reason: 'Bounds the largest per-cell scratch binding to 24 MiB.',
        source:
          'modules/analysis/src/raster-analysis/skeleton-network/gpu-raster-skeleton-network.ts'
      },
      {
        name: 'GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the three dispatches per thinning iteration.',
        source:
          'modules/analysis/src/raster-analysis/skeleton-network/gpu-raster-skeleton-network.ts'
      },
      {
        name: 'GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the four dispatches per possible spur-removal round.',
        source:
          'modules/analysis/src/raster-analysis/skeleton-network/gpu-raster-skeleton-network.ts'
      },
      {
        name: 'SKELETON_NETWORK_COMPONENT_ROUNDS',
        maximum: 64,
        reason: 'Bounds the weak-component solver rounds for each of the two labelling stages.',
        source: 'modules/analysis/src/raster-analysis/skeleton-network/skeleton-network-kernels.ts'
      }
    ]
  },
  GPUTileSeamReconciliation: {
    tier: 'scale',
    limitation:
      'Tile cores are disjoint on one grid and use a common integer class format. Budget exhaustion publishes connected partial groups. Agreement with untiled connected components requires complete local partitions with the same classes, connectivity and eligibility rules.',
    limits: [
      {
        name: 'MAXIMUM_SEAM_TILE_COUNT',
        maximum: 256,
        reason: 'Bounds the tile ownership sweep and per-tile graph commands.',
        source:
          'modules/analysis/src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters.ts'
      },
      {
        name: 'MAXIMUM_SEAM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the recorded solver rounds within the graph command limit.',
        source:
          'modules/analysis/src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters.ts'
      },
      {
        name: 'tiles cell count',
        maximum: 2147483648,
        reason: 'Bounds the stable GPU sort and four-byte cell planes. Device limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters.ts'
      },
      {
        name: 'tiles seam pair count',
        maximum: 2147483648,
        reason: 'Keeps two words per geometric pair addressable. Device limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters.ts'
      }
    ]
  },
  GPUAnalysisContiguityStatistics: {
    tier: 'scale',
    limits: [
      {
        name: 'featureCount',
        maximum: 16777216,
        reason: 'Converted cardinalities and default column quantile ranks use float32 integers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-analysis-contiguity-statistics.ts'
      }
    ],
    limitation:
      'Exact for supplied float32 equality/snap topology; positive snapping requires coordinateExtent. Matching rook edges need identical endpoint segmentation. Median is rounded to float32. Both candidate and slot capacities must fit; validity is zero otherwise.'
  },
  GPUAnalysisSpacing: {
    tier: 'scale',
    limitation:
      'Full-population indexed f32 spacing; geographic distances use the mean Earth sphere in metres. Headless numerical and timing qualification pending.',
    limits: [
      {
        name: 'positions.length',
        maximum: 1000000,
        reason: 'Bounds resident scratch and keeps count arithmetic exact in float32.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      },
      {
        name: 'neighborRank',
        maximum: 64,
        reason: 'Bounded per-row k-neighbour lists, shared with the CPU spacing reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      },
      {
        name: 'neighborCapacity',
        maximum: 33554432,
        reason: '128 MiB guaranteed WebGPU storage binding size.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      }
    ]
  },
  getHealpixCellBoundary: {
    role: 'helper',
    limitation:
      'Sampled spherical display geometry; longitudes can extend beyond +/-180. Not an ellipsoidal or OGC ZIRS boundary.',
    limits: [
      {
        name: 'order',
        maximum: 29,
        reason: 'The nested HEALPix 64-bit key layout.',
        source: 'modules/analysis/src/gpu-spatial-analysis/healpix-cells/healpix-cell-boundary.ts'
      },
      {
        name: 'edgeSegments',
        maximum: 64,
        reason: 'Bounds the display ring to 257 positions.',
        source: 'modules/analysis/src/gpu-spatial-analysis/healpix-cells/healpix-cell-boundary.ts'
      }
    ]
  },
  GPUQuantileLISA: {
    tier: 'scale',
    limits: [
      {
        name: 'values.length',
        maximum: 16777215,
        reason:
          'Quantile ranks and conditional permutation positions require exact float32 integers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa.ts'
      },
      {
        name: 'variable count',
        maximum: 64,
        reason: 'Bound compilation cost of two resident quantile passes per variable.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa.ts'
      },
      {
        name: 'maximumNeighbors',
        maximum: 64,
        reason: 'Shared conditional permutation per-thread scratch capacity.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test.ts'
      },
      {
        name: 'maximumPermutations',
        maximum: 1048576,
        reason: 'Shared conditional permutation loop bound.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/permutation-inference-kernels.ts'
      }
    ],
    limitation:
      'Per-variable type-5 membership intersection, with common-mask and per-variable missing-value omission. Empty intersections remain empty; no bivariate no-colocation fallback. Legacy directed p-values can be anti-conservative. The eight inference preparation columns use separate device storage bindings. The complete word certifies every eligible row in a nonempty, failure-free analysis. The ineligibleCount word counts analysis rows untested by design, including nonmembers and zero joins.'
  },
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood: {
    tier: 'reference',
    limitation:
      'Balanced complete panels and an order-dependent Cholesky whitening for clustered coefficient inference. Uses bounded grid refinement. Prefer CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation for host-resident panels. Millo & Piras (2012), doi:10.18637/jss.v047.i01.',
    limits: [
      {
        name: 'entityCount',
        maximum: 16,
        reason: 'Dense entity covariance factors in each likelihood evaluation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/spatial-panel-error-random-effects-parameters.ts'
      },
      {
        name: 'periodCount',
        maximum: 16,
        reason: 'Bounds the observations contributing to each likelihood evaluation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/spatial-panel-error-random-effects-parameters.ts'
      },
      {
        name: 'predictorCount',
        maximum: 7,
        reason: 'Bounds the dense coefficient solve including the intercept.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/spatial-panel-error-random-effects-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 8,
        reason: 'Bounds the number of gated 17 × 17 likelihood grids.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/spatial-panel-error-random-effects-parameters.ts'
      }
    ]
  },
  GPUCoregionalizationFit: {
    tier: 'reference',
    limitation:
      'Requires complete lag matrices, shared pair weights and fixed structure ranges. Duplicate or nearly collinear shapes can make individual coefficients poorly identified. Local co-kriging and fitLinearModelOfCoregionalization are limited to four variables and four structures. Extended GPU fits publish invalid status if a bounded eigensolver retry leaves material coupling. Goulard & Voltz (1992), doi:10.1007/BF00893750. Prefer CPUCoregionalizationFitOperation for host-resident bins.',
    limits: [
      {
        name: 'variableCount',
        maximum: 4,
        reason: 'The standard layout matches local co-kriging square loading factors.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'structureCount',
        maximum: 4,
        reason: 'The standard layout matches local co-kriging structure capacity.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'variableCount (extended layout)',
        maximum: 8,
        reason: 'Bounds GPU Jacobi eigensolves and local square matrix arrays.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'structureCount (extended layout)',
        maximum: 8,
        reason: 'Bounds the number of sequential PSD projections in each GPU sweep.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'distances.length',
        maximum: 256,
        reason: 'Reference-tier serial sufficient statistics.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 1024,
        reason: 'Two command nodes per gated sweep.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      }
    ]
  },
  GPUTerrainSurfaceRunoff: {
    tier: 'scale',
    limitation:
      'The local-inertial scheme omits advective momentum and targets shallow, subcritical floodplain flow. Steep slopes, low friction and supercritical fronts reduce accuracy.',
    limits: [
      {
        name: 'GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT',
        maximum: 16777216,
        reason: 'Bounds scratch storage and preserves exact per-axis indices in float32.',
        source:
          'modules/analysis/src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT',
        maximum: 256,
        reason: 'Bounds unrolled time-stepping nodes in one graph encoding.',
        source:
          'modules/analysis/src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters.ts'
      }
    ]
  },
  GPURasterTracerTransport: {
    tier: 'scale',
    limitation:
      'Face discharge stays fixed over the interval. Continuity requires matching pre-step depths and accepted runoff discharges. Use a separate forcing for rainfall or infiltration.',
    limits: [
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Fits the eight-word per-cell ledger within a 128 MiB storage binding.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      },
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS',
        maximum: 256,
        reason: 'Bounds graph and encoding costs. Each declared substep adds two command nodes.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      },
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT',
        maximum: 0.98,
        reason:
          'Leaves float32 rounding headroom in the combined advective and diffusive CFL test.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      }
    ]
  },
  GPURasterInundationRecord: {
    tier: 'scale',
    limitation:
      'Arrival and duration have the resolution of the supplied post-step samples. Submit accepted steps in order with consistent thresholds and debris factor.',
    limits: [
      {
        name: 'GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT',
        maximum: 268435455,
        reason:
          'Leaves uint32 indexing headroom for six packed statistic planes. Device storage and dispatch limits can reduce capacity.',
        source: 'modules/analysis/src/gpu-terrain/inundation-record/inundation-record-parameters.ts'
      }
    ]
  },
  GPURasterInfiltration: {
    tier: 'scale',
    limitation:
      'Assumes constant rain within each interval and fixed soil parameters over an event. Green–Ampt assumes homogeneous soil and omits dry-gap recovery. Surface water and routing are separate computations.',
    limits: [
      {
        name: 'GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds each four-word per-cell storage binding at 16 MiB.',
        source: 'modules/analysis/src/gpu-terrain/infiltration/raster-infiltration-parameters.ts'
      },
      {
        name: 'GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds local Green–Ampt bisection work per cell.',
        source: 'modules/analysis/src/gpu-terrain/infiltration/raster-infiltration-parameters.ts'
      }
    ]
  },
  GPUTerrainHydraulicErosion: {
    tier: 'scale',
    limitation:
      'Uses fixed time steps and clips sediment displacement to one cell per axis. Steep slopes and fast fronts can require shorter time steps.',
    limits: [
      {
        name: 'GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason:
          'Fits the 32-byte-per-cell hydraulic and thermal scratch buffers in core storage bindings.',
        source:
          'modules/analysis/src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT',
        maximum: 128,
        reason: 'Bounds unrolled time-stepping nodes in one graph encoding.',
        source:
          'modules/analysis/src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters.ts'
      }
    ]
  },
  GPUTerrainSedimentTransport: {
    tier: 'scale',
    limitation:
      'Uses first-order advection for one sediment material in a closed domain with prescribed flow. The donor Courant limit is one. Positive sediment face volumes below 2^-126 m³ reject the step. Direct runoff handoff handles one accepted, source-free step with zero starting depth remainder.',
    limits: [
      {
        name: 'GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT',
        maximum: 2097152,
        reason:
          'Bounds the packed three-word staggered face scratch binding on a one-cell-wide grid.',
        source:
          'modules/analysis/src/gpu-terrain/sediment-transport/terrain-sediment-transport-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT',
        maximum: 128,
        reason: 'Bounds unrolled time-stepping nodes in one graph encoding.',
        source:
          'modules/analysis/src/gpu-terrain/sediment-transport/terrain-sediment-transport-parameters.ts'
      }
    ]
  },
  GPUTerrainStreamPowerErosion: {
    tier: 'scale',
    limitation:
      'D8 routing and contributing area stay fixed during each timestep. Each discovered drainage level scans the raster, and a level budget can leave some basins without incision. Thermal relaxation is a single closed-boundary sweep.',
    limits: [
      {
        name: 'GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds the eight float32 thermal edge volumes per cell to a 32 MiB binding.',
        source:
          'modules/analysis/src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason: 'Bounds the number of graph-declared levels in each sweep.',
        source:
          'modules/analysis/src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters.ts'
      }
    ]
  },
  GPUTerrainRockfallEnsemble: {
    tier: 'scale',
    limitation:
      'Uses discrete sphere contact and straight center segments. Grazing contact and between-step energy peaks can be missed. Interior gaps, detected stalls and traversal exhaustion leave a realization unresolved.',
    limits: [
      {
        name: 'GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_CELL_COUNT',
        maximum: 1000000,
        reason: 'Bounds the native height-field sample count.',
        source:
          'modules/analysis/src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_REALIZATION_COUNT',
        maximum: 32767,
        reason: 'Each realization uses two slots in the native physics body layout.',
        source:
          'modules/analysis/src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason: 'Bounds encoded fixed steps, subject to the shared command-node budget.',
        source:
          'modules/analysis/src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS',
        maximum: 256,
        reason: 'Bounds the half-grid walk between accepted poses.',
        source:
          'modules/analysis/src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_VISITATION_BYTES',
        maximum: 33554432,
        reason: 'Bounds the exact cell-by-realization visitation bitset to 32 MiB.',
        source:
          'modules/analysis/src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters.ts'
      }
    ]
  },
  GPUVegetationStandModel: {
    tier: 'scale',
    limitation:
      'Each run starts from bare ground with fixed predictors. Competition uses four edge-sharing cells with closed tile boundaries. Positive cover below 2^-20 is cleared.',
    limits: [
      {
        name: 'GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds each cover state to 36 MiB for eight species plus total cover.',
        source: 'modules/analysis/src/gpu-terrain/vegetation-stand/vegetation-stand-parameters.ts'
      },
      {
        name: 'GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT',
        maximum: 8,
        reason: 'Bounds the per-cell species state and the number of output pairs.',
        source: 'modules/analysis/src/gpu-terrain/vegetation-stand/vegetation-stand-parameters.ts'
      },
      {
        name: 'GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the graph-declared annual rounds.',
        source: 'modules/analysis/src/gpu-terrain/vegetation-stand/vegetation-stand-parameters.ts'
      }
    ]
  },
  GPUTerrainTraversabilityCost: {
    tier: 'scale',
    limitation:
      'Scalar friction approximates directed routing and can admit profile-forbidden moves. Float32 DEM differences must fit before scaling. Overflow of the squared roughness residual sum makes a cell unusable.',
    limits: [
      {
        name: 'GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT',
        maximum: 256,
        reason: 'Bounds the per-frame table indexed by unsigned surface class.',
        source:
          'modules/analysis/src/gpu-terrain/traversability-cost/traversability-cost-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELL_COUNT',
        maximum: 536870911,
        reason:
          'Keeps eight directional planes addressable in uint32. Device binding limits also apply.',
        source:
          'modules/analysis/src/gpu-terrain/traversability-cost/gpu-terrain-traversability-cost.ts'
      },
      {
        name: 'window width',
        maximum: 7,
        reason: 'Bounds the square roughness and step stencil to 49 cells.',
        source:
          'modules/analysis/src/gpu-terrain/traversability-cost/gpu-terrain-traversability-cost.ts'
      }
    ]
  },
  GPURasterBlockCodec: {
    tier: 'scale',
    limitation:
      'Accepts one identity-calibrated float32 buffer band. Its BC4-style stream uses a custom layout, needs the original grid dimensions to decode and has no integrity check.',
    limits: [
      {
        name: 'GPU_RASTER_BLOCK_CODEC_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps packed offsets and padded dispatch indices within uint32.',
        source: 'modules/analysis/src/raster-analysis/block-codec/block-codec-parameters.ts'
      }
    ]
  },
  GPURasterBlockCompressedStatistics: {
    tier: 'scale',
    limitation:
      'Uses codec words and error bounds from the same encode. Bounds cover compression with the same validity, footprint and weights. Float32 arithmetic and affine rounding contribute separate error. Device storage limits apply to the inputs, outputs and zonal staging.',
    limits: [
      {
        name: 'GPU_RASTER_BLOCK_CODEC_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps packed raster addresses in uint32.',
        source: 'modules/analysis/src/raster-analysis/block-codec/block-codec-parameters.ts'
      },
      {
        name: 'GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS',
        maximum: 8,
        reason: 'Bounds each focal window to 289 cells.',
        source:
          'modules/analysis/src/raster-analysis/block-compressed-statistics/block-compressed-statistics-parameters.ts'
      },
      {
        name: 'GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT',
        maximum: 16777216,
        reason:
          'Keeps membership counts and bilinear axis indices exactly representable in float32.',
        source:
          'modules/analysis/src/raster-analysis/block-compressed-statistics/block-compressed-statistics-parameters.ts'
      },
      {
        name: 'bilinear affine intermediate magnitude',
        maximum: 2 ** 127,
        reason: 'Leaves headroom for float32 world deltas and inverse-affine numerators.',
        source:
          'modules/analysis/src/raster-analysis/block-compressed-statistics/block-compressed-statistics-parameters.ts'
      }
    ]
  },
  GPURasterWaveletTransform: {
    tier: 'scale',
    limitation:
      'Uses two-dimensional CDF 5/3 lifting on one dense uncalibrated sint32 band. The even phase starts at the local raster origin. Each lifting result must fit sint32. Device storage and dispatch limits apply, and source and reconstructed affines must have finite nonzero determinants.',
    limits: [
      {
        name: 'RASTER_GRID_MAXIMUM_CELL_COUNT',
        maximum: 4294967295,
        reason: 'Keeps source cell addresses within uint32.',
        source: 'modules/analysis/src/analysis-core/graph-support/raster-grid-metadata.ts'
      }
    ]
  },
  GPUAnalysisAwareCodecSelection: {
    tier: 'scale',
    limitation:
      'Requires one identity-calibrated float32 buffer band and a task adapter with fixed, identically ordered result rows. Scores only supplied candidates. Incomplete or empty comparisons are unscorable. All view bindings, scratch and command nodes must fit device and graph limits.',
    limits: [
      {
        name: 'GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CANDIDATE_COUNT',
        maximum: 16,
        reason: 'Bounds graph expansion and the serial candidate summary scan.',
        source:
          'modules/analysis/src/raster-analysis/analysis-aware-codec/analysis-aware-codec-parameters.ts'
      },
      {
        name: 'GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CELL_COUNT',
        maximum: 8388608,
        reason: 'Bounds full decoded scratch and keeps payload byte counts within uint32.',
        source:
          'modules/analysis/src/raster-analysis/analysis-aware-codec/analysis-aware-codec-parameters.ts'
      },
      {
        name: 'GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_ROW_COUNT',
        maximum: 8388608,
        reason: 'Bounds each row-proportional scratch view to 32 MiB.',
        source:
          'modules/analysis/src/raster-analysis/analysis-aware-codec/analysis-aware-codec-parameters.ts'
      }
    ]
  },
  GPURasterNeuralField: {
    tier: 'scale',
    limitation:
      'Fits packed float32 bands jointly on a planar grid. Decode shares the training CRS and normalized coordinate frame. Accuracy depends on the model and samples, especially when extrapolating.',
    limits: [
      {
        name: 'NEURAL_FIELD_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds whole-grid storage and compaction.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'storedParameterCount',
        maximum: 100000,
        reason: 'Bounds the packed weights, biases and fixed Fourier coefficients together.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'NEURAL_FIELD_MAXIMUM_BATCH_SIZE',
        maximum: 4096,
        reason: 'Fits each minibatch in at most sixteen dense gradient tiles.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'NEURAL_FIELD_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason:
          'Bounds unrolled training alongside the combined command, work and scratch budgets.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      }
    ]
  },
  GPURasterNeuralTileCodec: {
    tier: 'scale',
    limitation:
      'Fits one packed float32 band on a planar affine grid. Decode preserves the source footprint and interpolates only between two bracketing slices. Source-grid round-trip metrics measure error on paired cells. Model, dispatch, work, graph and device budgets can further restrict supported configurations.',
    limits: [
      {
        name: 'MAXIMUM_TILE_SIZE',
        maximum: 64,
        reason: 'Keeps core tiles within the representation-error report limit.',
        source:
          'modules/analysis/src/raster-analysis/neural-tile-codec/neural-tile-codec-parameters.ts'
      },
      {
        name: 'MAXIMUM_TILE_COUNT',
        maximum: 64,
        reason: 'Bounds unrolled tile fitting and decoding.',
        source:
          'modules/analysis/src/raster-analysis/neural-tile-codec/neural-tile-codec-parameters.ts'
      },
      {
        name: 'NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds Adam updates per tile alongside the shared graph budget.',
        source:
          'modules/analysis/src/raster-analysis/neural-tile-codec/neural-tile-codec-parameters.ts'
      },
      {
        name: 'MAXIMUM_DECODE_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds the total size of the decoded raster.',
        source:
          'modules/analysis/src/raster-analysis/neural-tile-codec/neural-tile-codec-parameters.ts'
      }
    ]
  },
  GPURepresentationErrorReport: {
    tier: 'scale',
    limitation:
      'Requires two bands on one grid and reports measured error for paired cells. All data and scratch bindings must fit the device. The largest tile scratch binding uses 104 bytes per tile. Texture inputs require an 8 × 8 gather workgroup and a 2D dispatch.',
    limits: [
      {
        name: 'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_SIZE',
        maximum: 64,
        reason: 'A 64-lane workgroup visits at most 64 cells per lane.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/representation-error-parameters.ts'
      },
      {
        name: 'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT',
        maximum: 67108863,
        reason: 'Keeps cooperative dispatch indices within uint32.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/representation-error-parameters.ts'
      },
      {
        name: 'MAXIMUM_REPRESENTATION_ERROR_CELL_COUNT',
        maximum: 4294967232,
        reason: 'Keeps cell offsets and up to 63 words of binding alignment within uint32.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/gpu-representation-error-report.ts'
      }
    ]
  },
  GPURasterPredictionConfidence: {
    tier: 'scale',
    limitation:
      'Requires aligned bands and an invertible affine. Temperature fitting requires logits and labeled predictions. An ensemble can have multiple loss minima. Extreme logits and sparse labels can underflow the scaled fit loss, yielding NaN for negativeLogLikelihood while retaining the selected temperature and fit status. Device binding, allocation and dispatch limits also apply.',
    limits: [
      {
        name: 'MAXIMUM_CLASS_COUNT',
        maximum: 32,
        reason: 'Bounds per-thread class probabilities and class votes.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      },
      {
        name: 'MAXIMUM_MEMBER_COUNT',
        maximum: 16,
        reason: 'Bounds private member losses in the ensemble objective.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Bounds per-cell scratch storage and preserves exact cell counts.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      },
      {
        name: 'MAXIMUM_INPUT_VALUE_COUNT',
        maximum: 33554432,
        reason: 'Fits the packed float32 stack in a 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      },
      {
        name: 'MAXIMUM_BIN_COUNT',
        maximum: 64,
        reason: 'Bounds the final merge over reliability bins.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      },
      {
        name: 'MAXIMUM_TEMPERATURE_ITERATIONS',
        maximum: 32,
        reason: 'Bounds the declared hierarchy of temperature objective evaluations.',
        source:
          'modules/analysis/src/raster-analysis/prediction-confidence/prediction-confidence-parameters.ts'
      }
    ]
  },
  GPURasterDiffusion: {
    tier: 'scale',
    limitation:
      'Requires square planar cells. Each cell needs 16 bytes of face weights in one storage binding. The explicit route requires a Courant number of at most 0.25, and the bounded Jacobi route may commit an iterate above tolerance.',
    limits: [
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps four packed face indices per cell within uint32, subject to device limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      },
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_STEP_COUNT',
        maximum: 1024,
        reason: 'Bounds the number of time steps declared in a single graph.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      },
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason: 'Bounds Jacobi updates in each implicit time step.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      }
    ]
  },
  GPUAcousticWaveField: {
    tier: 'scale',
    limitation:
      'Requires an orthogonal planar raster, constant density and a fixed time step. Both affine spacings enter the CFL bound, and the shortest declared wavelength spans at least 16 cells on each axis. Invalid initial input refuses the submission. A failed trial preserves the last accepted step.',
    limits: [
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT',
        maximum: 2 ** 24,
        reason: 'Fits two float32 face velocities per cell in one baseline WebGPU binding.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT',
        maximum: 1024,
        reason: 'Bounds the time-step command nodes declared per submission.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS',
        maximum: 2 ** 24,
        reason: 'Bounds the persistent cursor and waveform indices.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT',
        maximum: 256,
        reason: 'Bounds each static source or receiver location table.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT',
        maximum: 2 ** 25,
        reason: 'Fits the float32 source waveform table in one baseline WebGPU binding.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_PROPAGATION_WAVELENGTHS',
        maximum: 16,
        reason: 'Bounds cumulative dispersion over the highest modeled frequency.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE',
        maximum: 2 ** 100,
        reason: 'Leaves float32 headroom for the stencil and source increments.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      }
    ]
  },
  GPURasterSpectralPoisson: {
    tier: 'scale',
    limitation:
      'Requires a complete orthogonal planar grid. Unsupported forcing, invalid alpha or arithmetic range failures invalidate the whole result. Each FFT input supports at most 174 binary exponent steps among its nonzero components.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION',
        maximum: 2048,
        reason: 'Fits the published FFT axis limit before device dispatch and storage checks.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/gpu-raster-spectral-poisson.ts'
      },
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_MIRRORED_DIMENSION',
        maximum: 1024,
        reason: 'Mirroring doubles both axes before the FFT.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/gpu-raster-spectral-poisson.ts'
      },
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA',
        maximum: 2 ** 124,
        reason: 'Leaves float32 headroom for both affine axis terms and a normal reciprocal.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/spectral-poisson-parameters.ts'
      }
    ]
  },
  GPUViewFactorHits: {
    tier: 'scale',
    limitation:
      'Samples axis-aligned stepped rasters in native planar units. Missing cells, traversal exhaustion, omitted wall hits and payload truncation clear completeness. Complete factors still have Monte Carlo error.',
    limits: [
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT',
        maximum: 65534,
        reason:
          'Keeps source and target IDs and reserved ray outcomes in a packed uint32 sort key.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT',
        maximum: 8192,
        reason: 'Bounds samples and distinct targets per source facet.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT',
        maximum: 4194304,
        reason: 'Bounds the total rays and radix sort storage.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS',
        maximum: 4096,
        reason: 'Bounds the raster traversal length of each ray.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES',
        maximum: 33554432,
        reason: 'Bounds the retained target and weight payload at eight bytes per pair.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      }
    ]
  },
  GPURadiositySolve: {
    tier: 'scale',
    limitation:
      'Requires certified, contracting CSR with sorted unique targets and finite materials. Uses directional factors as supplied. Escaped rays contribute zero incoming radiosity.',
    limits: [
      {
        name: 'GPU_RADIOSITY_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the number of declared Jacobi updates.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT',
        maximum: 65534,
        reason: 'Bounds the number of material and result rows.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT',
        maximum: 4194304,
        reason: 'Bounds the number of paired CSR payload slots.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT',
        maximum: 8192,
        reason: 'Bounds the validation and sparse multiply work per row.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      }
    ]
  },
  GPUReactionDiffusion: {
    tier: 'scale',
    limitation:
      'Requires an orthogonal planar raster. The explicit diffusion bound applies to the two affine axis spacings. The nonlinear reaction can require a smaller step. A refused trial preserves the last accepted state.',
    limits: [
      {
        name: 'GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT',
        maximum: 16777216,
        reason: 'Each packed two-species state fits one core 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters.ts'
      },
      {
        name: 'GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT',
        maximum: 2048,
        reason: 'Bounds the number of explicitly declared time-stepping nodes per submission.',
        source:
          'modules/analysis/src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters.ts'
      }
    ]
  },
  GPURasterCellularAutomaton: {
    tier: 'scale',
    limitation:
      'Rules use pixel offsets and see only the neighbor sum or the count of one state. Active out-of-range states freeze and are excluded from the aggregate. Device storage limits also apply.',
    limits: [
      {
        name: 'MAXIMUM_CELLULAR_AUTOMATON_STATES',
        maximum: 16,
        reason: 'Each transition stores its next state in four bits.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/cellular-automaton-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELLULAR_AUTOMATON_STEPS',
        maximum: 128,
        reason: 'Bounds the number of time-stepping dispatches declared in the graph.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/cellular-automaton-parameters.ts'
      },
      {
        name: 'width * height * max(1, maximumSteps)',
        maximum: 4294967295,
        reason: 'Keeps the total change count representable in uint32.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/gpu-raster-cellular-automaton.ts'
      }
    ]
  },
  GPUWaveFunctionCollapse: {
    tier: 'scale',
    limitation:
      'Uses equal tile weights and finite four-neighbor adjacency. Propagation is parallel and observations are sequential. All attempts share the sweep budget, so a satisfiable tile set can still yield a partial or contradictory result.',
    limits: [
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT',
        maximum: 32,
        reason: 'A tile domain or adjacency set occupies one uint32 bitmask.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      },
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_CELL_COUNT',
        maximum: 65536,
        reason: 'The observation key reserves 16 bits for the row-major cell index.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      },
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the unrolled graph of propagation, reduction and advance commands.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      },
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_RESTARTS',
        maximum: 32,
        reason: 'Bounds additional attempts within a submission.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      }
    ]
  },
  GPUWaveFunctionCollapsePropagation: {
    tier: 'scale',
    limitation:
      'Revises domains on finite four-neighbor grids. A stable domain can contain several tiles. A zero-sweep submission republishes input masks without checking adjacency.',
    limits: [
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT',
        maximum: 32,
        reason: 'A tile domain or adjacency set occupies one uint32 bitmask.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      },
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_CELL_COUNT',
        maximum: 65536,
        reason: 'Uses the same bounded grid and reduction configuration as the tile solver.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      },
      {
        name: 'MAXIMUM_WAVE_FUNCTION_COLLAPSE_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the number of propagation sweeps declared in the graph.',
        source:
          'modules/analysis/src/raster-analysis/wave-function-collapse/wave-function-collapse-parameters.ts'
      }
    ]
  },
  GPUNeuralCellularAutomaton: {
    tier: 'scale',
    limitation:
      'Runs inference with caller-supplied weights and fixed zero-padded Sobel perception in pixel coordinates. Float32 differences near activation and liveness thresholds can change long trajectories.',
    limits: [
      {
        name: 'channelCount',
        maximum: 32,
        reason: 'Bounds the channel loop and keeps the dense perception width at most 96.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'hiddenWidth',
        maximum: 256,
        reason: 'Keeps the two dense layers within the dense parameter limit.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'maximumSteps',
        maximum: 64,
        reason: 'Bounds the number of simulation steps declared in the graph.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'planned multiply-accumulate count',
        maximum: 5_000_000_000,
        reason: 'Bounds the dense products and stencil taps per submission.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton.ts'
      },
      {
        name: 'scratchByteLength',
        maximum: 268_435_456,
        reason: 'Bounds logical transient storage before graph lifetime reuse.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton.ts'
      }
    ]
  },
  GPUPhysarumNetwork: {
    tier: 'scale',
    limitation:
      'Uses native raster-cell distances on a planar grid. Floating-point sensing and trigonometry can change long trajectories across devices. Device dispatch and storage limits also apply.',
    limits: [
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION',
        maximum: 65535,
        reason: 'Preserves subcell precision in float32 agent positions.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT',
        maximum: 33554432,
        reason: 'Fits each scalar raster scratch binding in the core 128 MiB storage limit.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT',
        maximum: 1000000,
        reason: 'Bounds atomic contention and keeps deposits within uint32 even at one cell.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT',
        maximum: 64,
        reason: 'Bounds the number of time-stepping dispatches declared per submission.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      }
    ]
  },
  GPUTensorFieldStreetTracing: {
    tier: 'scale',
    limitation:
      'Conservative raster occupancy can trim streets that would fit by exact distance. Ambiguous near-singular intervals stop tracing, and pruning can trim a closed candidate. Spacing applies before endpoint snapping. Positive snap tolerance uses same-cell endpoints and leaves near misses along line interiors disconnected.',
    limits: [
      {
        name: 'MAXIMUM_GRID_AXIS',
        maximum: 4096,
        reason: 'Bounds each axis for raster dispatch and occupancy indexing.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'MAXIMUM_GRID_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds field and occupancy scratch per raster.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT',
        maximum: 64,
        reason: 'Bounds the basis loop per cell.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/street-tracing-parameters.ts'
      },
      {
        name: 'MAXIMUM_SEED_COUNT',
        maximum: 4096,
        reason: 'Bounds the seed priority key and total candidate vertex scratch.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'MAXIMUM_STEPS_PER_DIRECTION',
        maximum: 128,
        reason: 'Bounds RK2 steps and vertices offered by each candidate street.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the number of GPU pruning rounds declared in the graph.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'MAXIMUM_INTERSECTION_CAPACITY',
        maximum: 262144,
        reason: 'Bounds the noding delegate’s candidate table and scratch.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing.ts'
      },
      {
        name: 'STREET_TRACING_MAXIMUM_RAW_ELEVATION',
        maximum: 1.5e38,
        reason: 'Keeps the subtraction of two accepted raw elevation samples in float32 range.',
        source:
          'modules/analysis/src/gpu-network/tensor-street-tracing/street-tracing-parameters.ts'
      }
    ]
  },
  GPURasterFireSpread: {
    tier: 'scale',
    limitation:
      'The discrete stencil approximates a continuous front. Off-stencil spread can be substantially slower at high ellipse ratios. A budget exit can leave tentative arrival times and unreached cells.',
    limits: [
      {
        name: 'GPU_RASTER_FIRE_SPREAD_MAXIMUM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the number of gated relaxation rounds declared in the graph.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/gpu-raster-fire-spread.ts'
      },
      {
        name: 'GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH',
        maximum: 16,
        reason: 'Bounds the dynamic range of directional spread rates.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/fire-spread-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELL_COUNT',
        maximum: 1073741824,
        reason: 'Fits four physics words per cell in uint32 addressing before device limits.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/gpu-raster-fire-spread.ts'
      }
    ]
  },
  GPURasterTravelTime: {
    tier: 'scale',
    limitation:
      'Uses first-order, float32 isotropic updates. A sweep budget exit can leave tentative times and unreached cells.',
    limits: [
      {
        name: 'GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds unrolled red-black sweep nodes and convergence reductions.',
        source: 'modules/analysis/src/raster-analysis/travel-time/gpu-raster-travel-time.ts'
      }
    ]
  },
  GPUCrowdSimulation: {
    tier: 'scale',
    limitation:
      'A common navigation field and local force model can stall or leave overlapping agents. Walls constrain agent centers. Visited buckets above the force budget set candidateOverflow.',
    limits: [
      {
        name: 'GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT',
        maximum: 65535,
        reason: 'Bounds scratch storage and keeps occupancy and arrival counts exact.',
        source:
          'modules/analysis/src/raster-analysis/crowd-simulation/crowd-simulation-parameters.ts'
      },
      {
        name: 'GPU_CROWD_SIMULATION_MAXIMUM_STEPS',
        maximum: 16,
        reason: 'Bounds the number of grid rebuilds and force passes in the graph.',
        source:
          'modules/analysis/src/raster-analysis/crowd-simulation/crowd-simulation-parameters.ts'
      },
      {
        name: 'GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL',
        maximum: 32,
        reason: 'Bounds the ordered candidate scan in each of at most nine buckets.',
        source:
          'modules/analysis/src/raster-analysis/crowd-simulation/crowd-simulation-parameters.ts'
      },
      {
        name: 'CROWD_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds raster and grid-index storage. Device binding limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/crowd-simulation/crowd-simulation-parameters.ts'
      },
      {
        name: 'CROWD_MAXIMUM_AXIS_LENGTH',
        maximum: 4096,
        reason: 'Bounds raster dispatch dimensions and protects float32 subcell precision.',
        source:
          'modules/analysis/src/raster-analysis/crowd-simulation/crowd-simulation-parameters.ts'
      }
    ]
  },
  GPUScalarFieldPersistence: {
    tier: 'scale',
    limitation:
      'Uses calibrated float32 samples and four- or eight-neighbor raster adjacency. Contention in the merge tree can increase work.',
    limits: [
      {
        name: 'GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Bounds merge-tree scratch storage, splice rounds and pair capacity.',
        source:
          'modules/analysis/src/raster-analysis/scalar-field-persistence/scalar-field-persistence-parameters.ts'
      }
    ]
  },
  GPUContourBoxplot: {
    tier: 'scale',
    limitation:
      'Uses only common observed cells on one grid. The contours are cell boundaries of raster masks. Nonzero band scales must pack as normal float32, and a solve can exhaust its round budget and leave partial topology counts.',
    limits: [
      {
        name: 'MAXIMUM_CONTOUR_BOXPLOT_MEMBERS',
        maximum: 16,
        reason: 'Bounds the all-pairs depth work and the number of topology solves.',
        source: 'modules/analysis/src/raster-analysis/contour-boxplot/contour-boxplot-parameters.ts'
      },
      {
        name: 'MAXIMUM_CONTOUR_BOXPLOT_CELLS',
        maximum: 65536,
        reason: 'Keeps the largest pair-indicator binding below 64 MiB.',
        source: 'modules/analysis/src/raster-analysis/contour-boxplot/contour-boxplot-parameters.ts'
      },
      {
        name: 'MAXIMUM_CONTOUR_BOXPLOT_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the unrolled rounds for each foreground or background solve.',
        source: 'modules/analysis/src/raster-analysis/contour-boxplot/contour-boxplot-parameters.ts'
      }
    ]
  },
  GPUSegmentationTopologyCleanup: {
    tier: 'scale',
    limitation:
      'Processes one buffer-backed raster. Samples and thresholds must be signed zero or normal float32 in [0, 1]. Missing cells and incompatible donor boundaries can preserve holes. Solver exhaustion can publish a partial result.',
    limits: [
      {
        name: 'GPU_SEGMENTATION_TOPOLOGY_CLEANUP_MAXIMUM_PADDED_CELL_COUNT',
        maximum: 262144,
        reason: 'Includes the exterior halo in the persistence grid and bounds merge-tree scratch.',
        source:
          'modules/analysis/src/raster-analysis/segmentation-topology-cleanup/gpu-segmentation-topology-cleanup.ts'
      },
      {
        name: 'MAXIMUM_FORBIDDEN_ADJACENCIES',
        maximum: 32,
        reason: 'Bounds the class-pair comparisons at each four-edge contact.',
        source:
          'modules/analysis/src/raster-analysis/segmentation-topology-cleanup/segmentation-topology-cleanup-parameters.ts'
      },
      {
        name: 'MAXIMUM_CLEANUP_ITERATIONS',
        maximum: 64,
        reason: 'Bounds graph growth from the four GPU-gated component solves.',
        source:
          'modules/analysis/src/raster-analysis/segmentation-topology-cleanup/segmentation-topology-cleanup-parameters.ts'
      }
    ]
  },
  GPUInstanceDeduplication: {
    tier: 'reference',
    limitation:
      'Box selection is serial after pair preparation. Float32 IoU and score decay can differ from the float64 CPU twin at rounding boundaries. Mask pair capacity and the convergence budget can leave a partial partition.',
    limits: [
      {
        name: 'MAXIMUM_DEDUPLICATION_BOX_COUNT',
        maximum: 1024,
        reason: 'Bounds the hard-NMS bitmask and greedy resolve.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT',
        maximum: 256,
        reason: 'Bounds the IoU matrix and repeated serial reranking.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_INSTANCE_COUNT',
        maximum: 256,
        reason: 'Bounds the overlap table and parent walks.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_TILE_COUNT',
        maximum: 16,
        reason: 'Bounds the number of tile pairs.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_PAIR_CAPACITY',
        maximum: 32640,
        reason: 'Allows one slot per unordered pair at the instance limit.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT',
        maximum: 4194304,
        reason:
          'Bounds the label atlas binding and keeps cell totals exactly representable in float32.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the number of GPU-gated union rounds compiled in the graph.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      }
    ]
  },
  GPUSignedDistanceField: {
    tier: 'scale',
    limitation:
      'Uses float32 distances in a shared planar frame. Parity reduces complete rings in subtrees wholly to the right of the sample. Overlapping edge boxes can still force a nearly full distance traversal per sample.',
    limits: [
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Keeps each dense output plane at or below 16 MiB.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      },
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT',
        maximum: 65536,
        reason: 'Bounds the complete binary edge hierarchy to 17 levels.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      },
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE',
        maximum: 2 ** 60,
        reason: 'Keeps coordinate differences and their products within float32 range.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      }
    ]
  },
  GPUWeightedVoronoiField: {
    tier: 'reference',
    limitation:
      'Exact allocation uses shader precision. Additive norms below 2^-126 become zero and can tie with coincident seeds. Jump flooding can miss disconnected regions or seeds lost at shared anchors and has no guaranteed error bound.',
    limits: [
      {
        name: 'WEIGHTED_VORONOI_MAXIMUM_SEED_COUNT',
        maximum: 1024,
        reason: 'Bounds the exact tile workgroup storage for candidate seeds.',
        source:
          'modules/analysis/src/raster-analysis/weighted-voronoi/weighted-voronoi-parameters.ts'
      },
      {
        name: 'WEIGHTED_VORONOI_MAXIMUM_CELL_COUNT',
        maximum: 16777216,
        reason: 'Keeps each raster plane at or below 64 MiB.',
        source:
          'modules/analysis/src/raster-analysis/weighted-voronoi/weighted-voronoi-parameters.ts'
      },
      {
        name: 'WEIGHTED_VORONOI_MAXIMUM_DIMENSION',
        maximum: 16384,
        reason: 'Caps the jump-flood schedule at 14 halving passes.',
        source:
          'modules/analysis/src/raster-analysis/weighted-voronoi/weighted-voronoi-parameters.ts'
      },
      {
        name: 'WEIGHTED_VORONOI_MAXIMUM_EXACT_PAIR_COUNT',
        maximum: 268435456,
        reason: 'Bounds worst-case exact cell–seed evaluations when no tile candidates are pruned.',
        source:
          'modules/analysis/src/raster-analysis/weighted-voronoi/weighted-voronoi-parameters.ts'
      }
    ]
  },
  GPURasterMaskPolygons: {
    tier: 'scale',
    limitation:
      'Requires raw uint32 classes and a uniform, representable affine cell area. Eight-connectivity can produce rings that revisit a corner. Float32 placement must preserve the affine orientation and resolve edges within 1/16 cell. The optional GeoArrow materializer rejects a local origin that collapses an edge in float64. Coverage is unsimplified after exact collinearity cleanup.',
    limits: [
      {
        name: 'GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Keeps the largest ring trace binding at 16 MiB.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      },
      {
        name: 'output.ringOffsets.length - 1 and output.polygonOffsets.length - 1',
        maximum: 262144,
        reason: 'Bounds live ring and polygon rows before their terminal offsets.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      },
      {
        name: 'MAXIMUM_VERTEX_COUNT',
        maximum: 1310720,
        reason: 'Allows up to five closed-ring vertex rows per input cell.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      }
    ]
  },
  GPUVolumeIsosurface: {
    tier: 'scale',
    limitation:
      'Resolves shared-face ambiguity and fills the resulting cube contours independently. Volume boundaries and missing samples can leave open edges.',
    limits: [
      {
        name: 'GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES',
        maximum: 8388608,
        reason: 'Bounds the vertex-slot scan storage and keeps required counts exact in uint32.',
        source:
          'modules/analysis/src/raster-analysis/volume-isosurface/volume-isosurface-parameters.ts'
      },
      {
        name: 'output.positions.length and output.triangles.length',
        maximum: 11184810,
        reason: 'Fits packed mesh rows of 12 bytes in the core 128 MiB storage binding.',
        source: 'modules/analysis/src/raster-analysis/volume-isosurface/gpu-volume-isosurface.ts'
      }
    ]
  },
  GPUVolumeVoxelization: {
    tier: 'scale',
    limitation:
      'Solid fill uses normalized float32 vertices and assumes a watertight mesh without duplicate faces. Use tile-local coordinates for thin features. Open meshes can fill exterior cells under literal parity. Translated or rescaled footprint refinement can revisit all active feature edges at each boundary cell.',
    limits: [
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS',
        maximum: 8192,
        reason: 'Keeps half-integer cell centers exact and matches the splat grid axis limit.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES',
        maximum: 33554432,
        reason:
          'Bounds combined occupancy and density and fits point representative scratch in a core binding.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES',
        maximum: 32,
        reason: 'Bounds the number of footprint rasterization passes and their command nodes.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS',
        maximum: 1048576,
        reason:
          'Bounds geometry planes and per-row scratch. Offset planes may add one terminal row.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS',
        maximum: 1048576,
        reason: 'Bounds footprint crossing and sort storage per feature.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES',
        maximum: 33554432,
        reason: 'Bounds triangle-box or triangle-column candidate work per submission.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_VOXELIZATION_MAXIMUM_LOCAL_COORDINATE',
        maximum: 1048576,
        reason: 'Bounds normalized triangle XYZ and footprint XY in voxel units.',
        source: 'modules/analysis/src/raster-analysis/voxelization/voxelization-parameters.ts'
      }
    ]
  },
  GPUEmptySpaceSkipField: {
    tier: 'scale',
    limitation:
      'Uses dense occupancy grids. Volume traversal needs a completeness certificate or caller authority, and exact first hits apply to endpoints quantized to 1/256 cell.',
    limits: [
      {
        name: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS',
        maximum: 8192,
        reason: 'Bounds the line-tree depth and matches the dense voxelizer axis limit.',
        source:
          'modules/analysis/src/raster-analysis/empty-space-skip/empty-space-skip-parameters.ts'
      },
      {
        name: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Fits six packed uint32 directional distances per cell in a core storage binding.',
        source:
          'modules/analysis/src/raster-analysis/empty-space-skip/empty-space-skip-parameters.ts'
      },
      {
        name: 'GPU_EMPTY_SPACE_SKIP_MAXIMUM_ENDPOINT_TICKS',
        maximum: 4194304,
        reason: 'Bounds each signed endpoint component and keeps coordinate differences in int32.',
        source:
          'modules/analysis/src/raster-analysis/empty-space-skip/empty-space-skip-parameters.ts'
      }
    ]
  },
  GPULabelSurfaceNets: {
    tier: 'scale',
    limitation:
      'Volume boundaries and missing samples can leave open edges. Label junctions and checkerboard faces can be non-manifold, and smoothing can collapse triangles.',
    limits: [
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES',
        maximum: 1024,
        reason: 'Bounds float32 position spacing in the sample lattice.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES',
        maximum: 2097152,
        reason: 'Bounds cell-sized scratch and keeps required counts exact in uint32.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS',
        maximum: 32,
        reason: 'Each constrained smoothing sweep adds its own graph command nodes.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'output.positions.length and output.triangles.length',
        maximum: 11184810,
        reason: 'Fits 12-byte mesh rows in the core 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      }
    ]
  },
  GPUIsolines: {
    limits: [
      {
        name: 'domain samples',
        maximum: 2147483647,
        reason: 'Two raster-edge families must fit in uint32 edge identifiers.',
        source: 'modules/analysis/src/raster-analysis/isolines/isolines-tile.ts'
      },
      {
        name: 'owned cells * levels.length * 2',
        maximum: 4294967295,
        reason: 'Compact segment counts and scan offsets use uint32.',
        source: 'modules/analysis/src/raster-analysis/isolines/isolines-tile.ts'
      }
    ],
    limitation:
      'Tile ownership rectangles must partition domain cells; stitched polylines are tile-local fragments. Placement uses a shared extent with row zero at minY, not the grid affine.'
  },
  GPUHDBSCAN: {
    tier: 'scale',
    limits: [
      {
        name: 'positions.length',
        maximum: 4194304,
        reason:
          'Default BVH core distances; compact BVH and tree scratch are device-binding bound, up to 4,194,304 rows.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      },
      {
        name: 'minimumSamples',
        maximum: 32,
        reason: 'Bounds the indexed per-query top-k list.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      },
      {
        name: 'positions.length (coreDistanceSearch neighbor-search)',
        maximum: 1048576,
        reason: 'Explicit packed CSR reference; planar points without times only.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      }
    ],
    limitation:
      'Planar HDBSCAN or scaled space-time HDBSCAN; scikit-learn Euclidean EOM defaults. Equal-distance MST ties use input row order. The spatial BVH lower bound does not prune by time.'
  },
  GPUGeodesicPairs: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 200,
        reason: 'Bounded per-pair float32 Vincenty work.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-pairs.ts'
      }
    ],
    limitation:
      'WGS84 inverse within 0.02 radians of an antipode uses a sphere fallback with converged=0 and approximation=1. Spherical midpoints within 1e-6 radians of an antipode are NaN. See docs/api/gpu-spatial-analysis/geodesic-precision.md for measured arithmetic envelopes and pending GPU certification. Aligned GraphVectorView origin, target and output rows support chunked pairs; iteration and precision limits remain per pair.'
  },
  GPUGeodesicDestination: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 200,
        reason: 'Bounded per-row float32 Vincenty work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-destination.ts'
      }
    ],
    limitation:
      'Float32 coordinates and bounded Vincenty iteration; unconverged results are published with iterationLimitReached=1. Nonzero-distance arrivals with abs(cos(latitude)) <= 0.03 report approximation=1 because azimuth is ill-conditioned. WGS84 and sphere envelopes are documented in docs/api/gpu-spatial-analysis/geodesic-precision.md; arbitrary custom ellipsoids are outside those measurements. Aligned GraphVectorView origin, bearing, distance and output rows support chunked input; iteration and precision limits remain per row.'
  },
  ...Object.fromEntries(
    [
      'GPUGeographicallyTemporallyWeightedRegression',
      'GPUMultiscaleGeographicallyTemporallyWeightedRegression'
    ].map(exportName => [
      exportName,
      {
        tier:
          exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? ('scale' as const)
            : ('reference' as const),
        limits: [
          ...(exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? [
                {
                  name: 'rows (indexed finite-support)',
                  maximum: 16777216,
                  reason:
                    'Default grid for bisquare or explicit Gaussian cutoff without bandwidthSearch; device-binding bound.',
                  source:
                    'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
                }
              ]
            : []),
          {
            name: 'rows (reference)',
            maximum: 32768,
            reason: 'Exhaustive local weighted least squares and serial bounded summaries.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
          },
          {
            name: 'predictorCount',
            maximum: 11,
            reason: 'Private dense Cholesky systems.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
          },
          {
            name: 'adaptive bandwidth',
            maximum: 128,
            reason: 'Private nearest-neighbour distance list, including self.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gtwr-bandwidth-search.ts'
          },
          {
            name: 'bandwidthSearch.maximumIterations',
            maximum: 32,
            reason:
              'Nested golden-section searches unroll into commands; the 32768-command budget additionally limits combinations.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gtwr-bandwidth-search.ts'
          }
        ],
        limitation:
          exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? 'Planar native metric; default grid for finite support without bandwidthSearch, device-binding bound up to 16,777,216 rows. Explicit brute-force, untruncated Gaussian and bandwidth search retain the 32,768-row reference. Gaussian cutoff truncates support; output.status reports profile-search convergence and requires bandwidthSearch. Profile search assumes unimodality and adaptive ties can be nonsmooth.'
            : 'Planar native metric; multiscale initialization explicitly retains the 32,768-row reference. searchStructure and gaussianCutoff are unsupported. Golden-section profile search assumes unimodality, tests endpoints and reports interval convergence; adaptive neighbour ties can make the objective nonsmooth.'
      }
    ])
  ),
  GPUForestInference: {
    tier: 'scale',
    limitation:
      'Numerical splits and constant leaves only; caller-supplied models, float32 features and scores. Aligned GraphVectorView feature and output records support chunked batches; feature-major chunks contain all columns for their batch. No DART, categorical splits, multi-target trees or fitting.',
    limits: [
      ...[
        ['treeCount', 1024, 'Bounded traversal per row.'],
        ['maximumDepth', 64, 'Bounded sparse tree walk.'],
        ['nodeCount', 1048576, 'Sparse node storage is at most 24 MiB.'],
        ['featureCount', 256, 'Bounded feature index.'],
        ['outputCount', 32, 'Per-invocation score array.'],
        [
          'rowCount',
          4294967295,
          'Total rows use uint32; aligned GraphVectorView batches and reusable scratch must fit device bindings.'
        ],
        ['rasterStack.bands.length', 16, 'One preparation dispatch per band.'],
        [
          'worst-case work',
          5000000000,
          'Per-batch traversal and score accumulation work; split aligned row records into batches.'
        ]
      ].map(([name, maximum, reason]) => ({
        name: String(name),
        maximum: Number(maximum),
        reason: String(reason),
        source: 'modules/analysis/src/dataframe-analysis/forest-inference/gpu-forest-inference.ts'
      }))
    ]
  },
  GPUPermutationImportance: {
    tier: 'scale',
    limitation:
      'Uses a fitted graph predictor and packed float32 features. Work, graph and device binding budgets apply. Extreme float32 losses can report NaN with cleared validity, and terms below the fixed-point unit can round away.',
    limits: [
      {
        name: 'GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT',
        maximum: 1048576,
        reason: 'Bounds the packed per-row sort and score scratch.',
        source:
          'modules/analysis/src/dataframe-analysis/permutation-importance/permutation-importance-parameters.ts'
      },
      {
        name: 'GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT',
        maximum: 256,
        reason: 'Bounds the built-in linear predictor’s per-row dot product.',
        source:
          'modules/analysis/src/dataframe-analysis/permutation-importance/permutation-importance-parameters.ts'
      },
      {
        name: 'GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT',
        maximum: 64,
        reason: 'Bounds the per-feature summary over repeated losses.',
        source:
          'modules/analysis/src/dataframe-analysis/permutation-importance/permutation-importance-parameters.ts'
      },
      {
        name: 'GPU_PERMUTATION_IMPORTANCE_MAXIMUM_WORK',
        maximum: 16777216,
        reason: 'Caps rowCount * featureCount * repeatCount before adapter and sort work.',
        source:
          'modules/analysis/src/dataframe-analysis/permutation-importance/permutation-importance-parameters.ts'
      },
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounds graph expansion, including predictor nodes and permutation passes.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      }
    ]
  },
  GPUSpaceTimeKriging: {
    limitation:
      'Auto scans up to 4096 samples and uses the metric grid above that count. Aligned GraphVectorView queries, queryTimes and outputs support chunked query records; shared samples remain packed. Local solver and candidate-list caps remain.',
    tier: 'scale',
    limits: [
      {
        name: 'positions.length',
        maximum: 1073741808,
        reason:
          'Indexed samples are device-binding bound, up to 1,073,741,808; auto selects the exact metric grid above 4096 samples.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-space-time-kriging.ts'
      },
      {
        name: 'positions.length (sampleIndex brute-force)',
        maximum: 1048576,
        reason: 'Explicit exhaustive reference scans every sample per query.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-space-time-kriging.ts'
      }
    ]
  },
  GPURasterFalseDiscoveryRateMask: {
    limitation:
      'Exact integer ranks support at most 2,147,483,648 cells, subject to sort and device binding limits.',
    limits: [
      {
        name: 'cellCount',
        maximum: 2147483648,
        reason: 'Published sort ceiling and exact integer ranks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-multiple-testing-adjustment.ts'
      },
      {
        name: 'histogram bins',
        maximum: 65536,
        reason: 'The published histogram clears and bins in one bounded dispatch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-raster-false-discovery-rate-mask.ts'
      }
    ]
  },
  GPURasterOpticalFlow: {
    tier: 'scale',
    limitation:
      'Uses caller-supplied weights and co-registered images. One invalid sample rejects the pair. Axes below 128 pixels use singleton-axis sampling outside torchvision’s supported domain.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_AXIS',
        maximum: 512,
        reason:
          'Each axis is a multiple of eight and has at least 64 pixels for the correlation pyramid.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS',
        maximum: 65536,
        reason: 'Caps quadratic all-pairs correlation storage at 1,024 × 1,024 float32 values.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS',
        maximum: 24,
        reason: 'Bounds refinement dispatches and optional full-resolution history.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      }
    ]
  },
  GPUVideoPointTracking: {
    tier: 'scale',
    limitation:
      'Uses caller-supplied weights and dense query-to-frame correlation. An invalid RGB sample or failed shared neural-stage certificate invalidates the clip. Square model grids define the pinned PyTorch parity scope. Keep terminal components within 1e38 for multi-grid float32 averaging.',
    limits: [
      {
        name: 'MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS',
        maximum: 4096,
        reason: 'Bounds source raster indexing and resize work.',
        source:
          'modules/analysis/src/raster-analysis/video-point-tracking/video-point-tracking-parameters.ts'
      },
      {
        name: 'MAXIMUM_BOOTS_TAPIR_MODEL_AXIS',
        maximum: 512,
        reason: 'Axes are multiples of 16. Device limits also bound activations and cost volumes.',
        source:
          'modules/analysis/src/raster-analysis/video-point-tracking/video-point-tracking-parameters.ts'
      },
      {
        name: 'MAXIMUM_BOOTS_TAPIR_FRAME_COUNT',
        maximum: 64,
        reason: 'Bounds offline temporal mixing.',
        source:
          'modules/analysis/src/raster-analysis/video-point-tracking/video-point-tracking-parameters.ts'
      },
      {
        name: 'MAXIMUM_BOOTS_TAPIR_QUERY_COUNT',
        maximum: 256,
        reason: 'Bounds dense initialization and per-query mixer activations.',
        source:
          'modules/analysis/src/raster-analysis/video-point-tracking/video-point-tracking-parameters.ts'
      },
      {
        name: 'MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS',
        maximum: 3,
        reason: 'Each grid contributes up to four rounds to the unrolled graph.',
        source:
          'modules/analysis/src/raster-analysis/video-point-tracking/video-point-tracking-parameters.ts'
      }
    ]
  },
  GPURasterMonocularDepth: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights. Global attention scales quadratically in patch count, and one invalid RGB sample invalidates the entire image. Depth is relative within the image.',
    limits: [
      {
        name: 'MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE',
        maximum: 518,
        reason:
          'Default per-axis cap. An explicit multiple of 14 must fit the device and graph limits.',
        source: 'modules/analysis/src/raster-analysis/monocular-depth/monocular-depth-parameters.ts'
      }
    ]
  },
  GPUImageMultiviewDepth: {
    tier: 'scale',
    limitation:
      'Uses caller-supplied DA3 Small weights and patch-aligned RGB for the image-only camera decoder. Depth and translations share an arbitrary scale. Invalid RGB or unusable reference metrics, depth or camera predictions invalidate the entire scene.',
    limits: [
      {
        name: 'MULTIVIEW_DEPTH_MAXIMUM_VIEWS',
        maximum: 8,
        reason: 'Bounds dense cross-view attention and reference selection.',
        source: 'modules/analysis/src/raster-analysis/multiview-depth/multiview-depth-parameters.ts'
      },
      {
        name: 'MULTIVIEW_DEPTH_MAXIMUM_AXIS',
        maximum: 518,
        reason: 'Each axis starts at 14 pixels and is divisible by 14, subject to device limits.',
        source: 'modules/analysis/src/raster-analysis/multiview-depth/multiview-depth-parameters.ts'
      }
    ]
  },
  GPUImageSegmentAnything: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied weights and accepts sparse prompts for one image per decode. The full default encoder has declaration coverage. WebGPU specs use smaller canvases and offer an optional default-checkpoint window comparison.',
    limits: [
      {
        name: 'MOBILE_SAM_MAXIMUM_IMAGE_SIZE',
        maximum: 1024,
        reason: 'Bounds the input axes and the padded model canvas.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      },
      {
        name: 'MOBILE_SAM_MAXIMUM_POINTS',
        maximum: 32,
        reason: 'Bounds the number of point tokens in sparse decoder attention.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      }
    ]
  },
  GPUImageSegmentAnything2: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied SAM 2.1 Hiera-Tiny weights. Uses a fixed 1024 × 1024 model canvas and one image and prompt set per decode. Device allocation limits may further constrain the original grid. Video propagation and mask cleanup are outside the image API. GPU comparisons use synthetic model shapes and weights.',
    limits: [
      {
        name: 'SAM2_MAXIMUM_GRID_SIDE',
        maximum: 4096,
        reason: 'Bounds each original grid axis before checking device and binding limits.',
        source: 'modules/analysis/src/raster-analysis/segment-anything-2/sam2-parameters.ts'
      },
      {
        name: 'SAM2_MAXIMUM_POINTS',
        maximum: 64,
        reason: 'Bounds the number of point tokens in sparse decoder attention.',
        source: 'modules/analysis/src/raster-analysis/segment-anything-2/sam2-parameters.ts'
      },
      {
        name: 'SAM2_DECODER_MAXIMUM_QUERY_KEY_MAGNITUDE',
        maximum: 1e18,
        reason: 'Keeps scaled float32 dot-product sums finite for the native decoder heads.',
        source: 'modules/analysis/src/raster-analysis/segment-anything-2/sam2-parameters.ts'
      }
    ]
  },
  GPUVideoSegmentAnything: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights and ordered submissions for one object per memory bank. Supports a single conditioning anchor, forward tracking and ordinary rotary attention. Full-checkpoint parity and resource measurements for the complete default frame remain open.',
    limits: [
      {
        name: 'VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE',
        maximum: 1024,
        reason: 'Bounds each input axis and the frame-sized preprocessing and output views.',
        source:
          'modules/analysis/src/raster-analysis/video-segment-anything/efficienttam-parameters.ts'
      },
      {
        name: 'EFFICIENT_TAM_CONFIGURATION.imageSize',
        maximum: 512,
        reason: 'Bounds the square model canvas and the stride-16 patch grid.',
        source:
          'modules/analysis/src/raster-analysis/video-segment-anything/efficienttam-parameters.ts'
      },
      {
        name: 'EFFICIENT_TAM_MAXIMUM_POINTS',
        maximum: 32,
        reason: 'Bounds the number of click tokens in sparse decoder attention.',
        source:
          'modules/analysis/src/raster-analysis/video-segment-anything/efficienttam-parameters.ts'
      },
      {
        name: 'EFFICIENT_TAM_SPATIAL_HISTORY',
        maximum: 6,
        reason: 'Bounds recent spatial memories in addition to the conditioning anchor.',
        source:
          'modules/analysis/src/raster-analysis/video-segment-anything/efficienttam-parameters.ts'
      },
      {
        name: 'EFFICIENT_TAM_POINTER_HISTORY',
        maximum: 15,
        reason: 'Bounds recent object pointers in addition to the conditioning anchor pointer.',
        source:
          'modules/analysis/src/raster-analysis/video-segment-anything/efficienttam-parameters.ts'
      }
    ]
  },
  addPromptExtractionImageRecipe: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied encoder weights. One invalid RGB sample invalidates the entire image embedding. The caller retains the embedding and its completeness word.',
    limits: [
      {
        name: 'MOBILE_SAM_MAXIMUM_IMAGE_SIZE',
        maximum: 1024,
        reason: 'Bounds each source axis and the model canvas.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      },
      {
        name: 'GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Bounds the source grid admitted by the paired polygonizer.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      }
    ]
  },
  addPromptExtractionRecipe: {
    tier: 'scale',
    limitation:
      'Requires matching decoder weights, planar prompts and a valid embedding. Rotated or sheared world boxes can require raster-space envelopes. Polygonization uses four-connectivity and caller-supplied capacities. Text prompts await image-text grounding.',
    limits: [
      {
        name: 'MOBILE_SAM_MAXIMUM_IMAGE_SIZE',
        maximum: 1024,
        reason: 'Bounds each source axis and the model canvas.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      },
      {
        name: 'GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Bounds source cells and the polygonizer workspace.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      },
      {
        name: 'MOBILE_SAM_MAXIMUM_POINTS',
        maximum: 32,
        reason: 'Bounds sparse point tokens. One box can accompany the points.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      }
    ]
  },
  addInstanceSegmentationRecipe: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied MobileSAM weights and integer-aligned RGB tiles on one area-pixel grid. Matching uses only observed tile overlap. Detector loss, an incomplete solve or insufficient polygon capacity can leave a partial result.',
    limits: [
      {
        name: 'MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT',
        maximum: 4,
        reason: 'Bounds the number of MobileSAM encoders in one graph.',
        source:
          'modules/analysis/src/raster-analysis/instance-segmentation/instance-segmentation-parameters.ts'
      },
      {
        name: 'MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT',
        maximum: 8,
        reason: 'Bounds per-slot decodes and the dense prompt overlap table.',
        source:
          'modules/analysis/src/raster-analysis/instance-segmentation/instance-segmentation-parameters.ts'
      },
      {
        name: 'GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Bounds the common-grid polygon trace workspace.',
        source: 'modules/analysis/src/raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts'
      },
      {
        name: 'MAXIMUM_DEDUPLICATION_ITERATIONS',
        maximum: 64,
        reason: 'Bounds GPU-gated cross-tile component propagation.',
        source:
          'modules/analysis/src/raster-analysis/instance-deduplication/instance-deduplication-layout.ts'
      }
    ]
  },
  GPUImageFeatureMatch: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied weights. A single invalid pixel suppresses that image’s detections. Matching is exact among retained features and scales quadratically with their count. Affine fitting uses a fixed sample budget.',
    limits: [
      {
        name: 'MAXIMUM_XFEAT_IMAGE_AXIS',
        maximum: 512,
        reason: 'Bounds image activations. Each input axis starts at 32 pixels.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      },
      {
        name: 'MAXIMUM_XFEAT_KEYPOINT_COUNT',
        maximum: 4096,
        reason: 'Bounds each ranked feature list and the exact mutual search.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      },
      {
        name: 'MAXIMUM_XFEAT_AFFINE_HYPOTHESES',
        maximum: 256,
        reason: 'Bounds three-point affine sampling and consensus scoring.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      }
    ]
  },
  GPUImageFeatureMatchLightGlue: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights. Any invalid pixel suppresses that image’s detections. Attention and assignment scale quadratically with retained keypoints, subject to device binding and dispatch limits.',
    limits: [
      {
        name: 'LIGHTGLUE_LAYER_COUNT',
        maximum: 9,
        reason: 'The checkpoint supplies nine transformer blocks and assignment heads.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters.ts'
      }
    ]
  },
  GPUImageGeometryEstimate: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights. Global attention scales quadratically in patch count, and any invalid RGB sample invalidates the image. Camera recovery uses a bounded search on a fixed 64 × 64 sample.',
    limits: [
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE',
        maximum: 1024,
        reason: 'Bounds each input image axis and the antialias filter support.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-parameters.ts'
      },
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_TOKENS',
        maximum: 3600,
        reason:
          'Bounds the requested patch budget. Rectangular rounding is separately capped at 4096 patches.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-parameters.ts'
      },
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds refinements after the fixed coarse camera probes.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-camera.ts'
      }
    ]
  },
  GPUImageHeightSurface: {
    tier: 'scale',
    limitation:
      'Consumes supplied predictions. Oblique projection requires a posed camera and a co-datum metre DEM. Relative depth also requires usable, caller-supplied ground controls with a normal float32 predictor span and a positive fit. Containing-cell maxima can leave gaps. Terrain occlusion and interpolation are outside the model.',
    limits: [
      {
        name: 'GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT',
        maximum: 32,
        reason: 'Bounds the single-invocation fit and the private correspondence array.',
        source:
          'modules/analysis/src/raster-analysis/image-height-surface/image-height-surface-parameters.ts'
      },
      {
        name: 'MAXIMUM_PIXEL_AXIS',
        maximum: 8388608,
        reason: 'Keeps pixel centers distinguishable in float32.',
        source:
          'modules/analysis/src/raster-analysis/image-height-surface/image-height-surface-parameters.ts'
      },
      {
        name: 'RASTER_GRID_MAXIMUM_CELL_COUNT',
        maximum: 4294967295,
        reason: 'Keeps packed raster indices in uint32. Device limits apply separately.',
        source: 'modules/analysis/src/analysis-core/graph-support/raster-grid-metadata.ts'
      }
    ]
  },
  GPUImageDenseFeatures: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights and patch-divisible image axes. Exact attention scales quadratically with token count, and invalid RGB or nonfinite output invalidates the image.',
    limits: [
      {
        name: 'IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE',
        maximum: 512,
        reason: 'Default maximum of either image axis in pixels, subject to device limits.',
        source:
          'modules/analysis/src/raster-analysis/image-dense-features/image-dense-features-parameters.ts'
      },
      {
        name: 'IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES',
        maximum: 32 * 1024 * 1024,
        reason: 'Default byte ceiling for each packed weight shard.',
        source:
          'modules/analysis/src/raster-analysis/image-dense-features/image-dense-features-parameters.ts'
      }
    ]
  },
  GPUImageObjectDetection: {
    tier: 'scale',
    limitation:
      'Runs one unpadded native-size planar RGB tile with caller-supplied Nano or Small weights. Invalid RGB invalidates the frame. The top 300 query/class pairs are selected before clipping and thresholding. Checkpoint parity remains unverified. Cross-tile suppression is a separate operation.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 512,
        reason: 'Small requires 512 pixels per axis. Nano requires 384 pixels per axis.',
        source:
          'modules/analysis/src/raster-analysis/object-detection/object-detection-parameters.ts'
      },
      {
        name: 'IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT',
        maximum: 256,
        reason: 'Bounds checkpoint logit columns, including any reserved columns.',
        source:
          'modules/analysis/src/raster-analysis/object-detection/object-detection-parameters.ts'
      },
      {
        name: 'output.boxes.length',
        maximum: 300,
        reason: 'Bounds the live detection capacity within the model selection limit.',
        source:
          'modules/analysis/src/raster-analysis/object-detection/gpu-image-object-detection.ts'
      }
    ]
  },
  GPUModelTensorInput: {
    tier: 'scale',
    limitation:
      'Batch size one. Half precision requires shader-f16. Device allocation, binding and scratch limits apply. Float32 calibration or centering can overflow before division and mark the sample invalid.',
    limits: [
      {
        name: 'MAXIMUM_MODEL_INPUT_BANDS',
        maximum: 64,
        reason: 'Bounds the number of input gather passes.',
        source: 'modules/analysis/src/raster-analysis/model-tensor/model-capability.ts'
      },
      {
        name: 'MAXIMUM_MODEL_TENSOR_AXIS',
        maximum: 2 ** 22,
        reason: 'Bounds raster axes for integer coordinate arithmetic.',
        source: 'modules/analysis/src/raster-analysis/model-tensor/model-capability.ts'
      }
    ]
  },
  GPUModelTensorOutput: {
    tier: 'scale',
    limitation:
      'Batch size one. Explicit prediction origins use half-pixel increments. Padding-only prediction rows and columns are cropped before interpolation. Half precision requires shader-f16 and device binding limits apply.',
    limits: [
      {
        name: 'MAXIMUM_MODEL_OUTPUT_CHANNELS',
        maximum: 1024,
        reason: 'Bounds the number of prediction channels or class names.',
        source: 'modules/analysis/src/raster-analysis/model-tensor/model-capability.ts'
      },
      {
        name: 'MAXIMUM_MODEL_TENSOR_AXIS',
        maximum: 2 ** 22,
        reason: 'Bounds raster axes for integer coordinate arithmetic.',
        source: 'modules/analysis/src/raster-analysis/model-tensor/model-capability.ts'
      }
    ]
  },
  GPUTiledInference: {
    tier: 'scale',
    limitation:
      'Uses packed float32 bands and same-lattice model predictions. Matching boundary behavior, tile phase and sufficient halo preserve identical local predictions. Models with global context, short halo or misaligned origins can be approximate. The budget covers tile slots and window correction. Resident inputs, outputs and weights must fit device limits separately. Oversized windows may require ordered graph partitions.',
    limits: [
      {
        name: 'MAXIMUM_TILED_INFERENCE_CHANNEL_COUNT',
        maximum: 384,
        reason: 'Caps the input band count and prediction vector width independently.',
        source: 'modules/analysis/src/raster-analysis/tiled-inference/tiled-inference-parameters.ts'
      },
      {
        name: 'MAXIMUM_MODEL_SCRATCH_BUFFER_COUNT',
        maximum: 256,
        reason: 'Bounds allocation metadata for each tile slot.',
        source: 'modules/analysis/src/raster-analysis/tiled-inference/gpu-tiled-inference.ts'
      },
      {
        name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
        maximum: 32768,
        reason: 'Bounds the expanded command list in each graph partition.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      },
      {
        name: 'MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT',
        maximum: 4294967295,
        reason: 'Keeps tile and window-local indices addressable in uint32.',
        source: 'modules/analysis/src/raster-analysis/tiled-inference/tiled-inference-parameters.ts'
      }
    ]
  },
  GPURasterCloudMask: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied V2–V4 weights and effective tiles of at least 32 pixels per axis. Tile-local normalization, global model context and the linear overlap taper can change labels relative to full-scene or upstream mosaics. Nonfinite convolution or covariance results can exclude a tile. Device binding, buffer, dispatch and byte budgets can require smaller tiles or ordered graph partitions.',
    limits: [
      {
        name: 'MAXIMUM_CLOUD_MASK_TILE_AXIS',
        maximum: 2048,
        reason: 'Keeps tile dispatch and tensor indexing within uint32.',
        source: 'modules/analysis/src/raster-analysis/cloud-mask/cloud-mask-parameters.ts'
      },
      {
        name: 'weights.length',
        maximum: 2,
        reason:
          'Supports one checkpoint or one checkpoint per distinct encoder of a single release.',
        source: 'modules/analysis/src/raster-analysis/cloud-mask/gpu-raster-cloud-mask.ts'
      }
    ]
  },
  GPUImageSkyline: {
    tier: 'unknown',
    limitation:
      'Any invalid input pixel invalidates the image. Prefix quantization can affect near-tied paths. Wider images require more graph commands.',
    limits: [
      {
        name: 'MAXIMUM_IMAGE_SKYLINE_HEIGHT',
        maximum: 8388607,
        reason: 'Keeps interior half-pixel rows representable in float32.',
        source: 'modules/analysis/src/raster-analysis/image-skyline/image-skyline-parameters.ts'
      },
      {
        name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
        maximum: 32768,
        reason: 'Bounds column transitions, backtracking and the two robust fits.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      }
    ]
  },
  GPUImageSkySegmentation: {
    tier: 'scale',
    limitation:
      'Requires a caller-supplied checkpoint. Each weight binding and activation must fit device limits. One invalid RGB sample invalidates the image. A column can lack a falling crossing even when complete is one.'
  },
  GPURasterGuidedFilter: {
    tier: 'scale',
    limitation:
      'Requires co-registered, identity-calibrated bands and guides normalized to [0, 1]. Missing center cells remain missing. Moment planes and dispatches must fit device limits.',
    limits: [
      {
        name: 'epsilon',
        maximum: 1e6,
        reason: 'Bounds covariance regularization for normalized guide data. The minimum is 1e-6.',
        source: 'modules/analysis/src/raster-analysis/sky-segmentation/guided-filter-parameters.ts'
      }
    ]
  },
  GPUImageHazeFit: {
    tier: 'scale',
    limitation:
      'Requires aligned linear RGB and range rasters and dark-tail support across at least three of 24 logarithmic distance bands. Sparse sky uses default airlight. Scratch bindings and dispatches must fit device limits.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 32,
        reason: 'Bounds the number of robust fit rounds.',
        source: 'modules/analysis/src/raster-analysis/image-haze-fit/gpu-image-haze-fit.ts'
      },
      {
        name: 'depthEdgeRadius',
        maximum: 8,
        reason: 'Fits the supported radius of binary raster dilation.',
        source: 'modules/analysis/src/raster-analysis/image-haze-fit/gpu-image-haze-fit.ts'
      }
    ]
  },
  GPUTesseraNanoEncoder: {
    tier: 'scale',
    limitation:
      'Caller supplies the Nano weights and packed observations. Submit larger rasters in batches. Reductions use a fixed order with float32 tolerance across backends.',
    limits: [
      {
        name: 'TESSERA_NANO_MAXIMUM_PIXEL_COUNT',
        maximum: 64,
        reason: 'Bounds per-batch transformer scratch storage.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      },
      {
        name: 'TESSERA_NANO_MAXIMUM_OBSERVATIONS',
        maximum: 512,
        reason: 'Bounds raw slots per pixel for optical and for the two merged radar streams.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      },
      {
        name: 'TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH',
        maximum: 256,
        reason: 'Caps the padded sequence for each modality before quadratic attention.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      }
    ]
  },
  GPURasterGalileoEncoder: {
    tier: 'scale',
    limitation:
      'Caller co-registers and normalizes bands and supplies the encoder weights. Attention is tile-wide and quadratic in declared token slots. Float32 pooling invalidates a patch when any channel sum overflows before division.',
    limits: [
      {
        name: 'GALILEO_MAXIMUM_GRID_SIZE',
        maximum: 256,
        reason: 'Bounds each axis and the optional dense pixel embedding buffer.',
        source: 'modules/analysis/src/raster-analysis/galileo-encoder/galileo-parameters.ts'
      },
      {
        name: 'GALILEO_BASE_PATCH_SIZE',
        maximum: 8,
        reason:
          'Bounds the spatial projection edge. The positive patch edge must divide the tile width.',
        source: 'modules/analysis/src/raster-analysis/galileo-encoder/galileo-parameters.ts'
      },
      {
        name: 'GALILEO_MAXIMUM_TIME_COUNT',
        maximum: 24,
        reason: 'Both checkpoints have 24 acquisition position entries.',
        source: 'modules/analysis/src/raster-analysis/galileo-encoder/galileo-parameters.ts'
      },
      {
        name: 'GALILEO_MAXIMUM_TOKEN_COUNT',
        maximum: 1536,
        reason: 'Bounds quadratic attention work and summary storage, including masked slots.',
        source: 'modules/analysis/src/raster-analysis/galileo-encoder/galileo-parameters.ts'
      },
      {
        name: 'GALILEO_MAXIMUM_RESOLUTION_METERS',
        maximum: 1000000,
        reason: 'Bounds spatial phase. The minimum resolution is 0.001 metres per pixel.',
        source: 'modules/analysis/src/raster-analysis/galileo-encoder/galileo-parameters.ts'
      }
    ]
  },
  GPURasterPrithviEncoder: {
    tier: 'scale',
    limitation:
      'Requires co-registered, identity-calibrated HLS bands and caller-supplied Tiny-TL weights. Global attention invalidates the tile on missing samples, malformed supplied metadata or numerical failure.',
    limits: [
      {
        name: 'PRITHVI_MAXIMUM_FRAME_COUNT',
        maximum: 4,
        reason: 'Bounds the temporal positions and global attention sequence.',
        source: 'modules/analysis/src/raster-analysis/prithvi-encoder/prithvi-encoder-parameters.ts'
      },
      {
        name: 'PRITHVI_MAXIMUM_INPUT_SIZE',
        maximum: 224,
        reason: 'Bounds each raster axis to fourteen 16-cell patches.',
        source: 'modules/analysis/src/raster-analysis/prithvi-encoder/prithvi-encoder-parameters.ts'
      },
      {
        name: 'PRITHVI_MAXIMUM_FINAL_HIDDEN_MAGNITUDE',
        maximum: 1.7014117331926443e38,
        reason: 'Bounds the anchor subtraction in the final float32 LayerNorm.',
        source: 'modules/analysis/src/raster-analysis/prithvi-encoder/prithvi-encoder-parameters.ts'
      }
    ]
  },
  GPUFourierNeuralOperator: {
    tier: 'scale',
    limitation:
      'Inference only on a periodic power-of-two grid. A missing cell or nonfinite checked intermediate invalidates the entire prediction. Complex intermediates must fit float32 even when the real projection discards an imaginary component. Accuracy depends on the supplied checkpoint.',
    limits: [
      {
        name: 'MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT',
        maximum: 64,
        reason: 'Bounds each channel count and the number of batched hidden transforms.',
        source:
          'modules/analysis/src/raster-analysis/fourier-neural-operator/fourier-neural-operator-parameters.ts'
      },
      {
        name: 'MAXIMUM_FOURIER_NEURAL_OPERATOR_LAYER_COUNT',
        maximum: 8,
        reason: 'Bounds the number of forward and inverse transform pairs.',
        source:
          'modules/analysis/src/raster-analysis/fourier-neural-operator/fourier-neural-operator-parameters.ts'
      },
      {
        name: 'MAXIMUM_FOURIER_NEURAL_OPERATOR_SCRATCH_BYTES',
        maximum: 256 * 1024 * 1024,
        reason: 'Bounds logical scratch before lifetime reuse, including FFT allocations.',
        source:
          'modules/analysis/src/raster-analysis/fourier-neural-operator/fourier-neural-operator-parameters.ts'
      }
    ]
  },
  GPURasterEmbeddingDequantize: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-dequantize.ts'
      }
    ]
  },
  GPURasterEmbeddingQuantize: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-quantize.ts'
      }
    ]
  },
  GPURasterEmbeddingSimilarity: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity.ts'
      },
      {
        name: 'queryCount',
        maximum: 64,
        reason: 'Each pixel thread loops over every query.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity.ts'
      }
    ]
  },
  GPURasterEmbeddingNearestPixels: {
    limits: [
      {
        name: 'queryCount',
        maximum: 64,
        reason: 'The published exact search keeps a top-k per query invocation.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-nearest-pixels.ts'
      }
    ]
  },
  GPURasterEmbeddingChange: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-change.ts'
      }
    ]
  },
  GPURasterEmbeddingChangeClassifier: {
    tier: 'reference',
    limitation:
      'Requires packed co-registered rasters. Fit uses equal-prior, unit-variance centroids with bounded components and needs a usable example per class. The baseline reports cosine dissimilarity and selects a split over 256 bins with a float32 Otsu objective.',
    limits: [
      {
        name: 'MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT',
        maximum: 1048576,
        reason: 'Bounds learned raster work before applying the binding and total scratch limits.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_COSINE_OTSU_PIXEL_COUNT',
        maximum: 65536,
        reason: 'Keeps integer histogram moments exact in the published float32 Otsu primitive.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_LEARNED_EMBEDDING_CHANGE_DIMENSIONS',
        maximum: 256,
        reason: 'The four feature blocks must fit the 1,024-channel dense input.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT',
        maximum: 16,
        reason: 'Bounds the per-row argmax and softmax work.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_EMBEDDING_CHANGE_HIDDEN_WIDTH',
        maximum: 32,
        reason: 'Bounds the optional ReLU layer.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT',
        maximum: 4096,
        reason: 'Bounds the labelled-pixel gather and fixed-point class reduction.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_LEARNED_EMBEDDING_CHANGE_SCRATCH_BYTES',
        maximum: 134217728,
        reason: 'Bounds the total logical scratch for features, fitting and dense predictions.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      },
      {
        name: 'MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT',
        maximum: 65536,
        reason: 'Bounds the zone reduction scratch and detached summary rows.',
        source:
          'modules/analysis/src/raster-analysis/embedding-change-classifier/embedding-change-classifier-parameters.ts'
      }
    ]
  },
  GPURasterEmbeddingTrajectory: {
    tier: 'scale',
    limitation:
      'Requires co-registered years and matching complete-pixel chunks. Every year must be usable for the full path. Annual inputs add one pack pass per year and chunk. Aligned binding sizes, uint32 chunk indexing and the 32,768-node graph budget bound execution.',
    limits: [
      {
        name: 'yearCount',
        maximum: 64,
        reason: 'Bounds the chronological comparisons and the annual packing passes.',
        source:
          'modules/analysis/src/raster-analysis/embedding-trajectory/embedding-trajectory-parameters.ts'
      },
      {
        name: 'dimensions',
        maximum: 1024,
        reason: 'Bounds the per-pixel band reductions.',
        source:
          'modules/analysis/src/raster-analysis/embedding-trajectory/gpu-raster-embedding-trajectory.ts'
      }
    ]
  },
  GPURasterEmbeddingKMeans: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 64,
        reason: 'Every Lloyd iteration adds assignment and reduction passes to the graph.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-kmeans.ts'
      }
    ]
  },
  GPURasterEmbeddingKNearestClassifier: {
    limitation:
      'Default searchStructure tiled performs exact exhaustive training in 256-row tiles. Brute-force retains 4,096 training rows. Training count times dimensions must fit uint32 addressing, device bindings and the command budget; aligned whole-pixel chunks support 1–1,024 dimensions.',
    limits: [
      {
        name: 'trainingCount (brute-force)',
        maximum: 4096,
        reason: 'Private reference training traversal.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'trainingCount',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'neighborCount',
        maximum: 16,
        reason: 'Nearest neighbours are kept in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'classCount',
        maximum: 32,
        reason: 'Votes are counted in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      }
    ]
  },
  GPUEmbeddingFewShotClassifier: {
    tier: 'reference',
    limitation:
      'Label updates touch edited slots and changed classes. Each classification and suggestion pass visits the full raster. Portable cosine ranking supports zero and normal float32 components, including computed prototypes. Subnormal components can flush to zero. Views and scratch must fit device limits.',
    limits: [
      {
        name: 'pixelCount',
        maximum: 1048576,
        reason: 'Bounds dense predictions and full-raster suggestion sorting.',
        source:
          'modules/analysis/src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters.ts'
      },
      {
        name: 'dimensions',
        maximum: 1024,
        reason: 'Bounds the number of components per embedding.',
        source: 'modules/analysis/src/raster-analysis/raster-embeddings/raster-embedding-common.ts'
      },
      {
        name: 'classCount',
        maximum: 32,
        reason: 'Bounds the class probability stride and the per-class state.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'labelCapacity',
        maximum: 1024,
        reason: 'Bounds the slot memory and the exact float32 sum accumulator.',
        source:
          'modules/analysis/src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters.ts'
      },
      {
        name: 'editCapacity',
        maximum: 32,
        reason: 'Bounds the ordered metadata commit and the per-component delta pass.',
        source:
          'modules/analysis/src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters.ts'
      },
      {
        name: 'neighborCount',
        maximum: 16,
        reason: 'Bounds kNN matches and may be further limited by labelCapacity.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'pixelCount × candidate capacity × dimensions',
        maximum: 268435456,
        reason: 'Bounds exhaustive cosine work. Candidate capacity is classCount or labelCapacity.',
        source:
          'modules/analysis/src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters.ts'
      }
    ]
  },
  GPURasterEmbeddingLinearProbe: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe.ts'
      },
      {
        name: 'classCount',
        maximum: 64,
        reason: 'Logits are held per pixel in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe.ts'
      }
    ]
  },
  GPURasterEmbeddingHead: {
    limitation:
      'Linear classifiers require feature and coefficient magnitudes at most 2^56. All routes require representable float32 intermediates and apply binding, scratch and planned work limits jointly.',
    limits: [
      {
        name: 'pixelCount',
        maximum: 1048576,
        reason: 'Bounds the number of predictions on the source grid.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/embedding-head-parameters.ts'
      },
      {
        name: 'model.dimensions',
        maximum: 1024,
        reason: 'Bounds the input width of each dense product.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/embedding-head-parameters.ts'
      },
      {
        name: 'model.hiddenWidths.length',
        maximum: 2,
        reason: 'Bounds the number of ReLU layers.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/embedding-head-parameters.ts'
      },
      {
        name: 'model.classCount',
        maximum: 64,
        reason: 'Bounds the number of class logits and output bands.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/embedding-head-parameters.ts'
      },
      {
        name: 'model.bandCount',
        maximum: 64,
        reason: 'Bounds the number of regression channels.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/embedding-head-parameters.ts'
      },
      {
        name: 'pixelRows.length',
        maximum: 4096,
        reason: 'Bounds the labelled batch and its gradient partials.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/gpu-raster-embedding-head.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 64,
        reason: 'Bounds the number of Adam updates declared for a fit.',
        source: 'modules/analysis/src/raster-analysis/embedding-head/gpu-raster-embedding-head.ts'
      }
    ]
  },
  GPURasterEmbeddingCovariance: {
    limits: [
      {
        name: 'dimensions',
        maximum: 128,
        reason: 'One pixel thread keeps its whole vector in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-covariance.ts'
      },
      {
        name: 'rangeCount',
        maximum: 256,
        reason: 'Partial covariance holds rangeCount times dimensions squared floats.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-covariance.ts'
      }
    ]
  },
  GPURasterEmbeddingAnomaly: {
    tier: 'reference',
    limitation:
      'Mahalanobis is sensitive to rounding for very ill-conditioned models. Cosine directions and the forward solve use float32 significands, and subnormals may flush to zero. The chi-square tail assumes a Gaussian population with known mean and covariance.',
    limits: [
      {
        name: 'dimensions (mahalanobis)',
        maximum: 128,
        reason: 'Bounds a shared compensated factor and its dense scratch.',
        source:
          'modules/analysis/src/raster-analysis/embedding-anomaly/gpu-raster-embedding-anomaly.ts'
      },
      {
        name: 'dimensions (nearest-label)',
        maximum: 1024,
        reason: 'Bounds the aligned whole-vector search and refinement.',
        source:
          'modules/analysis/src/raster-analysis/embedding-anomaly/gpu-raster-embedding-anomaly.ts'
      },
      {
        name: 'model.labelCount',
        maximum: 256,
        reason: 'Bounds the scan that refines the published top-one search.',
        source:
          'modules/analysis/src/raster-analysis/embedding-anomaly/gpu-raster-embedding-anomaly.ts'
      }
    ]
  },
  GPURasterEmbeddingProjection: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-projection.ts'
      },
      {
        name: 'componentCount',
        maximum: 16,
        reason: 'Scores are computed per pixel in one invocation.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-projection.ts'
      }
    ]
  },
  GPURasterEmbeddingZoneMean: {
    limits: [
      {
        name: 'zoneCount',
        maximum: 65536,
        reason: 'The fixed-point accumulator of 128 bands fits one 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-zone-mean.ts'
      }
    ]
  },
  GPURasterEmbeddingPyramidLevel: {
    limitation:
      'Exactly one of vectors, quantized or aggregation is supplied. Chain aggregation.vectorSums and aggregation.validCount from output.vectorSums and output.validCount to preserve original-pixel support, including cancelling children. Vector validity requires nonempty, nonzero direction; sums/counts remain usable when direction is invalid. Caller-supplied aggregation counts must total at most 2^32 - 1 per output footprint (uint32); scale and dimensions also constrain each pass.',
    limits: [
      {
        name: 'scale',
        maximum: 16,
        reason: 'Each overview pixel thread loops over its footprint and the vector.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-pyramid-level.ts'
      }
    ]
  },
  GPURasterStreamingAccumulator: {
    limitation:
      'At most 256 slices per submission. Declared stream-wide encoding headroom maximumStreamSliceCount defaults to 16,777,216 (2^24); it is independent of submission size. Counts per cell and calendar slot saturate at 4,294,967,295 (2^32 - 1), preserving prior statistics on overflow. Optional uint32 state.status has one word per cell/slot: 0 complete, 1 observation-count overflow; loss remains sticky across submissions until reset. Legacy counts alone cannot certify completeness. Keep the encoding plan, magnitude and stream headroom fixed between resets. Dated accumulation accepts at most 1,048,576 intervals and skips dates without a valid slot.',
    limits: [
      {
        name: 'chunkSliceCount',
        maximum: 256,
        reason: 'At most 256 slices in one dispatch; independent of stream-wide encoding headroom.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator.ts'
      },
      {
        name: 'slotCount',
        maximum: 366,
        reason: 'Calendar slots per cell; each adds a loop step per chunk.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator.ts'
      }
    ]
  },
  GPURasterRollingMean: {
    limitation:
      'Dated rolling means use a ring of at most 128 observations. Windows with a nonzero magnitude exponent span above 63 yield NaN.',
    limits: [
      {
        name: 'windowLength',
        maximum: 128,
        reason: 'Each output sample rescans the window on the thread.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-rolling-mean.ts'
      }
    ]
  },
  GPURasterWhittakerSmoother: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'One invocation per cell runs a banded Cholesky over private arrays of this size.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-whittaker-smoother.ts'
      },
      {
        name: 'reweightPassCount',
        maximum: 8,
        reason: 'Passes are unrolled into the per-cell loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-whittaker-smoother.ts'
      }
    ]
  },
  GPURasterHANTS: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason:
          'Per-thread QR working memory; total floats bounded at 2048 with sliceCount times coefficients.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-hants.ts'
      },
      {
        name: 'rejectionPassCount',
        maximum: 16,
        reason: 'Reject-and-refit passes are unrolled into the per-cell loop.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-hants.ts'
      }
    ]
  },
  GPURasterHarmonicRegression: {
    limitation:
      'Default storage-backed QR supports 4,096 slices with bounded scratch batches; mode reference retains 256 slices. Aligned cell chunks retain complete time-series records.',
    limits: [
      {
        name: 'sliceCount (reference)',
        maximum: 256,
        reason: 'Private reference QR arrays.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-harmonic-regression.ts'
      },
      {
        name: 'sliceCount',
        maximum: 4096,
        reason: 'Storage-backed QR with bounded scratch batches.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-harmonic-regression.ts'
      }
    ]
  },
  GPURasterCOLDMonitor: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason:
          'Per-thread working memory; 8 coefficients allow 167 slices at 5 bands, 4 coefficients allow 256.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'bandCount',
        maximum: 8,
        reason: 'Per-thread coefficient and residual arrays grow with the band count.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'maximumSegmentCount',
        maximum: 32,
        reason: 'The per-cell output record is maximumSegmentCount long.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'sliceCount * coefficientCount^2 * 2 * bandCount * maximumFitCount',
        maximum: 16777216,
        reason: 'Refits of one cell run inside one invocation.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      }
    ]
  },
  GPURasterBFASTMonitor: {
    limitation:
      'Asymptotic MOSUM p-values require an intercept-only fit and a calibration row for the prespecified bandwidth and horizon.',
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'Per-thread QR working memory; the history design is bounded at 2048 floats.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor.ts'
      },
      {
        name: 'mosumCalibration quantile count',
        maximum: 32,
        reason: 'Bounds the optional per-cell scan of the packed calibration row.',
        source: 'modules/analysis/src/raster-analysis/bfast/bfast-mosum-parameters.ts'
      }
    ]
  },
  GPURasterBFASTBreakpoints: {
    tier: 'reference',
    limitation:
      'Fits intervals in float32 with a bounded per-cell search over a leading history. Each segment needs more usable observations than regression columns.',
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'Bounds the shared date axis even when the search uses a shorter prefix.',
        source: 'modules/analysis/src/raster-analysis/bfast/gpu-raster-bfast-breakpoints.ts'
      },
      {
        name: 'historySliceCount',
        maximum: 32,
        reason: 'Bounds per-cell interval fits and private dynamic-programming storage.',
        source: 'modules/analysis/src/raster-analysis/bfast/gpu-raster-bfast-breakpoints.ts'
      },
      {
        name: 'harmonicCount',
        maximum: 3,
        reason: 'Bounds each interval at eight regression columns with intercept and trend.',
        source: 'modules/analysis/src/raster-analysis/bfast/gpu-raster-bfast-breakpoints.ts'
      },
      {
        name: 'maximumBreakCount',
        maximum: 4,
        reason: 'Bounds per-cell dynamic-programming rows and the output record width.',
        source: 'modules/analysis/src/raster-analysis/bfast/gpu-raster-bfast-breakpoints.ts'
      }
    ]
  },
  GPURasterSnapshotCovariance: {
    limitation:
      'The encoded maximumValueMagnitude is at most 2^62. An unsupported uploaded bound leaves zero kept cells.',
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'The dense temporal matrix grows with the square of the slice count.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-snapshot-covariance.ts'
      }
    ]
  },
  GPURasterEOFProjection: {
    limitation:
      'Dated projection requires the acquisition axis used for covariance. An unsupported uploaded maximumValueMagnitude above 2^62 excludes every cell.',
    limits: [
      {
        name: 'modeCount',
        maximum: 32,
        reason: 'Each mode adds a pass over the slices per cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-eof-projection.ts'
      }
    ]
  },
  GPURasterLaggedCorrelation: {
    limitation:
      'Dated correlation accepts at most 64 signed tick offsets. Missing dates and signed time overflow contribute no pair.',
    limits: [
      {
        name: 'lags',
        maximum: 64,
        reason: 'Each lag adds a pass over the slices per cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-lagged-correlation.ts'
      }
    ]
  },
  GPURasterTemporalResample: {
    limits: [
      {
        name: 'gridCount',
        maximum: 4096,
        reason: 'A per-cell merge scans the grid in order.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-temporal-resample.ts'
      }
    ]
  },
  GPURasterMedoidComposite: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 64,
        reason:
          'One invocation compares every pair of valid observations and holds their validity in two 32-bit words.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-medoid-composite.ts'
      },
      {
        name: 'bandCount',
        maximum: 16,
        reason: 'The distance loop over bands runs inside the pair loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-medoid-composite.ts'
      }
    ]
  },
  GPURasterGeometricMedianComposite: {
    limits: [
      {
        name: 'iterationCount',
        maximum: 64,
        reason: 'Weiszfeld iterations are unrolled into the per-cell loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite.ts'
      },
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'Each iteration is one serial pass over the slices of the cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite.ts'
      }
    ]
  },
  GPURasterBestAvailablePixel: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'One invocation scores every slice in turn.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-best-available-pixel.ts'
      }
    ]
  },
  GPURasterPhenologyMetrics: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'The curve times live in a private array and every season scans the curve.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-phenology-metrics.ts'
      },
      {
        name: 'maximumSeasonCount',
        maximum: 2,
        reason: 'The season loop is unrolled and each season has private metric slots.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-phenology-metrics.ts'
      }
    ]
  },
  GPUNetworkStronglyConnectedComponents: {
    tier: 'scale',
    limitation:
      'O(V) scratch. Deep graphs and chains of SCCs may exhaust the step budget; all labels then become 0xffffffff. CSR and scratch must fit device storage bindings. CPU reference: computeNetworkStructureOnCPU (Tarjan).',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Six command nodes per state-machine step fit the shared command node budget.',
        source:
          'modules/analysis/src/gpu-network/network-structure/gpu-network-strongly-connected-components.ts'
      },
      {
        name: 'nodeCount/edgeCount',
        maximum: 4294967294,
        reason:
          'uint32 indexing reserves 0xffffffff for invalid labels; device storage bindings impose a lower runtime limit.',
        source:
          'modules/analysis/src/gpu-network/network-structure/gpu-network-strongly-connected-components.ts'
      }
    ]
  },
  GPUNetworkStructure: {
    limitation:
      'Default auto selects exact SCC through 1024 nodes and 65,536 CSR slots, parallel SCC above them; parallel resilience uses an auxiliary forest. Explicit exact retains the reference caps. SCC budget exhaustion is reported separately from completed resilience outputs; all bindings and auxiliary counts must fit.',
    tier: 'scale',
    limits: [
      {
        name: 'nodeCount',
        maximum: 2147483646,
        reason:
          'Parallel uint32 node addressing; device bindings and resilience auxiliary counts impose lower limits.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'edgeCount',
        maximum: 2147483646,
        reason:
          'Parallel CSR slots are device-binding bound; resilience auxiliary counts impose an additional limit.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'nodeCount (exact)',
        maximum: 1024,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'edgeCount (exact)',
        maximum: 65536,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      }
    ]
  },
  GPUKShortestPaths: {
    tier: 'scale',
    limitation:
      'Yen (1971); lane-expanded CSR scratch scales with queries times path length. A shortest-search or path-length limit retains previously certified routes and sets iterationLimitReached; candidate exhaustion sets candidateOverflow. Equal-cost membership uses the reachability predecessor policy.',
    limits: [
      {
        name: 'routeCount',
        maximum: 32,
        reason: 'Bounds accepted-root comparisons and Yen rounds.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'maximumPathLength',
        maximum: 1024,
        reason:
          'Bounds spur lanes, root comparisons and path reconstruction independently of CSR vertex count.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 4096,
        reason: 'Bounds the persistent candidate merge per query.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 1024,
        reason:
          'Matches the GPU shortest-path frontier and tie-phase limits; the shared 32768 command-node budget also applies.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      }
    ]
  },
  GPUAlternativeRoutes: {
    tier: 'reference',
    limits: [
      {
        name: 'nodeCount',
        maximum: 256,
        reason:
          'One invocation per query explores simple path prefixes in a storage-buffer min heap and stops after routeCount destinations or when the heap or a budget is exhausted.',
        source: 'modules/analysis/src/gpu-network/alternative-routes/gpu-alternative-routes.ts'
      },
      {
        name: 'routeCount',
        maximum: 32,
        reason: 'Bounds the retained routes written per query.',
        source: 'modules/analysis/src/gpu-network/alternative-routes/gpu-alternative-routes.ts'
      }
    ]
  },
  GPUNetworkInhomogeneousK: {
    tier: 'reference',
    limits: [
      {
        name: 'eventCount',
        maximum: 1024,
        reason:
          'MAXIMUM_EVENT_COUNT: exhaustive all-pairs of events; applies to every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'radiusCount',
        maximum: 256,
        reason: 'MAXIMUM_RADIUS_COUNT: per-radius accumulators; applies to every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'pairCount',
        maximum: 1048576,
        reason:
          'MAXIMUM_PAIR_COUNT: eventCount squared must also fit the caller maximumPairCount budget in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'nodeCount',
        maximum: 65536,
        reason:
          'MAXIMUM_NODE_COUNT: bounds node-distance storage and shell scans in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'edgeCount',
        maximum: 65536,
        reason:
          'MAXIMUM_EDGE_COUNT: bounds edgeLengths rows and shell scans in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'eventCount * nodeCount',
        maximum: 16777216,
        reason: 'MAXIMUM_DISTANCE_COUNT: bounds nodeDistances rows in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      }
    ]
  },
  GPUNetworkSnapping: {
    limits: [
      {
        name: 'positionsTimesEdgesWithoutCandidateCapacity',
        maximum: 134217728,
        reason: 'Without candidateCapacity every point tests every edge.',
        source: 'modules/analysis/src/gpu-network/network-accessibility/gpu-network-snapping.ts'
      }
    ]
  },
  GPUNetworkFlow: {
    limitation:
      'Successive-shortest-path remains the default costed solver. Opt-in primal-dual defaults to three phases. Check solver completion and cut certification. Final-flow decomposition defaults to FIFO on at most 128 expanded vertices and 1024 expanded edges. Opt-in parallel decomposition can choose different equal-depth paths and publishes a prefix when its extraction or hop budget runs out. Dense path storage, device bindings and the combined command budget limit the parallel route.',
    tier: 'scale',
    limits: [
      {
        name: 'nodeCount',
        maximum: 30000000,
        reason:
          'Parallel solver is device-binding bound, up to 30,000,000 nodes; command budgets also apply.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'edgeCount',
        maximum: 30000000,
        reason:
          'Parallel solver is device-binding bound, up to 30,000,000 edges; command budgets also apply.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'nodeCount (reference)',
        maximum: 128,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'edgeCount (reference)',
        maximum: 1024,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'pathDecomposition.maximumIterations',
        maximum: 32768,
        reason:
          'The edge count clamps extractions and the combined GPU command budget also applies.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-flow-path-decomposition-parameters.ts'
      },
      {
        name: 'pathDecomposition.maximumSearchDepth',
        maximum: 8192,
        reason:
          'The search budget is also bounded by nodeCount minus one and the combined GPU command budget.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-flow-path-decomposition-parameters.ts'
      },
      {
        name: 'output.paths.edgeRows.length (parallel decomposition)',
        maximum: 33554432,
        reason: 'Dense uint32 path slots fit 128 MiB before device and binding alignment checks.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-flow-path-decomposition-parameters.ts'
      }
    ]
  },
  GPUNetworkCirculation: {
    tier: 'reference',
    limitation:
      'An iteration-limited result may be feasible or imbalanced. Read validity with complete to distinguish a certified minimum, proven infeasibility and an unfinished search.',
    limits: [
      {
        name: 'nodeCount',
        maximum: 128,
        reason: 'Bounds each serial reference search.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-circulation/network-circulation-parameters.ts'
      },
      {
        name: 'edgeCount',
        maximum: 1024,
        reason: 'Bounds the original edge list and residual searches.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-circulation/network-circulation-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounds the scheduled feasibility paths and negative-cycle cancellations.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-circulation/network-circulation-parameters.ts'
      },
      {
        name: 'totalUpperCapacity',
        maximum: 16777215,
        reason: 'Bounds the sum of upper capacities for each replay.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-circulation/network-circulation-parameters.ts'
      },
      {
        name: 'absoluteUnitCost',
        maximum: 32767,
        reason: 'Bounds the absolute signed integer unit cost on each edge.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-circulation/network-circulation-parameters.ts'
      }
    ]
  },
  GPUNetworkTravelTimePercentiles: {
    tier: 'reference',
    limits: [
      {
        name: 'departureCount',
        maximum: 60,
        reason:
          'The per-vertex sort is a private array and each departure is one routing dispatch.',
        source:
          'modules/analysis/src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles.ts'
      },
      {
        name: 'stateCount',
        maximum: 256,
        reason: 'Each earliest-arrival solve runs in one invocation over all states.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      },
      {
        name: 'transitionCount',
        maximum: 4096,
        reason: 'Each relaxation round of the single invocation scans every transition.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      }
    ]
  },
  GPUNetworkTimeRouting: {
    tier: 'reference',
    limitation:
      'Schedule mode permits waiting at every state and boards using stored absolute float32 arrival labels. Supply caller-prepared windows or timetable legs.',
    limits: [
      {
        name: 'stateCount',
        maximum: 256,
        reason: 'The cooperative earliest-arrival solve holds all state labels in one workgroup.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      },
      {
        name: 'transitionCount',
        maximum: 4096,
        reason: 'The 64-lane workgroup scans all transitions in input order on every sweep.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      },
      {
        name: 'schedule.maximumIterations',
        maximum: 65536,
        reason: 'Bounds the number of scheduled transition sweeps in one solve.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/network-time-routing-parameters.ts'
      }
    ]
  },
  GPUNetworkRationalAccess: {
    tier: 'reference',
    limits: [
      {
        name: 'demandCount',
        maximum: 64,
        reason:
          'Cooperative allocation cycles fit one 64-lane workgroup; initialization remains ordered.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-rational-access.ts'
      },
      {
        name: 'supplyCount',
        maximum: 32,
        reason:
          'Cooperative allocation cycles fit one 64-lane workgroup; initialization remains ordered.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-rational-access.ts'
      }
    ]
  },
  GPUNetworkLouvain: {
    tier: 'scale',
    limitation:
      'Supply topology for sparse parallel multilevel moving, device-binding bound up to 1,073,741,823 nodes and CSR slots, with a 65,536-command budget. The largest scratch binding needs 16 bytes per node or slot (8,388,608 at 128 MiB). Legacy dense weights retain the 32-node reference route.',
    limits: [
      {
        name: 'nodeCount',
        maximum: 32,
        reason: 'The vertex-moving passes run in one invocation over a dense weight matrix.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-louvain.ts'
      },
      {
        name: 'nodeCount (CSR)',
        maximum: 1073741823,
        reason:
          'Four strength words per node use uint32 addressing; device storage bindings further constrain capacity.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      },
      {
        name: 'CSR edge capacity',
        maximum: 1073741823,
        reason:
          'Two two-word weak-neighbor records per CSR slot use uint32 addressing; device bindings further constrain capacity.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      },
      {
        name: 'estimatedCommandNodeCount (CSR)',
        maximum: 65536,
        reason: 'Construction estimates the unrolled local-moving and aggregation schedule.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      }
    ]
  },
  GPUNetworkNearestPOIs: {
    tier: 'scale',
    limitation:
      'Ranks at most 16 distinct identities from 64 POI rows. Queries are batched within the shared command and device binding limits. Unconverged rankings are provisional.',
    limits: [
      {
        name: 'poiNodes rows',
        maximum: NETWORK_NEAREST_POIS_MAXIMUM_POI_COUNT,
        reason: 'Bounds the per-query candidate scan.',
        source: 'modules/analysis/src/analysis-core/contracts/network-nearest-pois-limits.ts'
      },
      {
        name: 'neighborCount',
        maximum: NETWORK_NEAREST_POIS_MAXIMUM_NEIGHBOR_COUNT,
        reason: 'Bounds the private rank array.',
        source: 'modules/analysis/src/analysis-core/contracts/network-nearest-pois-limits.ts'
      },
      {
        name: 'maximumIterations',
        maximum: GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
        reason: 'Bounds the scheduled traversal rounds per query batch.',
        source: 'modules/analysis/src/analysis-core/contracts/network-reachability-limits.ts'
      },
      {
        name: 'localIterations',
        maximum: GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS,
        reason: 'Bounds the hops chained within a traversal round.',
        source: 'modules/analysis/src/analysis-core/contracts/network-reachability-limits.ts'
      },
      {
        name: 'estimated command node count',
        maximum: GPU_MAXIMUM_COMMAND_NODE_COUNT,
        reason: 'Bounds the total traversal and ranking schedule across all query batches.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      }
    ]
  },
  GPUStreetStatistics: {
    tier: 'scale',
    limitation:
      'The caller groups physical segments and supplies consistent measurements. A measurement must be zero or normal float32. Segment lengths above 2^95 are excluded and circuity above 2^127 is NaN. Both clear completeness.',
    limits: [
      {
        name: 'segment length',
        maximum: 2 ** 95,
        reason: 'Keeps both length totals representable for supported segment counts.',
        source: 'modules/analysis/src/gpu-network/network-capabilities/street-statistics-kernels.ts'
      },
      {
        name: 'circuity',
        maximum: 2 ** 127,
        reason: 'Bounds the ratio that the reducer publishes.',
        source: 'modules/analysis/src/gpu-network/network-capabilities/street-statistics-kernels.ts'
      }
    ]
  },
  GPUNetworkFacilityOptimization: {
    tier: 'reference',
    limits: [
      {
        name: 'facilityCount',
        maximum: 16,
        reason: 'Exhaustive subset enumeration, 2 to the facility count.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      },
      {
        name: 'demandCount',
        maximum: 64,
        reason: 'Per-candidate demand arrays are sized for this maximum.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      },
      {
        name: 'candidateCount',
        maximum: 1048576,
        reason:
          'Candidates are evaluated exhaustively: 2 to the facility count, or facilities to the power of demand rows for capacitated p-median.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      }
    ]
  },
  GPUCapacitatedPMedian: {
    tier: 'reference',
    limitation:
      'Uses caller-supplied integer quantity and cost quanta. Joint search can stop with an open gap or no incumbent.',
    limits: [
      {
        name: 'facilityCount',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumFacilityCount,
        reason: 'Bounds the selected-facility bit mask.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts'
      },
      {
        name: 'demandCount',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumDemandCount,
        reason: 'Bounds the per-site fractional knapsack.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts'
      },
      {
        name: 'transportEdgeCount',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumTransportEdgeCount,
        reason: 'Matches the reference flow solver edge limit.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts'
      },
      {
        name: 'totalDemand',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumTotalDemand,
        reason: 'Keeps the normalized integer subgradient step in range.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/capacitated-p-median-nodes.ts'
      },
      {
        name: 'unitCost',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumUnitCost,
        reason: 'Matches the reference flow solver unit-cost limit.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/capacitated-p-median-nodes.ts'
      },
      {
        name: 'maximumIterations',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumIterations,
        reason: 'Bounds the number of scheduled joint trials.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts'
      },
      {
        name: 'transport.maximumIterations',
        maximum: GPU_CAPACITATED_P_MEDIAN_LIMITS.maximumTransportIterations,
        reason: 'Bounds successive shortest paths in each trial.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts'
      }
    ]
  },
  GPUNetworkPointRouting: {
    limitation:
      'Default mode scalable uses CSR frontier relaxation; explicit reference retains private per-query arrays. Predecessors require queries times edges storage. Scalable default maximumRelaxations is 64 (up to 1024); inspect iterationLimitReached before using incomplete routes.',
    tier: 'scale',
    limits: [
      {
        name: 'edgeCount',
        maximum: 4294967294,
        reason:
          'Default scalable CSR route is device-binding bound; edge IDs reserve the invalid uint32 sentinel.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'turnCount',
        maximum: 4294967295,
        reason: 'Default scalable CSR turn slots are device-binding bound and uint32 indexed.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'edgeCount (reference)',
        maximum: 128,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'turnCount (reference)',
        maximum: 4096,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      }
    ]
  },
  GPUMarkedPointStatistics: {
    tier: 'reference',
    limits: [
      {
        name: 'rowCount',
        maximum: 16384,
        reason:
          'Only with searchStructure brute-force: dense reference traversal of all pairs, O(rows squared times radii).',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      },
      {
        name: 'rowCount x radiusCount x 3',
        maximum: 16777216,
        reason:
          'Grid search (the default): three float32 partials per row and radius; device binding limits also apply.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      },
      {
        name: 'radiusCount',
        maximum: 128,
        reason: 'Per-radius accumulators are sized for this maximum.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      }
    ]
  },
  GPUCrossVariogram: {
    tier: 'reference',
    limits: [
      {
        name: 'rowCount',
        maximum: 16777215,
        reason:
          'Row IDs and counts must remain exact in float32; device binding limits also apply.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      },
      {
        name: 'rowCount x binCount',
        maximum: 16777216,
        reason:
          'Default and explicit lattices share this partial-table budget; pairs come from a cell index.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      },
      {
        name: 'binCount',
        maximum: 128,
        reason: 'Lag bins times time bins are accumulated in per-invocation arrays.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      }
    ]
  },
  GPUInequality: {
    tier: 'scale',
    limitation:
      'Parallel reductions are the default; mode reference retains the serial per-zone oracle. Lorenz knots and output bindings retain their existing limits.',
    limits: [
      {
        name: 'rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling applies to parallel and reference routes.',
        source: 'modules/analysis/src/dataframe-analysis/composite-indicators/gpu-inequality.ts'
      },
      {
        name: 'lorenzKnotCount',
        maximum: 1025,
        reason: 'Lorenz curve knots are held in per-zone arrays.',
        source: 'modules/analysis/src/dataframe-analysis/composite-indicators/gpu-inequality.ts'
      }
    ]
  },
  GPUParetoRanking: {
    tier: 'scale',
    limitation:
      'Tiled dominance comparisons are quadratic in the row count. The iteration budget can leave valid rows unranked. Tiny crowding distances with underflow-prone intermediates can report NaN.',
    limits: [
      {
        name: 'GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT',
        maximum: 1024,
        reason: 'Bounds the exhaustive pair comparisons and the number of possible fronts.',
        source:
          'modules/analysis/src/dataframe-analysis/pareto-ranking/pareto-ranking-parameters.ts'
      },
      {
        name: 'GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT',
        maximum: 16,
        reason: 'Bounds the number of comparisons per pair and stable sorts for crowding.',
        source:
          'modules/analysis/src/dataframe-analysis/pareto-ranking/pareto-ranking-parameters.ts'
      },
      {
        name: 'GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT',
        maximum: 64,
        reason: 'Bounds weighted score storage and the number of simultaneous winner searches.',
        source:
          'modules/analysis/src/dataframe-analysis/pareto-ranking/pareto-ranking-parameters.ts'
      },
      {
        name: 'GPU_PARETO_RANKING_MAXIMUM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds graph-declared peeling rounds to at most one front per row at capacity.',
        source:
          'modules/analysis/src/dataframe-analysis/pareto-ranking/pareto-ranking-parameters.ts'
      }
    ]
  },
  GPUSegregationChange: {
    tier: 'scale',
    limitation:
      'Requires aligned support and caller-supplied counterfactuals. Paired and pooled nulls have different exchangeability assumptions. Counts and intermediate totals must stay finite in float32. An undefined endpoint or draw withholds the affected p-value. Graph and device storage limits also apply.',
    limits: [
      {
        name: 'GPU_SEGREGATION_CHANGE_MAXIMUM_UNITS',
        maximum: 65536,
        reason: 'Bounds the population and shuffle scratch for repeated index evaluations.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/segregation-change/gpu-segregation-change.ts'
      },
      {
        name: 'GPU_SEGREGATION_CHANGE_MAXIMUM_SCALES',
        maximum: 16,
        reason: 'Bounds the number of CSR scales evaluated for each scenario and draw.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/segregation-change/gpu-segregation-change.ts'
      },
      {
        name: 'GPU_SEGREGATION_CHANGE_MAXIMUM_REPLICATES',
        maximum: 128,
        reason: 'Bounds the repeated GPU evaluations of both endpoints.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/segregation-change/gpu-segregation-change.ts'
      }
    ]
  },
  GPUSensitivityIndices: {
    tier: 'scale',
    limitation:
      'Uses independent uniform parameter bounds, packed float32 responses and fixed-order reductions. Extreme response magnitudes or a constant full Sobol column can invalidate estimates. Scratch must fit device storage limits.',
    limits: [
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT',
        maximum: 64,
        reason: 'Bounds each design row and the Morris step permutation.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      },
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT',
        maximum: 262144,
        reason: 'Bounds base samples and trajectories.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      },
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_RESAMPLE_COUNT',
        maximum: 256,
        reason: 'Bounds the number of bootstrap replicates.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      },
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT',
        maximum: 16777216,
        reason: 'Bounds the packed response and host design matrices.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      },
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT',
        maximum: 262144,
        reason: 'Bounds the number of simultaneous parameter-column series.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      },
      {
        name: 'GPU_SENSITIVITY_MAXIMUM_CONTRIBUTION_COUNT',
        maximum: 33554432,
        reason: 'Bounds reduction contributions including bootstrap.',
        source:
          'modules/analysis/src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters.ts'
      }
    ]
  },
  GPUPoissonDiskSample: {
    tier: 'scale',
    limitation:
      'Uses one fixed radius in planar native units. Probe coverage is bounded by 1.0703125 times radius when complete. Raster masks use axis-aligned area pixels.',
    limits: [
      {
        name: 'POISSON_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds sampling-grid scratch and compact output capacity.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      },
      {
        name: 'POISSON_MAXIMUM_ATTEMPTS_PER_ROUND',
        maximum: 32,
        reason: 'Bounds random attempts and neighbor checks in each phase.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      },
      {
        name: 'POISSON_MAXIMUM_ROUNDS',
        maximum: 16,
        reason:
          'Bounds the graph to sixteen rounds and allows fallback to visit all 64 probe centers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      }
    ]
  },
  GPUKrigingVarianceReduction: {
    tier: 'reference',
    limitation:
      'Uses a fixed list of equally weighted planar targets. Unresolved float32 conditional variances or gain rankings clear validity. Extreme noise-to-signal ratios can erase the encoded latent variance and are rejected.',
    limits: [
      {
        name: 'GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE',
        maximum: 32,
        reason: 'Bounds the private dense observation covariance factorization.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/variance-reduction-parameters.ts'
      },
      {
        name: 'GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT',
        maximum: 128,
        reason: 'Bounds the width of the conditional covariance and the deterministic argmax.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/variance-reduction-parameters.ts'
      },
      {
        name: 'GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT',
        maximum: 256,
        reason: 'Bounds the target sum and the height of the conditional covariance.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/variance-reduction-parameters.ts'
      },
      {
        name: 'GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS',
        maximum: 32,
        reason: 'Bounds the statically declared greedy rounds and command-node count.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/variance-reduction-parameters.ts'
      }
    ]
  },
  GPUSpatialBalancedSample: {
    tier: 'reference',
    limits: [
      {
        name: 'rows',
        maximum: 4096,
        reason: 'The per-stratum selection pass is serial.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample.ts'
      },
      {
        name: 'strata',
        maximum: 256,
        reason: 'The per-stratum selection pass is serial.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample.ts'
      }
    ]
  },
  GPUSpatialSampleLocalVariance: {
    tier: 'reference',
    limits: [
      {
        name: 'sites',
        maximum: 32,
        reason:
          'Neighborhood membership fits one uint32 and the weight solve is a small dense system.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/survey-sample/survey-variance-nodes.ts'
      }
    ]
  },
  GPUInhomogeneousPointPattern: {
    tier: 'reference',
    limits: [
      {
        name: 'events',
        maximum: 4096,
        reason: 'The intensity and pair kernels are all-pairs, O(n squared).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      },
      {
        name: 'radii',
        maximum: 256,
        reason: 'Radii are evaluated in a single resident curve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      },
      {
        name: 'overlapEdgePairs',
        maximum: 1048576,
        reason: 'Bounds the per-pair triangle-intersection loop of the overlap term.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      }
    ]
  },
  GPUSpatialCrossValidation: {
    tier: 'reference',
    limits: [
      {
        name: 'rows',
        maximum: 65536,
        reason:
          'Each buffer-mask invocation scans all rows, so work grows as folds times rows squared.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation.ts'
      },
      {
        name: 'foldCount',
        maximum: 64,
        reason: 'Masks are fold-major, rows times folds entries each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation.ts'
      },
      {
        name: 'designRows',
        maximum: 256,
        reason: 'Fold designs run as one serial invocation each (64 rows for NNDM).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/spatial-validation-design.ts'
      }
    ]
  },
  GPUS2CapCovering: {
    tier: 'reference',
    limitation:
      "The default 'uniform' enumeration tests every cell at the level in one invocation per cap, so the level is at most 8. The option refinement: 'level-synchronous' prunes by level in parallel and reaches level 15 with the same cells.",
    limits: [
      {
        name: 'uniformLevel',
        maximum: 8,
        reason:
          "Each cap's invocation tests every cell at the level (default uniform enumeration).",
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-s2-cap-covering.ts'
      }
    ]
  },
  GPUS2PolygonCovering: {
    tier: 'reference',
    limitation:
      "Both refinements use parallel segmented ring preparation and bounded cell predicates. The default 'serial' route recovers the ordered depth-first prefix with subtree sizes and ranks; maximumVisitedCells bounds that published prefix while up to that many candidate cells can be classified per configured level. The 'level-synchronous' route suppresses the whole cover on frontier exhaustion. Each work invocation processes at most 4,096 input edges or edge pairs; larger rings use integer winding partials.",
    limits: [
      {
        name: 'maximumVisitedCells',
        maximum: 1048576,
        reason:
          'Bounds the serial published DFS prefix and per-level candidate slots; level-synchronous exhaustion suppresses the whole cover.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-s2-polygon-covering.ts'
      }
    ]
  },
  GPURasterSpectralFilter: {
    limits: [
      {
        name: 'grid dimension',
        maximum: 2048,
        reason:
          'Published GPUFFT2D radix-two limit; each complex field must fit a device storage binding.',
        source: 'modules/analysis/src/raster-analysis/spectral-filter/gpu-raster-spectral-filter.ts'
      }
    ],
    limitation:
      'Complete periodic resident grid; any missing input invalidates the entire filtered field. Frequencies are cycles per pixel.'
  },
  GPURasterEndmemberDiscovery: {
    tier: 'reference',
    limitation:
      'Seeded local N-FINDR search. A large common band can suppress squared edge contributions under float32 scaling and make a nondegenerate tile invalid.',
    limits: [
      {
        name: 'MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT',
        maximum: 128,
        reason:
          'Each swap round checks every usable cell against each simplex vertex in one invocation.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-endmember-discovery.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT',
        maximum: 32,
        reason: 'Bounds the work of building the full-band Gram matrix.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-endmember-discovery.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT',
        maximum: 4,
        reason: 'Bounds the simplex dimension and local Gram storage.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-endmember-discovery.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS',
        maximum: 32,
        reason: 'Bounds the graph nodes for successive search and gate-update rounds.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-endmember-discovery.ts'
      }
    ]
  },
  GPURasterSpectralISRA: {
    tier: 'scale',
    limitation:
      'Each fit needs enough usable nonnegative bands and a nonzero design. Rank deficiency can make abundances nonunique. A nonzero normalized residual component below 2^-63 invalidates the pixel.',
    limits: [
      {
        name: 'bandCount',
        maximum: 256,
        reason: 'Bounds the private active-band mask per pixel.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-isra.ts'
      },
      {
        name: 'endmemberCount',
        maximum: 8,
        reason: 'Bounds the dense normal matrix per pixel.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-isra.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_ISRA_ITERATIONS',
        maximum: 512,
        reason: 'Bounds the dense iteration loop in each parallel invocation.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-isra.ts'
      }
    ]
  },
  GPURasterSpectralNMF: {
    tier: 'reference',
    limitation:
      'Seed-dependent factor order and scale. Factors and squared residual must be finite in original float32 units at initialization and after each sweep. An overflowing seed residual stops the fit.',
    limits: [
      {
        name: 'MAXIMUM_SPECTRAL_NMF_CELL_COUNT',
        maximum: 128,
        reason: 'Bounds fixed-order cell sums in each factor update.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-nmf.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_NMF_BAND_COUNT',
        maximum: 32,
        reason: 'Bounds fixed-order band sums in each factor update.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-nmf.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT',
        maximum: 8,
        reason: 'Bounds the rank of both factors and the work of their updates.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-nmf.ts'
      },
      {
        name: 'MAXIMUM_SPECTRAL_NMF_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the graph nodes for alternating sweeps and gate updates.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-nmf.ts'
      }
    ]
  },
  GPURasterPansharpen: {
    tier: 'scale',
    limitation:
      'Multispectral and optional reference bands must already share the PAN grid. Brovey invalidates an overflowing PAN-to-intensity ratio even when the fused values would fit. With positive PAN variance, Gram–Schmidt invalidates supported cells when nonzero intensity contrast yields a centered sum of squares below the normal float32 range.',
    limits: [
      {
        name: 'grid cells',
        maximum: 16777216,
        reason:
          'Keeps moment counts exact in float32. Device bindings and dispatch limits also apply.',
        source: 'modules/analysis/src/raster-analysis/pansharpen/gpu-raster-pansharpen.ts'
      },
      {
        name: 'multispectral.length',
        maximum: 4,
        reason: 'Packs one spectrum into four float32 components for fusion and quaternion Q4.',
        source: 'modules/analysis/src/raster-analysis/pansharpen/pansharpen-parameters.ts'
      },
      {
        name: 'boxFilterSize',
        maximum: 17,
        reason: 'Bounds the HPF square stencil to 289 samples per cell.',
        source: 'modules/analysis/src/raster-analysis/pansharpen/gpu-raster-pansharpen.ts'
      }
    ]
  },
  GPURasterCurvilinearConservativeRemapping: {
    tier: 'scale',
    limitation:
      'Uses straight-sided planar quadrilaterals in destination cell coordinates. For union coverage, source cell interiors must be disjoint. Float32 clipping and application can refuse subnormal or overflowing arithmetic, and any invalid source quad withholds the entire preparation.',
    limits: [
      {
        name: 'source cell count',
        maximum: 1048576,
        reason: 'Bounds the power-of-two BVH allocation and depth.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      },
      {
        name: 'each destination axis',
        maximum: 1048576,
        reason: 'Keeps consecutive destination edges distinguishable in float32.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      },
      {
        name: 'MAXIMUM_CURVILINEAR_CORNER_COORDINATE',
        maximum: 4194304,
        reason: 'Bounds normalized corner magnitudes for edge differences and cross products.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      },
      {
        name: 'maximumCandidates',
        maximum: 256,
        reason: 'Bounds positive-area overlaps and the reserved weight stride per destination.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      },
      {
        name: 'maximumNodeVisits',
        maximum: 4096,
        reason: 'Bounds indexed query work per destination cell.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      },
      {
        name: 'destination cell count times maximumCandidates',
        maximum: 1073741824,
        reason: 'Keeps packed weight rows addressable in uint32. Device binding limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/remote-sensing/curvilinear-remapping/curvilinear-remapping-parameters.ts'
      }
    ]
  },
  GPURasterRegistration: {
    limits: [
      {
        name: 'periodicDimension',
        maximum: 2048,
        reason: 'Three complex scratch fields of side squared must fit one 128 MiB binding.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-registration.ts'
      },
      {
        name: 'maskedDimension',
        maximum: 512,
        reason:
          'Six padded correlation fields (about twice the side, rounded to a power of two) plus FFT scratch must fit device storage; the masked statistics and refinement sums are serial per cell.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/raster-masked-registration.ts'
      }
    ]
  },
  GPURasterDenseDisplacement: {
    tier: 'scale',
    limitation:
      'Bands share an invertible affine grid and large motion, occlusion or brightness changes can make estimates unreliable. Extreme gradient ratios can erase confidence, nonfinite affine arithmetic invalidates affected cells, and a multilevel frame with a centered calibrated magnitude above 2^127 is invalid.',
    limits: [
      {
        name: 'MAXIMUM_DENSE_DISPLACEMENT_DIMENSION',
        maximum: 16384,
        reason: 'Bounds raster coordinates and subpixel offsets in float32.',
        source:
          'modules/analysis/src/raster-analysis/dense-displacement/dense-displacement-parameters.ts'
      },
      {
        name: 'MAXIMUM_DENSE_DISPLACEMENT_CELL_COUNT',
        maximum: 4194304,
        reason: 'Keeps each seven-word-per-cell moment buffer at or below 112 MiB.',
        source:
          'modules/analysis/src/raster-analysis/dense-displacement/dense-displacement-parameters.ts'
      },
      {
        name: 'MAXIMUM_DENSE_DISPLACEMENT_RADIUS',
        maximum: 15,
        reason: 'Bounds the integration window to a half-width of 31 with Gaussian weighting.',
        source:
          'modules/analysis/src/raster-analysis/dense-displacement/dense-displacement-parameters.ts'
      },
      {
        name: 'MAXIMUM_DENSE_DISPLACEMENT_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the number of unrolled warp rounds at each pyramid level.',
        source:
          'modules/analysis/src/raster-analysis/dense-displacement/dense-displacement-parameters.ts'
      },
      {
        name: 'MAXIMUM_DENSE_DISPLACEMENT_PYRAMID_LEVELS',
        maximum: 10,
        reason: 'Bounds graph size. Pyramid reduction stops when either axis is at most 32.',
        source:
          'modules/analysis/src/raster-analysis/dense-displacement/dense-displacement-parameters.ts'
      }
    ]
  },
  GPURasterSimilarityRegistration: {
    tier: 'scale',
    limitation:
      'The two bands share a radix-two lattice. The fit admits moving-to-reference scales of 0.5–2 and can be unresolved with repeated texture, limited nonwrapped overlap, or a singular rounded affine. Tile residual error includes radiometric differences and interpolation.',
    limits: [
      {
        name: 'MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION',
        maximum: 512,
        reason:
          'Bounds each raster axis and keeps a full complex FFT field at or below 2 MiB. Axes start at 32 and device limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/similarity-registration/similarity-registration-parameters.ts'
      },
      {
        name: 'MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT',
        maximum: 16,
        reason: 'Each named tile adds a separately declared phase and diagnostic graph.',
        source:
          'modules/analysis/src/raster-analysis/similarity-registration/similarity-registration-parameters.ts'
      }
    ]
  },
  GPURasterRegionGraph: {
    limitation:
      'Auto selects fixed Boruvka for larger fixed-count requests, supporting 65,535 regions subject to device bindings. Dense and adaptive routes retain 256 regions.',
    tier: 'scale',
    limits: [
      {
        name: 'regionCount (dense/adaptive)',
        maximum: 256,
        reason: 'Dense or adaptive reference envelope.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      },
      {
        name: 'regionCount',
        maximum: 65535,
        reason: 'Fixed-count Boruvka route; device bindings also apply.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Merge rounds are unrolled into the command graph.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      }
    ]
  },
  GPURasterFractionalCoverage: {
    limitation:
      'Default searchStructure bounds indexes zone pixel bounds and tiles candidate scratch; brute-force retains its dense pair cap. Candidate-budget exhaustion publishes saturated requiredCount and invalidates unvisited support; inspect candidateOverflow and output overflow. Identity transforms are preserved; nonidentity snapping is capped at 1e-5 pixel per axis (four float32 steps at most).',
    limits: [
      {
        name: 'zoneCountTimesCellCount (searchStructure brute-force)',
        maximum: 4194304,
        reason: 'Explicit dense reference coverage bounds zone by cell scratch.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      },
      {
        name: 'candidateCapacity (bounds)',
        maximum: 4294967294,
        reason:
          'uint32 candidate offsets reserve a saturated sentinel; bindings and tiled command budgets apply.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      }
    ]
  },
  GPURasterFractionalZonalStatistics: {
    limits: [
      {
        name: 'zoneCount',
        maximum: 4294967295,
        reason:
          'uint32 zone count; the 16-byte per-zone summary and all coverage, raster and output views must fit device bindings.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      }
    ],
    limitation:
      'Consumes precomputed coverage with no inherited zone-times-cell cap. Uniform area uses planar coordinate units squared; geographic/web-mercator modes use ground square meters and require an axis-aligned grid. Explicit positive finite cellAreas require uniform cellSizeMode and exactly grid.width * grid.height rows, and cannot be combined with ground modes. Invalid support or unrepresentable aggregates suppress affected zones with NaNs and validity zero. Coverage construction defaults to bounds-indexed tiled candidates; only explicit brute-force coverage has the 4,194,304 pair ceiling. The 16-byte zone summary permits at most 8,388,608 zones at a 128 MiB binding limit.'
  },
  GPUTerrainBreach: {
    limitation:
      'Scratch and caller bindings are validated before graph declarations. elevationDecrement must round to a finite float32 value.',
    tier: 'reference',
    limits: [
      {
        name: 'scratchWords',
        maximum: 4294967295,
        reason:
          'Search scratch is pits times (steps + 1) times the search window, two words per cell, and must be addressable with 32 bits and fit the device storage binding.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-breach.ts'
      }
    ]
  },
  GPUTerrainDepressionHierarchy: {
    tier: 'reference',
    limitation:
      'The merge-tree build is serial: one GPU invocation walks the sorted cells with union-find, so time grows linearly with the cell count and very large grids can approach GPU watchdog limits.'
  },
  GPUTerrainDEMCoregistration: {
    tier: 'reference',
    limits: [
      {
        name: 'grid cell count with correlationLength > 0',
        maximum: 92672,
        reason:
          'Two covariance partial planes each hold cells x ceil(cells / 256) float32 values. The next cell exceeds the core 128 MiB storage-binding limit. This cap also bounds uint32 partial indices.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration.ts'
      },
      {
        name: 'grid cell count with registration',
        maximum: 65536,
        reason: 'Bounds exact GPU ranking, fit scratch and float32 pixel coordinates.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/dem-registration/dem-registration-parameters.ts'
      },
      {
        name: 'registration.maximumIterations',
        maximum: 32,
        reason: 'Bounds the unrolled GPU-gated Nuth–Kääb graph.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/dem-registration/dem-registration-parameters.ts'
      },
      {
        name: 'horizontal candidate count',
        maximum: 25,
        reason: 'Fixed five-by-five search lattice.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/dem-registration/dem-registration-parameters.ts'
      },
      {
        name: 'horizontal candidate displacement per pixel axis',
        maximum: 8,
        reason: 'Twice the maximum search spacing of four pixels.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/dem-registration/dem-registration-parameters.ts'
      }
    ],
    limitation:
      'Nonzero correlation evaluates full quadratic covariance in bounded 256-cell tiles. Opt-in registration requires a grid of at least two cells per axis. Horizontal search uses a finite lattice and common stable support. Nuth–Kääb requires a projected or local planar grid and can exhaust its update budget. Tilt fits a plane. Uncertainty is conditional on the fitted horizontal and tilt coefficients.'
  },
  GPUSplatAttributeRaster: {
    tier: 'scale',
    limitation:
      'An opacity cutoff of one is unreachable for a finite walk, including when stored transmittance underflows.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatCommandNodeLimit,
      {
        name: 'MAXIMUM_ATTRIBUTE_COMPONENTS',
        maximum: 4,
        reason: 'Bounds the packed vector width of a float32 attribute.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-attribute-raster.ts'
      }
    ]
  },
  GPUSplatChangeDetection: {
    tier: 'scale',
    limitation:
      'Depth comparisons require camera-z values. Typed depth descriptors must supply status.candidateOverflow and status.precisionCullCount and agree on the statistic. Typed elevation variance requires an explicit splatDepth mode. Supply varianceRaster only when the descriptor has a variance view.',
    limits: [
      splatImageAxisLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS',
        maximum: 4194304,
        reason: 'Bounds raster scratch and RGBA bindings and provides fixed-point headroom.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-change-detection.ts'
      },
      {
        name: 'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE',
        maximum: 1000000,
        reason:
          'Clamps the absolute standardized change including nonzero change at zero detection level.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-change-detection.ts'
      }
    ]
  },
  GPUSplatClustering: {
    tier: 'scale',
    limitation:
      'Overlap classification needs enough float32 precision in the center difference to preserve thin-axis separation. Unresolved overlap on an otherwise eligible edge sets candidateOverflow. A NaN coefficient still qualifies at a zero overlap cutoff.',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighbor or edge scratch column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-clustering.ts'
      },
      {
        name: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the number of unrolled graph rounds.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-clustering.ts'
      }
    ]
  },
  GPUSplatCollisionQuery: {
    tier: 'scale',
    limitation:
      'Tests every eligible pair. A pair is unresolved when its shape or score exceeds the supported numerical range or the centre-rounding guard crosses the contact threshold.',
    limits: [
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS',
        maximum: 262144,
        reason: 'Bounds each prepared geometry table to 16 MiB.',
        source:
          'modules/analysis/src/splat-analysis/collision-query/splat-collision-query-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS',
        maximum: 1048576,
        reason: 'Bounds each of the three pair scratch columns to 4 MiB.',
        source: 'modules/analysis/src/splat-analysis/collision-query/gpu-splat-collision-query.ts'
      },
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS',
        maximum: 32,
        reason: 'Bounds the golden-section search within each pair invocation.',
        source:
          'modules/analysis/src/splat-analysis/collision-query/splat-collision-query-parameters.ts'
      }
    ]
  },
  GPUSplatContribution: {
    tier: 'scale',
    limitation:
      'The minimumAlpha cutoff compares rounded float32 responses. Very small off-center falloff can round to the center response.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT',
        maximum: 64,
        reason: 'Bounds the number of frame walks declared per graph.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-contribution.ts'
      },
      {
        name: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT',
        maximum: 4294967295,
        reason: 'Bounds the fixed-point term count and the uint32 visit count per splat.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-contribution.ts'
      }
    ]
  },
  GPUSplatCoverage: {
    tier: 'scale',
    limitation:
      'The minimumAlpha cutoff compares rounded float32 responses. Very small off-center falloff can round to the center response.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatCrossSection: {
    tier: 'scale',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatDensity: {
    tier: 'scale',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_DENSITY_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-density.ts'
      }
    ]
  },
  GPUSplatDepth: {
    tier: 'scale',
    limitation:
      'Every depth product uses the final minimumOpacity gate. Ray-maximum depth can fall back to center depth when the float32 ray metric is unusable. In orthographic views, adding the camera translation can erase small displacements before the pixel offset is subtracted.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatDepthToPointCloud: {
    tier: 'scale',
    limitation:
      'Camera coordinates and the inverse calculation must fit finite float32. Large camera translations can erase small offsets before rotation. Use a local origin near the camera. Typed depthRaster.status requires candidateOverflow and precisionCullCount and accepts optional overflow and complete. Nonzero capacity or precision loss, or zero complete, sets output.status.candidateOverflow.',
    limits: [splatImageAxisLimit, splatCommandNodeLimit]
  },
  GPUDepthTerrainAnchor: {
    tier: 'scale',
    limitation:
      'Requires co-registered depth and DEM range on one pinhole camera grid. DEM medians are histogram-quantized. Unmasked foreground can bias bins when it dominates their samples. Image dimensions, fit bins and smoothing radius must fit the device storage and dispatch limits.',
    limits: [
      {
        name: 'HISTOGRAM_SUBBINS',
        maximum: 256,
        reason: 'Each quantile bin reserves this many uint32 counters for its DEM median.',
        source:
          'modules/analysis/src/splat-analysis/depth-terrain-anchor/depth-terrain-anchor-parameters.ts'
      }
    ]
  },
  GPUSplatDepthVariance: {
    tier: 'scale',
    limitation:
      'Orthographic camera translation can erase small displacements before the pixel offset is subtracted. An unusable ray-maximum metric marks a sample numerically unresolved. With three or more nonmonotonic ray-maximum samples, changing the center-depth visit order can change the layer count.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatElevationProfile: {
    tier: 'scale',
    limitation:
      'Ray-maximum correction accepts a subnormal float32 scale only when the original quaternion proves the axis is perpendicular to the ray. An unsupported scale or unrepresentable correction produces NUMERICAL_FAILURE when the station otherwise has a surface.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT',
        maximum: 1048576,
        reason: 'Bounds the largest per-station scratch binding to 16 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-elevation-profile.ts'
      }
    ]
  },
  GPUSplatFeatureLifting: {
    tier: 'scale',
    limitation:
      'Views must use the same Gaussian row order and matching pixel grids. The contributor excludes views with failed image certificates. Candidate loss, projection culls and fixed-point terms rounded to zero clear completeness. Small positive weights can amplify mean error. The accumulation binding uses 24 bytes per Gaussian in mask mode or 12 bytes times (feature count + 1) per Gaussian in feature mode, plus one status word for a nonempty scene.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT',
        maximum: 64,
        reason: 'Bounds declarations and the sum of projection-cull counts across views.',
        source: 'modules/analysis/src/splat-analysis/feature-lifting/gpu-splat-feature-lifting.ts'
      },
      {
        name: 'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT',
        maximum: 1024,
        reason: 'Bounds the per-pixel and per-Gaussian feature loops.',
        source: 'modules/analysis/src/splat-analysis/feature-lifting/gpu-splat-feature-lifting.ts'
      },
      {
        name: 'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE',
        maximum: 65536,
        reason: 'Bounds feature and query component magnitudes for the fixed-point accumulation.',
        source:
          'modules/analysis/src/splat-analysis/feature-lifting/splat-feature-lifting-parameters.ts'
      },
      {
        name: 'FIXED_POINT_MAXIMUM_TERM_COUNT',
        maximum: 4294967295,
        reason: 'Bounds the total image pixels and in turn the number of terms per Gaussian.',
        source: 'modules/analysis/src/analysis-core/kernels/fixed-point-accumulator.ts'
      }
    ]
  },
  GPUSplatFrame: {
    tier: 'scale',
    limitation:
      'Rounding projected factors can change tile membership for a tilted circular splat on an integer support boundary. Unblurred square-pixel orthographic views with coordinate-aligned camera axes handle the circular tie.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT',
        maximum: 33554431,
        reason: 'Fits uint32 tile offsets and the terminal offset in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
      },
      {
        name: 'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT',
        maximum: 33554432,
        reason: 'Fits each packed tile-pair sort column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
      }
    ]
  },
  GPUSplatMeasurement: {
    tier: 'scale',
    limitation:
      'Classic marching cubes samples a resident grid and can leave open edges. Capacity loss can leave partial measurements. The scene-dependent density floor, float32 ambiguity and bounded BVH walks limit usable distances.',
    limits: [
      {
        name: 'SPLAT_MEASUREMENT_MAXIMUM_CELLS',
        maximum: 262144,
        reason: 'Bounds voxel scratch and the number of signed-distance samples.',
        source: 'modules/analysis/src/splat-analysis/measurement/splat-measurement-parameters.ts'
      },
      {
        name: 'SPLAT_MEASUREMENT_MAXIMUM_QUERIES',
        maximum: 262144,
        reason: 'Bounds the geometry batch and its per-row diagnostics.',
        source: 'modules/analysis/src/splat-analysis/measurement/splat-measurement-parameters.ts'
      },
      {
        name: 'SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES',
        maximum: 65536,
        reason: 'Bounds retained triangle storage and the depth of the BVH.',
        source: 'modules/analysis/src/splat-analysis/measurement/splat-measurement-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS',
        maximum: 8,
        reason: 'Bounds Gaussian voxel scatter along each axis.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      },
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS',
        maximum: 8388608,
        reason: 'Fits a packed quaternion column in the core 128 MiB storage binding.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      }
    ]
  },
  GPUSplatNormals: {
    tier: 'scale',
    limitation:
      'The depth route accepts camera-z rasters. Typed depth descriptors require status.candidateOverflow and status.precisionCullCount. An oblique perspective view can reverse a nearly tangent covariance normal when its tangent plane lies within the rounding error of the reconstructed camera eye.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatOrthomosaic: {
    tier: 'scale',
    limitation:
      'Georeferencing requires a nadir camera made from the same grid as the affine. Supply the nadir orientation and use getRasterGridAffineFromSplatGrid for the affine.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatOutlierDetection: {
    tier: 'scale',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-outlier-detection.ts'
      }
    ]
  },
  GPUSplatOverlap: {
    tier: 'scale',
    limitation:
      'Float32 center differences can lose thin-axis separation. A scaled determinant below the smallest normal float32 makes the pair and the row maximum unavailable and sets candidateOverflow. With opacity weighting, a pair with either opacity zero resolves to zero overlap before the determinant is evaluated.',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_OVERLAP_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood or coefficient column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-overlap.ts'
      }
    ]
  },
  GPUSplatPrincipalAxes: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS',
        maximum: 5592405,
        reason: 'Fits six covariance words per row in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-principal-axes.ts'
      },
      {
        name: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO',
        maximum: 1000000,
        reason: 'Bounds reported anisotropy ratios and keeps divisors away from zero.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-principal-axes.ts'
      }
    ]
  },
  GPUSplatRayGrid: {
    tier: 'scale',
    limitation:
      'Call validateSplatRayGridQueryCompatibility before building for raycast, LiDAR, sky view or solar exposure. Those queries enforce GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS for packed scene scratch.',
    limits: [
      splatVoxelAxisLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT',
        maximum: 33554431,
        reason: 'Fits uint32 CSR offsets and the terminal offset in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT',
        maximum: 8388608,
        reason: 'Fits packed quaternion rows in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT',
        maximum: 33554432,
        reason: 'Fits each pair and radix-sort column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS',
        maximum: 65536,
        reason: 'Bounds the number of cells generated for each splat support box.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      }
    ]
  },
  GPUSplatRaycast: {
    tier: 'scale',
    limitation:
      'General projected peaks within a relative 2^-43 can tie at segment endpoints or when ordering hits. Projection uncertainty near an outer face can misclassify an oblique hit when the walk cannot resolve its side from the center. Rounding can hide small offsets, falloff or density tails. Normalized direction components with magnitude below 2^-126 are treated as parallel, and recovered ordered weights below 2^-103 can round to zero.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      splatRayCellResponseLimit,
      splatCommandNodeLimit
    ]
  },
  GPUSplatRelight: {
    tier: 'scale',
    limitation:
      'Uses one achromatic directional sun and a uniform diffuse sky. Ratio mode retains baked light artifacts and requires an original diffuse factor of at least 1/1024. Material roughness is floored at 1/16. Packed RGBA and scratch rows are limited to 8,388,608 by the portable 128 MiB binding cap and may be limited further by the device.',
    limits: [
      {
        name: 'MAXIMUM_RELIGHT_INPUT_MAGNITUDE',
        maximum: 65536,
        reason: 'Bounds lighting strengths and captured RGB to leave float32 shading headroom.',
        source: 'modules/analysis/src/splat-analysis/relight/splat-relight-parameters.ts'
      }
    ]
  },
  GPUSplatSelection: {
    tier: 'scale',
    limits: [
      splatTransformRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SELECTION_MAXIMUM_CLASSES',
        maximum: 32,
        reason: 'Bounds the class filter walk per row.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-selection.ts'
      }
    ]
  },
  GPUSplatShapeStatistics: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS',
        maximum: 8388608,
        reason: 'Fits the packed rotations in a 128 MiB storage binding.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-shape-statistics.ts'
      }
    ]
  },
  GPUSplatSHRotation: {
    tier: 'scale',
    limitation:
      'Supports degrees 0–3 and proper rotations. Band projection and coefficient accumulation run in float32. A result outside the finite float32 range invalidates the row.',
    limits: [splatSHDegreeLimit, splatSHCoefficientBindingLimit, splatCommandNodeLimit]
  },
  GPUSplatSimplify: {
    tier: 'scale',
    limitation:
      'Re-encoding a fitted quaternion in float32 can shift a very thin axis even for identical source shapes. The compact tail has masked NaN positions.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS',
        maximum: 1048576,
        reason: 'Bounds sorting, scanning and fit state.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 1048576,
        reason: 'Bounds packed output columns to 16 MiB each.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP',
        maximum: 4096,
        reason: 'Bounds serial moments and color accumulation per group.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS',
        maximum: 256,
        reason: 'Allocates at most eight key bits per color channel.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS',
        maximum: 256,
        reason: 'Allocates at most eight key bits per projected cube-face coordinate.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS',
        maximum: 62,
        reason: 'Fits a composite key in two words with two reserved row-classification bits.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      }
    ]
  },
  GPUSplatSimulateLiDAR: {
    tier: 'scale',
    limitation:
      'Ranges and layer gaps use rounded distances. An inconclusive gap can set candidateOverflow. Normalization can move an oblique generated beam hit past either inclusive range bound. Only a single-distance gate flags that uncertainty through candidateOverflow.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      splatRayCellResponseLimit,
      splatCommandNodeLimit,
      {
        name: 'SPLAT_LIDAR_MAXIMUM_RETURN_COUNT',
        maximum: 255,
        reason: 'Saturates the reported per-beam layer count.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-lidar-wgsl.ts'
      },
      {
        name: 'MAXIMUM_SEED',
        maximum: 4294967295,
        reason: 'Fits the Philox seed in one unsigned word.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-lidar-parameters.ts'
      }
    ]
  },
  GPUSplatSkyViewFactor: {
    tier: 'scale',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      {
        name: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT',
        maximum: 8192,
        reason: 'Bounds the fixed-order fold per target.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-sky-view-factor.ts'
      },
      {
        name: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT',
        maximum: 32,
        reason: 'Bounds private azimuth-sector arrays in one invocation.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-sky-view-factor.ts'
      }
    ]
  },
  GPUSplatSolarExposure: {
    tier: 'scale',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      {
        name: 'GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS',
        maximum: 8192,
        reason: 'Bounds the fixed-order fold over the sun schedule at each target.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-solar-exposure.ts'
      }
    ]
  },
  GPUSplatTSDFFusion: {
    tier: 'scale',
    limitation:
      'Accepts camera-z depth. Invalid live fusion settings set invalidParameters and preserve the voxel fields. The complete flag certifies only the current integration submission.',
    limits: [splatImageAxisLimit, splatVoxelAxisLimit, splatVoxelCellLimit, splatCommandNodeLimit]
  },
  GPUSplatToDSM: {
    tier: 'scale',
    limitation:
      'For ray-maximum correction, a scale below 2^-126 scene units requires quaternion words that prove the axis is horizontal. If that condition fails, or a slope or correction is unrepresentable, the raster uses center depth.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatToMesh: {
    tier: 'scale',
    limitation:
      'Classic Marching Cubes can leave holes at ambiguous faces and emits unshared triangle vertices. Upstream field loss can create or erase crossings.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES',
        maximum: 3728270,
        reason:
          'Fits a packed positions or normals binding at 36 bytes per output triangle in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-mesh.ts'
      }
    ]
  },
  GPUSplatToPointCloud: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT',
        maximum: 4096,
        reason: 'Bounds work per input Gaussian.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS',
        maximum: 8388608,
        reason: 'Fits packed RGBA and quaternion bindings in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA',
        maximum: 8,
        reason: 'Bounds the support used for truncated Gaussian sampling.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED',
        maximum: 4294967295,
        reason: 'Fits the Philox key in one unsigned word.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'MAXIMUM_SAMPLE_ATTEMPTS',
        maximum: 128,
        reason: 'Bounds the rejection loop for each candidate sample.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud-nodes.ts'
      }
    ]
  },
  GPUSplatToVoxelGrid: {
    tier: 'scale',
    limitation:
      'Footprint reach can report loss conservatively for rotated splats. Rotated splats use compensated displacement and rotation when displacement exceeds 4096 times the narrowest scale and the intermediate products fit the compensated path. Invalid live parameters set candidateOverflow.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS',
        maximum: 8388608,
        reason: 'Fits rotations in 128 MiB and bounds the fixed-point term count.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      },
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS',
        maximum: 8,
        reason: 'Bounds the per-row footprint to 17 candidate cells along each axis.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      }
    ]
  },
  GPUSplatTrainingStep: {
    tier: 'reference',
    limitation:
      'Fits projected Gaussians against one image with an exhaustive tile scan and four-sigma support. Derivatives hold depth order and support membership fixed. Contribution products and residuals use float32. Densification, camera optimization, depth and 3D projection derivatives, and a sparse tile index are outside scope.',
    limits: [
      {
        name: 'GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS',
        maximum: 256,
        reason: 'With 64 tile candidates, caps the per-pixel tape at 32 MiB.',
        source: 'modules/analysis/src/splat-analysis/training/splat-training-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_TRAINING_MAXIMUM_SPLATS',
        maximum: 256,
        reason: 'Bounds the exhaustive tile scan and caps the gradient partials at 12 MiB.',
        source: 'modules/analysis/src/splat-analysis/training/splat-training-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS',
        maximum: 64,
        reason: 'Caps the candidate walk and the number of tape rows per pixel.',
        source: 'modules/analysis/src/splat-analysis/training/splat-training-parameters.ts'
      },
      {
        name: 'GPU_ADAM_STEP_MAXIMUM_ITERATIONS',
        maximum: 10000,
        reason: 'Bounds the Adam bias-correction step and loss history.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-adam-step.ts'
      },
      {
        name: 'MAXIMUM_TRAINING_COMMAND_NODES',
        maximum: 31,
        reason: 'Bounds the command graph for one render, adjoint and projected Adam update.',
        source: 'modules/analysis/src/splat-analysis/training/gpu-splat-training-step.ts'
      }
    ]
  },
  GPUSplatTransform: {
    tier: 'scale',
    limitation:
      'Normalizing an orientation into float32 can shift the axis of a very thin Gaussian, including under an identity transform.',
    limits: [splatTransformRowLimit, splatCommandNodeLimit]
  },
  GPUSplatTransportMorph: {
    tier: 'scale',
    limitation:
      'Research prototype with a dense uniform-mass coupling. Costs divided by epsilon must be at most 1024. Subnormal float32 masses are zeroed and weighted coordinate terms can flush to zero. Pair opacities interpolate additive weights. Rendered alpha depends on compositing.',
    limits: [
      {
        name: 'GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS',
        maximum: 64,
        reason:
          'Bounds the dense pair table at 4,096 rows and fits each marginal in one workgroup.',
        source:
          'modules/analysis/src/splat-analysis/transport-morph/splat-transport-morph-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS',
        maximum: 256,
        reason: 'Bounds the log-domain Sinkhorn graph at five commands per sweep.',
        source:
          'modules/analysis/src/splat-analysis/transport-morph/splat-transport-morph-parameters.ts'
      }
    ]
  },
  GPUSplatViewColor: {
    tier: 'scale',
    limitation:
      'Evaluates one direction per Gaussian. Directional degrees require camera and center positions that remain distinct in float32.',
    limits: [splatSHDegreeLimit, splatSHCoefficientBindingLimit, splatCommandNodeLimit]
  },
  GPUSplatViewshed: {
    tier: 'scale',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT',
        maximum: 8388608,
        reason: 'Fits four scratch words per target in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-viewshed.ts'
      }
    ]
  },
  GPUSplatVoxelMerge: {
    tier: 'scale',
    limitation:
      'Re-encoding a fitted quaternion in float32 can shift a very thin axis even for identical source shapes. The compact tail has masked NaN positions.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS',
        maximum: 1048576,
        reason: 'Bounds sort and scan workspace.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      },
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 1048576,
        reason: 'Bounds packed quaternion output to 16 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      },
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL',
        maximum: 4096,
        reason: 'Bounds the serial moment walk per occupied voxel.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      }
    ]
  },
  GPUVolumeSplatFit: {
    tier: 'reference',
    limitation:
      'Fits one local Cartesian frame with axis-aligned Gaussians. Minibatches use the full update budget. A tile with a potentially underflowed normalized Gaussian tail reports unavailable error metrics.',
    limits: [
      splatVoxelAxisLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS',
        maximum: 64,
        reason: 'Bounds the Gaussian walk per sampled or measured voxel.',
        source: 'modules/analysis/src/splat-analysis/volume-fit/volume-fit-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS',
        maximum: 1048576,
        reason: 'Bounds volume allocations and work in the final reconstruction.',
        source: 'modules/analysis/src/splat-analysis/volume-fit/volume-fit-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE',
        maximum: 256,
        reason: 'Bounds the reduction over minibatch rows.',
        source: 'modules/analysis/src/splat-analysis/volume-fit/volume-fit-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the unrolled optimizer graph and sampled evaluations.',
        source: 'modules/analysis/src/splat-analysis/volume-fit/volume-fit-parameters.ts'
      },
      {
        name: 'GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY',
        maximum: 1.0000000150474662e30,
        reason: 'Keeps scaled summed contributions in the finite float32 range.',
        source: 'modules/analysis/src/splat-analysis/volume-fit/volume-fit-parameters.ts'
      }
    ]
  },
  GPUSplatWalkableSurface: {
    tier: 'scale',
    limitation:
      'Samples at column centers and merges intervals within a layer. Selects one floor per column, so thin obstacles between samples can be missed. Optional capsule checks are exhaustive and can remain unresolved near contact.',
    limits: [
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS',
        maximum: 64,
        reason: 'Bounds vertical interval scatter and per-column floor searches.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_VOXELS',
        maximum: 4194304,
        reason: 'Bounds the three-word-per-voxel accumulator to 48 MiB.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS',
        maximum: 8,
        reason: 'Bounds each splat footprint to 17 by 17 candidate pixel centers.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_SCENE_ROWS',
        maximum: 1048576,
        reason: 'Bounds prepared geometry to a 64 MiB storage binding.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_CAPSULES',
        maximum: 65536,
        reason: 'Bounds query dispatches even with an empty scene.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS',
        maximum: 262144,
        reason: 'Bounds exhaustive capsule and ellipsoid contact tests.',
        source:
          'modules/analysis/src/splat-analysis/walkable-surface/splat-walkable-surface-parameters.ts'
      }
    ]
  },
  GPULidarNoiseModel: {
    tier: 'scale',
    limitation:
      'Uses one clean hit per sub-ray in a finite, equally weighted beam footprint and a simplified sensor response. Mixed edges require clean samples on both sides of the edge.',
    limits: [
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS',
        maximum: 32,
        reason: 'Bounds the per-pulse sort and footprint grouping.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_RETURNS',
        maximum: 8,
        reason: 'Bounds scratch slots and writes per pulse, also limited by subRayCount.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT',
        maximum: 1048576,
        reason: 'Bounds the packed pulse scan and scratch.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT',
        maximum: 11184810,
        reason: 'Fits 12-byte sample attributes in a 128 MiB binding before any alignment prefix.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 8388608,
        reason: 'Bounds packed outputs and keeps counts and offsets within uint32.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      }
    ]
  },
  GPUPointCloudVoxelCentroids: {
    tier: 'scale',
    limitation:
      'Packed XYZ in a common local Cartesian frame with native linear units. Voxel size is at most 2^127 divided by the next power of two at or above the largest dimension. Float32 rounding and device flushing can affect means. Dense outputs and the packed mean tree are bounded by device storage limits.',
    limits: [
      {
        name: 'GPU_POINT_CLOUD_VOXEL_CENTROIDS_MAXIMUM_POINT_COUNT',
        maximum: 16777216,
        reason: 'Keeps all integer populations and binary-tree weights exact in float32.',
        source:
          'modules/analysis/src/pointcloud-analysis/voxel-centroids/gpu-pointcloud-voxel-centroids.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS',
        maximum: 16777216,
        reason: 'Bounds per-axis voxel coordinates.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS',
        maximum: 4294967294,
        reason: 'Leaves room for the invalid key and terminal segment offset.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudNeighborhoods: {
    limitation:
      'cooperative-wide retains up to 256 slots per query. Indexed wide search requires finite float32 offsets from the local grid origin. Statistical filtering, features and normal-scale consumers retain their 64-slot limits.',
    limits: [
      {
        name: 'capacity',
        maximum: 64,
        reason: 'Serial and cooperative use per-query arrays.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY',
        maximum: 256,
        reason: 'Bounds retained slots per query in cooperative-wide mode.',
        source:
          'modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods.ts'
      },
      {
        name: 'queriesTimesPositionsWithoutGrid',
        maximum: 134217728,
        reason: 'Without a grid every query tests every point.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudNormalOrientation: {
    tier: 'scale',
    limitation:
      'Certifies convergence on the supplied usable graph. The caller supplies any Euclidean backbone. Each component preserves the input sign at its smallest source row. Float32 angular affinities can tie, and packed device storage binding limits apply.',
    limits: [
      {
        name: 'neighbors.capacity',
        maximum: 64,
        reason: 'Bounds the fixed-stride neighbor slots per source point.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS',
        maximum: 30,
        reason: 'Thirty component halvings suffice for the maximum point count.',
        source:
          'modules/analysis/src/pointcloud-analysis/normal-orientation/normal-orientation-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT',
        maximum: 1073741823,
        reason: 'Leaves room for the three lanes per normal in uint32 addressing.',
        source:
          'modules/analysis/src/pointcloud-analysis/normal-orientation/normal-orientation-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT',
        maximum: 2147483647,
        reason: 'Bounds combined slots and edges below reserved words and padded dispatch indices.',
        source:
          'modules/analysis/src/pointcloud-analysis/normal-orientation/normal-orientation-parameters.ts'
      }
    ]
  },
  GPUPointCloudStatisticalFilter: {
    limitation:
      'Partitioned filtering requires disjoint owned query rows and one cutoff and support certificate from the same frame. Float64 pooling and float32 cutoff rounding can change boundary classifications compared with the resident filter.',
    limits: [
      {
        name: 'capacity',
        maximum: 64,
        reason: 'Neighbor lists are held in per-query arrays.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'total validCount',
        maximum: Number.MAX_SAFE_INTEGER,
        reason: 'Bounds the exact integer count across the host merge.',
        source:
          'modules/analysis/src/pointcloud-analysis/statistical-filter/partitioned-threshold.ts'
      }
    ]
  },
  GPUPointCloudVoxelMerge: {
    limitation:
      'All parts must use identical grids and disjoint owned rows. Any supplied parts[].status.complete other than one sets bit 4 on every output voxel, independently of count and representative overflow.'
  },
  GPUPointCloudNormalScale: {
    limitation:
      'Minimum population plane roughness over supplied radii, excluding the query itself. Each scale uses four compute stages plus parameter uploads, with at most 32 scales. Truncated scales are rejected; grid coverage must include intended support.',
    limits: [
      {
        name: 'radii.length',
        maximum: 32,
        reason: 'Three graph kernels per scale.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'capacity',
        maximum: 64,
        reason: 'Per-query neighbor arrays.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'queriesTimesPositionsWithoutGrid',
        maximum: 134217728,
        reason: 'Exhaustive search without a grid.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudChange: {
    limits: [
      {
        name: 'samplingCovariancePoints',
        maximum: 32768,
        reason: 'One thread visits every pair of in-cylinder points, quadratic per core.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'coresTimesPointsWithoutGrid',
        maximum: 134217728,
        reason: 'Without a grid every core scans both clouds.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUAbsolutePoseConsensus: {
    tier: 'scale',
    limitation:
      'Scores every hypothesis slot against every correspondence. Near-degenerate samples can yield empty slots, and large origins or very small positive camera depths can be ill-conditioned in float32.',
    limits: [
      {
        name: 'MAXIMUM_ABSOLUTE_POSE_INVOCATION_COUNT',
        maximum: 4294967295,
        reason: 'Bounds linear indexing across hypothesis slots and correspondence tiles.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus-parameters.ts'
      },
      {
        name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
        maximum: 32768,
        reason: 'Bounds the graph plan for hypothesis batches and refinement attempts.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/absolute-pose-consensus/gpu-absolute-pose-consensus.ts'
      }
    ]
  },
  GPUPointCloudICP: {
    limitation:
      'Trimming requires unweighted point-to-point ICP and the requested overlap. Global initialization samples at most 16 eligible points per cloud and can miss overlap or choose an ambiguous pose. A large common offset can disable PCA unless positions are origin-relative.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 100,
        reason: 'Iterations are unrolled into the command graph.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'sourceTimesTargetWithoutGrid',
        maximum: 134217728,
        reason: 'Without a target grid every source point tests every target point.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'source.length for overlapRatio',
        maximum: 16777216,
        reason: 'Preserves exact float32 history counts for ranked source rows.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-icp.ts'
      }
    ]
  },
  GPUPointCloudSMRF: {
    limits: [
      {
        name: 'windowCells',
        maximum: 64,
        reason: 'Morphology window radius in cells; cost grows with the window.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'cutCells',
        maximum: 32,
        reason: 'Cut radius in cells.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudGround: {
    limits: [
      {
        name: 'radiusCells',
        maximum: 32,
        reason: 'Largest morphology radius in cells.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUFuzzyContiguity: {
    limitation:
      'BVH candidates and stable lexicographic pair ordering; required pair totals and packed word counts remain uint32-bounded. Device storage bindings constrain features, geometry and candidate output below numeric ceilings.',
    tier: 'scale',
    limits: [
      {
        name: 'features',
        maximum: 4294967294,
        reason:
          'Stable two-column pair ordering removes the packed 16-bit key cap; terminal feature offsets and device bindings constrain rows.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-fuzzy-contiguity.ts'
      },
      {
        name: 'vertices',
        maximum: 2147483647,
        reason:
          'Two scalar position words per vertex use uint32 addressing; geometry and bounds must fit device bindings.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-fuzzy-contiguity.ts'
      }
    ]
  },
  GPUInstrumentalVariablesCovariance: {
    limits: [
      {
        name: 'coefficientCount',
        maximum: 15,
        reason:
          'The covariance PSD certificate factors at most 16 coefficients including the implicit intercept.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'instrumentCount',
        maximum: 16,
        reason: 'Centered projection uses a bounded small dense factorization.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'clusterCount',
        maximum: 16777216,
        reason:
          'Dense cluster-key capacity cannot exceed rows; occupied groups alone enter CR1. Device score binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      }
    ]
  },
  GPUSpatialPanelLagMaximumLikelihood: {
    limitation:
      'Auto selects tiled unit effects when entity eigenvalues are supplied. Tiled fits support 1,024 entities and 16,777,216 total rows, subject to device bindings; reference fits retain 32 entities and 32 periods.',
    tier: 'reference',
    limits: [
      {
        name: 'rows (tiled)',
        maximum: 16777216,
        reason: 'Exact float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'entities (tiled)',
        maximum: 1024,
        reason: 'Supplied entity spectrum.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'entities (reference)',
        maximum: 32,
        reason: 'A dense entity by entity determinant is formed per evaluation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'periodCount (reference)',
        maximum: 32,
        reason: 'Panel periods are unrolled into the kernel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      }
    ]
  },
  GPUProbitRegression: {
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression.ts'
      }
    ]
  },
  GPUSpatialRegimeRegression: {
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-regime-regression.ts'
      },
      {
        name: 'regimeCount',
        maximum: 4096,
        reason: 'Regime moments are packed per regime in one bounded layout.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-regime-regression.ts'
      }
    ]
  },
  GPURestrictedRegimeRegression: {
    limitation:
      'Optional robust inference requires robust and output.robust together. For score allocation, rows is response.length, including masked rows. Its whole score binding needs rows * (restrictedCoefficientCount + 1) * 4 bytes <= device.maxStorageBufferBindingSize, in addition to the predictor binding and 16,777,216-row count limit. restrictedCoefficientCount is the sum of 1 for each common column and regimeCount for each varying column, including the intercept; the extra word marks complete cases. White HC0/HC1 uses HC0 by default and HC1 when smallSample is true. White and spatial HAC publish separate covariance and Wald chi-square results; classical output.chow remains the nested-model Chow F. HAC requires square sorted-unique original-row CSR, symmetric finite nonnegative unstandardized kernel weights and unit diagonal including masked rows. Host-knowable malformed declared shapes or metadata can throw at construction. Robust status 1 takes precedence when the restricted fit fails or has no residual degrees of freedom. Invalid kernel contents or incomplete loss evidence yield robust status 2 once the restricted fit and residual degrees are usable, suppressing robust float results; supplied kernel status ports have exactly one word. No masked-neighbor renormalization is applied.',
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression.ts'
      },
      {
        name: 'regimeCount',
        maximum: 8,
        reason: 'Regime blocks are dense and held per invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression.ts'
      }
    ]
  },
  GPUGeneralizedGeographicallyWeightedRegression: {
    tier: 'scale',
    limitation:
      'Planar finite-support kernels index automatically above 65,536 rows unless disabled; bisquare or explicit Gaussian cutoff supports the larger indexed envelope. Dense and AICc selection remain reference work. Unpenalized GLM; separation is a sufficient float32 recession-direction certificate, not an exhaustive LP test. AICc needs a positive small-sample denominator.',
    limits: [
      {
        name: 'response rows (dense)',
        maximum: 65536,
        reason: 'Dense local IRLS scans a bounded training neighborhood per invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'response rows (indexed finite-support)',
        maximum: 16777216,
        reason:
          'Finite-support indexed local fits are device-binding bound, up to 16,777,216 rows; exact unbounded Gaussian retains the legacy indexed ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'bandwidthSelection AICc rows',
        maximum: 4096,
        reason: 'Repeated dense IRLS and AICc selection are bounded reference work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumNeighborCount',
        maximum: 128,
        reason: 'Adaptive distance order statistics occupy a per-invocation list.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'predictorCount',
        maximum: 24,
        reason: 'Per-invocation dense information matrices and solves.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 128,
        reason: 'Bounded local Newton/IRLS steps.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'bandwidthSelection.maximumIterations',
        maximum: 64,
        reason: 'Golden-section rounds expand into gated command nodes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'response rows (indexed unbounded Gaussian)',
        maximum: 1048576,
        reason:
          'Legacy dense Gaussian scan with an explicit index; finite-support routes use the larger ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      }
    ]
  },
  GPUMultiscaleGeographicallyWeightedRegression: {
    limitation:
      'Bandwidth intervals are conditional on the finite AICc candidates evaluated for each component in the last completed sweep. The table holds up to 32 finite-grid or 66 golden-section evaluations per component, within the shared command-node budget.',
    limits: [
      {
        name: 'denseRows (indexGridSize false, untruncated Gaussian or great-circle)',
        maximum: 65536,
        reason:
          'Dense local fits scan all included rows; planar finite-support kernels index automatically from 1024 rows.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      },
      {
        name: 'indexedRows',
        maximum: 1048576,
        reason:
          'Planar finite-support fits visit indexed cells; selection scratch must also fit one storage binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumSearchIterations',
        maximum: 64,
        reason:
          'Per-component golden-section search unrolls command nodes; the shared 32768-node budget also applies.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-selection.ts'
      },
      {
        name: 'inferenceRows',
        maximum: 128,
        reason:
          'Only with full inference: the dense hat-matrix backfit costs rows cubed times predictors times iterations.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      }
    ]
  },
  GPUOPTICS: {
    tier: 'scale',
    limits: [
      {
        name: "rows (neighborIndex 'brute-force')",
        maximum: 4096,
        reason: 'Every visit scans every row in the sequential exhaustive reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      },
      {
        name: "rows (neighborIndex 'grid', the default above 4096)",
        maximum: 1048576,
        reason:
          'Grid DBSCAN is device-binding bound, up to 1,048,576 rows; default sequential frontier batches 256 visits. Explicit parallel ordering has a separate command budget.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      },
      {
        name: 'rows (xi extraction)',
        maximum: 65536,
        reason: 'Separate xi reference cap; extraction batches 64 ranks.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      }
    ]
  },
  GPUGaussianRandomField: {
    tier: 'scale',
    limitation:
      'Planar isotropic fields. FFT clips negative eigenvalues and reports variance mass. Finite modes and indexed local residual conditioning are approximations. Spherical covariance requires FFT. Conditioning sites are rows of the output domain.',
    limits: [
      {
        name: 'FFT field side',
        maximum: 1024,
        reason: 'Doubled power-of-two embedding fits published GPUFFT2D at 2048 per side.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      },
      {
        name: 'modeCount',
        maximum: 4096,
        reason: 'Bounded per-point spectral sum; total mode-point work is capped at 2^30.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      },
      {
        name: 'rowCount',
        maximum: 2 ** 24,
        reason:
          'Packed float32x2 coordinates fit 128 MiB; scratch and candidate bindings are also device-checked.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      }
    ]
  },
  GPULocalKriging: {
    limitation:
      'Aligned GraphVectorView query support, drift, value, status and weight records support chunked queries; complete support groups stay together and shared samples remain packed. One sample grid is reused across query chunks.',
    limits: [
      {
        name: "neighborCount (solver 'private')",
        maximum: 32,
        reason: 'The neighbor list and the dense local system are held per query invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      },
      {
        name: 'GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT',
        maximum: 48,
        reason:
          'One workgroup solves each augmented system with up to 13,024 workgroup bytes and eight effective storage bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      },
      {
        name: 'positions.length (default exhaustive scan)',
        maximum: 4096,
        reason:
          "sampleIndex 'auto' scans every sample up to this count and takes candidates from a GPUNeighborSearch grid above it.",
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      },
      {
        name: "samples * queries (any exhaustive scan, explicit or chosen by sampleIndex 'auto')",
        maximum: 2 ** 32,
        reason:
          "Each query invocation scans every sample; the exhaustive-scan work ceiling. 'auto' takes the grid above it.",
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      }
    ]
  },
  GPUGlobalRBF: {
    tier: 'reference',
    limitation:
      'Fits one polynomial-free float32 system for all usable samples. Iteration-limited fits publish the last iterate. The stopping flags describe the recursive PCG residual. An inverse basis that rounds to zero at a usable center invalidates that query.',
    limits: [
      {
        name: 'GPU_GLOBAL_RBF_MAXIMUM_SAMPLE_COUNT',
        maximum: 1024,
        reason: 'Bounds the dense CSR values and column indices to 4 MiB each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/global-rbf/gpu-global-rbf.ts'
      },
      {
        name: 'GPU_GLOBAL_RBF_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the fixed graph of gated PCG iterations.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/global-rbf/gpu-global-rbf.ts'
      }
    ]
  },
  GPUConditionalGaussianSimulation: {
    tier: 'reference',
    limits: [
      {
        name: 'observationsPlusQueries',
        maximum: 4096,
        reason: 'Dense Cholesky factor of the joint covariance, 64 MiB at the maximum.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-conditional-gaussian-simulation.ts'
      }
    ]
  },
  GPUBrownianBridgeUtilization: {
    tier: 'reference',
    limits: [
      {
        name: 'fix count',
        maximum: 16384,
        reason:
          'Every grid cell loops over all fixes (work is cell count times fix count); no segment index is built.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-brownian-bridge-utilization.ts'
      },
      {
        name: 'subStepCount',
        maximum: 256,
        reason: 'Time steps per segment are a bounded per-thread loop.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-brownian-bridge-utilization.ts'
      }
    ]
  },
  GPUUtilizationVolumeIsopleths: {
    limits: [
      {
        name: 'cellCount',
        maximum: 2147483648,
        reason:
          'Recursive 256-row prefix tree; uint32 sort addressing allows up to 2,147,483,648 cells, further constrained by device bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-utilization-volume-isopleths.ts'
      }
    ]
  },
  GPUTrajectoryRecursions: {
    tier: 'reference',
    limits: [
      {
        name: 'maximumTrackSegments',
        maximum: 65536,
        reason:
          'Each fix and radius loops over the segments of its track (quadratic in track length).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions.ts'
      },
      {
        name: 'radius count',
        maximum: 32,
        reason: 'One output column per radius in the same pass.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions.ts'
      }
    ]
  },
  GPUScalarFieldRidges: {
    limits: [
      {
        name: 'grid axis length',
        maximum: 65535,
        reason:
          'Bounds row-major uint32 addressing; the full grid must also fit a storage binding.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-diagnostics/gpu-scalar-field-ridges.ts'
      }
    ]
  },
  GPUTensorFieldEigen: {
    tier: 'scale',
    limitation:
      'One bounded local Jacobi solve per tensor. Eigenvector directions become sensitive to rounding as eigengaps close. Gradient smoothing uses a clipped square window in grid cells.',
    limits: [
      {
        name: 'GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT',
        maximum: 477218581,
        reason:
          'Keeps nine components per tensor addressable by uint32 with an aligned binding prefix. Device binding limits also apply.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 10,
        reason: 'Bounds the local cyclic Jacobi solve per tensor.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      },
      {
        name: 'gradient.smoothingRadius',
        maximum: 4,
        reason: 'Bounds each gradient smoothing walk to 81 neighboring cells.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      }
    ]
  },
  GPUVectorFieldTopology: {
    tier: 'scale',
    limitation:
      'Instantaneous diagnostics depend on the velocity frame. Singular or numerically ambiguous bilinear roots leave their interpolation cells unresolved.',
    limits: [
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_GRID_AXIS',
        maximum: 65535,
        reason: 'Bounds centre-index addressing and preserves float32 subpixel precision.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CELL_COUNT',
        maximum: 8388608,
        reason: 'Fits 16 bytes of candidate positions per interpolation cell in a core binding.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT',
        maximum: 16777216,
        reason: 'Fits 8 bytes per compact position in a core binding.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE',
        maximum: 0.01,
        reason: 'Constrains the normalized Jacobian guard used to distinguish point classes.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      }
    ]
  },
  GPULagrangianFlowMap: {
    limits: [
      {
        name: 'stepCount',
        maximum: 8192,
        reason: 'Each particle takes all of its steps inside one invocation (a bounded loop).',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-diagnostics/gpu-lagrangian-flow-map.ts'
      }
    ]
  },
  GPUFlowPathlines: {
    tier: 'scale',
    limitation:
      'Integrates forward in a float32 planar frame with strict full-stencil support. A coarse midpoint step can miss exits or no-data gaps between samples. Ribbons describe paired planar edges. Streakline release times must remain distinct after float32 rounding.',
    limits: [
      {
        name: 'GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT',
        maximum: 64,
        reason: 'Bounds cooperative validation of the packed snapshot times.',
        source: 'modules/analysis/src/raster-analysis/flow-pathlines/flow-pathlines-parameters.ts'
      },
      {
        name: 'GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS',
        maximum: 2048,
        reason: 'Bounds the number of accepted midpoint advances in each trace invocation.',
        source: 'modules/analysis/src/raster-analysis/flow-pathlines/flow-pathlines-parameters.ts'
      },
      {
        name: 'GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT',
        maximum: 2048,
        reason: 'Bounds independent streakline releases and their shared timing plan.',
        source: 'modules/analysis/src/raster-analysis/flow-pathlines/flow-pathlines-parameters.ts'
      },
      {
        name: 'GPU_FLOW_PATHLINES_MAXIMUM_STACKED_CELL_COUNT',
        maximum: 16777216,
        reason: 'Fits packed velocity rows of eight bytes in a core 128 MiB storage binding.',
        source: 'modules/analysis/src/raster-analysis/flow-pathlines/flow-pathlines-parameters.ts'
      },
      {
        name: 'GPU_FLOW_PATHLINES_MAXIMUM_VERTEX_COUNT',
        maximum: 8388608,
        reason: 'Fits packed history or diagnostic rows of up to 16 bytes in a core binding.',
        source: 'modules/analysis/src/raster-analysis/flow-pathlines/flow-pathlines-parameters.ts'
      }
    ]
  },
  GPULagrangianVortexBoundaries: {
    tier: 'scale',
    limitation:
      'Uses a planar affine raster and regular forward-time snapshots. A coarse midpoint step can miss changes in sign, and averaged vorticity depends on coverage of the fluid domain. Centre candidates are strict interior maxima of a completed window.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 65535,
        reason: 'Keeps local float32 raster sampling precise on each axis.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT',
        maximum: 256,
        reason: 'Bounds the number of per-snapshot preprocessing and reduction nodes.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_STACKED_CELL_COUNT',
        maximum: 8388608,
        reason: 'Fits velocity and vorticity at 16 bytes per stacked cell in one core binding.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS',
        maximum: 8192,
        reason: 'Bounds midpoint advances in each seed invocation.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'output.centres.ids.length',
        maximum: 4194304,
        reason: 'At most one candidate per grid cell. Two or more slices share the stack limit.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/gpu-lagrangian-vortex-boundaries.ts'
      }
    ]
  },
  GPUVariationalHyperbolicLCS: {
    tier: 'scale',
    limitation:
      'Uses a planar affine and sampled finite differences. Short, bounded traces can stop at invalid stencils, unresolved axes or float32 stalls. Extreme stretch ratios can lose the smaller eigenvalue if the device flushes subnormals. Curve-wide ranking and deduplication remain outside the operation.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 65535,
        reason: 'Bounds float32 pixel coordinates and stencil offsets.',
        source: 'modules/analysis/src/raster-analysis/variational-lcs/variational-lcs-parameters.ts'
      },
      {
        name: 'grid cell count',
        maximum: 4194304,
        reason: 'Bounds the packed derivative scratch. Device binding limits also apply.',
        source: 'modules/analysis/src/raster-analysis/variational-lcs/variational-lcs-parameters.ts'
      },
      {
        name: 'seeds.length and output.lines.sourceFeatureRows.length',
        maximum: 1048576,
        reason: 'Bounds seed scans and retained line records.',
        source: 'modules/analysis/src/raster-analysis/variational-lcs/variational-lcs-parameters.ts'
      },
      {
        name: 'GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS',
        maximum: 256,
        reason: 'Bounds RK2 advances per seed and direction.',
        source: 'modules/analysis/src/raster-analysis/variational-lcs/variational-lcs-parameters.ts'
      },
      {
        name: 'trace scratch word count',
        maximum: 16777216,
        reason: 'Fits both branches in one 64 MiB scratch binding.',
        source: 'modules/analysis/src/raster-analysis/variational-lcs/variational-lcs-parameters.ts'
      },
      {
        name: 'output.lines.positions.length',
        maximum: 8388608,
        reason: 'Caps compact float32x2 output vertices.',
        source:
          'modules/analysis/src/raster-analysis/variational-lcs/gpu-variational-hyperbolic-lcs.ts'
      }
    ]
  },
  GPUFiniteSizeLyapunovExponent: {
    tier: 'reference',
    limitation:
      'Uses forward midpoint trajectories in a local float32 planar frame. A full bilinear footprint must be usable in every bound snapshot. Unresolved event order or exhausted search work returns a numerical failure code.',
    limits: [
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS',
        maximum: 65535,
        reason: 'Bounds each axis of the packed velocity grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      },
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS',
        maximum: 16777216,
        reason: 'Fits each packed float32x2 seed or velocity view in a core 128 MiB binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      },
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS',
        maximum: 2048,
        reason: 'Bounds the number of nominal time steps per seed.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      }
    ]
  },
  GPUResidenceTime: {
    tier: 'scale',
    limitation:
      'Requires a valid full bilinear stencil in each contributing velocity slice. Boundary timings use a cubic approximation to the RK4 path. Field exit ends observation, and an unresolved crossing or exhausted traversal budget preserves only the measured prefix.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 2048,
        reason: 'Bounds RK4 advances per particle, including advances split at slice times.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION',
        maximum: 128,
        reason: 'Bounds positive-duration cell visits per RK4 advance.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS',
        maximum: 65535,
        reason: 'Bounds each axis of the row-major grid.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps four-word scratch indexing within uint32. Binding limits also apply.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      }
    ]
  },
  GPUParticleFootprint: {
    tier: 'scale',
    limitation:
      'Reverses deterministic planar advection with midpoint steps. Dwell follows the supported prefix of each straight step chord in 1/65536-step quanta. An invalid velocity stencil or unresolved crossing ends that trajectory.',
    limits: [
      {
        name: 'maximumSteps',
        maximum: 8192,
        reason: 'Bounds the midpoint steps attempted by each particle.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      },
      {
        name: 'GPU_PARTICLE_FOOTPRINT_MAXIMUM_CELLS_PER_STEP',
        maximum: 256,
        reason: 'Bounds positive-length raster cell intervals visited along each chord.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      },
      {
        name: 'GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS',
        maximum: 1048576,
        reason: 'Bounds each axis and keeps clamped displacements exact at integer offsets.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      },
      {
        name: 'GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES',
        maximum: 64,
        reason: 'Bounds the time axis and the number of field preparation nodes.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      },
      {
        name: 'GPU_PARTICLE_FOOTPRINT_MAXIMUM_VELOCITY_ROWS',
        maximum: 16777216,
        reason: 'Fits all packed float32x2 velocity rows within one core storage binding.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      },
      {
        name: 'grid cell count for dwell accumulators',
        maximum: 11184810,
        reason: 'Fits three uint32 accumulator words per cell within the core storage binding.',
        source: 'modules/analysis/src/raster-analysis/particle-footprint/gpu-particle-footprint.ts'
      },
      {
        name: 'grid cell count with output.firstArrivalTime',
        maximum: 8388608,
        reason: 'Fits four uint32 accumulator words per cell within the core storage binding.',
        source: 'modules/analysis/src/raster-analysis/particle-footprint/gpu-particle-footprint.ts'
      },
      {
        name: 'release particle count',
        maximum: 33554432,
        reason: 'Fits one uint32 seed index per requested release within the core storage binding.',
        source: 'modules/analysis/src/raster-analysis/particle-footprint/gpu-particle-footprint.ts'
      },
      {
        name: 'GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS',
        maximum: 4294967295,
        reason: 'Keeps the worst-case supported visit total within uint32.',
        source:
          'modules/analysis/src/raster-analysis/particle-footprint/particle-footprint-parameters.ts'
      }
    ]
  },
  GPURadiationFlowModel: {
    tier: 'reference',
    limits: [
      {
        name: 'zoneCount',
        maximum: 1024,
        reason:
          'Each origin-destination pair looks up all nearer zones (cubic work). GPUScalableRadiationFlowModel uses tiled distance ranks and supports up to 4096 zones.',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/gpu-radiation-flow-model.ts'
      }
    ]
  },
  GPUScalableRadiationFlowModel: {
    tier: 'scale',
    limitation:
      'Writes a dense origin-major float32 matrix. Float32 distance keys can tie; planar distances can round to zero or infinity. Earlier arithmetic can round an exact flow just above half the smallest positive float32 to zero.',
    limits: [
      {
        name: 'zoneCount',
        maximum: 4096,
        reason:
          'Bounds the dense output to 64 MiB and tile scratch below 16 MiB. Publication requires seven storage bindings in one shader stage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/radiation-flow-model/gpu-scalable-radiation-flow-model.ts'
      }
    ]
  },
  GPUKernelFlowSmoothing: {
    tier: 'reference',
    limits: [
      {
        name: 'zoneCount',
        maximum: 1024,
        reason:
          'Neighbourhood radii and both smoothing passes sum over all zones for each flow (cubic in zone count).',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing.ts'
      }
    ]
  },
  GPURankMarkov: {
    limitation:
      'Average ties require full-rank mode and use twice the rank as a state ID. Interior interpolation requires finite endpoints. GPU rank ordering is portable for zero and normal float32 values. Dense transition outputs must fit device bindings.',
    tier: 'scale',
    limits: [
      {
        name: 'rowCount',
        maximum: 65535,
        reason: 'Sorted ordinal rank route within the dense transition-state layout.',
        source: 'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts'
      },
      {
        name: 'rowCount with average ties',
        maximum: 32768,
        reason: 'Sorted average rank route uses 2 * rowCount - 1 transition states.',
        source: 'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts'
      },
      {
        name: 'rowCount with pairwise ranking',
        maximum: 64,
        reason: 'The pairwise ranking route bounds the input population.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/rank-markov-routes.ts'
      },
      {
        name: 'transition states with diagnostics',
        maximum: 64,
        reason: 'The GPU diagnostic solver bounds the state count, including unused ranks.',
        source: 'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts'
      }
    ]
  },
  GPUJacquezTest: {
    limits: [
      {
        name: 'neighborCount',
        maximum: 256,
        reason:
          'The k temporal nearest neighbors of an event are held in per-invocation registers.',
        source: 'modules/analysis/src/gpu-spatial-analysis/space-time-tests/gpu-jacquez-test.ts'
      }
    ]
  },
  GPUSpaceTimeKFunction: {
    limits: [
      {
        name: 'positions length',
        maximum: 8388608,
        reason: 'The row table holds four float32 per row in one 128 MiB storage binding.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/space-time-k-function-nodes.ts'
      },
      {
        name: 'distanceClassCount',
        maximum: 64,
        reason:
          'Distance classes share the 2048 two-word accumulators of the workgroup pair histogram with the time classes.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-space-time-k-function.ts'
      }
    ]
  },
  GPUSpaceTimeDiggleTest: {
    limits: [
      {
        name: 'permutationCount',
        maximum: 999,
        reason:
          'The statistics kernels loop over the permutations inside one invocation per class.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-space-time-diggle-test.ts'
      }
    ]
  },
  GPUSpaceTimeCrossCorrelation: {
    limitation:
      'periodCount is at most 2,147,483,647; cube and correlation address products must fit uint32.',
    limits: [
      {
        name: 'periodCount',
        maximum: 2147483647,
        reason: 'Signed lag and uint32 flattened address arithmetic.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation.ts'
      },
      {
        name: 'lags',
        maximum: 64,
        reason: 'Every lag keeps its own correlation sums in the invocation of a cell.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation.ts'
      }
    ]
  },
  GPUMobilityIndicators: {
    limits: [
      {
        name: 'maximumEntropySequenceRows',
        maximum: 16384,
        reason:
          'The real-entropy estimator is cubic in the usable location keys of a track in the worst case.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/gpu-mobility-indicators.ts'
      }
    ]
  },
  GPUTrajectoryLocations: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Component labels are hooked in a bounded number of gated rounds.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/gpu-trajectory-locations.ts'
      }
    ]
  },
  GPUNestedInterpolationValidation: {
    limitation:
      'Default mode tiled supports 4,096 rows; mode reference retains 256 rows and 32 neighbors. Both retain fold, candidate and device limits.',
    tier: 'scale',
    limits: [
      {
        name: 'rows (reference)',
        maximum: 256,
        reason: 'Reference fold traversal.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'rows',
        maximum: 4096,
        reason: 'Tiled folds and metrics.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'foldCount',
        maximum: 16,
        reason: 'Outer folds are unrolled into separate command nodes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'innerFoldCount',
        maximum: 8,
        reason: 'Inner folds are unrolled per candidate inside each outer fold.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'candidates',
        maximum: 16,
        reason: 'The hyperparameter ladder is searched exhaustively.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'neighborCount',
        maximum: 32,
        reason: 'Each local system is a bounded dense solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      }
    ]
  },
  addResistanceConnectivityRecipe: {
    tier: 'reference',
    limits: [
      {
        name: 'vertexCount',
        maximum: 256,
        reason: 'One solver thread keeps five private arrays of one value per vertex.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity.ts'
      },
      {
        name: 'edges.length',
        maximum: 65536,
        reason: 'The single solver thread sweeps every edge in every conjugate gradient iteration.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity.ts'
      }
    ]
  },
  addSparseResistanceConnectivityRecipe: {
    limits: [
      {
        name: 'vertexCount',
        maximum: 1048576,
        reason: 'The vertex-wide reduction trees and label arrays stay within one binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      },
      {
        name: 'edges.length',
        maximum: 2097152,
        reason: 'Twice as many half-edge entries stay within one 128 MiB binding of uint32 pairs.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Conjugate gradient iterations are unrolled, five command nodes each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      }
    ]
  },
  addRasterResistanceConnectivityRecipe: {
    limits: [
      {
        name: 'grid cells (width * height)',
        maximum: 1048576,
        reason: 'Every cell is a vertex of the sparse resistance solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      },
      {
        name: 'edge slots (grid cells * 2 for neighborhood 4, * 4 for neighborhood 8)',
        maximum: 2097152,
        reason: 'Every edge slot is an edge row of the sparse resistance solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Conjugate gradient iterations are unrolled, five command nodes each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      }
    ]
  },
  GPUParameterBuffer: {
    role: 'helper'
  },
  GPURasterContrastEqualization: {
    tier: 'scale',
    limitation:
      'Cell and histogram populations are uint32, subject to device bindings/backing allocations and combined matching/reflected population. Quantized distributions and explicit input/reference domains remain; CLAHE omits the global output rescale.',
    limits: [
      {
        name: 'grid cell count (including reflected tile padding)',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'histogramLength',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'binCount',
        maximum: 256,
        reason: 'Bounded serial redistribution per tile.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'tileWidth/tileHeight',
        maximum: 256,
        reason: 'At most 65,536 virtual pixels per tile.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      }
    ]
  },
  GPUFlowCartogram: {
    tier: 'scale',
    limitation:
      'Uses non-overlapping planar coverage and a padded, axis-aligned raster. Area accuracy depends on raster support and boundary sampling. The published polyline is checked for proper crossings. A budget exit can publish partial geometry.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 1024,
        reason: 'Even reflection doubles each axis of the FFT grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/flow-cartogram-parameters.ts'
      },
      {
        name: 'positions.length',
        maximum: 1048576,
        reason: 'Bounds input positions and combined vertex and cell-center scratch storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'edgeSubdivisionCount',
        maximum: 4,
        reason:
          'Each input edge supplies 1, 2 or 4 samples, including its start. This bounds moved geometry and BVH storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'crossingCapacity',
        maximum: 1048576,
        reason: 'Bounds scanline crossing and radix-sort scratch storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 512,
        reason: 'Bounds adaptive time-step attempts and the graph plan per flow.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'maximumCorrections',
        maximum: 5,
        reason: 'Bounds serial polygon rerasterizations and their additional flow plans.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      }
    ]
  },
  GPUTransportMorph: {
    tier: 'scale',
    limitation:
      'Quantile coupling requires ascending x, zero y, and a shared mass lattice whose cumulative totals fit uint64. Subnormal masses and intervals are excluded. Dense and common-grid plans enumerate capped Cartesian pairs. Sinkhorn regularization and raster deposition are approximate. Atom truncation and failed mass or upstream checks clear completeness.',
    limits: [
      {
        name: 'GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT',
        maximum: 65536,
        reason: 'Bounds each point marginal and the quantile scan and sort.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/transport-morph/transport-morph-parameters.ts'
      },
      {
        name: 'GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds Cartesian plan scratch and raster deposition work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/transport-morph/transport-morph-parameters.ts'
      },
      {
        name: 'GPU_TRANSPORT_MORPH_MAXIMUM_ABSOLUTE_COORDINATE',
        maximum: 1e18,
        reason: 'Leaves float32 headroom for interpolation and affine arithmetic.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/transport-morph/transport-morph-parameters.ts'
      },
      {
        name: 'GPU_TRANSPORT_MORPH_MAXIMUM_MASS',
        maximum: 1e12,
        reason: 'Keeps float32 sums of the bounded point plan finite.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/transport-morph/transport-morph-parameters.ts'
      },
      {
        name: 'COMMAND_NODE_ALLOWANCE',
        maximum: 512,
        reason: 'Covers quantile scans, bounded radix sorts, reductions and compaction.',
        source: 'modules/analysis/src/gpu-spatial-analysis/transport-morph/gpu-transport-morph.ts'
      }
    ]
  },
  GPUCartogramQualityReport: {
    tier: 'scale',
    limitation:
      'Uses corresponding planar regions. Shape scores sample cell centers, and crowded midpoint-grid cells can approach quadratic crossing work. The crossing pass excludes tangencies, collinear shared borders and containment.',
    limits: [
      {
        name: 'regions',
        maximum: 256,
        reason: 'Bounds regional reductions and raster planes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'vertices per geometry',
        maximum: 8192,
        reason: 'Bounds crossing bitset storage and keeps the pair count in uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'vertices per region',
        maximum: 1024,
        reason: 'Bounds moment and point-in-polygon walks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'shapeGridSize',
        maximum: 128,
        reason: 'Bounds cell-center sampling and packs two occupancy counts into one uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'shapeGridSize squared times total input vertices',
        maximum: 16777216,
        reason: 'Bounds point-in-polygon edge work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'topologyGridSize',
        maximum: 128,
        reason: 'Bounds cell offsets and uniform grid index scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'maximumCrossingPairs',
        maximum: 65536,
        reason: 'Bounds the retained crossing list while preserving the certified count.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'maximumShapeShiftCells',
        maximum: 32,
        reason:
          'Bounds each axis of the optional integer shift search. The grid side minus one can impose a lower limit.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'regionCount times shapeGridSize squared times shift window area',
        maximum: 16777216,
        reason: 'Bounds shifted-overlap work and scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'deformationGradients.length',
        maximum: 65536,
        reason: 'Bounds Tissot sample and reduction scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      }
    ]
  },
  GPUDorlingCartogram: {
    limitation:
      'Default neighborGrid auto selects the indexed route from 32,768 rows; device-binding bound, up to 1,073,741,822 rows. The largest plane is 16 times (rows + 1) bytes (8,388,607 rows at 128 MiB). Explicit neighborGrid false retains all-pairs. Heuristic relaxation does not guarantee overlap removal.',
    limits: [
      {
        name: 'rows (indexed)',
        maximum: 1073741822,
        reason: 'uint32 four-word addressing, further constrained by device storage bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      },
      {
        name: 'rows (all-pairs)',
        maximum: 65536,
        reason: 'Explicit exhaustive reference route.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounded unrolled relaxation schedule.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      }
    ]
  },
  GPUIslandAttachment: {
    limitation:
      'Automatic scan/grid crossover is 4,096 rows; forced scan supports at most 65,535 rows. Grid requires rows * 16 <= 4,294,967,295 candidate slots and an admissible command schedule and device bindings. The arithmetic ceiling of 268,435,455 rows already fails scheduling; it is not an admitted grid maximum. Offer grid only when its plan fits.',
    limits: [
      {
        name: 'candidate slots (grid rows * 16)',
        maximum: 4294967295,
        reason:
          'Necessary uint32 candidate-addressing bound; command scheduling and device bindings must also fit.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts'
      },
      {
        name: 'positions.length (scan)',
        maximum: 65535,
        reason: 'Explicit exhaustive scan reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts'
      }
    ]
  },
  GPUFlowAggregation: {
    limitation:
      'Stable two-column pair ordering above 65,535 zones; device bindings constrain zones and pair capacity. Chunked GraphVectorView origins, destinations and aligned weights are supported; shared zone geometry remains resident.',
    limits: [
      {
        name: 'zoneCount',
        maximum: 4294967294,
        reason:
          'uint32 zone IDs reserve the invalid sentinel; terminal offsets and device bindings apply.',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/flow-aggregation-pairs.ts'
      }
    ]
  },
  GPUNetworkCoarsening: {
    limitation:
      'Dense group outputs and scratch are device-binding bound; lexicographic superedge sorting removes the former packed group-key ceiling.',
    limits: [
      {
        name: 'groupCapacity',
        maximum: 429496729,
        reason:
          'Ten scratch words per group use uint32 addressing; device bindings impose lower limits.',
        source: 'modules/analysis/src/gpu-network/network-coarsening/gpu-network-coarsening.ts'
      }
    ]
  },
  GPUNetworkTraversalAdapter: {
    tier: 'scale',
    limitation:
      'Accepts complete packed CSR without producer status. Dense conversion retains every matrix slot, requires quadratic storage and work, and is subject to device binding limits.',
    limits: [
      {
        name: 'nodeCount',
        maximum: 65535,
        reason: 'The dense terminal CSR offset is the square of nodeCount and must fit in uint32.',
        source:
          'modules/analysis/src/gpu-network/graph-traversal-adapter/gpu-network-traversal-adapter.ts'
      }
    ]
  },
  GPUGraphSignalFilter: {
    tier: 'scale',
    limitation:
      'Requires sorted symmetric weighted CSR. Float32 degree sums can lose weak contributions and approximation error depends on the scale, transfer function and polynomial degree. Forward responses use caller-selected scales.',
    limits: [
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT',
        maximum: 1048576,
        reason: 'Bounds per-vertex and band-major storage before device binding checks.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      },
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT',
        maximum: 8388608,
        reason: 'Bounds the packed CSR slot views before device binding checks.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      },
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH',
        maximum: 256,
        reason: 'Bounds per-vertex validation and reciprocal-neighbor lookup.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      },
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT',
        maximum: 8,
        reason: 'Bounds the filter bank and band-major outputs.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      },
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE',
        maximum: 128,
        reason:
          'Bounds the shared recurrence and keeps the coefficient quadrature wider than the polynomial.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      },
      {
        name: 'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the number of optional power evaluations.',
        source:
          'modules/analysis/src/gpu-network/graph-signal-filter/graph-signal-filter-parameters.ts'
      }
    ]
  },
  GPUGraphCoarsening: {
    tier: 'scale',
    limitation:
      'Only reciprocal arcs can form a pair. A level with remaining pairs after the matching budget is withheld. Every level reserves the original node and edge capacities in distinct output buffers, subject to device limits. Fixed-point sums may round away small addends. Crossing cost extrema and reachability are retained independently of those sums.',
    limits: [
      {
        name: 'topology.offsets.length - 1',
        maximum: 1048576,
        reason: 'Bounds original node rows and per-level quotient scratch.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/gpu-graph-coarsening.ts'
      },
      {
        name: 'topology.neighbors.length',
        maximum: 1048576,
        reason: 'Bounds original edge slots and the quotient sort.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/gpu-graph-coarsening.ts'
      },
      {
        name: 'CSR slots per attempted source row',
        maximum: 256,
        reason: 'Bounds the row walks for reciprocal matching and quotient construction.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/graph-coarsening-nodes.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 32,
        reason: 'Bounds the statically declared contraction levels.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/gpu-graph-coarsening.ts'
      },
      {
        name: 'maximumMatchingIterations',
        maximum: 32,
        reason: 'Bounds the statically declared proposal rounds within each level.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/gpu-graph-coarsening.ts'
      },
      {
        name: 'positive input edge and node weights',
        maximum: 7.922816251426434e28,
        reason:
          'Leaves float32 headroom for sums and outward rounding. Positive weights start at 2^-126.',
        source: 'modules/analysis/src/gpu-network/graph-coarsening/graph-coarsening-nodes.ts'
      }
    ]
  },
  GPUGeographicallyWeightedRegression: {
    limitation:
      'Indexed finite-support fits are device-binding bound up to 16,777,216 rows. Gaussian defaults remain exact through 1,048,576 rows; above that count auto uses cutoff 8 and publishes approximation. Explicit gaussianMode exact retains the dense indexed cap; planar compact support indexes automatically.',
    limits: [
      {
        name: 'indexedRows',
        maximum: 16777216,
        reason: 'Indexed row IDs, selection scratch and complete bindings must fit the device.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseIndexedRows',
        maximum: 1048576,
        reason:
          'Exact untruncated Gaussian and unindexed nonstationarity fits retain the historical dense envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseRows',
        maximum: 65536,
        reason: 'GWR without a grid retains the exhaustive reference ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      }
    ]
  },
  GPUGeographicallyWeightedRegressionNonstationarityTest: {
    limitation:
      'Indexed finite-support fits are device-binding bound up to 16,777,216 rows. Gaussian defaults remain exact through 1,048,576 rows; above that count auto uses cutoff 8 and publishes approximation. Explicit gaussianMode exact retains the dense indexed cap; planar compact support indexes automatically.',
    limits: [
      {
        name: 'indexedRows',
        maximum: 16777216,
        reason: 'Indexed row IDs, selection scratch and complete bindings must fit the device.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseIndexedRows',
        maximum: 1048576,
        reason:
          'Exact untruncated Gaussian and unindexed nonstationarity fits retain the historical dense envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      }
    ]
  },
  GPUInverseDistanceWeighting: {
    limitation:
      'Capacities through 64 use private top-k; larger maximumNeighborCount uses storage-backed selection in device-sized output-cell batches. Zero (default) selects radius-only interpolation. All sample, cell and scratch bindings must fit the device.',
    limits: [
      {
        name: 'maximumNeighborCount',
        maximum: 16777216,
        reason: 'Exact float32 k parameter; storage-backed top-k removes the private 64-slot cap.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-inverse-distance-weighting.ts'
      }
    ]
  },
  GPUNearestFeatureJoin: {
    limitation:
      'Private top-k through 64 slots, storage-backed top-k above 64; total slots remain uint32-bounded and device storage bindings impose lower limits. Nearest-feature point queries and aligned outputs accept chunked GraphVectorView input; neighbors mode retains its own packed geometry and slot layout. Optional neighborRows are original feature rows before sourceIds remapping; they require disjoint neighborIds output. Wire neighborRows into GPUPairGather.neighbors.rows; neighborIds may contain caller identities.',
    limits: [
      {
        name: 'neighborCount/neighborCapacity',
        maximum: 2147483646,
        reason:
          'Signed-compatible storage-backed top-k slots; rows times slots and device bindings also constrain capacity.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-join/nearest-types.ts'
      }
    ]
  },
  GPUNearestFeatureWeights: {
    limitation:
      'Private top-k through 64 slots, storage-backed top-k above 64; total slots remain uint32-bounded and device storage bindings impose lower limits. Input neighborRows are feature row indices, never application-valued neighborIds.',
    limits: [
      {
        name: 'slotCapacity',
        maximum: 2147483646,
        reason:
          'Signed-compatible storage-backed top-k slots; rows times slots and device bindings also constrain capacity.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-join/nearest-types.ts'
      }
    ]
  },
  GPUPairGather: {
    limitation:
      'Dense neighbor input is neighbors.rows (original feature row indices), not neighbors.ids or application IDs. candidateOverflow reports inherited candidate-stage loss separately from final-capacity overflow. status.count is clamped to output capacity; optional status.matchedCount counts matched input rows. Supplied candidate loss requires an output candidateOverflow destination.'
  },
  GPURasterFractionalCategoricalStatistics: {
    limitation:
      'Default tiled sort merges category support before normalization; each tuple tile holds at most 1,048,576 rows. Exact mode retains the original full-sort reduction and caps. Dictionary mode requires zoneCount strictly increasing uint32 IDs, reserves 0xffffffff, and publishes invalidCount for malformed entries or unmapped live tuples. Device bindings and command budgets constrain both routes.',
    limits: [
      {
        name: 'tuples (tiled)',
        maximum: 4294967294,
        reason: 'uint32 tuple indices reserve a saturated count sentinel.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'zoneCount * (categoryCapacity + 1) (tiled)',
        maximum: 4294967294,
        reason:
          'zoneCount * (categoryCapacity + 1) includes the missing-category slot; uint32 group keys reserve the inactive sentinel. Dense outputs must also fit device bindings and the independent schedule budget.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'tuples (exact)',
        maximum: 1048576,
        reason: 'Explicit full-sort reference.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'zoneCount * (categoryCapacity + 1) (exact)',
        maximum: 65535,
        reason:
          'zoneCount * (categoryCapacity + 1) includes the missing-category slot in the explicit dense group reference; independent binding and schedule limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'categoryCapacity',
        maximum: 65534,
        reason: 'Dense category scratch and per-zone winner scan.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      }
    ]
  },
  addBuildingTessellationRecipe: {
    tier: 'reference',
    limitation:
      'Local mode uses an adaptive candidate index and publishes fixed-stride convex polygon pieces of variable vertex count for bounded simple nonconvex or holed enclosures (at most 32 rings). Reference mode retains dissolved rings, 64 buildings and 128 samples. Device bindings and certification/overflow status still apply. Local mode publishes result.status.{count,requiredCount,overflow,candidateOverflow,invalidCount}. The default reference layout publishes result.outputs[i].status.{count,overflow,candidateOverflow,requiredRingCount} per building overlay. A caller-owned overlay may omit requiredRingCount and supply ringCount, uncertainCount and nodedSegmentRequiredCount. result.outputs[i].boundary.status.requiredCount is the selected boundary-edge requirement, not a geometry ring or feature requirement. Reference also publishes packed result.status.sampling and per-building result.status.complete.',
    limits: [
      {
        name: 'buildingCount (local)',
        maximum: 1000000,
        reason:
          'Indexed local cell representation; sample, candidate, vertex and device binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation-local.ts'
      },
      {
        name: 'buildingCount (reference)',
        maximum: 64,
        reason: 'Explicit global reference tessellation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation.ts'
      },
      {
        name: 'sampleCapacity (reference)',
        maximum: 128,
        reason: 'Reference private clipping support.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation.ts'
      }
    ]
  },
  '@luma-contributors/analysis/gpu-network:addVisibilityGraphRecipe': {
    tier: 'reference',
    limitation:
      'CSR metrics use budgeted exact all-source calculations or deterministic sampled estimates. When pivotCount and pivotNodes are omitted, auto searches smaller feasible whole batches when all-source work fails lane divisibility, allocation or binding bytes, or the total recipe command budget of 32,768. Explicit pivotCount or pivotNodes is preserved and rejects infeasible work; explicit exact rejects when all-source work cannot fit. Use addVisibilityGraphRecipe.executionPlanner for the network-qualified recipe; the spatial recipe supplies adjacency only. Sampled maximum depth is a lower bound.'
  },
  '@luma-contributors/analysis/gpu-spatial-analysis:addVisibilityGraphRecipe': {
    tier: 'reference',
    limitation:
      'CSR mode provides visibility adjacency and degree only. Dense reference mode provides all-pairs metrics through 256 viewpoints. Network metrics for CSR are supplied by the separate gpu-network recipe.'
  },
  GPUFittingCoordinateEncoder: {
    limitation:
      'Aligned GraphVectorView coordinate, mask and encoded feature records support chunked rows; encoder parameters and frequencies remain shared.'
  },
  GPUCalendarBuckets: {
    limitation:
      'Aligned GraphVectorView timestamps, offsets, masks and calendar outputs support chunked rows; time-zone tables and parameters remain shared. Local day magnitude is at most 1,000,000,000; UTC offsets are within +/-1440 minutes or +/-86400 table seconds. Int64 offset addition must not overflow; invalid rows publish sentinels.'
  },
  GPUStreamingWindowAggregation: {
    tier: 'scale',
    limitation:
      'Uses packed Int64 times and signed 32-bit observations in dense groups. Both window edges must advance or hold steady between commits unless reset. Future rows or insufficient resident capacity refuse the entire update. Requires eight storage bindings per shader stage and every packed view must fit the device binding limit.',
    limits: [
      {
        name: 'groupCount',
        maximum: 65536,
        reason: 'Bounds the group dispatch and packed group-major addressing.',
        source:
          'modules/analysis/src/dataframe-analysis/streaming-window/gpu-streaming-window-aggregation.ts'
      },
      {
        name: 'batchRowCapacity',
        maximum: 256,
        reason: 'Bounds the per-group batch walk.',
        source:
          'modules/analysis/src/dataframe-analysis/streaming-window/gpu-streaming-window-aggregation.ts'
      },
      {
        name: 'residentRowCapacity',
        maximum: 256,
        reason: 'Bounds the per-group expiration and extrema rebuild.',
        source:
          'modules/analysis/src/dataframe-analysis/streaming-window/gpu-streaming-window-aggregation.ts'
      }
    ]
  },
  GPUTimeWordsRelative: {
    limitation:
      'Aligned GraphVectorView timestamp and output rows support chunked input with a shared epoch and temporal context.'
  },
  GPUPeriodIndex: {
    limitation:
      'Aligned GraphVectorView timestamp or calendar columns, masks and period outputs support chunked rows; invalid counts merge across chunks.'
  },
  GPUCellPeriodKeys: {
    limitation:
      'Aligned GraphVectorView cell, period, mask and output key rows support chunked input.'
  },
  GPUClassAssignment: {
    limitation:
      'Aligned GraphVectorView observation, mask and output rows support chunked input; break tables remain shared.'
  },
  GPUAffineTransform: {
    limitation:
      'GraphVectorView vertices and aligned output support chunked input only without computed origins (origins: []); centroid and center origins retain the packed route.'
  },
  GPUDatumGridTransform: {
    limitation:
      'Aligned GraphVectorView positions, low words and output rows support chunked input. Base and velocity planes share packed samples and masks. Constant rates use the signed elapsed decimal years, with float32 elapsed time and corrections. Callers select each paged working set. A miss in the first covering tile writes NaN positions and status 16. Decoded CPU and uploaded GPU pages each obey maximumResidentBytes. Each upload and working set binding obeys device limits. Multiple resident pages add one packing dispatch per page and 16 bytes of transient storage per base or velocity sample. One resident page is used in place.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 1024,
        reason: 'Bounds the inverse horizontal iteration.',
        source:
          'modules/analysis/src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform.ts'
      },
      {
        name: 'grids.length',
        maximum: 512,
        reason: 'Bounds tile-cache descriptors scanned in priority order for coverage.',
        source:
          'modules/analysis/src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-tile-cache.ts'
      },
      {
        name: 'maximumResidentTiles',
        maximum: 512,
        reason: 'Bounds pinned and cached pages, and the packing dispatch count per working set.',
        source:
          'modules/analysis/src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-tile-cache.ts'
      }
    ]
  },
  GPUGeoParquetTable: {
    tier: 'scale',
    limitation:
      'Accepts preframed GPU-decodable pages for one row group and one materialized XY geometry column. WKB accepts one geometry family per column. Native XY requires canonical LIST nesting with required children and matching X and Y page boundaries and uses PLAIN or BYTE_STREAM_SPLIT, as do flat INT32 and FLOAT scalar destinations.',
    limits: [
      {
        name: 'MAXIMUM_PAGES_AND_COLUMNS',
        maximum: 32,
        reason: 'Bounds planned page and projected physical leaf counts independently.',
        source: 'modules/analysis/src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table.ts'
      },
      {
        name: 'MAXIMUM_ROWS_OR_SLOTS',
        maximum: 1048576,
        reason: 'Bounds source rows and native geometry slots.',
        source: 'modules/analysis/src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table.ts'
      },
      {
        name: 'MAXIMUM_BATCH_BYTES',
        maximum: 67108864,
        reason:
          'Bounds the aligned page upload and aggregate planned decoded value bytes independently.',
        source: 'modules/analysis/src/geospatial-analysis/geoparquet-table/gpu-geoparquet-table.ts'
      },
      {
        name: 'GEOPARQUET_MAXIMUM_WKB_BYTES_PER_ROW',
        maximum: 8192,
        reason: 'Bounds the serial WKB geometry walk for each source row.',
        source: 'modules/analysis/src/geospatial-analysis/geoparquet-table/geoparquet-wkb-wgsl.ts'
      }
    ]
  },
  GPUPointBuffer: {
    limitation:
      'GraphVectorView points and output offsets support chunked input; each fixed-size ring record stays whole.'
  },
  CPUA5PointToCellOperation: {
    tier: 'reference',
    limitation:
      'Uses the A5 0.8 binary64 lookup on the CPU. The mixed executor materializes GPU-resident inputs, and the graph position port accepts packed float32x2.',
    limits: [
      {
        name: 'rowCount',
        maximum: 1048576,
        reason: 'Bounds host lookup work and the packed key result.',
        source:
          'modules/analysis/src/geospatial-analysis/a5-cells/cpu-a5-point-to-cell-operation.ts'
      }
    ]
  },
  GPUA5CellAggregation: {
    tier: 'scale',
    limitation:
      'Accepts one packed chunk per port at resolutions 0–29 of A5 0.8. Capacity keeps the smallest unsigned keys. Fixed-order float32 sums can overflow.',
    limits: [
      {
        name: 'cells.length and cellCapacity',
        maximum: 1048576,
        reason: 'Bounds each packed key plane at 8 MiB and limits the sort and scan hierarchy.',
        source: 'modules/analysis/src/geospatial-analysis/a5-cells/gpu-a5-cell-aggregation.ts'
      }
    ]
  },
  GPUAdaptiveS2PredicateFilter: {
    tier: 'scale',
    limitation:
      'Certifies relations on the supplied binary32 directions. The mixed CPU resolver returns zero for exact coplanarity. Symbolic S2 Sign tie-breaking remains outside this contract.',
    limits: [
      {
        name: 'MAXIMUM_S2_PREDICATE_ROWS',
        maximum: 262144,
        reason: 'Bounds packed bindings and temporary CPU snapshots of one mixed-execution batch.',
        source: 'modules/analysis/src/geospatial-analysis/s2-adaptive/s2-predicate-parameters.ts'
      }
    ]
  },
  computeS2CoveringMinimizationOnCPU: {
    tier: 'reference',
    limitation:
      'Requires a complete single-region input cover. Exterior promotions are greedy in depth and cell ID order and can add area. Inspect complete before consuming a capacity-limited exterior prefix.',
    limits: [
      {
        name: 'MAXIMUM_S2_COVERING_MINIMIZATION_CELLS',
        maximum: 65536,
        reason: 'Bounds the sort and per-level passes over the supplied cell union.',
        source:
          'modules/analysis/src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts'
      }
    ]
  },
  GPUCellGeometry: {
    limitation:
      'GraphVectorView cell rows and aligned output chunks are supported; complete fixed-stride geometry records stay within one chunk.'
  },
  GPUCellMeasures: {
    limitation:
      'GraphVectorView cell rows and aligned measure outputs support chunked input; complete edge-length records stay within one chunk.'
  },
  GPUCellGridPath: {
    limitation:
      'Supports H3, Quadbin and S2 paths, with exact integer S2 edge distance through level 30. Aligned chunked input retains complete fixed-stride output paths.',
    limits: [
      {
        name: 'S2 radius',
        maximum: 4294967294,
        reason: 'Reserves the undefined-distance sentinel.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-grid-path.ts'
      }
    ]
  },
  GPUCellTopology: {
    limitation:
      'GraphVectorView cell rows, masks and aligned outputs support chunked input; complete fixed-stride topology records stay within one chunk.'
  },
  GPUH3CellIdentities: {
    limitation:
      'GraphVectorView cell rows and aligned identity output chunks are supported; all six directed-edge slots for a cell stay together.'
  },
  GPUS2CellHierarchy: {
    limitation:
      'GraphVectorView cell rows and aligned hierarchy outputs support chunked input; complete fixed-stride child records stay within one chunk.'
  },
  GPUS2CellMeasures: {
    limitation:
      'GraphVectorView cell rows and aligned measure and status outputs support chunked input.'
  },
  GPUHealpixPointToCell: {
    limitation:
      'Aligned GraphVectorView position, mask, cell and validity rows support chunked input.'
  },
  GPUGaussianPredictiveScores: {
    limitation:
      'Aligned GraphVectorView mean, variance, observation and score rows support chunked input.'
  },
  GPULineLocate: {
    limitation:
      'GraphVectorView event rows and aligned outputs support chunked queries; global line geometry, offsets and the shared line-prefix stage remain resident.'
  },
  GPULineSimplification: {
    limitation:
      'TD-TR converts signed Int64 timestamps to track-relative float32 ticks. Tick offsets beyond 2^24 can lose spacing between nearby times.'
  },
  GPULinearReferencing: {
    limitation:
      'GraphVectorView query rows and aligned output chunks are supported; global line geometry, offsets and the shared prefix/index stage remain resident.'
  },
  GPULocalRBF: {
    limitation:
      'GraphVectorView queries and aligned value/status outputs support chunked queries. Shared samples and supplied candidate lists stay packed. Automatic indexing keeps the scan order and can rescan individual queries when ordering or grid extents are uncertified.',
    limits: [
      {
        name: 'GPU_LOCAL_RBF_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT',
        maximum: 4096,
        reason: "The default sampleIndex 'auto' switches to a shared grid above this sample count.",
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf.ts'
      },
      {
        name: 'GPU_LOCAL_RBF_MAXIMUM_BRUTE_FORCE_WORK',
        maximum: 2 ** 32,
        reason:
          'Bounds sample-query work across all chunks for either the exhaustive scan or the exact grid fallback.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf.ts'
      }
    ]
  },
  GPUNaturalNeighbor: {
    limitation:
      'GraphVectorView queries, optional triangle seeds and aligned outputs support chunked queries; shared triangulation and observations remain packed.'
  },
  GPUSphericalConvexContains: {
    limitation:
      'Aligned GraphVectorView queries, polygon selectors and output rows support chunked queries; polygon geometry remains packed and shared.'
  },
  GPUSphericalPolygonContains: {
    limitation:
      'Aligned GraphVectorView queries, polygon selectors and output rows support chunked queries; polygon geometry remains packed and shared.'
  },
  GPUPointToCell: {
    limitation:
      'GraphVectorView positions, aligned masks and output rows support chunked input; cell parameters remain shared.'
  },
  GPUPointInPolygonJoin: {
    limitation:
      'Chunked queries keep global source order and shared polygon geometry. candidateTileCapacity bounds paged candidate scratch independently of the unchanged global candidateCapacity; global overflow/status semantics remain.'
  },
  GPUBufferSelection: {
    limitation:
      'GraphVectorView points, source IDs, masks and aligned distances support chunked queries; shared feature geometry remains resident and compact output retains global source-row order. output.nearestFeatureRows always contains original feature rows, independent of feature sourceIds. The matches compact port exposes candidateOverflow separately from final-capacity overflow; top-level diagnostics retain their documented meanings.'
  },
  GPURegionMask: {
    limitation:
      'GraphVectorView positions and aligned mask output support chunked point queries; region geometry remains shared.'
  },
  GPURegionStatistics: {
    limitation:
      'GraphVectorView point positions and value rows support chunked input; shared region geometry and compact global summaries remain resident.'
  },
  GPUPointDensity: {
    limitation:
      'Chunked positions and weights use fixed tile scratch for packed hexagon/masked routes, controlled by scratchTileSize. Shared grid outputs remain packed; fixed-point scale and counts span all chunks.'
  },
  GPUKernelDensity: {
    limitation:
      'Explicit method binned accepts aligned chunked positions and weights. Corrected-weight scalar scratch splits when a global binding cannot fit; split totals use fixed-point accumulation. Exact and auto retain packed indexed inputs, and shared grid outputs must fit.'
  },
  GPUBoundsFilter: {
    limitation:
      'Chunked feature bounds use chunk-local bit masks and global block-count scratch. Compact IDs retain global source-row order; output bindings and global block counts must fit the device.'
  },
  GPUZonalStatistics: {
    limitation:
      'GraphVectorView positions, values and weights support chunked input; sorted sums require packed views, so chunked inputs default to atomic sums. Global zone tables and shared geometry remain resident. The pointCount port counts assignments, while validCount counts assigned points with finite inputs.'
  },
  GPUCellAggregation: {
    limitation:
      'Aligned chunked inputs use fixed tile sorting scratch controlled by scratchTileSize. Aggregate padded tile rows are at most 4,294,967,295; packed global aggregate outputs remain device-binding bounded.',
    limits: [
      {
        name: 'aggregate padded tile rows',
        maximum: 4294967295,
        reason: 'Uint32 tile-union addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation.ts'
      }
    ]
  },
  GPUGroupStatistics: {
    limitation:
      'Reducible statistics use tiled scratch controlled by scratchTileSize. Compact tiled padded rows are at most 4,294,967,295; packed output and exact order-statistic scratch remain device-binding bounded.',
    limits: [
      {
        name: 'compact aggregate padded tile rows',
        maximum: 4294967295,
        reason: 'Uint32 tile-union addressing.',
        source: 'modules/analysis/src/dataframe-analysis/group-statistics/gpu-group-statistics.ts'
      }
    ]
  },
  GPUProgressiveAggregation: {
    tier: 'scale',
    limitation:
      'Bounds assume one caller-supplied uniform permutation without replacement, valid in-range values and dense group keys. Means require a group observation. Packed state and outputs must fit device bindings, and submissions must remain ordered on one queue.',
    limits: [
      {
        name: 'populationRowCount',
        maximum: 16777216,
        reason: 'Keeps full-population counts exactly representable in float32.',
        source:
          'modules/analysis/src/dataframe-analysis/progressive-aggregation/progressive-aggregation-parameters.ts'
      },
      {
        name: 'groupCount',
        maximum: 1048576,
        reason: 'Bounds the packed eight-word sum state to 32 MiB per binding.',
        source:
          'modules/analysis/src/dataframe-analysis/progressive-aggregation/progressive-aggregation-parameters.ts'
      },
      {
        name: 'binCount',
        maximum: 256,
        reason: 'Bounds the number of comparisons used to assign each row to a bin.',
        source:
          'modules/analysis/src/dataframe-analysis/progressive-aggregation/progressive-aggregation-parameters.ts'
      },
      {
        name: 'groupCount * binCount',
        maximum: 4194304,
        reason: 'Bounds each dense histogram plane to 16 MiB.',
        source:
          'modules/analysis/src/dataframe-analysis/progressive-aggregation/progressive-aggregation-parameters.ts'
      }
    ]
  },
  GPUEnsembleFold: {
    tier: 'scale',
    limitation:
      'Requires aligned packed scenarios and ordered submissions on one queue. Fixed-point moment and histogram coverage independently control which results are available. State buffers must fit device storage bindings.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 65535,
        reason: 'Bounds accepted scenarios and keeps fixed-point accumulation exact.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'binCount',
        maximum: 64,
        reason: 'Bounds per-cell histogram storage and percentile scan work.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'thresholdCount',
        maximum: 16,
        reason: 'Bounds per-cell exceedance storage and comparisons.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'percentileParameters.length',
        maximum: 16,
        reason: 'Bounds per-cell percentile maps and finalization work.',
        source: 'modules/analysis/src/analysis-core/ensemble-fold/ensemble-fold-parameters.ts'
      }
    ]
  },
  GPULocalRegressionPrediction: {
    tier: 'reference',
    limitation:
      'Dense training-by-query traversal. GWR supports 1–11 predictors and adaptive neighborhoods up to 128 training rows. MGWR supports 1–24 predictors and fixed distance bandwidths per component. The caller matches the fitted model’s coordinate context and Gaussian cutoff.',
    limits: [
      {
        name: 'GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT',
        maximum: 4096,
        reason: 'Bounds the training scan per query.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression-capabilities/local-regression-prediction-parameters.ts'
      },
      {
        name: 'GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_QUERY_ROW_COUNT',
        maximum: 65536,
        reason: 'Bounds the number of independently solved query rows per submission.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression-capabilities/local-regression-prediction-parameters.ts'
      },
      {
        name: 'GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT',
        maximum: 8388608,
        reason: 'Bounds dense traversal across training and query rows.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression-capabilities/local-regression-prediction-parameters.ts'
      }
    ]
  },
  GPUSpatialLaggedRegression: {
    tier: 'scale',
    limitation:
      'Applies supplied whole or chunked square CSR weights without normalization. The augmented design allows 15 columns for SLX or SDEM and 14 for Durbin, excluding the implicit intercept. Solver limits still apply. The lag stage cannot consume input completion certificates.',
    limits: [
      {
        name: 'GPU_SPATIAL_LAG_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT',
        maximum: 14,
        reason:
          'Bounds the Durbin design before adding an intercept and the response-lag coefficient.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/spatial-maximum-likelihood-parameters.ts'
      },
      {
        name: 'GPU_SPATIAL_ERROR_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT',
        maximum: 15,
        reason: 'Bounds the SDEM design before adding an intercept.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/spatial-maximum-likelihood-parameters.ts'
      }
    ]
  },
  GPUEnsembleReliability: {
    tier: 'scale',
    limitation:
      'Packed member-major forecasts and observations must fit device storage bindings. Empirical CRPS work grows quadratically with memberCount. The rank test assumes independent cells and at least five expected observations per rank.',
    limits: [
      {
        name: 'memberCount',
        maximum: 128,
        reason: 'Bounds member-pair work in empirical CRPS.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'cellCount',
        maximum: 1048576,
        reason: 'Bounds packed scratch storage and keeps count conversions exact.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'spreadBinCount and probabilityBinCount',
        maximum: 64,
        reason: 'Bounds diagram size and the significant bits sorted for bin reductions.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'absolute forecast or observation value',
        maximum: 1125899906842624,
        reason: 'Bounds signed accumulation and keeps member differences within float32.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      }
    ]
  },
  GPUSpatialInteractionGLM: {
    tier: 'reference',
    limitation:
      'Independent OD-cell counts with a full-rank observed design and positive total flow. NB2 dispersion is fixed. Standard errors require convergence.',
    limits: [
      {
        name: 'covariateCount',
        maximum: 8,
        reason: 'Bounds the dense Fisher solve to nine coefficients including the intercept.',
        source:
          'modules/analysis/src/dataframe-analysis/spatial-interaction/gpu-spatial-interaction-glm.ts'
      },
      {
        name: 'flows.length',
        maximum: 1048576,
        reason: 'Bounds packed design storage and keeps reduced row counts exact in float32.',
        source:
          'modules/analysis/src/dataframe-analysis/spatial-interaction/gpu-spatial-interaction-glm.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 128,
        reason: 'Bounds the number of unrolled scoring rounds.',
        source:
          'modules/analysis/src/dataframe-analysis/spatial-interaction/gpu-spatial-interaction-glm.ts'
      }
    ]
  },
  GPUColumnQuantiles: {
    limitation:
      'GraphVectorView values and aligned masks support chunked input; histogram ranks merge across chunks. Rational probabilities without filter outputs allow up to 2,147,483,647 logical rows; float32 filter/rank routes retain 16,777,216.'
  },
  GPUClassBreaks: {
    limitation:
      'GraphVectorView values and aligned masks support chunked classification when the compiled methods exclude maximum-breaks and any exact or monotone natural breaks. For packed input, when natural-breaks is compiled the source limit is 1,024 source rows with exact materialized storage, 8,192 with exact recompute, 16,384 with exact divide-and-conquer, or 262,144 on the approximate monotone route. These limits count masked and missing rows. The divide-and-conquer route admits 128 classes when only natural breaks is explicitly compiled and 64 otherwise. Device bindings and command budgets also apply.',
    limits: [
      {
        name: 'source rows (natural-breaks exact materialized)',
        maximum: 1024,
        reason:
          'Inclusive source-row bound when natural-breaks is compiled with exact materialized storage.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'source rows (natural-breaks exact recompute)',
        maximum: 8192,
        reason:
          'Inclusive source-row bound when natural-breaks is compiled with exact recomputed storage.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'source rows (natural-breaks exact divide-and-conquer)',
        maximum: 16384,
        reason:
          'Bounds the dyadic interval summaries and exhaustive evaluation of tiled splits over the packed source rows.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'maximumClassCount (natural-breaks exact divide-and-conquer only)',
        maximum: 128,
        reason:
          'Applies when the graph explicitly compiles only natural breaks with exact divide-and-conquer storage. Compiling any other method retains the 64-class cap.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'source rows (natural-breaks monotone)',
        maximum: 262144,
        reason: 'Inclusive source-row bound when natural-breaks is compiled in monotone mode.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      }
    ]
  },
  GPUTransitionMatrix: {
    limitation:
      'Up to 65,535 classes subject to dense matrix and device binding limits; transition diagnostics retain 64 classes.',
    limits: [
      {
        name: 'classCount',
        maximum: 65535,
        reason: 'Dense matrix addressing and device bindings bound the class count.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-transition-matrix.ts'
      }
    ]
  },
  GPUSpatialInteraction: {
    limitation:
      'Dense routes retain 4,096 pairs and 128 groups. Sparse doubly constrained balancing accepts explicit pair tables, subject to device bindings and the command-node budget; incomplete balancing is reported.'
  },
  GPUColumnProfile: {
    limitation:
      'Chunked GraphVectorView columns support up to 4,294,967,295 logical rows, subject to device bindings. Counts are uint32; float32 statistical fields remain rounded.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source: 'modules/analysis/src/dataframe-analysis/column-profile/gpu-column-profile.ts'
      }
    ]
  },
  GPUVariableStandardization: {
    limitation:
      'Chunked GraphVectorView columns support up to 4,294,967,295 logical rows, subject to device bindings. Counts are uint32; float32 statistical fields remain rounded.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/dataframe-analysis/variable-standardization/gpu-variable-standardization.ts'
      }
    ]
  },
  GPUCellCompaction: {
    limitation:
      'Supports H3, Quadbin and S2. S2 levels are 0–30; compaction expansion depth is at most 15. S2 covering uses level-15 center containment, rather than exact polygon intersection.',
    limits: [
      {
        name: 'S2 expansion depth',
        maximum: 15,
        reason: 'Bounds descendant expansion.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-compaction.ts'
      },
      {
        name: 'S2 level',
        maximum: 30,
        reason: 'S2 uint64 cell layout.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-compaction.ts'
      }
    ]
  },
  GPUCellCover: {
    limitation:
      'Supports H3, Quadbin and S2. S2 center containment refines only through level 15; it is not exact spherical polygon intersection.',
    limits: [
      {
        name: 'S2 feature count',
        maximum: 715827882,
        reason: 'Six initial faces per feature.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      },
      {
        name: 'S2 frontier count',
        maximum: 1073741823,
        reason: 'Four-word frontier records.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      },
      {
        name: 'S2 level',
        maximum: 15,
        reason: 'Bounded center-containment refinement.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      }
    ]
  },
  GPUCellSetOutline: {
    limitation:
      'Supports H3, Quadbin and S2 outlines; S2 levels are 0–30. Fine-level geometry remains float32 and device/uint32 output bounds apply.'
  },
  GPUMapMatching: {
    limitation:
      'Map-matching row capacity is min(floor(bindingBytes / 12), 16,777,215). Optional status ports report validity, candidate overflow and iteration limits separately.',
    limits: [
      {
        name: 'rows',
        maximum: 16777215,
        reason: 'Float32 row identities and the three-word binding envelope.',
        source: 'modules/analysis/src/gpu-network/map-matching/gpu-map-matching.ts'
      }
    ]
  },
  GPURasterStandardizedIndex: {
    limitation:
      'Evaluation sliceCount and chunkSliceCount support 16,777,216; per-cell fitting limits and device bindings still apply. Complete cell time-series records may be chunked.',
    limits: [
      {
        name: 'chunkSliceCount',
        maximum: 16777216,
        reason: 'Exact float32 slice ranks; actual device bindings also apply.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-standardized-index.ts'
      },
      {
        name: 'sliceCount',
        maximum: 16777216,
        reason: 'Exact float32 slice ranks; actual device bindings also apply.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-standardized-index.ts'
      }
    ]
  },
  GPUSeeminglyUnrelatedRegression: {
    limitation:
      'Tiled moments and reductions support 16,777,216 total rows, subject to device bindings. Panel period count is bounded by the total row count.',
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason: 'Tiled reductions; float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-seemingly-unrelated-regression.ts'
      }
    ]
  },
  GPUSpatialPanelErrorMaximumLikelihood: {
    limitation:
      'Tiled moments and reductions support 16,777,216 total rows, subject to device bindings. Panel period count is bounded by the total row count.',
    limits: [
      {
        name: 'periodCount',
        maximum: 16777216,
        reason: 'Total rows must also be at most 16,777,216.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood.ts'
      },
      {
        name: 'rows',
        maximum: 16777216,
        reason: 'Tiled reductions; float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood.ts'
      }
    ]
  },
  GPUEnsembleScores: {
    limitation:
      'Variogram pair count is at most 2,147,483,647 to prevent flattened-index overflow; all score inputs and outputs remain device-binding bounded.',
    limits: [
      {
        name: 'variogramPairCount',
        maximum: 2147483647,
        reason: 'Flattened pair addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/scoring-rules/gpu-ensemble-scores.ts'
      }
    ]
  },
  GPUTerrainTiledFlow: {
    tier: 'scale',
    limitation:
      'execution auto selects resident or bounded D8 tile/boundary reconciliation; explicit tiled requires D8 and resident retains the reference route. Tiled D8 keeps maximum-tile scratch plus a coarse boundary forest; caller inputs/outputs remain resident. Resident domains contain at most 536,870,911 cells; tiled D8 domains at most 4,294,967,295 cells. Each owned tile and the total coarse boundary contain at most 536,870,911 cells; each axis is at most 2,147,483,646. Owned rectangles must be disjoint and cover the domain. Scratch and caller views must fit device bindings; no host paging or branching reconciliation.',
    limits: [
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounded graph expansion.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'grid cell count (resident)',
        maximum: 536870911,
        reason: 'Eight fraction words per cell require uint32 addressing.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'grid cell count (tiled D8)',
        maximum: 4294967295,
        reason:
          'Uint32 global cell addressing; tile, boundary, command and device limits also apply.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'owned cells per tile and total coarse boundary cells (tiled D8)',
        maximum: 536870911,
        reason:
          'Eight uint32 tour-sum words per forest cell; device bindings can impose lower bounds.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/terrain-tiled-plan.ts'
      }
    ]
  },
  TerrainPagedDepressionFill: {
    limitation:
      'Exact zero-epsilon filling with eight-connected outlets. Reads each page twice from one source snapshot. The host solves tile floods and the coarse spill graph serially. Optional WebGPU correction uses six storage bindings and reads back each clipped page before writing it to the sink.',
    limits: [
      {
        name: 'grid cell count',
        maximum: 4294967295,
        reason: 'The raster grid uses the shared uint32 cell-count bound.',
        source: 'modules/analysis/src/raster-analysis/raster-band-utils.ts'
      },
      {
        name: 'tileSize',
        maximum: 1024,
        reason: 'Bounds the per-tile queue and cell arrays to 1,048,576 cells.',
        source:
          'modules/analysis/src/gpu-terrain/paged-depression-fill/terrain-paged-depression-fill.ts'
      },
      {
        name: 'sum of tile perimeter cell counts',
        maximum: 1048576,
        reason: 'Bounds the number of perimeter positions retained during the host merge.',
        source:
          'modules/analysis/src/gpu-terrain/paged-depression-fill/terrain-depression-spill-graph.ts'
      },
      {
        name: 'unique spill edge count',
        maximum: 2097152,
        reason: 'Bounds the coarse spill graph in host memory.',
        source:
          'modules/analysis/src/gpu-terrain/paged-depression-fill/terrain-depression-spill-graph.ts'
      }
    ]
  },
  GPUTerrainBranchingFlow: {
    limitation:
      'Branching flow remains resident and is bounded by 32,768 command nodes and actual device bindings.',
    limits: [
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounded graph expansion.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow.ts'
      }
    ]
  },
  GPUTrajectoryEncounters: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'hitCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-encounters.ts'
      }
    ]
  },
  GPUTrajectoryClosestApproach: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'hitCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-closest-approach.ts'
      },
      {
        name: 'entryCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-closest-approach.ts'
      }
    ]
  },
  GPUZoneEvents: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'candidateCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source: 'modules/analysis/src/gpu-spatial-analysis/trajectory-zones/gpu-zone-events.ts'
      }
    ]
  },
  GPUTrackSimilarity: {
    limitation:
      'invalidPair also reports invalid track ranges and densification overflow; an invalid pair must not be interpreted as a valid similarity.'
  },
  GPUSpaceTimeHawkes: {
    limitation:
      'On GPU, squared initialSpatialStandardDeviation must be finite normal float32 and at least 2^-126. The CPU reference retains its wider variance domain.'
  },
  GPURoseStatistic: {
    limitation:
      'Supports radians/degrees and positive-x counterclockwise or positive-y clockwise conventions. Rows and group validation retain uint32; groupCount times summary stride and binCount must each fit uint32 and device bindings.',
    limits: [
      {
        name: 'output elements',
        maximum: 4294967295,
        reason: 'Uint32 output addressing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      },
      {
        name: 'groupCount',
        maximum: 4294967295,
        reason: 'Also bounded by groupCount times summary stride and circular.binCount.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      },
      {
        name: 'rows',
        maximum: 4294967295,
        reason: 'Uint32 input indexing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      }
    ]
  },
  GPUArealInterpolation: {
    limitation:
      'targetZoneCount times categories.categoryCount is at most 4,294,967,294, reserving the final scan sentinel; device bindings impose lower limits.',
    limits: [
      {
        name: 'targetZoneCount * categories.categoryCount',
        maximum: 4294967294,
        reason: 'Reserves the final category-share scan sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/areal-interpolation/gpu-areal-interpolation.ts'
      }
    ]
  },
  GPUPointCloudHeight: {
    limitation:
      'Height queries and aligned outputs accept chunked GraphVectorView input. Height sampling settings are runtime inputs; grid axes and float32 support bounds are validated at construction.'
  },
  GPUPointCloudGroundHeight: {
    tier: 'scale',
    limitation:
      'Packed planar views only. Delaunay is confined to the certified hull and accepts at most 2,048 sites. Search exhaustion, missing geoid taps, and unsupported float32 arithmetic withhold the affected heights.',
    limits: [
      {
        name: 'GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT',
        maximum: 1048576,
        reason: 'Bounds the packed nearest-site BVH and its node indices.',
        source:
          'modules/analysis/src/pointcloud-analysis/ground-interpolation/gpu-pointcloud-ground-height.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT',
        maximum: 2048,
        reason: 'Bounds Delaunay topology work in the tessellator continuation route.',
        source:
          'modules/analysis/src/pointcloud-analysis/ground-interpolation/gpu-pointcloud-ground-height.ts'
      }
    ]
  },
  GPUPointCloudRasterize: {
    tier: 'scale',
    limitation:
      'Packed planar inputs and uniform cell-size mode only. Radius support excludes points on the circle, and bin IDW uses the first admitted input row. Float32 geometry, weights, centred moments and output rounding limit precision. PDAL window fill, percentiles, file output and reprojection are outside the contract.',
    limits: [
      {
        name: 'GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AFFINE_CONDITION',
        maximum: 32,
        reason: 'Bounds the infinity-norm condition number of the affine linear part.',
        source:
          'modules/analysis/src/pointcloud-analysis/rasterize/pointcloud-rasterize-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS',
        maximum: 131072,
        reason: 'Bounds float32 pixel index error in candidate mapping.',
        source:
          'modules/analysis/src/pointcloud-analysis/rasterize/pointcloud-rasterize-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_CELL_COUNT',
        maximum: 1157049,
        reason: 'Fits the 116-byte-per-cell scratch binding in the core 128 MiB limit.',
        source:
          'modules/analysis/src/pointcloud-analysis/rasterize/pointcloud-rasterize-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT',
        maximum: 11184810,
        reason: 'Fits packed float32x3 positions in the core 128 MiB storage binding.',
        source:
          'modules/analysis/src/pointcloud-analysis/rasterize/pointcloud-rasterize-parameters.ts'
      },
      {
        name: 'GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS',
        maximum: 16,
        reason: 'Bounds the circular-support scatter stencil along each affine axis.',
        source:
          'modules/analysis/src/pointcloud-analysis/rasterize/pointcloud-rasterize-parameters.ts'
      }
    ]
  },
  GPUSpatialPredicateJoin: {
    limitation:
      'candidateTileCapacity bounds paged candidate scratch independently of the unchanged global candidateCapacity. Final pairs and weights remain globally capacity bounded; inspect candidate and output overflow separately.'
  },
  GPUDotDensity: {
    limits: [
      {
        name: 'normalized feature count',
        maximum: 16777215,
        reason: 'Bounds the 256-invocation per-feature normalization dispatch.',
        source: 'modules/analysis/src/gpu-spatial-analysis/dot-density/gpu-dot-density.ts'
      }
    ]
  },
  GPUConstrainedDelaunayTriangulation: {
    limits: [
      {
        name: 'triangleCount (parallel)',
        maximum: 1431655765,
        reason: 'Three-word half-edge records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      },
      {
        name: 'polygonCount (parallel)',
        maximum: 536870911,
        reason: 'Eight-word records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      },
      {
        name: 'maximumFlips (serial)',
        maximum: 4294967294,
        reason: 'Reserves a final verification increment.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      }
    ]
  },
  GPUDelaunayTessellation: {
    limits: [
      {
        name: 'output triangle count',
        maximum: 1431655765,
        reason: 'Three-word output records.',
        source:
          'modules/analysis/src/analysis-core/delaunay-tessellation/gpu-delaunay-tessellation.ts'
      },
      {
        name: 'scratch triangle count',
        maximum: 1073741823,
        reason: 'Four-word scratch records.',
        source:
          'modules/analysis/src/analysis-core/delaunay-tessellation/gpu-delaunay-tessellation.ts'
      }
    ]
  },
  GPUConcaveHull: {
    limits: [
      {
        name: 'triangle reservation',
        maximum: 715827882,
        reason: 'Six boundary words per triangle.',
        source: 'modules/analysis/src/gpu-spatial-analysis/concave-hull/gpu-concave-hull.ts'
      }
    ]
  },
  GPUGroupConcaveHull: {
    limits: [
      {
        name: 'triangle reservation',
        maximum: 715827882,
        reason: 'Six boundary words per triangle; total reservation must also fit device bindings.',
        source: 'modules/analysis/src/gpu-spatial-analysis/concave-hull/gpu-concave-hull.ts'
      }
    ],
    limitation:
      'For n input positions, T=max(0,2*n-5). Fixed layout reserves groupCount*T triangles and three edges per triangle; packed layout reserves T triangles total and three edges per triangle, with separate compact lists and groupCount triangle/edge offset/count rows. Both layouts require groupCount convergence rows and suppress nonconverged groups. Packed count/requiredCount count boundary edges; overflow is zero with the required full reservation.'
  },
  GPUVoronoiDiagram: {
    limits: [
      {
        name: 'segmentCount',
        maximum: 1073741823,
        reason: 'Four endpoint words per segment.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram.ts'
      },
      {
        name: 'triangleCount',
        maximum: 357913941,
        reason: 'Twelve candidate endpoint words per triangle.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram.ts'
      }
    ]
  },
  GPULabelPoint: {
    limits: [
      {
        name: 'gridSize',
        maximum: 65535,
        reason: 'Squared uint32 cell indices.',
        source: 'modules/analysis/src/gpu-spatial-analysis/label-point/gpu-label-point.ts'
      },
      {
        name: 'featureCount',
        maximum: 67108863,
        reason: '64-lane feature dispatch.',
        source: 'modules/analysis/src/gpu-spatial-analysis/label-point/gpu-label-point.ts'
      }
    ]
  },
  GPUWindingNumber: {
    tier: 'reference',
    limitation:
      'Exhaustively sums processed primitives in fixed order. Winding and threshold comparisons use float32, and a short tile budget publishes a provisional result.',
    limits: [
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT',
        maximum: 65536,
        reason: 'Bounds accumulation storage and independent query threads per dispatch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT',
        maximum: 16384,
        reason: 'Bounds the exhaustive triangle or ring edge traversal.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT',
        maximum: 1048576,
        reason: 'Caps the indexed mesh position storage binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET',
        maximum: 256,
        reason: 'Bounds the number of ordered dispatches.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      }
    ]
  },
  GPUMeshDifferentialOperators: {
    tier: 'scale',
    limitation:
      'Requires a native Cartesian XYZ mesh in one linear unit. Invalid or ill-scaled faces are omitted. Excess incidence invalidates bounded assembly, and numerically unsupported stiffness suppresses geodesics. A finite budget exit or unresolved heat direction can leave provisional distances. Unseeded components have no valid distance.',
    limits: [
      {
        name: 'vertexCount',
        maximum: 65535,
        reason: 'Keeps packed CSR keys and their distinct sentinel in uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/mesh-differential/mesh-differential-parameters.ts'
      },
      {
        name: 'triangleCount',
        maximum: 131072,
        reason:
          'Bounds packed assembly storage to at most vertexCount + 9 × triangleCount entries.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/mesh-differential/mesh-differential-parameters.ts'
      },
      {
        name: 'incident triangles per vertex',
        maximum: 128,
        reason: 'Bounds the serial local stiffness and incidence walks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/mesh-differential/mesh-differential-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 128,
        reason: 'Bounds each scalar-gated PCG solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/mesh-differential/mesh-differential-parameters.ts'
      }
    ]
  },
  GPUMultimodalAnalogueSearch: {
    tier: 'reference',
    limitation:
      'Exhaustively scores and sorts query-by-place pairs even for a single result per query. Scratch grows with the pair count. Float32 squared-norm underflow can change ranking and contributions, with possible Euclidean underflow reported by status.complete.',
    limits: [
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT',
        maximum: 8,
        reason: 'Bounds per-pair block weighting and explanation work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT',
        maximum: 256,
        reason: 'Bounds the packed row width and feature scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT',
        maximum: 65536,
        reason: 'Bounds the feature population for each column reduction.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT',
        maximum: 4096,
        reason: 'Bounds query metadata and per-query result publication.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY',
        maximum: 256,
        reason: 'Bounds the retained rows and explanation work per query.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds the caller scan budget and dense pair sort scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      },
      {
        name: 'GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT',
        maximum: 67108864,
        reason: 'Bounds the number of feature components visited during exhaustive scoring.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/analogue-search/analogue-search-parameters.ts'
      }
    ]
  },
  GPUProbabilisticGeometry: {
    tier: 'scale',
    limitation:
      'Planar, isotropic Gaussian point error. Capsule bounds use rectangles. Polygon intervals cover per-row sampling error. A malformed hierarchy invalidates its operand batch, and coarse float32 coordinates can leave draws unresolved.',
    limits: [
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds pair dispatches and the unresolved-count reduction.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_DRAW_COUNT',
        maximum: 1048576,
        reason: 'Bounds total polygon draws and classification scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_COPIED_ROWS',
        maximum: 1048576,
        reason: 'Caps replicated rows at each hierarchy level per polygon operand.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT',
        maximum: 4096,
        reason: 'Bounds the draw reduction per polygon pair.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR',
        maximum: 8,
        reason: 'Bounds polygons visited by the upstream classifier for one draw.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR',
        maximum: 16,
        reason: 'Bounds rings visited by the upstream classifier for one draw.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      },
      {
        name: 'MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR',
        maximum: 256,
        reason: 'Bounds edges visited by the upstream classifier for one draw.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters.ts'
      }
    ]
  },
  GPUCapacityConstrainedAllocation: {
    tier: 'scale',
    limitation:
      'Assigns each demand row as an indivisible mass. A target tolerance can be infeasible, and the update budget can expire before the last diagram reaches it.',
    limits: [
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT',
        maximum: 262144,
        reason: 'Bounds per-diagram scoring and grouped mass reduction storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      },
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT',
        maximum: 64,
        reason: 'Bounds the exhaustive site walk per demand point and the dense status pass.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      },
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the number of unrolled dual updates.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      }
    ]
  },
  GPURedcapSSDRegions: {
    tier: 'reference',
    limitation:
      'Enumerates up to 32,768 edge-cut masks of the constructed forest. Near ties are float32-sensitive. Extreme scaled differences can withhold the partition, and the published raw SSD can overflow.',
    limits: [
      {
        name: 'GPU_REDCAP_SSD_MAXIMUM_ROWS',
        maximum: 16,
        reason: 'Bounds the serial linkage matrix and the exhaustive forest cut search.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/redcap-regions/ssd-regions/redcap-ssd-parameters.ts'
      },
      {
        name: 'columnCount',
        maximum: 32,
        reason: 'Bounds the width of the row-major attributes and per-pair score walks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/redcap-regions/ssd-regions/gpu-redcap-ssd-regions.ts'
      }
    ]
  },
  GPUColocationQuotientInference: {
    tier: 'reference',
    limitation:
      'Fixed-frequency random labeling uses the supplied weighted support. Undefined tests and tests without valid draws yield NaN. P-values are unadjusted.',
    limits: [
      {
        name: 'GPU_COLOCATION_INFERENCE_MAXIMUM_ROWS',
        maximum: 64,
        reason: 'Bounds each shuffle and the global fixed-point accumulation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      },
      {
        name: 'GPU_CATEGORICAL_INFERENCE_MAXIMUM_CATEGORIES',
        maximum: 8,
        reason: 'Bounds the per-draw category matrix.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      },
      {
        name: 'GPU_CATEGORICAL_INFERENCE_MAXIMUM_PERMUTATIONS',
        maximum: 255,
        reason: 'Bounds the Monte Carlo work and global tail reduction.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      }
    ]
  },
  GPULocalCategoryConfiguration: {
    tier: 'reference',
    limitation:
      'Tests are conditional on local category composition. The method has no global autocorrelation or multiple-testing adjustment.',
    limits: [
      {
        name: 'GPU_LOCAL_CONFIGURATION_MAXIMUM_ROWS',
        maximum: 32,
        reason: 'Bounds the induced edge list to 496 unordered edges per invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      },
      {
        name: 'GPU_CATEGORICAL_INFERENCE_MAXIMUM_CATEGORIES',
        maximum: 8,
        reason: 'Bounds the unordered category-pair join table.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      },
      {
        name: 'GPU_CATEGORICAL_INFERENCE_MAXIMUM_PERMUTATIONS',
        maximum: 255,
        reason: 'Bounds the per-window Monte Carlo work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/categorical-association/inference/categorical-inference-parameters.ts'
      }
    ]
  },
  GPURobustFacilityChoice: {
    tier: 'scale',
    limitation:
      'Compares only supplied decisions, with equally probable scenarios. Costs must be zero or finite normal float32 with bounded magnitude. Alpha must be in [0, 1) as float32. Subnormal outputs become positive zero, and exact published score ties select the lowest decision index.',
    limits: [
      {
        name: 'GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT',
        maximum: 2047,
        reason: 'Bounds the literal descriptor count in the published segmented sort.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/robust-facility/robust-facility-parameters.ts'
      },
      {
        name: 'GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT',
        maximum: 256,
        reason: 'Bounds the width of each sorted scenario segment and cost reduction.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/robust-facility/robust-facility-parameters.ts'
      },
      {
        name: 'GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST',
        maximum: 2 ** 118,
        reason: 'Keeps scenario cost differences and unnormalized sums in range.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/robust-facility/robust-facility-parameters.ts'
      }
    ]
  },
  GPUAccessibilityInverse: {
    tier: 'scale',
    limitation:
      'Fits from caller-supplied initial sites with fixed facility count and planar Euclidean distances. The solution is local, rank measures local identifiability, and rounded float32 positions can differ from the local iterate used for the diagnostics. Raster distance fields recover seed cell centers at best. A nonzero residual with half mean squared error below the normal float32 range invalidates the fit.',
    limits: [
      {
        name: 'MAXIMUM_ACCESSIBILITY_INVERSE_OBSERVATIONS',
        maximum: 16384,
        reason: 'Bounds the contribution scratch and segmented reduction work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/accessibility-inverse/accessibility-inverse-parameters.ts'
      },
      {
        name: 'MAXIMUM_ACCESSIBILITY_INVERSE_FACILITIES',
        maximum: 16,
        reason: 'Bounds the exhaustive distance and adjoint passes and the final Gram matrix.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/accessibility-inverse/accessibility-inverse-parameters.ts'
      },
      {
        name: 'MAXIMUM_ACCESSIBILITY_INVERSE_ITERATIONS',
        maximum: 512,
        reason: 'Bounds the number of unrolled Adam rounds and history slots.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/accessibility-inverse/accessibility-inverse-parameters.ts'
      }
    ]
  },
  GPUSparseFacilityLocation: {
    tier: 'scale',
    limitation:
      'Uses native planar distance and finite float32 grid spans of at least 2^-126 after subnormal flushing. Dense coverage increases work. An overflowing CSR may retain different edges and withholds the allocation. A complete selection is a heuristic.',
    limits: [
      {
        name: 'SPARSE_FACILITY_MAXIMUM_ROWS',
        maximum: 1048576,
        reason: 'Bounds each point input and the associated grid and search state.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'SPARSE_FACILITY_MAXIMUM_GRID_CELLS',
        maximum: 1048576,
        reason: 'Bounds the radius grid before device-specific checks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'SPARSE_FACILITY_MAXIMUM_ENTRIES',
        maximum: 16777216,
        reason: 'Bounds the coverage list capacity and radix-sort storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'SPARSE_FACILITY_MAXIMUM_OPEN_COUNT',
        maximum: 64,
        reason: 'Bounds the greedy stages and open slots in the swap search.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'SPARSE_FACILITY_MAXIMUM_PAIRS',
        maximum: 16777216,
        reason: 'Bounds candidate-by-open score slots when swaps are enabled.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'SPARSE_FACILITY_MAXIMUM_STARTS',
        maximum: 8,
        reason: 'Bounds the number of unrolled starts.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 1000,
        reason: 'Bounds the number of swap rounds per start.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/sparse-facility-location/gpu-sparse-facility-location.ts'
      }
    ]
  },
  GPUFeatureConflation: {
    tier: 'scale',
    limitation:
      'Requires valid planar Polygon or MultiPolygon inputs and supported float32 coordinates and areas. Similarity uses discrete boundary Hausdorff and one mutual-best pass. Dense candidate sets can overflow, and component labels can be provisional when the round budget expires.',
    limits: [
      {
        name: 'features per side',
        maximum: 16384,
        reason:
          'Bounds feature scratch and keeps the exact product of the two row counts in uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.ts'
      },
      {
        name: 'maximumVerticesPerFeature',
        maximum: 64,
        reason: 'Bounds per-pair intersection clipping and boundary-distance work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.ts'
      },
      {
        name: 'output.leftRows.length',
        maximum: 262144,
        reason: 'Bounds candidate scoring and overlap-edge storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounds the unrolled connected-component schedule.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.ts'
      },
      {
        name: 'MAXIMUM_COORDINATE_MAGNITUDE',
        maximum: 1000000000000,
        reason: 'Bounds determinant and distance calculations on stored float32 coordinates.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-conflation/feature-conflation-parameters.ts'
      }
    ]
  },
  GPUSpatialSyntheticControl: {
    tier: 'reference',
    limitation:
      'Requires a complete unit-major panel and one intervention period. Small nonzero scaled contrasts below 2⁻⁶³ invalidate GPU synthetic assignments. Any unresolved fit withholds the placebo p-value. Spillover DiD requires within-group exposure variation and independent clusters for CR1 inference.',
    limits: [
      {
        name: 'SYNTHETIC_CONTROL_MAXIMUM_UNIT_COUNT',
        maximum: 24,
        reason: 'Bounds the dense Gram fit for each placebo assignment.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters.ts'
      },
      {
        name: 'SPATIAL_DID_MAXIMUM_UNIT_COUNT',
        maximum: 256,
        reason: 'Bounds within-group fit and cluster-score scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters.ts'
      },
      {
        name: 'SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT',
        maximum: 128,
        reason: 'Bounds the per-unit panel scans.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters.ts'
      },
      {
        name: 'SYNTHETIC_CONTROL_MAXIMUM_ITERATIONS',
        maximum: 256,
        reason: 'Bounds the unrolled projected-gradient command schedule.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters.ts'
      }
    ]
  },
  GPUObjectLineage: {
    tier: 'scale',
    limitation:
      'Uses adjacent certified polygon associations and ordinal epochs. Gaps start fresh identities, and the lowest-child rule can start extra IDs in many-to-many components. Incomplete or conflicting evidence withholds the lineage.',
    limits: [
      {
        name: 'MAXIMUM_EPOCH_COUNT',
        maximum: 64,
        reason: 'Bounds the sequential dispatch chain across observation boundaries.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/object-lineage/object-lineage-parameters.ts'
      },
      {
        name: 'MAXIMUM_OBSERVATION_COUNT',
        maximum: 262144,
        reason: 'Bounds per-observation scratch storage and the history sort.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/object-lineage/object-lineage-parameters.ts'
      },
      {
        name: 'MAXIMUM_TRANSITION_PAIR_CAPACITY',
        maximum: 262144,
        reason: 'Bounds the candidate prefix of each adjacent conflation result.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/object-lineage/object-lineage-parameters.ts'
      },
      {
        name: 'MAXIMUM_EVENT_SLOT_COUNT',
        maximum: 1048576,
        reason: 'Bounds event compaction scratch and total candidate work across the sequence.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/object-lineage/object-lineage-parameters.ts'
      },
      {
        name: 'MAXIMUM_EVENT_CAPACITY',
        maximum: 2097152,
        reason: 'Each event slot can emit at most two event rows.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/object-lineage/object-lineage-parameters.ts'
      }
    ]
  },
  GPUGeometryQuantization: {
    tier: 'reference',
    limitation:
      'Tile-local planar coordinates only. Lossy simplification and snapping can alter topology. Continuous boundary Hausdorff uses float32 event calculations, with root and distance rounding and possible subnormal flushing.',
    limits: [
      {
        name: 'GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES',
        maximum: 32767,
        reason: 'Keeps the retained vertex count in the low 15 bits of the packed scan.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-quantization/geometry-quantization-parameters.ts'
      },
      {
        name: 'GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES',
        maximum: 32,
        reason: 'Bounds the per-feature simplification and exhaustive boundary comparison.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-quantization/geometry-quantization-parameters.ts'
      },
      {
        name: 'GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS',
        maximum: 4,
        reason: 'Bounds the scans, dispatches and destinations added by each level.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-quantization/geometry-quantization-parameters.ts'
      },
      {
        name: 'GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS',
        maximum: 16,
        reason: 'Packs the snapped coordinates of both axes into one scratch word.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-quantization/geometry-quantization-parameters.ts'
      }
    ]
  },
  GPULabelConflictGraph: {
    tier: 'scale',
    limitation:
      'Indexes up to four cells per box axis inside the signed cell range. Valid boxes outside safe hash coverage use exact pair comparisons. Dense cells and fallback rows can require quadratic work.',
    limits: [
      {
        name: 'GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT',
        maximum: 16384,
        reason: 'Keeps the worst-case indexed pair traversal within uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-conflict-graph/label-conflict-graph-parameters.ts'
      },
      {
        name: 'GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS',
        maximum: 1048576,
        reason: 'Bounds directed-edge sort scratch and retained pair storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-conflict-graph/label-conflict-graph-parameters.ts'
      }
    ]
  },
  GPUPointLabelPlacement: {
    tier: 'scale',
    limitation:
      'Uses caller-measured axis-aligned boxes in one planar frame. Box extents must fit one grid cell. Capacity, iteration or precision limits can prevent an exact greedy result.',
    limits: [
      {
        name: 'anchors.length',
        maximum: 131072,
        reason: 'Bounds storage for up to eight float32x4 candidates per anchor.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'obstacleBoxes.length',
        maximum: 131072,
        reason: 'Obstacle boxes share candidate and index bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'candidatePositions.length',
        maximum: 8,
        reason: 'Uses an ordered subset of eight fixed compass positions.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/gpu-point-label-placement.ts'
      },
      {
        name: 'gridSize',
        maximum: 256,
        reason: 'Bounds indexed cell offsets on each axis of the square grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumCellOccupancy',
        maximum: 256,
        reason: 'Bounds each local walk over candidate and obstacle boxes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumRounds',
        maximum: 256,
        reason: 'Each priority round adds a fixed sequence of graph passes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      }
    ]
  },
  GPUTemporalLabelPlacement: {
    tier: 'scale',
    limitation:
      'Requires stable caller-owned feature slots and native screen pixels. An over-budget or unsettled shortlist can defer competing replacements even when a subset fits. Capacity and precision limits can suppress drawable placements.',
    limits: [
      {
        name: 'anchors.length',
        maximum: 16384,
        reason: 'Fits stable feature slots in the packed transition sort key.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-parameters.ts'
      },
      {
        name: 'obstacleBoxes.length',
        maximum: 16384,
        reason: 'Bounds storage for both placement indices.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-parameters.ts'
      },
      {
        name: 'priorityTiers',
        maximum: 255,
        reason: 'Fits the priority tier in eight bits of the transition sort key.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-parameters.ts'
      },
      {
        name: 'candidatePositions.length',
        maximum: 8,
        reason: 'Uses an ordered subset of eight fixed compass positions.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/temporal-label-placement/gpu-temporal-label-placement.ts'
      },
      {
        name: 'gridSize',
        maximum: 256,
        reason: 'Bounds indexed cell offsets on each axis of the square grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumCellOccupancy',
        maximum: 256,
        reason: 'Bounds each local walk over candidate and obstacle boxes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 64,
        reason: 'Bounds declared priority rounds per pass across at most five passes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-parameters.ts'
      }
    ]
  },
  GPUPointMinimumSpanningForest: {
    tier: 'scale',
    limitation:
      'Exact for the available graph after convergence. Sparse kNN can miss Euclidean edges. Close rank cutoffs or the indexed k limit can require a full point scan for an affected row. The optional radius certificate requires a common 30-bit dyadic lattice and monotone exact forest weights in the rounded order.',
    limits: [
      {
        name: 'GPU_POINT_SPANNING_FOREST_MAXIMUM_VERTEX_COUNT',
        maximum: 65536,
        reason: 'Canonical endpoints each occupy 16 bits in the secondary sort key.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-parameters.ts'
      },
      {
        name: 'GPU_POINT_SPANNING_FOREST_MAXIMUM_EDGE_COUNT',
        maximum: 16777216,
        reason: 'Bounds the candidate slots, sort and edge scratch columns.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-parameters.ts'
      },
      {
        name: 'GPU_POINT_SPANNING_FOREST_MAXIMUM_VERIFICATION_POINT_COUNT',
        maximum: 2048,
        reason: 'Bounds the exhaustive radius check to 4,194,304 ordered pairs.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-parameters.ts'
      },
      {
        name: 'GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE',
        maximum: 2 ** 61,
        reason: 'Bounds native coordinates before power-of-two search scaling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-parameters.ts'
      },
      {
        name: 'GPU_NEIGHBOR_SEARCH_MAXIMUM_K',
        maximum: 256,
        reason: 'Bounds the number of nearest neighbors requested per point.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/neighbor-search/neighbor-search-limits.ts'
      }
    ]
  },
  GPULinearNetworkConflation: {
    tier: 'scale',
    limitation:
      'Planar float32 geometry uses finite source strips with flat ends. Nonzero segments with both axis deltas below 2^-63 invalidate the frame. More than 32 candidate intervals in a local overlap window leaves deviation unresolved. Candidate overflow can leave provisional assignments.',
    limits: [
      {
        name: 'features per network',
        maximum: 65535,
        reason: 'Packs two feature rows into a sort key with a reserved missing value.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.ts'
      },
      {
        name: 'positions.length per network',
        maximum: 1048576,
        reason: 'Bounds segment and index storage. Device storage binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 1048576,
        reason: 'Bounds candidate storage and segmented-prefix dispatches.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.ts'
      },
      {
        name: 'absolute coordinate or buffer distance',
        maximum: 1125899906842624,
        reason: 'Keeps squared segment deltas and total line lengths within float32 range.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/network-conflation/network-conflation-parameters.ts'
      }
    ]
  },
  GPUFeatureDisplacement: {
    tier: 'scale',
    limitation:
      'Uses a native planar metric and linearizes the initial conflicts. Caps and regularization can leave conflicts unresolved. Candidate overflow or a proposal that creates or worsens a conflict retains the original layout.',
    limits: [
      {
        name: 'MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS',
        maximum: 1048576,
        reason:
          'Bounds the row dispatches and candidate scratch. Device binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 256,
        reason: 'Bounds each nine-bucket neighborhood and the per-row candidate storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'gridSide',
        maximum: 512,
        reason: 'Bounds the square periodic bucket grid allocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounds the number of ordered Jacobi dispatches.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      }
    ]
  },
  GPUMapGeneralization: {
    tier: 'reference',
    limitation:
      'Accepts strictly convex single-ring polygons with a native planar Euclidean metric. Greedy typification can miss a feasible count. Aggregation proposes convex hulls and retains originals when topology or connectivity checks fail. Collapse preserves existing contacts and overlaps. Input areas must be at least 2^-81 in squared native units and nonzero measured determinants must be normal float32 values.',
    limits: [
      {
        name: 'MAXIMUM_MAP_GENERALIZATION_FEATURES',
        maximum: 32,
        reason: 'One uint32 bitset holds the complete bounded neighbour graph for each feature.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/map-generalization/map-generalization-parameters.ts'
      },
      {
        name: 'MAXIMUM_MAP_GENERALIZATION_RING_VERTICES',
        maximum: 16,
        reason: 'Bounds convexity tests, skeleton state and the work per boundary pair.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/map-generalization/map-generalization-parameters.ts'
      },
      {
        name: 'MAXIMUM_MAP_GENERALIZATION_COORDINATE',
        maximum: 16777216,
        reason: 'Keeps local cross products and centroid arithmetic within the float32 range.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/map-generalization/map-generalization-parameters.ts'
      }
    ]
  },
  addGPUPredictionReconciliationPolygonInput: {
    role: 'helper',
    limitation: 'The caller supplies the live polygon count and rebuilds the graph when it changes.'
  },
  GPUPredictionReconciliation: {
    tier: 'scale',
    limitation:
      'Requires valid simple rings in one native planar frame. Mutual-best matching is one-to-one. Below a normal float32 area ratio, smaller-footprint coverage is undefined. Uncertified polygon translations or raster edge comparisons withhold zone summaries. Device storage and dispatch limits also apply.',
    limits: [
      {
        name: 'MAXIMUM_FEATURES_PER_SIDE',
        maximum: 16384,
        reason: 'Bounds polygon preparation, the candidate index and the feature outputs.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      },
      {
        name: 'maximumVerticesPerFeature',
        maximum: 64,
        reason: 'Bounds the per-feature preparation stride and boundary comparisons.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 262144,
        reason: 'Bounds candidate pair scratch for correspondence and polygon-zone lookup.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounds overlap component labelling rounds independently of mutual-best selection.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      },
      {
        name: 'MAXIMUM_ZONES',
        maximum: 16384,
        reason: 'Bounds the dense zone count table.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      },
      {
        name: 'MAXIMUM_ZONE_CELLS',
        maximum: 16777216,
        reason: 'Keeps the raster pixel index bounds exactly representable in float32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts'
      }
    ]
  },
  GPUShapeDescriptors: {
    limits: [
      {
        name: 'moment tile count',
        maximum: 4294967295,
        reason: 'Uint32 tile offsets.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/shape-descriptors/gpu-shape-descriptors.ts'
      }
    ]
  },
  GPUSegmentSnap: {
    limitation:
      'Default grid search reuses candidate scratch in batches of at most 256 lines, with candidateCapacity default 1,024. Overflow uses bounded exhaustive fallback or reports incomplete geometry; candidateOverflowPolicy incomplete disables fallback. Explicit brute-force and fallback work are bounded by 16,777,216.',
    limits: [
      {
        name: 'exhaustive work',
        maximum: 16777216,
        reason: 'Bounds (positions + lines) times (references + 1)^3.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-refinement/gpu-segment-snap.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 4294967290,
        reason: 'Reserves batch headers.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-refinement/gpu-segment-snap.ts'
      }
    ]
  },
  GPUPolygonOverlay: {
    limitation:
      'Optional featureSources publishes representative retained-boundary source row, operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and positive shader values must survive float32 conversion.',
    limits: [
      {
        name: 'tolerance',
        maximum: 2 ** 127,
        reason: 'Bounds float32 tolerance arithmetic.',
        source: 'modules/analysis/src/gpu-spatial-analysis/polygon-overlay/gpu-polygon-overlay.ts'
      }
    ]
  },
  GPUPolygonOverlayWithMembership: {
    tier: 'scale',
    limitation:
      'Both the source and assembled polygons must satisfy the planar predicate-join contract. The relation compares snapped output with the original sources, so snap-induced slivers can change membership. Candidate and pair caps apply per operand. Membership is at the assembled polygon grain.',
    limits: [
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounds the combined overlay, membership join pages and status certificates.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-capabilities/gpu-polygon-overlay-with-membership.ts'
      }
    ]
  },
  GPUAntimeridianLineCut: {
    tier: 'scale',
    limitation:
      'Uses straight edges in longitude/latitude degrees and accepts normal or zero float32 longitude. The largest scratch binding takes 8 * positions.length + 4 bytes. Capacities retain a whole-piece prefix.',
    limits: [
      {
        name: 'MAXIMUM_ROW_COUNT',
        maximum: 1073741823,
        reason: 'Leaves room for the terminal offset and up to four vertices per input row.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-capabilities/gpu-antimeridian-line-cut.ts'
      }
    ]
  },
  GPUBufferSurface: {
    limitation:
      'Optional featureSources publishes representative retained-boundary source row, operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and positive shader values must survive float32 conversion.',
    limits: [
      {
        name: 'tolerance',
        maximum: 2 ** 127,
        reason: 'Bounds float32 tolerance arithmetic.',
        source: 'modules/analysis/src/gpu-spatial-analysis/polygon-buffer/gpu-buffer-surface.ts'
      }
    ]
  },
  GPUSegmentRingAssembly: {
    limitation:
      "Optional polygons.shellGroups holds each polygon's shell input group. vertexTolerance must round to positive finite float32 (at least 2^-149); caller and scratch bindings are checked before graph declarations."
  },
  GPUOutlineGeometry: {
    limitation:
      'Compact output layouts are opt-in; offsets and counts describe only emitted geometry. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.',
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/outline-geometry/gpu-outline-geometry.ts'
      }
    ]
  },
  GPUOffsetCurve: {
    limitation:
      "Compact output layouts are opt-in; offsets and counts describe only emitted geometry. The status port (count, overflow, vertex counts) exists only with `output.layout: 'compact'`; the default fixed-stride layout has none. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.",
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/outline-geometry/gpu-offset-curve.ts'
      }
    ]
  },
  GPULineSmooth: {
    limitation:
      'Optional source-row and source-chainage metadata follows the emitted vertices. Metadata rows are at most 1,073,741,823 and position addresses at most 2,147,483,647.',
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/line-segmentize/gpu-line-smooth.ts'
      },
      {
        name: 'metadata rows',
        maximum: 1073741823,
        reason: 'Four-word metadata addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/line-segmentize/gpu-line-smooth.ts'
      }
    ]
  },
  GPULocalMoran: {
    limitation:
      'Rows are uint32/binding bounded up to 4,294,963,199. Fixed moment counts use extended exact uint32 encoding through 4,294,967,295; float32 statistics remain rounded.',
    limits: [
      {
        name: 'fixedCount',
        maximum: 4294967295,
        reason: 'Extended integer count-word encoding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts'
      },
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts'
      }
    ]
  },
  GPULocalGeary: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUHotSpotAnalysis: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-hot-spot-analysis.ts'
      }
    ]
  },
  GPUSpatialPearson: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUGammaStatistic: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUGlobalPermutationTest: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-global-permutation-test.ts'
      }
    ]
  },
  GPULocalPermutationTest: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits. The complete word certifies every eligible row in a nonempty, failure-free analysis. The ineligibleCount word counts analysis rows untested by design.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test.ts'
      }
    ]
  },
  GPUGlobalSpatialStatistics: {
    limitation:
      "Default tiled reductions support analytic Moran, Geary, General G, bivariate Moran and join counts. Exact uint32 population, island and black counts accompany float32 statistics. Reference mode retains its prior limits; all bindings must fit. A supplied requiredCount needs the producer's final overflow flag. Stopping and unresolved-work ports require a verified complete CSR without those views. Bind root overflow and candidateOverflow as one-row uint32 views.",
    limits: [
      {
        name: 'aggregate slots',
        maximum: 2147483647,
        reason: 'Bounds doubled binary symmetry counts.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-spatial-statistics/gpu-global-spatial-statistics.ts'
      },
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-spatial-statistics/gpu-global-spatial-statistics.ts'
      }
    ]
  },
  GPULocalSpatialHeteroscedasticity: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-variability.ts'
      }
    ]
  },
  GPUMultivariateLocalGeary: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-variability.ts'
      }
    ]
  },
  GPUMultipleTestingAdjustment: {
    limitation:
      'Exact integer ranks support at most 2,147,483,648 rows, subject to published sort and device bindings.',
    limits: [
      {
        name: 'rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling; exclusive implementation bound is 2^31 + 1.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-multiple-testing-adjustment.ts'
      }
    ]
  },
  GPUNetworkCentralityScheduleStep: {
    limitation:
      'Reusable fixed-lane pivot batches accumulate GPU-resident node/edge totals. First submission requires reset nonzero; pad the last batch with 0xffffffff. Keep the original sample-count scale and retain per-pivot outputs before the next submission. Each batch still must converge within its round budget.'
  },
  GPUKeyLookup: {
    limitation:
      'Lookup supports exact finite-value count-distinct. Right rows are at most 2,147,483,648, subject to published sort and device binding limits.',
    limits: [
      {
        name: 'right rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling.',
        source: 'modules/analysis/src/dataframe-analysis/key-join/gpu-key-lookup.ts'
      }
    ]
  },
  GPUEmpiricalBayesRates: {
    limitation:
      'Integer population counts support up to 4,294,967,039 rows, subject to device bindings and dispatch padding.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967039,
        reason: 'Uint32 counts reserve 256 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/rate-smoothing/gpu-empirical-bayes-rates.ts'
      }
    ]
  },
  GPUSpatialEmpiricalBayesRates: {
    limitation:
      'Integer population counts support up to 4,294,967,039 rows, subject to device bindings and dispatch padding.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967039,
        reason: 'Uint32 counts reserve 256 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/rate-smoothing/gpu-spatial-empirical-bayes-rates.ts'
      }
    ]
  },
  GPUBayesianChangeAccumulation: {
    tier: 'scale',
    limitation:
      'Requires observations aligned by object and epoch and conditionally independent under each fixed hypothesis. Quantized log evidence and float32 rounding limit precision. Subnormal category weights can flush to zero before the change probabilities are summed, even when the exact sum is normal. Device binding and buffer limits apply.',
    limits: [
      {
        name: 'epochCount',
        maximum: 256,
        reason: 'Keeps cumulative quantized log evidence and packed zero counts in uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/bayesian-change/bayesian-change-parameters.ts'
      },
      {
        name: 'priors.length × epochCount',
        maximum: 1048576,
        reason: 'Bounds the packed posterior to 16 MiB and the segmented scans to three levels.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/bayesian-change/bayesian-change-parameters.ts'
      }
    ]
  },
  GPUSpatialScanStatistic: {
    limitation:
      'Accepted count totals are at most 4,294,967,294; 0xffffffff is reserved for overflow. Invalid simulations are disabled and an optional diagnostic exposes count overflow.',
    limits: [
      {
        name: 'count total',
        maximum: 4294967294,
        reason: 'Reserves the saturation sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/scan-statistics/gpu-spatial-scan-statistic.ts'
      }
    ]
  }
};

/** Internal contributors have no public catalog identity and are audited separately. */
export const INTERNAL_OPERATOR_ANNOTATIONS: Readonly<Record<string, OperatorAnnotation>> = {
  GPUSnapRoundedNoding: {
    limitation:
      'Planar only. lines.positions rows, and 4 x (rows + intersectionCapacity), are at most the device segment-intersection vertex limit (getGPUSegmentIntersectionMaximumVertexCount); leafCapacity must be a power of two. Incomplete output sets candidateOverflow or overflow.'
  }
};
