// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisPackage, GPUSpatialAnalysisOperator} from '../spatial-analysis-ontology';
import {
  ENVIRONMENTAL_RASTER_OPERATORS,
  HYDROCLIMATE_OPERATORS
} from './environmental-raster-metadata';

/** What cannot be inherited from the capability family for an operator of another entry point. */
export type EntryPointOperatorDetail = {
  package: GPUAnalysisPackage;
  /** First sentence of the class or function documentation. */
  summary: string;
  /** Repository-relative spec that exercises the operator. */
  tests: string;
  additionalTests?: readonly string[];
  /** Repository-relative documentation page. */
  documentation: string;
  contract?: GPUSpatialAnalysisOperator['evidence']['contract'];
  dimensionality?: GPUSpatialAnalysisOperator['dimensionality'];
  /** Override the family's browsing models when the operator accepts a narrower set. */
  coordinateModels?: GPUSpatialAnalysisOperator['coordinateModels'];
  cardinality?: GPUSpatialAnalysisOperator['cardinality'];
  topology?: GPUSpatialAnalysisOperator['topology'];
  semantics?: GPUSpatialAnalysisOperator['semantics'];
  deterministic?: GPUSpatialAnalysisOperator['deterministic'];
  /** Audited public scalar status fields; omitted means unknown. */
  status?: GPUSpatialAnalysisOperator['status'];
  /** Audited readback behavior; omitted means unknown. */
  readback?: GPUSpatialAnalysisOperator['readback'];
};

const PACKAGE = '@luma-contributors/analysis';
const SPLAT_PACKAGE = `${PACKAGE}/splat-analysis` as const;
const SPLAT_DOCUMENTATION = 'docs/api/splat-analysis.md';
const SPLAT_TEST_DIRECTORY = 'modules/analysis/test/gpu-splat';

const NEURAL_KERNEL_DETAIL = {
  package: `${PACKAGE}/analysis-core`,
  tests: 'modules/analysis/test/analysis-core/neural-kernels/neural-kernels.spec.ts',
  additionalTests: [
    'modules/analysis/test/analysis-core/neural-kernels/neural-kernels.node.spec.ts'
  ],
  documentation: 'docs/api/analysis-core/neural-kernels.md',
  cardinality: 'fixed-sized',
  topology: 'fixed',
  status: ['complete'],
  readback: 'none'
} as const satisfies Partial<EntryPointOperatorDetail>;

/** Operators in additive capability families, by export name. */
export const ENTRY_POINT_OPERATOR_DETAILS: Readonly<Record<string, EntryPointOperatorDetail>> = {
  ...Object.fromEntries(
    Object.entries(ENVIRONMENTAL_RASTER_OPERATORS).map(([exportName, {group, summary}]) => [
      exportName,
      {
        package: `${PACKAGE}/raster-analysis`,
        summary,
        tests: `modules/analysis/test/gpu-raster/${Object.hasOwn(HYDROCLIMATE_OPERATORS, exportName) ? 'hydroclimate' : group}/${group}.spec.ts`,
        documentation: `docs/api/gpu-raster/${Object.hasOwn(HYDROCLIMATE_OPERATORS, exportName) ? 'hydroclimate-' : ''}${group}.md`,
        contract: `${exportName}Props`,
        dimensionality: '2d',
        cardinality: 'source-sized',
        topology: 'fixed',
        semantics: group === 'landscape-windows' ? 'exact' : 'model-based',
        deterministic: true,
        status: [],
        readback: 'none'
      } satisfies EntryPointOperatorDetail
    ])
  ),
  GPUAdaptiveTimeStep: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Advances a periodic one-dimensional scalar field with GPU-resident adaptive timestep control.',
    tests: 'modules/analysis/test/analysis-core/adaptive-time-step/gpu-adaptive-time-step.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/adaptive-time-step/gpu-adaptive-time-step.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUAdaptiveTimeStepProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'stepCount',
      'rejectionCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'retryLimitReached',
      'validity',
      'approximation'
    ],
    readback: 'none'
  },
  GPUActiveSet: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Compacts nonzero mask rows into a bounded, ascending ID prefix and optionally prepares one indirect dispatch record.',
    tests: 'modules/analysis/test/analysis-core/active-set/active-set.spec.ts',
    additionalTests: ['modules/analysis/test/analysis-core/active-set/active-set.node.spec.ts'],
    documentation: 'docs/api/analysis-core/active-sets.md',
    contract: 'GPUActiveSetProps',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow'],
    readback: 'none'
  },
  GPUActiveSetPropagation: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Records first activation rounds on a masked four-connected grid and reports logical work for sparse, adaptive and whole-grid dispatch.',
    tests: 'modules/analysis/test/analysis-core/active-set/active-set.spec.ts',
    additionalTests: ['modules/analysis/test/analysis-core/active-set/active-set.node.spec.ts'],
    documentation: 'docs/api/analysis-core/active-sets.md',
    contract: 'GPUActiveSetPropagationProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'activeCellCount',
      'processedCellCount',
      'wholeGridIterationCount'
    ],
    readback: 'none'
  },
  GPUCertifiedDecision: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Certifies the sign of packed planar predicates or threshold comparisons and emits source-ordered fallback IDs. Float32 rounding can change which rows need CPU recheck across backends.',
    tests: 'modules/analysis/test/analysis-core/certified-decision/certified-decision.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/certified-decision/certified-decision.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/certified-decision.md',
    contract: 'GPUCertifiedDecisionProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'robust-exact',
    status: ['count', 'requiredCount', 'overflow', 'unresolvedCount', 'complete'],
    readback: 'none'
  },
  GPUCounterRandomStream: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Generates one uint32, uniform, normal and exponential sample per Philox key row.',
    tests:
      'modules/analysis/test/analysis-core/counter-random-stream/counter-random-stream.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/counter-random-stream/counter-random-stream.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUCounterRandomStreamProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUScenarioEnsemble: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Reuses one GPU forward program across scenario batches and folds their scalar results.',
    tests: 'modules/analysis/test/analysis-core/scenario-ensemble/gpu-scenario-ensemble.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/scenario-ensemble/gpu-scenario-ensemble.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUScenarioEnsembleProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['complete', 'approximation', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUMultilevelMonteCarlo: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Estimates a finest-model mean from coupled adjacent differences or a two-fidelity control variate.',
    tests:
      'modules/analysis/test/analysis-core/multilevel-monte-carlo/gpu-multilevel-monte-carlo.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/multilevel-monte-carlo/gpu-multilevel-monte-carlo.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUMultilevelMonteCarloProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['validity', 'invalidCount', 'approximation'],
    readback: 'none'
  },
  GPUDirtyRegionInvalidation: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Recomputes a chain of same-grid local raster stages against caller-owned persistent caches.',
    tests: 'modules/analysis/test/analysis-core/dirty-region/dirty-region.spec.ts',
    additionalTests: ['modules/analysis/test/analysis-core/dirty-region/dirty-region.node.spec.ts'],
    documentation: 'docs/api/analysis-core/dirty-region-invalidation.md',
    contract: 'GPUDirtyRegionInvalidationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    status: ['complete', 'count', 'invalidCount'],
    readback: 'none'
  },
  TwinExperiment: {
    package: `${PACKAGE}/testing/inverse-problem`,
    summary:
      'Checks parameter recovery after a caller-defined inversion of synthetic observations.',
    tests: 'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'TwinExperimentProps',
    cardinality: 'fixed-sized',
    status: ['complete'],
    readback: 'explicit-adapter'
  },
  FiniteDifferenceGradientCheck: {
    package: `${PACKAGE}/testing/inverse-problem`,
    summary:
      'Compares a supplied gradient with a central-difference sweep and reports Taylor order.',
    tests: 'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'FiniteDifferenceGradientCheckProps',
    cardinality: 'fixed-sized',
    status: ['complete', 'validity'],
    readback: 'explicit-adapter'
  },
  AdjointDotProductCheck: {
    package: `${PACKAGE}/testing/inverse-problem`,
    summary:
      'Checks the Euclidean dot-product identity for a caller-supplied Jacobian and adjoint.',
    tests: 'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/inverse-problem/inverse-problem.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'AdjointDotProductCheckProps',
    cardinality: 'fixed-sized',
    status: ['complete'],
    readback: 'explicit-adapter'
  },
  GPUEnsembleCMAES: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Minimizes one scalar loss per scenario with positive-weight CMA-ES or a global-best particle swarm.',
    tests: 'modules/analysis/test/analysis-core/cma-es/gpu-ensemble-cma-es.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/cma-es/gpu-ensemble-cma-es.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUEnsembleCMAESProps',
    cardinality: 'fixed-sized',
    semantics: 'stochastic',
    deterministic: true,
    status: [
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'numericalFailure',
      'approximation'
    ],
    readback: 'explicit-adapter'
  },
  GPUEnsembleCMAESBatch: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Evaluates one candidate population with a caller-provided forward model.',
    tests: 'modules/analysis/test/analysis-core/cma-es/gpu-ensemble-cma-es.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/cma-es/gpu-ensemble-cma-es.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUEnsembleCMAESBatchProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    readback: 'none'
  },
  GPUPoseLeastSquares: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Makes one robust, damped reprojection update per independent calibrated camera pose.',
    tests: 'modules/analysis/test/analysis-core/pose-least-squares/pose-least-squares.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/pose-least-squares/pose-least-squares.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUPoseLeastSquaresProps',
    coordinateModels: ['local-cartesian'],
    dimensionality: 'mixed',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity', 'invalidInput', 'numericalFailure'],
    readback: 'none'
  },
  GPUEnsembleKalmanFilter: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Updates a scalar gridded forecast ensemble from sparse point observations with global stochastic EnKF or LETKF.',
    tests: 'modules/analysis/test/analysis-core/ensemble-kalman/gpu-ensemble-kalman-filter.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/ensemble-kalman/gpu-ensemble-kalman-filter.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/ensemble-kalman-filter.md',
    contract: 'GPUEnsembleKalmanFilterProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUParticleFilterLocalization: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Updates a planar pose ensemble from odometry and one occupancy or landmark-range observation.',
    tests:
      'modules/analysis/test/analysis-core/particle-localization/gpu-particle-filter-localization.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/particle-localization/gpu-particle-filter-localization.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/ensemble-kalman-filter.md',
    contract: 'GPUParticleFilterLocalizationProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['approximation', 'complete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUPoseRecordConvert: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Converts matrix and quaternion pose records or inverts rigid matrix records in a batch.',
    tests: 'modules/analysis/test/analysis-core/contracts-camera-geometry/camera-geometry.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/contracts-camera-geometry/camera-geometry.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/camera-geometry.md',
    contract: 'GPUPoseRecordConvertProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  GPUDenseNetwork: {
    package: `${PACKAGE}/analysis-core`,
    summary:
      'Evaluates a batched dense network and optionally differentiates predictions or a mean supervised loss.',
    tests: 'modules/analysis/test/analysis-core/dense-network/gpu-dense-network.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/dense-network/gpu-dense-network.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/fitting-kernels.md',
    contract: 'GPUDenseNetworkProps',
    status: ['complete']
  },
  GPUNeuralKernelSet: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Selects one exact-shape GPU tensor kernel from a discriminated configuration.',
    contract: 'GPUNeuralKernelSetProps'
  },
  GPUNeuralActivation: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Applies a packed elementwise activation with optional channel bias and residual.',
    contract: 'GPUNeuralActivationProps'
  },
  GPUNeuralConvolution: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Computes grouped NCHW cross-correlation with implicit matrix multiplication.',
    contract: 'GPUNeuralConvolutionProps'
  },
  GPUNeuralDeformableConvolution: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Computes DCNv2 cross-correlation with bilinear sampling and optional modulation.',
    contract: 'GPUNeuralDeformableConvolutionProps'
  },
  GPUNeuralDepthwiseConvolution: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Computes direct NCHW cross-correlation independently for each input channel.',
    contract: 'GPUNeuralDepthwiseConvolutionProps'
  },
  GPUNeuralFlashAttention: {
    ...NEURAL_KERNEL_DETAIL,
    summary:
      'Computes multi-head scaled dot-product attention with tiled softmax and a fixed merge tree.',
    contract: 'GPUNeuralFlashAttentionProps'
  },
  GPUNeuralMatMul: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Multiplies packed matrices with optional bias, activation and residual.',
    contract: 'GPUNeuralMatMulProps'
  },
  GPUNeuralResidualLayerNorm: {
    ...NEURAL_KERNEL_DETAIL,
    summary:
      'Normalizes each row using population variance after an optional float32 residual sum.',
    contract: 'GPUNeuralResidualLayerNormProps'
  },
  GPUNeuralRotaryEmbedding: {
    ...NEURAL_KERNEL_DETAIL,
    summary: 'Applies rotary position embedding to an even-width prefix of each row.',
    contract: 'GPUNeuralRotaryEmbeddingProps'
  },
  GPUNeuralKeyValueCache: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Appends batched keys and values or rewinds the committed cache prefix.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralKeyValueCacheProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'complete', 'overflow'],
    readback: 'none'
  },
  GPUNeuralDecodeAttention: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Computes causal attention for one token with grouped query heads.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralDecodeAttentionProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUNeuralMatVec: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Projects one token with float32, int8 or int4 weights and optional bias.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralMatVecProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUNeuralRMSNorm: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Normalizes rows by their root mean square and optionally applies channel gain.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralRMSNormProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUNeuralSwiGLU: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Applies the elementwise SiLU gate to an aligned up projection.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralSwiGLUProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUNeuralTokenSampling: {
    package: `${PACKAGE}/analysis-core`,
    summary: 'Selects a token by stable argmax or seeded top-k and top-p sampling.',
    tests: 'modules/analysis/test/analysis-core/neural-kernels-decode/decode.spec.ts',
    additionalTests: [
      'modules/analysis/test/analysis-core/neural-kernels-decode/decode.node.spec.ts'
    ],
    documentation: 'docs/api/analysis-core/neural-decode.md',
    contract: 'GPUNeuralTokenSamplingProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUForestInference: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Predicts with imported scikit-learn, XGBoost and LightGBM numerical forests, preserving original leaf ids and missing-value routing.',
    tests: 'modules/analysis/test/gpu-dataframe/forest-inference/gpu-forest-inference.spec.ts',
    documentation: 'docs/api/forest-inference.md'
  },
  GPUClassificationAgreement: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Reports a class-ordered confusion matrix and ordinary or sample-weighted scores.',
    tests:
      'modules/analysis/test/dataframe/classification-agreement/gpu-classification-agreement.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/classification-agreement/gpu-classification-agreement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUClassificationAgreementProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'validCount', 'invalidCount', 'complete'],
    readback: 'none'
  },
  GPUForestTraining: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fits classification trees with weighted Gini split search and emits a resident inference model for bin codes or raw features.',
    tests: 'modules/analysis/test/dataframe/forest-training/gpu-forest-training.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/forest-training/gpu-forest-training.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUForestTrainingProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPUPermutationImportance: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Scores a fitted graph predictor on the original rows and repeated global or within-block permutations of each feature.',
    tests:
      'modules/analysis/test/dataframe/permutation-importance/gpu-permutation-importance.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/permutation-importance/gpu-permutation-importance.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUPermutationImportanceProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUComputationRecorder: {
    package: `${PACKAGE}/computation-record`,
    summary: 'Analysis-side record of one command graph under construction.',
    tests: 'modules/analysis/test/computation-record/computation-recorder.node.spec.ts',
    documentation: 'docs/api/computation-record.md'
  },
  GPUSnapshotArena: {
    readback: 'explicit-adapter',
    package: `${PACKAGE}/computation-record`,
    summary:
      'Copies frames into one bounded readback buffer, shares one in-flight read, caches successful bytes and allows retry after a failed read.',
    tests: 'modules/analysis/test/computation-record/gpu-snapshot-arena.node.spec.ts',
    documentation: 'docs/api/computation-record.md'
  },
  GPUSnapshotTap: {
    package: `${PACKAGE}/computation-record`,
    summary:
      'A copy node that snapshots views of a graph into a GPUSnapshotArena at a chosen point of the authored sequence.',
    tests: 'modules/analysis/test/computation-record/computation-record-capture.spec.ts',
    documentation: 'docs/api/computation-record.md'
  },
  GPUTransferMask: {
    package: `${PACKAGE}/computation-record`,
    summary: 'Clears and scatters a selection mask across a GPU-resident relation.',
    tests: 'modules/analysis/test/computation-record/gpu-transfer-mask.node.spec.ts',
    documentation: 'docs/api/computation-record.md'
  },
  GPUNetworkNoding: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Builds a routable planar network from linestrings.',
    tests: 'modules/analysis/test/gpu-network/network-spatial-context.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkSnapping: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Snaps points onto the nearest edge of a road network, so they can enter a shortest-path search as virtual nodes between the edge endpoints.',
    tests:
      'modules/analysis/test/gpu-network/network-accessibility/gpu-network-accessibility.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkLineGraph: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Builds the turn-restriction line graph (edge-based graph) of a directed road CSR.',
    tests:
      'modules/analysis/test/gpu-network/network-line-graph/gpu-network-line-graph.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPURiverReaches: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Builds a downstream network from the raster cell IDs at the endpoints of live directed reaches.',
    tests: 'modules/analysis/test/gpu-network/river-reaches/river-reaches.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-network/river-reaches/river-reaches.node.spec.ts'],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology',
    contract: 'GPURiverReachesProps',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'unresolvedCount',
      'invalidCount',
      'complete'
    ],
    readback: 'none'
  },
  GPUNetworkSubgraphFilter: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Turns attribute and time predicates on node and edge rows into a consistent induced subgraph.',
    tests:
      'modules/analysis/test/gpu-network/network-subgraph-filter/gpu-network-subgraph-filter.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkCoarsening: {
    status: ['count', 'requiredCount', 'overflow', 'candidateOverflow'],
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Coarsens a CSR network by a node group label into a summary graph for zoomed-out compound nodes: per-group node counts, centroids, bounds.',
    tests: 'modules/analysis/test/gpu-network/network-coarsening/gpu-network-coarsening.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkTraversalAdapter: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Adapts caller-supplied graphs to the directed CSR read by network traversals.',
    tests:
      'modules/analysis/test/gpu-network/graph-traversal-adapter/gpu-network-traversal-adapter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/graph-traversal-adapter/gpu-network-traversal-adapter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology',
    contract: 'GPUNetworkTraversalAdapterProps',
    coordinateModels: ['topological'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    readback: 'none'
  },
  GPUGraphSignalFilter: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Applies named heat, band-pass and spectral wavelet filters to a vertex signal through a sparse Chebyshev recurrence on the normalized Laplacian.',
    tests: 'modules/analysis/test/gpu-network/graph-signal-filter/gpu-graph-signal-filter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/graph-signal-filter/gpu-graph-signal-filter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology',
    contract: 'GPUGraphSignalFilterProps',
    cardinality: 'source-sized',
    status: [
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'complete',
      'approximation',
      'inputIncomplete'
    ],
    readback: 'none'
  },
  GPUGraphFourier: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Projects a real vertex signal onto supplied orthonormal eigenvectors of the symmetric normalized Laplacian.',
    tests: 'modules/analysis/test/gpu-network/graph-signal-filter/gpu-graph-fourier.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/graph-signal-filter/gpu-graph-fourier.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology',
    contract: 'GPUGraphFourierProps',
    coordinateModels: ['topological'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount', 'inputIncomplete'],
    readback: 'none'
  },
  GPUGraphNeuralOperator: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Updates graph vertex features with a weighted mean of retained neighbors and caller-supplied message and affine update maps.',
    tests:
      'modules/analysis/test/gpu-network/graph-neural-operator/gpu-graph-neural-operator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/graph-neural-operator/gpu-graph-neural-operator.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology',
    contract: 'GPUGraphNeuralOperatorProps',
    coordinateModels: ['topological'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['complete', 'inputIncomplete'],
    readback: 'none'
  },
  GPUGraphCoarsening: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Builds a hierarchy of deterministic heavy-edge contractions that preserve directed reachability and bound shortest-path costs.',
    tests: 'modules/analysis/test/gpu-network/graph-coarsening/gpu-graph-coarsening.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/graph-coarsening/gpu-graph-coarsening.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUGraphCoarseningProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUNetworkReachability: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Computes single- or multi-source shortest-path costs over a directed CSR road network, with isochrone bands, shortest-path predecessors, and a GPU convergence flag.',
    tests:
      'modules/analysis/test/gpu-network/network-reachability/gpu-network-reachability.spec.ts',
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'inputIncomplete'],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkPathExtraction: {
    status: ['count', 'requiredCount', 'overflow', 'candidateOverflow'],
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Extracts ordered source-to-target node and edge lists from a shortest-path predecessor array on the GPU, ready for a path layer or highlight.',
    tests:
      'modules/analysis/test/gpu-network/network-analysis/gpu-network-path-extraction.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUKShortestPaths: {
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'candidateOverflow'],
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Yen k-shortest simple edge paths on CSR through parallel GPU shortest-path spur searches, with path, candidate and iteration budgets (Yen 1971).',
    tests: 'modules/analysis/test/gpu-network/k-shortest-paths/gpu-k-shortest-paths.spec.ts',
    documentation: 'docs/api/gpu-network/k-shortest-paths.md',
    dimensionality: 'topology'
  },
  GPUAlternativeRoutes: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Bounded uniform-cost search over simple edge paths, independent queries on the GPU.',
    tests: 'modules/analysis/test/gpu-network/alternative-routes/gpu-alternative-routes.spec.ts',
    documentation: 'docs/api/gpu-network/alternative-routes.md',
    dimensionality: 'topology'
  },
  GPUNetworkPointRouting: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Batched static routing between directed edge positions, with explicit incoming turn state.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/gpu-network-optimization.spec.ts',
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: 'topology'
  },
  GPUNetworkDeltaSteppingRouting: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Computes bounded one-to-all delta-stepping on caller-owned directed CSR, independently per source row.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/delta-stepping-routing/delta-stepping-routing.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-optimization/delta-stepping-routing/delta-stepping-routing.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUNetworkDeltaSteppingRoutingProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'exact',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'candidateOverflow',
      'invalidCount'
    ],
    readback: 'none'
  },
  GPUNetworkTimeRouting: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Earliest-arrival routing over prepared restriction states with FIFO costs, departure windows or transit timetables.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/network-movement-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/time-routing-schedule.spec.ts',
      // Walk access and egress use prepareGPUNetworkMultimodalTransfer,
      // uploadGPUNetworkMultimodalTransfer and readGPUNetworkMultimodalJourney.
      'modules/analysis/test/gpu-network/multimodal-transfer/multimodal-transfer.node.spec.ts',
      'modules/analysis/test/gpu-network/multimodal-transfer/multimodal-transfer.spec.ts',
      'modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/time-routing-schedule.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: '2d+time'
  },
  GPULinkClosureCriticality: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Compares independent directed edge-slot closures with a retained origin–destination baseline and reports demand change, cost change and new disconnections.',
    tests:
      'modules/analysis/test/gpu-network/link-criticality/gpu-link-closure-criticality.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/link-criticality/gpu-link-closure-criticality.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPULinkClosureCriticalityProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete', 'inputIncomplete', 'converged', 'iterationLimitReached', 'invalidCount'],
    readback: 'none'
  },
  GPUNetworkStopTour: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Reference-tier fixed-end stop ordering over a resident directed cost matrix.',
    tests: 'modules/analysis/test/gpu-network/stop-tour/gpu-network-stop-tour.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/stop-tour/gpu-network-stop-tour.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUNetworkStopTourProps',
    dimensionality: 'topology',
    coordinateModels: ['none'],
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'approximation'],
    readback: 'none'
  },
  addNetworkStopTourLegPathRecipe: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      "Recomputes one chosen leg's predecessor tree with existing reachability and extracts the directed node path.",
    tests: 'modules/analysis/test/gpu-network/stop-tour/gpu-network-stop-tour.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/stop-tour/gpu-network-stop-tour.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'NetworkStopTourLegPathRecipeProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    readback: 'none'
  },
  GPUVehicleRelocation: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Scores one exhaustive pass of capacity-feasible directed relocations and applies the best strictly improving move between vehicles.',
    tests: 'modules/analysis/test/gpu-network/vehicle-relocation/gpu-vehicle-relocation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/vehicle-relocation/gpu-vehicle-relocation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUVehicleRelocationProps',
    dimensionality: 'topology',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  addNetworkDisruptionRecipe: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Compare directed routing scenarios without compaction or Infinity - Infinity arithmetic.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/recipes/backlog-recipe-boundaries.node.spec.ts',
    documentation: 'docs/api/gpu-network/expansion.md',
    dimensionality: 'topology'
  },
  GPUNetworkCostMatrix: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      "Computes a bounded many-to-all cost matrix: one shortest-path search per matrix row, from that row's starts to every node of a directed CSR network.",
    tests:
      'modules/analysis/test/gpu-network/network-accessibility/gpu-network-accessibility.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkCostTable: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Precomputes a bounded all-pairs cost table of a static directed network, in the spirit of the UBODT of fast map matching (Yang and Gidofalvi 2018): for every node `u`.',
    tests:
      'modules/analysis/test/gpu-network/network-cost-table/gpu-network-cost-table.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkAccessibility: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Scores per-origin accessibility from a retained network cost matrix: cumulative opportunities within a per-frame cost threshold.',
    tests:
      'modules/analysis/test/gpu-network/network-accessibility/gpu-network-accessibility.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkCostWeights: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Turns a network cost matrix or reachability result into GPUSpatialWeights with a distance decay, so any weights consumer runs on network costs.',
    tests:
      'modules/analysis/test/gpu-network/network-cost-weights/gpu-network-cost-weights.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUTerrainEdgeCosts: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Samples terrain along network geometry, summarizes walking costs and optionally writes them in directed CSR order.',
    tests: 'modules/analysis/test/gpu-network/terrain-edge-costs/terrain-edge-costs.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/terrain-edge-costs/terrain-edge-costs.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUTerrainEdgeCostsProps',
    dimensionality: '3d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'capacity-bounded',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow',
      'approximation',
      'unresolvedCount',
      'complete'
    ],
    readback: 'none'
  },
  GPUNetworkServiceAreas: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Assigns every node of a directed CSR road network to its nearest facility ("Voronoi on the network", the evaluation step of location-allocation).',
    tests:
      'modules/analysis/test/gpu-network/network-analysis/gpu-network-service-areas.node.spec.ts',
    status: ['converged', 'iterationLimitReached', 'inputIncomplete'],
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkNearestPOIs: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Ranks distinct application POI IDs by directed travel cost from each query node and returns the winning entrance rows.',
    tests: 'modules/analysis/test/gpu-network/network-capabilities/network-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-capabilities/network-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUNetworkNearestPOIsProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    status: ['converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUNetworkIsochrones: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Network isochrone polygons: edge-interpolated travel costs splatted to a raster and contoured into bands, or the outline of the cells that contain reached nodes.',
    tests:
      'modules/analysis/test/gpu-network/network-isochrones/gpu-network-isochrones.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkRationalAccess: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      "Bounded integral/fractional rational-agent allocation with RAAM's travel/supply normalization, pairwise congestion equalization and decaying demand-shift cap.",
    tests:
      'modules/analysis/test/gpu-network/network-optimization/network-movement-advanced.spec.ts',
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: 'topology'
  },
  addDriveTimeCatchmentRecipe: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Drive-time catchment recipe: which demand is within each drive-time band of the facilities.',
    tests: 'modules/analysis/test/gpu-network/recipes/drive-time-catchment-recipe.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkStronglyConnectedComponents: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Exact minimum-ID directed SCCs with linear scratch, GPU trim/colour/backward marking and a fail-closed step budget; CPU reference: computeNetworkStructureOnCPU (Tarjan).',
    tests:
      'modules/analysis/test/gpu-network/network-structure/network-strongly-connected-components.spec.ts',
    documentation: 'docs/api/gpu-network/expansion.md',
    dimensionality: 'topology'
  },
  GPUNetworkStructure: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Exact bounded graph structure on GPU-resident CSR.',
    tests:
      'modules/analysis/test/gpu-network/network-structure/network-structure-capacity.node.spec.ts',
    documentation: 'docs/api/gpu-network/expansion.md',
    dimensionality: 'topology'
  },
  GPUNetworkAudit: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Reports source-indexed node and physical edge issues in directed networks with bounded weak-component classification.',
    tests: 'modules/analysis/test/gpu-network/network-audit/gpu-network-audit.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-audit/gpu-network-audit.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUNetworkAuditProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'invalidCount',
      'inputIncomplete',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUNetworkStatistics: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Reduces a CSR network to a compact statistics summary for a graph stats panel: live node/edge/slot counts, weak component count and largest size, isolated nodes.',
    tests: 'modules/analysis/test/gpu-network/network-statistics/gpu-network-statistics.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUStreetStatistics: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Reduces grouped physical segment measurements to per-street counts, total and mean length, and circuity.',
    tests: 'modules/analysis/test/gpu-network/network-capabilities/network-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-capabilities/network-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUStreetStatisticsProps',
    coordinateModels: ['none'],
    cardinality: 'source-sized',
    status: ['complete'],
    readback: 'none'
  },
  GPUStreetSimplification: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Contracts eligible degree-two street nodes into directed chains with source-edge provenance and terminal bearings.',
    tests: 'modules/analysis/test/gpu-network/network-capabilities/street-simplification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-capabilities/street-simplification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUStreetSimplificationProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'],
    readback: 'none'
  },
  GPUStreetTurnAngles: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Summarizes caller-grouped directed turns from the endpoint bearings of simplified chains.',
    tests: 'modules/analysis/test/gpu-network/network-capabilities/street-simplification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-capabilities/street-simplification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/operators.md',
    contract: 'GPUStreetTurnAnglesProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['complete', 'invalidCount', 'inputIncomplete'],
    readback: 'none'
  },
  GPUNetworkAnalyticsColumns: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Publishes node-aligned `float32` and `uint32` analytics columns for a CSR road network, ready for deck.gl styling: degree, in-degree and weak component labels.',
    tests:
      'modules/analysis/test/gpu-network/network-analysis/gpu-network-analytics-columns.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkNeighborhood: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Computes the k-hop ego network around per-frame start nodes: per-node hop distance, a node mask, a mask of induced edges.',
    tests:
      'modules/analysis/test/gpu-network/network-analysis/gpu-network-neighborhood.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkCentrality: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Computes radius-bounded betweenness and closeness centrality of a directed weighted CSR network from a set of pivot nodes, exactly or from a sample.',
    tests: 'modules/analysis/test/gpu-network/network-centrality/network-centrality.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkCentralityScheduleStep: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Accumulates fixed-capacity pivot batches across reusable centrality submissions.',
    tests:
      'modules/analysis/test/gpu-network/network-centrality/network-centrality-schedule.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkLouvain: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Weighted directed/undirected multilevel Louvain with sparse parallel CSR moving, conflict resolution and quotient aggregation; legacy dense reference retained.',
    tests: 'modules/analysis/test/gpu-network/network-optimization/network-louvain-sparse.spec.ts',
    documentation: 'docs/api/gpu-network/louvain.md',
    dimensionality: 'topology'
  },
  GPUNetworkFlow: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Solves integral flow with explicit reverse arcs and optionally decomposes final flow into source-to-sink paths using reference or parallel breadth-first search.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/gpu-network-optimization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-optimization/network-flow-path-decomposition.spec.ts',
      'modules/analysis/test/gpu-network/network-optimization/network-flow-path-decomposition.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: 'topology'
  },
  GPUNetworkCirculation: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Solves minimum-cost integral circulation with signed costs and edge lower bounds.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/network-circulation/network-circulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-optimization/network-circulation/network-circulation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUNetworkCirculationProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    topology: 'fixed',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete', 'converged', 'invalidCount', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUTrafficAssignment: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Loads sparse origin–destination demand onto one shortest path per trip at fixed directed CSR edge costs.',
    tests: 'modules/analysis/test/gpu-network/traffic-assignment/gpu-traffic-assignment.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/traffic-assignment/gpu-traffic-assignment.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUTrafficAssignmentProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    topology: 'fixed',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'unresolvedCount',
      'numericalOverflow'
    ],
    readback: 'none'
  },
  GPUNetworkFacilityOptimization: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Exhaustive facility candidates evaluated independently in fixed-size GPU batches.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/gpu-network-optimization.spec.ts',
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: 'topology'
  },
  GPUCapacitatedPMedian: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Splits demand across capacitated facilities, reports a certified lower bound and gap, and supports opt-in whole-demand search with separate proof status.',
    tests:
      'modules/analysis/test/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.node.spec.ts',
      'modules/analysis/test/gpu-network/network-optimization/capacitated-p-median/unsplit-p-median.spec.ts',
      'modules/analysis/test/gpu-network/network-optimization/capacitated-p-median/unsplit-p-median.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUCapacitatedPMedianProps',
    dimensionality: 'topology',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: [
      'complete',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation',
      'inputIncomplete'
    ],
    readback: 'none'
  },
  addFacilityScenarioRecipe: {
    // Both inputs publish demand-summary invalidCount; matrix input also forwards routing
    // converged and publishes outputs.complete for accessibility and coverage totals.
    status: ['invalidCount', 'converged', 'complete'],
    package: `${PACKAGE}/gpu-network`,
    summary: 'Evaluate one live facility scenario against a reusable matrix.',
    tests: 'modules/analysis/test/geospatial-expansion/recipe-review.node.spec.ts',
    documentation: 'docs/api/gpu-network/expansion.md',
    dimensionality: 'topology'
  },
  GPUNetworkKFunction: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Network-constrained Ripley K function (Okabe and Yamada; spaghetti `GlobalAutoK`) of events on a road network.',
    tests:
      'modules/analysis/test/gpu-network/network-k-function/gpu-network-k-function.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUNetworkInhomogeneousK: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Inhomogeneous network K = sum_{i != j,dij <= r} e(i,j)/(lambda_i lambda_j) / denominator.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/point-process/network-inhomogeneous-k.node.spec.ts',
    documentation: 'docs/api/gpu-network/point-process.md',
    dimensionality: 'topology'
  },
  GPUNetworkKernelDensity: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      "Triangular shortest-path network KDE corrected by each event's total kernel mass over all branches.",
    tests: 'modules/analysis/test/gpu-spatial-analysis/point-process/point-process.node.spec.ts',
    documentation: 'docs/api/gpu-network/point-process.md',
    dimensionality: 'topology'
  },
  GPUMapMatching: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Hidden Markov model map matching (Newson and Krumm 2009) of GPS tracks onto a road network.',
    tests: 'modules/analysis/test/gpu-network/map-matching/gpu-map-matching.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: '2d+time'
  },
  GPUMapMatchedEdgeVolumes: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Traversal counts per network edge, and the busiest edge-to-edge movements, from map-matched traversed routes.',
    tests:
      'modules/analysis/test/gpu-network/flow-aggregation/gpu-map-matched-edge-volumes.spec.ts',
    documentation: 'docs/api/gpu-network/map-matched-edge-volumes.md',
    dimensionality: '2d+time'
  },
  GPUSyntheticRoadScene: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Generates seeded roads, tracks, observed edge volumes and optional traffic assignment demand columns.',
    tests: 'modules/analysis/test/gpu-network/synthetic-scenes/synthetic-road-scene.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/synthetic-scenes/synthetic-road-scene.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUSyntheticRoadSceneProps',
    dimensionality: '2d+time',
    coordinateModels: ['planar'],
    topology: 'dynamic-parameters',
    cardinality: 'fixed-sized',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUNetworkPotentialPathArea: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Network potential path area of a space-time prism from a forward and a reverse shortest-path tree.',
    tests:
      'modules/analysis/test/gpu-network/network-time-geography/gpu-network-time-geography.spec.ts',
    documentation: 'docs/api/gpu-network/network-time-geography.md',
    dimensionality: '2d+time'
  },
  GPUNetworkTravelTimePercentiles: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Ranks travel times per vertex over regular departures on FIFO costs, prepared departure windows or transit timetables, with one GPU workgroup per departure.',
    tests:
      'modules/analysis/test/gpu-network/network-time-geography/gpu-network-time-geography.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/network-time-geography/scheduled-travel-time-percentiles.node.spec.ts',
      'modules/analysis/test/gpu-network/multimodal-transfer/multimodal-transfer.spec.ts',
      'modules/analysis/test/gpu-network/network-time-geography/scheduled-travel-time-percentiles.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-time-geography.md',
    dimensionality: '2d+time'
  },
  GPUFlowAggregation: {
    status: ['count', 'requiredCount', 'overflow', 'candidateOverflow'],
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Aggregates origin-destination movements into a weight-sorted top-K flow list and per-zone totals.',
    tests: 'modules/analysis/test/gpu-network/flow-aggregation/gpu-flow-aggregation.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPURadiationFlowModel: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Radiation model of human mobility (Simini et al. 2012): the expected flow between zones from populations and distances, with no fitted parameter.',
    tests: 'modules/analysis/test/gpu-network/flow-aggregation/flow-models-mob10.spec.ts',
    documentation: 'docs/api/gpu-network/origin-destination-flow-models.md',
    dimensionality: 'topology'
  },
  GPUKernelFlowSmoothing: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Computes a Nadaraya–Watson mean of origin–destination flows over two adaptive Gaussian zone kernels.',
    tests: 'modules/analysis/test/gpu-network/flow-aggregation/flow-models-mob10.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/flow-aggregation/kernel-flow-smoothing-tiled.node.spec.ts',
      'modules/analysis/test/gpu-network/flow-aggregation/kernel-flow-smoothing-tiled.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/origin-destination-flow-models.md',
    dimensionality: 'topology'
  },
  addTrackQualityRecipe: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'Raw quality flags, optional route distances and optional map-matching completeness.',
    tests: 'modules/analysis/test/geospatial-expansion/recipe-review.spec.ts',
    documentation: 'docs/api/gpu-network/expansion.md',
    dimensionality: '2d+time'
  },
  GPUScalableRadiationFlowModel: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Predicts expected zone-to-zone flows from tiled distance rankings and population prefixes at up to 4,096 zones.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/radiation-flow-model/scalable-radiation-flow-model.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/radiation-flow-model/scalable-radiation-flow-model.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/movement-semantics.md',
    contract: 'GPUScalableRadiationFlowModelProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    semantics: 'model-based',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPUTrajectoryConvoys: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary: 'Finds maximal density-connected groups across consecutive encounter buckets.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/trajectory-encounters/convoys/gpu-trajectory-convoys.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/trajectory-encounters/convoys/gpu-trajectory-convoys.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/trajectory-encounters/convoys/encounter-convoy-handoff.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-lines.md',
    contract: 'GPUTrajectoryConvoysProps',
    dimensionality: '2d+time',
    topology: 'fixed',
    cardinality: 'capacity-bounded',
    semantics: 'exact',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'inputIncomplete',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'complete'
    ],
    readback: 'none'
  },
  GPUAdjacencyMatrix: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Bins a graph into an `R x R` adjacency-matrix image on the GPU, for a matrix view linked to a node-link view.',
    tests: 'modules/analysis/test/gpu-network/adjacency-matrix/gpu-adjacency-matrix.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUAdjacencyMatrixOrder: {
    package: `${PACKAGE}/gpu-network`,
    summary: 'GPU counterpart of computeAdjacencyMatrixOrder.',
    tests: 'modules/analysis/test/gpu-network/adjacency-matrix/gpu-adjacency-matrix.node.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUEdgeBundling: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Kernel-density edge bundling (KDEEB) as WebGPU compute, producing renderable polylines.',
    tests: 'modules/analysis/test/gpu-network/edge-bundling/gpu-edge-bundling.spec.ts',
    documentation: 'docs/api/gpu-network/operators.md',
    dimensionality: 'topology'
  },
  GPUTerrainFlow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Terrain hydrology on one raster tile: optional depression filling, D8 flow directions, flow accumulation, and a stream mask.',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/gpu-terrain-flow.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUForcingSchedule: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Samples scalar or gridded forcing in elapsed seconds and publishes a validity-tagged band on the supplied affine grid.',
    tests: 'modules/analysis/test/gpu-terrain/forcing-schedule/gpu-forcing-schedule.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/forcing-schedule/gpu-forcing-schedule.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUForcingScheduleProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPUTerrainSurfaceRunoff: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances rainfall, infiltration and staggered local-inertial shallow-water fluxes in place.',
    tests: 'modules/analysis/test/gpu-terrain/surface-runoff/gpu-terrain-surface-runoff.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/surface-runoff/gpu-terrain-surface-runoff.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['approximation', 'complete', 'iterationCount'],
    readback: 'none'
  },
  createGPUTerrainRunoffCMAESModel: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Creates a CMA-ES batch evaluator for mean squared error in observed runoff storage.',
    tests:
      'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainRunoffCMAESScenario',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete', 'validity', 'approximation', 'iterationCount', 'cflExceeded'],
    readback: 'none'
  },
  GPUTerrainRunoffMultilevelMonteCarlo: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Estimates the finest-grid mean storage with common-rainfall coarse and fine runoff paths.',
    tests:
      'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainRunoffMultilevelMonteCarloProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['validity', 'invalidCount', 'approximation'],
    readback: 'none'
  },
  GPUTerrainRunoffEnsemble: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances native runoff worlds on a shared DEM and folds strict depth exceedance over complete worlds.',
    tests:
      'modules/analysis/test/gpu-terrain/runoff-scenario-ensemble/gpu-terrain-runoff-ensemble.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/runoff-scenario-ensemble/gpu-terrain-runoff-ensemble.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainRunoffEnsembleProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPUTerrainShallowWaterRunoff: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances shallow water over a DEM with hydrostatic reconstruction, HLLC fluxes and GPU-gated timestep retries.',
    tests: 'modules/analysis/test/gpu-terrain/shock-flow/gpu-terrain-shallow-water-runoff.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/shock-flow/gpu-terrain-shallow-water-runoff.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainShallowWaterRunoffProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'validity',
      'cflExceeded',
      'rejectionCount',
      'retryLimitReached'
    ],
    readback: 'none'
  },
  GPURasterTracerTransport: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances depth-weighted tracer mass with signed face discharges and publishes wet-cell concentration and a domain mass balance.',
    tests: 'modules/analysis/test/gpu-terrain/tracer-transport/gpu-raster-tracer-transport.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/tracer-transport/gpu-raster-tracer-transport.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'validity'
    ],
    readback: 'none'
  },
  GPURasterInundationRecord: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Updates caller-owned inundation statistics with one post-step sample of aligned water depth and speed, preserving the input affine.',
    tests:
      'modules/analysis/test/gpu-terrain/inundation-record/gpu-raster-inundation-record.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/inundation-record/gpu-raster-inundation-record.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['validity'],
    readback: 'none'
  },
  GPURasterInfiltration: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Partitions one rainfall interval for each cell using Green–Ampt or SCS curve number and updates persistent event depths.',
    tests: 'modules/analysis/test/gpu-terrain/infiltration/gpu-raster-infiltration.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/infiltration/gpu-raster-infiltration.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUTerrainHydraulicErosion: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances virtual-pipe flow, sediment exchange and conservative remapping on a mutable DEM with an optional thermal relaxation pass.',
    tests:
      'modules/analysis/test/gpu-terrain/hydraulic-erosion/gpu-terrain-hydraulic-erosion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/hydraulic-erosion/gpu-terrain-hydraulic-erosion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['approximation', 'complete', 'iterationCount', 'validity', 'massBalanceExceeded'],
    readback: 'none'
  },
  GPUTerrainSedimentTransport: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Advances suspended sediment by upwind advection and capped bed exchange under prescribed closed-domain flow. Accepts single-step runoff handoffs with rain or infiltration and reports their material volumes separately from net bed exchange.',
    tests:
      'modules/analysis/test/gpu-terrain/sediment-transport/gpu-terrain-sediment-transport.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/sediment-transport/gpu-terrain-sediment-transport.node.spec.ts',
      'modules/analysis/test/gpu-terrain/sediment-transport/gpu-terrain-sediment-water-sources.node.spec.ts',
      'modules/analysis/test/gpu-terrain/sediment-transport/gpu-terrain-sediment-water-sources.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'complete',
      'stepCount',
      'validity',
      'cflExceeded',
      'massBalanceExceeded'
    ],
    readback: 'none'
  },
  GPUTerrainStreamPowerErosion: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Solves one implicit stream-power timestep with fixed D8 drainage and contributing area, then optionally redistributes material across steep edges.',
    tests:
      'modules/analysis/test/gpu-terrain/stream-power-erosion/gpu-terrain-stream-power-erosion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/stream-power-erosion/gpu-terrain-stream-power-erosion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['iterationCount', 'converged', 'iterationLimitReached', 'validity', 'massResidual'],
    readback: 'none'
  },
  GPUTerrainRockfallEnsemble: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Simulates seeded spheres on a shared triangulated DEM, publishes reach, peak kinetic energy, passage and stopping rasters, and optionally reports first swept contact per realization.',
    tests:
      'modules/analysis/test/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble.node.spec.ts',
      'modules/analysis/test/gpu-terrain/rockfall-ensemble/rockfall-ensemble-regressions.spec.ts',
      'modules/analysis/test/gpu-terrain/rockfall-ensemble/rockfall-swept-contact.node.spec.ts',
      'modules/analysis/test/gpu-terrain/rockfall-ensemble/rockfall-swept-contact.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainRockfallEnsembleProps',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    semantics: 'stochastic',
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'invalidCount',
      'approximation',
      'validity'
    ],
    readback: 'explicit-adapter'
  },
  GPUTerrainSlopeStability: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes a dimensionless infinite-slope factor of safety and validity from a packed slope band and one or more soil scenarios.',
    tests: 'modules/analysis/test/gpu-terrain/slope-stability/gpu-terrain-slope-stability.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/slope-stability/gpu-terrain-slope-stability.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainSlopeStabilityProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  GPUVegetationStandModel: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Generates per-species cover and biomass from aligned elevation, insolation and moisture using annual recruitment, shading, growth and crowding mortality.',
    tests: 'modules/analysis/test/gpu-terrain/vegetation-stand/gpu-vegetation-stand-model.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/vegetation-stand/gpu-vegetation-stand-model.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    deterministic: true,
    status: ['iterationCount', 'converged', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUTerrainTraversabilityCost: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Publishes isotropic friction, eight outgoing transition costs and impassable cells for a named or custom terrain travel profile.',
    tests:
      'modules/analysis/test/gpu-terrain/traversability-cost/terrain-traversability-cost.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/traversability-cost/terrain-traversability-cost.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUTerrainTraversabilityCostProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['invalidCount', 'approximation'],
    readback: 'none'
  },
  GPUTerrainFlowFractions: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Materializes the existing D-infinity/MFD routing kernel for branching consumers, without duplicating routing mathematics.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  GPUTerrainBranchingFlow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Deterministic DAG pulls with atomic value/readiness publication and GPU-gated successor walks.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  GPUTerrainTiledFlow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Owned-cell GPU exchange into a resident global DAG, with atomic transport and pointer-jumped reach identity.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  TerrainPagedDepressionFill: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Fills eight-connected depressions across host pages by merging local spill graphs and optionally correcting each page on WebGPU.',
    tests:
      'modules/analysis/test/gpu-terrain/paged-depression-fill/terrain-paged-depression-fill.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/paged-depression-fill/terrain-paged-depression-fill.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'TerrainPagedDepressionFillProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'explicit-adapter'
  },
  TerrainPagedD8Accumulation: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Counts contributing cells across tiles of an acyclic, pre-routed D8 raster on the host and publishes Euler-tour or pull-order float32 words.',
    tests:
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-paged-d8-accumulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-paged-d8-accumulation.node.spec.ts',
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-d8-pull.spec.ts',
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-d8-pull.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'TerrainPagedD8AccumulationProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  TerrainPagedBranchingFlow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Pages pre-routed branching transport through a reusable WebGPU tile graph and exchanges finalized donor values across seams.',
    tests:
      'modules/analysis/test/gpu-terrain/terrain-processing/terrain-paged-branching-flow.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/terrain-processing/terrain-paged-branching-flow.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'TerrainPagedBranchingFlowProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    semantics: 'approximate',
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'invalidCount',
      'unresolvedCount'
    ],
    readback: 'explicit-adapter'
  },
  GPUTerrainFlowDistance: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Downstream D8 path length, preserving invalid directions and bounded-search failures.',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/terrain-expansion-validation.spec.ts',
    documentation: 'docs/api/gpu-terrain/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPUTerrainPourPointSnap: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Selects the highest eligible flow-accumulation cell within an affine ground distance for each supplied outlet.',
    tests: 'modules/analysis/test/gpu-terrain/pour-point-snap/gpu-terrain-pour-point-snap.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/pour-point-snap/gpu-terrain-pour-point-snap.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUTerrainPourPointSnapProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['unresolvedCount'],
    readback: 'none'
  },
  GPUTerrainWatersheds: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Watershed delineation on one raster tile from D8 flow directions.',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/parity-wp5-watersheds.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainStreamOrder: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Strahler stream order (Strahler 1957) on one raster tile.',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/gpu-terrain-drainage.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainStreamNetwork: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Extracts compact directed reaches between headwaters, confluences and terminals.',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/terrain-expansion-validation.spec.ts',
    documentation: 'docs/api/gpu-terrain/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPUTerrainHeightAboveDrainage: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Height above drainage over D8 or D-infinity fractions (TauDEM vertical average).',
    tests: 'modules/analysis/test/gpu-terrain/hydrology/terrain-dinf-hand.spec.ts',
    documentation: 'docs/api/gpu-terrain/height-above-drainage.md',
    dimensionality: '2d'
  },
  addTerrainStaticInundationRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Computes source-connected or HAND wet extent, depth and validity on one DEM grid.',
    tests:
      'modules/analysis/test/gpu-terrain/static-inundation/gpu-terrain-static-inundation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/static-inundation/gpu-terrain-static-inundation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainStaticInundationProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUTerrainHydrologicIndices: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Flow-accumulation-based terrain indices on one raster tile: specific catchment area.',
    tests:
      'modules/analysis/test/gpu-terrain/hydrology/gpu-terrain-hydrologic-indices.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCatchmentSummary: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Composes sorted basin reductions and pointer-jumped stream profiles.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  GPUTerrainBreach: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Bounded least total excavation-depth path on a step-layered D8 graph, with deterministic simultaneous minimum-elevation edits.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  GPUTerrainDepressionHierarchy: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Stable GPU-sorted sublevel-set merge tree with compressed component roots and linear stage reductions.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d'
  },
  GPUTerrainSpikeRepair: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Repairs +/-1 errors in the high byte of a Terrarium-style elevation encoding, an opt-in port of mt-image `validateTile` without its out-of-range fill.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-decode/gpu-terrain-spike-repair.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainRGBDecode: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Decodes RGB-encoded elevation (Terrarium or Mapbox terrain-RGB) into float32 heights plus uint32 validity.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-decode/terrain-rgb-decode.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainDEMCoregistration: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Aligns congruent DEMs on stable cells with a median vertical shift or optional horizontal, Nuth–Kääb and tilt models.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-processing/terrain-processing.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/terrain-processing/terrain-dem-registration.spec.ts',
      'modules/analysis/test/gpu-terrain/terrain-processing/terrain-dem-registration.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'validity',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'complete',
      'approximation'
    ],
    readback: 'none'
  },
  GPUTerrainDEMDifference: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Integrates thresholded elevation change between aligned DEMs into fill, cut magnitude and signed net volume over one fractional footprint and resolves each band’s calibration.',
    tests: 'modules/analysis/test/gpu-terrain/dem-difference/terrain-dem-difference.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/dem-difference/terrain-dem-difference.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUTerrainDEMDifferenceProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['validity', 'invalidCount', 'complete', 'approximation'],
    readback: 'none'
  },
  GPUTerrainDerivatives: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      "Computes slope, aspect and hillshade with Horn's 3x3 method on orthogonal pixel axes.",
    tests: 'modules/analysis/test/gpu-terrain/terrain-analysis/gpu-terrain-derivatives.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCurvature: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes second-order terrain curvatures (profile, plan, tangential, mean, Gaussian and others) from an elevation raster.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-curvature/terrain-curvature.node.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainRuggedness: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes gdaldem-compatible topographic position index (TPI), terrain ruggedness index (TRI), and roughness over a 3x3 window in one fused kernel.',
    tests: 'modules/analysis/test/gpu-terrain/topographic-position/gpu-terrain-ruggedness.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainVectorRuggedness: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes the vector ruggedness measure (VRM; Sappington, Longshore and Thompson 2007).',
    tests:
      'modules/analysis/test/gpu-terrain/topographic-position/gpu-terrain-vector-ruggedness.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainContours: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Extracts marching-squares contour segments for several elevation levels into bounded buffers.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-analysis/gpu-terrain-contours.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainAdaptiveMesh: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Builds an indexed right-triangle bintree mesh of a square DEM tile with a conservative vertical error bound and certified float32 winding.',
    tests:
      'modules/analysis/test/gpu-terrain/terrain-adaptive-mesh/gpu-terrain-adaptive-mesh.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/terrain-adaptive-mesh/gpu-terrain-adaptive-mesh.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: [
      'count',
      'requiredCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow',
      'complete',
      'validity',
      'approximation',
      'invalidCount',
      'iterationCount'
    ],
    readback: 'none'
  },
  GPUTerrainTopographicPosition: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Multiscale topographic position: TPI over square annuli, deviation from mean elevation (DEV), and the maximum-deviation scale (DEVmax, Lindsay, Cockburn & Russell 2015).',
    tests:
      'modules/analysis/test/gpu-terrain/topographic-position/gpu-terrain-topographic-position.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainWeissLandforms: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Weiss (2001) topographic-position landform classification into ten classes from TPI at a small and a large scale plus slope.',
    tests: 'modules/analysis/test/gpu-terrain/parity-wp5-round8-composites.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUGeomorphons: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Classifies each cell into one of ten landforms with the geomorphon method of Jasiewicz and Stepinski (2013), using the GRASS `r.geomorphon` angle-comparison variants.',
    tests: 'modules/analysis/test/gpu-terrain/geomorphons/gpu-geomorphons.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCriticalPoints: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Classifies every pixel as regular, peak, pit, saddle, boundary or nodata by counting sign changes of the height difference around its ring.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-features/gpu-terrain-critical-points.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainSummits: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Finds DEM summits: pixels that are the highest point of a metric disc and stand out from its boundary ring.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-features/gpu-terrain-summits.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainPeakSnap: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Snaps caller-supplied candidate points (for example catalogue peaks) to the DEM summit near them.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-features/gpu-terrain-peak-snap.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUProfilePeaks: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Local maxima of many 1-D profiles with windowed topographic prominence, parabolic sub-sample refinement and non-maximum suppression.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-features/gpu-profile-peaks.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainViewshed: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Computes a line-of-sight viewshed from one observer over an elevation tile.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-analysis/gpu-terrain-viewshed.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainLineOfSight: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Tests explicit observer-target pairs against an elevation tile.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-analysis/gpu-terrain-line-of-sight.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCumulativeViewshed: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Counts, for every pixel, how many observers see it (the analogue of GDAL `gdal_viewshed` cumulative mode).',
    tests: 'modules/analysis/test/gpu-terrain/parity-wp5-round8-visibility.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCameraRangeImage: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Finds first contact with a continuous bilinear DEM for each strided pinhole camera pixel, producing range, optical-axis depth, eye-relative hits, a sky mask and scalar traversal status.',
    tests: 'modules/analysis/test/gpu-terrain/camera-range-image/camera-range-image.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/camera-range-image/camera-range-image.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'unresolvedCount'],
    readback: 'none'
  },
  GPUPhotoTerrainDrape: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Selects a visible photo per DEM cell, writes gain-corrected linear RGBA with view diagnostics, and fits per-photo RGB gains from declared overlaps.',
    tests: 'modules/analysis/test/gpu-terrain/photo-terrain-drape/photo-terrain-drape.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/photo-terrain-drape/photo-terrain-drape.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUSkylineCameraPose: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Scores a centered pinhole camera grid against a photo skyline and a fixed observer’s DEM horizon. Publishes ranked grid IDs, optional cell scores, and minimum cost per yaw for optional host refinement.',
    tests: 'modules/analysis/test/gpu-terrain/skyline-camera-pose/skyline-camera-pose.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/skyline-camera-pose/skyline-camera-pose.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '3d',
    cardinality: 'mixed',
    status: ['count', 'requiredCount', 'overflow'],
    readback: 'none'
  },
  GPUPointHorizonProfile: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes the skyline (horizon) profile seen from many observers over one terrain window.',
    tests: 'modules/analysis/test/gpu-terrain/point-horizon/gpu-point-horizon-profile.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUPointHorizonVisibility: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      "Classifies targets (peaks, towers, points of interest) as hidden, marginal or visible from observers, and flags those on the skyline, following mt-image's `classifyPeak`.",
    tests: 'modules/analysis/test/gpu-terrain/parity-wp5-round8-visibility.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUViewshedCoveragePlacement: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Selects sites in deterministic greedy order from a packed candidate-target relation and publishes marginal gains, covered weight and redundancy.',
    tests: 'modules/analysis/test/gpu-terrain/sensor-placement/coverage-placement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/sensor-placement/coverage-placement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUViewshedCoveragePlacementProps',
    coordinateModels: ['none'],
    cardinality: 'capacity-bounded',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  addViewshedCoverageMasksRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Runs one terrain viewshed per candidate and packs the visible cells into bitsets.',
    tests: 'modules/analysis/test/gpu-terrain/sensor-placement/coverage-placement.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUViewshedCoverageMasksRecipeProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    status: [],
    readback: 'none'
  },
  GPUVirtualDepthCamera: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Traces one pinhole ray per image pixel through a planar raster of terrain plus optional relative building height.',
    tests:
      'modules/analysis/test/gpu-terrain/virtual-depth-camera/gpu-virtual-depth-camera.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/virtual-depth-camera/gpu-virtual-depth-camera.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUVirtualDepthCameraProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUTerrainNoisePropagation: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Estimates A-weighted sound pressure levels from outdoor point sources or area quadrature with atmospheric absorption, ground attenuation and single-edge screening over terrain and optional barrier heights. Source and receiver altitudes use the DEM. Area mode weights received energies and reports the exact unresolved receiver/element pair count.',
    tests:
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-noise-propagation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-noise-propagation.node.spec.ts',
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-area-noise-propagation.node.spec.ts',
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-area-noise-propagation.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['approximation', 'complete', 'unresolvedCount'],
    readback: 'none'
  },
  GPUTerrainRadioCoverage: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Estimates received power per elevation cell from point transmitters using free-space loss, effective Earth curvature and sampled knife-edge diffraction.',
    tests: 'modules/analysis/test/gpu-terrain/radio-coverage/gpu-terrain-radio-coverage.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/radio-coverage/gpu-terrain-radio-coverage.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['approximation', 'complete'],
    readback: 'none'
  },
  GPUSkyVisibilityDilution: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Counts visible satellites and maps geometric, position, horizontal and vertical dilution of precision from local sky directions and a sampled terrain horizon or DEM.',
    tests: 'modules/analysis/test/gpu-terrain/sky-visibility/sky-visibility-dilution.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/sky-visibility/sky-visibility-dilution.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['approximation'],
    readback: 'none'
  },
  GPUSolarPosition: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes the sun azimuth and altitude for every row of a longitude/latitude column at one per-frame instant, with the NOAA solar calculator formulas evaluated in float32.',
    tests:
      'modules/analysis/test/gpu-terrain/terrain-illumination/parity-wp5-solar-position.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainHorizon: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes horizon-angle maps for `directionCount` azimuth sectors by bounded ray marching, plus sky-view factor.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-terrain-horizon.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainCastShadow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Single-sun terrain cast shadow without a horizon map.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUIncrementalTerrainCastShadow: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Updates a persistent hard-shadow raster after an elevation or validity edit using a conservative reverse-ray footprint and dirty tile dispatch.',
    tests:
      'modules/analysis/test/gpu-terrain/incremental-terrain-cast-shadow/gpu-incremental-terrain-cast-shadow.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/incremental-terrain-cast-shadow/gpu-incremental-terrain-cast-shadow.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUIncrementalTerrainCastShadowProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['validity', 'complete', 'count', 'invalidCount'],
    readback: 'none'
  },
  GPUSolarShadowMask: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Turns a precomputed horizon map and a per-frame sun into soft or hard terrain shadows.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-solar-shadow-mask.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUSolarIrradiance: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Accumulates sun-hours and insolation over a day or date range from a precomputed horizon map.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-solar-irradiance.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d+time'
  },
  GPUMeanRadiantTemperature: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Estimates outdoor mean radiant temperature per cell from illumination and a six-direction balance with optional per-panel terrain and building fractions and surface temperatures.',
    tests:
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature.node.spec.ts',
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/directional-surfaces.node.spec.ts',
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/directional-surfaces.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUMeanRadiantTemperatureProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  addMeanRadiantTemperatureRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Combines a terrain horizon, one of three solar routes and six-direction mean radiant temperature for one weather snapshot, with optional caller-supplied directional surfaces.',
    tests:
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature.node.spec.ts',
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/directional-surfaces.node.spec.ts',
      'modules/analysis/test/gpu-terrain/mean-radiant-temperature/directional-surfaces.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUMeanRadiantTemperatureRecipeProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  addRoofStatisticsRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary: 'Computes dense per-footprint height, ground elevation and roof pitch summaries.',
    tests: 'modules/analysis/test/gpu-terrain/roof-statistics/roof-statistics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/roof-statistics/roof-statistics.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPURoofStatisticsRecipeProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['candidateOverflow', 'invalidInput', 'unresolvedCount', 'complete'],
    readback: 'none'
  },
  addUrbanSurfaceRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Rasterizes footprint heights by cell-center coverage and combines them with a DEM and optional canopy to produce an absolute DSM.',
    tests: 'modules/analysis/test/gpu-terrain/urban-surface/urban-surface.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/urban-surface/urban-surface.node.spec.ts',
      'modules/analysis/test/gpu-terrain/urban-surface/urban-surface-integer-calibration.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'GPUUrbanSurfaceRecipeProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['candidateOverflow', 'complete'],
    readback: 'none'
  },
  addUrbanSunJourneyRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Accumulates sun and shadow hours and irradiance on a resident surface over weighted daylight intervals.',
    tests: 'modules/lenses/test/spatial-analysis-examples/urban-sun-journey.spec.ts',
    additionalTests: [
      'modules/lenses/test/spatial-analysis-examples/urban-sun-journey.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    contract: 'UrbanSunJourneyGraphProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'validity'],
    readback: 'none'
  },
  GPUSimpleLocalRelief: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Simple local relief model (SLRM): the elevation minus its local mean, which removes the large-scale trend and leaves small features such as banks, ditches and mounds.',
    tests: 'modules/analysis/test/gpu-terrain/relief-visualization/gpu-simple-local-relief.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUMultiScaleRelief: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Multi-scale relief model (MSRM): the mean of the differences between consecutive low-pass filtered surfaces.',
    tests: 'modules/analysis/test/gpu-terrain/relief-visualization/gpu-multi-scale-relief.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPULocalDominance: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Local dominance: how much an observer standing on the surface at a fixed height rises above the terrain in a ring of distances, which brings out mounds, banks and pits.',
    tests: 'modules/analysis/test/gpu-terrain/relief-visualization/gpu-local-dominance.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUReliefBlend: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Blends up to five single-band visualizations into one greyscale image, the Visualization for Archaeological Topography (VAT) workflow of Kokalj and Somrak (2019).',
    tests:
      'modules/analysis/test/gpu-terrain/relief-visualization/parity-wp5-relief-blend.parity.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUReliefShading: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Computes a multidirectional hillshade and a Swiss/Imhof-style cartographic relief blend.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-relief-shading.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTextureShading: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      "Leland Brown's texture shading, a fractional Laplacian of order `alpha` (`|f|^alpha` in the frequency domain).",
    tests: 'modules/analysis/test/gpu-terrain/terrain-illumination/gpu-texture-shading.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPUTerrainFlowField: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Terrain-following wind: a uniform horizontal wind deflected by the DEM so it flows around and over relief, ready for the particle-advection and flow-texture contributors.',
    tests: 'modules/analysis/test/gpu-terrain/terrain-flow-field/gpu-terrain-flow-field.spec.ts',
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d'
  },
  GPURasterDiffusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances a persistent planar raster by explicit or implicit diffusion with variable diffusivity, signed forcing and fixed-value or zero-flux boundaries.',
    tests: 'modules/analysis/test/gpu-raster/raster-diffusion/raster-diffusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-diffusion/raster-diffusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-diffusion.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'massConserved'
    ],
    readback: 'none'
  },
  GPUAcousticWaveField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances constant-density acoustic pressure and staggered particle velocity on a 2D raster or orthogonal 3D volume with rigid cells and an optional boundary sponge. Field outputs have one row per cell or voxel. Optional receiver history needs stepCount × receiverCount rows, with at least one row when configured.',
    tests: 'modules/analysis/test/gpu-raster/acoustic-wave/gpu-acoustic-wave-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/acoustic-wave/gpu-acoustic-wave-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/acoustic-wave/acoustic-wave-physics.node.spec.ts',
      'modules/analysis/test/gpu-raster/acoustic-wave/gpu-acoustic-wave-volume.node.spec.ts',
      'modules/analysis/test/gpu-raster/acoustic-wave/gpu-acoustic-wave-volume.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/acoustic-wave-field.md',
    dimensionality: 'mixed',
    cardinality: 'mixed',
    status: [
      'approximation',
      'complete',
      'cursorLimitReached',
      'invalidCount',
      'numericalFailure',
      'propagationLimitReached',
      'stepCount'
    ],
    readback: 'none'
  },
  GPURasterSpectralPoisson: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Directly solves the affine-scaled five-point Poisson or screened Poisson equation on a complete planar raster with periodic, zero-flux or zero-value boundaries.',
    tests: 'modules/analysis/test/gpu-raster/spectral-poisson/gpu-raster-spectral-poisson.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/spectral-poisson/gpu-raster-spectral-poisson.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/spectral-poisson.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPURasterTerrainWind: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Projects depth-integrated wind flux on a periodic metric DEM and publishes layer depth, cell-centered velocity and staggered face discharges.',
    tests: 'modules/analysis/test/gpu-raster/terrain-wind/gpu-raster-terrain-wind.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/terrain-wind/gpu-raster-terrain-wind.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/terrain-wind.md',
    contract: 'GPURasterTerrainWindProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPUViewFactorHits: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Samples cosine-weighted first hits over a stepped elevation raster and emits sparse view factors, escape fractions and reciprocity diagnostics.',
    tests: 'modules/analysis/test/gpu-raster/view-factor-radiosity/view-factor-radiosity.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/view-factor-radiosity/view-factor-radiosity.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/view-factor-radiosity.md',
    contract: 'GPUViewFactorHitsProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPURadiositySolve: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Solves diffuse exchange over certified sparse view factors with GPU-gated Jacobi updates and measures the residual at the returned iterate.',
    tests: 'modules/analysis/test/gpu-raster/view-factor-radiosity/view-factor-radiosity.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/view-factor-radiosity/view-factor-radiosity.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/view-factor-radiosity.md',
    contract: 'GPURadiositySolveProps',
    dimensionality: 'topology',
    coordinateModels: ['none'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'inputIncomplete',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUReactionDiffusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances a persistent two-species Gray–Scott field with forward Euler, optional raster reaction rates and closed mask faces.',
    tests: 'modules/analysis/test/gpu-raster/reaction-diffusion/gpu-reaction-diffusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/reaction-diffusion/gpu-reaction-diffusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['complete', 'invalidCount', 'iterationCount'],
    readback: 'none'
  },
  GPURasterCellularAutomaton: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances a persistent raster of integer states through synchronous outer-totalistic transitions using neighbor sums or counts and optional seeded probabilities.',
    tests: 'modules/analysis/test/gpu-raster/cellular-automaton/raster-cellular-automaton.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/cellular-automaton/raster-cellular-automaton.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['complete', 'invalidCount', 'iterationCount'],
    readback: 'none'
  },
  GPUWaveFunctionCollapse: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Generates tile IDs by alternating parallel arc-consistency sweeps with sequential seeded minimum-entropy observations. Contradictions can trigger a bounded restart.',
    tests: 'modules/analysis/test/gpu-raster/wave-function-collapse/wave-function-collapse.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-function-collapse/wave-function-collapse.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    cardinality: 'source-sized',
    status: [
      'complete',
      'contradiction',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'restartCount'
    ],
    readback: 'none'
  },
  GPUWaveFunctionCollapsePropagation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Revises four-neighbor tile domains with parallel Jacobi sweeps and publishes the latest masks for caller-controlled observations.',
    tests: 'modules/analysis/test/gpu-raster/wave-function-collapse/wave-function-collapse.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-function-collapse/wave-function-collapse.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    cardinality: 'source-sized',
    status: ['complete', 'contradiction', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUNeuralCellularAutomaton: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances persistent continuous raster state with a two-layer neural residual rule, fixed Sobel perception, seeded update masks and alpha-based liveness.',
    tests:
      'modules/analysis/test/gpu-raster/neural-cellular-automaton/neural-cellular-automaton.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/neural-cellular-automaton/neural-cellular-automaton.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['complete', 'iterationCount'],
    readback: 'none'
  },
  GPUPhysarumNetwork: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances a persistent population of planar raster-cell agents that sense, deposit and reinforce a shared diffusing trail.',
    tests: 'modules/analysis/test/gpu-raster/physarum-network/gpu-physarum-network.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/physarum-network/gpu-physarum-network.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/physarum-network.md',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    status: ['converged', 'invalidCount', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUTensorFieldStreetTracing: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Traces separated major and minor streets from planar basis elements and optional terrain, then splits crossings into a weighted undirected network.',
    tests: 'modules/analysis/test/gpu-raster/tensor-street-tracing/tensor-street-tracing.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tensor-street-tracing/tensor-street-tracing.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUTensorFieldStreetTracingProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'uncertainCount',
      'validity',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUStreetParcelExtraction: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Extracts bounded parcels with directed street-edge provenance from a planar noded network.',
    tests:
      'modules/analysis/test/gpu-network/street-parcel-extraction/street-parcel-extraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/street-parcel-extraction/street-parcel-extraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUStreetParcelExtractionProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'inputIncomplete',
      'candidateOverflow',
      'invalidCount',
      'unresolvedCount',
      'complete'
    ],
    readback: 'none'
  },
  GPUStreetParcelSubdivision: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Cuts simple convex street blocks into child pairs with parent and directed street-edge provenance.',
    tests:
      'modules/analysis/test/gpu-network/street-parcel-extraction/street-parcel-subdivision.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-network/street-parcel-extraction/street-parcel-subdivision.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    contract: 'GPUStreetParcelSubdivisionProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'inputIncomplete',
      'candidateOverflow',
      'invalidCount',
      'unresolvedCount',
      'complete'
    ],
    readback: 'none'
  },
  GPURasterArithmetic: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'A small per-cell raster calculator: `op(a * scaleA + offsetA, b * scaleB + offsetB)` then an optional clamp, with the operation chosen per frame.',
    tests: 'modules/analysis/test/gpu-raster/raster-algebra/gpu-raster-local-operations.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterConditional: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Per-cell `where(condition, a, b)` (ArcGIS `Con`, numpy `where`).',
    tests: 'modules/analysis/test/gpu-raster/raster-algebra/gpu-raster-local-operations.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterReclassify: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Reclassifies a float32 raster or column through a per-frame break table.',
    tests: 'modules/analysis/test/gpu-raster/raster-algebra/raster-algebra.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUWeightedOverlay: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Weighted overlay (suitability analysis) of up to 16 float32 rasters.',
    tests: 'modules/analysis/test/gpu-raster/raster-algebra/raster-algebra.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterCellStatistics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Local (per-cell) statistics across a stack of rasters, like ArcGIS "Cell Statistics" or GDAL `gdal_calc` reductions: minimum, maximum, range, sum, mean.',
    tests:
      'modules/analysis/test/gpu-raster/raster-algebra/parity-wp4-cell-statistics-modes.parity.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterBlockCodec: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes independent 4 × 4 blocks with conservative per-block error bounds, or decodes the packed words into values and validity in the original raster order.',
    tests: 'modules/analysis/test/gpu-raster/block-codec/gpu-raster-block-codec.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/block-codec/gpu-raster-block-codec.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations.md',
    contract: 'GPURasterBlockCodecOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPURasterBlockCompressedStatistics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes zonal and focal summaries or bilinear point values directly from raster codec blocks and reports a per-result compression error bound.',
    tests:
      'modules/analysis/test/gpu-raster/block-compressed-statistics/gpu-raster-block-compressed-statistics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/block-compressed-statistics/gpu-raster-block-compressed-statistics.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterBlockCompressedStatisticsOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPURasterWaveletTransform: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Applies reversible two-dimensional CDF 5/3 lifting to a dense sint32 raster and reconstructs the full raster or a coarser level from its subband atlas.',
    tests:
      'modules/analysis/test/gpu-raster/wavelet-transform/gpu-raster-wavelet-transform.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wavelet-transform/gpu-raster-wavelet-transform.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterWaveletTransformProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'overflow'],
    readback: 'none'
  },
  GPURasterTemporalWaveletTransform: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Decomposes a frame-major sint32 raster stack with multilevel integer CDF 5/3 lifting, packing the coarsest approximation before detail bands from coarse to fine, and reconstructs the original frame order from the full stack.',
    tests:
      'modules/analysis/test/gpu-raster/wavelet-transform/gpu-raster-temporal-wavelet-transform.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wavelet-transform/gpu-raster-temporal-wavelet-transform.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterTemporalWaveletTransformProps',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'overflow'],
    readback: 'none'
  },
  GPUAnalysisAwareCodecSelection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Compares downstream statistic or classification results across codec round trips and chooses the smallest payload within tolerance, breaking ties by candidate order. An optional tile core restricts scoring while task evaluation retains the full raster, including its halo.',
    tests: 'modules/analysis/test/gpu-raster/analysis-aware-codec/analysis-aware-codec.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/analysis-aware-codec/analysis-aware-codec.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations.md',
    contract: 'GPUAnalysisAwareCodecSelectionOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    status: ['complete', 'validity', 'approximation'],
    readback: 'none'
  },
  GPURasterNeuralField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits a compact network to jointly valid multiband samples from one raster or aligned frames. The fit records the planar or WGS84 unit-sphere coordinate frame with the weights and, for aligned frames, retains the Int64 time normalization and context for querying one time on a destination grid. The unit-sphere frame requires SIREN.',
    tests: 'modules/analysis/test/gpu-raster/neural-field/gpu-raster-neural-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/neural-field/gpu-raster-neural-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/sphere-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/sphere-field.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/space-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/space-field.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/neural-field.md',
    contract: 'GPURasterNeuralFieldOutput',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPURasterNeuralTileCodec: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes a planar raster band as overlapping int8 tile models, measures source-grid error, and decodes at a chosen resolution or between two slices.',
    tests: 'modules/analysis/test/gpu-raster/neural-tile-codec/neural-tile-codec.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/neural-tile-codec/neural-tile-codec.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/neural-field.md',
    contract: 'GPURasterNeuralTileCodecOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPURepresentationErrorReport: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Measures maximum absolute error, RMSE, PSNR, signed bias, tolerance exceedances and nodata agreement against a co-registered reference. Publishes per-tile rows and a cell-weighted global summary.',
    tests:
      'modules/analysis/test/gpu-raster/representation-error/representation-error-report.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/representation-error/representation-error-report.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/representation-error.md',
    contract: 'GPURepresentationErrorReportOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'complete', 'invalidCount'],
    readback: 'none'
  },
  GPURasterPredictionConfidence: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Publishes class, confidence and ensemble disagreement rasters, with optional reliability bins, calibration scores and a bounded temperature fit.',
    tests:
      'modules/analysis/test/gpu-raster/prediction-confidence/gpu-raster-prediction-confidence.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prediction-confidence/gpu-raster-prediction-confidence.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterPredictionConfidenceOutput',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'validCount', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterGaussianExceedance: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Publishes strict per-cell Gaussian exceedance probabilities from aligned mean and variance estimates and a live threshold.',
    tests: 'modules/analysis/test/gpu-raster/variance-products/variance-products.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/variance-products/variance-products.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterGaussianExceedanceOutput',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'approximation', 'inputIncomplete'],
    readback: 'none'
  },
  GPURasterChangeSignificance: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Publishes signed change, difference variance and unadjusted two-sided Gaussian p-values for aligned epochs.',
    tests: 'modules/analysis/test/gpu-raster/variance-products/variance-products.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/variance-products/variance-products.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterChangeSignificanceOutput',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'approximation', 'inputIncomplete'],
    readback: 'none'
  },
  GPURasterContrastEqualization: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'CLAHE with reflected edge tiles and bilinear tile mappings, or quantized CDF histogram matching.',
    tests:
      'modules/analysis/test/gpu-raster/raster-contrast-equalization/gpu-raster-contrast-equalization.spec.ts',
    documentation: 'docs/api/gpu-raster/contrast-equalization.md',
    dimensionality: '2d'
  },
  GPURasterStretch: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Raster contrast stretch and colormap helper: linear, percentile and histogram-equalization stretches of a float32 raster.',
    tests: 'modules/analysis/test/gpu-raster/raster-stretch/raster-stretch.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterNDWI: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Calibrated `(green - NIR)/(green + NIR)` or `(NIR - SWIR)/(NIR + SWIR)`.',
    tests: 'modules/analysis/test/gpu-raster/gpu-raster-spectral-indices.node.spec.ts',
    documentation: 'docs/api/gpu-raster/spectral-indices.md',
    dimensionality: '2d'
  },
  GPURasterNBR: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Calibrated `(NIR - SWIR2)/(NIR + SWIR2)`; outputs the ratio, not a scaled integer product.',
    tests: 'modules/analysis/test/gpu-raster/gpu-raster-spectral-indices.node.spec.ts',
    documentation: 'docs/api/gpu-raster/spectral-indices.md',
    dimensionality: '2d'
  },
  GPURasterEVI: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Enhanced vegetation index `2.5 * (NIR - red)/(NIR + 6 * red - 7.5 * blue + 1)`.',
    tests: 'modules/analysis/test/gpu-raster/gpu-raster-spectral-indices.node.spec.ts',
    documentation: 'docs/api/gpu-raster/spectral-indices.md',
    dimensionality: '2d'
  },
  GPURasterSAVI: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Soil-adjusted vegetation index `(1 + L) * (NIR - red)/(NIR + red + L)`.',
    tests: 'modules/analysis/test/analysis-core/kernel-audit-coverage-tranche-one.node.spec.ts',
    documentation: 'docs/api/gpu-raster/spectral-indices.md',
    dimensionality: '2d'
  },
  GPURasterQualityMask: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Decodes raw quality flags into a composable keep mask on the input grid.',
    tests: 'modules/analysis/test/gpu-raster/quality-mask/gpu-raster-quality-mask.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/quality-mask/gpu-raster-quality-mask.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/spectral-indices.md',
    contract: 'GPURasterQualityMaskProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['validity', 'invalidInput'],
    readback: 'none'
  },
  GPURasterSpectralUnmixing: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Small QR least squares (up to 256 bands/8 endmembers), or bounded projected-gradient NNLS.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d'
  },
  GPURasterSpectralClassification: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits a mean spectrum per labelled class and classifies complete spectra, including training cells.',
    tests:
      'modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/spectral-classification/gpu-raster-spectral-classification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterSpectralClassificationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPURasterEndmemberDiscovery: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Selects observed spectra from a small candidate tile by seeded greedy simplex growth and bounded best-vertex swaps.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterEndmemberDiscoveryProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'approximation'
    ],
    readback: 'none'
  },
  GPURasterSpectralISRA: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits nonnegative abundances for supplied spectra with bounded per-cell ISRA updates and squared residuals.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterSpectralISRAProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: [],
    readback: 'none'
  },
  GPURasterSpectralNMF: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Learns nonnegative abundances and endmember spectra for a small tile using seeded Euclidean multiplicative updates.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/remote-sensing/spectral-factorization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterSpectralNMFProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['iterationCount', 'converged', 'iterationLimitReached', 'invalidCount'],
    readback: 'none'
  },
  GPURasterPansharpen: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fuses calibrated panchromatic and already-resampled multispectral bands on a common grid.',
    tests: 'modules/analysis/test/gpu-raster/pansharpen/gpu-raster-pansharpen.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/pansharpen/gpu-raster-pansharpen.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterPansharpenProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['validCount'],
    readback: 'none'
  },
  GPURasterDarkObjectCorrection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Subtracts a nonnegative path estimate from a calibrated L1C band using the minimum of caller-selected dark pixels.',
    tests:
      'modules/analysis/test/gpu-raster/dark-object-correction/gpu-raster-dark-object-correction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/dark-object-correction/gpu-raster-dark-object-correction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterDarkObjectCorrectionProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'approximation'],
    readback: 'none'
  },
  GPURasterFocalPairs: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Unweighted focal covariance, Pearson correlation and simple OLS with an intercept.',
    tests: 'modules/analysis/test/gpu-raster/focal-pairs/raster-focal-pairs.node.spec.ts',
    documentation: 'docs/api/gpu-raster/focal-pairs.md',
    dimensionality: '2d'
  },
  GPURasterRankFilter: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Raster-native rank selection.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterTexture: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Local normalized GLCM; natural-log entropy, constant-window correlation 1, empty features NaN.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d'
  },
  GPURasterStructureTensor: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Forms a single-band raster structure tensor from world-space gradients.',
    tests: 'modules/analysis/test/gpu-raster/structure-tensor/gpu-raster-structure-tensor.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/structure-tensor/gpu-raster-structure-tensor.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterStructureTensorProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'mixed',
    status: ['count', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPURasterBackscatter: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Converts a declared calibrated radar band to linear power on its source grid.',
    tests: 'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterBackscatterProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  GPURasterLeeSpeckleFilter: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Applies a masked local Lee filter with caller-supplied relative noise variance.',
    tests: 'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterLeeSpeckleFilterProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  GPUTesseraRadarPack: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Packs co-registered VV, VH and ordinal day into one TESSERA Nano observation stream.',
    tests: 'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPUTesseraRadarPackProps',
    dimensionality: '2d+time',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUGalileoRadarNormalize: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Normalizes one calibrated linear-power band with Galileo Sentinel-1 statistics.',
    tests: 'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/radar-backscatter/radar-backscatter.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPUGalileoRadarNormalizeProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  GPURasterFillNoData: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Bounded, deterministic nodata interpolation on the GPU.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-fill-four-quadrant.node.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterFillProvenance: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fills raster gaps and publishes the original donor count, nearest observed distance, weighted population spread and optional model semivariance.',
    tests: 'modules/analysis/test/gpu-raster/fill-provenance/gpu-raster-fill-provenance.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/fill-provenance/gpu-raster-fill-provenance.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/fill-nodata.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['validity', 'invalidCount'],
    readback: 'none'
  },
  GPURasterReconstruction: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Geodesic reconstruction under an explicit mask, using synchronous bounded GPU rounds.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterFillHoles: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fills background components not connected to the boundary, using the selected background connectivity.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterSkeleton: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Zhang–Suen two-subiteration thinning.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  addRoadExtractionRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts an undirected, length-weighted road network from a probability raster using hysteresis, gap closing and skeleton tracing.',
    tests: 'modules/analysis/test/gpu-raster/road-extraction/road-extraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/road-extraction/road-extraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPURoadExtractionRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'overflow'],
    readback: 'none'
  },
  GPURoadTilePreparation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Reconstructs strong-connected road masks across same-grade tile seams and closes with a two-pass halo.',
    tests: 'modules/analysis/test/gpu-raster/road-extraction/road-tile-preparation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/road-extraction/road-tile-preparation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPURoadTilePreparationProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  addPreparedRoadExtractionRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Traces a prepared road tile into geometry and length-weighted routing CSR, carrying its preparation status.',
    tests: 'modules/analysis/test/gpu-raster/road-extraction/road-tile-preparation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/road-extraction/road-tile-preparation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPUPreparedRoadExtractionRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'overflow'],
    readback: 'none'
  },
  GPURoadEndpointStitching: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Reconciles road networks on halo-free raster tiles using global cell indices and caller-supplied grades, publishing length-weighted routing CSR.',
    tests: 'modules/analysis/test/gpu-raster/road-extraction/road-endpoint-stitching.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/road-extraction/road-endpoint-stitching.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPURoadEndpointStitchingProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'inputIncomplete',
      'iterationLimitReached',
      'overflow',
      'uncertainCount'
    ],
    readback: 'none'
  },
  addRoadExtractionCostMatrix: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Routes over the live nodes of an extracted road network and combines its build certificate with the cost matrix source diagnostics.',
    tests: 'modules/analysis/test/gpu-raster/road-extraction/road-extraction.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPURoadExtractionCostMatrixProps',
    dimensionality: 'topology',
    cardinality: 'capacity-bounded',
    status: ['converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterSkeletonNetwork: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Traces an undirected network from a thinned binary raster, with ordered edge polylines, attachment provenance and bounded spur pruning.',
    tests: 'modules/analysis/test/gpu-raster/skeleton-network/gpu-raster-skeleton-network.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/skeleton-network/gpu-raster-skeleton-network.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion.md',
    contract: 'GPURasterSkeletonNetworkProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  addPhysarumTrailNetworkRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Thresholds a retained or newly deposited Physarum trail and extracts an affine network with edge attachment cells and an aggregate completeness certificate.',
    tests: 'modules/analysis/test/gpu-raster/skeleton-network/physarum-trail-network.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/skeleton-network/physarum-trail-network.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    contract: 'GPUPhysarumTrailNetworkRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPURasterMedialAxis: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Discrete maximal-inscribed-disk centers and their Euclidean radii in pixel units.',
    tests: 'modules/analysis/test/gpu-raster/medial-axis/gpu-raster-medial-axis.node.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterWatershedSegmentation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Marker-controlled raster segmentation with FIFO or scikit-image priority flooding and a rooted minimum-spanning forest.',
    tests: 'modules/analysis/test/geospatial-expansion/watershed-forest.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-watershed/scikit-image-watershed.node.spec.ts',
      'modules/analysis/test/gpu-raster/raster-watershed/scikit-image-watershed.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  addRasterObjectClassificationRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Runs a marker watershed, measures each retained segment, applies a caller-supplied forest, and polygonizes contiguous equal-class cells.',
    tests: 'modules/analysis/test/gpu-raster/object-classification/object-classification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/object-classification/object-classification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterObjectClassificationRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'complete',
      'converged',
      'iterationLimitReached',
      'count',
      'requiredCount',
      'invalidCount',
      'ringCount',
      'requiredRingCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow'
    ],
    readback: 'none'
  },
  GPURasterSuperpixels: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Clusters aligned image features and pixel coordinates with bounded SLIC and optional four-connected splitting. With four-connectivity it can also propagate clamped seed classes across caller-weighted region boundaries and report unresolved regions, invalid inputs and exhaustion.',
    tests: 'modules/analysis/test/gpu-raster/superpixels/superpixels.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/superpixels/superpixels.node.spec.ts',
      'modules/analysis/test/gpu-raster/superpixels/superpixel-refinement.node.spec.ts',
      'modules/analysis/test/gpu-raster/superpixels/superpixel-refinement.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPURasterRegionGraph: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Four-neighbor region adjacency with bounded fixed or adaptive mean-difference merging.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d'
  },
  GPUScalarFieldPersistence: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes zero-dimensional elder-rule persistence pairs and labels each raster cell by a retained birth connected through the same region.',
    tests:
      'modules/analysis/test/gpu-raster/scalar-field-persistence/scalar-field-persistence.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/scalar-field-persistence/scalar-field-persistence.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUSegmentationTopologyCleanup: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Cleans a single raster segmentation by foreground and dual-background H0 persistence.',
    tests:
      'modules/analysis/test/gpu-raster/segmentation-topology-cleanup/segmentation-topology-cleanup.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/segmentation-topology-cleanup/segmentation-topology-cleanup.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUSegmentationTopologyCleanupProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUTiledSegmentationTopologyCleanup: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Reconciles tile-local segmentation instances at evidenced borders and evaluates connectivity and hole repair on the global grid.',
    tests:
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/tiled-segmentation-cleanup.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/tiled-segmentation-cleanup.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUTiledSegmentationTopologyCleanupProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterConnectedComponents: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Labels equal-class components of a categorical raster and publishes a capacity-bounded table of component geometry and optional value statistics.',
    tests:
      'modules/analysis/test/gpu-raster/connected-components/gpu-raster-connected-components.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/connected-components/gpu-raster-connected-components.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPURasterOccupancyFrontiers: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Labels connected regions of observed free cells that touch unknown space in categorical or signed log-odds rasters and optionally scores their retained representatives by counting distinct unknown cells visible along bounded rays.',
    tests: 'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-occupancy-frontiers.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-occupancy-frontiers.node.spec.ts',
      'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-frontier-information-gain.node.spec.ts',
      'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-frontier-information-gain.spec.ts',
      'modules/analysis/test/gpu-raster/occupancy-fusion/occupancy-fusion.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    contract: 'GPURasterOccupancyFrontiersProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: [
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUTileSeamReconciliation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Reconciles equal-class regions across tile edges and corners, optionally gated by neighbour or watershed-equivalence evidence, and publishes minimum global cell IDs.',
    tests:
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/gpu-tile-seam-reconciliation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/gpu-tile-seam-reconciliation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['complete', 'converged', 'inputIncomplete', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterWatershedSeamEvidence: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Converts resolved tile-local watershed labels to caller-supplied global marker identities and forwards a tile completeness certificate.',
    tests:
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/watershed-seam-evidence.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tile-seam-reconciliation/watershed-seam-evidence.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    contract: 'GPURasterWatershedSeamEvidenceProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPURasterPatchMetrics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Per-patch metrics of a dense label raster: area, perimeter and bounding box (the `r.clump` / FRAGSTATS companions to `GPURasterConnectedComponents`).',
    tests: 'modules/analysis/test/gpu-raster/raster-patches/gpu-raster-patches.node.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    dimensionality: '2d'
  },
  GPURasterSieve: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Sieve filter for a dense patch label raster (GDAL `gdal_sieve`, GRASS `r.reclass.area`).',
    tests: 'modules/analysis/test/gpu-raster/raster-patches/gpu-raster-patches.node.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    dimensionality: '2d'
  },
  GPUInstanceDeduplication: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Applies greedy hard or soft non-maximum suppression to scored boxes, or merges tile label instances by overlap-window IoU and reports their union areas.',
    tests: 'modules/analysis/test/gpu-raster/instance-deduplication/instance-deduplication.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/instance-deduplication/instance-deduplication.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-patches.md',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: [
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUDistanceField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes a Euclidean distance transform and nearest-seed allocation (Voronoi zones) on a raster grid, from seed points snapped to cells and/or a seed raster.',
    tests: 'modules/analysis/test/gpu-raster/distance-field/gpu-distance-field.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUWeightedVoronoiField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Assigns affine raster cell centers to weighted planar point seeds, with exact tiled scoring or approximate jump flooding, an optional exclusion mask and a cell count per seed.',
    tests: 'modules/analysis/test/gpu-raster/weighted-voronoi/gpu-weighted-voronoi-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/weighted-voronoi/gpu-weighted-voronoi-field.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['approximation'],
    readback: 'none'
  },
  GPUSignedDistanceField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Samples signed Euclidean distance to polygon ring segments on an affine raster grid using even-odd fill. The target grid fixes each distance and validity allocation at grid.width * grid.height rows, with one additional completeness word.',
    tests:
      'modules/analysis/test/gpu-raster/signed-distance-field/gpu-signed-distance-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/signed-distance-field/gpu-signed-distance-field.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['complete'],
    readback: 'none'
  },
  GPUMeshSignedDistanceField: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Samples signed and unsigned Euclidean distances and winding on a dense metric grid. An optional BVH bounds the unsigned-distance search, and a separate option enables cancellation recovery. Ambiguous signs or exhausted budgets can leave only the available unsigned magnitude.',
    tests:
      'modules/analysis/test/gpu-raster/mesh-signed-distance-field/gpu-mesh-signed-distance-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/mesh-signed-distance-field/gpu-mesh-signed-distance-field.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['complete', 'unresolvedCount', 'iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUCostDistance: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes least-accumulated-cost distance over an 8-connected raster friction surface, with optional back-links, isochrone bands, per-cell settling stamps.',
    tests: 'modules/analysis/test/gpu-raster/cost-distance/gpu-cost-distance.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/cost-distance/cost-distance-repair.spec.ts',
      'modules/analysis/test/gpu-raster/cost-distance/cost-distance-repair.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUCostDistancePath: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts the least-cost path from a target cell back to its source by following the back-links written by GPUCostDistance.',
    tests: 'modules/analysis/test/gpu-raster/cost-distance/gpu-cost-distance.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUSplineTrajectoryFit: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits one bounded planar cubic B-spline with fixed endpoints and reports unresolved clearance intervals.',
    tests: 'modules/analysis/test/gpu-raster/spline-trajectory/gpu-spline-trajectory-fit.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/spline-trajectory/gpu-spline-trajectory-fit.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUSplineTrajectoryFitProps',
    dimensionality: '2d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'unresolvedCount',
      'complete',
      'approximation'
    ],
    readback: 'none'
  },
  GPURasterTravelTime: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates isotropic Eikonal travel times from seed cells on a scalar speed or slowness raster.',
    tests: 'modules/analysis/test/gpu-raster/travel-time/gpu-raster-travel-time.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/travel-time/gpu-raster-travel-time.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['converged', 'iterationLimitReached', 'iterationCount'],
    readback: 'none'
  },
  GPUNearshoreWaves: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances a phase-resolving, depth-integrated nearshore wave field with incident forcing, breaking and wetting and drying.',
    tests: 'modules/analysis/test/gpu-raster/nearshore-waves/nearshore-waves.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/nearshore-waves/nearshore-waves.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/nearshore-waves.md',
    contract: 'GPUNearshoreWavesProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'mixed',
    semantics: 'approximate',
    status: ['unstable'],
    readback: 'none'
  },
  GPUWaveRefraction: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Refracts and shoals one wave train over a bed elevation raster by forward ray tracing with a conservative flux deposit.',
    tests: 'modules/analysis/test/gpu-raster/wave-refraction/wave-refraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-refraction/wave-refraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/wave-refraction.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['iterationLimitReached'],
    readback: 'none'
  },
  GPUWaveBreaking: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Adds the energies of refracted wave trains and applies depth-limited saturation with a breaking fraction.',
    tests: 'modules/analysis/test/gpu-raster/wave-refraction/wave-refraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-refraction/wave-refraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/wave-refraction.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    readback: 'none'
  },
  GPUWaveKinematicBathymetry: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates water depth, wavelength, celerity and direction of the dominant wave per window from two images taken a moment apart.',
    tests: 'modules/analysis/test/gpu-raster/wave-refraction/wave-kinematic-bathymetry.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-refraction/wave-kinematic-bathymetry.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/wave-refraction.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    readback: 'none'
  },
  GPUSurfZoneMetrics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Derives surf-zone saturation, the Iribarren number and the peel angle from unbroken wave height, direction and bed elevation.',
    tests: 'modules/analysis/test/gpu-raster/wave-refraction/surf-zone-metrics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/wave-refraction/surf-zone-metrics.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/wave-refraction.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    readback: 'none'
  },
  GPUCrowdSimulation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advances pedestrians through a shared cost field or per-agent destination fields with shared density-dependent speed and local repulsion.',
    tests: 'modules/analysis/test/gpu-raster/crowd-simulation/crowd-simulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/crowd-simulation/crowd-simulation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUCrowdSimulationProps',
    dimensionality: '2d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'mixed',
    status: [
      'stepCount',
      'invalidCount',
      'unresolvedCount',
      'candidateOverflow',
      'complete',
      'approximation'
    ],
    readback: 'none'
  },
  GPUMPPIController: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Samples bounded planar point trajectories over a cost or clearance raster and publishes a likelihood- and cost-weighted velocity update.',
    tests: 'modules/analysis/test/gpu-raster/mppi-controller/gpu-mppi-controller.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/mppi-controller/gpu-mppi-controller.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUMPPIControllerProps',
    dimensionality: '2d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'mixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount', 'approximation'],
    readback: 'none'
  },
  GPURasterFireSpread: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes wildfire arrival times and incoming spread directions from ignition cells over head-fire rates and elliptical spread shapes.',
    tests: 'modules/analysis/test/gpu-raster/fire-spread/gpu-raster-fire-spread.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/fire-spread/gpu-raster-fire-spread.node.spec.ts',
      'modules/analysis/test/gpu-raster/fire-spread/fire-frontier.spec.ts',
      'modules/analysis/test/gpu-raster/fire-spread/fire-frontier.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'candidateOverflow',
      'converged',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPURasterFireSpreadEnsemble: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Replays a shared wildfire model with independent ignitions and settings and folds per-cell arrival by a deadline.',
    tests: 'modules/analysis/test/gpu-raster/fire-spread/fire-frontier.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/fire-spread/fire-frontier.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterFireSpreadEnsembleProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'validity'
    ],
    readback: 'none'
  },
  GPURasterFireFuel: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Derives head-fire rate and directional ellipse fields from surface fuel load, moisture, midflame wind and terrain slope.',
    tests: 'modules/analysis/test/gpu-raster/fire-spread/gpu-raster-fire-fuel.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/fire-spread/gpu-raster-fire-fuel.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterFireFuelProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPURasterWalkingCost: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Directed 8-connected least-cost movement.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial-expansion/raster-walking-cost-affine.spec.ts',
      'modules/analysis/test/geospatial-expansion/raster-walking-cost-affine.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterToH3: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes fractional projected means or designated containing-pixel samples in original H3 row order, with full, covered and valid area for fractional rows.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/raster-cell-exchange/raster-cell-exchange.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/raster-cell-exchange/raster-cell-exchange.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-cells.md',
    contract: 'GPURasterToH3Props',
    dimensionality: '2d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'candidateOverflow', 'approximation', 'unresolvedCount', 'overflow'],
    readback: 'none'
  },
  GPUH3ToRaster: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Burns intensive values from supplied projected H3 polygons into a target affine raster and reports the original winning row at each pixel center.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/raster-cell-exchange/raster-cell-exchange.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/raster-cell-exchange/raster-cell-exchange.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-cells.md',
    contract: 'GPUH3ToRasterProps',
    dimensionality: '2d',
    coordinateModels: ['planar', 'grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'candidateOverflow', 'unresolvedCount'],
    readback: 'none'
  },
  GPUPolygonRasterization: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scan-converts polygons into a dense zone-ID raster on the GPU, for raster joins (`GPURasterJoin`) and raster zonal statistics (`GPURasterZonalStatistics`).',
    tests:
      'modules/analysis/test/gpu-raster/polygon-rasterization/polygon-rasterization.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUPolygonAttributeBurn: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Burns one polygon attribute per cell from dense zone winners or the maximum over covering polygons, with per-cell validity and whole-band completion.',
    tests: 'modules/analysis/test/gpu-raster/polygon-rasterization/polygon-attribute-burn.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/polygon-rasterization/polygon-attribute-burn.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUPolygonAttributeBurnProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'candidateOverflow'],
    readback: 'none'
  },
  GPURasterJoin: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Approximate polygon aggregation of points (a raster join).',
    tests:
      'modules/analysis/test/gpu-raster/polygon-rasterization/polygon-rasterization.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterZonalStatistics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Reduces a raster band by zone to cellCount, validCount, sum, mean, minimum, maximum and optional dispersion columns. Uses pre-rasterized uint32 zone IDs with an optional sparse dictionary.',
    tests:
      'modules/analysis/test/gpu-raster/raster-zonal-statistics/gpu-raster-zonal-statistics.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterZonalDistribution: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Counts whole raster cells in per-zone histograms and computes the median and most frequent calibrated value for each dense zone ID.',
    tests:
      'modules/analysis/test/gpu-raster/raster-zonal-distribution/gpu-raster-zonal-distribution.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-zonal-distribution/gpu-raster-zonal-distribution.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterZonalDistributionProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'overflow', 'invalidInput', 'inputIncomplete'],
    readback: 'none'
  },
  GPURasterWindowReduction: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Summarizes raw scalar values on one owned raster core.',
    tests: 'modules/analysis/test/gpu-raster/windowed-execution/windowed-execution.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/windowed-execution/raster-window-reduction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterWindowReductionProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  RasterWindowExecution: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Runs a budgeted raster plan using caller-provided I/O and execution.',
    tests: 'modules/analysis/test/gpu-raster/windowed-execution/windowed-execution.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/windowed-execution/windowed-execution.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'RasterWindowExecutionProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete'],
    readback: 'explicit-adapter'
  },
  GPURasterFractionalCoverage: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Exact planar triangle/pixel clipping followed by compact (zone,cell,coverage) tuples.',
    tests:
      'modules/analysis/test/gpu-raster/fractional-zonal-distribution/fractional-coverage-rounding.spec.ts',
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterFractionalZonalStatistics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fractional aggregation with uniform planar, ground geographic/web-mercator or explicit cellAreas units, preserving missing support and incomplete coverage.',
    tests: 'modules/analysis/test/gpu-raster/fractional-cell-size-mode.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-fractional-zonal-statistics-operation.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterFractionalCategoricalStatistics: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Fractional categorical composition using stable, sorted zone/category sums.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/round-two.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/rs02-zoneids.node.spec.ts',
      'modules/analysis/test/gpu-raster/rs02-zoneids.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/fractional-categorical-statistics.md',
    dimensionality: '2d',
    status: ['invalidCount']
  },
  GPURasterFractionalZonalDistribution: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Coverage times observation-weight distribution of calibrated finite raster values.',
    tests:
      'modules/analysis/test/gpu-raster/fractional-zonal-distribution/fractional-zonal-distribution.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/fractional-zonal-distribution/fractional-distribution-release-fixes.node.spec.ts',
      'modules/analysis/test/gpu-raster/fractional-zonal-distribution/fractional-distribution-release-fixes.spec.ts',
      'modules/analysis/test/gpu-raster/fractional-zonal-distribution/fractional-zonal-distribution.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/fractional-zonal-distribution.md',
    dimensionality: '2d'
  },
  GPUIsolines: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Marching-squares isolines of a raster at several levels, as ordered segments and optionally stitched polylines.',
    tests: 'modules/analysis/test/gpu-raster/isolines/gpu-isolines.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUIsobands: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Filled contours (isobands) of a float32 raster with per-frame breaks.',
    tests: 'modules/analysis/test/gpu-raster/isolines/gpu-isobands.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUIsobandRings: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Closed polygon rings of every isoband: shells and holes in GeoArrow layout.',
    tests: 'modules/analysis/test/gpu-raster/isolines/parity-wp4-isoband-rings.parity.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUContourBoxplot: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Ranks raster ensemble iso-regions by set band depth and publishes median and uncertainty masks and per-member topology.',
    tests: 'modules/analysis/test/gpu-raster/contour-boxplot/gpu-contour-boxplot.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/contour-boxplot/gpu-contour-boxplot.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUContourBoxplotOutput',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'validCount'],
    readback: 'none'
  },
  addContourBoxplotVectorRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Traces closed polygons around observed contour boxplot regions and optional difference masks.',
    tests: 'modules/analysis/test/gpu-raster/contour-boxplot/contour-boxplot-vectors.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/contour-boxplot/contour-boxplot-vectors.node.spec.ts',
      'modules/analysis/test/gpu-raster/contour-boxplot/contour-boxplot-vector-entry-formats.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUContourBoxplotVectorRecipeProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'count',
      'requiredCount',
      'ringCount',
      'requiredRingCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow'
    ],
    readback: 'none'
  },
  GPURasterMaskPolygons: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts one polygon per connected class region, with cell-edge shells and holes, class values and exact required counts.',
    tests: 'modules/analysis/test/gpu-raster/mask-polygons/gpu-raster-mask-polygons.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/mask-polygons/gpu-raster-mask-polygons.node.spec.ts',
      'modules/analysis/test/gpu-raster/mask-polygons/mask-polygons-geoarrow.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterMaskPolygonsOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [
      'complete',
      'count',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'requiredVertexCount',
      'ringCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPURasterToPoints: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Compacts valid raster cells into an ascending prefix of source cell rows, native-affine XY and calibrated float32 values.',
    tests: 'modules/analysis/test/gpu-raster/raster-to-points/raster-to-points.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-to-points/raster-to-points.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPURasterToPointsOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow'],
    readback: 'none'
  },
  GPURasterMaskPolygonSimplification: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Simplifies the live planar rings from a class mask with common shared-arc decisions, then publishes closed rings and original feature attributes.',
    tests: 'modules/analysis/test/gpu-raster/mask-polygons/mask-polygon-simplification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/mask-polygons/mask-polygon-simplification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPURasterMaskPolygonSimplificationOutput',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'inputIncomplete',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'requiredVertexCount',
      'ringCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUVolumeIsosurface: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts a bounded indexed isosurface from a regular 3D scalar volume with shared grid-edge vertices, consistent shared-face decisions, and opt-in MC33 interior connectivity.',
    tests: 'modules/analysis/test/gpu-raster/volume-isosurface/gpu-volume-isosurface.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/volume-isosurface/gpu-volume-isosurface.node.spec.ts',
      'modules/analysis/test/gpu-raster/volume-isosurface/gpu-volume-topology.node.spec.ts',
      'modules/analysis/test/gpu-raster/volume-isosurface/gpu-volume-topology.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: [
      'complete',
      'count',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUVolumeGradient: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes a dense metric gradient and stencil validity with one-sided or periodic boundaries on regular Cartesian volumes, with optional finite source-sample extrema and validity per brick.',
    tests: 'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-gradient.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-gradient.node.spec.ts',
      'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-brick-bounds.spec.ts',
      'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-brick-bounds.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUVolumeGradientOutput',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUVolumeVoxelization: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Voxelizes extruded polygons, triangle meshes or points into a packed occupancy mask and a dense uint32 count or binary density volume.',
    tests: 'modules/analysis/test/gpu-raster/voxelization/voxelization.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/voxelization/voxelization.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUVolumeVoxelizationOutput',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['candidateOverflow', 'complete', 'invalidCount'],
    readback: 'none'
  },
  GPUSemanticVoxelFusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fuses first-visible axial depth and aligned class probabilities or features into dense, half-open cubic voxels. Optionally copies supported voxel means onto supplied point rows with source IDs and validity after integration.',
    tests: 'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-fusion.node.spec.ts',
      'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-point-query.spec.ts',
      'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-point-query.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUSemanticVoxelFusionProps',
    dimensionality: '3d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'inputIncomplete', 'invalidCount'],
    readback: 'none'
  },
  GPUDepthTSDFFusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Integrates calibrated depth and optional color into a persistent projective signed-distance volume.',
    tests: 'modules/analysis/test/gpu-raster/depth-tsdf-fusion/depth-tsdf-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-tsdf-fusion/depth-tsdf-fusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-tsdf-fusion.md',
    contract: 'GPUDepthTSDFFusionProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'invalidCount', 'invalidParameters', 'inputIncomplete', 'complete'],
    readback: 'none'
  },
  GPUTSDFESDF: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Computes bounded signed metric distances to observed TSDF edge crossings.',
    tests: 'modules/analysis/test/gpu-raster/depth-tsdf-fusion/depth-tsdf-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-tsdf-fusion/depth-tsdf-fusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-tsdf-fusion.md',
    contract: 'GPUTSDFESDFProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['invalidParameters', 'inputIncomplete', 'approximation', 'complete'],
    readback: 'none'
  },
  GPUBirdsEyeViewFusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fuses calibrated depth and optional class probabilities into a ground-plane occupancy raster.',
    tests: 'modules/analysis/test/gpu-raster/birds-eye-view-fusion/birds-eye-view-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/birds-eye-view-fusion/birds-eye-view-fusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/birds-eye-view-fusion.md',
    contract: 'GPUBirdsEyeViewFusionProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['invalidCount', 'invalidParameters', 'inputIncomplete', 'approximation', 'complete'],
    readback: 'none'
  },
  GPUVolumeOccupancyFusion: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Accumulates free-space and surface-hit evidence from packed ray endpoints into caller-owned dense log odds and validity.',
    tests: 'modules/analysis/test/gpu-raster/occupancy-fusion/occupancy-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/occupancy-fusion/occupancy-fusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUVolumeOccupancyFusionOutput',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'invalidCount', 'invalidParameters'],
    readback: 'none'
  },
  GPUEmptySpaceSkipField: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes exact axis-aligned occupancy distances and optional Chebyshev clearance for raster and voxel segment queries.',
    tests: 'modules/analysis/test/gpu-raster/empty-space-skip/gpu-empty-space-skip-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/empty-space-skip/gpu-empty-space-skip-field.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    status: ['complete'],
    readback: 'none'
  },
  GPUNestedEmptySpaceSkipTraversal: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Finds the first occupied cell along quantized segments through caller-supplied voxel bricks.',
    tests:
      'modules/analysis/test/gpu-raster/empty-space-skip/gpu-nested-empty-space-skip-traversal.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/empty-space-skip/gpu-nested-empty-space-skip-traversal.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUNestedEmptySpaceSkipTraversalOutput',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPULabelSurfaceNets: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts shared indexed interfaces between labels on a regular 3D lattice, with optional cell-constrained smoothing and exact required mesh counts.',
    tests: 'modules/analysis/test/gpu-raster/label-surface-nets/gpu-label-surface-nets.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/label-surface-nets/gpu-label-surface-nets.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/label-surface-nets.md',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: [
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUParticleAdvection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Advects particles through a 2D vector field (wind, currents, flow directions), one frame per encoding, with exact replays.',
    tests:
      'modules/analysis/test/gpu-raster/particle-advection/gpu-particle-advection.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUFlowPathlines: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Traces pathlines, common-time streaklines or paired planar ribbon edges through irregular velocity snapshots, with fixed seed-major history and per-trace diagnostics.',
    tests: 'modules/analysis/test/gpu-raster/flow-pathlines/gpu-flow-pathlines.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/flow-pathlines/gpu-flow-pathlines.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    status: ['approximation'],
    readback: 'none'
  },
  GPUFlowRibbonFrames: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Transports rotation-minimizing tangent, normal and binormal frames along fixed-slot Cartesian trajectories and writes paired 3D ribbon edges with validity and cusp diagnostics.',
    tests: 'modules/analysis/test/gpu-raster/flow-pathlines/gpu-flow-ribbon-frames.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/flow-pathlines/gpu-flow-ribbon-frames.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '3d',
    coordinateModels: ['planar'],
    cardinality: 'fixed-sized',
    status: ['approximation', 'uncertainCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUDifferentiableFieldSampling: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Samples the streamlines/LIC collocated vector field with its existing cell-centre interpolation and returns the derivative in planar position units.',
    tests:
      'modules/analysis/test/gpu-raster/flow-texture/differentiable-field-sampling/differentiable-field-sampling.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/flow-texture/differentiable-field-sampling/differentiable-field-sampling.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    contract: 'GPUDifferentiableFieldSamplingProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPUFlowParameterInverse: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Fits one scalar advection lag to vector observations.',
    tests:
      'modules/analysis/test/gpu-raster/flow-texture/differentiable-field-sampling/differentiable-field-sampling.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/flow-texture/differentiable-field-sampling/differentiable-field-sampling.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    contract: 'GPUFlowParameterInverseProps',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPULagrangianFlowMap: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Integrates a particle per seed through a time-varying planar or internally projected longitude-latitude vector field (two slices, linear in time) for FTLE, connectivity and residence time.',
    tests:
      'modules/analysis/test/gpu-raster/lagrangian-diagnostics/lagrangian-diagnostics-mob06.spec.ts',
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time'
  },
  GPULagrangianVortexBoundaries: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Integrates absolute vorticity deviation along one trajectory per raster cell using a spatial mean for each time slice. Also writes instantaneous deviation and optionally compacts strict interior LAVD maxima.',
    tests: 'modules/analysis/test/gpu-raster/lagrangian-vortex/lagrangian-vortex.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/lagrangian-vortex/lagrangian-vortex.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUResidenceTime: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Measures first exit and cumulative exposure for each masked release cell in a planar flow, with optional backward source attribution. Each output raster has grid.width * grid.height rows.',
    tests: 'modules/analysis/test/gpu-raster/residence-time/gpu-residence-time.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/residence-time/gpu-residence-time.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    status: ['approximation'],
    readback: 'none'
  },
  GPUParticleFootprint: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Traces receptor releases backward through a deterministic planar velocity raster and accumulates particle visits, dwell time, and sensitivity per release. Optional short-map composition adds terminal pixels, a Jacobian and an estimated peak position discrepancy from direct RK2, with direct fallback for rejected queries.',
    tests: 'modules/analysis/test/gpu-raster/particle-footprint/gpu-particle-footprint.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/particle-footprint/gpu-particle-footprint.node.spec.ts',
      'modules/analysis/test/gpu-raster/particle-footprint/gpu-particle-footprint-composition.node.spec.ts',
      'modules/analysis/test/gpu-raster/particle-footprint/gpu-particle-footprint-composition.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    status: [
      'approximation',
      'complete',
      'escapedCount',
      'invalidCount',
      'particleCount',
      'stepCount',
      'uncertainCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUScalarFieldRidges: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Local height-ridge mask and downward curvature of utilization volumes or FTLE, using a 3 by 3 Hessian stencil and a half-open subcell Newton test (Peikert and Sadlo, 2008).',
    tests:
      'modules/analysis/test/gpu-raster/lagrangian-diagnostics/flow-field-extensions-mob06.spec.ts',
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d'
  },
  GPUVectorFieldTopology: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes instantaneous velocity-gradient diagnostics and classifies isolated zeros of a bilinearly interpolated vector raster.',
    tests: 'modules/analysis/test/gpu-raster/vector-field-topology/vector-field-topology.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/vector-field-topology/vector-field-topology.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'overflow', 'requiredCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUTensorFieldEigen: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Decomposes packed symmetric 2×2 or 3×3 tensors or 2D raster structure tensors, with signed eigenvalues, right-handed axes, anisotropy, and convergence per row.',
    tests: 'modules/analysis/test/gpu-raster/tensor-field/gpu-tensor-field-eigen.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tensor-field/gpu-tensor-field-eigen.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    status: ['converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUFiniteTimeLyapunovExponent: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Finite-time Lyapunov exponent of a flow map on a regular seed grid, from the largest eigenvalue of the Cauchy-Green tensor.',
    tests:
      'modules/analysis/test/gpu-raster/lagrangian-diagnostics/lagrangian-diagnostics-mob06.spec.ts',
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    dimensionality: '2d+time'
  },
  GPUVariationalHyperbolicLCS: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Computes Cauchy–Green eigenpairs and a normal ridge condition mask from a planar flow map, traces candidate strainlines from caller seeds, and optionally ranks and deduplicates completed traces by their weakest sampled normal stretch squared.',
    tests: 'modules/analysis/test/gpu-raster/variational-lcs/variational-lcs.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/variational-lcs/variational-lcs.node.spec.ts',
      'modules/analysis/test/gpu-raster/variational-lcs/variational-lcs-ranking.spec.ts',
      'modules/analysis/test/gpu-raster/variational-lcs/variational-lcs-ranking.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/flow-map-and-particle-diagnostics.md',
    contract: 'GPUVariationalHyperbolicLCSProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'unresolvedCount',
      'validity',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUFiniteSizeLyapunovExponent: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Traces five particles from each planar seed through one or two velocity snapshots. Returns the first-passage separation rate and one terminal code per seed.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/finite-size-lyapunov/gpu-finite-size-lyapunov-exponent.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/finite-size-lyapunov/gpu-finite-size-lyapunov-exponent.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/finite-size-lyapunov.md',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    status: [],
    readback: 'none'
  },
  GPULineIntegralConvolution: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Line integral convolution (Cabral and Leedom 1993): a texture that smears white noise along the streamlines of a vector field.',
    tests:
      'modules/analysis/test/gpu-raster/flow-texture/gpu-line-integral-convolution.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUStreamlines: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Evenly spaced streamlines (after Jobard and Lefer 1997) resolved by priority, so the result does not depend on GPU scheduling.',
    tests: 'modules/analysis/test/gpu-raster/flow-texture/gpu-streamlines.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterWindow: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Publishes decoded raster samples, per-band validity and clipped grid geometry in the requested band order.',
    tests: 'modules/analysis/test/gpu-raster/raster-window/raster-window.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/raster-window/raster-window.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterWindowProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPURasterReprojection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Resamples onto a destination grid with nearest, bilinear, Keys cubic or Lanczos-3 interpolation.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-terrain-expansion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-reprojection-window.spec.ts',
      'modules/analysis/test/analysis-core/gpu-resource-counts-reprojection.spec.ts',
      'modules/analysis/test/analysis-core/gpu-resource-counts-reprojection.node.spec.ts',
      'modules/analysis/test/gpu-raster/raster-reprojection-window.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d'
  },
  GPURasterGCPWarp: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits an order-one image-to-ground affine from paired control points and resamples one resident band onto a destination grid.',
    tests: 'modules/analysis/test/gpu-raster/gcp-warp/gcp-warp.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/gcp-warp/gcp-warp.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/expansion.md',
    contract: 'GPURasterGCPWarpProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'mixed',
    topology: 'fixed',
    status: ['validity'],
    readback: 'none'
  },
  GPURasterTileReprojection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Assembles ordered resident tiles on the GPU and resamples onto a destination grid, with optional automatic source-window selection.',
    tests: 'modules/analysis/test/geospatial-expansion/raster-tile-reprojection.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-reprojection-window.spec.ts',
      'modules/analysis/test/gpu-raster/raster-reprojection-window.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/expansion-lenses.md',
    dimensionality: '2d',
    status: ['candidateOverflow']
  },
  GPURPC00BForward: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Evaluates one RPC00B camera per submission and publishes caller-owned tile-local image coordinates and validity.',
    tests: 'modules/analysis/test/gpu-raster/rpc-model/rpc-model.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/rpc-model/rpc-model.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/expansion.md',
    contract: 'GPURPC00BForwardProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPURasterOrthorectification: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Resamples one sensor band onto a WGS84 grid using an RPC00B camera, a bilinear DEM and an optional signed geoid correction.',
    tests: 'modules/analysis/test/gpu-raster/orthorectification/orthorectification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/orthorectification/orthorectification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterOrthorectificationProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  RPC00BTransform: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Uses one immutable RPC00B camera for binary64 geographic and pixel-center point transformations.',
    tests: 'modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'RPC00BTransformProps',
    dimensionality: 'mixed',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity', 'iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  CPURPCGeographicToPixelOperation: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Projects named geographic point rows to tile-relative pixel centers on CPU.',
    tests: 'modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'CPURPCGeographicToPixelOperationProps',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  CPURPCPixelToGeographicOperation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Inverts named pixel-center observations on CPU at one ellipsoidal height per row and reports reprojection residuals and stop reasons.',
    tests: 'modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/rpc-transform/rpc-transform.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'CPURPCPixelToGeographicOperationProps',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity', 'iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterBandCalibration: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Materializes reflectance and canonical validity from one declared native band for direct use by spectral indices or mosaics.',
    tests: 'modules/analysis/test/gpu-raster/band-calibration/gpu-raster-band-calibration.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/band-calibration/gpu-raster-band-calibration.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterBandCalibrationProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['validity', 'invalidCount'],
    readback: 'none'
  },
  addRasterStackAlignmentRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Aligns calibrated measurement bands and exact integer labels on one destination grid before compositing.',
    tests: 'modules/analysis/test/gpu-raster/stack-alignment/stack-alignment.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/stack-alignment/stack-alignment.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterStackAlignmentRecipeProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['invalidCount', 'overflow'],
    readback: 'none'
  },
  GPURasterMosaic: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Composites aligned continuous scenes by priority, quality, date or median, with optional edge feathering and per-band radiometric balancing.',
    tests: 'modules/analysis/test/gpu-raster/raster-mosaic/raster-mosaic.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/raster-mosaic/raster-mosaic.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d',
    cardinality: 'mixed',
    status: ['validity'],
    readback: 'none'
  },
  GPURasterTopographicCorrection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Corrects one reflectance band from local solar incidence and emits signed incidence, corrected reflectance, validity and per-pixel diagnostics.',
    tests:
      'modules/analysis/test/gpu-raster/topographic-correction/gpu-raster-topographic-correction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/topographic-correction/topographic-correction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterTopographicCorrectionProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    status: ['validity', 'invalidParameters'],
    readback: 'none'
  },
  GPURasterExportTiles: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Yields one row-major CPU tile with values, validity, bounds and affine at a time, in pyramid level order.',
    tests: 'modules/analysis/test/gpu-raster/raster-export/gpu-raster-export-tiles.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-export/gpu-raster-export-tiles.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterExportTilesProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: ['validity'],
    readback: 'explicit-adapter'
  },
  GPURasterConservativeRemapping: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Exact rectangle overlap integration, bounded to 256 candidate source cells per destination.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d'
  },
  GPURasterCurvilinearConservativeRemapping: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Remaps planar curvilinear quadrilaterals to a rectilinear grid by overlap area.',
    tests:
      'modules/analysis/test/gpu-raster/remote-sensing/curvilinear-remapping/curvilinear-remapping.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/remote-sensing/curvilinear-remapping/curvilinear-remapping.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterCurvilinearConservativeRemappingProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['candidateOverflow', 'numericalFailure'],
    readback: 'none'
  },
  GPURasterSpectralFilter: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Periodic spectral raster filtering composed from the published GPUFFT2D.',
    tests: 'modules/analysis/test/gpu-raster/spectral-filter/gpu-raster-spectral-filter.spec.ts',
    documentation: 'docs/api/gpu-raster/spectral-filter.md',
    dimensionality: '2d'
  },
  GPURasterRegistration: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Periodic unmasked phase correlation with separable localized upsampled inverse DFT.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d'
  },
  GPURasterDenseDisplacement: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates per-cell pixel and affine-coordinate motion between aligned single-band rasters using pyramidal iterative Lucas–Kanade.',
    tests: 'modules/analysis/test/gpu-raster/dense-displacement/dense-displacement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/dense-displacement/dense-displacement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterDenseDisplacementProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterSimilarityRegistration: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates rotation, scale and translation between rasters and reports residual displacement and error on named tiles.',
    tests:
      'modules/analysis/test/gpu-raster/similarity-registration/similarity-registration.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/similarity-registration/similarity-registration.node.spec.ts',
      'modules/analysis/test/gpu-raster/similarity-registration/registration-pyramid.node.spec.ts',
      'modules/analysis/test/gpu-raster/similarity-registration/registration-pyramid.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterSimilarityRegistrationProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['approximation', 'unresolvedCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterInterferometricCoherence: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Measures clipped-window complex coherence, paired support and optional wrapped phase on a co-registered raster pair.',
    tests:
      'modules/analysis/test/gpu-raster/interferometric-coherence/gpu-raster-interferometric-coherence.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/interferometric-coherence/gpu-raster-interferometric-coherence.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterInterferometricCoherenceProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['validCount', 'validity'],
    readback: 'none'
  },
  GPURasterOpticalFlow: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates two dense displacement components in input pixels between co-registered images using caller-supplied RAFT Small weights.',
    tests: 'modules/analysis/test/gpu-raster/optical-flow/gpu-raster-optical-flow.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/optical-flow/gpu-raster-optical-flow.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/optical-flow.md',
    contract: 'GPURasterOpticalFlowOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterMaskWarp: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Gathers previous-frame instance IDs or probabilities with supplied inverse flow and visibility. It optionally associates warped and current IDs by reciprocal intersection over union on jointly observed pixels.',
    tests: 'modules/analysis/test/gpu-raster/optical-flow/mask-warp/gpu-raster-mask-warp.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/optical-flow/mask-warp/gpu-raster-mask-warp.node.spec.ts',
      'modules/analysis/test/gpu-raster/optical-flow/mask-association/gpu-raster-mask-association.node.spec.ts',
      'modules/analysis/test/gpu-raster/optical-flow/mask-association/gpu-raster-mask-association.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/optical-flow.md',
    contract: 'GPURasterMaskWarpOutput',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPURasterSceneFlow: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Lifts supplied forward flow and calibrated camera-axis depths to metric XYZ displacement on the source grid. An optional paired-depth check distinguishes occluded, outside-image and unobserved rows from valid motion.',
    tests: 'modules/analysis/test/gpu-raster/scene-flow/gpu-raster-scene-flow.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/scene-flow/gpu-raster-scene-flow.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/optical-flow.md',
    contract: 'GPURasterSceneFlowProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUVideoPointTracking: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Tracks query points bidirectionally through an offline RGB clip with caller-supplied BootsTAPIR v2 weights and returns positions and visibility diagnostics for each frame.',
    tests: 'modules/analysis/test/gpu-raster/video-point-tracking/gpu-video-point-tracking.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/video-point-tracking/gpu-video-point-tracking.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/video-point-tracking.md',
    contract: 'GPUVideoPointTrackingOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterMonocularDepth: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates relative inverse depth on the input pixel grid from one RGB image using caller-supplied Depth Anything V2 weights.',
    tests: 'modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/monocular-depth.md',
    contract: 'GPURasterMonocularDepthOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUImageMultiviewDepth: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates relative camera-space depth, confidence and learned camera matrices from RGB views using caller-supplied DA3 Small weights, optionally conditioned on known cameras.',
    tests: 'modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth.node.spec.ts',
      'modules/analysis/test/gpu-raster/multiview-depth/gpu-image-multiview-depth-camera.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/multiview-depth.md',
    contract: 'GPUImageMultiviewDepthOutput',
    dimensionality: 'mixed',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUTwoViewTriangulation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Triangulates matches from the first caller-accepted calibrated pair by midpoint or normalized linear DLT, reports signed depths, parallax and pixel residuals, and compacts eligible sparse seed points.',
    tests:
      'modules/analysis/test/gpu-raster/two-view-triangulation/gpu-two-view-triangulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/two-view-triangulation/gpu-two-view-triangulation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/multiview-depth.md',
    contract: 'GPUTwoViewTriangulationOutput',
    dimensionality: 'mixed',
    cardinality: 'mixed',
    topology: 'fixed',
    status: [
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'converged',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUImagePlaneSweepDepth: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scores calibrated axial depth planes and reports the winning depth, support and ambiguity against nonadjacent planes. Optionally unprojects selected depths to scene XYZ with original reference-pixel lineage and point validity.',
    tests: 'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-depth.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-depth.node.spec.ts',
      'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-points.spec.ts',
      'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-points.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/plane-sweep-depth.md',
    contract: 'GPUImagePlaneSweepDepthOutput',
    dimensionality: 'mixed',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUImageSegmentAnything: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes RGB imagery with caller-supplied MobileSAM weights and reuses the embedding to decode mask logits and predicted IoU for points or a box.',
    tests: 'modules/analysis/test/gpu-raster/segment-anything/gpu-image-segment-anything.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/segment-anything/gpu-image-segment-anything.node.spec.ts',
      'modules/analysis/test/gpu-raster/segment-anything/mobile-sam-review.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUImageSegmentAnythingOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUImageSegmentAnything2: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes RGB imagery with caller-supplied SAM 2.1 Hiera-Tiny weights and reuses the features to decode mask logits and scores for point, box or prior-mask prompts.',
    tests:
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-image-segment-anything-2.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-image-segment-anything-2.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything-2.md',
    contract: 'GPUImageSegmentAnything2Output',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUVideoSegmentAnything2: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Initializes one object mask with a decoder prompt or a supplied binary mask and propagates it from raw SAM 2.1 Hiera-Tiny features and caller weights. Successful frames update an imported spatial memory and pointer bank.',
    tests:
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2.node.spec.ts',
      'modules/analysis/test/gpu-raster/segment-anything-2/sam2-video-review.spec.ts',
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2-binary-mask.spec.ts',
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2-binary-mask.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything-2.md',
    contract: 'GPUVideoSegmentAnything2Output',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'overflow', 'inputIncomplete'],
    readback: 'none'
  },
  GPUObjectPropagation: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Propagates instance labels and updates object boxes using aligned optical flow.',
    tests: 'modules/analysis/test/gpu-raster/object-propagation/gpu-object-propagation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/object-propagation/gpu-object-propagation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/object-propagation.md',
    contract: 'GPUObjectPropagationProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'unresolvedCount'],
    readback: 'none'
  },
  GPUVideoSegmentAnything: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Predicts one object mask per RGB frame using caller-supplied EfficientTAM weights and a persistent spatial memory and object pointer bank. Reverse mode starts at a supplied frame index and tracks at consecutive descending indices.',
    tests:
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.node.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-operation.node.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-operation.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-reverse.node.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-reverse.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/efficienttam-reverse-gather.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUVideoSegmentAnythingOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  addPromptExtractionImageRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Encodes an RGB raster into a persistent MobileSAM embedding for prompt replay.',
    tests: 'modules/analysis/test/gpu-raster/prompt-extraction/prompt-extraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prompt-extraction/prompt-extraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUPromptExtractionImageRecipeProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  addPromptExtractionRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Decodes world-coordinate clicks and a box against a cached embedding and produces a source-grid mask and closed foreground polygons.',
    tests: 'modules/analysis/test/gpu-raster/prompt-extraction/prompt-extraction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prompt-extraction/prompt-extraction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUPromptExtractionRecipeResult',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    status: [
      'approximation',
      'complete',
      'count',
      'requiredCount',
      'ringCount',
      'requiredRingCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow'
    ],
    readback: 'none'
  },
  addInstanceSegmentationRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Decodes caller and detector prompts with MobileSAM, merges masks across overlapping tiles, and polygonizes a common-grid label mosaic with scores and prompt lineage.',
    tests: 'modules/analysis/test/gpu-raster/instance-segmentation/instance-segmentation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/instance-segmentation/instance-segmentation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUInstanceSegmentationRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'complete',
      'invalidCount',
      'candidateOverflow',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'count',
      'requiredCount',
      'ringCount',
      'requiredRingCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow'
    ],
    readback: 'none'
  },
  addRegressionKrigingRecipe: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits an OLS trend and a variogram of its sample residuals, then adds local simple kriging of those residuals at each query.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/regression-kriging/regression-kriging.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/regression-kriging/regression-kriging.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/interpolation-expansion.md',
    contract: 'GPURegressionKrigingRecipeProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['overflow', 'approximation'],
    readback: 'none'
  },
  GPUTinyCLIPEncoder: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Projects a causal text or RGB crop tower into a normalized common-space embedding.',
    tests: 'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUTinyCLIPEncoderProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUTinyCLIPDetectionSelection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scores detector crops against text and compacts matching pixel boxes and object IDs in source order.',
    tests: 'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUTinyCLIPDetectionSelectionProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: ['count', 'requiredCount', 'overflow', 'complete'],
    readback: 'none'
  },
  addTinyCLIPPromptExtractionRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Passes text-selected detector boxes to tiled MobileSAM instance extraction and retains source object identities.',
    tests: 'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prompt-extraction/tinyclip/tinyclip.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/segment-anything.md',
    contract: 'GPUTinyCLIPPromptExtractionRecipeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    status: [
      'complete',
      'invalidCount',
      'candidateOverflow',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'count',
      'requiredCount',
      'ringCount',
      'requiredRingCount',
      'vertexCount',
      'requiredVertexCount',
      'overflow'
    ],
    readback: 'none'
  },
  GPUImageFeatureMatch: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts ranked XFeat keypoints and descriptors, finds bounded mutual cosine matches, and optionally fits an affine transform in pixel coordinates.',
    tests: 'modules/analysis/test/gpu-raster/image-feature-match/gpu-image-feature-match.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-feature-match/gpu-image-feature-match.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-feature-match.md',
    contract: 'GPUImageFeatureMatchOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    status: [
      'complete',
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation'
    ],
    readback: 'none'
  },
  GPUDepthOdometry: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits a rigid relative pose from matched pixels and axial depth and publishes a world-to-camera path.',
    tests: 'modules/analysis/test/gpu-raster/depth-odometry/gpu-depth-odometry.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-odometry/gpu-depth-odometry.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-odometry.md',
    contract: 'GPUDepthOdometryProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    status: ['complete', 'invalidCount', 'inputIncomplete', 'approximation', 'validity'],
    readback: 'none'
  },
  GPUCrossViewPointQuery: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Projects pixels between calibrated views and classifies visibility from metric axial depth.',
    tests:
      'modules/analysis/test/gpu-raster/cross-view-point-query/gpu-cross-view-point-query.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/cross-view-point-query/cross-view-feature-composition.node.spec.ts',
      'modules/analysis/test/gpu-raster/cross-view-point-query/gpu-cross-view-point-query.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/cross-view-point-query.md',
    contract: 'GPUCrossViewPointQueryProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUEpipolarFeatureSearch: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Searches a calibrated epipolar segment for dense-feature correspondences and reports ambiguity.',
    tests:
      'modules/analysis/test/gpu-raster/epipolar-feature-search/gpu-epipolar-feature-search.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/epipolar-feature-search/gpu-epipolar-feature-search.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/epipolar-feature-search.md',
    contract: 'GPUEpipolarFeatureSearchProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPUDepthReprojection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Propagates metric axial depth to the current camera grid and reports age and coverage.',
    tests: 'modules/analysis/test/gpu-raster/depth-reprojection/gpu-depth-reprojection.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-reprojection/gpu-depth-reprojection.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-reprojection.md',
    contract: 'GPUDepthReprojectionProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPUDepthScaleConsistency: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Aligns monocular depth to metric references and smooths log scale over successive frames.',
    tests:
      'modules/analysis/test/gpu-raster/depth-scale-consistency/gpu-depth-scale-consistency.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-scale-consistency/gpu-depth-scale-consistency.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-scale-consistency.md',
    contract: 'GPUDepthScaleConsistencyProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount', 'inputIncomplete', 'approximation'],
    readback: 'none'
  },
  GPUPoseGraphOptimization: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Refines anchored rigid poses against caller-supplied odometry and loop-closure constraints.',
    tests:
      'modules/analysis/test/gpu-raster/pose-graph-optimization/pose-graph-optimization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/pose-graph-optimization/pose-graph-optimization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/pose-graph-optimization.md',
    contract: 'GPUPoseGraphOptimizationProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURigExtrinsicCalibration: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits camera-to-rig transforms jointly from synchronized matches or known target observations.',
    tests:
      'modules/analysis/test/gpu-raster/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/rig-extrinsic-calibration.md',
    contract: 'GPURigExtrinsicCalibrationProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'inputIncomplete', 'iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUKeyframeSelection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Selects keyframes from calibrated tracks and float32 poses, which default to world-to-camera, and publishes source-aligned match flags.',
    tests: 'modules/analysis/test/gpu-raster/keyframe-selection/gpu-keyframe-selection.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/keyframe-selection/gpu-keyframe-selection.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-feature-match.md',
    contract: 'GPUKeyframeSelectionOutput',
    dimensionality: 'mixed',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    status: [
      'complete',
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'approximation'
    ],
    readback: 'none'
  },
  GPULoopPoseCorrespondences: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Gathers absolute-pose inputs from validated frame identities, matches and depth.',
    tests: 'modules/analysis/test/gpu-raster/place-recognition/loop-pose-composition.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/place-recognition/loop-pose-composition.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/place-recognition.md',
    contract: 'GPULoopPoseCorrespondencesProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'validity'],
    readback: 'none'
  },
  GPULoopPoseEdge: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Qualifies a fitted absolute pose and writes a relative measurement for a graph edge.',
    tests: 'modules/analysis/test/gpu-raster/place-recognition/loop-pose-composition.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/place-recognition/loop-pose-composition.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/place-recognition.md',
    contract: 'GPULoopPoseEdgeProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPUPlaceRecognition: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Pools dense patch descriptors and retrieves past keyframe candidates by cosine similarity.',
    tests: 'modules/analysis/test/gpu-raster/place-recognition/gpu-place-recognition.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/place-recognition/gpu-place-recognition.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/place-recognition.md',
    contract: 'GPUPlaceRecognitionProps',
    coordinateModels: ['none'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'complete'],
    readback: 'none'
  },
  GPUImageFeatureMatchLightGlue: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts ALIKED-n16 keypoints and descriptors and finds bounded mutual LightGlue matches with adaptive layer depth and token pruning.',
    tests:
      'modules/analysis/test/gpu-raster/image-feature-match-lightglue/gpu-image-feature-match-lightglue.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-feature-match-lightglue/gpu-image-feature-match-lightglue.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-feature-match.md',
    contract: 'GPUImageFeatureMatchLightGlueOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    status: [
      'complete',
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUImageGeometryEstimate: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates metric depth, camera-space points and normals, and camera field of view from one RGB image using caller-supplied MoGe-2 weights.',
    tests: 'modules/analysis/test/gpu-raster/image-geometry/gpu-image-geometry-estimate.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-geometry/gpu-image-geometry-estimate.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-geometry.md',
    contract: 'GPUImageGeometryEstimateOutput',
    dimensionality: 'mixed',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation', 'converged', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUPointAttributeSample: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Samples axial depth, camera-frame positions, normals and optional range and pair distances.',
    tests:
      'modules/analysis/test/gpu-raster/point-attribute-sample/gpu-point-attribute-sample.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/point-attribute-sample/gpu-point-attribute-sample.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/point-attribute-sample.md',
    contract: 'GPUPointAttributeSampleProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  GPUDepthUnprojection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Lifts depth pixels to local or world points with source-pixel lineage and optional attributes.',
    tests: 'modules/analysis/test/gpu-raster/depth-unprojection/gpu-depth-unprojection.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/depth-unprojection/gpu-depth-unprojection.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/depth-unprojection.md',
    contract: 'GPUDepthUnprojectionProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'approximation', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUPerceptionMetrics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scores aligned depth, normals, points, masks and oriented boxes against reference observations.',
    tests: 'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/perception-metrics.md',
    contract: 'GPUPerceptionMetricsProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validCount', 'validity', 'complete'],
    readback: 'none'
  },
  GPUPerceptionBoxRecordAdapter: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Converts fitted v1 boxes to +Z-up AP3D rows in a caller-declared metric frame.',
    tests: 'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/perception-metrics-adapters.md',
    contract: 'GPUPerceptionBoxRecordAdapterProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  GPUPerceptionLabelMaskStack: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Expands an instance-label raster into instance-major binary mask planes.',
    tests: 'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/perception-metrics/gpu-perception-metrics.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/perception-metrics.md',
    contract: 'GPUPerceptionLabelMaskStackProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    readback: 'none'
  },
  GPUPerceptionMaskLabelStack: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Builds an exclusive label clip from certified per-frame instance masks.',
    tests: 'examples/perception/molmo-reference/track-mask-composition.node.spec.ts',
    documentation: 'docs/api/gpu-raster/perception-metrics.md',
    contract: 'GPUPerceptionMaskLabelStackProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUImageHeightSurface: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Converts supplied nadir regression or posed oblique depth to canopy or building height above ground in metres. Optional relative-depth discovery writes accepted ground-control pairs and an unresolved-ray count.',
    tests: 'modules/analysis/test/gpu-raster/image-height-surface/gpu-image-height-surface.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-height-surface/gpu-image-height-surface.node.spec.ts',
      'modules/analysis/test/gpu-raster/image-height-surface/image-height-control.node.spec.ts',
      'modules/analysis/test/gpu-raster/image-height-surface/image-height-control.spec.ts',
      'modules/analysis/test/gpu-raster/image-height-surface/image-height-control-edge.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-geometry.md',
    contract: 'GPUImageHeightSurfaceOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation', 'unresolvedCount'],
    readback: 'none'
  },
  getGPUImageHeightSurfaceControlParameterValues: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Packs the confidence and inverse-depth thresholds for ground-control discovery.',
    tests:
      'modules/analysis/test/gpu-raster/image-height-surface/image-height-control.node.spec.ts',
    documentation: 'docs/api/gpu-raster/image-geometry.md',
    contract: 'Float32Array',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPURasterSpatialSuperResolution: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Refines one affine raster band using a 3× bilinear baseline and bounded phase residuals while preserving source sample words.',
    tests:
      'modules/analysis/test/gpu-raster/spatial-super-resolution/gpu-raster-spatial-super-resolution.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/spatial-super-resolution/gpu-raster-spatial-super-resolution.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-geometry.md',
    contract: 'GPURasterSpatialSuperResolutionOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUImageDenseFeatures: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes an RGB image into dense ViT patch embeddings and optional pixel embeddings using caller-supplied DINOv3 or DINOv2 weights.',
    tests: 'modules/analysis/test/gpu-raster/image-dense-features/gpu-image-dense-features.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-dense-features/gpu-image-dense-features.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-dense-features.md',
    contract: 'GPUImageDenseFeaturesOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUImageObjectDetection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Runs RF-DETR Nano or Small with caller-supplied weights and publishes a bounded prefix of scored planar boxes with optional row-aligned tile-pixel boxes.',
    tests: 'modules/analysis/test/gpu-raster/object-detection/gpu-image-object-detection.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/object-detection/gpu-image-object-detection.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-dense-features.md',
    contract: 'GPUImageObjectDetectionOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUTextPointing: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Publishes one pixel point per retained detector instance using text matches, exemplar matches or selected phrases.',
    tests: 'modules/analysis/test/gpu-raster/text-pointing/text-pointing.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/text-pointing/text-pointing.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/text-pointing.md',
    contract: 'GPUTextPointingProps',
    dimensionality: '2d',
    coordinateModels: ['grid', 'planar'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'],
    readback: 'none'
  },
  GPUSmolVLM: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Generates token IDs from prepared image tiles and a text prompt with SmolVLM.',
    tests: 'modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/smolvlm.md',
    contract: 'GPUSmolVLMProps',
    coordinateModels: ['grid', 'none'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['count', 'complete', 'converged', 'iterationLimitReached', 'weightMismatch'],
    readback: 'none'
  },
  GPUSmolVLMDecodeStep: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Generates one continuation token using resident SmolVLM decoder state.',
    tests: 'modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/smolvlm/gpu-smolvlm.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/smolvlm.md',
    contract: 'GPUSmolVLMDecodeStepProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['count', 'complete', 'converged', 'iterationLimitReached', 'weightMismatch'],
    readback: 'none'
  },
  GPUFlorence2: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Encodes prepared images and task prompts or runs one Florence-2 decoder step.',
    tests: 'modules/analysis/test/gpu-raster/florence2/gpu-florence2.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/florence2/gpu-florence2.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/florence2.md',
    contract: 'GPUFlorence2Props',
    coordinateModels: ['grid', 'none'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUDFineObjectDetectionHead: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Runs the D-FINE Nano or Small head on caller-supplied decoder tensors, references and weights and publishes a bounded prefix of scored planar boxes with optional row-aligned tile-pixel boxes.',
    tests: 'modules/analysis/test/gpu-raster/object-detection/dfine-head.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/object-detection/dfine-head.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/image-dense-features.md',
    contract: 'GPUDFineObjectDetectionHeadOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUModelTensorInput: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Selects, normalizes, resizes and pads named raster bands into a batch-one tensor with spatial validity.',
    tests: 'modules/analysis/test/gpu-raster/model-tensor/model-tensor.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/model-tensor/model-tensor.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/model-tensor.md',
    contract: 'GPUModelTensorInputOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUVideoFrameTensor: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Converts a sampled video frame to a model-ready tensor and optionally publishes frame identity.',
    tests: 'modules/analysis/test/gpu-raster/video-frame-tensor/gpu-video-frame-tensor.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/video-frame-tensor/gpu-video-frame-tensor.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/video-frame-tensor.md',
    contract: 'GPUVideoFrameTensorProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUSmolVLMFrameTiles: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Prepares resized and normalized local and global SmolVLM tiles from a video frame.',
    tests: 'modules/analysis/test/gpu-raster/video-frame-tensor/smolvlm-frame-tiles.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/video-frame-tensor/prepared-model-views.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/video-frame-tensor.md',
    contract: 'GPUSmolVLMFrameTilesProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUCameraRigFrames: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Selects timestamp-aligned camera frames and publishes a batched model tensor.',
    tests: 'modules/analysis/test/gpu-raster/camera-rig-frames/gpu-camera-rig-frames.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/camera-rig-frames/gpu-camera-rig-frames.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/camera-rig-frames.md',
    contract: 'GPUCameraRigFramesProps',
    dimensionality: 'mixed',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUModelTensorOutput: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Resamples cropped model predictions to their source grid with validity and optional softmax or argmax.',
    tests: 'modules/analysis/test/gpu-raster/model-tensor/model-tensor.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/model-tensor/model-tensor.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/model-tensor.md',
    contract: 'GPUModelTensorOutputOutput',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUModelMaskDecoder: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Maps dense logits to their georeferenced source raster and publishes ranked classes, probabilities and confidence-thresholded labels.',
    tests: 'modules/analysis/test/gpu-raster/mask-decode/gpu-model-mask-decoder.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/mask-decode/gpu-model-mask-means.spec.ts',
      'modules/analysis/test/gpu-raster/mask-decode/gpu-model-mask-means.node.spec.ts',
      'modules/analysis/test/gpu-raster/mask-decode/gpu-model-mask-decoder.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/model-tensor.md',
    contract: 'GPUModelMaskDecoderOutput',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUTiledInference: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Runs a caller-supplied dense model on overlapping tiles and stitches a same-grid prediction window using a bounded set of reusable tile buffers.',
    tests: 'modules/analysis/test/gpu-raster/tiled-inference/gpu-tiled-inference.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tiled-inference/gpu-tiled-inference.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPUTiledInferenceOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPURasterCloudMask: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Classifies aligned red, green and near-infrared bands with caller-supplied OmniCloudMask V2–V4 weights and publishes window-sized class labels and probabilities.',
    tests: 'modules/analysis/test/gpu-raster/cloud-mask/gpu-raster-cloud-mask.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/cloud-mask/gpu-raster-cloud-mask.node.spec.ts',
      'modules/analysis/test/gpu-raster/cloud-mask/cloud-mask-deep-model.spec.ts',
      'modules/analysis/test/gpu-raster/cloud-mask/cloud-mask-normalization.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    contract: 'GPURasterCloudMaskOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUImageSkyline: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits a classical sky color model to an RGBA8 photo and traces a bounded Viterbi boundary, publishing the sky mask and subpixel rows with confidence.',
    tests: 'modules/analysis/test/gpu-raster/image-skyline/gpu-image-skyline.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-skyline/gpu-image-skyline.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-skyline.md',
    contract: 'GPUImageSkylineOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: [
      'complete',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'approximation'
    ],
    readback: 'none'
  },
  GPUImageSkySegmentation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Estimates sky probability from an RGBA8 photo using caller-supplied Rigi U²-Net-P weights, applies RGB-guided refinement and extracts one skyline crossing per column.',
    tests: 'modules/analysis/test/gpu-raster/sky-segmentation/gpu-image-sky-segmentation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/sky-segmentation/sky-segmentation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/sky-segmentation.md',
    contract: 'GPUImageSkySegmentationOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPURasterGuidedFilter: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Filters a float32 raster with clipped local regressions over one co-registered grayscale guide or three RGB guide bands.',
    tests: 'modules/analysis/test/gpu-raster/sky-segmentation/gpu-image-sky-segmentation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/sky-segmentation/sky-segmentation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/sky-segmentation.md',
    contract: 'GPURasterGuidedFilterOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUImageHazeFit: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Fits RGB airlight and extinction from aligned linear RGB and range rasters, then inverts the aerial-perspective model to recover an image on the input grid.',
    tests: 'modules/analysis/test/gpu-raster/image-haze-fit/gpu-image-haze-fit.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/image-haze-fit/gpu-image-haze-fit.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/image-haze-fit.md',
    contract: 'GPUImageHazeFitOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPURasterExtremaPyramid: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Builds a min/max pyramid ("maximum mipmap", Tevs, Ihrke and Seidel 2008) of a raster band.',
    tests: 'modules/analysis/test/gpu-raster/raster-pyramid/raster-pyramid.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterSampling: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Samples a float32 raster at points ("extract raster values to points").',
    tests: 'modules/analysis/test/gpu-raster/raster-sampling/gpu-raster-sampling.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPURasterProfile: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Elevation profiles: samples a raster along polylines at a per-frame spacing.',
    tests: 'modules/analysis/test/gpu-raster/raster-sampling/gpu-raster-profile.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
  },
  GPUChangeDetection: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Per-cell change detection over a dense stack of raster time slices.',
    tests: 'modules/analysis/test/gpu-raster/change-detection/gpu-change-detection.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d+time'
  },
  GPURasterTemporal: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Composites write one row per cell; SG writes cellCount*sliceCount rows.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d+time'
  },
  GPURasterSeasonalBreak: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Offline single-harmonic trend plus at most one level shift.',
    tests: 'modules/analysis/test/gpu-raster/remote-sensing/remote-sensing.node.spec.ts',
    documentation: 'docs/api/gpu-raster/remote-sensing.md',
    dimensionality: '2d+time'
  },
  GPUTesseraNanoEncoder: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes one annual Sentinel-2 and Sentinel-1 history per co-registered pixel into a 128-component vector using caller-supplied Nano weights.',
    tests: 'modules/analysis/test/gpu-raster/tessera-encoder/gpu-tessera-nano-encoder.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/tessera-encoder/gpu-tessera-nano-encoder.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPUTesseraNanoEncoderOutput',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['invalidCount'],
    readback: 'none'
  },
  GPURasterGalileoEncoder: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes normalized sensor groups and acquisitions into patch vectors and optional pixel vectors with caller-supplied Galileo Nano or Tiny weights.',
    tests: 'modules/analysis/test/gpu-raster/galileo-encoder/gpu-raster-galileo-encoder.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/galileo-encoder/gpu-raster-galileo-encoder.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPURasterGalileoEncoderOutput',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPURasterPrithviEncoder: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Encodes co-registered HLS acquisitions into 192 features per acquisition per patch, with optional time and WGS84 location conditioning.',
    tests: 'modules/analysis/test/gpu-raster/prithvi-encoder/gpu-raster-prithvi-encoder.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/prithvi-encoder/gpu-raster-prithvi-encoder.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPURasterPrithviEncoderOutput',
    dimensionality: '2d+time',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete'],
    readback: 'none'
  },
  GPUFourierNeuralOperator: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Evaluates a Fourier neural operator with supplied weights and publishes predictions in the input affine and row order.',
    tests:
      'modules/analysis/test/gpu-raster/fourier-neural-operator/gpu-fourier-neural-operator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/fourier-neural-operator/gpu-fourier-neural-operator.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPUFourierNeuralOperatorOutput',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPURasterEmbeddingDequantize: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Decodes AlphaEarth int8, TESSERA per-pixel scaled int8 and IEEE float16 embedding rasters.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingQuantize: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Encodes float32 embedding rasters as packed AlphaEarth int8 with pixel-wide NoData.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/emb01-embedding-codecs.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embedding-codecs.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingSimilarity: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Cosine or dot similarity of every pixel to up to 64 query vectors, best query and threshold mask.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingNearestPixels: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Exact top-k most similar pixels per query by cosine, on the published similarity search.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingChange: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Year-to-year cosine, angle and change-vector length of two embedding rasters.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingChangeClassifier: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Classifies changes in paired embedding rasters with caller weights, a bounded centroid fit or a cosine-Otsu baseline.',
    tests:
      'modules/analysis/test/gpu-raster/embedding-change-classifier/embedding-change-classifier.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/embedding-change-classifier/embedding-change-classifier.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['validity', 'complete', 'approximation'],
    readback: 'none'
  },
  GPURasterEmbeddingTrajectory: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Measures annual embedding cosine similarity and angular paths per raster pixel.',
    tests: 'modules/analysis/test/gpu-raster/embedding-trajectory/embedding-trajectory.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/embedding-trajectory/embedding-trajectory.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['validity'],
    readback: 'none'
  },
  GPURasterEmbeddingKMeans: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'K-means of an embedding raster on the published high-dimensional k-means.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingKNearestClassifier: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Brute-force k-nearest-neighbour classification of an embedding raster against a labelled set.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPUEmbeddingFewShotClassifier: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Classifies an embedding raster from editable world-coordinate labels and ranks unlabelled pixels by classification margin.',
    tests: 'modules/analysis/test/gpu-raster/few-shot-classifier/few-shot-classifier.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/few-shot-classifier/few-shot-classifier.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPUEmbeddingFewShotClassifierOutput',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['candidateOverflow', 'complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPURasterEmbeddingLinearProbe: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Softmax inference of a host-trained linear probe on an embedding raster.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingHead: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Applies a linear or ReLU head to an embedding raster for classification or regression, with optional full-batch Adam fitting on labelled pixels.',
    tests: 'modules/analysis/test/gpu-raster/embedding-head/gpu-raster-embedding-head.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/embedding-head/gpu-raster-embedding-head.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    contract: 'GPURasterEmbeddingHeadProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    status: ['complete', 'converged', 'invalidCount', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPURasterTrainingSamples: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Extracts a reproducible, capped stratified sample without replacement in each spatial fold.',
    tests: 'modules/analysis/test/gpu-raster/training-samples/gpu-raster-training-samples.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/training-samples/gpu-raster-training-samples.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/training-samples.md',
    contract: 'GPURasterTrainingSamplesProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'complete'],
    readback: 'none'
  },
  GPURasterTrainingFold: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Projects the supplied block training mask onto sampled rows.',
    tests: 'modules/analysis/test/gpu-raster/training-samples/gpu-raster-training-samples.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/training-samples/gpu-raster-training-samples.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/training-samples.md',
    contract: 'GPURasterTrainingFoldProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    readback: 'none'
  },
  GPURasterEmbeddingCovariance: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Mean vector and sample covariance of an embedding raster, the GPU half of PCA.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingAnomaly: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Per-pixel Mahalanobis distance from a Gaussian reference or distance to the nearest labelled embedding.',
    tests: 'modules/analysis/test/gpu-raster/embedding-anomaly/embedding-anomaly.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/embedding-anomaly/embedding-anomaly.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: ['validity', 'notPositiveDefinite'],
    readback: 'none'
  },
  GPURasterEmbeddingProjection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Projection of an embedding raster on principal components with an optional RGB stretch.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingZoneMean: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Coverage-weighted mean embedding vector per zone, renormalized to unit length.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterEmbeddingPyramidLevel: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Embedding overview from decoded vectors, quantized vectors or previous-level aggregation sums/counts, preserving original support and publishing optional unnormalized vector sums.',
    tests: 'modules/analysis/test/gpu-raster/raster-embeddings/rts03-embedding-rasters.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-embeddings.md',
    dimensionality: '2d'
  },
  GPURasterStreamingAccumulator: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Accumulates per-cell, per-slot counts, fixed-point sums and moments in chunks of at most 256 slices per dispatch. Slots can come from caller-defined acquisition-date intervals. Stream encoding headroom defaults to 2^24 slices; valid-observation counts saturate at 2^32 - 1 per cell and slot, with optional sticky loss evidence in state.status until reset.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/tc07-streaming-accumulator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterRollingMean: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Trailing rolling mean over a chunked raster stream, using a slice count or an elapsed-duration window.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts06-climate-indices.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterWhittakerSmoother: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Weighted Whittaker smoother and gap filling on regular or irregular dates with fixed robust reweighting.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts02-whittaker-hants.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterHANTS: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Harmonic time-series fit with bounded reject-and-refit of outliers on irregular dates.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts02-whittaker-hants.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterTemporalResample: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Linear interpolation of irregular observations onto a regular time grid.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts02-whittaker-hants.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterMedoidComposite: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Medoid composite per cell: the real observation with the smallest sum of distances to the others, with its source slice.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts05-compositing.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterGeometricMedianComposite: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Geometric median composite per cell by a fixed number of Weiszfeld iterations over all bands.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts05-compositing.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterBestAvailablePixel: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Best-available-pixel composite: highest day-of-year, year and cloud-distance score per cell.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts05-compositing.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterPhenologyMetrics: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Up to two seasons per cell from amplitude threshold crossings on a smoothed curve: start, end, peak, slopes, integral.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts05-compositing.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterStandardizedIndexCalibration: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Streaming per-slot gamma or log-logistic fit by the APP method for SPI and SPEI.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts06-climate-indices.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterStandardizedIndex: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'SPI and SPEI of a chunk from a streamed calibration fit, clipped to plus or minus 8.21.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts06-climate-indices.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterClimateRunAccumulator: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Streaming spell lengths, exceedance counts and degree days per cell.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts06-climate-indices.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPURasterHarmonicRegression: {
    package: `${PACKAGE}/raster-analysis`,
    summary: 'Trend and harmonic least squares per cell on an irregular date axis.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts04-change-monitoring.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-change-monitoring.md',
    dimensionality: '2d+time'
  },
  GPURasterCOLDMonitor: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Simplified multi-band COLD monitor (ordinary least squares, no Tmask) on an irregular date axis.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts04-change-monitoring.spec.ts',
    documentation: 'docs/api/gpu-raster/raster-change-monitoring.md',
    dimensionality: '2d+time'
  },
  GPURasterBFASTMonitor: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'BFAST Monitor: fits fixed history or a bounded BIC-selected historical suffix and detects the first OLS-MOSUM crossing on irregular dates. Optional asymptotic p-values require a fixed-history intercept-only fit.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts04-change-monitoring.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/bfast/bfast.spec.ts',
      'modules/analysis/test/gpu-raster/bfast/bfast.node.spec.ts',
      'modules/analysis/test/gpu-raster/bfast/bfast-stable-history.node.spec.ts',
      'modules/analysis/test/gpu-raster/bfast/bfast-stable-history.spec.ts',
      'modules/analysis/test/gpu-raster/bfast/bfast-fixed-history-baseline.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-change-monitoring.md',
    dimensionality: '2d+time'
  },
  GPURasterBFASTBreakpoints: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Finds multiple retrospective breaks in a short irregular-date raster history by fitting per-segment regressions and selecting the break count by BIC.',
    tests: 'modules/analysis/test/gpu-raster/bfast/bfast.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/bfast/bfast.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/raster-change-monitoring.md',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    status: ['validity'],
    readback: 'none'
  },
  GPURasterSnapshotCovariance: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Area-weighted temporal Gram matrix for EOF analysis by the method of snapshots, with optional normalized acquisition-time weights.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts07-snapshot-eof.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-eof-analysis.md',
    dimensionality: '2d+time'
  },
  GPURasterEOFProjection: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Spatial EOF maps from the temporal modes of the CPU eigendecomposition, using the same acquisition dates as the dated Gram matrix.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts07-snapshot-eof.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-eof-analysis.md',
    dimensionality: '2d+time'
  },
  GPURasterLaggedCorrelation: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Pairwise-complete Pearson correlation of each cell with a reference index at slice lags or exact elapsed tick offsets.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/rts07-snapshot-eof.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-eof-analysis.md',
    dimensionality: '2d+time'
  },
  GPURasterClimateAnomaly: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Climatology and anomalies from the streaming accumulator state, with optional dates mapped to the same calendar slots as accumulation.',
    tests: 'modules/analysis/test/gpu-raster/raster-time-series/tc07-streaming-accumulator.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.spec.ts',
      'modules/analysis/test/gpu-raster/raster-time-series/rs06-dates.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    dimensionality: '2d+time'
  },
  GPUColumnQuantiles: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Exact quantiles of a float32 column by GPU radix selection, plus a per-frame percentile-range filter mask, with no readback and no sort.',
    tests: 'modules/analysis/test/gpu-dataframe/column-classification/gpu-column-quantiles.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-dataframe/column-classification/exact-classification-ranks.node.spec.ts',
      'modules/analysis/test/gpu-dataframe/column-classification/exact-classification-ranks.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUClassBreaks: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Computes choropleth class breaks of one column on the GPU every frame, with no readback: equal interval, quantile, standard deviation, head/tail, box plot.',
    tests:
      'modules/analysis/test/gpu-dataframe/column-classification/gpu-class-breaks.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-dataframe/column-classification/exact-classification-ranks.node.spec.ts',
      'modules/analysis/test/gpu-dataframe/column-classification/exact-classification-ranks.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    cardinality: 'capacity-bounded'
  },
  GPUColorScale: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Applies a colour scale to a column on the GPU, with the scale type, domain, and palette all per-frame data, so switching them never rebuilds or recompiles the graph.',
    tests: 'modules/analysis/test/gpu-dataframe/column-classification/gpu-color-scale.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUBivariateClassification: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Classifies two columns into an `n x n` bivariate class grid and colours each row from a bivariate palette, optionally fading by a third variable (value-by-alpha).',
    tests:
      'modules/analysis/test/gpu-dataframe/column-classification/gpu-bivariate-classification.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUScalarScale: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Native-style, source-aligned scalar mapping with no source readback or row compaction.',
    tests:
      'modules/analysis/test/gpu-dataframe/column-classification/gpu-scalar-scale.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUVariableStandardization: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Named standardization recipes composed from shared GPUReduction and elementwise passes.',
    tests:
      'modules/analysis/test/gpu-dataframe/variable-standardization/gpu-variable-standardization.node.spec.ts',
    documentation: 'docs/api/variable-standardization.md'
  },
  GPUGroupStatistics: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Groups rows by a 32- or 64-bit key and computes statistics per group and column entirely on the GPU, into a capacity-bounded table with ascending keys.',
    tests: 'modules/analysis/test/gpu-dataframe/group-statistics/gpu-group-statistics.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUMinimumCountSuppression: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Publishes aligned aggregate values only when the distinct contributing-person count meets the requested minimum.',
    tests:
      'modules/analysis/test/dataframe/disclosure-control/gpu-minimum-count-suppression.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/disclosure-control/gpu-minimum-count-suppression.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUMinimumCountSuppressionProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount', 'overflow'],
    readback: 'none'
  },
  GPUProgressiveAggregation: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Refines full-population counts, sums, means and fixed-bin histograms from ordered batches of a uniform random permutation, with simultaneous error bounds for totals and available means.',
    tests:
      'modules/analysis/test/dataframe/progressive-aggregation/gpu-progressive-aggregation.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/progressive-aggregation/gpu-progressive-aggregation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUProgressiveAggregationProps',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete', 'approximation', 'invalidCount'],
    readback: 'none'
  },
  GPUProgressiveDensity: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes cellwise census intervals and coverage for rectangular point counts or bounded nonnegative integer sums over ordered batches.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/gpu-progressive-density.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/gpu-progressive-density.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-density.md',
    contract: 'GPUProgressiveDensityProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'approximation', 'invalidCount'],
    readback: 'none'
  },
  GPUEnsembleFold: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Folds aligned raster or column scenarios into persistent per-cell moments, exceedance counts and histograms, then publishes statistics on demand.',
    tests: 'modules/analysis/test/dataframe/ensemble-fold/gpu-ensemble-fold.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/ensemble-fold/gpu-ensemble-fold.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    cardinality: 'source-sized',
    deterministic: true,
    status: ['complete', 'approximation', 'iterationCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPULocalRegressionPrediction: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Predicts responses at separate query locations using GWR or MGWR, or at query locations and times using fixed or adaptive GTWR.',
    tests:
      'modules/analysis/test/dataframe/spatial-regression-capabilities/spatial-regression-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/spatial-regression-capabilities/spatial-regression-capabilities.node.spec.ts',
      'modules/analysis/test/dataframe/spatial-regression-capabilities/local-regression-prediction-operation.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/gtwr-prediction.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/gtwr-prediction.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPULocalRegressionPredictionProps',
    dimensionality: 'mixed',
    coordinateModels: ['planar', 'spherical'],
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['approximation', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUSpatialLaggedRegression: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits SLX, spatial Durbin or spatial Durbin error regression with selected spatially lagged predictors.',
    tests:
      'modules/analysis/test/dataframe/spatial-regression-capabilities/spatial-regression-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/spatial-regression-capabilities/spatial-regression-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPUSpatialLaggedRegressionProps',
    dimensionality: 'topology',
    coordinateModels: ['none'],
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['converged'],
    readback: 'none'
  },
  GPUGlobalPoissonGLM: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits one log-link Poisson count model with an implicit intercept and optional log-exposure offsets.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/global-glm/global-poisson-glm.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/global-glm/global-poisson-glm.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPUGlobalPoissonGLMProps',
    coordinateModels: ['none'],
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: [
      'validCount',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'validity'
    ],
    readback: 'none'
  },
  GPUSpatialDurbinImpacts: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Computes average direct, indirect and total effects per original predictor from a spatial Durbin fit and its weights moments.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/spatial-durbin-impacts.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/spatial-durbin-impacts.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPUSpatialDurbinImpactsProps',
    dimensionality: 'topology',
    coordinateModels: ['topological'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation'],
    readback: 'none'
  },
  GPUEnsembleReliability: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Verifies a member-major ensemble against matched observations with rank, spread–skill, CRPS and exceedance calibration diagnostics.',
    tests: 'modules/analysis/test/dataframe/ensemble-reliability/gpu-ensemble-reliability.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/ensemble-reliability/gpu-ensemble-reliability.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUEnsembleReliabilityProps',
    cardinality: 'mixed',
    deterministic: true,
    status: ['complete', 'approximation', 'invalidCount', 'validCount', 'verdict'],
    readback: 'none'
  },
  GPUSpatialInteractionGLM: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fits count regressions to supplied origin–destination cells and reports Fisher standard errors.',
    tests:
      'modules/analysis/test/dataframe/spatial-interaction/gpu-spatial-interaction-glm.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/spatial-interaction/gpu-spatial-interaction-glm.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUSpatialInteractionGLMProps',
    cardinality: 'mixed',
    deterministic: true,
    status: ['validCount', 'invalidCount', 'iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUKeyLookup: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Looks up each left row in a right table by key, entirely on the GPU.',
    tests: 'modules/analysis/test/gpu-dataframe/key-join/key-join.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUAsOfJoin: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Finds the last eligible right row at or before each left time. Eligible right rows must be sorted within each group. Float32 relative ticks and signed Int64 words use exact encoded-time tolerance comparisons.',
    tests: 'modules/analysis/test/gpu-dataframe/asof-join/gpu-asof-join.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-dataframe/asof-join/gpu-asof-join.node.spec.ts'],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUAsOfJoinProps',
    coordinateModels: ['none'],
    topology: 'fixed',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['count'],
    readback: 'none'
  },
  GPUIntervalOverlapJoin: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Joins half-open signed Int64 intervals from two unsorted tables and writes a bounded, deterministic prefix of original row pairs.',
    tests: 'modules/analysis/test/dataframe/interval-overlap/gpu-interval-overlap-join.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/interval-overlap/gpu-interval-overlap-join.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUIntervalOverlapJoinProps',
    coordinateModels: ['none'],
    topology: 'fixed',
    cardinality: 'capacity-bounded',
    semantics: 'exact',
    deterministic: true,
    status: [
      'complete',
      'count',
      'emptyCount',
      'invalidCount',
      'maskedCount',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUPartitionWindows: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Adds rank with gaps, lag, lead and a once-rounded inclusive ROWS total over an unsorted partitioned table, returning each result in original row order.',
    tests: 'modules/analysis/test/dataframe/partition-windows/gpu-partition-windows.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/partition-windows/gpu-partition-windows.node.spec.ts',
      'modules/analysis/test/dataframe/partition-windows/partition-windows-duckdb.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUPartitionWindowsProps',
    coordinateModels: ['none'],
    topology: 'fixed',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['count'],
    readback: 'none'
  },
  GPUEmbeddingMixture: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fits a diagonal Gaussian mixture to packed embedding rows with float32 expectation–maximization with a scalar output.validity.',
    tests: 'modules/analysis/test/dataframe/embedding-mixture/embedding-mixture.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/embedding-mixture/embedding-mixture.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUEmbeddingMixtureProps',
    coordinateModels: ['none'],
    topology: 'fixed',
    cardinality: 'fixed-sized',
    semantics: 'model-based',
    deterministic: true,
    status: [
      'validity',
      'invalidCount',
      'emptyComponentCount',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUColumnProfile: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fused per-column statistics panel, recomputed on the GPU every frame: count, null count, minimum, maximum, sum, mean.',
    tests: 'modules/analysis/test/gpu-dataframe/column-profile/gpu-column-profile.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUCompositeScore: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      "Builds a composite indicator score per row from several indicator columns, as in CARTO's composite-indicator procedures and ArcGIS index builders.",
    tests:
      'modules/analysis/test/gpu-dataframe/composite-indicators/gpu-composite-score.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUColumnCorrelation: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Computes Pearson correlations and valid observation counts on each column pair.',
    tests: 'modules/analysis/test/dataframe/column-components/column-components.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/column-components/column-components.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUColumnCorrelationProps',
    coordinateModels: ['none'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPUColumnPCA: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fits principal components on complete-case sample covariance and publishes row-aligned scores.',
    tests: 'modules/analysis/test/dataframe/column-components/column-components.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/column-components/column-components.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUColumnPCAProps',
    coordinateModels: ['none'],
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'validCount',
      'validity',
      'complete',
      'converged',
      'iterationLimitReached',
      'iterationCount'
    ],
    readback: 'none'
  },
  GPUParetoRanking: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Ranks bounded candidate sets into non-dominated fronts and measures crowding, dominance and weighted winner sensitivity.',
    tests: 'modules/analysis/test/dataframe/pareto-ranking/gpu-pareto-ranking.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/pareto-ranking/gpu-pareto-ranking.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUParetoRankingProps',
    cardinality: 'mixed',
    topology: 'fixed',
    deterministic: true,
    status: [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'unresolvedCount',
      'invalidCount'
    ],
    readback: 'none'
  },
  GPUAreaAdjustedAccuracy: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Estimates joint area proportions, reference class areas and overall accuracy for independent simple random samples within strata.',
    tests:
      'modules/analysis/test/dataframe/area-adjusted-accuracy/gpu-area-adjusted-accuracy.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/area-adjusted-accuracy/gpu-area-adjusted-accuracy.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUAreaAdjustedAccuracyProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity', 'complete', 'invalidCount', 'inputIncomplete', 'approximation'],
    readback: 'none'
  },
  CPUPairwiseResistanceOperation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Computes effective resistance for the strict upper triangle of focal rows using a binary64 grounded-Laplacian solve on CPU.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/landscape-ecology.md',
    contract: 'PairwiseResistanceOperationProps',
    cardinality: 'mixed',
    topology: 'fixed',
    deterministic: true,
    status: ['complete', 'invalidCount', 'unresolvedCount', 'iterationLimitReached'],
    readback: 'none'
  },
  CPUResistanceConnectivityOperation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Solves one grounded conductance-network pair on CPU and publishes voltages, signed currents and legacy packed diagnostics.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.node.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/landscape-ecology.md',
    contract: 'ResistanceConnectivityOperationProps',
    cardinality: 'mixed',
    topology: 'fixed',
    deterministic: true,
    readback: 'none'
  },
  GPUSegregationChange: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Decomposes changes in global or local segregation indices across four aligned population tables, with optional paired or pooled unit permutations or bounded fixed-margin person allocation.',
    tests: 'modules/analysis/test/dataframe/segregation-change/gpu-segregation-change.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/segregation-change/gpu-segregation-change.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/segregation/person-allocation.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/segregation/person-allocation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/landscape-ecology.md',
    contract: 'GPUSegregationChangeProps',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['complete', 'approximation'],
    readback: 'none'
  },
  GPUSegregationCounterfactualTables: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Maps average percentile ranks to linear quantiles in both directions between two aligned, two-group population tables.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/segregation-counterfactual-stage.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/urban-ecology/segregation-counterfactual-stage.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/landscape-ecology.md',
    contract: 'GPUSegregationCounterfactualTablesProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPUSparseRankMarkov: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary: 'Counts observed adjacent-period rank transitions as exact integers in CSR order.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/distribution-dynamics/sparse-rank-markov.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/distribution-dynamics/sparse-rank-markov.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/coverage-statistics.md',
    contract: 'GPUSparseRankMarkovProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow'],
    readback: 'none'
  },
  GPUSensitivityIndices: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Estimates first-order and total-order Sobol indices with optional bootstrap intervals or Morris elementary effects for each model response column.',
    tests: 'modules/analysis/test/dataframe/sensitivity-indices/gpu-sensitivity-indices.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/sensitivity-indices/gpu-sensitivity-indices.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUSensitivityIndicesProps',
    cardinality: 'mixed',
    topology: 'fixed',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUInequality: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Per-zone income inequality indices from a column of non-negative values: Gini, Theil T and L, Atkinson, Hoover, Palma, the Lorenz curve.',
    tests: 'modules/analysis/test/gpu-dataframe/composite-indicators/gpu-inequality.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
  },
  GPUCalendarBuckets: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Decodes epoch timestamps into calendar columns such as year, month, day, hour and weekday.',
    tests: 'modules/analysis/test/gpu-dataframe/calendar-buckets/gpu-calendar-buckets.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUTemporalReduction: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Reduces timestamped rows into per-(cell, coarse time bucket) minimum, maximum, first, last, and validCount.',
    tests: 'modules/analysis/test/gpu-dataframe/temporal-reduction/gpu-temporal-reduction.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  addStationStackRecipe: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Pivots unordered station observations onto a declared fixed period axis, with optional trailing rolling means in dense and source-row order.',
    tests: 'modules/analysis/test/dataframe/station-stack/gpu-station-stack.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/station-stack/gpu-station-stack.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/raster-time-series.md',
    contract: 'GPUStationStackProps',
    dimensionality: '2d+time',
    topology: 'fixed',
    cardinality: 'mixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['invalidCount', 'validity'],
    readback: 'none'
  },
  GPUStationStackLagDifference: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Computes period lag and signed difference within each station of a dense stack.',
    tests: 'modules/analysis/test/dataframe/station-stack/gpu-station-stack.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/station-stack/gpu-station-stack.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUStationStackLagDifferenceProps',
    dimensionality: '2d+time',
    topology: 'fixed',
    cardinality: 'source-sized',
    semantics: 'approximate',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPUStationStackToRows: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Gathers an aligned dense station-stack result onto the original table rows.',
    tests: 'modules/analysis/test/dataframe/station-stack/gpu-station-stack.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/station-stack/gpu-station-stack.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUStationStackToRowsProps',
    dimensionality: '2d+time',
    topology: 'fixed',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPUTimeWindowFilter: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Filters timestamped rows or time intervals against a per-frame time window.',
    tests:
      'modules/analysis/test/gpu-dataframe/time-window-filter/gpu-time-window-filter-int64.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUStreamingWindowAggregation: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Maintains grouped counts and extrema with exact Int32 aggregates or once-rounded Float32 sums and sums of squares over an inclusive Int64 time window.',
    tests:
      'modules/analysis/test/dataframe/streaming-window/gpu-streaming-window-aggregation.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/streaming-window/gpu-streaming-window-aggregation.node.spec.ts',
      'modules/analysis/test/gpu-dataframe/streaming-window-float/gpu-streaming-window-float.spec.ts',
      'modules/analysis/test/gpu-dataframe/streaming-window-float/gpu-streaming-window-float.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    contract: 'GPUStreamingWindowAggregationProps',
    dimensionality: '2d+time',
    topology: 'fixed',
    cardinality: 'fixed-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'candidateOverflow', 'validity', 'sumOverflow', 'invalidCount'],
    readback: 'none'
  },
  GPUCubeLayoutTranspose: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Moves a dense cell by period cube between cell-major and period-major layouts, bit for bit.',
    tests: 'modules/analysis/test/gpu-dataframe/cube-layout/gpu-cube-layout-transpose.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUPeriodIndex: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Maps Int64 timestamps to calendar or fixed-width period indices from an origin, exactly in integer arithmetic.',
    tests: 'modules/analysis/test/gpu-dataframe/period-index/gpu-period-index.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUTimeWordsRelative: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Converts Int64 time words to float32 offsets from an origin, taking the difference exactly before rounding.',
    tests:
      'modules/analysis/test/gpu-dataframe/time-words-relative/gpu-time-words-relative.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUValueCube: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Dense cell by period cube of validCount, sum and mean of a value column, in the cell-major layout of the hot spot cube.',
    tests: 'modules/analysis/test/gpu-dataframe/value-cube/gpu-value-cube.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUCellPeriodKeys: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Packs a 64-bit H3, S2 or Quadbin cell key and a period index into one group key for GPUGroupStatistics, rejecting cells too fine for the period bits.',
    tests: 'modules/analysis/test/gpu-dataframe/value-cube/gpu-cell-period-keys.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUVariogram: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Empirical semivariogram (gstat `variogram`, scikit-gstat `Variogram`) of planar point values, optionally directional.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-variogram.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary: 'Profiles a Gaussian spatial-error model with independent unit random intercepts.',
    tests:
      'modules/analysis/test/dataframe/spatial-panel-error/spatial-panel-error-random-effects.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/spatial-panel-error/spatial-panel-error-random-effects.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'approximation', 'validity'],
    readback: 'none'
  },
  GPUDynamicSpatialPanelRegression: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits temporal and spatial response lags in a balanced panel by first-difference 2SLS with explicit instruments and optional entity-clustered CR0 covariance.',
    tests: 'modules/analysis/test/dataframe/spatial-panel-error/dynamic-panel.spec.ts',
    additionalTests: [
      'modules/analysis/test/dataframe/spatial-panel-error/dynamic-panel.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-regression.md',
    contract: 'GPUDynamicSpatialPanelRegressionProps',
    dimensionality: 'topology',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPUSpatialSyntheticControl: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits a donor-weighted counterfactual with exhaustive in-space placebos or estimates direct and spillover effects with clustered standard errors.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/synthetic-control/spatial-causal.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/synthetic-control/spatial-causal.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/coverage-statistics.md',
    contract: 'GPUSpatialSyntheticControlProps',
    dimensionality: 'topology',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'inputIncomplete',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUSpatialInterferenceSensitivity: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Refits spillover difference-in-differences across supplied exposure mappings and reports effects, cluster uncertainty and exposure support for each fit.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/synthetic-control/interference-sensitivity.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/synthetic-control/interference-sensitivity.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/coverage-statistics.md',
    contract: 'GPUSpatialInterferenceSensitivityProps',
    dimensionality: 'topology',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['complete', 'inputIncomplete', 'invalidCount', 'validity'],
    readback: 'none'
  },
  GPUCoregionalizationFit: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Goulard–Voltz weighted least squares with PSD projection for supplied local co-kriging structures.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/coregionalization-fit.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/coregionalization-fit/extended-coregionalization-fit.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/coregionalization-fit/extended-coregionalization-fit.node.spec.ts'
    ],
    documentation: 'docs/api/dataframe-analysis/coregionalization-fit.md'
  },
  GPUVariogramModelFit: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Constrained nugget/sill fitting over a log-range ladder and golden-section refinement, entirely on GPU.',
    tests:
      'modules/analysis/test/gpu-dataframe/pair-statistics/variogram-model-fit-parallel.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUCrossVariogram: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Deterministic GPU pair accumulation of (x_i-x_j)(y_i-y_j)/2.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/geospatial-expansion.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUSpaceTimeVariogram: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Empirical space-time semivariogram on the indexed pair histogram: signed `sum (x_i-x_j)(y_i-y_j) / (2 N)` per bin.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-space-time-variogram.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d+time'
  },
  GPUSpatialCorrelogram: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      "Global Moran's I at a ladder of distance bands (spatial correlogram), with analytic z-scores.",
    tests:
      'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-spatial-correlogram.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPURipley: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      "Ripley's K, Besag's L and the annulus pair-correlation function of a planar point pattern in a rectangle or prepared polygon window (spatstat `Kest`, `Lest`, `pcf`).",
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-ripley.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPURipleyEnvelope: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: "Monte Carlo complete-spatial-randomness (CSR) envelopes of Ripley's K.",
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-ripley-envelope.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPURipleyDistanceFunctions: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      "Ripley's distance functions of a planar point pattern: the nearest-neighbor function G, the empty-space function F and J.",
    tests:
      'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-ripley-distance-functions.node.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUPointPatternIndices: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Clark-Evans nearest-neighbor index and quadrat-count dispersion in a planar rectangle or prepared polygon window. The shared grid finds exact nearest neighbors within the inclusive float32 squared-distance ceiling of 3.0e38.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/gpu-point-pattern-indices.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUMarkedPointStatistics: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary: 'Cross-type K/L, inhomogeneous K and annular pair/mark correlation on a rectangle.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-regression/geospatial-expansion.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md',
    dimensionality: '2d'
  },
  GPUSpaceTimeKFunction: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Space-time K, pair correlation, Diggle D and local (LISTA) statistics of a space-time point pattern in a rectangle and time interval, on the indexed pair histogram with isotropic edge weights.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/space-time-k-function.spec.ts',
    documentation: 'docs/api/gpu-spatial-analysis/space-time-density-and-k-function.md',
    dimensionality: '2d+time'
  },
  GPUSpaceTimeDiggleTest: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Diggle, Chetwynd, Haggkvist and Morris (1995) Monte Carlo test for space-time interaction: the sum of D(u, v) over the grid of distance and time classes, compared with random relabellings of the event times.',
    tests: 'modules/analysis/test/gpu-dataframe/pair-statistics/space-time-diggle-test.spec.ts',
    documentation: 'docs/api/gpu-spatial-analysis/space-time-density-and-k-function.md',
    dimensionality: '2d+time'
  },
  LASPointCloud: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Prepares one contiguous batch of decoded LAS rows for Cartesian point-cloud analysis.',
    tests: 'modules/analysis/test/gpu-pointcloud/las-columns/las-point-cloud.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/las-columns/las-point-cloud.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'LASPointCloudOptions',
    dimensionality: '3d',
    cardinality: 'source-sized',
    readback: 'none'
  },
  GPUPointCloudNeighborhoods: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Exact 3D radius neighborhoods with all-pairs or caller-bounded sorted-grid search, observable truncation and up to 256 retained neighbors in cooperative-wide mode.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-neighborhoods-cooperative.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.spec.ts',
      'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.node.spec.ts',
      'modules/analysis/test/gpu-pointcloud/pointcloud-grid-endpoint.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudFeatures: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Centered 3D covariance and bounded symmetric Jacobi eigensolve on GPU neighborhoods.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-analysis.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudNormalOrientation: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Propagates normal signs along an angular forest of supplied neighbors and optional Euclidean tree edges or builds a bounded 3D Euclidean forest from point positions.',
    tests: 'modules/analysis/test/gpu-pointcloud/normal-orientation/normal-orientation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/normal-orientation/normal-orientation.node.spec.ts',
      'modules/analysis/test/gpu-pointcloud/normal-orientation/indexed-normal-orientation.spec.ts',
      'modules/analysis/test/gpu-pointcloud/normal-orientation/indexed-normal-orientation.node.spec.ts',
      'modules/analysis/test/gpu-pointcloud/normal-orientation/automatic-normal-forest.spec.ts',
      'modules/analysis/test/gpu-pointcloud/normal-orientation/automatic-normal-forest.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'source-sized',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'candidateOverflow',
      'inputIncomplete'
    ],
    readback: 'none'
  },
  GPUPointCloudPlaneSegmentation: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Ranks seeded three-point plane proposals by support and residual and emits capacity-bounded inlier rows and one plane.',
    tests:
      'modules/analysis/test/gpu-pointcloud/plane-segmentation/gpu-pointcloud-plane-segmentation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/plane-segmentation/gpu-pointcloud-plane-segmentation.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudPlaneSegmentationProps',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'mixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'validity',
      'count',
      'requiredCount',
      'overflow',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation'
    ],
    readback: 'none'
  },
  GPUObjectBoxes3D: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Fits gravity-aligned oriented boxes to instance labels and a camera-frame point map.',
    tests: 'modules/analysis/test/gpu-pointcloud/object-boxes-3d/gpu-object-boxes-3d.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/object-boxes-3d/gpu-object-boxes-3d.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/object-boxes-3d.md',
    contract: 'GPUObjectBoxes3DProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  GPUObjectBoxTransform: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Transforms oriented box records to a common frame and optionally merges associated boxes.',
    tests:
      'modules/analysis/test/gpu-pointcloud/object-box-transform/gpu-object-box-transform.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/object-box-transform/gpu-object-box-transform.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/object-box-transform.md',
    contract: 'GPUObjectBoxTransformProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'approximation'],
    readback: 'none'
  },
  GPUObjectRelations: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Computes ordered pair relations, solid-box distances, ranked neighbors and center-ray visibility.',
    tests: 'modules/analysis/test/gpu-pointcloud/object-relations/gpu-object-relations.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/object-relations/gpu-object-relations.node.spec.ts',
      'modules/analysis/test/gpu-pointcloud/object-relations/object-relations-composition.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/object-relations.md',
    contract: 'GPUObjectRelationsProps',
    dimensionality: '3d',
    coordinateModels: ['local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUObjectTracks3D: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Lifts aligned labels and tracked queries through clip geometry and estimates 3D positions and velocities.',
    tests: 'modules/analysis/test/gpu-pointcloud/object-tracks-3d/gpu-object-tracks-3d.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/object-tracks-3d/gpu-object-tracks-3d.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/object-tracks-3d.md',
    contract: 'GPUObjectTracks3DProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUPointTrackPixelCentres: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Converts packed image-track coordinates from pixel edges to pixel centres.',
    tests: 'examples/perception/molmo-reference/track-mask-composition.node.spec.ts',
    documentation: 'docs/api/pointcloud-analysis/object-tracks-3d.md',
    contract: 'GPUPointTrackPixelCentresProps',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    readback: 'none'
  },
  GPUMultiCameraAssociation: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Associates detections from calibrated cameras and updates persistent cross-camera track IDs.',
    tests:
      'modules/analysis/test/gpu-pointcloud/multi-camera-association/gpu-multi-camera-association.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/multi-camera-association/gpu-multi-camera-association.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis/multi-camera-association.md',
    contract: 'GPUMultiCameraAssociationProps',
    dimensionality: '3d',
    coordinateModels: ['grid', 'local-cartesian'],
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'unresolvedCount',
      'iterationLimitReached',
      'complete',
      'converged',
      'candidateOverflow'
    ],
    readback: 'none'
  },
  GPUPointCloudStatisticalFilter: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Classifies mean neighbor distances using a resident population cutoff or one shared cutoff across owned query partitions.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/statistical-filter/partitioned-threshold.spec.ts',
      'modules/analysis/test/gpu-pointcloud/statistical-filter/partitioned-threshold.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudGround: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Bounded progressive morphological filter; a square-window PMF, not SMRF equivalence.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-analysis.node.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudSMRF: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Simple morphological filtering following the PDAL 2.8.4 SMRF stages: diamond openings, low outliers, optional net cuts.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-smrf.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudClothGround: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Estimates a ground surface from inverted cell minima and publishes source-row ground labels, validity and sweep status.',
    tests: 'modules/analysis/test/gpu-pointcloud/cloth-ground/cloth-ground.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/cloth-ground/cloth-ground.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudClothGroundProps',
    dimensionality: '3d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    status: ['complete', 'converged', 'iterationCount', 'iterationLimitReached', 'approximation'],
    readback: 'none'
  },
  GPUPointCloudRuleClassification: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Applies inclusive building and vegetation rules to source-aligned lidar evidence and distinguishes valid unknowns from withheld labels.',
    tests:
      'modules/analysis/test/gpu-pointcloud/rule-classification/gpu-pointcloud-rule-classification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/rule-classification/gpu-pointcloud-rule-classification.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudRuleClassificationProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount', 'inputIncomplete'],
    readback: 'none'
  },
  addPointCloudRuleClassificationRecipe: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Compares rule predictions with source-aligned references, combining LAS vegetation codes in a separate evaluation column and retaining stage diagnostics.',
    tests:
      'modules/analysis/test/gpu-pointcloud/rule-classification/gpu-pointcloud-rule-classification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/rule-classification/gpu-pointcloud-rule-classification.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudRuleClassificationRecipeProps',
    dimensionality: '3d',
    cardinality: 'mixed',
    topology: 'fixed',
    status: [
      'complete',
      'invalidCount',
      'inputIncomplete',
      'count',
      'requiredCount',
      'overflow',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation'
    ],
    readback: 'none'
  },
  GPUPointCloudSurfaces: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Sorts and reduces classified points to per-cell terrain minima and surface maxima, then publishes canopy and coverage without interpolation or datum conversion.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/operation-forms/pointcloud-surfaces-operation.node.spec.ts',
      'modules/analysis/test/gpu-pointcloud/operation-forms/pointcloud-surfaces-operation.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    readback: 'none'
  },
  addPointCloudTreeCrownsRecipe: {
    package: `${PACKAGE}/gpu-terrain`,
    summary:
      'Builds a masked canopy from classified point returns, floods four-connected crowns from local summits, and publishes raster labels, source-order labels and a compact tree table.',
    tests: 'modules/analysis/test/gpu-pointcloud/tree-crowns/tree-crowns.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-pointcloud/tree-crowns/tree-crowns.node.spec.ts'],
    documentation: 'docs/api/gpu-terrain/terrain-processing.md',
    contract: 'GPUPointCloudTreeCrownsRecipeProps',
    dimensionality: '3d',
    cardinality: 'mixed',
    topology: 'fixed',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'iterationLimitReached',
      'count',
      'requiredCount',
      'overflow'
    ],
    readback: 'none'
  },
  GPUPointCloudCoverageValidity: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Converts point-cloud coverage to aligned 2D validity masks. Surface uses mask 1 and terrain uses mask 2. Canopy requires ground with overflow mask 4 clear.',
    tests: 'modules/analysis/test/gpu-pointcloud/pointcloud-coverage-validity-w3.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '2d'
  },
  GPUPointCloudHeight: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Computes height above ground using the containing cell, bilinear sampling or inverse-distance weighting, preserving negative heights.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/height-extreme.spec.ts',
      'modules/analysis/test/gpu-pointcloud/height-extreme.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudGroundHeight: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Computes signed height over scattered ground in a common planar frame with optional bilinear geoid correction.',
    tests: 'modules/analysis/test/gpu-pointcloud/ground-interpolation/ground-height.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/ground-interpolation/ground-height.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'source-sized',
    deterministic: true,
    readback: 'none'
  },
  GPUPointCloudCoordinateViews: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Splits packed XYZ into row-aligned packed XY, local elevations, independent validity and source rows in the original frame.',
    tests:
      'modules/analysis/test/gpu-pointcloud/coordinate-views/gpu-pointcloud-coordinate-views.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/coordinate-views/gpu-pointcloud-coordinate-views.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudCoordinateViewsProps',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'source-sized',
    semantics: 'exact',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUPointCloudRasterize: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Rasterizes a selected point dimension as count, minimum, maximum, mean, population standard deviation and inverse-distance-weighted value.',
    tests: 'modules/analysis/test/gpu-pointcloud/rasterize/gpu-pointcloud-rasterize.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/rasterize/gpu-pointcloud-rasterize.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  COPCPointCloudPages: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Pages caller-selected COPC nodes into bounded LAS columns with stable node ordinals and a common XYZ origin.',
    tests: 'modules/analysis/test/gpu-pointcloud/copc-pages/copc-pages.node.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'COPCPointCloudPagesProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  GPUCOPCPageOctree: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Builds an independent additive luma.gl octree from one immutable COPC page.',
    tests: 'modules/analysis/test/gpu-pointcloud/copc-pages/copc-pages.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-pointcloud/copc-pages/copc-pages.node.spec.ts'],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUCOPCPageOctreeProps',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'capacity-bounded',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete', 'approximation'],
    readback: 'none'
  },
  GPUPointCloudPlotMetrics: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Reduces prepared cell bins or overlapping polygon memberships to dense height, cover, density and return metrics.',
    tests: 'modules/analysis/test/gpu-pointcloud/plot-metrics/gpu-pointcloud-plot-metrics.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/plot-metrics/gpu-pointcloud-plot-metrics.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    contract: 'GPUPointCloudPlotMetricsProps',
    coordinateModels: ['none'],
    topology: 'fixed',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUPointCloudSection: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Extracts an elevation profile within the inclusive horizontal distance of a finite polyline and publishes scalar output.validity.',
    tests: 'modules/analysis/test/gpu-pointcloud/sections/gpu-pointcloud-section.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/sections/gpu-pointcloud-section.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUPointCloudSectionProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'candidateOverflow', 'complete', 'validity'],
    readback: 'none'
  },
  GPUAbsolutePoseConsensus: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits world-to-camera pose or a proper rigid transform from paired observations, with bounded consensus sampling and refinement.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-consensus.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUAbsolutePoseConsensusProps',
    dimensionality: '3d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUPointCloudICP: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Bounded GPU iterative closest point registration with point-to-point, point-to-plane and covariance-weighted generalized metrics and Euclidean distance rejection.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/pointcloud-grid-endpoint.spec.ts',
      'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-generalized-icp.spec.ts',
      'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-generalized-icp.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudNormalScale: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary: 'Select the minimum-roughness normal over a bounded set of spherical scales.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-normal-scale.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudChange: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'M3C2-style cylindrical mean differences with explicit orientation, alignment and support.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-analysis.node.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudVoxelCentroids: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Computes dense arithmetic XYZ centroids, exact populations and minimum source rows for each voxel.',
    tests: 'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    topology: 'fixed',
    cardinality: 'fixed-sized',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUPointCloudVoxelMerge: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Merges sufficient statistics from disjoint voxel reductions and propagates supplied part completeness alongside count and representative overflow.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.spec.ts',
      'modules/analysis/test/gpu-pointcloud/gap05-pointcloud/pointcloud-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPULidarNoiseModel: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Applies seeded range error, incidence and reflectance dropout, and a sampled beam footprint to clean LiDAR sub-ray hits, producing compact numbered returns.',
    tests: 'modules/analysis/test/gpu-pointcloud/lidar-noise/gpu-lidar-noise-model.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-pointcloud/lidar-noise/gpu-lidar-noise-model.node.spec.ts'
    ],
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'count',
      'inputIncomplete',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUSplatAttributeRaster: {
    package: SPLAT_PACKAGE,
    summary:
      'Projects per-splat attributes, dominant row identities and semantic classes onto a pixel grid.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-attribute-raster.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow'],
    readback: 'none'
  },
  GPUSplatBlockedTransportMorph: {
    package: SPLAT_PACKAGE,
    summary:
      'Interpolates Gaussian scenes within caller-declared compatibility blocks and reports scene-normalized mass, marginal error and convergence per block.',
    tests: `${SPLAT_TEST_DIRECTORY}/transport-morph/gpu-splat-blocked-transport-morph.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/transport-morph/gpu-splat-blocked-transport-morph.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatBlockedTransportMorphProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: [],
    readback: 'none'
  },
  GPUSplatChangeDetection: {
    package: SPLAT_PACKAGE,
    summary:
      'Compares aligned elevation or matching camera-z depth statistics for signed change, detection confidence and optional color change and elevation volumes.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-change-detection.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '2d',
    status: [
      'candidateOverflow',
      'changedCount',
      'gainCount',
      'gainVolume',
      'lossCount',
      'lossVolume',
      'nonfinitePixelCount'
    ],
    readback: 'none'
  },
  GPUSplatClearanceCorridor: {
    package: SPLAT_PACKAGE,
    summary:
      'Certifies a connected prefix of path-section spheres at five clearance levels and reports obstacle witnesses and the first section without a certificate.',
    tests: `${SPLAT_TEST_DIRECTORY}/clearance-corridor/gpu-splat-clearance-corridor.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/clearance-corridor/gpu-splat-clearance-corridor.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: ['complete', 'count', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUSplatCodebookEncode: {
    package: SPLAT_PACKAGE,
    summary:
      'Assigns each eligible Gaussian feature to a caller-supplied codeword by float32 cosine and packs two indices per word.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatCodebookEncodeProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'inputIncomplete'],
    readback: 'none'
  },
  GPUSplatCodebookQuery: {
    package: SPLAT_PACKAGE,
    summary:
      'Scores one embedded query against a resident codebook by float32 cosine and gathers scores, validity and original IDs by Gaussian row, with an optional second gather in selected ray-hit order.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-ray-codebook.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-ray-codebook.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatCodebookQueryProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'inputIncomplete'],
    readback: 'none'
  },
  GPUSplatClustering: {
    package: SPLAT_PACKAGE,
    summary:
      'Segments Gaussian neighbors into connected groups using distance and optional overlap, color, class and normal rules, reporting unresolved eligible overlaps.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-clustering.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'candidateOverflow',
      'clusterCount',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUSplatCollisionQuery: {
    package: SPLAT_PACKAGE,
    summary:
      'Tests posed ellipsoids against Gaussian confidence ellipsoids by exhaustive search or conservative BVH traversal and returns per-pose collision flags, capped counts, signed margins and optional nearest source IDs.',
    tests: `${SPLAT_TEST_DIRECTORY}/collision-query/gpu-splat-collision-query.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/collision-query/gpu-splat-collision-query.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/collision-query/gpu-splat-collision-index.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/collision-query/gpu-splat-collision-index.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: ['invalidCount', 'overflow', 'unresolvedCount'],
    readback: 'none'
  },
  GPUSplatContribution: {
    package: SPLAT_PACKAGE,
    summary:
      'Scores each splat by visible blending weight across camera views and produces a keep mask.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-contribution.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'keptCount'],
    readback: 'none'
  },
  GPUSplatCoverage: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures opacity, transmittance, summed alpha and contributing splat count per pixel.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-coverage.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'precisionCullCount'],
    readback: 'none'
  },
  GPUSplatCrossSection: {
    package: SPLAT_PACKAGE,
    summary:
      'Samples uncapped Gaussian field density, capped occupancy and optional color and dominant field contributors on a slice plane.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-cross-section.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/operation-forms/gpu-splat-cross-section-operation.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/operation-forms/gpu-splat-cross-section-operation.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow'],
    readback: 'none'
  },
  GPUSplatDensity: {
    package: SPLAT_PACKAGE,
    summary: 'Measures Gaussian field support and geometric neighbor density at each splat center.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-density.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatDepth: {
    package: SPLAT_PACKAGE,
    summary:
      'Estimates expected, median, first-surface or maximum-weight camera-z depth or perspective range with a final opacity gate and statistic-tagged raster ports.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-depth.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'invalidCount', 'precisionCullCount'],
    readback: 'none'
  },
  GPUSplatDepthCamera: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures radial range, incidence and optional axial depth from splat ray hits with configurable range noise.',
    tests: `${SPLAT_TEST_DIRECTORY}/splat-depth-camera/gpu-splat-depth-camera.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/splat-depth-camera/gpu-splat-depth-camera.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatDepthCameraProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    semantics: 'model-based',
    deterministic: true,
    status: ['candidateOverflow', 'complete'],
    readback: 'none'
  },
  GPUSplatDepthToPointCloud: {
    package: SPLAT_PACKAGE,
    summary:
      'Unprojects camera-z depth at pixel centers into fixed or compact scene-space points with optional attributes and upstream raster loss evidence.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-depth-to-point-cloud.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'count', 'invalidDepthCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUDepthTerrainAnchor: {
    package: SPLAT_PACKAGE,
    summary:
      'Fits a monotone calibration from monocular camera depth to same-camera DEM range, corrects local residuals, classifies pixels and lifts foreground into masked ENU splats.',
    tests: `${SPLAT_TEST_DIRECTORY}/depth-terrain-anchor/gpu-depth-terrain-anchor.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/depth-terrain-anchor/gpu-depth-terrain-anchor.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['approximation', 'complete'],
    readback: 'none'
  },
  GPUSplatDepthVariance: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures blended depth dispersion, depth quantiles and multi-surface ambiguity per pixel. The scene is required exactly in ray-maximum mode. The frozen port descriptor has variance set to null when no variance destination is supplied.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-depth-variance.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['ambiguousCount', 'candidateOverflow'],
    readback: 'none'
  },
  GPUSplatElevationProfile: {
    package: SPLAT_PACKAGE,
    summary:
      'Samples elevation, opacity and vertical dispersion at exact station coordinates in a nadir frame.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-elevation-profile.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'stationOverflow', 'validCount'],
    readback: 'none'
  },
  GPUSplatFeatureLifting: {
    package: SPLAT_PACKAGE,
    summary:
      'Lifts calibrated pixel features or foreground votes onto Gaussians and scores each scene row by cosine similarity or weighted mask agreement.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-feature-lifting.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-feature-lifting.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatFeatureLiftingProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'inputIncomplete',
      'precisionCullCount'
    ],
    readback: 'none'
  },
  GPUSplatFrame: {
    package: SPLAT_PACKAGE,
    summary:
      'Projects or sections a Gaussian splat scene and builds stable depth-ordered tile lists for image-space analysis.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-frame.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['count', 'invalidCount', 'overflow', 'precisionCullCount', 'requiredCount'],
    readback: 'none'
  },
  GPUSplatFromTriplet: {
    package: SPLAT_PACKAGE,
    summary:
      'Reconstructs the center, flat covariance and winding normal of each ordered point triplet and optionally measures same-frame center displacement and in-plane axis changes.',
    tests: `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet-motion.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet-motion.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatFromTripletProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUMeshExpansion: {
    package: SPLAT_PACKAGE,
    summary:
      'Gathers indexed live triangles into consecutive positions and retains immediate source face rows.',
    tests: `${SPLAT_TEST_DIRECTORY}/mesh-weld/mesh-weld.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/mesh-weld/mesh-weld.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUMeshExpansionProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUMeshWeld: {
    package: SPLAT_PACKAGE,
    summary:
      'Indexes packed live triangle soup by quantized XYZ position and copies the first eligible corner per key.',
    tests: `${SPLAT_TEST_DIRECTORY}/mesh-weld/mesh-weld.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/mesh-weld/mesh-weld.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUMeshWeldProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUSplatMeasurement: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures a sampled Gaussian density isosurface from packed or caller-prepared paged scenes in one resident local Cartesian grid.',
    tests: `${SPLAT_TEST_DIRECTORY}/measurement/gpu-splat-measurement.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/measurement/gpu-splat-measurement.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/measurement/paged-splat-measurement.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/measurement/paged-splat-measurement.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatMeasurementPagedProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'invalidCount',
      'invalidParameters',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUSplatNormals: {
    package: SPLAT_PACKAGE,
    summary:
      'Estimates camera-facing surface normals from Gaussian covariance or neighboring camera-z depth samples, with loss evidence from the depth route.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-normals.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow'],
    readback: 'none'
  },
  GPUSplatOrthomosaic: {
    package: SPLAT_PACKAGE,
    summary: 'Composites splat colors and opacity from a nadir frame into a north-up orthomosaic.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-orthomosaic.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow'],
    readback: 'none'
  },
  GPUSplatOutlierDetection: {
    package: SPLAT_PACKAGE,
    summary:
      'Flags isolated or floating Gaussians using neighborhoods, field support, overlap, size and opacity and produces a conservative keep mask.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-outlier-detection.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'flaggedCount', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatOverlap: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures Gaussian overlap in listed neighbor pairs and summarizes per-splat redundancy and isolation.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-overlap.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatPrincipalAxes: {
    package: SPLAT_PACKAGE,
    summary:
      'Extracts Gaussian covariance eigenvalues, scene-space principal axes and the unique covariance entries.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-principal-axes.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['invalidCount'],
    readback: 'none'
  },
  GPUSplatRayGrid: {
    package: SPLAT_PACKAGE,
    summary: 'Indexes Gaussian support boxes into regular 3D cell lists for arbitrary ray queries.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-ray-grid.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'candidateOverflow',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUSplatRaycast: {
    package: SPLAT_PACKAGE,
    summary:
      'Queries ray segments for surface hit distance, segment transmittance, opacity and integrated Gaussian density.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-raycast.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow'],
    readback: 'none'
  },
  GPUSplatRelight: {
    package: SPLAT_PACKAGE,
    summary:
      'Writes linear RGBA per Gaussian using Lambert and GGX material shading or a diffuse captured-color ratio, with optional sun and sky visibility.',
    tests: `${SPLAT_TEST_DIRECTORY}/relight/gpu-splat-relight.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/relight/gpu-splat-relight.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: ['approximation', 'candidateOverflow', 'inputIncomplete', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatSelection: {
    package: SPLAT_PACKAGE,
    summary:
      'Produces a scene row mask from spatial bounds, opacity, Gaussian size and semantic class filters.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-selection.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['invalidCount', 'keptCount'],
    readback: 'none'
  },
  GPUSplatSemanticComponents: {
    package: SPLAT_PACKAGE,
    summary:
      'Groups Gaussian rows over supplied page-local neighbors and cross-page pairs by equal lifted labels or an inclusive score cutoff. At convergence IDs use minimum local row indices or minimum supplied global row IDs for paged input.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-components.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-components.node.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-seams.spec.ts`,
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-seams.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatSemanticComponentsProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: false,
    status: [
      'candidateOverflow',
      'complete',
      'componentCount',
      'converged',
      'inputIncomplete',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  GPUSplatShapeStatistics: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures per-splat shape, one-sigma extent and opacity mass and flags rows for quality control.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-shape-statistics.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['flaggedCount', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatSHRotation: {
    package: SPLAT_PACKAGE,
    summary: 'Rotates packed degree-0 through degree-3 RGB spherical-harmonic coefficients.',
    tests: `${SPLAT_TEST_DIRECTORY}/view-color/gpu-splat-view-color.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/view-color/gpu-splat-view-color.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: ['invalidCount'],
    readback: 'none'
  },
  GPUSplatSimplify: {
    package: SPLAT_PACKAGE,
    summary:
      'Moment-matches splats that share labels or composite voxel and attribute keys, carrying group completeness into the compact result.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-simplify.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'count',
      'invalidCount',
      'maskedCount',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUSplatSimulateLiDAR: {
    package: SPLAT_PACKAGE,
    summary:
      'Simulates beam ranges, first and last returns and an intensity proxy from ordered Gaussian responses.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-simulate-lidar.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'firstReturnCount'],
    readback: 'none'
  },
  GPUSplatSkyViewFactor: {
    package: SPLAT_PACKAGE,
    summary:
      'Estimates hemisphere-averaged sky visibility and optional azimuth sectors at each target.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-sky-view-factor.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['approximation', 'candidateOverflow', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatSolarExposure: {
    package: SPLAT_PACKAGE,
    summary:
      'Integrates transmittance toward weighted sun directions to estimate exposure at scene-space targets.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-solar-exposure.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatToDSM: {
    package: SPLAT_PACKAGE,
    summary:
      'Extracts a north-up digital surface model from a nadir splat frame with selectable surface estimators.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-to-dsm.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'validCount'],
    readback: 'none'
  },
  GPUSplatToMesh: {
    package: SPLAT_PACKAGE,
    summary:
      'Extracts capacity-bounded oriented isosurface triangles from a scalar voxel field. Reports field capacity loss, projection precision culls, approximation, unresolved work, and extraction completeness separately.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-to-mesh.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'count',
      'overflow',
      'precisionCullCount',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUSplatToPointCloud: {
    package: SPLAT_PACKAGE,
    summary: 'Draws reproducible, truncated Gaussian samples as a fixed or compact point cloud.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-to-point-cloud.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['approximation', 'complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUSplatToTriplet: {
    package: SPLAT_PACKAGE,
    summary:
      'Encodes a Gaussian as its center and two oriented one-sigma endpoints, with IDs preserved.',
    tests: `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatToTripletProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['invalidCount'],
    readback: 'none'
  },
  GPUSplatToVoxelGrid: {
    package: SPLAT_PACKAGE,
    summary:
      'Samples Gaussian density, occupancy and contributor counts at regular 3D voxel centers and reports unresolved rows or invalid live parameters.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-to-voxel-grid.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['approximation', 'candidateOverflow', 'complete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUSplatTrainingProjection: {
    package: SPLAT_PACKAGE,
    summary: 'Projects 3D Gaussian means and linearized covariances into the 2D training layout.',
    tests: `${SPLAT_TEST_DIRECTORY}/training/projection/gpu-splat-training-projection.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/training/projection/gpu-splat-training-projection.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    coordinateModels: ['local-cartesian'],
    dimensionality: '3d',
    cardinality: 'mixed',
    status: ['approximation', 'complete', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatTrainingProjectionAdjoint: {
    package: SPLAT_PACKAGE,
    summary: 'Pulls physical screen and optional depth adjoints back to the 3D scene and camera.',
    tests: `${SPLAT_TEST_DIRECTORY}/training/projection/gpu-splat-training-projection.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/training/projection/gpu-splat-training-projection.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    coordinateModels: ['local-cartesian'],
    dimensionality: '3d',
    cardinality: 'mixed',
    status: ['approximation', 'complete', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatTrainingStep: {
    package: SPLAT_PACKAGE,
    summary:
      'Composites projected Gaussians in depth order, differentiates mean RGB L1 and attempts one in-place Adam update.',
    tests: `${SPLAT_TEST_DIRECTORY}/training/gpu-splat-training-step.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/training/gpu-splat-training-step.node.spec.ts`],
    coordinateModels: ['grid', 'planar'],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '2d',
    cardinality: 'mixed',
    status: ['approximation', 'candidateOverflow', 'complete', 'invalidCount'],
    readback: 'none'
  },
  GPUSplatTransform: {
    package: SPLAT_PACKAGE,
    summary: 'Applies a similarity transform to Gaussian centers, scales and orientations.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-transform.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['invalidCount'],
    readback: 'none'
  },
  GPUSplatTransportMorph: {
    package: SPLAT_PACKAGE,
    summary:
      'Uses Bures–Wasserstein costs and log-domain Sinkhorn sweeps to interpolate small Gaussian splat scenes in a shared local frame.',
    tests: `${SPLAT_TEST_DIRECTORY}/transport-morph/gpu-splat-transport-morph.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/transport-morph/gpu-splat-transport-morph.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatTransportMorphProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUSplatTSDFFusion: {
    package: SPLAT_PACKAGE,
    summary:
      'Integrates camera-z depth into a running truncated signed distance volume with optional observation weights and raster loss evidence.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-tsdf-fusion.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'candidateOverflow',
      'complete',
      'count',
      'invalidParameters',
      'nonfiniteDepthCount',
      'precisionCullCount'
    ],
    readback: 'none'
  },
  GPUSplatViewColor: {
    package: SPLAT_PACKAGE,
    summary:
      'Evaluates degree-0 through degree-3 spherical-harmonic color per Gaussian in the coefficients’ training color space.',
    tests: `${SPLAT_TEST_DIRECTORY}/view-color/gpu-splat-view-color.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/view-color/gpu-splat-view-color.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'source-sized',
    status: ['invalidCount'],
    readback: 'none'
  },
  GPUSplatViewshed: {
    package: SPLAT_PACKAGE,
    summary:
      'Measures transmittance and visibility to scene-space targets and carries target loss or approximation into candidateOverflow.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-viewshed.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: ['candidateOverflow', 'visibleCount'],
    readback: 'none'
  },
  GPUSplatVoxelMerge: {
    package: SPLAT_PACKAGE,
    summary:
      'Merges Gaussian centers in each voxel into a masked compact scene using mass-weighted moments.',
    tests: `${SPLAT_TEST_DIRECTORY}/gpu-splat-voxel-merge.spec.ts`,
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'count',
      'invalidCount',
      'maskedCount',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUSplatWalkableSurface: {
    package: SPLAT_PACKAGE,
    summary:
      'Samples vertical ellipsoid intervals to find floor elevation, walkable regions and slowness, and optionally checks upright capsule contacts.',
    tests: `${SPLAT_TEST_DIRECTORY}/walkable-surface/gpu-splat-walkable-surface.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/walkable-surface/gpu-splat-walkable-surface.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'mixed',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUVolumeSplatFit: {
    package: SPLAT_PACKAGE,
    summary:
      'Fits axis-aligned Gaussian splats to a scalar voxel field and measures reconstruction error per 3D tile.',
    tests: `${SPLAT_TEST_DIRECTORY}/volume-fit/gpu-volume-splat-fit.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/volume-fit/gpu-volume-splat-fit.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: [
      'approximation',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'validity'
    ],
    readback: 'none'
  },
  GPUVolumeSplatFitSequence: {
    package: SPLAT_PACKAGE,
    summary:
      'Fits ordered scalar volumes on one grid, carrying Gaussian slots from the last usable fit and measuring reconstruction error per frame.',
    tests: `${SPLAT_TEST_DIRECTORY}/volume-fit/gpu-volume-splat-fit-sequence.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/volume-fit/gpu-volume-splat-fit-sequence.node.spec.ts`
    ],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUVolumeSplatFitSequenceProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: [
      'approximation',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'validity'
    ],
    readback: 'none'
  },
  GPUDatumGridTransform: {
    package: `${PACKAGE}/geospatial-analysis`,
    coordinateModels: ['ellipsoidal', 'planar'],
    summary:
      'Applies ordered bilinear horizontal and vertical datum corrections, with optional constant velocity planes and paged working sets.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/global-coordinates/global-coordinates.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial/datum-grid-epoch-paging.spec.ts',
      'modules/analysis/test/geospatial/datum-grid-epoch-paging.node.spec.ts'
    ],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUDatumGridTransformProps',
    dimensionality: '2d',
    readback: 'none'
  },
  GPUGeoParquetTable: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Decodes one framed GeoParquet row group and materializes one selected geometry column in source XY order, including independently paginated native X and Y leaves.',
    tests: 'modules/analysis/test/geospatial/geoparquet-table/geoparquet-table.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial/geoparquet-table/geoparquet-table.node.spec.ts',
      'modules/analysis/test/geospatial-analysis/geoparquet-native-pagination.node.spec.ts',
      'modules/analysis/test/geospatial-analysis/geoparquet-native-pagination.spec.ts'
    ],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUGeoParquetTableProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    deterministic: true,
    status: [
      'complete',
      'invalidCount',
      'layoutInvalid',
      'lineCount',
      'polygonCount',
      'ringCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUTileFeatureMerge: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Dissolves one prepared tile-fragment identity group on a caller-declared planar grid.',
    tests:
      'modules/analysis/test/geospatial-analysis/tile-feature-merge/tile-feature-merge.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial-analysis/tile-feature-merge/tile-feature-merge.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUTileFeatureMergeProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['count', 'overflow', 'candidateOverflow', 'ringCount', 'requiredRingCount'],
    readback: 'explicit-adapter'
  },
  PartitionedTableScan: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Uploads a projected Parquet dataset scan in provider order as aligned resident GPU vectors.',
    tests: 'modules/analysis/test/gpu-dataframe/partitioned-table/partitioned-table.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-dataframe/partitioned-table/partitioned-table.node.spec.ts'
    ],
    documentation: 'docs/api/geospatial.md',
    contract: 'PartitionedTableScanProps',
    cardinality: 'capacity-bounded',
    deterministic: true,
    readback: 'none'
  },
  MeshArrowIngress: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Uploads one indexed mesh per static Mesh Arrow primitive and retains its world placements separately.',
    tests: 'modules/analysis/test/geospatial-analysis/mesh-io/mesh-io.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial-analysis/mesh-io/mesh-io.node.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUIndexedMeshPort',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: [
      'vertexCount',
      'requiredVertexCount',
      'count',
      'requiredCount',
      'overflow',
      'complete'
    ],
    readback: 'none'
  },
  exportGPUIndexedMeshToOBJ: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary: 'Reads one submitted live indexed mesh and encodes it with the loaders.gl OBJWriter.',
    tests: 'modules/analysis/test/geospatial-analysis/mesh-io/mesh-io.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial-analysis/mesh-io/mesh-io.node.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'ExportGPUIndexedMeshToOBJOptions',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: [],
    readback: 'explicit-adapter'
  },
  prepareGeoArrowGeometryPort: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Packs one GeoArrow XY column with source rows, validity, a local frame and precision diagnostics.',
    tests: 'modules/analysis/test/geospatial-analysis/geoarrow-ports/geoarrow-ports.node.spec.ts',
    documentation: 'docs/api/geospatial.md',
    contract: 'PrepareGeoArrowGeometryPortOptions',
    dimensionality: '2d',
    cardinality: 'source-sized',
    semantics: 'approximate',
    deterministic: true,
    readback: 'none'
  },
  uploadGeoArrowGeometryPort: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary: 'Uploads prepared geometry and lineage as caller-owned packed graph views.',
    tests: 'modules/analysis/test/geospatial-analysis/geoarrow-ports/geoarrow-ports.spec.ts',
    documentation: 'docs/api/geospatial.md',
    contract: 'PreparedGeoArrowGeometryPort',
    dimensionality: '2d',
    cardinality: 'source-sized',
    deterministic: true,
    readback: 'none'
  },
  materializeGeoArrowGeometryPort: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Writes the live host geometry hierarchy and feature lineage as a native GeoArrow XY table.',
    tests: 'modules/analysis/test/geospatial-analysis/geoarrow-ports/geoarrow-ports.node.spec.ts',
    documentation: 'docs/api/geospatial.md',
    contract: 'MaterializeGeoArrowGeometryPortOptions',
    dimensionality: '2d',
    cardinality: 'source-sized',
    deterministic: true,
    readback: 'none'
  },
  materializeGPUGeoArrowGeometryPort: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Reads submitted status and live packed geometry prefixes and materializes a native GeoArrow XY table.',
    tests: 'modules/analysis/test/geospatial-analysis/geoarrow-ports/geoarrow-ports.spec.ts',
    documentation: 'docs/api/geospatial.md',
    contract: 'MaterializeGPUGeoArrowGeometryPortOptions',
    dimensionality: '2d',
    cardinality: 'source-sized',
    deterministic: true,
    readback: 'explicit-adapter'
  },
  GPUPointBuffer: {
    package: `${PACKAGE}/geospatial-analysis`,
    coordinateModels: ['planar', 'spherical'],
    summary: 'Generates inscribed circle vertices around points.',
    tests: 'modules/analysis/test/gpu-geometry/gpu-point-buffer.spec.ts',
    documentation: 'docs/api/geospatial.md',
    dimensionality: '2d'
  },
  CPUA5PointToCellOperation: {
    package: `${PACKAGE}/geospatial-analysis`,
    coordinateModels: ['ellipsoidal'],
    summary: 'Indexes WGS84 longitude and latitude with the binary64 A5 0.8 reference.',
    tests: 'modules/analysis/test/geospatial/a5-cells/a5-cells.node.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial/a5-cells/a5-cells.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'CPUA5PointToCellOperationProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['validity'],
    readback: 'explicit-adapter'
  },
  GPUA5PointToCell: {
    package: `${PACKAGE}/geospatial-analysis`,
    coordinateModels: ['ellipsoidal'],
    summary:
      'Looks up native A5 0.8 keys for packed WGS84 points on the GPU and reports invalid and unresolved rows.',
    tests: 'modules/analysis/test/geospatial/a5-cells/a5-point-to-cell.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial/a5-cells/a5-point-to-cell.node.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUA5PointToCellProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: ['validity', 'invalidCount', 'unresolvedCount', 'complete'],
    readback: 'none'
  },
  GPUA5CellAggregation: {
    package: `${PACKAGE}/geospatial-analysis`,
    coordinateModels: ['topological'],
    summary:
      'Groups native A5 0.8 keys into unsigned ascending cells with row counts and optional float32 statistics.',
    tests: 'modules/analysis/test/geospatial/a5-cells/a5-cells.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial/a5-cells/a5-cells.node.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUA5CellAggregationProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'],
    readback: 'none'
  },
  GPUCellWeights: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Builds induced H3 disk adjacency as shared CSR for spatial weights and unit-hop routing.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/cell-weights/gpu-cell-weights.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/cell-weights/gpu-cell-weights.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/cell-weights/cell-weights-routing-handoffs.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-weights.md',
    contract: 'GPUCellWeightsProps',
    dimensionality: 'topology',
    topology: 'fixed',
    cardinality: 'capacity-bounded',
    semantics: 'exact',
    deterministic: true,
    status: ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'],
    readback: 'none'
  },
  GPUAdaptiveS2PredicateFilter: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Certifies orientation signs and proper minor-arc crossings for packed xyz directions, deferring uncertain rows.',
    tests: 'modules/analysis/test/geospatial/s2-adaptive.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial/s2-adaptive.node.spec.ts',
      'modules/analysis/test/geospatial/s2-symbolic.node.spec.ts',
      'modules/analysis/test/geospatial/s2-symbolic.spec.ts'
    ],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUAdaptiveS2PredicateFilterProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'robust-exact',
    readback: 'none'
  },
  computeS2CoveringMinimizationOnCPU: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Normalizes and coarsens one complete S2 cell union, reporting capacity loss and exterior approximation.',
    tests: 'modules/analysis/test/geospatial/s2-covering-minimization.node.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial/s2-covering-minimization.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'S2CoveringMinimizationInput, S2CoveringMinimizationOptions',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'approximation',
      'inputIncomplete',
      'invalidCount'
    ],
    readback: 'none'
  },
  GPUS2CoveringMinimization: {
    package: `${PACKAGE}/geospatial-analysis`,
    summary:
      'Normalizes and greedily coarsens a supplied S2 cell union on the GPU with exact integer keys.',
    tests: 'modules/analysis/test/geospatial/gpu-s2-covering-minimization.spec.ts',
    additionalTests: ['modules/analysis/test/geospatial/gpu-s2-covering-minimization.node.spec.ts'],
    documentation: 'docs/api/geospatial.md',
    contract: 'GPUS2CoveringMinimizationProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'approximation',
      'inputIncomplete',
      'invalidCount'
    ],
    readback: 'none'
  },
  GPUCapacityConstrainedAllocation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Assigns weighted planar points to fixed facilities using squared-Euclidean power distance and reports achieved mass and capacity error.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/capacity-allocation/capacity-allocation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/capacity-allocation/capacity-allocation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUCapacityConstrainedAllocationProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPURedcapSSDRegions: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Builds a contiguity-constrained linkage forest and finds a minimum-SSD edge cut with an exact region count and a row-count floor.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/redcap-ssd.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/redcap-ssd.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-first-order.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy.md',
    contract: 'GPURedcapSSDRegionsProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'inputIncomplete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPURedcapSSDForestCut: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Scores zero, one or two first-order REDCAP SSD cuts on a caller-supplied forest, with an explicit pair budget for two cuts.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-forest-cut.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-forest-cut.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-pair-cut.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-pair-cut.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy.md',
    contract: 'GPURedcapSSDForestCutProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'candidateOverflow', 'inputIncomplete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUColocationQuotientInference: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Tests weighted global and local colocation quotients by fixed-frequency random labeling.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/categorical-inference.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/categorical-inference.node.spec.ts'
    ],
    documentation:
      'docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md',
    contract: 'GPUColocationQuotientInferenceProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPULocalCategoryConfiguration: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Tests unordered join counts and Pearson discrepancy by permuting each induced neighborhood’s observed category composition.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/categorical-inference.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/stx08-redcap/categorical-inference.node.spec.ts'
    ],
    documentation:
      'docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md',
    contract: 'GPULocalCategoryConfigurationProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: ['validity'],
    readback: 'none'
  },
  GPURobustFacilityChoice: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Selects the lowest-scoring supplied decision for minimax regret, upper-tail cost CVaR and expected cost over equally probable scenarios.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/robust-facility-choice.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/robust-facility-choice.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPURobustFacilityChoiceProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'exact',
    deterministic: true,
    status: ['complete', 'invalidCount'],
    readback: 'none'
  },
  GPUFacilityScenarioEvaluation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Ranks supplied facility plans, supplied decision costs or generated fixed-cardinality facility sets across equally probable scenarios and publishes winning candidate IDs.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/facility-scenario-evaluation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/facility-scenario-evaluation.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/generated-facility-scenario.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/generated-facility-scenario.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUFacilityScenarioEvaluationProps | GPUGeneratedFacilityScenarioEvaluationProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount', 'inputIncomplete', 'count', 'requiredCount', 'overflow'],
    readback: 'none'
  },
  GPUAccessibilityInverse: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits a fixed number of continuous facility locations to a planar accessibility surface sampled at points.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/accessibility-inverse/gpu-accessibility-inverse.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/accessibility-inverse/gpu-accessibility-inverse.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-accessibility.md',
    contract: 'GPUAccessibilityInverseProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUSparseFacilityLocation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Builds a candidate-major radius CSR and selects a fixed number of sites with greedy starts and bounded GPU swaps.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/sparse-facility-location/sparse-facility-location.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUSparseFacilityLocationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: false,
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUFlowCartogram: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Moves polygon boundary samples and raster cell centers through a shared planar flow toward weighted target areas. Checks published edges for proper crossings.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/gpu-flow-cartogram.md',
    dimensionality: '2d',
    cardinality: 'mixed',
    status: [
      'approximation',
      'candidateOverflow',
      'converged',
      'crossingDetected',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUTransportMorph: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Morphs weighted planar distributions through an exact 1D quantile, supplied dense point, or entropic Sinkhorn grid coupling, with barycentric maps and mass diagnostics.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/transport-morph/gpu-transport-morph.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/transport-morph/gpu-transport-morph.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/sinkhorn-divergence.md',
    contract: 'GPUTransportMorphProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    status: [
      'approximation',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUPointCloudSinkhorn: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits a balanced entropic coupling between independently located planar point clouds and publishes its factors, marginals and squared ground cost.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/optimal-transport/point-cloud-sinkhorn/point-cloud-sinkhorn.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/optimal-transport/point-cloud-sinkhorn/point-cloud-sinkhorn.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/sinkhorn-divergence.md',
    contract: 'GPUPointCloudSinkhornProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    status: ['converged', 'invalidCount', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUCartogramQualityReport: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Measures relative area error, sampled shape error and centroid movement for paired planar regions. Publishes transverse edge crossings and optional distortion statistics.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/cartogram-quality/gpu-cartogram-quality-report.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/cartogram-quality/gpu-cartogram-quality-report.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/gpu-cartogram-quality-report.md',
    contract: 'GPUCartogramQualityReportProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'unresolvedCount',
      'validCount',
      'validity'
    ],
    readback: 'none'
  },
  GPULinearNetworkConflation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Matches planar roads by corridor coverage, can transfer one source attribute, and optionally assigns bounded ordered source paths that respect junctions and allowed travel directions.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/network-conflation/network-topology-conflation.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/network-conflation/network-topology-conflation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-lines.md',
    contract: 'GPULinearNetworkConflationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUFeatureConflation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Scores indexed planar polygon pairs, selects mutual-best matches, and classifies both feature sets using overlap components and shape thresholds.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUFeatureConflationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: false,
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  addShorelineChangeRecipe: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Casts land-to-sea transects from baseline stations and fits signed endpoint and ordinary regression rates from dated crossings.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/shoreline-change/shoreline-change.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/shoreline-change/shoreline-change.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/recipes.md',
    contract: 'GPUShorelineChangeRecipeProps',
    dimensionality: '2d+time',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    status: [
      'candidateOverflow',
      'count',
      'requiredCount',
      'overflow',
      'unresolvedCount',
      'complete'
    ],
    readback: 'none'
  },
  GPUFootprintRegularization: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits shell and hole edges to a common orthogonal frame and keeps the original footprint when any angle, displacement, area or topology check fails.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/footprint-regularization/footprint-regularization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/footprint-regularization/footprint-regularization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPURegularizedFootprintPort',
    dimensionality: '2d',
    coordinateModels: ['planar'],
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'count',
      'inputIncomplete',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'requiredVertexCount',
      'ringCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUGeometryQuantization: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Compresses and decodes planar features on GPU, measures boundary, area and length changes at each level, and optionally checks that quantized polygon coverage preserves shared boundaries, winding and containment.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/geometry-quantization/gpu-geometry-quantization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/geometry-quantization/gpu-geometry-quantization.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/geometry-quantization/gpu-geometry-coverage.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/geometry-quantization/gpu-geometry-coverage.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUGeometryQuantizationProps | GPUGeometryQuantizationDecodeProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached'
    ],
    readback: 'none'
  },
  addLocalFrameRecipe: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Selects a local azimuthal frame from a wrapped extent, runs a row-preserving planar contributor and inverse-projects its output.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/geometry-measures/local-frame-recipe.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/geometry-measures/local-frame-recipe.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-lines.md',
    contract: 'GPULocalFrameRecipeProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    status: ['validity', 'invalidCount', 'approximation'],
    readback: 'none'
  },
  GPUObjectLineage: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Chains adjacent polygon conflation results into stable object IDs, directed change events and per-object geometry histories.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/object-lineage/gpu-object-lineage.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/object-lineage/gpu-object-lineage.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUObjectLineageProps',
    dimensionality: '2d+time',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'exact',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'count',
      'inputIncomplete',
      'invalidCount',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPULabelConflictGraph: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Finds strict interior overlaps between label candidates of different features and publishes sorted pairs, symmetric adjacency and per-candidate degrees.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/label-conflict-graph/gpu-label-conflict-graph.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/label-conflict-graph/gpu-label-conflict-graph.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    status: ['complete', 'count', 'invalidCount', 'overflow', 'requiredCount'],
    readback: 'none'
  },
  GPUPointLabelPlacement: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Selects collision-free axis-aligned label boxes around prioritized points with optional obstacles and force-directed refinement.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/label-placement/gpu-point-label-placement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/label-placement/gpu-point-label-placement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unplacedCount',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUTemporalLabelPlacement: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Places axis-aligned screen labels using caller-owned frame history, priority tiers, visibility hysteresis and bounded admission changes.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/temporal-label-placement/gpu-temporal-label-placement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/temporal-label-placement/gpu-temporal-label-placement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUTemporalLabelPlacementProps',
    dimensionality: '2d+time',
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'appearanceCount',
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'disappearanceCount',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUPointMinimumSpanningForest: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Builds a deterministic Boruvka forest on the undirected planar k-nearest-neighbor graph or a weighted edge list, with threshold labels and finite H0 persistence pairs.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/point-spanning-forest/gpu-point-minimum-spanning-forest.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/point-spanning-forest/gpu-point-minimum-spanning-forest.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUPointMinimumSpanningForestProps',
    dimensionality: 'mixed',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'exact',
    deterministic: true,
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'count',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount'
    ],
    readback: 'none'
  },
  GPUFeatureDisplacement: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Separates overlapping planar point symbols with a regularized least-squares adjustment capped per row and reports unresolved pairs.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    status: [
      'approximation',
      'candidateOverflow',
      'converged',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUMapGeneralization: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Selects representative planar footprints, proposes convex hulls for nearby groups, or collapses small and narrow footprints to points and lines.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/map-generalization/gpu-map-generalization.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/map-generalization/gpu-map-generalization.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMapGeneralizationProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    status: [
      'approximation',
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUMapBufferClosing: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Expands planar footprints by a round radius, dissolves their union, then contracts it and pairs each result with original features that share interior area.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/map-generalization/gpu-map-buffer-closing.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/map-generalization/gpu-map-buffer-closing.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMapBufferClosingProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'count',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'ringCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUPolygonOverlayWithMembership: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Runs even-odd planar polygon overlay and records positive-area intersections between assembled output polygons and original features in each operand.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/geometry-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/geometry-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUPolygonOverlayWithMembershipOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'candidateOverflow',
      'complete',
      'count',
      'nodedSegmentRequiredCount',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'ringCount',
      'uncertainCount'
    ],
    readback: 'none'
  },
  GPUBufferSurfaceWithMembership: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Buffers planar lines or polygons by a shared or per-feature distance, optionally dissolves the buffers, and records original features sharing interior area or length with each result polygon.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/buffer-provenance.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/buffer-provenance.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUBufferSurfaceWithMembershipOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'candidateOverflow',
      'complete',
      'count',
      'nodedSegmentRequiredCount',
      'overflow',
      'requiredCount',
      'requiredRingCount',
      'ringCount',
      'uncertainCount'
    ],
    readback: 'none'
  },
  GPUAntimeridianLineCut: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Cuts packed longitude/latitude lines at the antimeridian and emits ordered pieces with their input line rows.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/geometry-capabilities.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/geometry-capabilities/geometry-capabilities.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-lines.md',
    contract: 'GPUAntimeridianLineCutOutput',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    deterministic: true,
    status: [
      'complete',
      'count',
      'invalidCount',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  addGPUPredictionReconciliationPolygonInput: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Adapts packed polygonizer output to one reconciliation feature per polygon with a fixed numeric count or a GPU-resident live count.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.node.spec.ts',
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUPredictionReconciliationProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPUPredictionReconciliation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Compares predicted and reference polygon footprints using mutual-best correspondence and publishes feature, global and zonal scores. A GPU-resident count can select the live prediction prefix on each replay.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUPredictionReconciliationOutput',
    dimensionality: '2d',
    cardinality: 'mixed',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: 'order-dependent',
    status: [
      'approximation',
      'candidateOverflow',
      'complete',
      'converged',
      'inputIncomplete',
      'invalidCount',
      'iterationCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUObjectAgreement: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes exact object counts, summed accepted IoU and panoptic quality for a class of supplied one-to-one matches.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/object-agreement/gpu-object-agreement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/object-agreement/gpu-object-agreement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUObjectAgreementOutput',
    dimensionality: 'unspecified',
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUBinaryExtentAgreement: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes critical success index and frequency bias for the selected event class in a certified binary confusion table.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/object-agreement/gpu-object-agreement.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/object-agreement/gpu-object-agreement.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUBinaryExtentAgreementOutput',
    dimensionality: 'unspecified',
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUWindingNumber: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes signed winding, thresholded containment and validity per query, with scalar status for bounded primitive traversal.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/winding-number/gpu-winding-number.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/winding-number/gpu-winding-number.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/winding-number.md',
    dimensionality: 'mixed',
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    deterministic: true,
    status: ['iterationCount', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUKrigingVarianceReduction: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Scores prospective measurement sites by the reduction in summed latent simple-kriging variance and greedily selects a budgeted sequence.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/variance-reduction-design/gpu-kriging-variance-reduction.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/variance-reduction-design/gpu-kriging-variance-reduction.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-density.md',
    contract: 'GPUKrigingVarianceReductionProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUKrigingMutualInformation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Scores prospective measurements in nats and greedily selects sites by conditional Gaussian mutual information with latent prediction targets.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/variance-reduction-design/mutual-information/gpu-kriging-mutual-information.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/variance-reduction-design/mutual-information/gpu-kriging-mutual-information.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-density.md',
    contract: 'GPUKrigingMutualInformationProps',
    dimensionality: '2d',
    cardinality: 'mixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['converged', 'iterationCount', 'iterationLimitReached', 'validity'],
    readback: 'none'
  },
  GPUIndicatorKriging: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Estimates raw and bounded isotonic cumulative probabilities by ordinary indicator kriging, with validity per query and threshold.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/indicator-kriging.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/indicator-kriging.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-density.md',
    contract: 'GPUIndicatorKrigingProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: [],
    readback: 'none'
  },
  GPUTINGrid: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Interpolates original source-row scalars over live counter-clockwise Delaunay triangles and publishes a row-major masked raster band.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/tin-grid/gpu-tin-grid.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/tin-grid/gpu-tin-grid.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/interpolation-expansion.md',
    contract: 'GPUTINGridProps',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    topology: 'dynamic-parameters',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity', 'complete', 'inputIncomplete', 'invalidCount', 'unresolvedCount'],
    readback: 'none'
  },
  GPUProbabilisticGeometry: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes probability, interval and validity per aligned planar pair under isotropic Gaussian point error. Single-operand polygon containment supports independent or jointly Gaussian vertex errors and reports invalid draws, unresolved draws and certified component-ring contacts. Optional signed area and first-order variance use the same vertex error model on a fixed ring topology. Polygon inputs can use a resident-capacity hierarchy with a producer completeness view.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/uncertain-polygon.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/uncertain-polygon.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/area-variance.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/area-variance.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUProbabilisticGeometryProps',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'unresolvedCount'],
    readback: 'none'
  },
  GPUBayesianChangeAccumulation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Uses caller-supplied priors and chronological likelihoods to publish categorical change posteriors at every object or region epoch, carrying evidence through masked observations.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/bayesian-change/gpu-bayesian-change-accumulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/bayesian-change/gpu-bayesian-change-accumulation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan.md',
    contract: 'GPUBayesianChangeAccumulationProps',
    dimensionality: 'unspecified',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'invalidCount', 'validity'],
    readback: 'none'
  },
  GPUBYM2ConditionalMode: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Fits the conditional Poisson BYM2 mode at fixed mixing and precision, publishing the sum-constrained spatial effect, independent effect, total log-relative risk and fitted count per area with a scalar output.validity.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/rate-smoothing/bym2/gpu-bym2-conditional-mode.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/rate-smoothing/bym2/gpu-bym2-conditional-mode.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUBYM2ConditionalModeProps',
    dimensionality: 'topology',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'model-based',
    deterministic: true,
    status: ['validity', 'iterationCount', 'converged', 'iterationLimitReached', 'inputIncomplete'],
    readback: 'none'
  },
  GPUObjectLineageChange: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Joins selected persistent IDs to live lineage evidence, carries Bayesian change probabilities through coverage gaps, and can report the first threshold-qualified onset and subsequent reversal per series.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/object-lineage/gpu-object-lineage-change.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/object-lineage/gpu-object-lineage-change.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan.md',
    contract: 'GPUObjectLineageChangeProps',
    dimensionality: 'unspecified',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'inputIncomplete', 'invalidCount', 'validity'],
    readback: 'none'
  },
  GPUMultimodalAnalogueSearch: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Ranks place rows by weighted cosine and population-standardized Euclidean distances across shared feature blocks, with optional geographic filtering and per-block contributions.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/analogue-search/multimodal-analogue-search-operation.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/analogue-search/multimodal-analogue-search-operation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUMultimodalAnalogueSearchProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    topology: 'dynamic-parameters',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete'],
    readback: 'none'
  },
  GPUMeshDifferentialOperators: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Assembles cotangent stiffness and lumped mass on a triangle mesh, with optional gradient, divergence and single-source heat distances.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/mesh-differential/gpu-mesh-differential-operators.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/mesh-differential/gpu-mesh-differential-operators.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMeshDifferentialOperatorsProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'converged', 'invalidCount', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUMeshHelmholtzHodge: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Projects ambient vectors on a triangle mesh onto vertex-potential gradients and publishes the residual and its squared weak norm.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/mesh-differential/helmholtz-hodge/gpu-mesh-helmholtz-hodge.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/mesh-differential/helmholtz-hodge/gpu-mesh-helmholtz-hodge.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMeshHelmholtzHodgeProps',
    dimensionality: '3d',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'converged', 'iterationLimitReached'],
    readback: 'none'
  },
  GPUMeshMeasures: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Measures indexed mesh area, referenced bounds and edge incidence, and reports whether the supplied winding has an interpretable algebraic volume.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/mesh-measures/gpu-mesh-measures.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/mesh-measures/gpu-mesh-measures.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMeshMeasuresProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'complete',
      'converged',
      'inputIncomplete',
      'invalidCount',
      'iterationLimitReached',
      'unresolvedCount',
      'validity'
    ],
    readback: 'none'
  },
  GPUMeshSampling: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Draws area-weighted samples from a live indexed mesh and publishes packed XYZ, sample IDs, source triangle rows and barycentric coordinates.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/mesh-sampling/gpu-mesh-sampling.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/mesh-sampling/gpu-mesh-sampling.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMeshSamplingProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'stochastic',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'count',
      'inputIncomplete',
      'invalidCount',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUMeshSimplification: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Compacts a Cartesian indexed triangle mesh after one independent-set round of quadric-cost edge collapses, with provenance, a vertex remap and a conservative displacement bound.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-geometry.md',
    contract: 'GPUMeshSimplificationProps',
    dimensionality: '3d',
    cardinality: 'capacity-bounded',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'candidateOverflow',
      'collapseCount',
      'complete',
      'count',
      'errorLimitReached',
      'inputIncomplete',
      'invalidCount',
      'overflow',
      'requiredCount',
      'requiredVertexCount',
      'vertexCount'
    ],
    readback: 'none'
  },
  GPUPoissonDiskSample: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Generates seeded points with a minimum Euclidean separation in a planar rectangle or raster mask, with a bounded coverage check.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/point-process.md',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUPoissonDiskSampleElimination: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Greedily eliminates crowded planar candidates and publishes retained source rows with exact-count status.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/sample-elimination.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/sample-elimination.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/point-process.md',
    contract: 'GPUPoissonDiskSampleEliminationProps',
    dimensionality: '2d',
    cardinality: 'capacity-bounded',
    semantics: 'approximate',
    deterministic: true,
    status: [
      'approximation',
      'complete',
      'converged',
      'count',
      'iterationCount',
      'iterationLimitReached',
      'overflow',
      'requiredCount',
      'unresolvedCount'
    ],
    readback: 'none'
  },
  GPUQueryScope: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Owns graph declaration and explicit sparse readback for one spatial perception query.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/spatial-perception-query/gpu-spatial-query-scene.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/spatial-perception-query/molmo-grounding.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/spatial-perception-query/spatial-perception-producers.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/spatial-perception-query/spatial-perception-query.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/spatial-perception-query/spatial-perception-query.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/spatial-perception-query.md',
    coordinateModels: ['none'],
    cardinality: 'mixed',
    topology: 'unspecified',
    semantics: 'unspecified',
    readback: 'explicit-adapter'
  }
};
