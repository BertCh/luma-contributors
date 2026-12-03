// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisPackage, GPUSpatialAnalysisOperator} from '../spatial-analysis-ontology';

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
    tests: 'modules/analysis/test/analysis-core/particle-localization/gpu-particle-filter-localization.spec.ts',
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
  GPUForestInference: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Predicts with imported scikit-learn, XGBoost and LightGBM numerical forests, preserving original leaf ids and missing-value routing.',
    tests: 'modules/analysis/test/gpu-dataframe/forest-inference/gpu-forest-inference.spec.ts',
    documentation: 'docs/api/forest-inference.md'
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
      'modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/time-routing-schedule.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-network/network-movement-coverage.md',
    dimensionality: '2d+time'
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
  GPUNetworkServiceAreas: {
    package: `${PACKAGE}/gpu-network`,
    summary:
      'Assigns every node of a directed CSR road network to its nearest facility ("Voronoi on the network", the evaluation step of location-allocation).',
    tests:
      'modules/analysis/test/gpu-network/network-analysis/gpu-network-service-areas.node.spec.ts',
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
    tests:
      'modules/analysis/test/gpu-network/network-capabilities/street-simplification.spec.ts',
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
    summary: 'Summarizes caller-grouped directed turns from the endpoint bearings of simplified chains.',
    tests:
      'modules/analysis/test/gpu-network/network-capabilities/street-simplification.spec.ts',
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
    tests: 'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.spec.ts',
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
    summary: 'Estimates the finest-grid mean storage with common-rainfall coarse and fine runoff paths.',
    tests: 'modules/analysis/test/gpu-terrain/runoff-scenario-evaluator/runoff-scenario-evaluator.spec.ts',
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
      'Counts contributing cells in an acyclic, pre-routed D8 raster by resolving cross-tile transfers on the host.',
    tests:
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-paged-d8-accumulation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/paged-d8-accumulation/terrain-paged-d8-accumulation.node.spec.ts'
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
    tests:
      'modules/analysis/test/gpu-terrain/pour-point-snap/gpu-terrain-pour-point-snap.spec.ts',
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
      'Estimates A-weighted sound pressure levels from outdoor point sources with atmospheric absorption, ground attenuation and single-edge screening over terrain and optional barrier heights. Source and receiver altitudes are referenced to the DEM.',
    tests:
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-noise-propagation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-terrain/noise-propagation/gpu-terrain-noise-propagation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-terrain/operators.md',
    dimensionality: '2d',
    cardinality: 'fixed-sized',
    status: ['approximation', 'complete'],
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
    summary: 'Extracts bounded parcels with directed street-edge provenance from a planar noded network.',
    tests: 'modules/analysis/test/gpu-network/street-parcel-extraction/street-parcel-extraction.spec.ts',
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
      'Decomposes a frame-major sint32 raster stack into approximation and detail frames and reconstructs the original frame order from the full stack.',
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
      'Compares downstream statistic or classification results across codec round trips and chooses the smallest payload within tolerance, breaking ties by candidate order.',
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
      'Fits a compact network to jointly valid multiband raster samples or evaluates fitted weights on a destination grid. The fit records its planar or WGS84 unit-sphere coordinate frame with the weights. The unit-sphere frame requires SIREN.',
    tests: 'modules/analysis/test/gpu-raster/neural-field/gpu-raster-neural-field.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/neural-field/gpu-raster-neural-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/sphere-field.node.spec.ts',
      'modules/analysis/test/gpu-raster/neural-field/sphere-field.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/neural-field.md',
    contract: 'GPURasterNeuralFieldOutput',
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
  GPURasterSuperpixels: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Clusters aligned image features and pixel coordinates with bounded SLIC and optional four-connected splitting.',
    tests: 'modules/analysis/test/gpu-raster/superpixels/superpixels.spec.ts',
    additionalTests: ['modules/analysis/test/gpu-raster/superpixels/superpixels.node.spec.ts'],
    documentation: 'docs/api/gpu-raster/expansion.md',
    dimensionality: '2d',
    cardinality: 'source-sized',
    topology: 'fixed',
    status: ['approximation', 'complete', 'converged', 'iterationCount', 'iterationLimitReached'],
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
      'Labels connected regions of observed free cells that touch unknown space in categorical or signed log-odds rasters.',
    tests: 'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-occupancy-frontiers.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/new-frontiers/gpu-raster-occupancy-frontiers.node.spec.ts',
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
      'Samples signed and unsigned Euclidean distances and winding on a dense metric grid. Samples with ambiguous sign or exhausted tile budgets retain the unsigned magnitude when available.',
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
    tests:
      'modules/analysis/test/gpu-raster/spline-trajectory/gpu-spline-trajectory-fit.spec.ts',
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
  GPUPolygonRasterization: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scan-converts polygons into a dense zone-ID raster on the GPU, for raster joins (`GPURasterJoin`) and raster zonal statistics (`GPURasterZonalStatistics`).',
    tests:
      'modules/analysis/test/gpu-raster/polygon-rasterization/polygon-rasterization.node.spec.ts',
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    dimensionality: '2d'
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
      'Computes a dense metric gradient and stencil validity with one-sided or periodic boundaries on regular Cartesian volumes.',
    tests: 'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-gradient.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/volume-gradient/gpu-volume-gradient.node.spec.ts'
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
      'Fuses first-visible axial depth from splat camera records into dense, half-open cubic voxels. Each voxel holds a weighted mean of aligned class probabilities or feature components.',
    tests: 'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-fusion.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/semantic-voxel-fusion/semantic-voxel-fusion.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/operations-analysis.md',
    contract: 'GPUSemanticVoxelFusionOutput',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['approximation', 'complete', 'inputIncomplete', 'invalidCount'],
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
    tests: 'modules/analysis/test/gpu-raster/empty-space-skip/gpu-nested-empty-space-skip-traversal.spec.ts',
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
      'Gathers previous-frame instance IDs or probabilities at target centers and distinguishes covered background, uncovered pixels and caller-marked occlusion.',
    tests: 'modules/analysis/test/gpu-raster/optical-flow/mask-warp/gpu-raster-mask-warp.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/optical-flow/mask-warp/gpu-raster-mask-warp.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/optical-flow.md',
    contract: 'GPURasterMaskWarpOutput',
    dimensionality: '2d',
    coordinateModels: ['grid'],
    cardinality: 'fixed-sized',
    topology: 'fixed',
    status: ['complete', 'unresolvedCount'],
    readback: 'none'
  },
  GPURasterSceneFlow: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Lifts supplied forward flow and calibrated camera-axis depths to metric XYZ displacement on the source grid.',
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
      'Computes two-view midpoints, signed depths, parallax and pixel residuals for the first caller-accepted calibrated pair, then compacts eligible sparse seed points.',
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
    status: ['count', 'requiredCount', 'overflow', 'complete'],
    readback: 'none'
  },
  GPUImagePlaneSweepDepth: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Scores calibrated axial depth planes and reports the winning depth, support and ambiguity against nonadjacent planes.',
    tests: 'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-depth.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/plane-sweep/gpu-image-plane-sweep-depth.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-raster/plane-sweep-depth.md',
    contract: 'GPUImagePlaneSweepDepthOutput',
    dimensionality: '2d',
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
      'Decodes and propagates one object mask from raw SAM 2.1 Hiera-Tiny features and caller weights. Successful frames update an imported spatial memory and pointer bank.',
    tests:
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/segment-anything-2/gpu-video-segment-anything-2.node.spec.ts',
      'modules/analysis/test/gpu-raster/segment-anything-2/sam2-video-review.spec.ts'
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
  GPUVideoSegmentAnything: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Predicts one object mask per RGB frame using caller-supplied EfficientTAM weights and a persistent spatial memory and object pointer bank.',
    tests:
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.node.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-operation.node.spec.ts',
      'modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything-operation.spec.ts'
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
      'Runs RF-DETR Nano or Small with caller-supplied weights and publishes a bounded prefix of clipped, scored planar detection boxes.',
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
  GPUDFineObjectDetectionHead: {
    package: `${PACKAGE}/raster-analysis`,
    summary:
      'Runs the D-FINE Nano or Small head on caller-supplied decoder tensors, references and weights and publishes a bounded prefix of clipped, scored planar boxes.',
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
      'Groups rows by a 32- or 64-bit key and computes kepler-style statistics per group and column entirely on the GPU, into a capacity-bounded table with ascending keys.',
    tests: 'modules/analysis/test/gpu-dataframe/group-statistics/gpu-group-statistics.spec.ts',
    documentation: 'docs/api/gpu-dataframe-analysis.md'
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
    additionalTests: [
      'modules/analysis/test/gpu-dataframe/asof-join/gpu-asof-join.node.spec.ts'
    ],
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
  GPUColumnProfile: {
    package: `${PACKAGE}/dataframe-analysis`,
    summary:
      'Fused per-column statistics panel (the kepler and Studio dataset stats panel), recomputed on the GPU every frame: count, null count, minimum, maximum, sum, mean.',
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
  CPUPairwiseResistanceOperation: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Computes effective resistance for the strict upper triangle of focal rows using a binary64 grounded-Laplacian solve on CPU.',
    tests: 'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.node.spec.ts',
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
    tests: 'modules/analysis/test/gpu-spatial-analysis/urban-ecology/pairwise-resistance.node.spec.ts',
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
      'Fits temporal and spatial response lags in a balanced panel by first-difference 2SLS with explicit instruments.',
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
  GPUPointCloudSurfaces: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Explicit cell-min DTM and cell-max DSM, with no interpolation or implicit datum conversion.',
    tests: 'modules/analysis/test/gpu-pointcloud/gpu-pointcloud-advanced.spec.ts',
    documentation: 'docs/api/pointcloud-analysis.md',
    dimensionality: '3d'
  },
  GPUPointCloudCoverageValidity: {
    package: `${PACKAGE}/pointcloud-analysis`,
    summary:
      'Converts point-cloud coverage bits to surface, terrain and canopy raster validity in the same 2D coverage-cell row domain: surface uses bit 1; terrain and canopy use bit 2, preserving valid zero ground elevations.',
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
      'Scores one embedded query against a resident codebook by float32 cosine and gathers scores, validity and original IDs by Gaussian row.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/feature-lifting/splat-codebook-query.node.spec.ts`],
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
    summary: 'Reconstructs the center, flat covariance and winding normal of each ordered point triplet.',
    tests: `${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.spec.ts`,
    additionalTests: [`${SPLAT_TEST_DIRECTORY}/triplet/gpu-splat-triplet.node.spec.ts`],
    documentation: SPLAT_DOCUMENTATION,
    contract: 'GPUSplatFromTripletProps',
    dimensionality: '3d',
    cardinality: 'fixed-sized',
    status: ['invalidCount', 'unresolvedCount'],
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
      'Groups Gaussian rows over supplied neighbor links using equal lifted labels or an inclusive score cutoff.',
    tests: `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-components.spec.ts`,
    additionalTests: [
      `${SPLAT_TEST_DIRECTORY}/feature-lifting/gpu-splat-semantic-components.node.spec.ts`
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
    summary: 'Encodes a Gaussian as its center and two oriented one-sigma endpoints, with IDs preserved.',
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
      'Decodes one framed GeoParquet row group and materializes one selected geometry column in source XY order.',
    tests: 'modules/analysis/test/geospatial/geoparquet-table/geoparquet-table.spec.ts',
    additionalTests: [
      'modules/analysis/test/geospatial/geoparquet-table/geoparquet-table.node.spec.ts'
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
    summary: 'Scores zero or one first-order REDCAP SSD cut on a caller-supplied forest.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-forest-cut.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/redcap-ssd-forest-cut/redcap-ssd-forest-cut.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy.md',
    contract: 'GPURedcapSSDForestCutProps',
    cardinality: 'source-sized',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'inputIncomplete', 'invalidCount', 'unresolvedCount'],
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
      'Evaluates fixed facility plans against equally probable demand or supplied cost scenarios and preserves candidate identities when ranking them.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/facility-scenario-evaluation.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/robust-facility/facility-scenario-evaluation.node.spec.ts'
    ],
    documentation: 'docs/api/gpu-spatial-analysis/operators-statistics.md',
    contract: 'GPUFacilityScenarioEvaluationProps',
    cardinality: 'mixed',
    topology: 'fixed',
    semantics: 'approximate',
    deterministic: true,
    status: ['complete', 'invalidCount', 'inputIncomplete'],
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
  GPUProbabilisticGeometry: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Publishes probability, interval and validity per aligned planar pair under isotropic Gaussian point error. Single-operand polygon containment supports independent or jointly Gaussian vertex errors and reports invalid draws, unresolved draws and certified component-ring contacts.',
    tests:
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry.spec.ts',
    additionalTests: [
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry.node.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/uncertain-polygon.spec.ts',
      'modules/analysis/test/gpu-spatial-analysis/probabilistic-geometry/uncertain-polygon.node.spec.ts'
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
  GPUObjectLineageChange: {
    package: `${PACKAGE}/gpu-spatial-analysis`,
    summary:
      'Joins selected persistent IDs to live lineage history, gathers semantic and appearance observations, and updates change probabilities for detections and surveyed misses while carrying evidence through coverage gaps.',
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
  }
};
