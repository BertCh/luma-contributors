// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisDataKind} from '../spatial-analysis-ontology';

/** Input and output data kinds of one operator. */
export type GPUAnalysisOperatorKinds = {
  inputs: readonly GPUSpatialAnalysisDataKind[];
  outputs: readonly GPUSpatialAnalysisDataKind[];
};

/** An intentional empty side, with the source-level reason it is not a dataset port. */
export type GPUAnalysisOperatorEmptyKindException = {
  role: 'helper' | 'handle';
  inputs?: string;
  outputs?: string;
};

/**
 * Only these named sides may be empty. A helper role alone never exempts an operator from the
 * completeness gate. Remove an exception when the operator gains a port on that side.
 */
export const GPU_ANALYSIS_OPERATOR_EMPTY_KIND_EXCEPTIONS: Readonly<
  Record<string, GPUAnalysisOperatorEmptyKindException>
> = Object.freeze({
  GPUParameterBuffer: Object.freeze({
    role: 'helper',
    inputs:
      'analysis-core/kernels/gpu-contributor-utils.ts: fills a parameters view from host values; it reads no analysis data port.'
  }),
  GPUSpatialJoinPrepared: Object.freeze({
    role: 'handle',
    outputs:
      'gpu-spatial-analysis/spatial-join/gpu-spatial-join-prepared.ts: exposes reusable bounds and BVH storage through a handle, with no output port.'
  })
});

/** Operators that expose a reusable handle rather than a data output. */
export const GPU_ANALYSIS_HANDLE_OPERATORS: readonly string[] = Object.freeze(
  Object.entries(GPU_ANALYSIS_OPERATOR_EMPTY_KIND_EXCEPTIONS)
    .filter(([, exception]) => exception.role === 'handle' && exception.outputs)
    .map(([exportName]) => exportName)
);

/**
 * Authoritative input and output kinds for individual operators, never capability-family unions.
 * Each kind was read from the operator's own props and outputs: a view of positions is `points`,
 * line offsets are `lines`, ring offsets are `polygons`, a `GPUSpatialWeights` port is
 * `spatial-weights`, a raster `grid` is `surface`, a column of per-row values is `attributes`, a
 * per-frame `parameters` view is `parameters` and a statistics or test report is `summary`.
 * Label kind convention (taken from the catalogue): the catalogue gives cluster labels (OPTICS,
 * HDBSCAN) and masks `attributes`, and `regions` only to contiguous regionalization and
 * segmentation (AZP, Max-P, Ward, region graphs). The rows here follow that: cluster labels,
 * selection masks and map colours are `attributes`, regionalization output is `regions`, and
 * operators that read a label column list both `attributes` and `regions`.
 * Inputs list `parameters` only when the operator has a per-frame `parameters` port, as populated
 * catalogue records do. A generator with no data input lists `parameters` alone. Each row names the
 * source file (relative to `modules/analysis/src`) and the ports that decided it.
 *
 * These static records populate the raw catalogue as well as the resolver. This module imports
 * types only: catalogue construction must never import the resolver, which queries the catalogue.
 * The completeness spec rejects absent operators, invalid kinds and unexplained empty sides.
 */
export const GPU_ANALYSIS_OPERATOR_KIND_RECORDS: Readonly<
  Record<string, GPUAnalysisOperatorKinds>
> = freezeKindRecords({
  // analysis-core/adaptive-time-step/gpu-adaptive-time-step.ts
  GPUAdaptiveTimeStep: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // analysis-core/active-set/gpu-active-set.ts: source flags, retained row IDs and compact status.
  GPUActiveSet: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // analysis-core/active-set/gpu-active-set-propagation.ts: grid masks, arrivals and work counts.
  GPUActiveSetPropagation: {inputs: ['surface'], outputs: ['surface', 'summary']},
  // analysis-core/certified-decision/gpu-certified-decision.ts
  GPUCertifiedDecision: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // analysis-core/counter-random-stream/gpu-counter-random-stream.ts
  GPUCounterRandomStream: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/dirty-region/gpu-dirty-region-invalidation.ts
  GPUDirtyRegionInvalidation: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // analysis-core/multilevel-monte-carlo/gpu-multilevel-monte-carlo.ts: packed settings and term estimates.
  GPUMultilevelMonteCarlo: {inputs: ['parameters'], outputs: ['summary']},
  // analysis-core/ensemble-kalman/gpu-ensemble-kalman-filter.ts
  GPUEnsembleKalmanFilter: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // analysis-core/ensemble-kalman/particle-localization/gpu-particle-filter-localization.ts
  GPUParticleFilterLocalization: {
    inputs: ['points', 'attributes', 'surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // analysis-core/contracts/gpu-pose-record-convert.ts
  GPUPoseRecordConvert: {
    inputs: ['attributes'],
    outputs: ['attributes']
  },
  // analysis-core/cma-es/gpu-ensemble-cma-es.ts: initial parameters, best parameters and loss/status.
  GPUEnsembleCMAES: {inputs: ['parameters'], outputs: ['parameters', 'summary']},
  // analysis-core/cma-es/gpu-ensemble-cma-es-batch.ts: candidate rows, common seed and score rows.
  GPUEnsembleCMAESBatch: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/kernels/pose-least-squares/gpu-pose-least-squares.ts
  GPUPoseLeastSquares: {inputs: ['points', 'attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/scenario-ensemble/gpu-scenario-ensemble.ts
  GPUScenarioEnsemble: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // testing/inverse-problem/inverse-problem-checks/twin-experiment.ts
  TwinExperiment: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // testing/inverse-problem/inverse-problem-checks/finite-difference-gradient-check.ts
  FiniteDifferenceGradientCheck: {inputs: ['attributes'], outputs: ['summary']},
  // testing/inverse-problem/inverse-problem-checks/adjoint-dot-product-check.ts
  AdjointDotProductCheck: {inputs: ['attributes'], outputs: ['summary']},
  // analysis-core/dense-network/gpu-dense-network.ts
  GPUDenseNetwork: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // analysis-core/neural-kernels/gpu-neural-kernel-set.ts
  GPUNeuralKernelSet: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-activation.ts
  GPUNeuralActivation: {inputs: ['attributes'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-convolution.ts
  GPUNeuralConvolution: {inputs: ['attributes'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-deformable-convolution.ts
  GPUNeuralDeformableConvolution: {inputs: ['attributes'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-depthwise-convolution.ts
  GPUNeuralDepthwiseConvolution: {inputs: ['attributes'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-flash-attention.ts
  GPUNeuralFlashAttention: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-mat-mul.ts
  GPUNeuralMatMul: {inputs: ['attributes'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-residual-layer-norm.ts
  GPUNeuralResidualLayerNorm: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/neural-kernels/gpu-neural-rotary-embedding.ts
  GPUNeuralRotaryEmbedding: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // analysis-core/neural-kernels/decode/gpu-neural-key-value-cache.ts
  GPUNeuralKeyValueCache: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // analysis-core/neural-kernels/decode/gpu-neural-decode-attention.ts
  GPUNeuralDecodeAttention: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // analysis-core/neural-kernels/decode/gpu-neural-mat-vec.ts
  GPUNeuralMatVec: {
    inputs: ['attributes'],
    outputs: ['attributes', 'summary']
  },
  // analysis-core/neural-kernels/decode/gpu-neural-rms-norm.ts
  GPUNeuralRMSNorm: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // analysis-core/neural-kernels/decode/gpu-neural-swi-glu.ts
  GPUNeuralSwiGLU: {
    inputs: ['attributes'],
    outputs: ['attributes', 'summary']
  },
  // analysis-core/neural-kernels/decode/gpu-neural-token-sampling.ts
  GPUNeuralTokenSampling: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/forest-inference/gpu-forest-inference.ts
  GPUForestInference: {inputs: ['attributes', 'surface', 'parameters'], outputs: ['attributes']},
  // dataframe-analysis/classification-agreement/gpu-classification-agreement.ts
  GPUClassificationAgreement: {inputs: ['attributes', 'surface'], outputs: ['attributes']},
  // dataframe-analysis/forest-training/gpu-forest-training.ts
  GPUForestTraining: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'parameters', 'summary']
  },
  // dataframe-analysis/permutation-importance/gpu-permutation-importance.ts
  GPUPermutationImportance: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // computation-record/computation-recorder.ts
  GPUComputationRecorder: {inputs: ['parameters'], outputs: ['summary']},
  // computation-record/gpu-snapshot-arena.ts
  GPUSnapshotArena: {inputs: ['parameters'], outputs: ['summary']},
  // computation-record/gpu-snapshot-tap.ts
  GPUSnapshotTap: {inputs: ['summary'], outputs: ['summary']},
  // computation-record/gpu-transfer-mask.ts
  GPUTransferMask: {inputs: ['attributes', 'pairs'], outputs: ['attributes']},
  // gpu-network/network-noding/gpu-network-noding.ts
  GPUNetworkNoding: {inputs: ['lines', 'parameters'], outputs: ['network', 'lines', 'attributes']},
  // gpu-network/network-accessibility/gpu-network-snapping.ts
  GPUNetworkSnapping: {
    inputs: ['points', 'network', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // gpu-network/network-line-graph/gpu-network-line-graph.ts
  GPUNetworkLineGraph: {inputs: ['network', 'attributes', 'parameters'], outputs: ['network']},
  // gpu-network/river-reaches/gpu-river-reaches.ts
  GPURiverReaches: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['network', 'attributes', 'summary']
  },
  // gpu-network/network-subgraph-filter/gpu-network-subgraph-filter.ts
  GPUNetworkSubgraphFilter: {
    inputs: ['network', 'attributes', 'time-series', 'parameters'],
    outputs: ['network', 'attributes', 'summary']
  },
  // gpu-network/network-coarsening/gpu-network-coarsening.ts
  GPUNetworkCoarsening: {
    inputs: ['network', 'attributes'],
    outputs: ['network', 'points', 'attributes', 'summary']
  },
  // gpu-network/graph-signal-filter/gpu-graph-signal-filter.ts
  GPUGraphSignalFilter: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/graph-signal-filter/graph-fourier/gpu-graph-fourier.ts
  GPUGraphFourier: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // gpu-network/graph-signal-filter/graph-neural-operator/gpu-graph-neural-operator.ts
  GPUGraphNeuralOperator: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/graph-coarsening/gpu-graph-coarsening.ts
  GPUGraphCoarsening: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['network', 'attributes', 'summary']
  },
  // gpu-network/graph-traversal-adapter/gpu-network-traversal-adapter.ts
  GPUNetworkTraversalAdapter: {inputs: ['network'], outputs: ['network']},
  // gpu-network/network-reachability/gpu-network-reachability.ts
  GPUNetworkReachability: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-analysis/gpu-network-path-extraction.ts
  GPUNetworkPathExtraction: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts
  GPUKShortestPaths: {inputs: ['network', 'attributes'], outputs: ['attributes', 'summary']},
  // gpu-network/alternative-routes/gpu-alternative-routes.ts
  GPUAlternativeRoutes: {inputs: ['network', 'attributes'], outputs: ['attributes', 'summary']},
  // gpu-network/network-optimization/gpu-network-point-routing.ts
  GPUNetworkPointRouting: {inputs: ['network', 'attributes'], outputs: ['attributes']},
  // gpu-network/network-optimization/delta-stepping-routing/gpu-network-delta-stepping-routing.ts
  GPUNetworkDeltaSteppingRouting: {inputs: ['network', 'attributes'], outputs: ['attributes']},
  // gpu-network/network-optimization/gpu-network-time-routing.ts
  GPUNetworkTimeRouting: {
    inputs: ['network', 'time-series', 'attributes'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/link-criticality/gpu-link-closure-criticality.ts
  GPULinkClosureCriticality: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/stop-tour/gpu-network-stop-tour.ts
  GPUNetworkStopTour: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // gpu-network/stop-tour/network-stop-tour-path-recipe.ts
  addNetworkStopTourLegPathRecipe: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/vehicle-relocation/gpu-vehicle-relocation.ts
  GPUVehicleRelocation: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/recipes/network-scenarios-recipe.ts
  addNetworkDisruptionRecipe: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-accessibility/gpu-network-cost-matrix.ts
  GPUNetworkCostMatrix: {inputs: ['network', 'attributes', 'parameters'], outputs: ['attributes']},
  // gpu-network/network-cost-table/gpu-network-cost-table.ts
  GPUNetworkCostTable: {inputs: ['network', 'parameters'], outputs: ['attributes']},
  // gpu-network/network-accessibility/gpu-network-accessibility.ts
  GPUNetworkAccessibility: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // gpu-network/network-cost-weights/gpu-network-cost-weights.ts
  GPUNetworkCostWeights: {inputs: ['attributes', 'parameters'], outputs: ['spatial-weights']},
  // gpu-network/terrain-edge-costs/gpu-terrain-edge-costs.ts
  GPUTerrainEdgeCosts: {
    inputs: ['lines', 'surface', 'attributes', 'parameters'],
    outputs: ['lines', 'attributes', 'summary']
  },
  // gpu-network/network-analysis/gpu-network-service-areas.ts
  GPUNetworkServiceAreas: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-capabilities/gpu-network-nearest-pois.ts
  GPUNetworkNearestPOIs: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-isochrones/gpu-network-isochrones.ts
  GPUNetworkIsochrones: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['surface', 'cells', 'polygons', 'render-geometry']
  },
  // gpu-network/network-optimization/gpu-network-rational-access.ts
  GPUNetworkRationalAccess: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/recipes/drive-time-catchment-recipe.ts
  addDriveTimeCatchmentRecipe: {
    inputs: ['network', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary', 'polygons']
  },
  // gpu-network/network-structure/gpu-network-strongly-connected-components.ts
  GPUNetworkStronglyConnectedComponents: {inputs: ['network'], outputs: ['attributes']},
  // gpu-network/network-structure/gpu-network-structure.ts
  GPUNetworkStructure: {inputs: ['network'], outputs: ['attributes']},
  // gpu-network/network-audit/gpu-network-audit.ts
  GPUNetworkAudit: {inputs: ['network', 'attributes', 'parameters'], outputs: ['attributes']},
  // gpu-network/network-statistics/gpu-network-statistics.ts
  GPUNetworkStatistics: {inputs: ['network', 'attributes', 'parameters'], outputs: ['summary']},
  // gpu-network/network-capabilities/gpu-street-statistics.ts
  GPUStreetStatistics: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // gpu-network/network-capabilities/street-simplification/gpu-street-simplification.ts
  GPUStreetSimplification: {
    inputs: ['network', 'points', 'attributes'],
    outputs: ['network', 'attributes']
  },
  // gpu-network/network-capabilities/street-simplification/gpu-street-turn-angles.ts
  GPUStreetTurnAngles: {
    inputs: ['network', 'attributes', 'pairs'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-analysis/gpu-network-analytics-columns.ts
  GPUNetworkAnalyticsColumns: {inputs: ['network'], outputs: ['attributes', 'summary']},
  // gpu-network/network-analysis/gpu-network-neighborhood.ts
  GPUNetworkNeighborhood: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-network/network-centrality/gpu-network-centrality.ts
  GPUNetworkCentrality: {inputs: ['network', 'attributes', 'parameters'], outputs: ['attributes']},
  GPUNetworkCentralityScheduleStep: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-network/network-optimization/gpu-network-louvain.ts
  GPUNetworkLouvain: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-optimization/gpu-network-flow.ts
  GPUNetworkFlow: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-optimization/network-circulation/gpu-network-circulation.ts
  GPUNetworkCirculation: {
    inputs: ['network', 'attributes'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/traffic-assignment/gpu-traffic-assignment.ts
  GPUTrafficAssignment: {
    inputs: ['network', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-optimization/gpu-network-facility-optimization.ts
  GPUNetworkFacilityOptimization: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median.ts
  GPUCapacitatedPMedian: {
    inputs: ['attributes'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/recipes/network-scenarios-recipe.ts
  addFacilityScenarioRecipe: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-k-function/gpu-network-k-function.ts
  GPUNetworkKFunction: {inputs: ['points', 'network', 'parameters'], outputs: ['summary']},
  // gpu-network/network-point-process/gpu-network-inhomogeneous-k.ts
  GPUNetworkInhomogeneousK: {inputs: ['network', 'attributes', 'parameters'], outputs: ['summary']},
  // gpu-network/network-point-process/gpu-network-kernel-density.ts
  GPUNetworkKernelDensity: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-network/map-matching/gpu-map-matching.ts
  GPUMapMatching: {
    inputs: ['trajectories', 'network', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-network/flow-aggregation/gpu-map-matched-edge-volumes.ts
  GPUMapMatchedEdgeVolumes: {inputs: ['attributes'], outputs: ['pairs', 'attributes']},
  // gpu-network/synthetic-scenes/gpu-synthetic-road-scene.ts
  GPUSyntheticRoadScene: {
    inputs: ['attributes', 'parameters'],
    outputs: ['network', 'trajectories', 'pairs', 'attributes', 'summary']
  },
  // gpu-network/network-time-geography/gpu-network-potential-path-area.ts
  GPUNetworkPotentialPathArea: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-network/network-time-geography/gpu-network-travel-time-percentiles.ts
  GPUNetworkTravelTimePercentiles: {
    inputs: ['network', 'time-series', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-network/flow-aggregation/gpu-flow-aggregation.ts
  GPUFlowAggregation: {
    inputs: ['points', 'attributes', 'time-series', 'parameters'],
    outputs: ['pairs', 'attributes']
  },
  // gpu-network/flow-aggregation/gpu-radiation-flow-model.ts
  GPURadiationFlowModel: {inputs: ['points', 'attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/radiation-flow-model/gpu-scalable-radiation-flow-model.ts
  GPUScalableRadiationFlowModel: {inputs: ['points', 'attributes'], outputs: ['attributes']},
  // gpu-network/flow-aggregation/gpu-kernel-flow-smoothing.ts
  GPUKernelFlowSmoothing: {inputs: ['points', 'attributes', 'parameters'], outputs: ['attributes']},
  // gpu-network/recipes/track-quality-recipe.ts
  addTrackQualityRecipe: {
    inputs: ['trajectories', 'network', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-network/adjacency-matrix/gpu-adjacency-matrix.ts
  GPUAdjacencyMatrix: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-network/adjacency-matrix/adjacency-matrix-order.ts
  GPUAdjacencyMatrixOrder: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-network/edge-bundling/gpu-edge-bundling.ts
  GPUEdgeBundling: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['lines', 'render-geometry']
  },
  // gpu-terrain/hydrology/gpu-terrain-flow.ts
  GPUTerrainFlow: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/forcing-schedule/gpu-forcing-schedule.ts
  GPUForcingSchedule: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/surface-runoff/gpu-terrain-surface-runoff.ts
  GPUTerrainSurfaceRunoff: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/surface-runoff/scenario-evaluator/terrain-runoff-cma-es-model.ts
  createGPUTerrainRunoffCMAESModel: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/surface-runoff/scenario-evaluator/gpu-terrain-runoff-multilevel-monte-carlo.ts
  GPUTerrainRunoffMultilevelMonteCarlo: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/surface-runoff/scenario-evaluator/scenario-ensemble/gpu-terrain-runoff-ensemble.ts
  GPUTerrainRunoffEnsemble: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/surface-runoff/shock-flow/gpu-terrain-shallow-water-runoff.ts
  GPUTerrainShallowWaterRunoff: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/tracer-transport/gpu-raster-tracer-transport.ts
  GPURasterTracerTransport: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/inundation-record/gpu-raster-inundation-record.ts
  GPURasterInundationRecord: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/infiltration/gpu-raster-infiltration.ts
  GPURasterInfiltration: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/hydraulic-erosion/gpu-terrain-hydraulic-erosion.ts
  GPUTerrainHydraulicErosion: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/sediment-transport/gpu-terrain-sediment-transport.ts
  GPUTerrainSedimentTransport: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/stream-power-erosion/gpu-terrain-stream-power-erosion.ts
  GPUTerrainStreamPowerErosion: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble.ts
  GPUTerrainRockfallEnsemble: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/slope-stability/gpu-terrain-slope-stability.ts
  GPUTerrainSlopeStability: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/vegetation-stand/gpu-vegetation-stand-model.ts
  GPUVegetationStandModel: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/traversability-cost/gpu-terrain-traversability-cost.ts
  GPUTerrainTraversabilityCost: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-processing/gpu-terrain-flow-fractions.ts
  GPUTerrainFlowFractions: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-processing/gpu-terrain-branching-flow.ts
  GPUTerrainBranchingFlow: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts
  GPUTerrainTiledFlow: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/paged-depression-fill/terrain-paged-depression-fill.ts
  TerrainPagedDepressionFill: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/paged-depression-fill/d8-accumulation/terrain-paged-d8-accumulation.ts
  TerrainPagedD8Accumulation: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/terrain-processing/branching-flow-paging/terrain-paged-branching-flow.ts
  TerrainPagedBranchingFlow: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/hydrology/gpu-terrain-flow-distance.ts
  GPUTerrainFlowDistance: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/hydrology/pour-point-snap/gpu-terrain-pour-point-snap.ts
  GPUTerrainPourPointSnap: {
    inputs: ['surface', 'cells', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes', 'summary']
  },
  // gpu-terrain/hydrology/gpu-terrain-watersheds.ts
  GPUTerrainWatersheds: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/hydrology/gpu-terrain-stream-order.ts
  GPUTerrainStreamOrder: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/hydrology/gpu-terrain-stream-network.ts
  GPUTerrainStreamNetwork: {inputs: ['surface'], outputs: ['lines', 'attributes']},
  // gpu-terrain/hydrology/gpu-terrain-height-above-drainage.ts
  GPUTerrainHeightAboveDrainage: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/static-inundation/static-inundation-recipe.ts
  addTerrainStaticInundationRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-terrain/hydrology/gpu-terrain-hydrologic-indices.ts
  GPUTerrainHydrologicIndices: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-processing/gpu-terrain-catchment-summary.ts
  GPUTerrainCatchmentSummary: {inputs: ['surface'], outputs: ['summary']},
  // gpu-terrain/terrain-processing/gpu-terrain-breach.ts
  GPUTerrainBreach: {
    inputs: ['surface', 'attributes'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // gpu-terrain/terrain-processing/gpu-terrain-depression-hierarchy.ts
  GPUTerrainDepressionHierarchy: {
    inputs: ['surface', 'attributes'],
    outputs: ['surface', 'attributes']
  },
  // gpu-terrain/terrain-decode/gpu-terrain-spike-repair.ts
  GPUTerrainSpikeRepair: {inputs: ['surface'], outputs: ['surface', 'summary']},
  // gpu-terrain/terrain-decode/gpu-terrain-rgb-decode.ts
  GPUTerrainRGBDecode: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration.ts
  GPUTerrainDEMCoregistration: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/dem-difference/gpu-terrain-dem-difference.ts
  GPUTerrainDEMDifference: {inputs: ['surface', 'parameters'], outputs: ['summary']},
  // gpu-terrain/terrain-analysis/gpu-terrain-derivatives.ts
  GPUTerrainDerivatives: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-curvature/gpu-terrain-curvature.ts
  GPUTerrainCurvature: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/topographic-position/gpu-terrain-ruggedness.ts
  GPUTerrainRuggedness: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/topographic-position/gpu-terrain-vector-ruggedness.ts
  GPUTerrainVectorRuggedness: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-analysis/gpu-terrain-contours.ts
  GPUTerrainContours: {inputs: ['surface', 'parameters'], outputs: ['lines']},
  // gpu-terrain/terrain-adaptive-mesh/gpu-terrain-adaptive-mesh.ts
  GPUTerrainAdaptiveMesh: {inputs: ['surface', 'parameters'], outputs: ['triangle-mesh']},
  // gpu-terrain/topographic-position/gpu-terrain-topographic-position.ts
  GPUTerrainTopographicPosition: {inputs: ['surface'], outputs: ['surface']},
  // gpu-terrain/topographic-position/gpu-terrain-weiss-landforms.ts
  GPUTerrainWeissLandforms: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/geomorphons/gpu-geomorphons.ts
  GPUGeomorphons: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-features/gpu-terrain-critical-points.ts
  GPUTerrainCriticalPoints: {inputs: ['surface'], outputs: ['surface', 'summary']},
  // gpu-terrain/terrain-features/gpu-terrain-summits.ts
  GPUTerrainSummits: {inputs: ['surface', 'parameters'], outputs: ['surface', 'attributes']},
  // gpu-terrain/terrain-features/gpu-terrain-peak-snap.ts
  GPUTerrainPeakSnap: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // gpu-terrain/terrain-features/gpu-profile-peaks.ts
  GPUProfilePeaks: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/terrain-analysis/gpu-terrain-viewshed.ts
  GPUTerrainViewshed: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-analysis/gpu-terrain-line-of-sight.ts
  GPUTerrainLineOfSight: {inputs: ['surface', 'points', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/terrain-analysis/gpu-terrain-cumulative-viewshed.ts
  GPUTerrainCumulativeViewshed: {inputs: ['surface', 'points', 'parameters'], outputs: ['surface']},
  // gpu-terrain/camera-range-image/gpu-terrain-camera-range-image.ts
  GPUTerrainCameraRangeImage: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-terrain/photo-terrain-drape/gpu-photo-terrain-drape.ts
  GPUPhotoTerrainDrape: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // gpu-terrain/skyline-camera-pose/gpu-skyline-camera-pose.ts
  GPUSkylineCameraPose: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // gpu-terrain/point-horizon/gpu-point-horizon-profile.ts
  GPUPointHorizonProfile: {inputs: ['surface', 'points', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/point-horizon/gpu-point-horizon-visibility.ts
  GPUPointHorizonVisibility: {inputs: ['surface', 'points', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/sensor-placement/gpu-viewshed-coverage-placement.ts
  GPUViewshedCoveragePlacement: {
    inputs: ['pairs', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-terrain/sensor-placement/viewshed-coverage-masks-recipe.ts
  addViewshedCoverageMasksRecipe: {inputs: ['surface', 'parameters'], outputs: ['pairs']},
  // gpu-terrain/virtual-depth-camera/gpu-virtual-depth-camera.ts
  GPUVirtualDepthCamera: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/noise-propagation/gpu-terrain-noise-propagation.ts
  GPUTerrainNoisePropagation: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // gpu-terrain/radio-coverage/gpu-terrain-radio-coverage.ts
  GPUTerrainRadioCoverage: {inputs: ['surface', 'points', 'parameters'], outputs: ['surface']},
  // gpu-terrain/sky-visibility/gpu-sky-visibility-dilution.ts
  GPUSkyVisibilityDilution: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // gpu-terrain/terrain-illumination/gpu-solar-position.ts
  GPUSolarPosition: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/terrain-illumination/gpu-terrain-horizon.ts
  GPUTerrainHorizon: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow.ts
  GPUTerrainCastShadow: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/incremental-terrain-cast-shadow/gpu-incremental-terrain-cast-shadow.ts
  GPUIncrementalTerrainCastShadow: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-illumination/gpu-solar-shadow-mask.ts
  GPUSolarShadowMask: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-illumination/gpu-solar-irradiance.ts
  GPUSolarIrradiance: {inputs: ['surface', 'attributes', 'parameters'], outputs: ['surface']},
  // gpu-terrain/mean-radiant-temperature/gpu-mean-radiant-temperature.ts
  GPUMeanRadiantTemperature: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-recipe.ts
  addMeanRadiantTemperatureRecipe: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/roof-statistics/roof-statistics-recipe.ts
  addRoofStatisticsRecipe: {inputs: ['surface', 'polygons', 'parameters'], outputs: ['attributes']},
  // gpu-terrain/urban-surface/urban-surface-recipe.ts
  addUrbanSunJourneyRecipe: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  addUrbanSurfaceRecipe: {
    inputs: ['surface', 'polygons', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // gpu-terrain/relief-visualization/gpu-simple-local-relief.ts
  GPUSimpleLocalRelief: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/relief-visualization/gpu-multi-scale-relief.ts
  GPUMultiScaleRelief: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/relief-visualization/gpu-local-dominance.ts
  GPULocalDominance: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/relief-visualization/gpu-relief-blend.ts
  GPUReliefBlend: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-illumination/gpu-relief-shading.ts
  GPUReliefShading: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-illumination/gpu-texture-shading.ts
  GPUTextureShading: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-terrain/terrain-flow-field/gpu-terrain-flow-field.ts
  GPUTerrainFlowField: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-algebra/gpu-raster-arithmetic.ts
  GPURasterArithmetic: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-diffusion/gpu-raster-diffusion.ts
  GPURasterDiffusion: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/acoustic-wave/gpu-acoustic-wave-field.ts
  GPUAcousticWaveField: {
    inputs: ['surface', 'voxel-grid', 'points', 'time-series', 'parameters'],
    outputs: ['surface', 'voxel-grid', 'time-series', 'summary']
  },
  // raster-analysis/spectral-poisson/gpu-raster-spectral-poisson.ts
  GPURasterSpectralPoisson: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/terrain-wind/gpu-raster-terrain-wind.ts
  GPURasterTerrainWind: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/view-factor-radiosity/gpu-view-factor-hits.ts
  GPUViewFactorHits: {
    inputs: ['surface', 'parameters'],
    outputs: ['spatial-weights', 'attributes', 'summary']
  },
  // raster-analysis/view-factor-radiosity/gpu-radiosity-solve.ts
  GPURadiositySolve: {
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/reaction-diffusion/gpu-reaction-diffusion.ts
  GPUReactionDiffusion: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/cellular-automaton/gpu-raster-cellular-automaton.ts
  GPURasterCellularAutomaton: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/wave-function-collapse/gpu-wave-function-collapse.ts
  GPUWaveFunctionCollapse: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/wave-function-collapse/gpu-wave-function-collapse-propagation.ts
  GPUWaveFunctionCollapsePropagation: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton.ts
  GPUNeuralCellularAutomaton: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/physarum-network/gpu-physarum-network.ts
  GPUPhysarumNetwork: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'points', 'summary']
  },
  // raster-analysis/tensor-street-tracing/gpu-tensor-field-street-tracing.ts
  GPUTensorFieldStreetTracing: {
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'network', 'surface']
  },
  // gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction.ts
  GPUStreetParcelExtraction: {inputs: ['network'], outputs: ['polygons', 'attributes', 'summary']},
  // gpu-network/tensor-street-tracing/street-parcel-extraction/street-parcel-subdivision/gpu-street-parcel-subdivision.ts
  GPUStreetParcelSubdivision: {
    inputs: ['polygons', 'parameters'],
    outputs: ['polygons', 'attributes', 'summary']
  },
  // raster-analysis/raster-algebra/gpu-raster-conditional.ts
  GPURasterConditional: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-algebra/gpu-raster-reclassify.ts
  GPURasterReclassify: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/raster-algebra/gpu-weighted-overlay.ts
  GPUWeightedOverlay: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/raster-algebra/gpu-raster-cell-statistics.ts
  GPURasterCellStatistics: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/block-codec/gpu-raster-block-codec.ts
  GPURasterBlockCodec: {
    inputs: ['surface', 'compressed-raster', 'parameters'],
    outputs: ['compressed-raster', 'surface', 'attributes']
  },
  // raster-analysis/block-compressed-statistics/gpu-raster-block-compressed-statistics.ts
  GPURasterBlockCompressedStatistics: {
    inputs: ['compressed-raster', 'attributes', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/wavelet-transform/gpu-raster-wavelet-transform.ts
  GPURasterWaveletTransform: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/wavelet-transform/temporal/gpu-raster-temporal-wavelet-transform.ts
  GPURasterTemporalWaveletTransform: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'time-series', 'summary']
  },
  // raster-analysis/analysis-aware-codec/gpu-analysis-aware-codec-selection.ts
  GPUAnalysisAwareCodecSelection: {
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/neural-field/gpu-raster-neural-field.ts
  GPURasterNeuralField: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'parameters', 'summary']
  },
  // raster-analysis/neural-tile-codec/gpu-raster-neural-tile-codec.ts
  GPURasterNeuralTileCodec: {
    inputs: ['surface', 'compressed-raster', 'parameters'],
    outputs: ['compressed-raster', 'surface', 'attributes', 'summary']
  },
  // raster-analysis/representation-error/gpu-representation-error-report.ts
  GPURepresentationErrorReport: {
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/prediction-confidence/gpu-raster-prediction-confidence.ts
  GPURasterPredictionConfidence: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/variance-products/gpu-raster-gaussian-exceedance.ts
  GPURasterGaussianExceedance: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/variance-products/gpu-raster-change-significance.ts
  GPURasterChangeSignificance: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts
  GPURasterContrastEqualization: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-stretch/gpu-raster-stretch.ts
  GPURasterStretch: {
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/gpu-raster-spectral-indices.ts
  GPURasterNDWI: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-spectral-indices.ts
  GPURasterNBR: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-spectral-indices.ts
  GPURasterEVI: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-spectral-indices.ts
  GPURasterSAVI: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/quality-mask/gpu-raster-quality-mask.ts: QA band, policy, grid masks and status.
  GPURasterQualityMask: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/remote-sensing/gpu-raster-spectral-unmixing.ts
  GPURasterSpectralUnmixing: {inputs: ['surface', 'attributes'], outputs: ['surface']},
  // raster-analysis/spectral-classification/gpu-raster-spectral-classification.ts
  GPURasterSpectralClassification: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-endmember-discovery.ts
  GPURasterEndmemberDiscovery: {
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-isra.ts
  GPURasterSpectralISRA: {inputs: ['surface', 'attributes', 'parameters'], outputs: ['surface']},
  // raster-analysis/remote-sensing/spectral-unmixing/gpu-raster-spectral-nmf.ts
  GPURasterSpectralNMF: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/pansharpen/gpu-raster-pansharpen.ts
  GPURasterPansharpen: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/dark-object-correction/gpu-raster-dark-object-correction.ts
  GPURasterDarkObjectCorrection: {inputs: ['surface'], outputs: ['surface', 'summary']},
  // raster-analysis/focal-pairs/gpu-raster-focal-pairs.ts
  GPURasterFocalPairs: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-rank-filter.ts
  GPURasterRankFilter: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/remote-sensing/gpu-raster-texture.ts
  GPURasterTexture: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/structure-tensor/gpu-raster-structure-tensor.ts
  GPURasterStructureTensor: {inputs: ['surface', 'parameters'], outputs: ['surface', 'attributes']},
  // raster-analysis/radar-backscatter/gpu-raster-backscatter.ts
  GPURasterBackscatter: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/radar-backscatter/gpu-lee-speckle-filter.ts
  GPURasterLeeSpeckleFilter: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/radar-backscatter/gpu-tessera-radar-pack.ts
  GPUTesseraRadarPack: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['time-series', 'summary']
  },
  // raster-analysis/radar-backscatter/gpu-galileo-radar-normalize.ts
  GPUGalileoRadarNormalize: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/gpu-raster-fill-nodata.ts
  GPURasterFillNoData: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/fill-provenance/gpu-raster-fill-provenance.ts
  GPURasterFillProvenance: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/gpu-raster-reconstruction.ts
  GPURasterReconstruction: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-reconstruction.ts
  GPURasterFillHoles: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-skeleton.ts
  GPURasterSkeleton: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/road-extraction/road-extraction-recipe.ts
  addRoadExtractionRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'network', 'surface']
  },
  // raster-analysis/road-extraction/tiled-preparation/gpu-road-tile-preparation.ts
  GPURoadTilePreparation: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/road-extraction/road-extraction-recipe.ts
  addPreparedRoadExtractionRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'network', 'surface']
  },
  // raster-analysis/road-extraction/endpoint-stitching/gpu-road-endpoint-stitching.ts
  GPURoadEndpointStitching: {
    inputs: ['surface', 'network', 'parameters'],
    outputs: ['network', 'summary']
  },
  // raster-analysis/road-extraction/road-extraction-cost-matrix.ts
  addRoadExtractionCostMatrix: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/skeleton-network/gpu-raster-skeleton-network.ts
  GPURasterSkeletonNetwork: {
    inputs: ['surface', 'parameters'],
    outputs: ['network', 'lines', 'summary']
  },
  // raster-analysis/skeleton-network/physarum-trail-network/physarum-trail-network-recipe.ts
  addPhysarumTrailNetworkRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['network', 'lines', 'summary']
  },
  // raster-analysis/gpu-raster-skeleton.ts
  GPURasterMedialAxis: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/gpu-raster-watershed-segmentation.ts
  GPURasterWatershedSegmentation: {inputs: ['surface', 'regions'], outputs: ['regions']},
  // raster-analysis/object-classification/object-classification-recipe.ts
  addRasterObjectClassificationRecipe: {
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'surface', 'polygons', 'summary']
  },
  // raster-analysis/superpixels/gpu-raster-superpixels.ts
  GPURasterSuperpixels: {inputs: ['surface', 'parameters'], outputs: ['regions', 'summary']},
  // raster-analysis/remote-sensing/gpu-raster-region-graph.ts
  GPURasterRegionGraph: {inputs: ['surface', 'regions'], outputs: ['network', 'regions']},
  // raster-analysis/scalar-field-persistence/gpu-scalar-field-persistence.ts
  GPUScalarFieldPersistence: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'regions', 'pairs', 'summary']
  },
  // raster-analysis/segmentation-topology-cleanup/gpu-segmentation-topology-cleanup.ts
  GPUSegmentationTopologyCleanup: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary']
  },
  // raster-analysis/connected-components/gpu-raster-connected-components.ts
  GPURasterConnectedComponents: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'regions', 'attributes', 'summary']
  },
  // raster-analysis/connected-components/frontiers/gpu-raster-occupancy-frontiers.ts
  GPURasterOccupancyFrontiers: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'regions', 'attributes', 'summary']
  },
  // raster-analysis/tile-seam-reconciliation/gpu-tile-seam-reconciliation.ts
  GPUTileSeamReconciliation: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary']
  },
  // raster-analysis/raster-watershed/seam-evidence/gpu-raster-watershed-seam-evidence.ts
  GPURasterWatershedSeamEvidence: {
    inputs: ['surface', 'regions', 'attributes', 'summary'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/tile-seam-reconciliation/gpu-tiled-segmentation-topology-cleanup.ts
  GPUTiledSegmentationTopologyCleanup: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary']
  },
  // raster-analysis/raster-patches/gpu-raster-patch-metrics.ts
  GPURasterPatchMetrics: {inputs: ['surface', 'regions', 'parameters'], outputs: ['attributes']},
  // raster-analysis/raster-patches/gpu-raster-sieve.ts
  GPURasterSieve: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary']
  },
  // raster-analysis/instance-deduplication/gpu-instance-deduplication.ts
  GPUInstanceDeduplication: {
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary']
  },
  // raster-analysis/distance-field/gpu-distance-field.ts
  GPUDistanceField: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/weighted-voronoi/gpu-weighted-voronoi-field.ts
  GPUWeightedVoronoiField: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/signed-distance-field/gpu-signed-distance-field.ts
  GPUSignedDistanceField: {inputs: ['polygons', 'parameters'], outputs: ['surface', 'summary']},
  // gpu-spatial-analysis/mesh-signed-distance-field/gpu-mesh-signed-distance-field.ts
  GPUMeshSignedDistanceField: {
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['voxel-grid', 'summary']
  },
  // raster-analysis/cost-distance/gpu-cost-distance.ts
  GPUCostDistance: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/cost-distance/gpu-cost-distance-path.ts
  GPUCostDistancePath: {inputs: ['surface', 'attributes'], outputs: ['attributes']},
  // raster-analysis/cost-distance/spline-trajectory/gpu-spline-trajectory-fit.ts
  GPUSplineTrajectoryFit: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/cost-distance/mppi-controller/gpu-mppi-controller.ts
  GPUMPPIController: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary']
  },
  // raster-analysis/travel-time/gpu-raster-travel-time.ts
  GPURasterTravelTime: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  GPUNearshoreWaves: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/wave-refraction/gpu-wave-refraction.ts
  GPUWaveRefraction: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/wave-refraction/gpu-wave-breaking.ts
  GPUWaveBreaking: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/wave-refraction/gpu-wave-kinematic-bathymetry.ts
  GPUWaveKinematicBathymetry: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/wave-refraction/gpu-surf-zone-metrics.ts
  GPUSurfZoneMetrics: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/crowd-simulation/gpu-crowd-simulation.ts
  GPUCrowdSimulation: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'surface', 'attributes', 'summary']
  },
  // raster-analysis/fire-spread/gpu-raster-fire-spread.ts
  GPURasterFireSpread: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/fire-spread/scenario-ensemble/gpu-raster-fire-spread-ensemble.ts
  GPURasterFireSpreadEnsemble: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/fire-spread/fuel-to-spread-rate/gpu-raster-fire-fuel.ts
  GPURasterFireFuel: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/gpu-raster-walking-cost.ts
  GPURasterWalkingCost: {inputs: ['surface', 'attributes', 'parameters'], outputs: ['surface']},
  // raster-analysis/polygon-rasterization/gpu-polygon-rasterization.ts
  GPUPolygonRasterization: {inputs: ['polygons', 'parameters'], outputs: ['surface']},
  // raster-analysis/polygon-attribute-burn/gpu-polygon-attribute-burn.ts
  GPUPolygonAttributeBurn: {
    inputs: ['surface', 'polygons', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/polygon-rasterization/gpu-raster-join.ts
  GPURasterJoin: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/raster-zonal-statistics/gpu-raster-zonal-statistics.ts
  GPURasterZonalStatistics: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/raster-zonal-distribution/gpu-raster-zonal-distribution.ts
  GPURasterZonalDistribution: {
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/windowed-execution/gpu-raster-window-reduction.ts
  GPURasterWindowReduction: {inputs: ['surface', 'parameters'], outputs: ['attributes', 'summary']},
  // raster-analysis/windowed-execution/raster-window-execution.ts
  RasterWindowExecution: {inputs: ['surface', 'parameters'], outputs: ['attributes', 'summary']},
  // raster-analysis/gpu-raster-fractional-coverage.ts
  GPURasterFractionalCoverage: {
    inputs: ['polygons', 'parameters'],
    outputs: ['pairs', 'attributes']
  },
  // raster-analysis/gpu-raster-fractional-coverage.ts
  GPURasterFractionalZonalStatistics: {
    inputs: ['surface', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/gpu-raster-fractional-categorical-statistics.ts
  GPURasterFractionalCategoricalStatistics: {
    inputs: ['surface', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/gpu-raster-fractional-zonal-distribution.ts
  GPURasterFractionalZonalDistribution: {
    inputs: ['surface', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/isolines/gpu-isolines.ts
  GPUIsolines: {inputs: ['surface', 'parameters'], outputs: ['lines', 'attributes']},
  // raster-analysis/isolines/gpu-isobands.ts
  GPUIsobands: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'lines', 'render-geometry']
  },
  // raster-analysis/isolines/gpu-isoband-rings.ts
  GPUIsobandRings: {inputs: ['surface', 'parameters'], outputs: ['polygons', 'attributes']},
  // raster-analysis/contour-boxplot/gpu-contour-boxplot.ts
  GPUContourBoxplot: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/contour-boxplot/contour-boxplot-vector-recipe.ts
  addContourBoxplotVectorRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['polygons', 'attributes']
  },
  // raster-analysis/mask-polygons/gpu-raster-mask-polygons.ts
  GPURasterMaskPolygons: {inputs: ['surface', 'parameters'], outputs: ['polygons', 'attributes']},
  // raster-analysis/raster-to-points/gpu-raster-to-points.ts
  GPURasterToPoints: {inputs: ['surface', 'parameters'], outputs: ['points', 'attributes']},
  // gpu-spatial-analysis/raster-mask-polygon-simplification/gpu-raster-mask-polygon-simplification.ts
  GPURasterMaskPolygonSimplification: {
    inputs: ['polygons', 'attributes', 'parameters'],
    outputs: ['polygons', 'attributes']
  },
  // raster-analysis/volume-isosurface/gpu-volume-isosurface.ts
  GPUVolumeIsosurface: {inputs: ['voxel-grid', 'parameters'], outputs: ['triangle-mesh']},
  // raster-analysis/voxelization/volume-gradient/gpu-volume-gradient.ts
  GPUVolumeGradient: {inputs: ['voxel-grid', 'parameters'], outputs: ['voxel-grid']},
  // raster-analysis/empty-space-skip/gpu-empty-space-skip-field.ts
  GPUEmptySpaceSkipField: {inputs: ['surface', 'voxel-grid'], outputs: ['surface', 'voxel-grid']},
  // raster-analysis/empty-space-skip/nested-empty-space-skip/gpu-nested-empty-space-skip-traversal.ts
  GPUNestedEmptySpaceSkipTraversal: {inputs: ['voxel-grid', 'ray-batch'], outputs: ['attributes']},
  // raster-analysis/voxelization/gpu-volume-voxelization.ts
  GPUVolumeVoxelization: {
    inputs: ['polygons', 'triangle-mesh', 'points', 'parameters'],
    outputs: ['voxel-grid']
  },
  // raster-analysis/voxelization/semantic-voxel-fusion/gpu-semantic-voxel-fusion.ts
  GPUSemanticVoxelFusion: {
    inputs: ['surface', 'attributes', 'voxel-grid', 'parameters', 'points'],
    outputs: ['voxel-grid', 'attributes']
  },
  // raster-analysis/voxelization/depth-tsdf-fusion/gpu-depth-tsdf-fusion.ts
  GPUDepthTSDFFusion: {
    inputs: ['surface', 'voxel-grid', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'attributes', 'summary']
  },
  // raster-analysis/voxelization/depth-tsdf-fusion/gpu-tsdf-esdf.ts
  GPUTSDFESDF: {
    inputs: ['voxel-grid', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'attributes', 'summary']
  },
  // raster-analysis/birds-eye-view-fusion/gpu-birds-eye-view-fusion.ts
  GPUBirdsEyeViewFusion: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/voxelization/occupancy-fusion/gpu-volume-occupancy-fusion.ts
  GPUVolumeOccupancyFusion: {
    inputs: ['points', 'voxel-grid', 'parameters'],
    outputs: ['voxel-grid']
  },
  // raster-analysis/label-surface-nets/gpu-label-surface-nets.ts
  GPULabelSurfaceNets: {
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh', 'attributes']
  },
  // raster-analysis/particle-advection/gpu-particle-advection.ts
  GPUParticleAdvection: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['points', 'lines', 'attributes']
  },
  // raster-analysis/flow-pathlines/gpu-flow-pathlines.ts
  GPUFlowPathlines: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['trajectories', 'lines', 'attributes']
  },
  // raster-analysis/flow-pathlines/ribbon-frames/gpu-flow-ribbon-frames.ts
  GPUFlowRibbonFrames: {
    inputs: ['trajectories', 'parameters'],
    outputs: ['lines', 'attributes']
  },
  // raster-analysis/flow-texture/differentiable-field-sampling/gpu-differentiable-field-sampling.ts
  GPUDifferentiableFieldSampling: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/flow-texture/differentiable-field-sampling/gpu-flow-parameter-inverse.ts
  GPUFlowParameterInverse: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['summary']
  },
  // raster-analysis/lagrangian-diagnostics/gpu-lagrangian-flow-map.ts
  GPULagrangianFlowMap: {
    inputs: ['surface', 'points', 'regions', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // raster-analysis/lagrangian-vortex/gpu-lagrangian-vortex-boundaries.ts
  GPULagrangianVortexBoundaries: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/residence-time/gpu-residence-time.ts
  GPUResidenceTime: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/particle-footprint/gpu-particle-footprint.ts
  GPUParticleFootprint: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary']
  },
  // raster-analysis/lagrangian-diagnostics/gpu-scalar-field-ridges.ts
  GPUScalarFieldRidges: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/vector-field-topology/gpu-vector-field-topology.ts
  GPUVectorFieldTopology: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary']
  },
  // raster-analysis/tensor-field/gpu-tensor-field-eigen.ts
  GPUTensorFieldEigen: {
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['attributes']
  },
  // raster-analysis/lagrangian-diagnostics/gpu-finite-time-lyapunov-exponent.ts
  GPUFiniteTimeLyapunovExponent: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/variational-lcs/gpu-variational-hyperbolic-lcs.ts
  GPUVariationalHyperbolicLCS: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'lines', 'attributes', 'summary']
  },
  // raster-analysis/flow-texture/gpu-line-integral-convolution.ts
  GPULineIntegralConvolution: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/flow-texture/gpu-streamlines.ts
  GPUStreamlines: {inputs: ['surface', 'parameters'], outputs: ['lines', 'attributes']},
  // raster-analysis/raster-window/gpu-raster-window.ts
  GPURasterWindow: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/gpu-raster-reprojection.ts
  GPURasterReprojection: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/gcp-warp/gpu-raster-gcp-warp.ts
  GPURasterGCPWarp: {inputs: ['surface', 'parameters'], outputs: ['surface', 'attributes']},
  // raster-analysis/gpu-raster-tile-reprojection.ts
  GPURasterTileReprojection: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/rpc-model/gpu-rpc00b-forward.ts
  GPURPC00BForward: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // raster-analysis/orthorectification/gpu-raster-orthorectification.ts
  GPURasterOrthorectification: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/rpc-transform/cpu-rpc-transform.ts
  RPC00BTransform: {inputs: ['points', 'parameters'], outputs: ['points', 'attributes']},
  // raster-analysis/rpc-transform/cpu-rpc-geographic-to-pixel-operation.ts
  CPURPCGeographicToPixelOperation: {
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // raster-analysis/rpc-transform/cpu-rpc-pixel-to-geographic-operation.ts
  CPURPCPixelToGeographicOperation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // raster-analysis/band-calibration/gpu-raster-band-calibration.ts
  GPURasterBandCalibration: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/stack-alignment/raster-stack-alignment-recipe.ts
  addRasterStackAlignmentRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/raster-mosaic/gpu-raster-mosaic.ts
  GPURasterMosaic: {inputs: ['surface', 'parameters'], outputs: ['surface', 'attributes']},
  // raster-analysis/topographic-correction/gpu-raster-topographic-correction.ts
  GPURasterTopographicCorrection: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-export/gpu-raster-export-tiles.ts
  GPURasterExportTiles: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/remote-sensing/gpu-raster-conservative-remapping.ts
  GPURasterConservativeRemapping: {inputs: ['surface', 'spatial-weights'], outputs: ['surface']},
  // raster-analysis/remote-sensing/curvilinear-remapping/gpu-raster-curvilinear-conservative-remapping.ts
  GPURasterCurvilinearConservativeRemapping: {
    inputs: ['surface', 'parameters', 'spatial-weights'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/spectral-filter/gpu-raster-spectral-filter.ts
  GPURasterSpectralFilter: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/remote-sensing/gpu-raster-registration.ts
  GPURasterRegistration: {inputs: ['surface'], outputs: ['summary']},
  // raster-analysis/dense-displacement/gpu-raster-dense-displacement.ts
  GPURasterDenseDisplacement: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/similarity-registration/gpu-raster-similarity-registration.ts
  GPURasterSimilarityRegistration: {
    inputs: ['surface', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // raster-analysis/interferometric-coherence/gpu-raster-interferometric-coherence.ts
  GPURasterInterferometricCoherence: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/optical-flow/gpu-raster-optical-flow.ts
  GPURasterOpticalFlow: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/optical-flow/mask-warp/gpu-raster-mask-warp.ts
  GPURasterMaskWarp: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/optical-flow/scene-flow/gpu-raster-scene-flow.ts
  GPURasterSceneFlow: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/video-point-tracking/gpu-video-point-tracking.ts
  GPUVideoPointTracking: {
    inputs: ['surface', 'time-series', 'points', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary']
  },
  // raster-analysis/monocular-depth/gpu-raster-monocular-depth.ts
  GPURasterMonocularDepth: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/multiview-depth/gpu-image-multiview-depth.ts
  GPUImageMultiviewDepth: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/multiview-depth/two-view-triangulation/gpu-two-view-triangulation.ts
  GPUTwoViewTriangulation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/multiview-depth/plane-sweep/gpu-image-plane-sweep-depth.ts
  GPUImagePlaneSweepDepth: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary']
  },
  // raster-analysis/segment-anything/gpu-image-segment-anything.ts
  GPUImageSegmentAnything: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/segment-anything-2/gpu-image-segment-anything-2.ts
  GPUImageSegmentAnything2: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/segment-anything-2/gpu-video-segment-anything-2.ts
  GPUVideoSegmentAnything2: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/object-propagation/gpu-object-propagation.ts
  GPUObjectPropagation: {
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'regions', 'attributes', 'summary']
  },
  // raster-analysis/video-segment-anything/gpu-video-segment-anything.ts
  GPUVideoSegmentAnything: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/prompt-extraction/prompt-extraction-recipe.ts
  addPromptExtractionImageRecipe: {
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  addPromptExtractionRecipe: {
    inputs: ['attributes', 'points', 'parameters'],
    outputs: ['surface', 'polygons', 'summary']
  },
  // raster-analysis/instance-segmentation/instance-segmentation-recipe.ts
  addInstanceSegmentationRecipe: {
    inputs: ['surface', 'points', 'regions', 'parameters'],
    outputs: ['surface', 'polygons', 'attributes', 'summary']
  },
  // raster-analysis/prompt-extraction/tinyclip/
  GPUTinyCLIPEncoder: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  GPUTinyCLIPDetectionSelection: {
    inputs: ['regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary']
  },
  addTinyCLIPPromptExtractionRecipe: {
    inputs: ['surface', 'points', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'polygons', 'attributes', 'summary']
  },
  // raster-analysis/image-feature-match/gpu-image-feature-match.ts
  GPUImageFeatureMatch: {
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/image-feature-match/depth-odometry/gpu-depth-odometry.ts
  GPUDepthOdometry: {
    inputs: ['surface', 'points', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/cross-view-point-query/gpu-cross-view-point-query.ts
  GPUCrossViewPointQuery: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'lines', 'attributes', 'summary']
  },
  // raster-analysis/epipolar-feature-search/gpu-epipolar-feature-search.ts
  GPUEpipolarFeatureSearch: {
    inputs: ['points', 'lines', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/depth-reprojection/gpu-depth-reprojection.ts
  GPUDepthReprojection: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/depth-scale-consistency/gpu-depth-scale-consistency.ts
  GPUDepthScaleConsistency: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/pose-graph-optimization/gpu-pose-graph-optimization.ts
  GPUPoseGraphOptimization: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/rig-extrinsic-calibration/gpu-rig-extrinsic-calibration.ts
  GPURigExtrinsicCalibration: {
    inputs: ['points', 'pairs', 'surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/image-feature-match/keyframe-selection/gpu-keyframe-selection.ts
  GPUKeyframeSelection: {
    inputs: ['trajectories', 'attributes', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary']
  },
  // raster-analysis/place-recognition/gpu-place-recognition.ts
  GPUPlaceRecognition: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary']
  },
  // raster-analysis/place-recognition/gpu-loop-pose-correspondences.ts
  GPULoopPoseCorrespondences: {
    inputs: ['attributes', 'pairs', 'surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/place-recognition/gpu-loop-pose-edge.ts
  GPULoopPoseEdge: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/image-feature-match-lightglue/gpu-image-feature-match-lightglue.ts
  GPUImageFeatureMatchLightGlue: {
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'pairs', 'summary']
  },
  // raster-analysis/image-geometry/gpu-image-geometry-estimate.ts
  GPUImageGeometryEstimate: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary']
  },
  // raster-analysis/point-attribute-sample/gpu-point-attribute-sample.ts
  GPUPointAttributeSample: {
    inputs: ['surface', 'points', 'attributes', 'pairs'],
    outputs: ['points', 'attributes']
  },
  // raster-analysis/depth-unprojection/gpu-depth-unprojection.ts
  GPUDepthUnprojection: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/perception-metrics/gpu-perception-metrics.ts
  GPUPerceptionMetrics: {
    inputs: ['surface', 'points', 'regions', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/perception-metrics-adapters/gpu-perception-box-record-adapter.ts
  GPUPerceptionBoxRecordAdapter: {
    inputs: ['attributes', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // raster-analysis/perception-metrics/gpu-perception-label-mask-stack.ts
  GPUPerceptionLabelMaskStack: {
    inputs: ['surface', 'regions'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/perception-metrics/gpu-perception-mask-label-stack.ts
  GPUPerceptionMaskLabelStack: {
    inputs: ['surface', 'attributes'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/image-height-surface/gpu-image-height-surface.ts
  GPUImageHeightSurface: {
    inputs: ['surface', 'pairs', 'parameters'],
    outputs: ['surface', 'pairs', 'summary']
  },
  getGPUImageHeightSurfaceControlParameterValues: {
    inputs: ['parameters'],
    outputs: ['parameters']
  },
  // raster-analysis/image-height-surface/spatial-super-resolution/gpu-raster-spatial-super-resolution.ts
  GPURasterSpatialSuperResolution: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/image-dense-features/gpu-image-dense-features.ts
  GPUImageDenseFeatures: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/object-detection/gpu-image-object-detection.ts
  GPUImageObjectDetection: {
    inputs: ['surface', 'parameters'],
    outputs: ['regions', 'attributes', 'summary']
  },
  // raster-analysis/text-pointing/gpu-text-pointing.ts
  GPUTextPointing: {
    inputs: ['regions', 'attributes', 'surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/smolvlm/gpu-smolvlm.ts
  GPUSmolVLM: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/smolvlm/gpu-smolvlm-decode-step.ts
  GPUSmolVLMDecodeStep: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/florence2/gpu-florence2.ts
  GPUFlorence2: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/object-detection/dfine/gpu-d-fine-object-detection-head.ts
  GPUDFineObjectDetectionHead: {
    inputs: ['attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary']
  },
  // raster-analysis/model-tensor/gpu-model-tensor-input.ts
  GPUModelTensorInput: {inputs: ['surface', 'parameters'], outputs: ['attributes', 'summary']},
  // raster-analysis/video-frame-tensor/gpu-video-frame-tensor.ts
  GPUVideoFrameTensor: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/video-frame-tensor/gpu-smolvlm-frame-tiles.ts
  GPUSmolVLMFrameTiles: {
    inputs: ['surface', 'attributes'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/camera-rig-frames/gpu-camera-rig-frames.ts
  GPUCameraRigFrames: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/model-tensor/gpu-model-tensor-output.ts
  GPUModelTensorOutput: {inputs: ['attributes', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/model-tensor/mask-decode/gpu-model-mask-decoder.ts
  GPUModelMaskDecoder: {inputs: ['attributes', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/tiled-inference/gpu-tiled-inference.ts
  GPUTiledInference: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/cloud-mask/gpu-raster-cloud-mask.ts
  GPURasterCloudMask: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/image-skyline/gpu-image-skyline.ts
  GPUImageSkyline: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/sky-segmentation/gpu-image-sky-segmentation.ts
  GPUImageSkySegmentation: {
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/sky-segmentation/gpu-raster-guided-filter.ts
  GPURasterGuidedFilter: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/image-haze-fit/gpu-image-haze-fit.ts
  GPUImageHazeFit: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/raster-pyramid/gpu-raster-extrema-pyramid.ts
  GPURasterExtremaPyramid: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/raster-sampling/gpu-raster-sampling.ts
  GPURasterSampling: {inputs: ['surface', 'points', 'parameters'], outputs: ['attributes']},
  // raster-analysis/raster-sampling/gpu-raster-profile.ts
  GPURasterProfile: {
    inputs: ['surface', 'lines', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // raster-analysis/change-detection/gpu-change-detection.ts
  GPUChangeDetection: {inputs: ['surface', 'time-series', 'parameters'], outputs: ['surface']},
  // raster-analysis/remote-sensing/gpu-raster-temporal.ts
  GPURasterTemporal: {inputs: ['surface', 'time-series'], outputs: ['surface']},
  // raster-analysis/remote-sensing/gpu-raster-seasonal-break.ts
  GPURasterSeasonalBreak: {inputs: ['surface', 'time-series'], outputs: ['surface']},
  // raster-analysis/tessera-encoder/gpu-tessera-nano-encoder.ts
  GPUTesseraNanoEncoder: {inputs: ['time-series', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/galileo-encoder/gpu-raster-galileo-encoder.ts
  GPURasterGalileoEncoder: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/prithvi-encoder/gpu-raster-prithvi-encoder.ts
  GPURasterPrithviEncoder: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/fourier-neural-operator/gpu-fourier-neural-operator.ts
  GPUFourierNeuralOperator: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-dequantize.ts
  GPURasterEmbeddingDequantize: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-quantize.ts
  GPURasterEmbeddingQuantize: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-similarity.ts
  GPURasterEmbeddingSimilarity: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-embeddings/gpu-raster-embedding-nearest-pixels.ts
  GPURasterEmbeddingNearestPixels: {inputs: ['surface', 'attributes'], outputs: ['attributes']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-change.ts
  GPURasterEmbeddingChange: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/embedding-change-classifier/gpu-raster-embedding-change-classifier.ts
  GPURasterEmbeddingChangeClassifier: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/embedding-trajectory/gpu-raster-embedding-trajectory.ts
  GPURasterEmbeddingTrajectory: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-kmeans.ts
  GPURasterEmbeddingKMeans: {inputs: ['surface'], outputs: ['surface', 'attributes', 'summary']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts
  GPURasterEmbeddingKNearestClassifier: {inputs: ['surface', 'attributes'], outputs: ['surface']},
  // raster-analysis/few-shot-classifier/gpu-embedding-few-shot-classifier.ts
  GPUEmbeddingFewShotClassifier: {
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe.ts
  GPURasterEmbeddingLinearProbe: {inputs: ['surface', 'attributes'], outputs: ['surface']},
  // raster-analysis/embedding-head/gpu-raster-embedding-head.ts
  GPURasterEmbeddingHead: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // raster-analysis/training-samples/gpu-raster-training-samples.ts
  GPURasterTrainingSamples: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // raster-analysis/training-samples/gpu-raster-training-fold.ts
  GPURasterTrainingFold: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-covariance.ts
  GPURasterEmbeddingCovariance: {inputs: ['surface'], outputs: ['summary']},
  // raster-analysis/embedding-anomaly/gpu-raster-embedding-anomaly.ts
  GPURasterEmbeddingAnomaly: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // raster-analysis/raster-embeddings/gpu-raster-embedding-projection.ts
  GPURasterEmbeddingProjection: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-embeddings/gpu-raster-embedding-zone-mean.ts
  GPURasterEmbeddingZoneMean: {inputs: ['surface', 'regions', 'pairs'], outputs: ['attributes']},
  // raster-analysis/raster-embeddings/gpu-raster-embedding-pyramid-level.ts
  GPURasterEmbeddingPyramidLevel: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-phase-closure.ts
  GPURasterPhaseClosure: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-interferometric-precision.ts
  GPURasterInterferometricPrecision: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-phase-displacement.ts
  GPURasterPhaseDisplacement: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-line-of-sight-projection.ts
  GPURasterLineOfSightProjection: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-east-up-observation.ts
  GPURasterEastUpObservation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/radar-deformation/gpu-raster-east-up-decomposition.ts
  GPURasterEastUpDecomposition: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-open-channel-flow.ts
  GPURasterOpenChannelFlow: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-manning-bed-shear.ts
  GPURasterManningBedShear: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-grain-settling.ts
  GPURasterGrainSettling: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-grain-mobility.ts
  GPURasterGrainMobility: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-plane-bed-load.ts
  GPURasterPlaneBedLoad: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/river-hydraulics/gpu-raster-rouse-profile.ts
  GPURasterRouseProfile: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-optical-bathymetry.ts
  GPURasterOpticalBathymetry: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-sun-glint-correction.ts
  GPURasterSunGlintCorrection: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-depth-invariant-index.ts
  GPURasterDepthInvariantIndex: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-water-turbidity.ts
  GPURasterWaterTurbidity: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-ocean-chlorophyll.ts
  GPURasterOceanChlorophyll: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/water-optics/gpu-raster-diffuse-attenuation.ts
  GPURasterDiffuseAttenuation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/landscape-windows/gpu-raster-forest-fragmentation.ts
  GPURasterForestFragmentation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/landscape-windows/gpu-raster-local-lacunarity.ts
  GPURasterLocalLacunarity: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/landscape-windows/gpu-raster-landscape-diversity.ts
  GPURasterLandscapeDiversity: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/landscape-windows/gpu-raster-map-disagreement.ts
  GPURasterMapDisagreement: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-daily-vapor-pressure.ts
  GPURasterDailyVaporPressure: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-daily-extraterrestrial-radiation.ts
  GPURasterDailyExtraterrestrialRadiation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-daily-solar-radiation.ts
  GPURasterDailySolarRadiation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-daily-net-radiation.ts
  GPURasterDailyNetRadiation: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-penman-monteith.ts
  GPURasterPenmanMonteith: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-hargreaves.ts
  GPURasterHargreaves: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-precipitation-phase.ts
  GPURasterPrecipitationPhase: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-snow-balance.ts
  GPURasterSnowBalance: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-root-zone-capacity.ts
  GPURasterRootZoneCapacity: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-crop-water-stress.ts
  GPURasterCropWaterStress: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-root-zone-balance.ts
  GPURasterRootZoneBalance: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-irrigation-demand.ts
  GPURasterIrrigationDemand: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-surface-blackbody-radiance.ts
  GPURasterSurfaceBlackbodyRadiance: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-brightness-temperature.ts
  GPURasterBrightnessTemperature: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-vegetation-condition.ts
  GPURasterVegetationCondition: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-temperature-condition.ts
  GPURasterTemperatureCondition: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-vegetation-health.ts
  GPURasterVegetationHealth: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/hydroclimate/gpu-raster-thermal-evapotranspiration.ts
  GPURasterThermalEvapotranspiration: {inputs: ['surface'], outputs: ['surface']},
  // raster-analysis/raster-time-series/gpu-raster-streaming-accumulator.ts
  GPURasterStreamingAccumulator: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-rolling-mean.ts
  GPURasterRollingMean: {inputs: ['surface', 'time-series', 'parameters'], outputs: ['surface']},
  // raster-analysis/raster-time-series/gpu-raster-whittaker-smoother.ts
  GPURasterWhittakerSmoother: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-hants.ts
  GPURasterHANTS: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/raster-time-series/gpu-raster-temporal-resample.ts
  GPURasterTemporalResample: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-medoid-composite.ts
  GPURasterMedoidComposite: {inputs: ['surface', 'time-series'], outputs: ['surface']},
  // raster-analysis/raster-time-series/gpu-raster-geometric-median-composite.ts
  GPURasterGeometricMedianComposite: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-best-available-pixel.ts
  GPURasterBestAvailablePixel: {
    inputs: ['surface', 'time-series', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-phenology-metrics.ts
  GPURasterPhenologyMetrics: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-standardized-index-calibration.ts
  GPURasterStandardizedIndexCalibration: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-standardized-index.ts
  GPURasterStandardizedIndex: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-climate-run-accumulator.ts
  GPURasterClimateRunAccumulator: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-harmonic-regression.ts
  GPURasterHarmonicRegression: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts
  GPURasterCOLDMonitor: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/raster-time-series/gpu-raster-bfast-monitor.ts
  GPURasterBFASTMonitor: {inputs: ['surface', 'time-series', 'parameters'], outputs: ['surface']},
  // raster-analysis/bfast/gpu-raster-bfast-breakpoints.ts
  GPURasterBFASTBreakpoints: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // raster-analysis/raster-time-series/gpu-raster-snapshot-covariance.ts
  GPURasterSnapshotCovariance: {
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['summary']
  },
  // raster-analysis/raster-time-series/gpu-raster-eof-projection.ts
  GPURasterEOFProjection: {
    inputs: ['surface', 'time-series', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-lagged-correlation.ts
  GPURasterLaggedCorrelation: {
    inputs: ['surface', 'time-series', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // raster-analysis/raster-time-series/gpu-raster-climate-anomaly.ts
  GPURasterClimateAnomaly: {inputs: ['surface', 'time-series', 'parameters'], outputs: ['surface']},
  // dataframe-analysis/column-classification/gpu-column-quantiles.ts
  GPUColumnQuantiles: {inputs: ['attributes', 'parameters'], outputs: ['summary', 'attributes']},
  // dataframe-analysis/column-classification/gpu-class-breaks.ts
  GPUClassBreaks: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/column-classification/gpu-color-scale.ts
  GPUColorScale: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/column-classification/gpu-bivariate-classification.ts
  GPUBivariateClassification: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/column-classification/gpu-scalar-scale.ts
  GPUScalarScale: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // dataframe-analysis/variable-standardization/gpu-variable-standardization.ts
  GPUVariableStandardization: {inputs: ['attributes'], outputs: ['attributes']},
  // dataframe-analysis/group-statistics/gpu-group-statistics.ts
  GPUGroupStatistics: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/disclosure-control/gpu-minimum-count-suppression.ts
  GPUMinimumCountSuppression: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/progressive-aggregation/gpu-progressive-aggregation.ts
  GPUProgressiveAggregation: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/ensemble-fold/gpu-ensemble-fold.ts
  GPUEnsembleFold: {
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['attributes', 'surface', 'summary']
  },
  // dataframe-analysis/spatial-regression-capabilities/gpu-local-regression-prediction.ts
  GPULocalRegressionPrediction: {
    inputs: ['points', 'attributes', 'time-series', 'parameters'],
    outputs: ['attributes']
  },
  // dataframe-analysis/spatial-regression-capabilities/gpu-spatial-lagged-regression.ts
  GPUSpatialLaggedRegression: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-regression/global-glm/gpu-global-poisson-glm.ts
  GPUGlobalPoissonGLM: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/ensemble-reliability/gpu-ensemble-reliability.ts
  GPUEnsembleReliability: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/spatial-interaction/gpu-spatial-interaction-glm.ts
  GPUSpatialInteractionGLM: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/key-join/gpu-key-lookup.ts
  GPUKeyLookup: {inputs: ['attributes'], outputs: ['attributes']},
  // dataframe-analysis/asof-join/gpu-asof-join.ts
  GPUAsOfJoin: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // dataframe-analysis/interval-overlap/gpu-interval-overlap-join.ts
  GPUIntervalOverlapJoin: {inputs: ['attributes'], outputs: ['attributes']},
  // dataframe-analysis/partition-windows/gpu-partition-windows.ts
  GPUPartitionWindows: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // dataframe-analysis/embedding-mixture/gpu-embedding-mixture.ts
  GPUEmbeddingMixture: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/column-profile/gpu-column-profile.ts
  GPUColumnProfile: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/composite-indicators/gpu-composite-score.ts
  GPUCompositeScore: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/column-components/gpu-column-correlation.ts
  GPUColumnCorrelation: {inputs: ['attributes'], outputs: ['summary']},
  // dataframe-analysis/column-components/gpu-column-pca.ts
  GPUColumnPCA: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/pareto-ranking/gpu-pareto-ranking.ts
  GPUParetoRanking: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/area-adjusted-accuracy/gpu-area-adjusted-accuracy.ts
  GPUAreaAdjustedAccuracy: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-pairwise-resistance-operation.ts
  CPUPairwiseResistanceOperation: {
    inputs: ['network', 'attributes'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-resistance-connectivity-operation.ts
  CPUResistanceConnectivityOperation: {
    inputs: ['network', 'attributes'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/segregation-change/gpu-segregation-change.ts
  GPUSegregationChange: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/gpu-segregation-counterfactual-tables.ts: aligned counts, replacement counts and table validity.
  GPUSegregationCounterfactualTables: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/sensitivity-indices/gpu-sensitivity-indices.ts
  GPUSensitivityIndices: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/composite-indicators/gpu-inequality.ts
  GPUInequality: {inputs: ['attributes', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/calendar-buckets/gpu-calendar-buckets.ts
  GPUCalendarBuckets: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/temporal-reduction/gpu-temporal-reduction.ts
  GPUTemporalReduction: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['time-series']
  },
  // dataframe-analysis/time-window-filter/gpu-time-window-filter.ts
  GPUTimeWindowFilter: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // dataframe-analysis/streaming-window/gpu-streaming-window-aggregation.ts
  GPUStreamingWindowAggregation: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/cube-layout/gpu-cube-layout-transpose.ts
  GPUCubeLayoutTranspose: {inputs: ['time-series'], outputs: ['time-series']},
  // dataframe-analysis/period-index/gpu-period-index.ts
  GPUPeriodIndex: {inputs: ['time-series', 'attributes'], outputs: ['attributes']},
  // dataframe-analysis/time-words-relative/gpu-time-words-relative.ts
  GPUTimeWordsRelative: {inputs: ['time-series'], outputs: ['time-series']},
  // dataframe-analysis/value-cube/gpu-value-cube.ts
  GPUValueCube: {inputs: ['attributes', 'time-series'], outputs: ['time-series']},
  // raster-analysis/station-stack/station-stack-recipe.ts
  addStationStackRecipe: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['time-series', 'attributes', 'summary']
  },
  // dataframe-analysis/station-stack/gpu-station-stack-lag-difference.ts
  GPUStationStackLagDifference: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['time-series', 'attributes']
  },
  // dataframe-analysis/station-stack/gpu-station-stack-to-rows.ts
  GPUStationStackToRows: {
    inputs: ['time-series', 'attributes'],
    outputs: ['attributes']
  },
  // dataframe-analysis/value-cube/gpu-cell-period-keys.ts
  GPUCellPeriodKeys: {inputs: ['attributes', 'time-series'], outputs: ['attributes']},
  // dataframe-analysis/spatial-panel-error/gpu-spatial-panel-error-random-effects-maximum-likelihood.ts
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regression/dynamic-panel/gpu-dynamic-spatial-panel-regression.ts
  GPUDynamicSpatialPanelRegression: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control.ts
  GPUSpatialSyntheticControl: {
    inputs: ['time-series', 'attributes', 'spatial-weights', 'parameters'],
    outputs: ['time-series', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/synthetic-control/interference-sensitivity/gpu-spatial-interference-sensitivity.ts
  GPUSpatialInterferenceSensitivity: {
    inputs: ['time-series', 'attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // dataframe-analysis/pair-statistics/gpu-variogram.ts
  GPUVariogram: {inputs: ['points', 'attributes', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-coregionalization-fit.ts
  GPUCoregionalizationFit: {inputs: ['attributes', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-variogram-model-fit.ts
  GPUVariogramModelFit: {inputs: ['attributes'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-cross-variogram.ts
  GPUCrossVariogram: {
    inputs: ['points', 'attributes', 'time-series', 'parameters'],
    outputs: ['summary']
  },
  // dataframe-analysis/pair-statistics/gpu-space-time-variogram.ts
  GPUSpaceTimeVariogram: {
    inputs: ['points', 'attributes', 'time-series', 'parameters'],
    outputs: ['summary']
  },
  // dataframe-analysis/pair-statistics/gpu-spatial-correlogram.ts
  GPUSpatialCorrelogram: {inputs: ['points', 'attributes', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-ripley.ts
  GPURipley: {inputs: ['points', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-ripley-envelope.ts
  GPURipleyEnvelope: {inputs: ['points', 'attributes', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-ripley-distance-functions.ts
  GPURipleyDistanceFunctions: {inputs: ['points', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-point-pattern-indices.ts
  GPUPointPatternIndices: {inputs: ['points', 'parameters'], outputs: ['attributes', 'summary']},
  // dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts
  GPUMarkedPointStatistics: {inputs: ['points', 'attributes', 'parameters'], outputs: ['summary']},
  // dataframe-analysis/pair-statistics/gpu-space-time-k-function.ts
  GPUSpaceTimeKFunction: {
    inputs: ['points', 'time-series', 'attributes', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // dataframe-analysis/pair-statistics/gpu-space-time-diggle-test.ts
  GPUSpaceTimeDiggleTest: {inputs: ['points', 'time-series', 'parameters'], outputs: ['summary']},
  // pointcloud-analysis/las-columns/las-point-cloud.ts
  LASPointCloud: {inputs: ['points', 'attributes'], outputs: ['points', 'attributes']},
  // pointcloud-analysis/operations/gpu-pointcloud-neighborhoods.ts
  GPUPointCloudNeighborhoods: {inputs: ['points', 'attributes'], outputs: ['attributes']},
  // pointcloud-analysis/operations/gpu-pointcloud-features.ts
  GPUPointCloudFeatures: {inputs: ['points', 'attributes', 'parameters'], outputs: ['attributes']},
  // pointcloud-analysis/normal-orientation/gpu-pointcloud-normal-orientation.ts
  GPUPointCloudNormalOrientation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/plane-segmentation/gpu-pointcloud-plane-segmentation.ts
  GPUPointCloudPlaneSegmentation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/object-boxes-3d/gpu-object-boxes-3d.ts
  GPUObjectBoxes3D: {
    inputs: ['surface', 'regions', 'points', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // pointcloud-analysis/object-box-transform/gpu-object-box-transform.ts
  GPUObjectBoxTransform: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/object-relations/gpu-object-relations.ts
  GPUObjectRelations: {
    inputs: ['attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // pointcloud-analysis/object-tracks-3d/gpu-object-tracks-3d.ts
  GPUObjectTracks3D: {
    inputs: ['surface', 'regions', 'points', 'trajectories', 'attributes'],
    outputs: ['trajectories', 'attributes', 'summary']
  },
  // pointcloud-analysis/object-tracks-3d/gpu-point-track-pixel-centres.ts
  GPUPointTrackPixelCentres: {
    inputs: ['trajectories'],
    outputs: ['trajectories']
  },
  // pointcloud-analysis/multi-camera-association/gpu-multi-camera-association.ts
  GPUMultiCameraAssociation: {
    inputs: ['points', 'attributes', 'regions', 'surface', 'parameters'],
    outputs: ['pairs', 'points', 'trajectories', 'attributes', 'summary']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-statistical-filter.ts
  GPUPointCloudStatisticalFilter: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // pointcloud-analysis/operations/gpu-pointcloud-ground.ts
  GPUPointCloudGround: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-smrf.ts
  GPUPointCloudSMRF: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // pointcloud-analysis/cloth-ground/gpu-pointcloud-cloth-ground.ts
  GPUPointCloudClothGround: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes']
  },
  // pointcloud-analysis/rule-classification/gpu-pointcloud-rule-classification.ts
  GPUPointCloudRuleClassification: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // pointcloud-analysis/rule-classification/rule-classification-recipe.ts
  addPointCloudRuleClassificationRecipe: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-surfaces.ts
  GPUPointCloudSurfaces: {inputs: ['points', 'attributes', 'parameters'], outputs: ['surface']},
  // gpu-terrain/tree-crowns/tree-crowns-recipe.ts
  addPointCloudTreeCrownsRecipe: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-coverage-validity.ts: coverage-cell bits to aligned validity masks
  GPUPointCloudCoverageValidity: {inputs: ['surface'], outputs: ['attributes']},
  // pointcloud-analysis/operations/gpu-pointcloud-height.ts
  GPUPointCloudHeight: {inputs: ['points', 'surface'], outputs: ['attributes']},
  // pointcloud-analysis/ground-interpolation/gpu-pointcloud-ground-height.ts
  GPUPointCloudGroundHeight: {
    inputs: ['points', 'attributes', 'surface', 'parameters'],
    outputs: ['attributes']
  },
  // pointcloud-analysis/coordinate-views/gpu-pointcloud-coordinate-views.ts
  GPUPointCloudCoordinateViews: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // pointcloud-analysis/rasterize/gpu-pointcloud-rasterize.ts
  GPUPointCloudRasterize: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // pointcloud-analysis/copc-pages/copc-point-cloud-pages.ts
  COPCPointCloudPages: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // pointcloud-analysis/copc-pages/gpu-copc-page-octree.ts
  GPUCOPCPageOctree: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/plot-metrics/gpu-pointcloud-plot-metrics.ts
  GPUPointCloudPlotMetrics: {
    inputs: ['attributes', 'regions', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/sections/gpu-pointcloud-section.ts
  GPUPointCloudSection: {
    inputs: ['points', 'lines', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-icp.ts
  GPUPointCloudICP: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-normal-scale.ts
  GPUPointCloudNormalScale: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // pointcloud-analysis/operations/gpu-pointcloud-change.ts
  GPUPointCloudChange: {inputs: ['points', 'attributes', 'parameters'], outputs: ['attributes']},
  // pointcloud-analysis/voxel-centroids/gpu-pointcloud-voxel-centroids.ts
  GPUPointCloudVoxelCentroids: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'voxel-grid']
  },
  // pointcloud-analysis/operations/gpu-pointcloud-voxel-merge.ts
  GPUPointCloudVoxelMerge: {inputs: ['points', 'attributes'], outputs: ['points', 'attributes']},
  // pointcloud-analysis/lidar-noise/gpu-lidar-noise-model.ts
  GPULidarNoiseModel: {
    inputs: ['ray-batch', 'attributes', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // splat-analysis/operations/gpu-splat-attribute-raster.ts
  GPUSplatAttributeRaster: {
    inputs: ['splat-frame', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // splat-analysis/transport-morph/blocked/gpu-splat-blocked-transport-morph.ts
  GPUSplatBlockedTransportMorph: {
    inputs: ['splat-scene', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary']
  },
  // splat-analysis/operations/gpu-splat-change-detection.ts
  GPUSplatChangeDetection: {inputs: ['surface', 'parameters'], outputs: ['surface', 'summary']},
  // splat-analysis/walkable-surface/clearance-corridor/gpu-splat-clearance-corridor.ts
  GPUSplatClearanceCorridor: {
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // splat-analysis/feature-lifting/codebook-query/gpu-splat-codebook-encode.ts: packed feature columns to code indices.
  GPUSplatCodebookEncode: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/feature-lifting/codebook-query/gpu-splat-codebook-query.ts: codes and one query to scene-row scores and IDs.
  GPUSplatCodebookQuery: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-clustering.ts
  GPUSplatClustering: {
    inputs: ['splat-scene', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes']
  },
  // splat-analysis/collision-query/gpu-splat-collision-query.ts
  GPUSplatCollisionQuery: {
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // splat-analysis/operations/gpu-splat-contribution.ts
  GPUSplatContribution: {
    inputs: ['splat-scene', 'splat-frame', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-coverage.ts
  GPUSplatCoverage: {inputs: ['splat-frame', 'parameters'], outputs: ['surface']},
  // splat-analysis/operations/gpu-splat-cross-section.ts
  GPUSplatCrossSection: {inputs: ['splat-frame', 'attributes', 'parameters'], outputs: ['surface']},
  // splat-analysis/operations/gpu-splat-density.ts
  GPUSplatDensity: {inputs: ['splat-scene', 'attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-depth.ts: typed depth ports are surface rasters.
  GPUSplatDepth: {inputs: ['splat-frame', 'splat-scene', 'parameters'], outputs: ['surface']},
  // splat-analysis/operations/splat-depth-camera/gpu-splat-depth-camera.ts
  GPUSplatDepthCamera: {
    inputs: ['ray-batch', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-depth-to-point-cloud.ts: depth and optional attribute rasters.
  GPUSplatDepthToPointCloud: {inputs: ['surface', 'parameters'], outputs: ['points', 'attributes']},
  // splat-analysis/depth-terrain-anchor/gpu-depth-terrain-anchor.ts
  GPUDepthTerrainAnchor: {
    inputs: ['surface', 'parameters', 'attributes'],
    outputs: ['surface', 'attributes', 'splat-scene']
  },
  // splat-analysis/operations/gpu-splat-depth-variance.ts
  GPUSplatDepthVariance: {
    inputs: ['splat-frame', 'splat-scene', 'parameters'],
    outputs: ['surface']
  },
  // splat-analysis/operations/gpu-splat-elevation-profile.ts
  GPUSplatElevationProfile: {
    inputs: ['splat-frame', 'splat-scene', 'points', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/feature-lifting/gpu-splat-feature-lifting.ts: calibrated image data and query to scene-row scores and labels.
  GPUSplatFeatureLifting: {
    inputs: ['splat-frame', 'surface', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-frame.ts
  GPUSplatFrame: {inputs: ['splat-scene', 'parameters'], outputs: ['splat-frame']},
  // splat-analysis/operations/splat-triplet/gpu-splat-from-triplet.ts
  GPUSplatFromTriplet: {inputs: ['points', 'attributes'], outputs: ['points', 'attributes']},
  // splat-analysis/mesh-weld/gpu-mesh-weld.ts
  GPUMeshWeld: {inputs: ['triangle-mesh', 'parameters'], outputs: ['triangle-mesh']},
  // splat-analysis/mesh-weld/gpu-mesh-expansion.ts
  GPUMeshExpansion: {inputs: ['triangle-mesh'], outputs: ['triangle-mesh']},
  // splat-analysis/measurement/gpu-splat-measurement.ts
  GPUSplatMeasurement: {
    inputs: ['splat-scene', 'voxel-grid', 'points', 'lines', 'parameters'],
    outputs: ['summary', 'attributes', 'voxel-grid']
  },
  // splat-analysis/operations/gpu-splat-normals.ts
  GPUSplatNormals: {
    inputs: ['splat-frame', 'splat-scene', 'surface', 'parameters'],
    outputs: ['surface']
  },
  // splat-analysis/operations/gpu-splat-orthomosaic.ts
  GPUSplatOrthomosaic: {inputs: ['splat-frame', 'attributes', 'parameters'], outputs: ['surface']},
  // splat-analysis/operations/gpu-splat-outlier-detection.ts
  GPUSplatOutlierDetection: {
    inputs: ['splat-scene', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-overlap.ts
  GPUSplatOverlap: {inputs: ['splat-scene', 'attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-principal-axes.ts
  GPUSplatPrincipalAxes: {inputs: ['splat-scene', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-ray-grid.ts
  GPUSplatRayGrid: {
    inputs: ['splat-scene', 'voxel-grid', 'parameters'],
    outputs: ['splat-ray-grid']
  },
  // splat-analysis/operations/gpu-splat-raycast.ts
  GPUSplatRaycast: {
    inputs: ['splat-scene', 'splat-ray-grid', 'ray-batch', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // splat-analysis/relight/gpu-splat-relight.ts
  GPUSplatRelight: {inputs: ['points', 'attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-selection.ts
  GPUSplatSelection: {inputs: ['splat-scene', 'parameters'], outputs: ['attributes']},
  // splat-analysis/feature-lifting/semantic-components/gpu-splat-semantic-components.ts: fixed-stride neighbor topology and lifted row columns.
  GPUSplatSemanticComponents: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary']
  },
  // splat-analysis/operations/gpu-splat-shape-statistics.ts
  GPUSplatShapeStatistics: {inputs: ['splat-scene', 'parameters'], outputs: ['attributes']},
  // splat-analysis/view-color/gpu-splat-sh-rotation.ts
  GPUSplatSHRotation: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-simplify.ts: optional group labels and a replay-safe masked scene.
  GPUSplatSimplify: {
    inputs: ['splat-scene', 'regions', 'voxel-grid', 'parameters'],
    outputs: ['splat-scene', 'attributes']
  },
  // splat-analysis/operations/gpu-splat-simulate-lidar.ts
  GPUSplatSimulateLiDAR: {
    inputs: ['splat-scene', 'splat-ray-grid', 'ray-batch', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // splat-analysis/operations/gpu-splat-sky-view-factor.ts
  GPUSplatSkyViewFactor: {
    inputs: ['splat-scene', 'splat-ray-grid', 'points', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-solar-exposure.ts
  GPUSplatSolarExposure: {
    inputs: ['splat-scene', 'splat-ray-grid', 'points', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-to-dsm.ts
  GPUSplatToDSM: {inputs: ['splat-frame', 'splat-scene', 'parameters'], outputs: ['surface']},
  // splat-analysis/operations/gpu-splat-to-mesh.ts
  GPUSplatToMesh: {inputs: ['voxel-grid', 'parameters'], outputs: ['triangle-mesh']},
  // splat-analysis/operations/gpu-splat-to-point-cloud.ts
  GPUSplatToPointCloud: {inputs: ['splat-scene', 'parameters'], outputs: ['points', 'attributes']},
  // splat-analysis/operations/splat-triplet/gpu-splat-to-triplet.ts
  GPUSplatToTriplet: {inputs: ['splat-scene', 'attributes'], outputs: ['points', 'attributes']},
  // splat-analysis/operations/gpu-splat-to-voxel-grid.ts
  GPUSplatToVoxelGrid: {
    inputs: ['splat-scene', 'voxel-grid', 'parameters'],
    outputs: ['voxel-grid']
  },
  // splat-analysis/training/projection/gpu-splat-training-projection.ts
  GPUSplatTrainingProjection: {
    inputs: ['splat-scene', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // splat-analysis/training/projection/gpu-splat-training-projection-adjoint.ts
  GPUSplatTrainingProjectionAdjoint: {
    inputs: ['splat-scene', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // splat-analysis/training/gpu-splat-training-step.ts
  GPUSplatTrainingStep: {
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // splat-analysis/operations/gpu-splat-transform.ts
  GPUSplatTransform: {inputs: ['splat-scene', 'parameters'], outputs: ['splat-scene']},
  // splat-analysis/transport-morph/gpu-splat-transport-morph.ts
  GPUSplatTransportMorph: {
    inputs: ['splat-scene', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary']
  },
  // splat-analysis/operations/gpu-splat-tsdf-fusion.ts
  GPUSplatTSDFFusion: {inputs: ['surface', 'voxel-grid', 'parameters'], outputs: ['voxel-grid']},
  // splat-analysis/view-color/gpu-splat-view-color.ts
  GPUSplatViewColor: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // splat-analysis/operations/gpu-splat-viewshed.ts
  GPUSplatViewshed: {inputs: ['splat-frame', 'points', 'parameters'], outputs: ['attributes']},
  // splat-analysis/operations/gpu-splat-voxel-merge.ts
  GPUSplatVoxelMerge: {
    inputs: ['splat-scene', 'voxel-grid', 'parameters'],
    outputs: ['splat-scene', 'attributes']
  },
  // splat-analysis/walkable-surface/gpu-splat-walkable-surface.ts
  GPUSplatWalkableSurface: {
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'surface', 'regions', 'attributes']
  },
  // splat-analysis/volume-fit/gpu-volume-splat-fit.ts
  GPUVolumeSplatFit: {
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary']
  },
  // splat-analysis/volume-fit/sequence/gpu-volume-splat-fit-sequence.ts
  GPUVolumeSplatFitSequence: {
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary']
  },
  // geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform.ts
  GPUDatumGridTransform: {
    inputs: ['points', 'surface', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // geospatial-analysis/geoparquet-table/gpu-geoparquet-table.ts
  GPUGeoParquetTable: {
    inputs: ['attributes'],
    outputs: ['points', 'lines', 'polygons', 'attributes']
  },
  // gpu-spatial-analysis/tile-feature-merge/gpu-tile-feature-merge.ts
  GPUTileFeatureMerge: {
    inputs: ['polygons', 'attributes'],
    outputs: ['polygons', 'lines', 'attributes', 'summary']
  },
  // geospatial-analysis/partitioned-table/gpu-partitioned-table.ts
  PartitionedTableScan: {inputs: ['attributes'], outputs: ['attributes']},
  // geospatial-analysis/mesh-io/mesh-arrow-ingress.ts
  MeshArrowIngress: {
    inputs: ['triangle-mesh', 'attributes'],
    outputs: ['triangle-mesh', 'attributes']
  },
  // geospatial-analysis/mesh-io/export-gpu-indexed-mesh-to-obj.ts
  exportGPUIndexedMeshToOBJ: {inputs: ['triangle-mesh', 'parameters'], outputs: ['triangle-mesh']},
  // geospatial-analysis/geoarrow-ports/prepare-geoarrow-geometry-port.ts
  prepareGeoArrowGeometryPort: {
    inputs: ['attributes'],
    outputs: ['points', 'lines', 'polygons', 'attributes', 'summary']
  },
  // geospatial-analysis/geoarrow-ports/resident-geoarrow-geometry-port.ts
  uploadGeoArrowGeometryPort: {
    inputs: ['points', 'lines', 'polygons', 'attributes', 'summary'],
    outputs: ['points', 'lines', 'polygons', 'attributes', 'summary']
  },
  // geospatial-analysis/geoarrow-ports/materialize-geoarrow-geometry-port.ts
  materializeGeoArrowGeometryPort: {
    inputs: ['points', 'lines', 'polygons', 'attributes', 'summary'],
    outputs: ['attributes', 'summary']
  },
  // geospatial-analysis/geoarrow-ports/resident-geoarrow-geometry-port.ts
  materializeGPUGeoArrowGeometryPort: {
    inputs: ['points', 'lines', 'polygons', 'attributes', 'summary'],
    outputs: ['attributes', 'summary']
  },
  // geospatial-analysis/point-buffer/gpu-point-buffer.ts
  GPUPointBuffer: {inputs: ['points', 'parameters'], outputs: ['polygons']},
  // geospatial-analysis/a5-cells/cpu-a5-point-to-cell-operation.ts
  CPUA5PointToCellOperation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes']
  },
  // geospatial-analysis/a5-cells/point-to-cell/gpu-a5-point-to-cell.ts
  GPUA5PointToCell: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes']
  },
  // geospatial-analysis/a5-cells/gpu-a5-cell-aggregation.ts
  GPUA5CellAggregation: {
    inputs: ['cells', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes']
  },
  // geospatial-analysis/s2-adaptive/gpu-adaptive-s2-predicate-filter.ts
  GPUAdaptiveS2PredicateFilter: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts
  computeS2CoveringMinimizationOnCPU: {
    inputs: ['cells', 'summary', 'parameters'],
    outputs: ['cells', 'summary']
  },
  // geospatial-analysis/s2-adaptive/gpu-s2-covering-minimization.ts
  GPUS2CoveringMinimization: {
    inputs: ['cells', 'summary', 'parameters'],
    outputs: ['cells', 'summary']
  },

  // gpu-spatial-analysis/absolute-pose-consensus/gpu-absolute-pose-consensus.ts
  GPUAbsolutePoseConsensus: {inputs: ['points', 'parameters'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa.ts: values, weights, quantileParameters; membership, classes, pValues
  GPUQuantileLISA: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts: positions, values; positions, radii
  GPUDorlingCartogram: {inputs: ['points', 'attributes'], outputs: ['points', 'attributes']},
  // gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts
  GPUFlowCartogram: {
    inputs: ['polygons', 'attributes', 'surface', 'parameters'],
    outputs: ['polygons', 'surface', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/transport-morph/gpu-transport-morph.ts
  GPUTransportMorph: {
    inputs: ['points', 'surface', 'attributes', 'parameters'],
    outputs: ['points', 'surface', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/optimal-transport/point-cloud-sinkhorn/gpu-point-cloud-sinkhorn.ts
  GPUPointCloudSinkhorn: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/cartogram-quality/gpu-cartogram-quality-report.ts
  GPUCartogramQualityReport: {
    inputs: ['polygons', 'attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary']
  },
  // gpu-spatial-analysis/recipes/rate-mapping-recipes.ts: events, populations, mask; excess risk column and summary
  addExcessRiskRecipe: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/recipes/rate-mapping-recipes.ts: events, populations, weights; spatial rates
  addSpatialRateRecipe: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts: positions, response, fold masks; scores, predictions, metrics
  GPUNestedInterpolationValidation: {
    inputs: ['points', 'attributes'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/geometry-measures/gpu-geometry-measures.ts: geometryType points, lines or polygons; lengths, areas, centroids
  GPUGeometryMeasures: {inputs: ['points', 'lines', 'polygons'], outputs: ['attributes']},
  // gpu-spatial-analysis/shape-descriptors/gpu-shape-descriptors.ts: polygon geometry fields; compactness and orientation columns
  GPUShapeDescriptors: {inputs: ['polygons'], outputs: ['attributes']},
  // gpu-spatial-analysis/minimum-bounds/gpu-minimum-bounds.ts: polygon fields or positions plus labels; rectangle corners, circles, longest lines
  GPUMinimumBounds: {
    inputs: ['polygons', 'points', 'attributes', 'regions'],
    outputs: ['polygons', 'lines', 'attributes']
  },
  // gpu-spatial-analysis/minimum-clearance/gpu-minimum-clearance.ts: geometry GPUSegmentGeometry; clearances, lines
  GPUMinimumClearance: {inputs: ['lines', 'polygons'], outputs: ['attributes', 'lines']},
  // gpu-spatial-analysis/label-point/gpu-label-point.ts: polygon geometry; points, distances
  GPULabelPoint: {inputs: ['polygons'], outputs: ['points', 'attributes']},
  // gpu-spatial-analysis/label-conflict-graph/gpu-label-conflict-graph.ts
  GPULabelConflictGraph: {
    inputs: ['attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary', 'network']
  },
  // gpu-spatial-analysis/label-placement/gpu-point-label-placement.ts
  GPUPointLabelPlacement: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/temporal-label-placement/gpu-temporal-label-placement.ts
  GPUTemporalLabelPlacement: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/feature-conflation/gpu-feature-conflation.ts
  GPUFeatureConflation: {
    inputs: ['polygons', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/footprint-regularization/gpu-footprint-regularization.ts
  GPUFootprintRegularization: {
    inputs: ['polygons', 'attributes', 'parameters'],
    outputs: ['polygons', 'attributes']
  },
  // gpu-spatial-analysis/geometry-quantization/gpu-geometry-quantization.ts
  GPUGeometryQuantization: {
    inputs: ['points', 'lines', 'polygons', 'attributes', 'parameters'],
    outputs: ['points', 'lines', 'polygons', 'attributes']
  },
  // gpu-spatial-analysis/object-lineage/gpu-object-lineage.ts
  GPUObjectLineage: {
    inputs: ['pairs', 'attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts
  GPUFeatureDisplacement: {
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/map-generalization/gpu-map-generalization.ts
  GPUMapGeneralization: {
    inputs: ['polygons', 'parameters'],
    outputs: ['points', 'lines', 'polygons']
  },
  // gpu-spatial-analysis/map-generalization/gpu-map-buffer-closing.ts
  GPUMapBufferClosing: {inputs: ['polygons', 'parameters'], outputs: ['polygons', 'pairs']},
  // gpu-spatial-analysis/geometry-capabilities/gpu-polygon-overlay-with-membership.ts
  GPUPolygonOverlayWithMembership: {inputs: ['polygons'], outputs: ['polygons', 'pairs']},
  // gpu-spatial-analysis/geometry-capabilities/buffer-provenance/gpu-buffer-surface-with-membership.ts
  GPUBufferSurfaceWithMembership: {
    inputs: ['lines', 'polygons', 'parameters'],
    outputs: ['polygons', 'pairs']
  },
  // gpu-spatial-analysis/geometry-capabilities/gpu-antimeridian-line-cut.ts
  GPUAntimeridianLineCut: {inputs: ['lines'], outputs: ['lines', 'attributes']},
  // gpu-spatial-analysis/prediction-reconciliation/prediction-reconciliation-polygon-input.ts
  addGPUPredictionReconciliationPolygonInput: {inputs: ['polygons'], outputs: ['polygons']},
  // gpu-spatial-analysis/prediction-reconciliation/gpu-prediction-reconciliation.ts
  GPUPredictionReconciliation: {
    inputs: ['polygons', 'surface', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/object-agreement/gpu-object-agreement.ts
  GPUObjectAgreement: {
    inputs: ['attributes', 'summary', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/object-agreement/gpu-binary-extent-agreement.ts
  GPUBinaryExtentAgreement: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/finite-size-lyapunov/gpu-finite-size-lyapunov-exponent.ts
  GPUFiniteSizeLyapunovExponent: {
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/capacity-allocation/gpu-capacity-constrained-allocation.ts
  GPUCapacityConstrainedAllocation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/redcap-regions/ssd-regions/gpu-redcap-ssd-regions.ts
  GPURedcapSSDRegions: {
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['regions', 'summary']
  },
  // gpu-spatial-analysis/redcap-regions/ssd-forest-cut/gpu-redcap-ssd-forest-cut.ts
  GPURedcapSSDForestCut: {
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['regions', 'summary']
  },
  // gpu-spatial-analysis/categorical-association/inference/gpu-colocation-quotient-inference.ts
  GPUColocationQuotientInference: {
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/categorical-association/inference/gpu-local-category-configuration.ts
  GPULocalCategoryConfiguration: {
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/robust-facility/gpu-robust-facility-choice.ts
  GPURobustFacilityChoice: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/robust-facility/scenario-evaluation/gpu-facility-scenario-evaluation.ts
  GPUFacilityScenarioEvaluation: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/accessibility-inverse/gpu-accessibility-inverse.ts
  GPUAccessibilityInverse: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/sparse-facility-location/gpu-sparse-facility-location.ts
  GPUSparseFacilityLocation: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/geographic-distribution/gpu-geographic-distribution.ts: positions, weights, groupIds, parameters; centers, ellipse vertices
  GPUGeographicDistribution: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'polygons', 'attributes']
  },
  // gpu-spatial-analysis/geometry-measures/gpu-geodesic-pairs.ts: origins, targets; distances, bearings, midpoints
  GPUGeodesicPairs: {inputs: ['points', 'parameters'], outputs: ['attributes', 'points']},
  // gpu-spatial-analysis/geometry-measures/gpu-geodesic-destination.ts: origins, bearings, distances; destinations
  GPUGeodesicDestination: {inputs: ['points', 'attributes'], outputs: ['points']},
  // gpu-spatial-analysis/geometry-measures/gpu-local-frame-projection.ts: positions GPUGeospatialPositions; projected positions
  GPULocalFrameProjection: {
    inputs: ['points', 'lines', 'polygons'],
    outputs: ['points', 'lines', 'polygons']
  },
  // gpu-spatial-analysis/geometry-measures/local-frame-recipe/local-frame-recipe.ts
  addLocalFrameRecipe: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/geometry-edit/gpu-affine-transform.ts: positions, per-frame matrix; transformed positions
  GPUAffineTransform: {
    inputs: ['points', 'lines', 'polygons', 'parameters'],
    outputs: ['points', 'lines', 'polygons']
  },
  // gpu-spatial-analysis/geometry-edit/gpu-geometry-orientation.ts: ring offsets; reversed positions
  GPUGeometryOrientation: {inputs: ['lines', 'polygons'], outputs: ['lines', 'polygons']},
  // gpu-spatial-analysis/geometry-edit/gpu-geometry-cleanup.ts: point, line or polygon output; cleaned positions
  GPUGeometryCleanup: {
    inputs: ['points', 'lines', 'polygons'],
    outputs: ['points', 'lines', 'polygons']
  },
  // gpu-spatial-analysis/vertex-snap/gpu-vertex-snap.ts: positions, referencePositions, parameters; snapped positions
  GPUVertexSnap: {
    inputs: ['points', 'lines', 'polygons', 'parameters'],
    outputs: ['points', 'lines', 'polygons']
  },
  // gpu-spatial-analysis/outline-geometry/gpu-offset-curve.ts: geometryType lines or polygons; offset positions
  GPUOffsetCurve: {inputs: ['lines', 'polygons'], outputs: ['lines']},
  // gpu-spatial-analysis/grid-generators/gpu-grid-generator.ts: gridType, columns, rows, parameters (generator); cell rings, centers
  GPUGridGenerator: {inputs: ['parameters'], outputs: ['polygons', 'points']},
  // gpu-spatial-analysis/grid-generators/gpu-shape-generator.ts: centers, radii, parameters; rings with offsets
  GPUShapeGenerator: {inputs: ['points', 'attributes', 'parameters'], outputs: ['polygons']},
  // gpu-spatial-analysis/dot-density/gpu-dot-density.ts: polygon fields, values, parameters; dot positions
  GPUDotDensity: {inputs: ['polygons', 'attributes', 'parameters'], outputs: ['points']},
  // gpu-spatial-analysis/dot-density/gpu-random-points-in-polygon.ts: polygon fields, counts, parameters; point positions
  GPURandomPointsInPolygon: {inputs: ['polygons', 'attributes', 'parameters'], outputs: ['points']},
  // gpu-spatial-analysis/dot-density/gpu-random-points-on-line.ts: counts, parameters, line fields; positions
  GPURandomPointsOnLine: {inputs: ['lines', 'attributes', 'parameters'], outputs: ['points']},
  // analysis-core/polygon-triangulation/gpu-polygon-triangulation.ts: polygon fields; triangle indices
  GPUPolygonTriangulation: {inputs: ['polygons'], outputs: ['render-geometry']},
  // gpu-spatial-analysis/outline-geometry/gpu-outline-geometry.ts: geometryType points, lines, rings; triangle positions
  GPUOutlineGeometry: {inputs: ['points', 'lines', 'polygons'], outputs: ['render-geometry']},
  // gpu-spatial-analysis/geometry-predicates/gpu-geometry-predicates.ts: geometry GPUSpatialJoinGeometry; predicate columns, unique positions
  GPUGeometryPredicates: {
    inputs: ['points', 'lines', 'polygons'],
    outputs: ['attributes', 'points']
  },
  // gpu-spatial-analysis/winding-number/gpu-winding-number.ts
  GPUWindingNumber: {
    inputs: ['points', 'polygons', 'triangle-mesh', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/mesh-differential/gpu-mesh-differential-operators.ts: packed triangles and XYZ, optional fields and heat settings; CSR, attributes and status
  GPUMeshDifferentialOperators: {
    inputs: ['triangle-mesh', 'attributes', 'parameters'],
    outputs: ['spatial-weights', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/mesh-differential/helmholtz-hodge/gpu-mesh-helmholtz-hodge.ts
  GPUMeshHelmholtzHodge: {
    inputs: ['triangle-mesh', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/mesh-measures/gpu-mesh-measures.ts: live indexed triangles; one-row measures, edge counts and status
  GPUMeshMeasures: {inputs: ['triangle-mesh'], outputs: ['summary']},
  // gpu-spatial-analysis/mesh-sampling/gpu-mesh-sampling.ts
  GPUMeshSampling: {
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification.ts
  GPUMeshSimplification: {
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['triangle-mesh', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry.ts: aligned points and predicate operands; row probabilities and status
  GPUProbabilisticGeometry: {
    inputs: ['points', 'lines', 'polygons', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/geometry-validity/gpu-geometry-validity.ts: polygons, lines, points; validity mask
  GPUGeometryValidity: {inputs: ['points', 'lines', 'polygons'], outputs: ['attributes']},
  // gpu-spatial-analysis/polygon-coverage-topology/gpu-coverage-validity.ts: polygon rows of one coverage; segmentFlags, isValid
  GPUCoverageValidity: {inputs: ['polygons'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/line-segmentize/gpu-great-circle-arcs.ts: sources, targets, parameters; GPULineGeometryOutput
  GPUGreatCircleArcs: {inputs: ['points', 'parameters'], outputs: ['lines']},
  // gpu-spatial-analysis/line-segmentize/gpu-line-chunk.ts: positions, lineOffsets, parameters; line pieces
  GPULineChunk: {inputs: ['lines', 'parameters'], outputs: ['lines']},
  // gpu-spatial-analysis/line-segmentize/gpu-line-segmentize.ts: positions, lineOffsets, parameters; densified lines
  GPULineSegmentize: {inputs: ['lines', 'parameters'], outputs: ['lines']},
  // gpu-spatial-analysis/line-segmentize/gpu-line-smooth.ts: positions, lineOffsets, parameters; smoothed lines
  GPULineSmooth: {inputs: ['lines', 'parameters'], outputs: ['lines']},
  // gpu-spatial-analysis/line-simplification/gpu-line-simplification.ts: positions, importance, timestamps; importance column
  GPULineSimplification: {inputs: ['lines', 'trajectories', 'attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/line-merge/gpu-line-merge.ts: line fields; chains and chain offsets
  GPULineMerge: {inputs: ['lines'], outputs: ['lines', 'attributes']},
  // gpu-spatial-analysis/line-clip/gpu-line-clip-by-polygon.ts: lines, polygons; pieces
  GPULineClipByPolygon: {inputs: ['lines', 'polygons'], outputs: ['lines']},
  // gpu-spatial-analysis/line-clip/gpu-shared-paths.ts: left, right lines; shared runs
  GPUSharedPaths: {inputs: ['lines'], outputs: ['lines']},
  // gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip.ts: geometryType lines or polygons, parameters; clipped geometry
  GPURectangleClip: {inputs: ['lines', 'polygons', 'parameters'], outputs: ['lines', 'polygons']},
  // gpu-spatial-analysis/linear-referencing/gpu-linear-referencing.ts: points and polylines; line index, measure, foot point
  GPULinearReferencing: {inputs: ['points', 'lines'], outputs: ['attributes', 'points']},
  // gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation.ts: packed polylines, optional edge topology and transfer column; assignments, path columns, diagnostics and status
  GPULinearNetworkConflation: {
    inputs: ['lines', 'network', 'attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary']
  },
  // gpu-spatial-analysis/linear-referencing/gpu-line-locate.ts: lines and event measures; positions, tangents
  GPULineLocate: {inputs: ['lines', 'attributes'], outputs: ['points', 'attributes']},
  // gpu-spatial-analysis/segment-intersection/gpu-segment-intersection.ts: left and right segment geometry; intersecting segment pairs
  GPUSegmentIntersection: {inputs: ['lines', 'polygons'], outputs: ['pairs', 'points']},
  // gpu-spatial-analysis/shoreline-change/shoreline-change-recipe.ts: stations and dated lines; transects, crossings and rates
  addShorelineChangeRecipe: {
    inputs: ['lines', 'points', 'time-series', 'attributes', 'parameters'],
    outputs: ['lines', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/polygon-coverage-topology/gpu-coverage-dissolve.ts: polygons, labels; dissolved polygons
  GPUCoverageDissolve: {inputs: ['polygons', 'attributes', 'regions'], outputs: ['polygons']},
  // gpu-spatial-analysis/polygon-coverage-simplification/gpu-coverage-simplification.ts: polygon rings; simplified positions and ring offsets
  GPUCoverageSimplification: {inputs: ['polygons'], outputs: ['polygons']},
  // gpu-spatial-analysis/hilbert-keys/gpu-hilbert-keys.ts: positions or minima and maxima, bounds; keys, sorted rows
  GPUHilbertKeys: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/spatial-join/gpu-spatial-join-candidates.ts: left, right GPUSpatialJoinGeometry; GPUCompactPairPort
  GPUSpatialJoinCandidates: {inputs: ['points', 'lines', 'polygons'], outputs: ['pairs']},
  // gpu-spatial-analysis/spatial-join/gpu-spatial-join-prepared.ts: geometry; bounds and BVH reused by joins (not a table; pairs chosen as the join product)
  GPUSpatialJoinPrepared: {inputs: ['points', 'lines', 'polygons'], outputs: []},
  // gpu-spatial-analysis/spatial-join/gpu-point-in-polygon-join.ts: points, polygons; pointFeatureIds, matches
  GPUPointInPolygonJoin: {inputs: ['points', 'polygons'], outputs: ['attributes', 'pairs']},
  // gpu-spatial-analysis/spatial-join/gpu-nearest-feature-join.ts: queries, features; nearestFeatureIds, neighborIds plus original neighborRows, matches
  GPUNearestFeatureJoin: {
    inputs: ['points', 'lines', 'polygons'],
    outputs: ['attributes', 'pairs']
  },
  // gpu-spatial-analysis/spatial-join/gpu-buffer-selection.ts: points, features, radius; outputMask, distances
  GPUBufferSelection: {
    inputs: ['points', 'lines', 'polygons', 'attributes'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/offset-expansion/gpu-offset-expansion.ts: offsets view; owners and local index
  GPUOffsetExpansion: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/bounds-filter/gpu-bounds-filter.ts: bounds float32x4, parameters; selection mask
  GPUBoundsFilter: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/neighbor-search/gpu-neighbor-search.ts: positions, parameters, mode knn or radius; spatial weights CSR
  GPUNeighborSearch: {inputs: ['points', 'parameters'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/point-spanning-forest/gpu-point-minimum-spanning-forest.ts
  GPUPointMinimumSpanningForest: {
    inputs: ['points', 'network', 'parameters'],
    outputs: ['network', 'attributes', 'pairs', 'summary']
  },
  // gpu-spatial-analysis/spatial-weights/gpu-contiguity-weights.ts: polygons; spatial weights CSR
  GPUContiguityWeights: {inputs: ['polygons'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-lattice-weights.ts: width, height, criterion (generator, mask optional); spatial weights CSR
  GPULatticeWeights: {inputs: ['parameters'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/cell-weights/gpu-cell-weights.ts: H3 cell IDs and disk policies; shared CSR
  GPUCellWeights: {inputs: ['cells', 'parameters'], outputs: ['spatial-weights', 'network']},
  // gpu-spatial-analysis/spatial-join/gpu-nearest-feature-weights.ts: neighborRows, neighborCounts, neighborDistances; spatial weights CSR
  GPUNearestFeatureWeights: {inputs: ['attributes'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-transform.ts: weights; transformed weights
  GPUSpatialWeightsTransform: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra.ts: weights; combined weights
  GPUSpatialWeightsAlgebra: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-summary.ts: weights; statistics, counts
  GPUSpatialWeightsSummary: {inputs: ['spatial-weights'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-transpose.ts: weights; transposed weights
  GPUSpatialWeightsTranspose: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-validation.ts: weights; flags, invalidCount
  GPUSpatialWeightsValidation: {inputs: ['spatial-weights'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transform.ts: weights chunks; transformed weights
  GPUChunkedSpatialWeightsTransform: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-algebra.ts: weights chunks; combined weights
  GPUChunkedSpatialWeightsAlgebra: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transpose.ts: weights chunks; transposed chunks
  GPUChunkedSpatialWeightsTranspose: {inputs: ['spatial-weights'], outputs: ['spatial-weights']},
  // gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-validation.ts: weights chunks; flags, invalidCount
  GPUChunkedSpatialWeightsValidation: {
    inputs: ['spatial-weights'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-weights/gpu-spatial-lag.ts: values, weights; lag column
  GPUSpatialLag: {inputs: ['attributes', 'spatial-weights'], outputs: ['attributes']},
  // gpu-spatial-analysis/map-coloring/gpu-map-coloring.ts: weights, parameters; colors per polygon
  GPUMapColoring: {inputs: ['spatial-weights', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/cell-indexing/gpu-point-to-cell.ts: positions; cells
  GPUPointToCell: {inputs: ['points'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-indexing/gpu-cell-geometry.ts: cells; boundaries, centers
  GPUCellGeometry: {inputs: ['cells'], outputs: ['polygons', 'points']},
  // gpu-spatial-analysis/raster-cell-exchange/gpu-raster-to-h3.ts
  GPURasterToH3: {
    inputs: ['surface', 'cells', 'polygons', 'points', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/raster-cell-exchange/gpu-h3-to-raster.ts
  GPUH3ToRaster: {
    inputs: ['cells', 'polygons', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/cell-topology/gpu-cell-topology.ts: cells; neighbor, parent or child cells
  GPUCellTopology: {inputs: ['cells'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-topology/gpu-cell-compaction.ts: cells; compacted or expanded cells
  GPUCellCompaction: {inputs: ['cells'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-topology/gpu-cell-grid-path.ts: origins, destinations; path cells, distances
  GPUCellGridPath: {inputs: ['cells'], outputs: ['cells', 'attributes']},
  // gpu-spatial-analysis/cell-indexing/gpu-cell-measures.ts: cells; areas, perimeters, edge lengths
  GPUCellMeasures: {inputs: ['cells'], outputs: ['attributes']},
  // gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts: polygons; cells, featureIds
  GPUCellCover: {inputs: ['polygons'], outputs: ['cells', 'attributes']},
  // gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation.ts: positions or cells, values; GPUCellTable
  GPUCellAggregation: {inputs: ['points', 'cells', 'attributes'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-aggregation/gpu-cell-rollup.ts: source GPUCellTable; coarser GPUCellTable
  GPUCellRollup: {inputs: ['cells'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-aggregation/gpu-cell-pyramid.ts: resolutions; levels of GPUCellTable
  GPUCellPyramid: {inputs: ['points', 'cells', 'attributes'], outputs: ['cells']},
  // gpu-spatial-analysis/cell-aggregation/gpu-cell-level-selection.ts: levelCounts, activeLevel; draw arguments
  GPUCellLevelSelection: {inputs: ['attributes', 'parameters'], outputs: ['render-geometry']},
  // gpu-spatial-analysis/cell-set-outline/gpu-cell-set-outline.ts: cells, groups; boundary edge endpoints
  GPUCellSetOutline: {inputs: ['cells'], outputs: ['lines']},
  // gpu-spatial-analysis/cell-table-compare/gpu-cell-table-compare.ts: before, after GPUCellTable; delta, ratio, zScore
  GPUCellTableCompare: {inputs: ['cells'], outputs: ['cells', 'attributes']},
  // gpu-spatial-analysis/point-density/gpu-point-density.ts: positions, weights, gridSize; per-cell values
  GPUPointDensity: {inputs: ['points', 'attributes', 'parameters'], outputs: ['surface']},
  // gpu-spatial-analysis/point-density/progressive-density/gpu-progressive-density.ts
  GPUProgressiveDensity: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-spatial-analysis/point-density/gpu-kernel-density.ts: positions, weights, grid GPURasterMetadata; values
  GPUKernelDensity: {inputs: ['points', 'attributes', 'parameters'], outputs: ['surface']},
  // gpu-spatial-analysis/line-density/gpu-line-density.ts: columns, rows, line fields, parameters; lengths, densities per cell
  GPULineDensity: {inputs: ['lines', 'parameters'], outputs: ['surface', 'attributes']},
  // gpu-spatial-analysis/line-density/gpu-line-length-per-polygon.ts: lines, polygons, weights; lengths per polygon
  GPULineLengthPerPolygon: {inputs: ['lines', 'polygons', 'attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/spatial-interpolation/gpu-inverse-distance-weighting.ts: positions, values, grid; values
  GPUInverseDistanceWeighting: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // gpu-spatial-analysis/spatial-interpolation/gpu-kriging.ts: positions, values, grid; values, variance
  GPUKriging: {inputs: ['points', 'attributes', 'parameters'], outputs: ['surface']},
  // gpu-spatial-analysis/spatial-interpolation/global-rbf/gpu-global-rbf.ts
  GPUGlobalRBF: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-interpolation/global-kriging/gpu-global-kriging.ts
  GPUGlobalKriging: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-interpolation/indicator-kriging/gpu-indicator-kriging.ts
  GPUIndicatorKriging: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/spatial-interpolation/regression-kriging/add-regression-kriging-recipe.ts
  addRegressionKrigingRecipe: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-interpolation/tin-grid/gpu-tin-grid.ts
  GPUTINGrid: {
    inputs: ['points', 'surface', 'parameters'],
    outputs: ['surface', 'summary']
  },
  // gpu-spatial-analysis/variance-reduction-design/gpu-kriging-variance-reduction.ts
  GPUKrigingVarianceReduction: {
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/variance-reduction-design/mutual-information/gpu-kriging-mutual-information.ts
  GPUKrigingMutualInformation: {
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-interpolation/gpu-focal-statistics.ts: values, grid, parameters; mean, min, max
  GPUFocalStatistics: {inputs: ['surface', 'parameters'], outputs: ['surface']},
  // gpu-spatial-analysis/zonal-statistics/gpu-zonal-statistics.ts: features, positions, values; counts, sums, means
  GPUZonalStatistics: {inputs: ['points', 'polygons', 'attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/region-statistics/gpu-region-mask.ts: positions, region; 0/1 mask
  GPURegionMask: {inputs: ['points', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/region-statistics/gpu-pick-region-mask.ts: picks; 0/1 mask
  GPUPickRegionMask: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/region-statistics/gpu-region-statistics.ts: positions, values, region; summary, selected ids
  GPURegionStatistics: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-clustering/gpu-dbscan.ts: positions, times, parameters; labels, centroids
  GPUDBSCAN: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'points']
  },
  // gpu-spatial-analysis/spatial-clustering/gpu-spatial-kmeans.ts: positions, k, parameters; labels, centers
  GPUSpatialKMeans: {inputs: ['points', 'parameters'], outputs: ['attributes', 'points']},
  // gpu-spatial-analysis/spatial-regionalization/gpu-spatial-weights-minimum-spanning-tree.ts: weights, values; componentLabels, treeEdgeFlags
  GPUSpatialWeightsMinimumSpanningTree: {
    inputs: ['spatial-weights', 'attributes'],
    outputs: ['regions', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regionalization/gpu-skater-regions.ts: weights, values, treeEdgeFlags, componentLabels; labels
  GPUSkaterRegions: {inputs: ['spatial-weights', 'attributes', 'regions'], outputs: ['regions']},
  // gpu-spatial-analysis/spatial-regionalization/gpu-region-partition-evaluation.ts: values, labels, weights; summary
  GPURegionPartitionEvaluation: {
    inputs: ['attributes', 'regions', 'spatial-weights'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/group-geometry/gpu-group-geometry.ts: positions, labels, weights; centers, bounds, ellipses
  GPUGroupGeometry: {
    inputs: ['points', 'attributes', 'regions', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // gpu-spatial-analysis/group-geometry/gpu-group-convex-hull.ts: positions, labels; hull vertices and offsets
  GPUGroupConvexHull: {inputs: ['points', 'attributes', 'regions'], outputs: ['polygons']},
  // gpu-spatial-analysis/outlier-detection/gpu-local-outlier-factor.ts: neighbors GPUSpatialWeights, parameters; lof, outlier
  GPULocalOutlierFactor: {inputs: ['spatial-weights', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/similar-locations/gpu-similar-locations.ts: values, referenceMask, parameters; ranks, distances
  GPUSimilarLocations: {inputs: ['attributes', 'parameters'], outputs: ['attributes']},
  // gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search.ts
  GPUMultimodalAnalogueSearch: {
    inputs: ['attributes', 'points', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/global-spatial-statistics/gpu-global-spatial-statistics.ts: weights, values; summary
  GPUGlobalSpatialStatistics: {inputs: ['attributes', 'spatial-weights'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-autocorrelation/gpu-hot-spot-analysis.ts: weights, values, parameters; zScores, bins, globalStatistics
  GPUHotSpotAnalysis: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts: weights, values, parameters; zScores, quadrants, globalStatistics
  GPULocalMoran: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test.ts: weights, values, parameters; pseudoPValues, classes
  GPULocalPermutationTest: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/permutation-inference/gpu-global-permutation-test.ts: weights, values, parameters; summary, referenceDistribution
  GPUGlobalPermutationTest: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/neighborhood-summary/gpu-neighborhood-summary.ts: weights, values, categories; per-row table
  GPUNeighborhoodSummary: {inputs: ['attributes', 'spatial-weights'], outputs: ['attributes']},
  // gpu-spatial-analysis/rate-smoothing/gpu-empirical-bayes-rates.ts: events, populations; smoothedRates, summary
  GPUEmpiricalBayesRates: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/rate-smoothing/gpu-spatial-empirical-bayes-rates.ts: events, populations, weights; spatialRates
  GPUSpatialEmpiricalBayesRates: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/rate-smoothing/bym2/gpu-bym2-conditional-mode.ts: counts, expectedCounts, weights, parameters; effects, fittedCounts, status
  GPUBYM2ConditionalMode: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-autocorrelation/gpu-rate-standardization.ts: events, populations; standardizedRates
  GPUAssuncaoReisStandardization: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/multiple-testing/gpu-multiple-testing-adjustment.ts: pValues; adjustedPValues
  GPUMultipleTestingAdjustment: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/scan-statistics/gpu-spatial-scan-statistic.ts: positions, cases, timeBuckets, parameters; clusterIndices, statistics
  GPUSpatialScanStatistic: {
    inputs: ['points', 'attributes', 'time-series', 'parameters'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/space-time-tests/gpu-knox-test.ts: pairs GPUSpatialWeights, times, parameters; summary
  GPUKnoxTest: {inputs: ['spatial-weights', 'attributes', 'parameters'], outputs: ['summary']},
  // gpu-spatial-analysis/space-time-tests/gpu-mantel-test.ts: pairs GPUSpatialWeights, times, parameters; summary
  GPUMantelTest: {inputs: ['spatial-weights', 'attributes', 'parameters'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-regression/gpu-ordinary-least-squares.ts: predictors, response; coefficients, residuals
  GPUOrdinaryLeastSquares: {inputs: ['attributes'], outputs: ['summary', 'attributes']},
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-regression-diagnostics.ts: weights, predictors, response, residuals; tests, summary
  GPUSpatialRegressionDiagnostics: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-two-stage-least-squares.ts: weights, predictors, response; table, residuals
  GPUSpatialTwoStageLeastSquares: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-error-gm.ts: weights, predictors, response; table, residuals
  GPUSpatialErrorGM: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-maximum-likelihood.ts: weights, predictors, response; table, residuals
  GPUSpatialLagMaximumLikelihood: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-error-maximum-likelihood.ts: weights, predictors, response; table, residuals
  GPUSpatialErrorMaximumLikelihood: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-weights-traces.ts: weights, maximumPower; powerTraces, powerSums
  GPUSpatialWeightsTraces: {inputs: ['spatial-weights'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts.ts: coefficients, traces; impacts
  GPUSpatialLagImpacts: {inputs: ['summary'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-regression/durbin-impacts/gpu-spatial-durbin-impacts.ts
  GPUSpatialDurbinImpacts: {inputs: ['summary'], outputs: ['summary']},
  // gpu-spatial-analysis/spatial-regression/gpu-geographically-weighted-regression.ts: positions, predictors, response, parameters; coefficients, localR2
  GPUGeographicallyWeightedRegression: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/spatial-regression/gpu-geographically-weighted-regression-nonstationarity-test.ts: positions, predictors, response, coefficients; table, summary
  GPUGeographicallyWeightedRegressionNonstationarityTest: {
    inputs: ['points', 'attributes'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/bayesian-change/gpu-bayesian-change-accumulation.ts
  GPUBayesianChangeAccumulation: {
    inputs: ['time-series', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/object-lineage/object-history/gpu-object-lineage-change.ts
  GPUObjectLineageChange: {
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/distribution-dynamics/gpu-class-assignment.ts: values, breaks; class per row
  GPUClassAssignment: {inputs: ['attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/distribution-dynamics/gpu-classification-fit.ts: values, classes; summary
  GPUClassificationFit: {inputs: ['attributes'], outputs: ['summary']},
  // gpu-spatial-analysis/distribution-dynamics/gpu-transition-matrix.ts: classes over periodCount; transition counts
  GPUTransitionMatrix: {inputs: ['time-series'], outputs: ['summary']},
  // Rank panels, optional location mask, and observed CSR transition counts with status.
  GPUSparseRankMarkov: {inputs: ['time-series', 'attributes'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/distribution-dynamics/gpu-spatial-markov.ts: values, classes, weights, periodCount; transition counts
  GPUSpatialMarkov: {
    inputs: ['time-series', 'spatial-weights', 'attributes', 'parameters'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/distribution-dynamics/gpu-lisa-markov.ts: values, weights, periodCount; transition counts
  GPULISAMarkov: {inputs: ['time-series', 'spatial-weights', 'parameters'], outputs: ['summary']},
  // gpu-spatial-analysis/distribution-dynamics/gpu-transition-diagnostics.ts: counts; homogeneity, steadyStates
  GPUTransitionDiagnostics: {inputs: ['summary'], outputs: ['summary']},
  // gpu-spatial-analysis/emerging-hot-spots/gpu-emerging-hot-spots.ts: values, sliceCount, weights; category, trendZ
  GPUEmergingHotSpots: {
    inputs: ['time-series', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary']
  },
  // gpu-spatial-analysis/catchment-accessibility/gpu-catchment-accessibility.ts: supply, demand, facilityWeights; accessibility
  GPUCatchmentAccessibility: {inputs: ['attributes', 'spatial-weights'], outputs: ['attributes']},
  // gpu-spatial-analysis/catchment-accessibility/gpu-huff-trade-areas.ts: attractiveness, demandWeights, parameters; tradeArea, probabilities
  GPUHuffTradeAreas: {
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes']
  },
  // gpu-spatial-analysis/segregation/gpu-segregation.ts: groupCounts, scales; indices, local indices
  GPUSegregation: {inputs: ['attributes', 'spatial-weights'], outputs: ['summary', 'attributes']},
  // gpu-spatial-analysis/areal-interpolation/gpu-areal-interpolation.ts: grid, sourceZones, targetZones, cellWeights; weights, areas
  GPUArealInterpolation: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['spatial-weights', 'attributes']
  },
  // gpu-spatial-analysis/areal-interpolation/gpu-pycnophylactic-interpolation.ts: grid, zones, totals, parameters; mass, density
  GPUPycnophylacticInterpolation: {
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface']
  },
  // gpu-spatial-analysis/trajectory-analysis/gpu-trajectory-metrics.ts: trajectory geometry fields, parameters; track lengths, stops
  GPUTrajectoryMetrics: {inputs: ['trajectories', 'parameters'], outputs: ['attributes', 'points']},
  // gpu-spatial-analysis/trajectory-interpolation/gpu-trajectory-playhead.ts: trajectory fields, parameters; currentPositions, speeds
  GPUTrajectoryPlayhead: {
    inputs: ['trajectories', 'parameters'],
    outputs: ['points', 'attributes']
  },
  // gpu-spatial-analysis/trajectory-interpolation/gpu-trajectory-resample.ts: trajectory fields, sampleCount; samples
  GPUTrajectoryResample: {inputs: ['trajectories'], outputs: ['trajectories']},
  // gpu-spatial-analysis/trajectory-zones/gpu-zone-events.ts: tracks, zones; events, dwellTimes
  GPUZoneEvents: {inputs: ['trajectories', 'polygons'], outputs: ['pairs', 'attributes']},
  // gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-encounters.ts: samples, distance, bucketCount; encounter output
  GPUTrajectoryEncounters: {inputs: ['trajectories', 'attributes'], outputs: ['pairs']},
  // gpu-spatial-analysis/trajectory-encounters/convoys/gpu-trajectory-convoys.ts: bucketed encounter pairs and size/duration thresholds; intervals, member masks and status
  GPUTrajectoryConvoys: {inputs: ['pairs', 'parameters'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-closest-approach.ts: trajectory fields, distance; pairs
  GPUTrajectoryClosestApproach: {inputs: ['trajectories'], outputs: ['pairs']},
  // gpu-spatial-analysis/track-similarity/gpu-track-similarity.ts: linesA, linesB, pairA, pairB; hausdorff, frechet
  GPUTrackSimilarity: {inputs: ['lines', 'pairs'], outputs: ['attributes']},
  // gpu-spatial-analysis/trajectory-encounters/clock-encounters.ts: tracks resampled to a clock, distance; encounter pairs
  addClockEncounters: {inputs: ['trajectories'], outputs: ['pairs']},
  // gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample.ts: optional raster mask and seed/geometry parameters; positions, cell IDs and status
  GPUPoissonDiskSample: {
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/poisson-disk-sample/sample-elimination/gpu-poisson-disk-sample-elimination.ts
  GPUPoissonDiskSampleElimination: {
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes', 'summary']
  },
  // gpu-spatial-analysis/point-process/survey-response/gpu-continuous-survey-response.ts: wave provenance, response and identity columns; selected rows, probabilities and counts
  GPUContinuousSurveyResponse: {inputs: ['attributes'], outputs: ['attributes', 'summary']},
  // gpu-spatial-analysis/point-process/survey-sample/gpu-spatial-sample-local-variance.ts
  GPUSpatialSampleLocalVariance: {
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['summary']
  },
  // gpu-spatial-analysis/recipes/change-of-support-recipe.ts: source and target zones, values; transferred values, weights
  addChangeOfSupportRecipe: {
    inputs: ['polygons', 'attributes'],
    outputs: ['attributes', 'spatial-weights']
  },
  // gpu-spatial-analysis/recipes/cluster-and-outline-recipe.ts: positions; labels, hull polygons, measures
  addClusterAndOutlineRecipe: {inputs: ['points'], outputs: ['attributes', 'polygons']},
  // gpu-spatial-analysis/recipes/fleet-dwell-recipe.ts: tracks, zones; events, dwell per zone
  addFleetDwellZoneEventsRecipe: {
    inputs: ['trajectories', 'polygons'],
    outputs: ['attributes', 'pairs']
  },
  // gpu-spatial-analysis/recipes/hot-spot-analysis-recipe.ts: points with study area or raster; cell z-scores, classes
  addHotSpotAnalysisRecipe: {
    inputs: ['points', 'polygons', 'surface'],
    outputs: ['cells', 'attributes']
  },
  // gpu-spatial-analysis/recipes/period-comparison-recipe.ts: two periods of events; compare table, classes
  addPeriodComparisonRecipe: {inputs: ['points', 'attributes'], outputs: ['cells', 'attributes']},
  // gpu-spatial-analysis/recipes/rate-cluster-map-recipe.ts: counts, populations, polygons; cluster class colors
  addRateClusterMapRecipe: {inputs: ['polygons', 'attributes'], outputs: ['attributes']},
  // gpu-spatial-analysis/recipes/space-time-hot-spots-recipe.ts: timestamped events; category per cell
  addSpaceTimeHotSpotsRecipe: {inputs: ['points', 'time-series'], outputs: ['attributes']},
  // gpu-spatial-analysis/recipes/spatial-regression-recipe.ts: predictors, response, weights; decision, residual map
  addSpatialRegressionRecipe: {
    inputs: ['attributes', 'spatial-weights'],
    outputs: ['summary', 'attributes']
  },
  // gpu-spatial-analysis/recipes/straight-line-catchments-recipe.ts: facilities, value raster; allocation raster, zonal statistics
  addStraightLineCatchmentsRecipe: {
    inputs: ['points', 'surface'],
    outputs: ['surface', 'attributes']
  },
  // gpu-spatial-analysis/spatial-perception-query/gpu-query-scope.ts
  GPUQueryScope: {
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary']
  }
});

/** Freezes every row and its kind lists, so a caller cannot change what later calls see. */
function freezeKindRecords(
  rows: Record<string, GPUAnalysisOperatorKinds>
): Readonly<Record<string, GPUAnalysisOperatorKinds>> {
  for (const row of Object.values(rows)) {
    Object.freeze(row.inputs);
    Object.freeze(row.outputs);
    Object.freeze(row);
  }
  return Object.freeze(rows);
}

/** Compatibility name for the static records formerly used only as resolver supplements. */
export const GPU_ANALYSIS_OPERATOR_KIND_SUPPLEMENTS = GPU_ANALYSIS_OPERATOR_KIND_RECORDS;
