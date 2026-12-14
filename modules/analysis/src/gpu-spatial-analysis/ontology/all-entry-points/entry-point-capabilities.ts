// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisCapability} from '../spatial-analysis-ontology';
import {
  freezeCatalog,
  withCatalogStability,
  type CatalogCapabilityDefinition
} from '../freeze-catalog';
import {
  HYDROCLIMATE_OPERATORS,
  RIVER_HYDRAULICS_OPERATORS,
  WATER_OPTICS_OPERATORS,
  LANDSCAPE_WINDOW_OPERATORS,
  RADAR_DEFORMATION_OPERATORS
} from './environmental-raster-metadata';

/**
 * Additive capability families for the qualified catalog. The inventory generator can continue to use the historical `GPU_SPATIAL_ANALYSIS_CAPABILITIES` list.
 * Use `getGPUAnalysisCapabilityCatalog()` for the whole set.
 */
const ENTRY_POINT_CAPABILITY_DEFINITIONS: readonly CatalogCapabilityDefinition[] = [
  {
    id: 'adaptive-time-step',
    title: 'Adaptive time stepping',
    status: 'available',
    domain: 'execution',
    stage: 'transform',
    summary: 'Advances a periodic scalar field with adaptive durations and GPU-side rollback.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUAdaptiveTimeStep']
  },
  {
    id: 'active-set',
    title: 'Active-set compaction',
    status: 'available',
    domain: 'execution',
    stage: 'construct',
    summary: 'Compacts active rows in source order and publishes a count for indirect dispatch.',
    inputs: ['attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'capacity-bounded',
    operators: ['GPUActiveSet']
  },
  {
    id: 'active-set-propagation',
    title: 'Active-set grid propagation',
    status: 'available',
    domain: 'execution',
    stage: 'analyze',
    summary: 'Propagates two-neighbor activation on a masked grid and counts frontier work.',
    inputs: ['surface'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUActiveSetPropagation']
  },
  {
    id: 'certified-decision',
    title: 'Certified float32 decisions',
    status: 'available',
    domain: 'execution',
    stage: 'construct',
    summary:
      'Certifies packed orientation, incircle and threshold signs and lists source rows for CPU recheck.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none', 'planar', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUCertifiedDecision']
  },
  {
    id: 'counter-random-stream',
    title: 'Counter-based random streams',
    status: 'available',
    domain: 'execution',
    stage: 'construct',
    summary: 'Generates replayable random samples keyed by scenario, cell, step and draw.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUCounterRandomStream']
  },
  {
    id: 'scenario-ensemble',
    title: 'Counterfactual scenario ensembles',
    status: 'available',
    domain: 'execution',
    stage: 'orchestrate',
    summary: 'Runs a caller GPU model over scenario states and folds aligned scalar outputs.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUScenarioEnsemble']
  },
  {
    id: 'multilevel-monte-carlo',
    title: 'Multilevel Monte Carlo',
    status: 'available',
    domain: 'spatial-models',
    stage: 'analyze',
    summary: 'Estimates a model mean with coupled forward simulations at several fidelities.',
    inputs: ['parameters'],
    outputs: ['summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUMultilevelMonteCarlo']
  },
  {
    id: 'dirty-region-invalidation',
    title: 'Dirty-region invalidation',
    status: 'available',
    domain: 'execution',
    stage: 'orchestrate',
    summary: 'Propagates a raster edit through local stages and refreshes only the affected tiles.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUDirtyRegionInvalidation']
  },
  {
    id: 'inverse-problem-testing',
    title: 'Inverse-problem testing',
    status: 'available',
    domain: 'execution',
    stage: 'analyze',
    summary: 'Checks synthetic parameter recovery, gradients and adjoint identities.',
    inputs: ['attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['TwinExperiment', 'FiniteDifferenceGradientCheck', 'AdjointDotProductCheck']
  },
  {
    id: 'ensemble-optimization',
    title: 'Ensemble optimization',
    status: 'available',
    domain: 'spatial-models',
    stage: 'infer',
    summary: 'Fits continuous parameters by scoring batches of candidates with a forward model.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'parameters', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUEnsembleCMAES', 'GPUEnsembleCMAESBatch']
  },
  {
    id: 'ensemble-kalman-filter',
    title: 'Ensemble Kalman data assimilation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Assimilates sparse point measurements into a scalar forecast ensemble on a grid.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUEnsembleKalmanFilter']
  },
  {
    id: 'particle-filter-localization',
    title: 'Particle-filter localization',
    status: 'available',
    domain: 'movement',
    stage: 'infer',
    summary:
      'Estimates a planar pose from odometry and one occupancy or landmark-range observation.',
    inputs: ['points', 'attributes', 'surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUParticleFilterLocalization']
  },
  {
    id: 'pose-record-convert',
    title: 'Rigid pose record conversion',
    status: 'available',
    domain: 'execution',
    stage: 'transform',
    summary:
      'Converts matrix and quaternion pose records or inverts rigid matrix records in a batch.',
    inputs: ['attributes'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUPoseRecordConvert']
  },
  {
    id: 'neural-compute-kernels',
    title: 'Neural compute kernels',
    status: 'available',
    domain: 'execution',
    stage: 'infer',
    summary:
      'Builds GPU tensor stages for matrix multiplication, convolution, attention, rotary embedding, normalization and activation.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: [
      'GPUNeuralKernelSet',
      'GPUNeuralActivation',
      'GPUNeuralConvolution',
      'GPUNeuralDeformableConvolution',
      'GPUNeuralDepthwiseConvolution',
      'GPUNeuralFlashAttention',
      'GPUNeuralMatMul',
      'GPUNeuralResidualLayerNorm',
      'GPUNeuralRotaryEmbedding'
    ]
  },
  {
    id: 'neural-decode-kernels',
    title: 'Autoregressive neural decode',
    status: 'available',
    domain: 'execution',
    stage: 'infer',
    summary:
      'Builds resident key/value cache, one-token attention and projection, normalization, gating and token selection stages.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: [
      'GPUNeuralKeyValueCache',
      'GPUNeuralDecodeAttention',
      'GPUNeuralMatVec',
      'GPUNeuralRMSNorm',
      'GPUNeuralSwiGLU',
      'GPUNeuralTokenSampling'
    ]
  },
  {
    id: 'forest-inference',
    title: 'Imported forest inference',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Applies caller-supplied sparse random forests and boosted numerical trees to rows or calibrated raster stacks.',
    inputs: ['attributes', 'parameters', 'surface'],
    outputs: ['attributes'],
    coordinateModels: ['none', 'grid'],
    outputBound: 'source-sized',
    operators: ['GPUForestInference']
  },
  {
    id: 'classification-agreement',
    title: 'Classification agreement',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Reports ordinary or sample-weighted agreement for paired class columns or co-registered label bands.',
    inputs: ['attributes', 'surface'],
    outputs: ['attributes'],
    coordinateModels: ['none', 'grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUClassificationAgreement']
  },
  {
    id: 'forest-training',
    title: 'Histogram forest training',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'construct',
    summary: 'Fits a bounded bagged classification forest on caller-binned feature rows.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'parameters', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUForestTraining']
  },
  {
    id: 'permutation-importance',
    title: 'Permutation feature importance',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary: 'Measures how shuffling each feature changes a fitted model’s prediction loss.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUPermutationImportance']
  },
  {
    id: 'computation-recording',
    title: 'Computation recording',
    status: 'available',
    domain: 'workflow',
    stage: 'orchestrate',
    summary:
      'Records a command graph and captures bounded snapshots of its views for inspection and replay.',
    inputs: ['parameters', 'summary'],
    outputs: ['summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUComputationRecorder', 'GPUSnapshotArena', 'GPUSnapshotTap']
  },
  {
    id: 'selection-transfer',
    title: 'Selection transfer',
    status: 'available',
    domain: 'workflow',
    stage: 'transform',
    summary: 'Clears and scatters a selection mask across a GPU-resident relation.',
    inputs: ['attributes'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUTransferMask']
  },
  {
    id: 'network-construction',
    title: 'Network construction and transformation',
    status: 'available',
    domain: 'network-analysis',
    stage: 'construct',
    summary:
      'Builds routable networks from lines, snaps points to them, and derives line graphs, subgraphs and coarsened graphs.',
    inputs: ['lines', 'points', 'network', 'attributes', 'parameters'],
    outputs: ['network', 'attributes', 'summary'],
    coordinateModels: ['planar', 'topological'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUNetworkNoding',
      'GPUNetworkSnapping',
      'GPUNetworkLineGraph',
      'GPURiverReaches',
      'GPUStreetSimplification',
      'GPUNetworkSubgraphFilter',
      'GPUNetworkTraversalAdapter',
      'GPUGraphCoarsening',
      'GPUNetworkCoarsening'
    ]
  },
  {
    id: 'synthetic-road-scenes',
    title: 'Seeded road networks and trajectories',
    status: 'available',
    domain: 'network-analysis',
    stage: 'construct',
    summary: 'Generates planar streets and sampled walks with known routes, OD pairs and volumes.',
    inputs: ['attributes', 'parameters'],
    outputs: ['network', 'trajectories', 'pairs', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUSyntheticRoadScene'],
    relatedCapabilities: ['network-construction', 'network-movement']
  },
  {
    id: 'network-routing',
    title: 'Network routing',
    status: 'available',
    domain: 'network-analysis',
    stage: 'relate',
    summary:
      'Shortest-path costs, predecessor extraction, alternative routes, turn-aware and time-dependent routing on directed networks.',
    inputs: ['network', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'network', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUNetworkReachability',
      'GPUNetworkPathExtraction',
      'GPUAlternativeRoutes',
      'GPUKShortestPaths',
      'GPUNetworkPointRouting',
      'GPUNetworkDeltaSteppingRouting',
      'GPUNetworkTimeRouting',
      'GPUNetworkStopTour',
      'addNetworkStopTourLegPathRecipe',
      'GPUVehicleRelocation',
      'GPUNetworkPotentialPathArea',
      'GPUNetworkTravelTimePercentiles',
      'GPULinkClosureCriticality',
      'addNetworkDisruptionRecipe'
    ]
  },
  {
    id: 'network-accessibility',
    title: 'Network accessibility',
    status: 'available',
    domain: 'network-analysis',
    stage: 'aggregate',
    summary:
      'Cost matrices and tables, accessibility scores, service areas, isochrones and catchments from network travel costs.',
    inputs: ['network', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'spatial-weights', 'polygons', 'summary'],
    coordinateModels: ['topological', 'planar'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUNetworkCostMatrix',
      'GPUNetworkCostTable',
      'GPUNetworkAccessibility',
      'GPUNetworkCostWeights',
      'GPUNetworkServiceAreas',
      'GPUNetworkNearestPOIs',
      'GPUNetworkIsochrones',
      'GPUNetworkRationalAccess',
      'addDriveTimeCatchmentRecipe'
    ]
  },
  {
    id: 'terrain-edge-costs',
    title: 'Terrain profiles and directional edge costs',
    status: 'available',
    domain: 'network-analysis',
    stage: 'transform',
    summary:
      'Drapes lines, polygon rings and directed edge polylines on a height raster and measures their profiles and walking times.',
    inputs: ['lines', 'surface', 'attributes', 'parameters'],
    outputs: ['lines', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTerrainEdgeCosts']
  },
  {
    id: 'network-structure',
    title: 'Network structure and centrality',
    status: 'available',
    domain: 'network-analysis',
    stage: 'analyze',
    summary:
      'Degree, components, strongly connected components, k-hop neighborhoods, centrality and community detection on a network.',
    inputs: ['network', 'attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: [
      'GPUNetworkStructure',
      'GPUNetworkAudit',
      'GPUNetworkStronglyConnectedComponents',
      'GPUNetworkStatistics',
      'GPUStreetStatistics',
      'GPUStreetTurnAngles',
      'GPUNetworkAnalyticsColumns',
      'GPUNetworkNeighborhood',
      'GPUNetworkCentrality',
      'GPUNetworkCentralityScheduleStep',
      'GPUNetworkLouvain'
    ]
  },
  {
    id: 'graph-signal-filtering',
    title: 'Graph signal filtering',
    status: 'available',
    domain: 'network-analysis',
    stage: 'transform',
    summary:
      'Applies heat, band-pass and spectral wavelet filters or projects signals onto supplied Laplacian modes of a weighted undirected graph.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['GPUGraphSignalFilter', 'GPUGraphFourier']
  },
  {
    id: 'graph-neural-operator',
    title: 'Graph neural operator',
    status: 'available',
    domain: 'network-analysis',
    stage: 'infer',
    summary: 'Runs one caller-weighted message-passing layer on an irregular directed CSR graph.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['GPUGraphNeuralOperator']
  },
  {
    id: 'network-optimization',
    title: 'Network flow and facility optimization',
    status: 'available',
    domain: 'network-analysis',
    stage: 'analyze',
    summary: 'Network flow and capacity-constrained facility selection and allocation.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'fixed-sized',
    operators: [
      'GPUNetworkFlow',
      'GPUNetworkCirculation',
      'GPUTrafficAssignment',
      'GPUNetworkFacilityOptimization',
      'GPUCapacitatedPMedian',
      'addFacilityScenarioRecipe'
    ]
  },
  {
    id: 'network-point-patterns',
    title: 'Network point patterns',
    status: 'available',
    domain: 'network-analysis',
    stage: 'infer',
    summary: 'Network-constrained K functions and kernel density of events on a road network.',
    inputs: ['network', 'points', 'attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'fixed-sized',
    operators: ['GPUNetworkKFunction', 'GPUNetworkInhomogeneousK', 'GPUNetworkKernelDensity']
  },
  {
    id: 'network-movement',
    title: 'Network movement',
    status: 'available',
    domain: 'network-analysis',
    stage: 'analyze',
    summary:
      'Map matching of tracks to a network, origin-destination flow aggregation and track quality.',
    inputs: ['trajectories', 'network', 'attributes'],
    outputs: ['attributes', 'lines', 'summary'],
    coordinateModels: ['planar', 'topological'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUMapMatching',
      'GPUFlowAggregation',
      'GPUMapMatchedEdgeVolumes',
      'GPURadiationFlowModel',
      'GPUKernelFlowSmoothing',
      'addTrackQualityRecipe'
    ]
  },
  {
    id: 'spatial-mobility',
    title: 'Spatial mobility models',
    status: 'available',
    domain: 'movement',
    stage: 'infer',
    summary: 'Predicts zone-to-zone flows from populations and intervening opportunities.',
    inputs: ['points', 'attributes'],
    outputs: ['attributes'],
    coordinateModels: ['planar', 'spherical'],
    outputBound: 'fixed-sized',
    operators: ['GPUScalableRadiationFlowModel'],
    relatedCapabilities: ['movement-analysis', 'network-movement']
  },
  {
    id: 'trajectory-convoy-groups',
    title: 'Trajectory convoy groups',
    status: 'available',
    domain: 'movement',
    stage: 'analyze',
    summary: 'Finds density-connected groups that persist across consecutive encounter buckets.',
    inputs: ['pairs', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTrajectoryConvoys'],
    relatedCapabilities: ['movement-analysis']
  },
  {
    id: 'network-visualization',
    title: 'Network visualization layouts',
    status: 'available',
    domain: 'network-analysis',
    stage: 'transform',
    summary: 'Adjacency-matrix ordering and binning, and edge bundling into renderable polylines.',
    inputs: ['network', 'attributes'],
    outputs: ['render-geometry', 'attributes'],
    coordinateModels: ['topological'],
    outputBound: 'capacity-bounded',
    operators: ['GPUAdjacencyMatrix', 'GPUAdjacencyMatrixOrder', 'GPUEdgeBundling']
  },
  {
    id: 'terrain-hydrology',
    title: 'Terrain hydrology',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Flow direction and accumulation, watersheds, stream order and networks, flow distance and height above drainage on elevation rasters.',
    inputs: ['surface'],
    outputs: ['surface', 'attributes', 'lines', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUTerrainFlow',
      'GPUTerrainFlowFractions',
      'GPUTerrainBranchingFlow',
      'GPUTerrainTiledFlow',
      'GPUTerrainFlowDistance',
      'GPUTerrainWatersheds',
      'GPUTerrainStreamOrder',
      'GPUTerrainStreamNetwork',
      'GPUTerrainHeightAboveDrainage',
      'GPUTerrainHydrologicIndices',
      'GPUTerrainCatchmentSummary'
    ]
  },
  {
    id: 'terrain-pour-point-snap',
    title: 'Terrain pour-point snapping',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary:
      'Moves supplied outlets to eligible high-accumulation cells before watershed delineation.',
    inputs: ['surface', 'cells', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainPourPointSnap'],
    relatedCapabilities: ['terrain-hydrology'],
    limitation: 'One uniform planar tile with at most 32 cells of search reach per pixel axis.'
  },
  {
    id: 'terrain-paged-depression-fill',
    title: 'Paged terrain depression filling',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary: 'Fills depressions across tile seams in an elevation raster supplied as host pages.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['TerrainPagedDepressionFill']
  },
  {
    id: 'terrain-paged-d8-accumulation',
    title: 'Paged terrain D8 accumulation',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Counts contributing cells across tile seams in a pre-routed D8 raster supplied as host pages.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['TerrainPagedD8Accumulation']
  },
  {
    id: 'terrain-paged-branching-flow',
    title: 'Paged branching terrain transport',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Accumulates pre-routed branching flow over caller-owned raster pages with bounded WebGPU seam sweeps.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['TerrainPagedBranchingFlow'],
    relatedCapabilities: ['terrain-hydrology']
  },
  {
    id: 'forcing-schedule',
    title: 'Simulation forcing schedule',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary: 'Samples resident scalar or gridded forcing knots at an explicit simulation time.',
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUForcingSchedule'],
    relatedCapabilities: [
      'terrain-surface-runoff',
      'raster-infiltration',
      'raster-tracer-transport'
    ]
  },
  {
    id: 'terrain-surface-runoff',
    title: 'Terrain surface runoff',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Simulates surface runoff and shallow inundation over an elevation raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainSurfaceRunoff', 'GPUTerrainShallowWaterRunoff']
  },
  {
    id: 'terrain-static-inundation',
    title: 'Terrain static inundation',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Screens a fixed stage on a DEM using source connectivity or height above drainage.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['addTerrainStaticInundationRecipe'],
    relatedCapabilities: ['terrain-hydrology', 'terrain-surface-runoff'],
    limitation: 'One tile with bounded label or routing iterations and float32 stage and depth.'
  },
  {
    id: 'terrain-runoff-cma-es',
    title: 'Runoff rainfall calibration',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'infer',
    summary: 'Scores rainfall multipliers against observed runoff storage at fixed times.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['createGPUTerrainRunoffCMAESModel']
  },
  {
    id: 'terrain-runoff-multilevel-monte-carlo',
    title: 'Multilevel runoff Monte Carlo',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Estimates expected stored runoff volume from paired coarse and fine simulations.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUTerrainRunoffMultilevelMonteCarlo']
  },
  {
    id: 'terrain-runoff-ensemble',
    title: 'Runoff scenario ensemble',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Advances independent runoff worlds and counts depth exceedances over accepted cells.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainRunoffEnsemble']
  },
  {
    id: 'raster-tracer-transport',
    title: 'Raster tracer transport',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Advances a tracer with signed runoff face discharge, diffusion, decay and settling.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterTracerTransport']
  },
  {
    id: 'raster-inundation-record',
    title: 'Raster inundation record',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Accumulates flood depth, arrival, duration, speed, momentum flux and hazard per cell across accepted flow steps.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterInundationRecord']
  },
  {
    id: 'raster-infiltration',
    title: 'Raster infiltration',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Partitions raster rainfall into retained water and runoff excess using Green–Ampt or SCS curve number.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterInfiltration']
  },
  {
    id: 'terrain-hydraulic-erosion',
    title: 'Terrain hydraulic erosion',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Simulates rainfall-driven erosion, deposition and sediment transport on a DEM.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainHydraulicErosion']
  },
  {
    id: 'terrain-sediment-transport',
    title: 'Terrain sediment transport',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Advects suspended sediment through prescribed runoff and exchanges it with the bed.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainSedimentTransport']
  },
  {
    id: 'terrain-stream-power-erosion',
    title: 'Terrain stream-power erosion',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Advances stream-power incision on a fixed D8 drainage raster and optionally relaxes slopes above the talus angle.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainStreamPowerErosion']
  },
  {
    id: 'terrain-rockfall-ensemble',
    title: 'Terrain rockfall ensemble',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Maps seeded rockfall reach, peak energy and passages on a DEM, with optional first swept contact per realization.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainRockfallEnsemble']
  },
  {
    id: 'terrain-slope-stability',
    title: 'Terrain slope stability',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Screens shallow sliding by computing an infinite-slope factor of safety for each slope cell and soil scenario.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUTerrainSlopeStability']
  },
  {
    id: 'vegetation-stand-model',
    title: 'Vegetation stand model',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Simulates vegetation cover and biomass from terrain suitability, annual growth and competition.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUVegetationStandModel']
  },
  {
    id: 'terrain-traversability-cost',
    title: 'Terrain traversability cost',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Builds profile-specific travel costs and barriers from a DEM and optional surface classes.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainTraversabilityCost']
  },
  {
    id: 'terrain-conditioning',
    title: 'Terrain conditioning',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary: 'Decodes, repairs, breaches and co-registers elevation rasters before analysis.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUTerrainBreach',
      'GPUTerrainDepressionHierarchy',
      'GPUTerrainSpikeRepair',
      'GPUTerrainRGBDecode',
      'GPUTerrainDEMCoregistration'
    ]
  },
  {
    id: 'terrain-dem-difference',
    title: 'DEM cut and fill',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'aggregate',
    summary: 'Integrates detected elevation change over fractional polygon coverage.',
    inputs: ['surface', 'parameters'],
    outputs: ['summary'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'fixed-sized',
    operators: ['GPUTerrainDEMDifference']
  },
  {
    id: 'terrain-morphometry',
    title: 'Terrain morphometry',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Slope, aspect, curvature, ruggedness and contour lines of elevation rasters.',
    inputs: ['surface'],
    outputs: ['surface', 'lines'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUTerrainDerivatives',
      'GPUTerrainCurvature',
      'GPUTerrainRuggedness',
      'GPUTerrainVectorRuggedness',
      'GPUTerrainContours'
    ]
  },
  {
    id: 'terrain-adaptive-mesh',
    title: 'Adaptive terrain meshes',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'construct',
    summary: 'Triangulates a square elevation tile with a conservative vertical error bound.',
    inputs: ['surface', 'parameters'],
    outputs: ['triangle-mesh'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTerrainAdaptiveMesh']
  },
  {
    id: 'terrain-landforms',
    title: 'Terrain landforms and features',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Topographic position, landform classification, geomorphons, critical points, summits and profile peaks.',
    inputs: ['surface', 'points', 'attributes'],
    outputs: ['surface', 'attributes', 'points'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUTerrainTopographicPosition',
      'GPUTerrainWeissLandforms',
      'GPUGeomorphons',
      'GPUTerrainCriticalPoints',
      'GPUTerrainSummits',
      'GPUTerrainPeakSnap',
      'GPUProfilePeaks'
    ]
  },
  {
    id: 'terrain-visibility',
    title: 'Terrain visibility',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'relate',
    summary:
      'Viewsheds, line of sight, cumulative viewsheds and point horizon profiles over elevation rasters.',
    inputs: ['surface', 'points'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUTerrainViewshed',
      'GPUTerrainLineOfSight',
      'GPUTerrainCumulativeViewshed',
      'GPUPointHorizonProfile',
      'GPUPointHorizonVisibility'
    ]
  },
  {
    id: 'terrain-viewshed-coverage-placement',
    title: 'Viewshed coverage placement',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Selects observer sites by marginal weighted coverage of packed visibility masks.',
    inputs: ['surface', 'pairs', 'attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['none', 'grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUViewshedCoveragePlacement', 'addViewshedCoverageMasksRecipe']
  },
  {
    id: 'virtual-depth-camera',
    title: 'Virtual depth camera',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Simulates pinhole depth and incidence images over terrain and optional building heights.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUVirtualDepthCamera']
  },
  {
    id: 'terrain-camera-range-image',
    title: 'Terrain camera range images',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'relate',
    summary:
      'Casts posed pinhole camera rays into a bilinear elevation raster. The strided image dimensions fix the output length, with scalar traversal status for the image.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUTerrainCameraRangeImage']
  },
  {
    id: 'photo-terrain-drape',
    title: 'Photo terrain draping',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary:
      'Projects posed photos onto a DEM using camera range images and balances linear RGB over mutually visible terrain. The grid and photo count fix the output sizes.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUPhotoTerrainDrape']
  },
  {
    id: 'skyline-camera-pose',
    title: 'Skyline camera pose',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'relate',
    summary:
      'Ranks candidate camera orientations and fields of view by matching a photo skyline to a DEM horizon at a known observer. Publishes a capacity-bounded shortlist and fixed-size yaw costs and optional cell scores.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUSkylineCameraPose']
  },
  {
    id: 'terrain-noise-propagation',
    title: 'Terrain noise propagation',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Estimates combined A-weighted outdoor sound levels from point sources or caller-supplied area quadrature, with screening over a DEM and an optional co-registered barrier-height band.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'fixed-sized',
    operators: ['GPUTerrainNoisePropagation']
  },
  {
    id: 'terrain-radio-coverage',
    title: 'Terrain radio coverage',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Estimates received radio power from point transmitters across a DEM.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'fixed-sized',
    operators: ['GPUTerrainRadioCoverage']
  },
  {
    id: 'terrain-sky-visibility-dilution',
    title: 'GNSS sky visibility and dilution of precision',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Maps visible satellite counts and dilution of precision over a terrain grid.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUSkyVisibilityDilution']
  },
  {
    id: 'terrain-illumination',
    title: 'Terrain illumination',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary:
      'Solar position, horizon maps, cast shadows, shadow masks and irradiance over a day or date range.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid', 'spherical'],
    outputBound: 'source-sized',
    operators: [
      'GPUSolarPosition',
      'GPUTerrainHorizon',
      'GPUTerrainCastShadow',
      'GPUIncrementalTerrainCastShadow',
      'GPUSolarShadowMask',
      'GPUSolarIrradiance',
      'addUrbanSunJourneyRecipe'
    ]
  },
  {
    id: 'terrain-mean-radiant-temperature',
    title: 'Outdoor mean radiant temperature',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Estimates outdoor mean radiant temperature from sky, ground, walls and sunlight.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUMeanRadiantTemperature', 'addMeanRadiantTemperatureRecipe']
  },
  {
    id: 'terrain-roof-statistics',
    title: 'Per-footprint roof statistics',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'aggregate',
    summary: 'Summarizes relative heights, ground elevations and roof pitch by footprint.',
    inputs: ['surface', 'polygons', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['addRoofStatisticsRecipe']
  },
  {
    id: 'terrain-urban-surface',
    title: 'Urban surface model',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'construct',
    summary:
      'Builds an absolute surface raster from a bare-earth DEM, building footprints and optional canopy heights.',
    inputs: ['surface', 'polygons', 'attributes', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid', 'planar', 'spherical'],
    outputBound: 'fixed-sized',
    operators: ['addUrbanSurfaceRecipe'],
    relatedCapabilities: ['terrain-illumination', 'raster-zonal']
  },
  {
    id: 'terrain-relief-visualization',
    title: 'Terrain relief visualization',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary:
      'Local relief models, local dominance, hillshade blends and texture shading for relief display.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUSimpleLocalRelief',
      'GPUMultiScaleRelief',
      'GPULocalDominance',
      'GPUReliefBlend',
      'GPUReliefShading',
      'GPUTextureShading'
    ]
  },
  {
    id: 'terrain-wind',
    title: 'Terrain-following wind',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'A uniform wind deflected by the terrain so that it flows around and over relief.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTerrainFlowField']
  },
  {
    id: 'raster-algebra',
    title: 'Raster algebra',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Per-cell arithmetic, conditionals, reclassification, weighted overlay, cell statistics and contrast stretch.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterArithmetic',
      'GPURasterConditional',
      'GPURasterReclassify',
      'GPUWeightedOverlay',
      'GPURasterCellStatistics',
      'GPURasterStretch',
      'GPURasterContrastEqualization'
    ]
  },
  {
    id: 'raster-block-codec',
    title: 'Raster block compression',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Encodes a float32 raster band into independent 4 × 4 blocks or decodes those blocks on the original grid.',
    inputs: ['surface', 'compressed-raster', 'parameters'],
    outputs: ['compressed-raster', 'surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterBlockCodec']
  },
  {
    id: 'raster-block-compressed-statistics',
    title: 'Raster block compressed statistics',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Reduces zones and focal windows or samples planar points directly from compressed raster blocks.',
    inputs: ['compressed-raster', 'attributes', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterBlockCompressedStatistics']
  },
  {
    id: 'raster-wavelet-transform',
    title: 'Raster wavelet transform',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Decomposes dense integer rasters into CDF 5/3 subbands and reconstructs a selected resolution.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterWaveletTransform']
  },
  {
    id: 'raster-temporal-wavelet-transform',
    title: 'Temporal raster wavelet transform',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Applies multilevel reversible integer CDF 5/3 lifting along time on a packed raster stack with symmetric endpoints.',
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'time-series', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterTemporalWaveletTransform']
  },
  {
    id: 'raster-analysis-aware-codec',
    title: 'Analysis-aware raster compression',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Chooses the smallest raster codec payload that satisfies an error tolerance on a caller-defined downstream task.',
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUAnalysisAwareCodecSelection']
  },
  {
    id: 'raster-neural-representations',
    title: 'Raster neural representations',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Fits a raster coordinate network to one raster or a stack of aligned frames. Supports planar Fourier and SIREN models and WGS84 unit-sphere SIREN models. A temporal fit evaluates one supplied time per decode.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'parameters', 'summary'],
    coordinateModels: ['grid', 'planar', 'spherical'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterNeuralField']
  },
  {
    id: 'raster-neural-tile-compression',
    title: 'Raster neural tile compression',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Fits and quantizes tile coordinate networks, decodes overlapping tiles, and measures round-trip error on the source grid.',
    inputs: ['surface', 'compressed-raster', 'parameters'],
    outputs: ['compressed-raster', 'surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterNeuralTileCodec']
  },
  {
    id: 'raster-representation-error',
    title: 'Raster reconstruction error',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Compares co-registered raster bands and publishes fixed-size per-tile diagnostics and a cell-weighted global summary.',
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURepresentationErrorReport']
  },
  {
    id: 'raster-prediction-confidence',
    title: 'Raster prediction confidence',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Measures per-cell classification confidence and ensemble disagreement, with optional calibration against reference labels.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterPredictionConfidence']
  },
  {
    id: 'raster-gaussian-exceedance',
    title: 'Raster Gaussian exceedance',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Estimates strict exceedance probability from aligned mean and variance bands.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterGaussianExceedance']
  },
  {
    id: 'raster-change-significance',
    title: 'Raster change significance',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Tests two-epoch change per cell with explicit independence or same-cell covariance.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterChangeSignificance']
  },
  {
    id: 'raster-diffusion',
    title: 'Raster diffusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances a planar raster field by diffusion with optional sources and sinks.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterDiffusion']
  },
  {
    id: 'raster-acoustic-wave-field',
    title: 'Acoustic wave propagation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Advances pressure and staggered particle velocity on a planar sound-speed raster or an orthogonal layered volume. Field outputs have one row per cell or voxel. Optional receiver history needs stepCount × receiverCount rows, with at least one row when configured.',
    inputs: ['surface', 'voxel-grid', 'points', 'time-series', 'parameters'],
    outputs: ['surface', 'voxel-grid', 'time-series', 'summary'],
    coordinateModels: ['grid', 'planar', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUAcousticWaveField']
  },
  {
    id: 'raster-spectral-poisson',
    title: 'Spectral raster Poisson solve',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Solves Poisson and screened Poisson equations on a complete planar raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPURasterSpectralPoisson']
  },
  {
    id: 'raster-terrain-wind',
    title: 'Terrain wind projection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Projects depth-integrated wind flux on a periodic metric raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'mixed',
    operators: ['GPURasterTerrainWind']
  },
  {
    id: 'raster-view-factor-radiosity',
    title: 'View-factor radiosity',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Samples diffuse exchange between stepped raster facets and solves for radiosity.',
    inputs: ['surface', 'spatial-weights', 'attributes', 'parameters'],
    outputs: ['spatial-weights', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUViewFactorHits', 'GPURadiositySolve']
  },
  {
    id: 'raster-reaction-diffusion',
    title: 'Gray–Scott reaction–diffusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances two reacting and diffusing concentrations on a planar raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPUReactionDiffusion']
  },
  {
    id: 'raster-cellular-automaton',
    title: 'Raster cellular automaton',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances a raster of integer states using synchronous neighborhood rules.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterCellularAutomaton']
  },
  {
    id: 'raster-wave-function-collapse',
    title: 'Wave function collapse',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary: 'Constrains raster tile domains and generates a tiling from adjacency rules.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUWaveFunctionCollapse', 'GPUWaveFunctionCollapsePropagation']
  },
  {
    id: 'raster-neural-cellular-automaton',
    title: 'Neural cellular automaton',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances continuous raster state using a supplied neural neighborhood rule.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUNeuralCellularAutomaton']
  },
  {
    id: 'raster-physarum-network',
    title: 'Physarum transport network',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances raster-cell agents and their shared trail concentration field.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'points', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPUPhysarumNetwork']
  },
  {
    id: 'raster-tensor-street-tracing',
    title: 'Procedural streets and parcels',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Traces noded streets, extracts bounded blocks and cuts simple convex shells into child parcels.',
    inputs: ['surface', 'parameters', 'network', 'polygons'],
    outputs: ['lines', 'network', 'surface', 'polygons', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUTensorFieldStreetTracing',
      'GPUStreetParcelExtraction',
      'GPUStreetParcelSubdivision'
    ]
  },
  {
    id: 'raster-spectral',
    title: 'Raster spectral indices and unmixing',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Normalized-difference, vegetation and burn indices and least-squares spectral unmixing.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterNDWI',
      'GPURasterNBR',
      'GPURasterEVI',
      'GPURasterSAVI',
      'GPURasterSpectralUnmixing'
    ]
  },
  {
    id: 'raster-band-calibration',
    title: 'Raster band calibration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Converts a native scalar band to reflectance on its original grid using declared Sentinel-2 or asset radiometry.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterBandCalibration'],
    relatedCapabilities: ['raster-spectral', 'raster-mosaicking']
  },
  {
    id: 'raster-quality-mask',
    title: 'Raster quality mask',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Decodes native quality flags into an eligibility mask and separate source validity.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterQualityMask']
  },
  {
    id: 'raster-spectral-factorization',
    title: 'Raster spectral factorization',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Selects observed endmembers, estimates nonnegative abundances, or learns both factors of a spectral tile.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterEndmemberDiscovery', 'GPURasterSpectralISRA', 'GPURasterSpectralNMF']
  },
  {
    id: 'raster-spectral-classification',
    title: 'Classical spectral classification',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Fits mean spectra from labelled raster zones and classifies complete pixels by Euclidean distance or spectral angle.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterSpectralClassification']
  },
  {
    id: 'raster-pansharpening',
    title: 'Raster pansharpening',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Fuses prealigned multispectral and panchromatic bands and optionally measures full-reference spectral quality.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterPansharpen']
  },
  {
    id: 'raster-dark-object-correction',
    title: 'Raster dark-object correction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Estimates and subtracts one additive path reflectance from a calibrated band.',
    inputs: ['surface'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterDarkObjectCorrection']
  },
  {
    id: 'raster-focal',
    title: 'Raster focal operations',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Neighborhood statistics on rasters: focal pairs, rank filters, texture, structure tensors and nodata filling.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: [
      'GPURasterFocalPairs',
      'GPURasterRankFilter',
      'GPURasterTexture',
      'GPURasterStructureTensor',
      'GPURasterFillNoData',
      'GPURasterFillProvenance'
    ]
  },
  {
    id: 'raster-radar-backscatter',
    title: 'Radar backscatter preparation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Converts declared radar backscatter to linear power, filters masked speckle and prepares resident Sentinel-1 encoder inputs.',
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'time-series', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: [
      'GPURasterBackscatter',
      'GPURasterLeeSpeckleFilter',
      'GPUTesseraRadarPack',
      'GPUGalileoRadarNormalize'
    ]
  },
  {
    id: 'raster-morphology',
    title: 'Raster morphology and segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Geodesic reconstruction, hole filling, skeletons, medial axes, watershed segmentation and region graphs.',
    inputs: ['surface', 'regions'],
    outputs: ['surface', 'regions'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterReconstruction',
      'GPURasterFillHoles',
      'GPURasterSkeleton',
      'GPURasterMedialAxis',
      'GPURasterWatershedSegmentation',
      'GPURasterSuperpixels',
      'GPURasterRegionGraph'
    ]
  },
  {
    id: 'raster-object-classification',
    title: 'Raster object classification',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'orchestrate',
    summary:
      'Classifies marker watershed segments from band and shape features and traces contiguous class polygons.',
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'surface', 'polygons', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['addRasterObjectClassificationRecipe']
  },
  {
    id: 'raster-road-extraction',
    title: 'Road network extraction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Extracts road centerlines and length-weighted routing adjacency from probability rasters and stitches same-grade networks across tile seams.',
    inputs: ['surface', 'network', 'attributes', 'parameters'],
    outputs: ['lines', 'network', 'attributes', 'surface', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: [
      'addRoadExtractionRecipe',
      'GPURoadTilePreparation',
      'addPreparedRoadExtractionRecipe',
      'GPURoadEndpointStitching',
      'addRoadExtractionCostMatrix'
    ]
  },
  {
    id: 'raster-skeleton-network',
    title: 'Raster skeleton network extraction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Thins a binary raster and traces a bounded network with edge polylines and optional spur pruning.',
    inputs: ['surface', 'parameters'],
    outputs: ['network', 'lines', 'summary'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'capacity-bounded',
    operators: ['GPURasterSkeletonNetwork']
  },
  {
    id: 'physarum-trail-network',
    title: 'Physarum trail network extraction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Extracts a bounded undirected network and source-cell edge attachments from a deposited trail raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['network', 'lines', 'summary'],
    coordinateModels: ['grid', 'planar', 'ellipsoidal'],
    outputBound: 'capacity-bounded',
    operators: ['addPhysarumTrailNetworkRecipe']
  },
  {
    id: 'raster-scalar-field-persistence',
    title: 'Scalar-field persistence',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Pairs raster minima or maxima with their merge saddles and labels regions by births that survive a persistence cutoff.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'regions', 'pairs', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUScalarFieldPersistence']
  },
  {
    id: 'raster-segmentation-topology-cleanup',
    title: 'Segmentation topology cleanup',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Removes low-persistence islands, fills eligible holes and repairs class contacts and instance connectivity on a raster grid.',
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUSegmentationTopologyCleanup', 'GPUTiledSegmentationTopologyCleanup']
  },
  {
    id: 'raster-patches',
    title: 'Raster patches',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Equal-class components, per-patch metrics, sieve filtering and exploration frontiers from occupancy rasters.',
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'regions', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterConnectedComponents',
      'GPURasterPatchMetrics',
      'GPURasterSieve',
      'GPURasterOccupancyFrontiers'
    ]
  },
  {
    id: 'raster-tile-seam-reconciliation',
    title: 'Raster tile seam reconciliation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Joins equal-class regions at tile seams with optional border evidence and publishes minimum global cell IDs.',
    inputs: ['surface', 'regions', 'parameters'],
    outputs: ['surface', 'regions', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUTileSeamReconciliation', 'GPURasterWatershedSeamEvidence']
  },
  {
    id: 'raster-instance-deduplication',
    title: 'Instance deduplication',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Suppresses overlapping detection boxes or merges matching instance masks across raster tiles.',
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUInstanceDeduplication']
  },
  {
    id: 'raster-distance',
    title: 'Raster distance and cost surfaces',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Euclidean distance fields, least-cost distance and paths, Eikonal travel time and walking cost over rasters.',
    inputs: ['surface', 'points'],
    outputs: ['surface', 'lines'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUDistanceField',
      'GPUCostDistance',
      'GPUCostDistancePath',
      'GPURasterTravelTime',
      'GPURasterWalkingCost'
    ]
  },
  {
    id: 'nearshore-waves',
    title: 'Phase-resolving nearshore waves',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Steps a nearshore wave nest and accumulates time-window statistics and gauge records on the GPU.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUNearshoreWaves']
  },
  {
    id: 'wave-refraction',
    title: 'Wave refraction, shoaling and breaking',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Forward ray refraction and shoaling of a wave train over a bed elevation raster, depth-limited breaking of the combined sea, surf-zone breaker type and peel angle, and water depth from the motion of waves between two images.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUWaveRefraction',
      'GPUWaveBreaking',
      'GPUSurfZoneMetrics',
      'GPUWaveKinematicBathymetry'
    ]
  },
  {
    id: 'spline-trajectory-fit',
    title: 'Constrained spline trajectory fit',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Refines one planar cubic B-spline against a clearance raster with fixed endpoints and a smoothness penalty.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUSplineTrajectoryFit'],
    relatedCapabilities: ['raster-distance']
  },
  {
    id: 'crowd-simulation',
    title: 'Crowd simulation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Advances planar agents down a navigation field through passable raster cells.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'surface', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'mixed',
    operators: ['GPUCrowdSimulation']
  },
  {
    id: 'mppi-controller',
    title: 'Bounded planar MPPI control',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Samples bounded point-velocity sequences over a cost or clearance raster and publishes one weighted control update.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'mixed',
    operators: ['GPUMPPIController']
  },
  {
    id: 'raster-weighted-voronoi',
    title: 'Raster weighted Voronoi fields',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Assigns affine raster cells to weighted point seeds and counts the cells won by each seed.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'source-sized',
    operators: ['GPUWeightedVoronoiField']
  },
  {
    id: 'raster-fire-spread',
    title: 'Raster wildfire spread',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Computes wildfire arrival times and spread directions over a raster and folds arrival by a deadline across fire scenarios.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterFireSpread', 'GPURasterFireSpreadEnsemble', 'GPURasterFireFuel']
  },
  {
    id: 'raster-signed-distance-field',
    title: 'Polygon signed distance fields',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Samples signed Euclidean distance to polygon ring edges on an affine raster grid. Each distance and validity surface has grid.width * grid.height rows.',
    inputs: ['polygons', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUSignedDistanceField']
  },
  {
    id: 'raster-mesh-signed-distance-field',
    title: 'Mesh signed distance fields',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Samples Euclidean distance to indexed triangles on a dense Cartesian grid and uses signed generalized winding to classify each sample.',
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['voxel-grid', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUMeshSignedDistanceField']
  },
  {
    id: 'raster-h3-exchange',
    title: 'Raster and H3 value exchange',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Transfers intensive values between an affine raster and supplied H3 rows with boundaries in the same projected CRS.',
    inputs: ['surface', 'cells', 'polygons', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'surface', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterToH3', 'GPUH3ToRaster']
  },
  {
    id: 'raster-zonal',
    title: 'Raster zonal statistics',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'aggregate',
    summary:
      'Rasterizes polygons and summarizes rasters per zone, with exact fractional coverage and raster joins of points.',
    inputs: ['surface', 'polygons', 'points', 'regions'],
    outputs: ['attributes', 'summary', 'surface'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUPolygonRasterization',
      'GPUPolygonAttributeBurn',
      'GPURasterJoin',
      'GPURasterZonalStatistics',
      'GPURasterZonalDistribution',
      'GPURasterFractionalCoverage',
      'GPURasterFractionalZonalStatistics',
      'GPURasterFractionalCategoricalStatistics',
      'GPURasterFractionalZonalDistribution'
    ]
  },
  {
    id: 'raster-windowed-reduction',
    title: 'Windowed raster statistics',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'aggregate',
    summary: 'Reduces owned raster cores and folds certified partial statistics in plan order.',
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterWindowReduction', 'RasterWindowExecution']
  },
  {
    id: 'raster-contours',
    title: 'Raster contours and isobands',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Marching-squares isolines, filled isobands, closed isoband rings and contour boxplots from rasters.',
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'polygons', 'surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUIsolines',
      'GPUIsobands',
      'GPUIsobandRings',
      'GPUContourBoxplot',
      'addContourBoxplotVectorRecipe'
    ]
  },
  {
    id: 'raster-mask-polygons',
    title: 'Raster mask polygons',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Traces cell-edge shells and holes from class masks and simplifies shared boundaries within a tile.',
    inputs: ['surface', 'polygons', 'attributes', 'parameters'],
    outputs: ['polygons', 'attributes'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPURasterMaskPolygons', 'GPURasterMaskPolygonSimplification']
  },
  {
    id: 'raster-to-points',
    title: 'Raster cells to points',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Compacts valid raster cells into native-affine XY, calibrated values and source rows.',
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['grid', 'planar', 'spherical'],
    outputBound: 'capacity-bounded',
    operators: ['GPURasterToPoints']
  },
  {
    id: 'raster-volume-isosurface',
    title: 'Scalar volume isosurfaces',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Extracts an indexed triangle mesh at an isovalue of a regular 3D scalar volume with optional MC33 interior topology resolution.',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUVolumeIsosurface']
  },
  {
    id: 'raster-volume-gradient',
    title: 'Metric volume gradients',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Computes signed metric gradients and stencil validity on a regular 3D scalar volume, with optional per-brick bounds on the original scalar samples.',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['voxel-grid'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPUVolumeGradient']
  },
  {
    id: 'raster-volume-voxelization',
    title: 'Volume voxelization',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Converts extruded polygons, triangle meshes or points to packed occupancy and density.',
    inputs: ['polygons', 'triangle-mesh', 'points', 'parameters'],
    outputs: ['voxel-grid'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUVolumeVoxelization']
  },
  {
    id: 'raster-semantic-voxel-fusion',
    title: 'Persistent semantic voxel fusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Accumulates visible depth-aligned features in a persistent dense semantic volume and optionally samples fused attributes at supplied points.',
    inputs: ['surface', 'attributes', 'voxel-grid', 'parameters', 'points'],
    outputs: ['voxel-grid', 'attributes'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUSemanticVoxelFusion']
  },
  {
    id: 'depth-tsdf-fusion',
    title: 'Depth TSDF fusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'aggregate',
    summary:
      'Integrates calibrated depth and optional color into a persistent projective signed-distance volume.',
    inputs: ['surface', 'voxel-grid', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUDepthTSDFFusion']
  },
  {
    id: 'tsdf-esdf',
    title: 'TSDF Euclidean distance field',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Computes bounded signed metric distances to observed TSDF edge crossings.',
    inputs: ['voxel-grid', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUTSDFESDF']
  },
  {
    id: 'birds-eye-view-fusion',
    title: 'Bird’s-eye-view fusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'aggregate',
    summary:
      'Fuses calibrated depth and optional class probabilities into a ground-plane occupancy raster.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUBirdsEyeViewFusion']
  },
  {
    id: 'raster-volume-occupancy-fusion',
    title: 'Dense volume occupancy fusion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'aggregate',
    summary: 'Fuses range-ray segments into a persistent dense grid of log odds and validity.',
    inputs: ['points', 'voxel-grid', 'parameters'],
    outputs: ['voxel-grid'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUVolumeOccupancyFusion']
  },
  {
    id: 'raster-empty-space-skip',
    title: 'Empty-space skip fields',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary: 'Computes exact occupancy distances for skipping empty raster cells or voxels.',
    inputs: ['surface', 'voxel-grid'],
    outputs: ['surface', 'voxel-grid'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUEmptySpaceSkipField']
  },
  {
    id: 'raster-nested-empty-space-traversal',
    title: 'Nested empty-space traversal',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Finds the first occupied cell along a quantized segment through aligned voxel bricks.',
    inputs: ['voxel-grid', 'ray-batch'],
    outputs: ['attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUNestedEmptySpaceSkipTraversal']
  },
  {
    id: 'raster-label-surface-nets',
    title: 'Categorical volume interfaces',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary: 'Extracts shared indexed interfaces between labels on a regular 3D lattice.',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh', 'attributes'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPULabelSurfaceNets']
  },
  {
    id: 'raster-optical-flow',
    title: 'Dense image displacement',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Estimates per-pixel displacement between co-registered images with RAFT Small.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterOpticalFlow']
  },
  {
    id: 'raster-mask-warp',
    title: 'Optical-flow mask propagation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Propagates one previous-frame instance or probability band with supplied inverse flow and target visibility.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterMaskWarp']
  },
  {
    id: 'raster-scene-flow',
    title: 'Depth-backed scene flow',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Lifts supplied forward flow and calibrated consecutive depths to metre-scale XYZ displacement in one scene frame, with optional visibility classification from paired depths.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterSceneFlow'],
    relatedCapabilities: ['raster-optical-flow']
  },
  {
    id: 'video-point-tracking',
    title: 'Video point tracking',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Tracks queried image points through an offline RGB clip with BootsTAPIR v2.',
    inputs: ['surface', 'time-series', 'points', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUVideoPointTracking']
  },
  {
    id: 'raster-monocular-depth',
    title: 'Monocular inverse depth',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Estimates relative inverse depth per pixel from one RGB image.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterMonocularDepth']
  },
  {
    id: 'image-multiview-depth',
    title: 'Multiview depth and camera calibration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Estimates relative depth and camera calibration from RGB views of one scene, with optional conditioning on known cameras.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageMultiviewDepth']
  },
  {
    id: 'two-view-triangulation',
    title: 'Two-view triangulation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary:
      'Triangulates calibrated matches and seeds sparse structure from the first accepted pair.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUTwoViewTriangulation']
  },
  {
    id: 'image-plane-sweep-depth',
    title: 'Calibrated plane-sweep depth',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Estimates reference-camera axial depth, compares nonadjacent planes for ambiguity and optionally unprojects the selected depths with original reference-pixel lineage.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUImagePlaneSweepDepth']
  },
  {
    id: 'image-segment-anything',
    title: 'Promptable image segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Encodes RGB imagery once and predicts MobileSAM mask logits for point or box prompts.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageSegmentAnything']
  },
  {
    id: 'image-segment-anything-2',
    title: 'SAM 2.1 promptable image segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Encodes RGB imagery with Hiera-Tiny and predicts SAM 2.1 mask logits for point, box or prior-mask prompts.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageSegmentAnything2']
  },
  {
    id: 'video-segment-anything-2',
    title: 'SAM 2.1 promptable video segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Initializes from points, a box, prior logits or a supplied binary mask and propagates one object mask through consecutive frames with a bounded Hiera-Tiny memory bank.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUVideoSegmentAnything2']
  },
  {
    id: 'object-propagation',
    title: 'Image object propagation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Propagates instance labels and updates object boxes using aligned optical flow.',
    inputs: ['surface', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'regions', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUObjectPropagation']
  },
  {
    id: 'video-segment-anything',
    title: 'Promptable video segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Conditions on a mask or sparse prompts and uses persistent EfficientTAM memory to track one object over RGB frames in forward submission order or at consecutive descending frame indices.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUVideoSegmentAnything']
  },
  {
    id: 'prompt-extraction',
    title: 'Promptable raster extraction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Encodes RGB imagery once and extracts a raster mask and polygons from world prompts.',
    inputs: ['surface', 'attributes', 'points', 'parameters'],
    outputs: ['attributes', 'surface', 'polygons', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['addPromptExtractionImageRecipe', 'addPromptExtractionRecipe']
  },
  {
    id: 'raster-instance-segmentation',
    title: 'Tiled instance segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'orchestrate',
    summary:
      'Turns point and box prompts on overlapping RGB tiles into deduplicated polygons with prompt lineage.',
    inputs: ['surface', 'points', 'regions', 'parameters'],
    outputs: ['surface', 'polygons', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['addInstanceSegmentationRecipe']
  },
  {
    id: 'regression-kriging',
    title: 'Regression kriging',
    status: 'available',
    domain: 'density-and-interpolation',
    stage: 'infer',
    summary:
      'Fits an OLS trend and a residual variogram, then adds a local simple-kriging correction at each query point.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['addRegressionKrigingRecipe'],
    limitation:
      'Point variance is conditional on the fitted trend and covariance. Each query uses up to 32 neighbors.',
    relatedCapabilities: ['local-prediction-and-simulation']
  },
  {
    id: 'tinyclip-encoder',
    title: 'TinyCLIP image and text embeddings',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Encodes a token sequence or planar RGB crop into one TinyCLIP common-space vector.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUTinyCLIPEncoder']
  },
  {
    id: 'tinyclip-detection-selection',
    title: 'TinyCLIP detector selection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Scores supplied detector crops against a text embedding and retains matched boxes.',
    inputs: ['regions', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTinyCLIPDetectionSelection']
  },
  {
    id: 'tinyclip-prompt-extraction',
    title: 'Text-grounded instance extraction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'orchestrate',
    summary: 'Uses text-selected detector boxes to prompt MobileSAM masks and polygons.',
    inputs: ['surface', 'points', 'regions', 'attributes', 'parameters'],
    outputs: ['surface', 'polygons', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['addTinyCLIPPromptExtractionRecipe']
  },
  {
    id: 'image-feature-match',
    title: 'Sparse image feature matching',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Finds mutual XFeat correspondences between two images and optionally fits an affine pixel transform.',
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUImageFeatureMatch']
  },
  {
    id: 'depth-odometry',
    title: 'Depth-assisted frame odometry',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Estimates a rigid camera transform from matched pixels and paired axial depths and composes a world-to-camera path.',
    inputs: ['surface', 'points', 'pairs', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUDepthOdometry']
  },
  {
    id: 'cross-view-point-query',
    title: 'Cross-view point query',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Projects pixels between calibrated views and classifies visibility from metric axial depth.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'lines', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUCrossViewPointQuery']
  },
  {
    id: 'epipolar-feature-search',
    title: 'Epipolar feature search',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Searches a calibrated epipolar segment for dense-feature correspondences and reports ambiguity.',
    inputs: ['points', 'lines', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUEpipolarFeatureSearch']
  },
  {
    id: 'depth-reprojection',
    title: 'Depth reprojection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Propagates metric axial depth to the current camera grid and reports age and coverage.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUDepthReprojection']
  },
  {
    id: 'depth-scale-consistency',
    title: 'Temporal depth scale consistency',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Aligns monocular depth to metric references and smooths log scale over successive frames.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUDepthScaleConsistency']
  },
  {
    id: 'pose-graph-optimization',
    title: 'SE(3) pose graph optimization',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Refines anchored rigid poses against caller-supplied odometry and loop-closure constraints.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUPoseGraphOptimization']
  },
  {
    id: 'rig-extrinsic-calibration',
    title: 'Camera rig extrinsic calibration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Fits camera-to-rig transforms jointly from synchronized matches or known target observations.',
    inputs: ['points', 'pairs', 'surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPURigExtrinsicCalibration']
  },
  {
    id: 'keyframe-selection',
    title: 'Camera keyframe selection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Selects keyframes from supplied camera poses and tracked observations using overlap, angular parallax and track survival.',
    inputs: ['trajectories', 'attributes', 'parameters'],
    outputs: ['trajectories', 'attributes', 'summary'],
    coordinateModels: ['planar', 'local-cartesian'],
    outputBound: 'capacity-bounded',
    operators: ['GPUKeyframeSelection']
  },
  {
    id: 'place-recognition',
    title: 'Visual place recognition',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary:
      'Pools dense patch descriptors and retrieves past keyframe candidates by cosine similarity.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPlaceRecognition', 'GPULoopPoseCorrespondences', 'GPULoopPoseEdge']
  },
  {
    id: 'image-feature-match-lightglue',
    title: 'LightGlue image feature matching',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Finds sparse correspondences between two images using ALIKED-n16 features and adaptive LightGlue.',
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'pairs', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUImageFeatureMatchLightGlue']
  },
  {
    id: 'image-geometry-estimate',
    title: 'Monocular metric image geometry',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Estimates metric depth, 3D points, normals and camera field of view from one RGB image.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'points', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageGeometryEstimate']
  },
  {
    id: 'point-attribute-sample',
    title: 'Pixel point attribute sampling',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Samples axial depth, camera-frame positions, normals and optional range and pair distances.',
    inputs: ['surface', 'points', 'attributes', 'pairs'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUPointAttributeSample']
  },
  {
    id: 'depth-unprojection',
    title: 'Depth unprojection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Lifts depth pixels to local or world points with source-pixel lineage and optional attributes.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUDepthUnprojection']
  },
  {
    id: 'perception-metrics',
    title: 'Perception metrics',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Scores aligned depth, normals, points, masks and oriented boxes against reference observations.',
    inputs: ['surface', 'points', 'regions', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUPerceptionMetrics']
  },
  {
    id: 'perception-box-record-adapter',
    title: 'Perception box record adaptation',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary: 'Converts fitted v1 boxes to +Z-up AP3D rows in a caller-declared metric frame.',
    inputs: ['attributes', 'parameters'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUPerceptionBoxRecordAdapter']
  },
  {
    id: 'perception-label-mask-stack',
    title: 'Perception label and mask conversion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Expands labels into binary mask planes and builds exclusive label clips from masks.',
    inputs: ['surface', 'regions'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUPerceptionLabelMaskStack', 'GPUPerceptionMaskLabelStack']
  },
  {
    id: 'image-height-surface',
    title: 'Image height above ground',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Converts a nadir height head or posed oblique depth into a height-above-ground raster. Relative depth can use supplied pairs or discover visible ground controls and publish accepted pairs per terrain tile.',
    inputs: ['surface', 'pairs', 'parameters'],
    outputs: ['surface', 'pairs', 'summary', 'parameters'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageHeightSurface', 'getGPUImageHeightSurfaceControlParameterValues']
  },
  {
    id: 'raster-spatial-super-resolution',
    title: 'Raster spatial super-resolution',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Refines an affine scalar raster by a fixed factor of three and marks usable inserted cells as synthesized.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterSpatialSuperResolution']
  },
  {
    id: 'image-dense-features',
    title: 'Dense image features',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Encodes an RGB image into dense patch embeddings and optional pixel embeddings.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageDenseFeatures']
  },
  {
    id: 'image-object-detection',
    title: 'Image object detection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Detects objects in one RGB raster tile and publishes scored planar boxes.',
    inputs: ['surface', 'parameters'],
    outputs: ['regions', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUImageObjectDetection']
  },
  {
    id: 'text-pointing',
    title: 'Text and exemplar pointing',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Publishes one pixel point per retained detector instance using text matches, exemplar matches or selected phrases.',
    inputs: ['regions', 'attributes', 'surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTextPointing']
  },
  {
    id: 'smolvlm',
    title: 'SmolVLM image and text generation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Runs native SmolVLM image and text generation and advances a resident continuation one token at a time.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'none'],
    outputBound: 'capacity-bounded',
    operators: ['GPUSmolVLM', 'GPUSmolVLMDecodeStep']
  },
  {
    id: 'florence2',
    title: 'Florence-2 image and text grounding',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Encodes prepared images and task prompts or runs one Florence-2 decoder step.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'none'],
    outputBound: 'fixed-sized',
    operators: ['GPUFlorence2']
  },
  {
    id: 'dfine-object-detection-head',
    title: 'D-FINE object detection head',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Refines caller-supplied D-FINE decoder outputs into ranked planar detection boxes.',
    inputs: ['attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUDFineObjectDetectionHead']
  },
  {
    id: 'raster-model-tensor-input',
    title: 'Raster model tensor preparation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Prepares a georeferenced tensor and validity mask from named raster bands.',
    inputs: ['surface', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUModelTensorInput']
  },
  {
    id: 'video-frame-tensor',
    title: 'Video frame tensor preparation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Converts a sampled video frame to a model-ready tensor and optionally publishes frame identity.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUVideoFrameTensor', 'GPUSmolVLMFrameTiles']
  },
  {
    id: 'camera-rig-frames',
    title: 'Synchronized camera rig frames',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Selects timestamp-aligned camera frames and publishes a batched model tensor.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUCameraRigFrames']
  },
  {
    id: 'raster-model-tensor-output',
    title: 'Model prediction raster restoration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Crops and resamples dense predictions onto the original source raster grid.',
    inputs: ['attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUModelTensorOutput']
  },
  {
    id: 'model-mask-decoder',
    title: 'Georeferenced model mask decoding',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Restores dense logits to the source grid and decodes ranked classes and thresholded labels.',
    inputs: ['attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPUModelMaskDecoder']
  },
  {
    id: 'raster-tiled-inference',
    title: 'Tiled raster inference',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Runs dense models on overlapping raster tiles and stitches window-sized mosaics.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUTiledInference']
  },
  {
    id: 'raster-cloud-mask',
    title: 'Raster cloud and shadow masking',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Classifies aligned optical rasters into clear, thick cloud, thin cloud and cloud shadow.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterCloudMask']
  },
  {
    id: 'image-skyline',
    title: 'Image skyline detection',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Extracts a sky-to-foreground boundary and sky mask from an RGBA8 photograph.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageSkyline']
  },
  {
    id: 'image-sky-segmentation',
    title: 'Image sky segmentation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Estimates sky probability and the first descending skyline crossing in each image column.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageSkySegmentation']
  },
  {
    id: 'raster-guided-filter',
    title: 'Raster guided filtering',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary: 'Smooths a raster using local regression on a co-registered grayscale or RGB guide.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterGuidedFilter']
  },
  {
    id: 'image-haze-fit',
    title: 'Depth-guided image dehazing',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Fits RGB airlight and extinction from aligned color and range bands and recovers one RGB row per pixel.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUImageHazeFit']
  },
  {
    id: 'raster-flow-visualization',
    title: 'Raster flow visualization',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Particle advection, flow diagnostics, line integral convolution and evenly spaced streamlines through vector fields.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['surface', 'points', 'lines', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar', 'mixed'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUParticleAdvection',
      'GPULagrangianFlowMap',
      'GPULagrangianVortexBoundaries',
      'GPUResidenceTime',
      'GPUParticleFootprint',
      'GPUFiniteTimeLyapunovExponent',
      'GPUVariationalHyperbolicLCS',
      'GPUScalarFieldRidges',
      'GPUVectorFieldTopology',
      'GPULineIntegralConvolution',
      'GPUStreamlines'
    ]
  },
  {
    id: 'raster-flow-pathlines',
    title: 'Raster flow pathlines',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Traces trajectories through time-sliced raster velocities and transports 3D ribbon frames along supplied trajectories.',
    inputs: ['surface', 'points', 'trajectories', 'parameters'],
    outputs: ['trajectories', 'lines', 'attributes'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUFlowPathlines', 'GPUFlowRibbonFrames']
  },
  {
    id: 'differentiable-field-sampling',
    title: 'Differentiable flow-field sampling',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary: 'Samples a planar velocity raster at positions and returns its bilinear Jacobians.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUDifferentiableFieldSampling'],
    relatedCapabilities: ['raster-flow-visualization', 'flow-parameter-inverse']
  },
  {
    id: 'flow-parameter-inverse',
    title: 'Advection lag from observed velocities',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary: 'Fits a bounded scalar advection lag to velocities sampled from a planar field.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUFlowParameterInverse'],
    relatedCapabilities: ['differentiable-field-sampling', 'accessibility-inverse']
  },
  {
    id: 'finite-size-lyapunov-exponent',
    title: 'Finite-size Lyapunov exponent',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Measures the forward separation rate at a prescribed distance ratio for each planar seed.',
    inputs: ['surface', 'points', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUFiniteSizeLyapunovExponent']
  },
  {
    id: 'raster-tensor-field-eigen',
    title: 'Tensor field eigendecomposition',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Decomposes packed symmetric tensors or 2D raster structure tensors into one spectrum, basis, and anisotropy record per input row or cell.',
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none', 'grid'],
    outputBound: 'source-sized',
    operators: ['GPUTensorFieldEigen']
  },
  {
    id: 'raster-window-ingestion',
    title: 'Decoded raster window ingestion',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'bridge',
    summary:
      'Publishes ordered bands and validity from a decoded raster window on its clipped source grid.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterWindow']
  },
  {
    id: 'raster-resampling',
    title: 'Raster resampling and registration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Reprojection with cubic and Lanczos-3, tiled reprojection with optional automatic source windows, conservative remapping, phase-correlation registration, dense displacement and min/max pyramids.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterReprojection',
      'GPURasterGCPWarp',
      'GPURasterTileReprojection',
      'GPURasterConservativeRemapping',
      'GPURasterCurvilinearConservativeRemapping',
      'GPURasterRegistration',
      'GPURasterDenseDisplacement',
      'GPURasterSimilarityRegistration',
      'GPURasterSpectralFilter',
      'GPURasterExtremaPyramid'
    ]
  },
  {
    id: 'raster-interferometric-coherence',
    title: 'Local interferometric coherence',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Measures local complex coherence between co-registered rasters, with paired support and optional wrapped phase.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterInterferometricCoherence']
  },
  {
    id: 'rpc00b-forward-model',
    title: 'RPC00B ground-to-image evaluation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Evaluates a caller-decoded RPC00B camera on normalized ellipsoidal ground points to obtain tile-relative image coordinates and numeric validity.',
    inputs: ['points', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['ellipsoidal'],
    outputBound: 'source-sized',
    operators: ['GPURPC00BForward']
  },
  {
    id: 'raster-orthorectification',
    title: 'DEM-backed raster orthorectification',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Uses DEM heights and an RPC00B camera to resample a sensor band onto a geographic grid.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['ellipsoidal', 'grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPURasterOrthorectification'],
    relatedCapabilities: ['raster-resampling']
  },
  {
    id: 'rpc-point-transforms',
    title: 'Fixed-height RPC00B point transforms',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Projects geographic points to image pixels and inverts pixels at caller-supplied ellipsoidal heights.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['ellipsoidal', 'grid'],
    outputBound: 'source-sized',
    operators: [
      'RPC00BTransform',
      'CPURPCGeographicToPixelOperation',
      'CPURPCPixelToGeographicOperation'
    ]
  },
  {
    id: 'raster-stack-alignment',
    title: 'Band-kind-aware raster alignment',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Aligns continuous, categorical and extensive raster bands on one declared grid with window padding and polygon-zone clipping.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['addRasterStackAlignmentRecipe']
  },
  {
    id: 'raster-mosaicking',
    title: 'Aligned raster mosaicking',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Composites aligned continuous raster scenes with validity masks, a seam map, feathering and optional radiometric fits.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterMosaic']
  },
  {
    id: 'raster-topographic-correction',
    title: 'Topographic illumination correction',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Corrects aligned reflectance for direct solar illumination using cosine or supplied-C correction.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterTopographicCorrection']
  },
  {
    id: 'raster-export-tiles',
    title: 'Raster and overview tile export',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'orchestrate',
    summary:
      'Streams budgeted CPU snapshots of a resident raster band and its GPU-built dyadic overviews.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPURasterExportTiles'],
    relatedCapabilities: ['raster-resampling', 'raster-mosaicking']
  },
  {
    id: 'raster-sampling',
    title: 'Raster sampling',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary: 'Samples rasters at points and along polylines.',
    inputs: ['surface', 'points', 'lines'],
    outputs: ['attributes'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'source-sized',
    operators: ['GPURasterSampling', 'GPURasterProfile']
  },
  {
    id: 'raster-hydroclimate',
    title: 'Hydroclimate and crop water balance',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Estimate radiation, evapotranspiration and vegetation stress from weather and satellite observations, and track snow, soil water and irrigation demand.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: Object.entries(HYDROCLIMATE_OPERATORS).map(([exportName]) => exportName)
  },
  {
    id: 'raster-river-hydraulics',
    title: 'Open-channel hydraulics and sediment transport',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Estimate flow regime and bed shear, test grain mobility and model sediment transport in channels.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: Object.entries(RIVER_HYDRAULICS_OPERATORS).map(([exportName]) => exportName)
  },
  {
    id: 'raster-water-optics',
    title: 'Optical water quality and bathymetry',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Correct glint and water-column effects, map shallow depth and estimate turbidity, chlorophyll and light penetration.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: Object.entries(WATER_OPTICS_OPERATORS).map(([exportName]) => exportName)
  },
  {
    id: 'raster-landscape-windows',
    title: 'Local landscape patterns and map comparison',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Measure forest fragmentation, gap structure, land-cover diversity and disagreement between two maps in bounded moving windows.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: Object.entries(LANDSCAPE_WINDOW_OPERATORS).map(([exportName]) => exportName)
  },
  {
    id: 'raster-radar-deformation',
    title: 'Radar interferometry and surface displacement',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Check InSAR phase closure, estimate measurement uncertainty and resolve east and vertical ground motion from two viewing directions.',
    inputs: ['surface'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: Object.entries(RADAR_DEFORMATION_OPERATORS).map(([exportName]) => exportName)
  },
  {
    id: 'raster-time-series',
    title: 'Raster time series',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Change detection, temporal composites and smoothing, and seasonal break detection over stacks of raster time slices.',
    inputs: ['surface', 'time-series'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPUChangeDetection',
      'GPURasterTemporal',
      'GPURasterSeasonalBreak',
      'GPURasterStreamingAccumulator',
      'GPURasterRollingMean',
      'GPURasterWhittakerSmoother',
      'GPURasterHANTS',
      'GPURasterTemporalResample',
      'GPURasterMedoidComposite',
      'GPURasterGeometricMedianComposite',
      'GPURasterBestAvailablePixel',
      'GPURasterPhenologyMetrics',
      'GPURasterStandardizedIndexCalibration',
      'GPURasterStandardizedIndex',
      'GPURasterClimateRunAccumulator',
      'GPURasterClimateAnomaly',
      'GPURasterHarmonicRegression',
      'GPURasterCOLDMonitor',
      'GPURasterBFASTMonitor',
      'GPURasterBFASTBreakpoints',
      'GPURasterSnapshotCovariance',
      'GPURasterEOFProjection',
      'GPURasterLaggedCorrelation'
    ]
  },
  {
    id: 'raster-embeddings',
    title: 'Embedding rasters',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Decodes int8 embedding rasters and computes similarity, change, annual trajectories, clustering, classification, principal components, anomaly distances, zone means and unit-vector overviews.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: [
      'GPURasterEmbeddingDequantize',
      'GPURasterEmbeddingQuantize',
      'GPURasterEmbeddingSimilarity',
      'GPURasterEmbeddingNearestPixels',
      'GPURasterEmbeddingChange',
      'GPURasterEmbeddingChangeClassifier',
      'GPURasterEmbeddingTrajectory',
      'GPURasterEmbeddingKMeans',
      'GPURasterEmbeddingKNearestClassifier',
      'GPURasterEmbeddingLinearProbe',
      'GPURasterEmbeddingCovariance',
      'GPURasterEmbeddingAnomaly',
      'GPURasterEmbeddingProjection',
      'GPURasterEmbeddingZoneMean',
      'GPURasterEmbeddingPyramidLevel'
    ]
  },
  {
    id: 'raster-few-shot-classification',
    title: 'Few-shot raster classification',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Updates labels on an embedding raster, classifies its pixels and suggests unlabelled pixels for follow-up.',
    inputs: ['surface', 'points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPUEmbeddingFewShotClassifier']
  },
  {
    id: 'raster-embedding-head',
    title: 'Raster embedding heads',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Predicts per-pixel classes or continuous bands from raster embeddings and optionally fits the head on labelled cells.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterEmbeddingHead']
  },
  {
    id: 'raster-training-samples',
    title: 'Spatially blocked raster training samples',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Extracts reproducible labelled cells or block-contained patches with per-fold and per-class quotas.',
    inputs: ['surface', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: ['GPURasterTrainingSamples']
  },
  {
    id: 'raster-training-fold',
    title: 'Raster training-fold preparation',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Projects a block training mask onto sample rows and optionally computes feature-major forest bins.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPURasterTrainingFold']
  },
  {
    id: 'raster-tessera-encoder',
    title: 'TESSERA Nano inference',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Encodes annual Sentinel-2 and Sentinel-1 observations with caller-supplied TESSERA Nano weights.',
    inputs: ['time-series', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUTesseraNanoEncoder']
  },
  {
    id: 'raster-galileo-encoder',
    title: 'Galileo raster embeddings',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Encodes co-registered sensor histories into patch and optional pixel embeddings using Galileo Nano or Tiny weights.',
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterGalileoEncoder']
  },
  {
    id: 'raster-prithvi-encoder',
    title: 'Prithvi-EO-2.0 Tiny-TL inference',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Encodes co-registered HLS acquisitions as patch vectors with caller-supplied Prithvi weights.',
    inputs: ['surface', 'time-series', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterPrithviEncoder']
  },
  {
    id: 'raster-fourier-neural-operator',
    title: 'Fourier neural operator',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'infer',
    summary:
      'Runs a Fourier neural operator with supplied weights over a complete periodic raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'fixed-sized',
    operators: ['GPUFourierNeuralOperator']
  },
  {
    id: 'dataframe-classification',
    title: 'Column classification and scales',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'transform',
    summary:
      'Class breaks, quantiles, colour and scalar scales, bivariate classes and standardization of columns.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: [
      'GPUColumnQuantiles',
      'GPUClassBreaks',
      'GPUColorScale',
      'GPUBivariateClassification',
      'GPUScalarScale',
      'GPUVariableStandardization'
    ]
  },
  {
    id: 'dataframe-embedding-mixture',
    title: 'Diagonal Gaussian mixtures for embeddings',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Fits a supplied diagonal Gaussian mixture to embedding rows and reports component membership.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUEmbeddingMixture']
  },
  {
    id: 'dataframe-aggregation',
    title: 'Column aggregation and joins',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'aggregate',
    summary:
      'Per-group statistics, ensemble summaries, column profiles, composite scores, inequality indices and key joins.',
    inputs: ['attributes', 'surface', 'parameters'],
    outputs: ['attributes', 'surface', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUGroupStatistics',
      'GPUKeyLookup',
      'GPUAsOfJoin',
      'GPUIntervalOverlapJoin',
      'GPUColumnProfile',
      'GPUCompositeScore',
      'GPUColumnCorrelation',
      'GPUColumnPCA',
      'GPUInequality',
      'GPUEnsembleFold'
    ]
  },
  {
    id: 'dataframe-disclosure-control',
    title: 'Minimum-count aggregate suppression',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'transform',
    summary:
      'Gates grouped values by a minimum distinct-person count and preserves the publication state per row.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUMinimumCountSuppression']
  },
  {
    id: 'dataframe-partition-windows',
    title: 'Ordered partition windows',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'transform',
    summary:
      'Adds rank, lag, lead and inclusive running totals to unsorted rows, grouped by partition and returned in original order.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUPartitionWindows']
  },
  {
    id: 'dataframe-spatial-regression',
    title: 'Spatial regression prediction and lagged designs',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Predicts local responses at new locations and times and fits models with spatially lagged predictors.',
    inputs: ['points', 'attributes', 'time-series', 'parameters', 'spatial-weights'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar', 'spherical', 'none'],
    outputBound: 'mixed',
    operators: ['GPULocalRegressionPrediction', 'GPUSpatialLaggedRegression']
  },
  {
    id: 'global-poisson-regression',
    title: 'Global Poisson regression',
    status: 'available',
    domain: 'spatial-models',
    stage: 'infer',
    summary:
      'Fits a log-link Poisson count model with fixed log exposure and reports fitted means and fit status.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUGlobalPoissonGLM']
  },
  {
    id: 'spatial-durbin-impacts',
    title: 'Spatial Durbin impacts',
    status: 'available',
    domain: 'spatial-models',
    stage: 'infer',
    summary:
      'Estimates average own-observation, spillover and total marginal effects from spatial Durbin fit coefficients and weights moments.',
    inputs: ['summary'],
    outputs: ['summary'],
    coordinateModels: ['topological'],
    outputBound: 'fixed-sized',
    operators: ['GPUSpatialDurbinImpacts'],
    relatedCapabilities: ['spatial-regression', 'dataframe-spatial-regression']
  },
  {
    id: 'progressive-aggregation',
    title: 'Progressive grouped aggregation',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'aggregate',
    summary:
      'Refines grouped totals, means and histograms with error bounds as uniformly permuted row batches arrive.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUProgressiveAggregation']
  },
  {
    id: 'progressive-density',
    title: 'Bounded progressive density',
    status: 'available',
    domain: 'density-and-interpolation',
    stage: 'aggregate',
    summary:
      'Refines cellwise bounds on rectangular count and integer-sum density as batches arrive.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUProgressiveDensity']
  },
  {
    id: 'tin-grid',
    title: 'Delaunay TIN gridding',
    status: 'available',
    domain: 'density-and-interpolation',
    stage: 'infer',
    summary:
      'Samples a resident planar Delaunay TIN at raster cell centers and returns a band with a hull validity mask.',
    inputs: ['points', 'surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUTINGrid']
  },
  {
    id: 'dataframe-pareto-ranking',
    title: 'Pareto ranking and weight sensitivity',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary: 'Ranks candidates into Pareto fronts and identifies winners across weight vectors.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUParetoRanking']
  },
  {
    id: 'dataframe-area-adjusted-accuracy',
    title: 'Stratified area-adjusted accuracy',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Estimates class areas and overall accuracy from unweighted stratum confusion counts and externally measured areas.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUAreaAdjustedAccuracy']
  },
  {
    id: 'landscape-resistance-solves',
    title: 'Effective resistance on conductance networks',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary:
      'Solves bounded grounded conductance networks for focal-pair resistance or single-pair voltages and currents.',
    inputs: ['network', 'attributes'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'mixed',
    operators: ['CPUPairwiseResistanceOperation', 'CPUResistanceConnectivityOperation']
  },
  {
    id: 'dataframe-segregation-change',
    title: 'Segregation change and permutation inference',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary: 'Attributes change in segregation indices to composition and spatial redistribution.',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary', 'attributes'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUSegregationChange']
  },
  {
    id: 'segregation-counterfactual-tables',
    title: 'Segregation counterfactual tables',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'construct',
    summary: 'Generates both two-group counterfactual tables on aligned population support.',
    inputs: ['attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSegregationCounterfactualTables']
  },
  {
    id: 'sparse-rank-markov',
    title: 'Sparse rank transitions',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'analyze',
    summary: 'Counts observed rank transitions in capacity-bounded compressed sparse rows.',
    inputs: ['time-series', 'attributes'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSparseRankMarkov'],
    relatedCapabilities: ['distribution-dynamics']
  },
  {
    id: 'dataframe-sensitivity-indices',
    title: 'Global model sensitivity',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary: 'Estimates Sobol indices and Morris elementary effects from sampled model responses.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSensitivityIndices']
  },
  {
    id: 'ensemble-reliability',
    title: 'Ensemble forecast reliability',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary: 'Checks calibration and dispersion of an ensemble against matched observations.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUEnsembleReliability']
  },
  {
    id: 'dataframe-spatial-interaction',
    title: 'Multivariable spatial interaction',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'analyze',
    summary:
      'Fits Poisson or fixed-dispersion negative binomial models to origin–destination counts.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSpatialInteractionGLM']
  },
  {
    id: 'dataframe-temporal',
    title: 'Temporal columns',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'transform',
    summary:
      'Calendar bucketing, period indices, relative Int64 time conversion, per-bucket temporal reduction, time-window filtering and cube layout changes.',
    inputs: ['attributes', 'time-series', 'parameters'],
    outputs: ['attributes', 'time-series', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: [
      'GPUCalendarBuckets',
      'GPUTemporalReduction',
      'GPUTimeWindowFilter',
      'GPUCubeLayoutTranspose',
      'GPUPeriodIndex',
      'GPUTimeWordsRelative',
      'GPUValueCube',
      'GPUCellPeriodKeys'
    ]
  },
  {
    id: 'dataframe-station-stack',
    title: 'Station time-series stacks',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'transform',
    summary:
      'Maps long station observations onto a declared period axis and projects aligned dense results back to source rows.',
    inputs: ['attributes', 'time-series', 'parameters'],
    outputs: ['attributes', 'time-series', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['addStationStackRecipe', 'GPUStationStackLagDifference', 'GPUStationStackToRows']
  },
  {
    id: 'dataframe-streaming-window',
    title: 'Streaming window statistics',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'aggregate',
    summary:
      'Maintains grouped Int32 or Float32 statistics as batches enter and expire from an Int64 time window.',
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUStreamingWindowAggregation']
  },
  {
    id: 'dataframe-geostatistics',
    title: 'Empirical variograms',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'infer',
    summary:
      'Empirical variograms, cross and space-time variograms, model fitting and spatial correlograms.',
    inputs: ['points', 'attributes'],
    outputs: ['summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: [
      'GPUVariogram',
      'GPUVariogramModelFit',
      'GPUCoregionalizationFit',
      'GPUCrossVariogram',
      'GPUSpaceTimeVariogram',
      'GPUSpatialCorrelogram'
    ]
  },
  {
    id: 'dataframe-spatial-panel-error',
    title: 'Spatial panel error models',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'infer',
    summary: 'Fits a random-effects spatial error model to a balanced panel.',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary', 'attributes'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSpatialPanelErrorRandomEffectsMaximumLikelihood']
  },
  {
    id: 'dataframe-dynamic-spatial-panel',
    title: 'Dynamic spatial panel models',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'infer',
    summary:
      'Fits a balanced spatial panel with temporal and spatial response lags by first-difference 2SLS with caller-supplied instruments.',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['summary'],
    coordinateModels: ['topological'],
    outputBound: 'fixed-sized',
    operators: ['GPUDynamicSpatialPanelRegression']
  },
  {
    id: 'spatial-causal-effects',
    title: 'Spatial causal effects',
    status: 'available',
    domain: 'spatial-models',
    stage: 'infer',
    summary: 'Estimates intervention effects from balanced regional panels at a common date.',
    inputs: ['time-series', 'attributes', 'spatial-weights', 'parameters'],
    outputs: ['time-series', 'attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUSpatialSyntheticControl', 'GPUSpatialInterferenceSensitivity']
  },
  {
    id: 'dataframe-point-patterns',
    title: 'Point pattern statistics',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'infer',
    summary:
      'Ripley K and L, simulation envelopes, distance functions, nearest-neighbor indices and marked point statistics.',
    inputs: ['points', 'attributes'],
    outputs: ['summary'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: [
      'GPURipley',
      'GPURipleyEnvelope',
      'GPURipleyDistanceFunctions',
      'GPUPointPatternIndices',
      'GPUMarkedPointStatistics',
      'GPUSpaceTimeKFunction',
      'GPUSpaceTimeDiggleTest'
    ]
  },
  {
    id: 'pointcloud-las-columns',
    title: 'LAS columns to point-cloud views',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'bridge',
    summary: 'Packs one decoded LAS batch into local Cartesian XYZ and row-aligned attributes.',
    inputs: ['points', 'attributes'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['planar', 'local-cartesian'],
    outputBound: 'source-sized',
    operators: ['LASPointCloud']
  },
  {
    id: 'pointcloud-neighborhoods',
    title: 'Point cloud neighborhoods and filters',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Exact 3D neighborhoods, covariance features and statistical outlier filtering with a resident or shared cutoff.',
    inputs: ['points'],
    outputs: ['attributes', 'spatial-weights'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUPointCloudNeighborhoods',
      'GPUPointCloudFeatures',
      'GPUPointCloudStatisticalFilter'
    ]
  },
  {
    id: 'copc-point-cloud-pages',
    title: 'COPC point-cloud paging',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'bridge',
    summary: 'Prepares bounded batches from caller-selected COPC nodes using a common XYZ origin.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['COPCPointCloudPages']
  },
  {
    id: 'copc-page-octree',
    title: 'COPC page octree',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'index',
    summary: 'Builds one immutable additive octree over an individual decoded COPC page.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUCOPCPageOctree']
  },
  {
    id: 'pointcloud-normal-orientation',
    title: 'Point cloud normal orientation',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Propagates normal signs along an angular forest of supplied neighbors or a bounded automatic 3D Euclidean forest.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar', 'local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUPointCloudNormalOrientation']
  },
  {
    id: 'pointcloud-plane-segmentation',
    title: 'Point cloud plane segmentation',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'analyze',
    summary:
      'Searches for one plane with bounded seeded triples, orthogonal distance scoring and optional row-normal agreement.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar', 'local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUPointCloudPlaneSegmentation']
  },
  {
    id: 'object-boxes-3d',
    title: 'Oriented 3D object boxes',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'construct',
    summary: 'Fits gravity-aligned oriented boxes to instance labels and a camera-frame point map.',
    inputs: ['surface', 'regions', 'points', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUObjectBoxes3D']
  },
  {
    id: 'object-box-transform',
    title: '3D object box transforms',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Transforms oriented box records to a common frame and optionally merges associated boxes.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUObjectBoxTransform']
  },
  {
    id: 'object-relations',
    title: '3D object relations',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Computes ordered pair relations, solid-box distances, ranked neighbors and center-ray visibility.',
    inputs: ['attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUObjectRelations']
  },
  {
    id: 'object-tracks-3d',
    title: '3D object trajectories',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'construct',
    summary:
      'Lifts aligned labels and tracked queries through clip geometry and estimates 3D positions and velocities.',
    inputs: ['surface', 'regions', 'points', 'trajectories', 'attributes'],
    outputs: ['trajectories', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUObjectTracks3D', 'GPUPointTrackPixelCentres']
  },
  {
    id: 'multi-camera-object-association',
    title: 'Multi-camera object association',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Associates detections from calibrated cameras and updates persistent cross-camera track IDs.',
    inputs: ['points', 'attributes', 'regions', 'surface', 'parameters'],
    outputs: ['pairs', 'points', 'trajectories', 'attributes', 'summary'],
    coordinateModels: ['grid', 'local-cartesian'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMultiCameraAssociation']
  },
  {
    id: 'pointcloud-ground',
    title: 'Point cloud ground and surfaces',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Ground classification, classified terrain and canopy rasters with named graph outputs, and height above ground.',
    inputs: ['points', 'surface'],
    outputs: ['attributes', 'surface'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: [
      'GPUPointCloudGround',
      'GPUPointCloudSMRF',
      'GPUPointCloudSurfaces',
      'GPUPointCloudCoverageValidity',
      'GPUPointCloudHeight'
    ]
  },
  {
    id: 'pointcloud-tree-crowns',
    title: 'Individual tree crowns from classified point clouds',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'orchestrate',
    summary:
      'Builds a cell canopy, finds local summits and floods crown labels for eligible raster cells and original returns.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['addPointCloudTreeCrownsRecipe']
  },
  {
    id: 'pointcloud-cloth-ground',
    title: 'Point cloud cloth ground filtering',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Estimates terrain with bounded inverted-cloth relaxation and classifies admitted source rows.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUPointCloudClothGround']
  },
  {
    id: 'pointcloud-rule-classification',
    title: 'Point cloud classification rules',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Applies caller thresholds to aligned ground, shape, height, return number and single-plane evidence.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUPointCloudRuleClassification']
  },
  {
    id: 'pointcloud-rule-classification-agreement',
    title: 'Point cloud rule classification agreement',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'orchestrate',
    summary:
      'Classifies returns and compares valid predictions with reference labels while preserving the original labels.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['addPointCloudRuleClassificationRecipe']
  },
  {
    id: 'pointcloud-ground-height',
    title: 'Point cloud height over scattered ground',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Computes signed height over scattered ground by nearest-site or Delaunay interpolation with optional geoid correction.',
    inputs: ['points', 'attributes', 'surface', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUPointCloudGroundHeight']
  },
  {
    id: 'pointcloud-coordinate-views',
    title: 'Point cloud coordinate views',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Splits packed point-cloud XYZ into packed XY, local elevations, validity and source rows.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUPointCloudCoordinateViews']
  },
  {
    id: 'pointcloud-rasterize',
    title: 'Point cloud rasterization',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'aggregate',
    summary:
      'Aggregates a selected point dimension into raster statistics using circular support or half-open pixel bins.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUPointCloudRasterize']
  },
  {
    id: 'pointcloud-plot-metrics',
    title: 'Point cloud plot and cell metrics',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'aggregate',
    summary:
      'Summarizes height percentiles, cover, density and LAS return ratios over known cell or polygon memberships.',
    inputs: ['attributes', 'regions', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUPointCloudPlotMetrics']
  },
  {
    id: 'pointcloud-section',
    title: 'Point cloud sections',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Projects points inside an inclusive horizontal slab onto a polyline and preserves source rows, chainage, signed offset and elevation.',
    inputs: ['points', 'lines', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPointCloudSection']
  },
  {
    id: 'absolute-pose-consensus',
    title: 'Absolute pose consensus',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Fits a world-to-camera pose or rigid source-to-target transform from paired observations with outliers.',
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUAbsolutePoseConsensus']
  },
  {
    id: 'pointcloud-registration',
    title: 'Point cloud registration and change',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Iterative closest point alignment and cylindrical change detection between point clouds.',
    inputs: ['points'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUPointCloudICP', 'GPUPointCloudChange', 'GPUPointCloudNormalScale']
  },
  {
    id: 'pointcloud-voxel-centroids',
    title: 'Point cloud voxel centroids',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'aggregate',
    summary:
      'Computes arithmetic XYZ centroids, populations and minimum source rows on a dense voxel grid.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'voxel-grid'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUPointCloudVoxelCentroids']
  },
  {
    id: 'pointcloud-merge',
    title: 'Point cloud voxel merging',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'aggregate',
    summary: 'Merges per-voxel sufficient statistics of disjoint point-cloud parts.',
    inputs: ['points', 'attributes'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPointCloudVoxelMerge']
  },
  {
    id: 'pointcloud-lidar-noise',
    title: 'LiDAR sensor noise and returns',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Models range noise, dropout and a sampled beam footprint to produce compact returns from clean LiDAR sub-rays.',
    inputs: ['ray-batch', 'attributes', 'parameters'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPULidarNoiseModel']
  },
  {
    id: 'splat-frame',
    title: 'Splat frame preparation',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'index',
    summary: 'Projects a scene into reusable per-camera records and tile lists.',
    inputs: ['splat-scene', 'parameters'],
    outputs: ['splat-frame'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'capacity-bounded',
    operators: ['GPUSplatFrame']
  },
  {
    id: 'splat-view-color',
    title: 'View-dependent splat color',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Evaluates spherical-harmonic color in the camera-to-center direction of each Gaussian.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatViewColor']
  },
  {
    id: 'splat-relight',
    title: 'Gaussian splat relighting',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary: 'Relights Gaussian colors using material reflectance or an assumed capture light.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatRelight']
  },
  {
    id: 'splat-image-products',
    title: 'Splat image products',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Measures per-pixel coverage, depth, normals, dispersion and attributes, and scores individual splat contributions.',
    inputs: ['splat-frame', 'parameters', 'splat-scene', 'surface', 'attributes'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatCoverage',
      'GPUSplatDepth',
      'GPUSplatNormals',
      'GPUSplatDepthVariance',
      'GPUSplatAttributeRaster',
      'GPUSplatContribution'
    ]
  },
  {
    id: 'splat-feature-lifting',
    title: 'Splat feature lifting',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Lifts calibrated pixel features or foreground votes onto individual Gaussians using their rendering contribution.',
    inputs: ['splat-frame', 'surface', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatFeatureLifting']
  },
  {
    id: 'splat-codebook-retrieval',
    title: 'Semantic splat codebook retrieval',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Encodes Gaussian features into bounded codebook indices and scores a query against the decoded codewords in scene order.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatCodebookEncode', 'GPUSplatCodebookQuery']
  },
  {
    id: 'splat-semantic-components',
    title: 'Splat semantic components',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Groups Gaussian rows over supplied page-local neighbors and cross-page pairs by equal lifted labels or an inclusive score cutoff.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['regions', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatSemanticComponents']
  },
  {
    id: 'splat-training',
    title: 'Gaussian splat training',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Projects 3D Gaussians, fits a projected image with an Adam update and pulls screen-space derivatives back to the scene and camera.',
    inputs: ['splat-scene', 'attributes', 'surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid', 'planar', 'local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatTrainingStep',
      'GPUSplatTrainingProjection',
      'GPUSplatTrainingProjectionAdjoint'
    ]
  },
  {
    id: 'splat-geometry-extraction',
    title: 'Splat geometry extraction',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary:
      'Extracts point clouds, plane sections, voxel fields and meshes. Calibrates camera depth against terrain and lifts foreground into splats.',
    inputs: ['surface', 'parameters', 'splat-scene', 'voxel-grid', 'splat-frame', 'attributes'],
    outputs: ['points', 'attributes', 'voxel-grid', 'triangle-mesh', 'surface', 'splat-scene'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatDepthToPointCloud',
      'GPUDepthTerrainAnchor',
      'GPUSplatToPointCloud',
      'GPUSplatToVoxelGrid',
      'GPUSplatTSDFFusion',
      'GPUSplatToMesh',
      'GPUSplatCrossSection'
    ]
  },
  {
    id: 'splat-mesh-conversion',
    title: 'Triangle mesh welding and expansion',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary:
      'Indexes live triangle soup by quantized position and expands indexed faces into consecutive corners.',
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['triangle-mesh'],
    coordinateModels: ['mixed'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMeshWeld', 'GPUMeshExpansion']
  },
  {
    id: 'splat-measurement',
    title: 'Splat surface measurement',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Measures sampled splat isosurface area, geometric separation and signed distance from packed or caller-prepared paged scenes on a shared voxel grid.',
    inputs: ['splat-scene', 'voxel-grid', 'points', 'lines', 'parameters'],
    outputs: ['summary', 'attributes', 'voxel-grid'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatMeasurement']
  },
  {
    id: 'splat-geospatial-products',
    title: 'Splat geospatial products',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Produces orthomosaics and surface elevations, profiles paths, tests visibility and measures change between captures.',
    inputs: ['splat-frame', 'attributes', 'parameters', 'splat-scene', 'points', 'surface'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatOrthomosaic',
      'GPUSplatToDSM',
      'GPUSplatViewshed',
      'GPUSplatChangeDetection',
      'GPUSplatElevationProfile'
    ]
  },
  {
    id: 'splat-scene-preparation',
    title: 'Splat scene preparation',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary: 'Georeferences, selects or simplifies Gaussian splat rows for further analysis.',
    inputs: ['splat-scene', 'parameters', 'voxel-grid', 'regions'],
    outputs: ['splat-scene', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUSplatTransform', 'GPUSplatSelection', 'GPUSplatVoxelMerge', 'GPUSplatSimplify']
  },
  {
    id: 'splat-triplet-conversion',
    title: 'Gaussian triplet conversion',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary: 'Encodes flat splats as oriented point triplets and rebuilds their in-plane moments.',
    inputs: ['splat-scene', 'points', 'attributes'],
    outputs: ['points', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUSplatToTriplet', 'GPUSplatFromTriplet']
  },
  {
    id: 'splat-transport-morph',
    title: 'Gaussian splat transport morphing',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Interpolates Gaussian splat scenes using balanced entropic transport within compatible groups.',
    inputs: ['splat-scene', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUSplatTransportMorph', 'GPUSplatBlockedTransportMorph']
  },
  {
    id: 'splat-sh-rotation',
    title: 'Splat spherical-harmonic rotation',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary: 'Rotates each Gaussian’s spherical-harmonic coefficients into a new scene frame.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatSHRotation']
  },
  {
    id: 'splat-gaussian-analysis',
    title: 'Splat Gaussian analysis',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Measures Gaussian shape and neighborhood support, flags outliers and groups connected splats.',
    inputs: ['splat-scene', 'parameters', 'attributes'],
    outputs: ['attributes', 'regions'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: [
      'GPUSplatShapeStatistics',
      'GPUSplatPrincipalAxes',
      'GPUSplatOverlap',
      'GPUSplatDensity',
      'GPUSplatOutlierDetection',
      'GPUSplatClustering'
    ]
  },
  {
    id: 'splat-collision-query',
    title: 'Splat collision queries',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Tests ellipsoid poses against Gaussian confidence ellipsoids and reports contacts in pose order.',
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatCollisionQuery']
  },
  {
    id: 'splat-walkable-surface',
    title: 'Splat walkable surfaces',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Slices Gaussian confidence ellipsoids into layered occupancy and derives connected walkable floors, raster slowness and optional capsule contacts.',
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['voxel-grid', 'surface', 'regions', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['GPUSplatWalkableSurface']
  },
  {
    id: 'splat-clearance-corridor',
    title: 'Splat clearance corridors',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Certifies a connected prefix of enclosing spheres along a supplied path and reports where clearance could not be certified.',
    inputs: ['splat-scene', 'points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUSplatClearanceCorridor']
  },
  {
    id: 'splat-ray-queries',
    title: 'Splat ray queries',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'analyze',
    summary:
      'Indexes splat support and uses ray segments to estimate hits, scanner returns, sky visibility and sun exposure.',
    inputs: [
      'splat-scene',
      'voxel-grid',
      'parameters',
      'splat-ray-grid',
      'ray-batch',
      'points',
      'attributes'
    ],
    outputs: ['splat-ray-grid', 'points', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatRayGrid',
      'GPUSplatRaycast',
      'GPUSplatDepthCamera',
      'GPUSplatSimulateLiDAR',
      'GPUSplatSkyViewFactor',
      'GPUSplatSolarExposure'
    ]
  },
  {
    id: 'splat-volume-fit',
    title: 'Volume fitting with Gaussian splats',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'construct',
    summary: 'Fits a fixed budget of axis-aligned Gaussian splats to a scalar voxel field.',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['splat-scene', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUVolumeSplatFit', 'GPUVolumeSplatFitSequence']
  },
  {
    id: 'geospatial-transformation',
    title: 'Geospatial transformation',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Static and epoch-aware datum grid shifts and inscribed circle buffers around points.',
    inputs: ['points', 'parameters'],
    outputs: ['points', 'polygons'],
    coordinateModels: ['ellipsoidal', 'planar', 'spherical'],
    outputBound: 'source-sized',
    operators: ['GPUDatumGridTransform', 'GPUPointBuffer']
  },
  {
    id: 'a5-cells',
    title: 'A5 cell indexing and aggregation',
    status: 'available',
    domain: 'discrete-global-grids',
    stage: 'aggregate',
    summary:
      'Indexes WGS84 points into A5 0.8 cells with a CPU reference and a GPU lookup that reports unresolved rows, and aggregates native keys on the GPU.',
    inputs: ['points', 'cells', 'attributes', 'parameters'],
    outputs: ['cells', 'attributes'],
    coordinateModels: ['ellipsoidal', 'topological'],
    outputBound: 'mixed',
    operators: ['CPUA5PointToCellOperation', 'GPUA5PointToCell', 'GPUA5CellAggregation']
  },
  {
    id: 'cell-weights',
    title: 'Cell weights and network adjacency',
    status: 'available',
    domain: 'discrete-global-grids',
    stage: 'relate',
    summary: 'Builds shared spatial weights and unit-hop network adjacency from supplied H3 cells.',
    inputs: ['cells', 'parameters'],
    outputs: ['spatial-weights', 'network'],
    coordinateModels: ['topological'],
    outputBound: 'capacity-bounded',
    operators: ['GPUCellWeights'],
    relatedCapabilities: ['spatial-neighborhoods', 'network-routing']
  },
  {
    id: 'adaptive-s2-predicates',
    title: 'Adaptive spherical predicates',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Certifies geometric orientation and proper minor-arc crossing, marking uncertain float32 rows for CPU recheck.',
    inputs: ['points', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['spherical'],
    outputBound: 'source-sized',
    operators: ['GPUAdaptiveS2PredicateFilter']
  },
  {
    id: 's2-covering-minimization',
    title: 'Budgeted S2 covering minimization',
    status: 'available',
    domain: 'discrete-global-grids',
    stage: 'transform',
    summary: 'Normalizes and coarsens a complete S2 cell union within a caller-set cell budget.',
    inputs: ['cells', 'summary', 'parameters'],
    outputs: ['cells', 'summary'],
    coordinateModels: ['spherical', 'grid'],
    outputBound: 'capacity-bounded',
    operators: ['computeS2CoveringMinimizationOnCPU', 'GPUS2CoveringMinimization']
  },
  {
    id: 'geoparquet-ingestion',
    title: 'GeoParquet ingestion',
    status: 'available',
    domain: 'geometry',
    stage: 'bridge',
    summary:
      'Decodes a framed GeoParquet row group into packed XY geometry and row-aligned scalar attributes. Native X and Y may use independent page boundaries.',
    inputs: ['attributes'],
    outputs: ['points', 'lines', 'polygons', 'attributes'],
    coordinateModels: ['mixed'],
    outputBound: 'capacity-bounded',
    operators: ['GPUGeoParquetTable']
  },
  {
    id: 'tile-feature-merge',
    title: 'Vector tile footprint reconciliation',
    status: 'available',
    domain: 'geometry',
    stage: 'bridge',
    summary:
      'Removes tile buffers and dissolves decoded footprint fragments by stable identity in a common planar frame.',
    inputs: ['polygons', 'attributes'],
    outputs: ['polygons', 'lines', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUTileFeatureMerge']
  },
  {
    id: 'partitioned-parquet-ingestion',
    title: 'Partitioned Parquet ingestion',
    status: 'available',
    domain: 'dataframe-analysis',
    stage: 'bridge',
    summary:
      'Uploads ordered Parquet dataset batches as resident numeric, validity and source-row chunks.',
    inputs: ['attributes'],
    outputs: ['attributes'],
    coordinateModels: ['none'],
    outputBound: 'capacity-bounded',
    operators: ['PartitionedTableScan']
  },
  {
    id: 'indexed-mesh-io',
    title: 'Indexed mesh I/O',
    status: 'available',
    domain: 'geometry',
    stage: 'bridge',
    summary:
      'Uploads reusable triangle primitives from Mesh Arrow and writes live indexed geometry as OBJ.',
    inputs: ['triangle-mesh', 'attributes', 'parameters'],
    outputs: ['triangle-mesh', 'attributes'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: ['MeshArrowIngress', 'exportGPUIndexedMeshToOBJ']
  },
  {
    id: 'geoarrow-geometry-ports',
    title: 'GeoArrow geometry ports',
    status: 'available',
    domain: 'geometry',
    stage: 'bridge',
    summary:
      'Maps GeoArrow XY columns to packed geometry ports and materializes live geometry back to Arrow.',
    inputs: ['points', 'lines', 'polygons', 'attributes', 'summary'],
    outputs: ['points', 'lines', 'polygons', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: [
      'prepareGeoArrowGeometryPort',
      'uploadGeoArrowGeometryPort',
      'materializeGeoArrowGeometryPort',
      'materializeGPUGeoArrowGeometryPort'
    ]
  },
  {
    id: 'capacity-constrained-allocation',
    title: 'Capacity-constrained spatial allocation',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary:
      'Assigns planar weighted demand to fixed facilities with a power diagram that targets site capacities.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUCapacityConstrainedAllocation']
  },
  {
    id: 'redcap-ssd-regionalization',
    title: 'REDCAP with minimum-SSD cuts',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary: 'Partitions a contiguity-constrained linkage forest at an exact region count.',
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['regions', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['GPURedcapSSDRegions']
  },
  {
    id: 'redcap-ssd-forest-cut',
    title: 'REDCAP minimum-SSD cut of a supplied forest',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary:
      'Scores zero, one or two removed edges of a supplied preorder spanning forest under a float32 SSD rule and an explicit pair budget for two cuts.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['regions', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'source-sized',
    operators: ['GPURedcapSSDForestCut']
  },
  {
    id: 'robust-facility-choice',
    title: 'Robust facility choice',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary:
      'Compares supplied facility plans over equally probable demand or cost scenarios, with optional bounded facility-set generation for demand scenarios.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPURobustFacilityChoice', 'GPUFacilityScenarioEvaluation']
  },
  {
    id: 'accessibility-inverse',
    title: 'Facility locations from accessibility',
    status: 'available',
    domain: 'spatial-models',
    stage: 'infer',
    summary: 'Fits continuous facility locations to sampled planar nearest-distance accessibility.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUAccessibilityInverse'],
    relatedCapabilities: ['accessibility-and-segregation', 'capacity-constrained-allocation']
  },
  {
    id: 'sparse-facility-location',
    title: 'Sparse facility location',
    status: 'available',
    domain: 'regional-analysis',
    stage: 'analyze',
    summary: 'Selects facility sites for weighted maximum coverage or cutoff p-median.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUSparseFacilityLocation']
  },
  {
    id: 'flow-cartogram',
    title: 'Flow cartogram',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Warps planar polygon coverage toward target areas with a shared raster flow.',
    inputs: ['polygons', 'attributes', 'surface', 'parameters'],
    outputs: ['polygons', 'surface', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUFlowCartogram']
  },
  {
    id: 'transport-morph',
    title: 'Optimal transport morphing',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Displaces weighted points or raster mass along a transport coupling and maps source rows to conditional target means.',
    inputs: ['points', 'surface', 'attributes', 'parameters'],
    outputs: ['points', 'surface', 'attributes', 'summary'],
    coordinateModels: ['planar', 'grid'],
    outputBound: 'mixed',
    operators: ['GPUTransportMorph']
  },
  {
    id: 'point-cloud-sinkhorn',
    title: 'Point-cloud Sinkhorn transport',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Fits a factorized balanced entropic coupling between two independently located planar point clouds.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUPointCloudSinkhorn']
  },
  {
    id: 'cartogram-quality-report',
    title: 'Cartogram quality report',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Measures planar cartogram error and detects transverse crossings in moved boundaries.',
    inputs: ['polygons', 'attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUCartogramQualityReport']
  },
  {
    id: 'linear-network-conflation',
    title: 'Linear network conflation',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Matches planar roads by corridor coverage, transfers a source attribute, and optionally publishes bounded junction- and direction-consistent source paths.',
    inputs: ['lines', 'network', 'attributes', 'parameters'],
    outputs: ['attributes', 'pairs', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPULinearNetworkConflation']
  },
  {
    id: 'shoreline-change',
    title: 'Shoreline transect change',
    status: 'available',
    domain: 'workflow',
    stage: 'orchestrate',
    summary:
      'Casts oriented baseline transects and estimates signed change from dated shoreline crossings.',
    inputs: ['lines', 'points', 'time-series', 'attributes', 'parameters'],
    outputs: ['lines', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['addShorelineChangeRecipe'],
    relatedCapabilities: ['workflow-recipes']
  },
  {
    id: 'feature-conflation',
    title: 'Polygon feature conflation',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary: 'Matches planar polygon features across datasets and classifies footprint changes.',
    inputs: ['polygons', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUFeatureConflation']
  },
  {
    id: 'footprint-regularization',
    title: 'Footprint regularization',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Squares individual near-orthogonal planar footprints within angle, displacement and area tolerances.',
    inputs: ['polygons', 'attributes', 'parameters'],
    outputs: ['polygons', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUFootprintRegularization']
  },
  {
    id: 'geometry-quantization',
    title: 'Geometry quantization',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Compresses and decodes planar features with per-level boundary error and optional shared-boundary simplification for bounded polygon coverage.',
    inputs: ['points', 'lines', 'polygons', 'attributes', 'parameters'],
    outputs: ['points', 'lines', 'polygons', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUGeometryQuantization']
  },
  {
    id: 'local-frame-recipe',
    title: 'Extent-based local frame',
    status: 'available',
    domain: 'geometry',
    stage: 'orchestrate',
    summary:
      'Selects a bounded azimuthal frame, runs a row-preserving planar contributor and maps its results back to degrees.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['spherical', 'ellipsoidal', 'local-cartesian'],
    outputBound: 'source-sized',
    operators: ['addLocalFrameRecipe'],
    relatedCapabilities: ['geodesic-operations', 'geometry-editing']
  },
  {
    id: 'object-lineage',
    title: 'Object lineage',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary: 'Tracks polygon identities and footprint changes across successive surveys.',
    inputs: ['pairs', 'attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'mixed',
    operators: ['GPUObjectLineage']
  },
  {
    id: 'label-conflict-graph',
    title: 'Label conflict graph',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary: 'Finds strictly overlapping planar label candidates owned by different features.',
    inputs: ['attributes', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary', 'network'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPULabelConflictGraph']
  },
  {
    id: 'point-label-placement',
    title: 'Point label placement',
    status: 'available',
    domain: 'geometry',
    stage: 'construct',
    summary: 'Places nonoverlapping label boxes around planar anchors in priority order.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUPointLabelPlacement']
  },
  {
    id: 'temporal-label-placement',
    title: 'Temporal label placement',
    status: 'available',
    domain: 'geometry',
    stage: 'construct',
    summary:
      'Places screen labels across frames with priority, visibility hysteresis and bounded admission changes.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUTemporalLabelPlacement']
  },
  {
    id: 'feature-displacement',
    title: 'Feature displacement',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Separates conflicting planar point symbols within a per-feature displacement cap.',
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUFeatureDisplacement']
  },
  {
    id: 'map-generalization',
    title: 'Map generalization',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Typifies, aggregates or collapses planar footprints at a target map scale.',
    inputs: ['polygons', 'parameters'],
    outputs: ['points', 'lines', 'polygons'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMapGeneralization']
  },
  {
    id: 'map-buffer-closing',
    title: 'Map buffer closing',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Closes narrow gaps and notches in planar footprints and records their source overlaps.',
    inputs: ['polygons', 'parameters'],
    outputs: ['polygons', 'pairs'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMapBufferClosing']
  },
  {
    id: 'polygon-overlay-with-membership',
    title: 'Polygon overlay with source membership',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Computes planar polygon overlay and pairs assembled polygons with source features that share interior area.',
    inputs: ['polygons'],
    outputs: ['polygons', 'pairs'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPolygonOverlayWithMembership']
  },
  {
    id: 'buffer-surface-with-membership',
    title: 'Buffer surface with source membership',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Buffers planar lines or polygons by signed distances and pairs output polygons with original features that intersect their interiors.',
    inputs: ['lines', 'polygons', 'parameters'],
    outputs: ['polygons', 'pairs'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUBufferSurfaceWithMembership']
  },
  {
    id: 'antimeridian-line-cut',
    title: 'Antimeridian line cutting',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Splits longitude/latitude lines at the antimeridian using straight edges in degrees.',
    inputs: ['lines'],
    outputs: ['lines', 'attributes'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUAntimeridianLineCut']
  },
  {
    id: 'prediction-reconciliation',
    title: 'Prediction reconciliation',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Compares predicted and reference footprints and summarizes omissions, commissions and geometric changes. Accepts an optional GPU-resident live prediction count for replay.',
    inputs: ['polygons', 'surface', 'parameters'],
    outputs: ['attributes', 'summary', 'polygons'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUPredictionReconciliation', 'addGPUPredictionReconciliationPolygonInput']
  },
  {
    id: 'object-agreement',
    title: 'Object agreement',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Scores supplied one-to-one matches for a single class at an exclusive IoU threshold and publishes panoptic quality.',
    inputs: ['attributes', 'summary', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUObjectAgreement']
  },
  {
    id: 'binary-extent-agreement',
    title: 'Binary extent agreement',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Computes critical success index and frequency bias from a certified two-class confusion table.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'fixed-sized',
    operators: ['GPUBinaryExtentAgreement']
  },
  {
    id: 'winding-number',
    title: 'Winding number',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Measures signed winding and thresholded containment for planar rings or 3D triangle meshes.',
    inputs: ['points', 'polygons', 'triangle-mesh', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar', 'local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUWindingNumber']
  },
  {
    id: 'kriging-variance-reduction',
    title: 'Kriging variance reduction',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Scores and selects measurement sites by their gain in summed simple-kriging variance.',
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUKrigingVarianceReduction']
  },
  {
    id: 'kriging-mutual-information',
    title: 'Kriging mutual information',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Scores and selects planar measurement sites by conditional Gaussian mutual information with latent prediction targets.',
    inputs: ['points', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'mixed',
    operators: ['GPUKrigingMutualInformation']
  },
  {
    id: 'indicator-kriging',
    title: 'Indicator kriging',
    status: 'available',
    domain: 'density-and-interpolation',
    stage: 'infer',
    summary:
      'Estimates a bounded cumulative distribution at planar query points from local indicator kriging at declared thresholds.',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['attributes'],
    coordinateModels: ['planar'],
    outputBound: 'fixed-sized',
    operators: ['GPUIndicatorKriging']
  },
  {
    id: 'categorical-association-inference',
    title: 'Categorical association inference',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Tests local join counts and weighted colocation quotients by conditional permutation.',
    inputs: ['spatial-weights', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'mixed',
    operators: ['GPUColocationQuotientInference', 'GPULocalCategoryConfiguration']
  },
  {
    id: 'point-minimum-spanning-forest',
    title: 'Point minimum spanning forests',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'construct',
    summary:
      'Builds spanning forests and single-linkage clusters from planar points or weighted edges.',
    inputs: ['points', 'network', 'parameters'],
    outputs: ['network', 'attributes', 'pairs', 'summary'],
    coordinateModels: ['planar', 'none'],
    outputBound: 'mixed',
    operators: ['GPUPointMinimumSpanningForest']
  },
  {
    id: 'probabilistic-geometry',
    title: 'Probabilistic geometry',
    status: 'available',
    domain: 'geometry',
    stage: 'relate',
    summary:
      'Evaluates planar geometry predicates under isotropic Gaussian point error. Single-operand polygon containment supports independent or jointly Gaussian vertex errors, with optional signed area at the mean vertices and first-order area variance for a fixed ring topology.',
    inputs: ['points', 'lines', 'polygons', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'source-sized',
    operators: ['GPUProbabilisticGeometry']
  },
  {
    id: 'bayesian-change-accumulation',
    title: 'Bayesian change accumulation',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Accumulates evidence of disappearance and modification for each object or region over successive observations.',
    inputs: ['time-series', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUBayesianChangeAccumulation']
  },
  {
    id: 'bym2-conditional-mode',
    title: 'Conditional BYM2 mode',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Fits conditional Poisson log-relative risks for a connected areal graph at fixed BYM2 mixing and precision.',
    inputs: ['attributes', 'spatial-weights', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'mixed',
    operators: ['GPUBYM2ConditionalMode'],
    relatedCapabilities: ['spatial-autocorrelation-and-inference']
  },
  {
    id: 'object-lineage-change',
    title: 'Object-linked Bayesian change',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'infer',
    summary:
      'Attaches semantic and appearance evidence to selected lineage IDs and estimates per-epoch disappearance and modification probabilities.',
    inputs: ['time-series', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'source-sized',
    operators: ['GPUObjectLineageChange'],
    relatedCapabilities: ['object-lineage', 'bayesian-change-accumulation']
  },
  {
    id: 'multimodal-analogue-search',
    title: 'Multimodal analogue search',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'relate',
    summary: 'Ranks geographic analogues by weighted distances across shared feature blocks.',
    inputs: ['attributes', 'points', 'parameters'],
    outputs: ['pairs', 'attributes', 'summary'],
    coordinateModels: ['none', 'planar', 'spherical'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMultimodalAnalogueSearch'],
    relatedCapabilities: ['group-and-regional-analysis']
  },
  {
    id: 'mesh-differential-operators',
    title: 'Mesh differential operators',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Assembles sparse mesh differential operators and estimates intrinsic surface distance.',
    inputs: ['triangle-mesh', 'attributes', 'parameters'],
    outputs: ['spatial-weights', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUMeshDifferentialOperators']
  },
  {
    id: 'mesh-helmholtz-hodge',
    title: 'Surface Helmholtz–Hodge projection',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Projects a triangle field onto vertex-potential gradients and publishes the remaining field.',
    inputs: ['triangle-mesh', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'source-sized',
    operators: ['GPUMeshHelmholtzHodge'],
    relatedCapabilities: ['mesh-differential-operators']
  },
  {
    id: 'mesh-measures',
    title: 'Indexed mesh measures',
    status: 'available',
    domain: 'geometry',
    stage: 'analyze',
    summary:
      'Measures area, referenced bounds, oriented volume and edge incidence for a live indexed mesh.',
    inputs: ['triangle-mesh'],
    outputs: ['summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'fixed-sized',
    operators: ['GPUMeshMeasures'],
    relatedCapabilities: ['mesh-differential-operators', 'raster-mesh-signed-distance-field']
  },
  {
    id: 'mesh-sampling',
    title: 'Mesh surface sampling to point clouds',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Samples live Cartesian triangles in proportion to their surface area and publishes a resident point cloud with face provenance.',
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMeshSampling'],
    relatedCapabilities: ['pointcloud-neighborhoods', 'pointcloud-rasterize']
  },
  {
    id: 'mesh-simplification',
    title: 'Bounded quadric mesh simplification',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary:
      'Applies one independent-set round of quadric-cost edge collapses with a conservative surface displacement bound.',
    inputs: ['triangle-mesh', 'parameters'],
    outputs: ['triangle-mesh', 'attributes', 'summary'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'capacity-bounded',
    operators: ['GPUMeshSimplification'],
    relatedCapabilities: ['mesh-differential-operators']
  },
  {
    id: 'poisson-disk-sampling',
    title: 'Poisson-disk sampling',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'construct',
    summary:
      'Generates seeded, minimum-distance point samples in planar rectangles or raster masks.',
    inputs: ['surface', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPoissonDiskSample']
  },
  {
    id: 'poisson-disk-sample-elimination',
    title: 'Weighted sample elimination',
    status: 'available',
    domain: 'spatial-statistics',
    stage: 'construct',
    summary: 'Selects a requested number of well-spread points from supplied planar candidates.',
    inputs: ['points', 'parameters'],
    outputs: ['points', 'attributes', 'summary'],
    coordinateModels: ['planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUPoissonDiskSampleElimination']
  },
  {
    id: 'spatial-perception-query',
    title: 'Spatial perception query scope',
    status: 'available',
    domain: 'workflow',
    stage: 'orchestrate',
    summary:
      'Owns graph declaration and explicit sparse readback for one spatial perception query.',
    inputs: ['attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['none'],
    outputBound: 'mixed',
    operators: ['GPUQueryScope']
  }
];

export const ENTRY_POINT_CAPABILITIES: readonly GPUSpatialAnalysisCapability[] = freezeCatalog(
  ENTRY_POINT_CAPABILITY_DEFINITIONS.map(withCatalogStability)
);
