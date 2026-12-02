// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisCapability} from '../spatial-analysis-ontology';
import {
  freezeCatalog,
  withCatalogStability,
  type CatalogCapabilityDefinition
} from '../freeze-catalog';

/**
 * Additive capability families for the qualified catalog. The inventory generator and kepler
 * bindings can continue to use the historical `GPU_SPATIAL_ANALYSIS_CAPABILITIES` list.
 * Use `getGPUAnalysisCapabilityCatalog()` for the whole set.
 */
const ENTRY_POINT_CAPABILITY_DEFINITIONS: readonly CatalogCapabilityDefinition[] = [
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
    inputs: ['lines', 'points', 'network', 'attributes'],
    outputs: ['network', 'attributes'],
    coordinateModels: ['planar', 'topological'],
    outputBound: 'capacity-bounded',
    operators: [
      'GPUNetworkNoding',
      'GPUNetworkSnapping',
      'GPUNetworkLineGraph',
      'GPUNetworkSubgraphFilter',
      'GPUNetworkCoarsening'
    ]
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
      'GPUNetworkTimeRouting',
      'GPUNetworkPotentialPathArea',
      'GPUNetworkTravelTimePercentiles',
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
      'GPUNetworkIsochrones',
      'GPUNetworkRationalAccess',
      'addDriveTimeCatchmentRecipe'
    ]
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
      'GPUNetworkStronglyConnectedComponents',
      'GPUNetworkStatistics',
      'GPUNetworkAnalyticsColumns',
      'GPUNetworkNeighborhood',
      'GPUNetworkCentrality',
      'GPUNetworkCentralityScheduleStep',
      'GPUNetworkLouvain'
    ]
  },
  {
    id: 'network-optimization',
    title: 'Network flow and facility optimization',
    status: 'available',
    domain: 'network-analysis',
    stage: 'analyze',
    summary: 'Maximum flow and exhaustive facility selection over network costs.',
    inputs: ['network', 'attributes', 'parameters'],
    outputs: ['attributes', 'summary'],
    coordinateModels: ['topological'],
    outputBound: 'fixed-sized',
    operators: ['GPUNetworkFlow', 'GPUNetworkFacilityOptimization', 'addFacilityScenarioRecipe']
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
    operators: ['GPUTerrainSurfaceRunoff']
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
    id: 'terrain-conditioning',
    title: 'Terrain conditioning',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'transform',
    summary: 'Decodes, repairs, breaches and co-registers elevation rasters before analysis.',
    inputs: ['surface', 'points'],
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
    id: 'terrain-noise-propagation',
    title: 'Terrain noise propagation',
    status: 'available',
    domain: 'terrain-analysis',
    stage: 'analyze',
    summary: 'Estimates combined A-weighted sound levels from outdoor point sources over a DEM.',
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
      'GPUSolarShadowMask',
      'GPUSolarIrradiance'
    ]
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
    id: 'raster-neural-representations',
    title: 'Raster neural representations',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Fits a planar raster coordinate network and evaluates it on a grid in the training frame.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'parameters', 'summary'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'fixed-sized',
    operators: ['GPURasterNeuralField']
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
      'Advances pressure and particle velocity on a planar sound-speed raster and samples pressure at receiver cells. Raster outputs have one row per cell. Optional receiver history needs stepCount × receiverCount rows, with at least one row when configured.',
    inputs: ['surface', 'points', 'time-series', 'parameters'],
    outputs: ['surface', 'time-series', 'summary'],
    coordinateModels: ['grid', 'planar'],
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
    id: 'raster-focal',
    title: 'Raster focal operations',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Neighborhood statistics on rasters: focal pairs, rank filters, texture and nodata filling.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterFocalPairs',
      'GPURasterRankFilter',
      'GPURasterTexture',
      'GPURasterFillNoData'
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
      'GPURasterRegionGraph'
    ]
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
    id: 'raster-patches',
    title: 'Raster patches',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'analyze',
    summary:
      'Per-patch area, perimeter and bounds of label rasters, and sieve filtering of small patches.',
    inputs: ['surface', 'regions'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterPatchMetrics', 'GPURasterSieve']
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
    id: 'raster-fire-spread',
    title: 'Raster wildfire spread',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'relate',
    summary: 'Computes wildfire arrival times and spread directions over a raster.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: ['GPURasterFireSpread']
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
      'GPURasterJoin',
      'GPURasterZonalStatistics',
      'GPURasterFractionalCoverage',
      'GPURasterFractionalZonalStatistics',
      'GPURasterFractionalCategoricalStatistics',
      'GPURasterFractionalZonalDistribution'
    ]
  },
  {
    id: 'raster-contours',
    title: 'Raster contours and isobands',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary: 'Marching-squares isolines, filled isobands and closed isoband rings from rasters.',
    inputs: ['surface', 'parameters'],
    outputs: ['lines', 'polygons', 'surface'],
    coordinateModels: ['grid'],
    outputBound: 'capacity-bounded',
    operators: ['GPUIsolines', 'GPUIsobands', 'GPUIsobandRings']
  },
  {
    id: 'raster-volume-isosurface',
    title: 'Scalar volume isosurfaces',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'construct',
    summary: 'Extracts an indexed triangle mesh at an isovalue of a regular 3D scalar volume.',
    inputs: ['voxel-grid', 'parameters'],
    outputs: ['triangle-mesh'],
    coordinateModels: ['grid', 'planar'],
    outputBound: 'capacity-bounded',
    operators: ['GPUVolumeIsosurface']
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
      'GPUFiniteTimeLyapunovExponent',
      'GPUScalarFieldRidges',
      'GPUVectorFieldTopology',
      'GPULineIntegralConvolution',
      'GPUStreamlines'
    ]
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
    id: 'raster-resampling',
    title: 'Raster resampling and registration',
    status: 'available',
    domain: 'raster-analysis',
    stage: 'transform',
    summary:
      'Reprojection, tiled reprojection, conservative remapping, phase-correlation registration and min/max pyramids.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes'],
    coordinateModels: ['grid'],
    outputBound: 'source-sized',
    operators: [
      'GPURasterReprojection',
      'GPURasterTileReprojection',
      'GPURasterConservativeRemapping',
      'GPURasterRegistration',
      'GPURasterSpectralFilter',
      'GPURasterExtremaPyramid'
    ]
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
      'Decodes int8 embedding rasters and computes similarity, change, clustering, classification, principal components, zone means and unit-vector overviews.',
    inputs: ['surface', 'parameters'],
    outputs: ['surface', 'attributes', 'summary'],
    coordinateModels: ['grid'],
    outputBound: 'mixed',
    operators: [
      'GPURasterEmbeddingDequantize',
      'GPURasterEmbeddingQuantize',
      'GPURasterEmbeddingSimilarity',
      'GPURasterEmbeddingNearestPixels',
      'GPURasterEmbeddingChange',
      'GPURasterEmbeddingKMeans',
      'GPURasterEmbeddingKNearestClassifier',
      'GPURasterEmbeddingLinearProbe',
      'GPURasterEmbeddingCovariance',
      'GPURasterEmbeddingProjection',
      'GPURasterEmbeddingZoneMean',
      'GPURasterEmbeddingPyramidLevel'
    ]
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
      'GPUColumnProfile',
      'GPUCompositeScore',
      'GPUInequality',
      'GPUEnsembleFold'
    ]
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
    id: 'pointcloud-neighborhoods',
    title: 'Point cloud neighborhoods and filters',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'relate',
    summary:
      'Exact 3D neighborhoods, covariance features and statistical outlier filtering of point clouds.',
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
    id: 'pointcloud-ground',
    title: 'Point cloud ground and surfaces',
    status: 'available',
    domain: 'point-cloud-analysis',
    stage: 'transform',
    summary:
      'Ground classification (progressive morphology and SMRF), terrain and surface models, and height above ground.',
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
    id: 'splat-geometry-extraction',
    title: 'Splat geometry extraction',
    status: 'available',
    domain: 'splat-analysis',
    stage: 'transform',
    summary:
      'Extracts point clouds, plane sections, voxel fields and isosurface meshes from splats or camera-depth rasters.',
    inputs: ['surface', 'parameters', 'splat-scene', 'voxel-grid', 'splat-frame', 'attributes'],
    outputs: ['points', 'attributes', 'voxel-grid', 'triangle-mesh', 'surface'],
    coordinateModels: ['local-cartesian'],
    outputBound: 'mixed',
    operators: [
      'GPUSplatDepthToPointCloud',
      'GPUSplatToPointCloud',
      'GPUSplatToVoxelGrid',
      'GPUSplatTSDFFusion',
      'GPUSplatToMesh',
      'GPUSplatCrossSection'
    ]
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
      'GPUSplatSimulateLiDAR',
      'GPUSplatSkyViewFactor',
      'GPUSplatSolarExposure'
    ]
  },
  {
    id: 'geospatial-transformation',
    title: 'Geospatial transformation',
    status: 'available',
    domain: 'geometry',
    stage: 'transform',
    summary: 'Datum grid shifts and inscribed circle buffers around points.',
    inputs: ['points', 'parameters'],
    outputs: ['points', 'polygons'],
    coordinateModels: ['ellipsoidal', 'planar', 'spherical'],
    outputBound: 'source-sized',
    operators: ['GPUDatumGridTransform', 'GPUPointBuffer']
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
  }
];

export const ENTRY_POINT_CAPABILITIES: readonly GPUSpatialAnalysisCapability[] = freezeCatalog(
  ENTRY_POINT_CAPABILITY_DEFINITIONS.map(withCatalogStability)
);
