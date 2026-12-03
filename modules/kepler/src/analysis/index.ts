// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  addKeplerClassification,
  addKeplerExcessRisk,
  addKeplerHotSpots,
  addKeplerSpatialRate,
  addKeplerStandardization
} from './analysis-bindings';
export type {KeplerAnalysisProvenance} from './analysis-bindings';
export {addKeplerAnalysisRecipe} from './recipe-bindings';
export type {KeplerAnalysisBindings} from './recipe-bindings';
export {
  addCoordinatePacking,
  addKeplerPointWeights,
  getKeplerPointWeightsCapacity,
  getKeplerPointWeightsMaximumNeighbors
} from './point-weights';
export type {
  KeplerPointWeightsBinding,
  KeplerPointWeightsProps,
  KeplerPointWeightsStatus
} from './point-weights';
export {
  getKeplerPointWeightsRowCount,
  getKeplerPointWeightsViews,
  isSameKeplerStatusView,
  requireKeplerWholePointWeights,
  snapshotKeplerPointWeightsBinding,
  snapshotKeplerWeights,
  validateKeplerWeightsOutputs
} from './point-weights-chunked';
export type {KeplerPointWeightsStorage} from './point-weights-chunked';
export {
  buildKeplerStreamedPointWeights,
  importKeplerStreamedPointWeights
} from './point-weights-streamed';
export type {
  KeplerStreamedPointWeights,
  KeplerStreamedPointWeightsChunk,
  KeplerStreamedPointWeightsProps
} from './point-weights-streamed';
export {addKeplerPointHotSpots, type KeplerPointHotSpotsProps} from './point-hotspots';
export {
  addKeplerPointLocalMoran,
  addKeplerPolygonLocalMoran,
  type KeplerPolygonLocalMoranProps,
  type KeplerPointLocalMoranSettings,
  type KeplerPointLocalMoranOutputs,
  type KeplerPointLocalMoranProps
} from './point-local-moran';
export {
  addKeplerPointQuantileLISA,
  type KeplerPointQuantileLISAOutputs,
  type KeplerPointQuantileLISAProps
} from './point-quantile-lisa';

export {addKeplerPointIDW} from './point-idw';
export type {
  KeplerPointIDWOutputs,
  KeplerPointIDWProps
} from './point-idw';

export {addKeplerPointDBSCAN} from './point-dbscan';
export type {
  KeplerPointDBSCANOutputs,
  KeplerPointDBSCANProps
} from './point-dbscan';

export {addKeplerOLS} from './ordinary-least-squares';
export type {
  KeplerOLSOutputs,
  KeplerOLSProps
} from './ordinary-least-squares';

export {
  addKeplerPolygonWeights,
  getKeplerPolygonWeightsCapacity,
  validateKeplerPolygonWeightsBinding
} from './polygon-weights';
export type {
  KeplerPolygonWeightsBinding,
  KeplerPolygonWeightsOutput,
  KeplerPolygonWeightsProps,
  KeplerPolygonWeightsStatus
} from './polygon-weights';

export {
  addKeplerPolygonQuantileLISA,
  type KeplerPolygonQuantileLISAProps
} from './polygon-quantile-lisa';

export {
  areKeplerPointWeightCoordinatesEqual,
  getKeplerPointWeightBounds,
  getKeplerPointWeightCoordinateColumns,
  getKeplerPointWeightCoordinateKeys,
  getKeplerPointWeightSpatialContext,
  matchesKeplerPointWeightSpatialContext,
  parseKeplerPointWeightCoordinates,
  parseKeplerPointWeightRadius
} from './point-weight-coordinates';
export type {
  KeplerGeographicPointWeightCoordinates,
  KeplerPointWeightCoordinates,
  KeplerProjectedPointWeightCoordinates
} from './point-weight-coordinates';

export {
  KEPLER_DORLING_ROW_TILE_SIZE,
  MAXIMUM_KEPLER_DORLING_ITERATIONS,
  MAXIMUM_KEPLER_DORLING_SOURCE_ROWS,
  addKeplerDorlingCartogram,
  estimateKeplerDorlingByteLength,
  parseKeplerDorlingSettings
} from './dorling-cartogram';
export type {
  KeplerDorlingOutputs,
  KeplerDorlingProps,
  KeplerDorlingSettings
} from './dorling-cartogram';

export {addKeplerPointKriging} from './point-kriging';
export type {
  KeplerPointKrigingOutputs,
  KeplerPointKrigingProps
} from './point-kriging';
export {
  estimateKeplerEmpiricalVariogram,
  fitKeplerVariogram,
  fitKeplerVecchiaVariogram,
  getKrigingConfidenceInterval,
  getStandardNormalQuantile,
  summarizeKrigingCrossValidation
} from './kriging-variogram-fit';
export type {
  KeplerEmpiricalVariogram,
  KeplerEmpiricalVariogramOptions,
  KeplerKrigingCrossValidationSummary,
  KeplerKrigingInterval,
  KeplerVariogramCandidate,
  KeplerVariogramFit
} from './kriging-variogram-fit';
export {addKeplerPointBivariateLocalMoran} from './point-bivariate-local-moran';
export type {
  KeplerPointBivariateLocalMoranOutputs,
  KeplerPointBivariateLocalMoranProps,
  KeplerPointBivariateLocalMoranSettings
} from './point-bivariate-local-moran';
export {
  EXACT_KEPLER_MULTIVARIATE_GEARY_ROWS,
  MAXIMUM_KEPLER_MULTIVARIATE_GEARY_PERMUTATIONS,
  MAXIMUM_KEPLER_MULTIVARIATE_GEARY_ROWS,
  MAXIMUM_KEPLER_MULTIVARIATE_GEARY_VARIABLES,
  MINIMUM_KEPLER_MULTIVARIATE_GEARY_VARIABLES,
  addKeplerPointMultivariateLocalGeary
} from './point-multivariate-local-geary';
export type {
  KeplerPointMultivariateLocalGearyOutputs,
  KeplerPointMultivariateLocalGearyProps,
  KeplerPointMultivariateLocalGearySettings
} from './point-multivariate-local-geary';
export {
  assertKeplerStorageBindingFits,
  getKeplerMaximumBindingElements,
  KEPLER_ANALYSIS_ROW_TILE_SIZE
} from './analysis-scaling';

export {
  EARTH_RADIUS_METERS,
  addCatalogDiagnostic,
  appendCatalogRow,
  countCollectionVertices,
  countFeatureVertices,
  getCatalogFloat32CoordinateDiagnostic,
  getFeatureIdentity,
  getLineParts,
  getPointPositions,
  getPolygonParts,
  hashCatalogText,
  iterateCatalogPositions,
  makeCatalogGeometryText,
  makeCatalogTable,
  measureDistance,
  measurePathLength,
  measureRingSignedArea,
  parseCatalogFeatureCollection,
  validateCatalogCoordinateSystem,
  validateCatalogGeometryPositions,
  validatePolygonTriangulationCapacity
} from './catalog-geojson';
export type {
  CatalogColumnType,
  CatalogCoordinateSystem,
  CatalogDiagnostic,
  CatalogFeature,
  CatalogFeatureCollection,
  CatalogGeometry,
  CatalogOutputTable,
  CatalogPosition
} from './catalog-geojson';
export {
  KEPLER_CATALOG_BINDINGS,
  getCatalogBinding,
  getCatalogDefaultParameters,
  hashCatalogCollection,
  hashCatalogDataInput,
  listCatalogEntries,
  matchCatalogInvocationInputs,
  normalizeCatalogParameters,
  parseCatalogInvocation,
  resolveCatalogParameterUnit,
  runCatalogOperation,
  runCatalogOperationAsync,
  serializeCatalogInvocation,
  validateCatalogInputs
} from './catalog-bindings';
export type {
  CatalogEngine,
  CatalogEngineSupport,
  CatalogEntry,
  CatalogEntryOptions,
  CatalogExecutionStage,
  CatalogGpuContext,
  CatalogInputSpec,
  CatalogInvocation,
  CatalogOperationBinding,
  CatalogOutputSpec,
  CatalogParameterSpec,
  CatalogParameterValue,
  CatalogPreviewExecutor,
  CatalogPreviewPlan,
  CatalogRunOptions,
  CatalogRunOutput,
  CatalogRunResult
} from './catalog-bindings';
export {
  CatalogGpuSession,
  CatalogGpuUnsupportedError,
  withCatalogGpuSession
} from './catalog-gpu-session';
export type {CatalogGpuOutput} from './catalog-gpu-session';
export {
  CATALOG_IDENTITY_FRAME,
  closeCatalogRing,
  createCatalogAzimuthalFrame,
  createCatalogFrame,
  getCatalogBounds,
  getCatalogPolygonArea,
  getCatalogRectangle,
  getCatalogRingArea,
  isCatalogPointInPolygon,
  packCatalogLines,
  packCatalogPoints,
  packCatalogPolygons,
  readCatalogPolygons
} from './catalog-gpu-pack';
export type {
  CatalogFrame,
  PackedLines,
  PackedPoints,
  PackedPolygons
} from './catalog-gpu-pack';
export {
  describeValidityMask,
  getFeatureKind,
  runGpuBuffer,
  runGpuGeometryMeasures,
  runGpuGeometryValidity,
  runGpuLineSegmentize,
  runGpuPolygonOverlay,
  runGpuRectangleClip,
  runGpuTopologyRepair
} from './catalog-gpu-geometry';
export type {CatalogBufferParameters} from './catalog-gpu-geometry';
export {
  MAXIMUM_MULTI_ORIGIN_COUNT,
  buildCatalogDirectedCsr,
  getNetworkGraphArcs,
  makeNetworkSearchFromCosts,
  nodeCatalogLines,
  prorateNodedProperties,
  readCatalogCrossings,
  remapNodedSourceIndices,
  runGpuNetworkBuild,
  runGpuNetworkIsochrones,
  runGpuNetworkMultiOrigin,
  runGpuNetworkNoding,
  runGpuNetworkServiceArea,
  runGpuNetworkShortestPaths,
  runGpuReachability
} from './catalog-gpu-network';
export type {
  CatalogArc,
  CatalogDirectedCsr,
  CatalogGpuNetworkParameters,
  CatalogIsochroneParameters,
  CatalogNodedNetwork
} from './catalog-gpu-network';
export {
  getCatalogLensScenarioIdentity,
  groupCatalogLensScenarios,
  listCatalogLensFieldRoles,
  listCatalogLensScenarios,
  mapCatalogLensUserData,
  runCatalogLensScenario
} from './catalog-lens';
export type {
  CatalogLensFieldRole,
  CatalogLensScenario,
  CatalogLensUserData
} from './catalog-lens';
export {
  addTerrainGraph,
  computeTerrainGridOnGpu,
  getTerrainOutputScale
} from './analysis3-terrain-gpu';
export type {
  TerrainGpuGrid,
  TerrainGpuInput,
  TerrainGpuOperation
} from './analysis3-terrain-gpu';
export {computeTerrainGridResident} from './analysis5-terrain-resident-gpu';
export type {TerrainResidentTile} from './analysis5-terrain-resident-gpu';

export {
  KEPLER_RATE_CAUSES,
  addKeplerRateCauseCounts
} from './rate-cause-counts';
export type {
  KeplerRateCause,
  KeplerRateCauseCountsProps
} from './rate-cause-counts';

export {
  RASTER_EMBEDDING_BINDINGS,
  RASTER_EMBEDDING_CONTRIBUTORS,
  RASTER_EMBEDDING_OPERATIONS,
  createKeplerEmbeddingDemoOptions,
  createKeplerEmbeddingFixture,
  describeRasterEmbeddingStages,
  makeRasterEmbeddingCatalogOutput,
  runKeplerLagrangianDiagnostics,
  runKeplerRasterEmbedding,
  validateKeplerEmbeddingRaster
} from './catalog-raster-embeddings-bindings';
export type {
  KeplerEmbeddingRaster,
  KeplerLagrangianField,
  RasterEmbeddingOperation,
  RasterEmbeddingOptions,
  RasterEmbeddingResult
} from './catalog-raster-embeddings-bindings';

export {
  RASTER_TIMESERIES_BINDINGS,
  RASTER_TIME_STACK_LIMITS,
  getRasterTimeSeriesBinding,
  isRasterTimeSeriesGlobalOutput,
  runRasterTimeSeries,
  validateRasterTimeStack
} from './raster-timeseries';
export type {
  RasterTimeSeriesColumn,
  RasterTimeSeriesOperation,
  RasterTimeSeriesResult,
  RasterTimeSeriesSettings,
  RasterTimeStack
} from './raster-timeseries';

export {
  getCatalogFeatureInputs,
  isCatalogFeatureInput,
  makeCatalogTableInput,
  parseCatalogTableInput,
  serializeCatalogTableInput,
  validateCatalogTableInput
} from './catalog-data-input';
export type {
  CatalogDataInput,
  CatalogTableInput
} from './catalog-data-input';
export {
  areCatalogRasterGridsAligned,
  makeCatalogRasterInput,
  validateCatalogRasterInput
} from './catalog-raster-input';
export type {
  CatalogRasterBand,
  CatalogRasterInput
} from './catalog-raster-input';

export {AnalysisPreviewSession} from './analysis-preview-session';
export type {AnalysisPreviewRequest} from './analysis-preview-session';
export {
  ANALYSIS_SENSITIVITY_CAUTION,
  ANALYSIS_SENSITIVITY_COUNT,
  AnalysisSensitivitySession,
  getAnalysisSensitivityUnavailableReason,
  parseAnalysisSensitivityProvenance,
  replayAnalysisSensitivity
} from './analysis-sensitivity';
export type {
  AnalysisSensitivityFrame,
  AnalysisSensitivityPopulation,
  AnalysisSensitivityProvenance
} from './analysis-sensitivity';

export {countCatalogCatchmentSeedCollisions} from './catalog-platform5-recipes';

export {
  MAXIMUM_CATALOG_SPLAT_ROWS,
  runCatalogResidentSplatSelection,
  SPLAT_SELECTION_BINDING
} from './catalog-splat-selection/index';
export type {CatalogResidentSplatScene, CatalogSplatSphere} from './catalog-splat-selection/index';
