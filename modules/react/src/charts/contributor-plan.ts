// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUAnalysisOperator,
  GPUSpatialAnalysisDataKind
} from '@luma-contributors/analysis/catalog';

export type ChartContributor =
  | (Pick<GPUAnalysisOperator, 'package' | 'exportName' | 'outputs' | 'primaryCapability'> &
      Partial<Pick<GPUAnalysisOperator, 'status'>>)
  | {package: `@luma-contributors/acoustics/${string}`; exportName: string};

export const CONTRIBUTOR_VIEWS = {
  histogram: 'Histogram',
  box: 'Box plot',
  categories: 'Category shares',
  rank: 'Largest magnitudes',
  profile: 'Ordered profile',
  cumulative: 'Cumulative share'
};

export type ContributorView = keyof typeof CONTRIBUTOR_VIEWS;
export const CONTRIBUTOR_CHART_TYPES = {
  ...CONTRIBUTOR_VIEWS,
  scatter: 'Relationship',
  matrix: 'Matrix'
} as const;

export type ContributorChartType = keyof typeof CONTRIBUTOR_CHART_TYPES;
export type ContributorChartPlan = {view: ContributorView; measure: string};

function suggest(view: ContributorView, measure: string): ContributorChartPlan {
  return {view, measure};
}

// Suggestions describe one homogeneous series the host can supply, including derived measures.
// A logical output kind never establishes memory layout, validity, units or row order.
export const OUTPUT_PLANS = {
  parameters: suggest('profile', 'Parameter history'),
  attributes: suggest('histogram', 'Attribute values'),
  points: suggest('box', 'Nearest-neighbor distances'),
  lines: suggest('histogram', 'Segment lengths'),
  polygons: suggest('cumulative', 'Polygon areas'),
  trajectories: suggest('profile', 'Speed by sample'),
  'time-series': suggest('profile', 'Values in time order'),
  cells: suggest('rank', 'Counts by cell'),
  'spatial-weights': suggest('histogram', 'Neighbors per row'),
  pairs: suggest('rank', 'Matches per source'),
  regions: suggest('categories', 'Region assignments'),
  surface: suggest('histogram', 'Valid cell values'),
  'compressed-raster': suggest('box', 'Bytes per block'),
  network: suggest('histogram', 'Node degrees'),
  summary: suggest('profile', 'Statistic across runs'),
  'render-geometry': suggest('histogram', 'Vertices per feature'),
  'splat-scene': suggest('histogram', 'Splat opacities'),
  'splat-frame': suggest('cumulative', 'Projected radii'),
  'splat-ray-grid': suggest('histogram', 'Candidates per ray'),
  'ray-batch': suggest('cumulative', 'Hit distances'),
  'voxel-grid': suggest('histogram', 'Valid voxel values'),
  'triangle-mesh': suggest('box', 'Triangle areas')
} satisfies Record<GPUSpatialAnalysisDataKind, ContributorChartPlan>;

const CAPABILITY_PLANS = new Map<string, ContributorChartPlan>([
  ['active-set-propagation', suggest('profile', 'Active rows by round')],
  ['adaptive-time-step', suggest('profile', 'Step size by iteration')],
  ['active-set', suggest('categories', 'Active mask')],
  ['certified-decision', suggest('categories', 'Decision codes')],
  ['neural-compute-kernels', suggest('histogram', 'Activations')],
  ['ensemble-kalman-filter', suggest('box', 'Ensemble spread')],
  ['particle-filter-localization', suggest('cumulative', 'Particle weights')],
  ['rate-mapping', suggest('box', 'Estimated rates')],
  ['movement-analysis', suggest('box', 'Distance per track')],
  ['trajectory-estimation-and-search', suggest('rank', 'Track distances')],
  ['region-optimization', suggest('categories', 'Region assignments')],
  ['spatial-autocorrelation-and-inference', suggest('histogram', 'Test statistics')],
  ['spatial-regression', suggest('box', 'Residuals')],
  ['local-panel-and-regime-regression', suggest('box', 'Residuals')],
  ['dataframe-spatial-regression', suggest('box', 'Residuals')],
  ['density-and-interpolation', suggest('cumulative', 'Predicted values')],
  ['local-prediction-and-simulation', suggest('box', 'Predicted values')],
  ['spatial-joins', suggest('rank', 'Matches per source')],
  ['network-accessibility', suggest('cumulative', 'Finite travel costs')],
  ['network-routing', suggest('cumulative', 'Finite travel costs')],
  ['network-structure', suggest('rank', 'Node scores')],
  ['dataframe-sensitivity-indices', suggest('rank', 'Sensitivity by input')],
  ['dataframe-pareto-ranking', suggest('categories', 'Pareto ranks')],
  ['dataframe-aggregation', suggest('rank', 'Aggregate by group')],
  ['dataframe-streaming-window', suggest('profile', 'Statistic by window')],
  ['dataframe-geostatistics', suggest('profile', 'Statistic by lag bin')],
  ['dataframe-point-patterns', suggest('profile', 'Statistic by distance bin')],
  ['network-point-patterns', suggest('profile', 'Statistic by distance bin')],
  ['dataframe-temporal', suggest('profile', 'Values in time order')],
  ['raster-distance', suggest('cumulative', 'Distances')],
  ['raster-hydroclimate', suggest('box', 'Valid observations')],
  ['raster-prediction-confidence', suggest('cumulative', 'Prediction confidence')],
  ['raster-representation-error', suggest('box', 'Reconstruction errors')],
  ['raster-time-series', suggest('profile', 'Values in time order')],
  ['raster-spectral', suggest('profile', 'Response by band')],
  ['terrain-visibility', suggest('histogram', 'Visibility values')],
  ['pointcloud-registration', suggest('profile', 'Registration error by iteration')],
  ['pointcloud-neighborhoods', suggest('histogram', 'Neighborhood sizes')],
  ['splat-ray-queries', suggest('cumulative', 'Hit distances')],
  ['splat-image-products', suggest('histogram', 'Valid pixel values')],
  ['terrain-landforms', suggest('categories', 'Landform codes')],
  ['tessellation', suggest('box', 'Element areas')],
  ['splat-training', suggest('profile', 'Loss by iteration')],
  ['ensemble-optimization', suggest('profile', 'Loss by iteration')],
  ['model-fitting-kernels', suggest('histogram', 'Model values')],
  ['permutation-importance', suggest('rank', 'Importance by feature')],
  ['computation-recording', suggest('rank', 'Duration by stage')]
]);

/** Choose a starting view without loading the catalog, a contributor or a GPU device. */
export function getContributorChartPlan(operator: ChartContributor): ContributorChartPlan {
  const {exportName} = operator;
  if (!('outputs' in operator)) {
    return exportName === 'GPUSpectrogram' || exportName === 'GPUSpectrogramOperation'
      ? suggest('profile', 'Magnitude by frequency bin')
      : suggest('profile', 'Amplitude by sample');
  }
  switch (exportName) {
    case 'GPURegionStatisticsReadback':
      return suggest('profile', 'Histogram by bin');
    case 'TwinExperiment':
      return suggest('rank', 'Recovery error by parameter');
    case 'FiniteDifferenceGradientCheck':
      return suggest('profile', 'Relative error by step size');
    case 'AdjointDotProductCheck':
      return suggest('box', 'Relative error across probes');
    case 'createGPUTerrainRunoffCMAESModel':
      return suggest('rank', 'Mean squared error by scenario');
    case 'RPC00BTransform':
      return suggest('cumulative', 'Reprojection error');
    case 'GPURasterExportTiles':
      return suggest('rank', 'Valid pixels by tile');
    case 'GPUSnapshotTap':
    case 'GPUSnapshotArena':
      return suggest('profile', 'Captured bytes by frame');
    case 'COPCPointCloudPages':
      return suggest('rank', 'Points by page');
    case 'LASPointCloud':
      return suggest('histogram', 'Return intensity');
    case 'PartitionedTableScan':
      return suggest('profile', 'Rows per chunk');
    case 'MeshArrowIngress':
      return suggest('rank', 'Triangles per primitive');
    case 'exportGPUIndexedMeshToOBJ':
      return suggest('profile', 'Encoded bytes by export');
    case 'GPUQueryScope':
      return suggest('profile', 'Rows read per query');
    case 'GPUGlobalSpatialStatistics':
      return suggest('profile', 'Global statistic across runs');
    case 'GPUGlobalPermutationTest':
    case 'GPULocalPermutationTest':
      return suggest('histogram', 'Permutation statistics');
    case 'GPUColumnPCA':
      return suggest('profile', 'Variance by component');
    case 'GPUColumnProfile':
      return suggest('profile', 'Counts by histogram bin');
    case 'GPUClassBreaks':
      return suggest('profile', 'Ordered class boundaries');
    case 'GPUVariableStandardization':
      return suggest('box', 'Standardized values');
    case 'GPUPointCloudHeight':
    case 'GPUPointCloudGroundHeight':
    case 'GPUPointCloudSurfaces':
      return suggest('box', 'Heights above ground');
    case 'GPUSplatDepth':
    case 'GPUSplatDepthCamera':
      return suggest('cumulative', 'Valid depth values');
    case 'GPUTransitionMatrix':
    case 'GPUSpatialMarkov':
    case 'GPULISAMarkov':
    case 'GPURankMarkov':
      return suggest('rank', 'Transitions from one state');
    case 'GPUNetworkFlow':
    case 'GPUMapMatchedEdgeVolumes':
    case 'GPUTrafficAssignment':
      return suggest('rank', 'Flow by edge');
    case 'GPUStreetTurnAngles':
      return suggest('histogram', 'Turn angles');
    case 'GPUNetworkStronglyConnectedComponents':
      return suggest('categories', 'Component assignments');
    case 'GPUTerrainViewshed':
    case 'GPUSplatViewshed':
      return suggest('categories', 'Visibility codes');
    case 'GPULocalMoran':
      return suggest('categories', 'Quadrant codes');
    case 'GPUQuantileLISA':
      return suggest('categories', 'Significance classes');
    case 'GPUHotSpotAnalysis':
      return suggest('histogram', 'Local z scores');
    case 'GPUKernelDensity':
    case 'GPUPointDensity':
    case 'GPULineDensity':
    case 'GPUSplatDensity':
      return suggest('cumulative', 'Density');
    case 'GPURasterProfile':
    case 'GPUSplatElevationProfile':
    case 'GPUPointHorizonProfile':
    case 'GPUColumnQuantiles':
    case 'addStreetProfilesRecipe':
      return suggest('profile', 'Values in sample order');
    case 'GPUNetworkCentrality':
      return suggest('rank', 'Centrality by node');
    case 'GPUPointCloudFeatures':
      return suggest('box', 'Local feature values');
    case 'GPURasterOpticalFlow':
      return suggest('histogram', 'Flow magnitudes');
    case 'GPUTerrainFlow':
      return suggest('cumulative', 'Flow accumulation');
    case 'GPUSpatialJoinPrepared':
      return suggest('profile', 'Preparation time across runs');
    case 'GPUDBSCAN':
    case 'GPUSpatialKMeans':
    case 'GPUSplatClustering':
    case 'GPUNetworkLouvain':
    case 'GPUHierarchicalDensityClustering':
      return suggest('categories', 'Cluster assignments');
  }
  if (/(Mask|Classification|Classifier|Reclassify|Segmentation|Validity)$/.test(exportName)) {
    return suggest('categories', 'Class codes');
  }
  const plan =
    CAPABILITY_PLANS.get(operator.primaryCapability) ?? OUTPUT_PLANS[operator.outputs[0]];
  return plan ? {...plan} : suggest('profile', 'Duration across runs');
}

// Known rectangular products. The width must still come from the actual run.
const MATRICES: Record<string, readonly string[]> = {
  GPUTransitionMatrix: ['counts', 'probabilities'],
  GPUSpatialMarkov: ['counts', 'probabilities'],
  GPURankMarkov: ['counts', 'probabilities'],
  GPULISAMarkov: ['counts', 'probabilities'],
  GPUNetworkCostMatrix: ['costs'],
  addRoadExtractionCostMatrix: ['costs'],
  GPUColumnCorrelation: ['correlation', 'pairCounts', 'validity'],
  GPUAdjacencyMatrix: ['counts', 'weightSums', 'texture'],
  GPUColumnPCA: ['loadings', 'scores'],
  GPUSpaceTimeVariogram: ['semivariances', 'pairCounts'],
  GPUSpectrogram: ['magnitudes'],
  GPUSpectrogramOperation: ['magnitudes'],
  GPUMimoConvolver: ['outputs'],
  GPUMembraneBank: ['displacement']
};

export function getContributorFieldView(
  operator: ChartContributor,
  field: string
): ContributorView | 'matrix' {
  const name = field.split('.').at(-1)!;
  if (
    MATRICES[operator.exportName]?.includes(field) ||
    /^(covariance|residualCovariance|clusteredCovariance)$/.test(name)
  )
    return 'matrix';
  if (operator.exportName === 'GPUHotSpotAnalysis' && name === 'bins') return 'categories';
  if (operator.exportName === 'GPUNetworkReachability' && name === 'bands') return 'categories';
  if (/^(steps\.|frames\.output\.frameError\.)/.test(field)) return 'profile';
  if (!('outputs' in operator) || name === 'meanDistances') return 'profile';
  if (
    /(?:validity|mask|flags?|labels?|codes?|classes|class|quadrants|significant|assignments|membership|directions|streams|tested|components|truncated|converged|complete|overflow|limitReached|invalidInput|status|decisions|selected|ranks)$/i.test(
      name
    )
  )
    return 'categories';
  if (
    /(?:pvalues?|probabilities|confidence|distances?|costs?|durations?|depths?|accumulation|densit(?:y|ies))$/i.test(
      name
    )
  )
    return 'cumulative';
  if (/(?:residuals?|errors?|deviations?|spread|variance|uncertainty|rmse|heights?)$/i.test(name))
    return 'box';
  if (
    /(?:histograms?|bins|breaks|quantiles|boundaries|semivariances|eigenvalues|explainedVarianceRatio|spectrum|profiles?|series|history|loss|iterations?|bandwidthScores|lags?)$/i.test(
      name
    )
  )
    return 'profile';
  if (
    /(?:counts?|coefficients|scores|importance|weights|sizes|totals|flows|volumes|betweenness|closeness|degree|sums|centrality)$/i.test(
      name
    ) &&
    !/^(zScores|tScores)$/.test(name)
  )
    return 'rank';
  if (/^(?:values|output|result)$/.test(name)) return getContributorChartPlan(operator).view;
  return 'histogram';
}

/** Choose a single-column view. Never reinterpret a flat column as a grid or join by length. */
export function getContributorColumnView(
  operator: ChartContributor,
  field?: string
): ContributorView {
  if (!field) return getContributorChartPlan(operator).view;
  const view = getContributorFieldView(operator, field);
  return view === 'matrix' ? 'histogram' : view;
}
