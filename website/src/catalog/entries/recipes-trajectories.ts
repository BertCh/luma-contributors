// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: recipes and trajectories. Ready-made multi-step analysis recipes (add*Recipe),
// landscape ecology, and trajectory analysis (resample, metrics, encounters, similarity, zones).

import type {CatalogEntry, ParamDoc} from '../schema';

const IMPORT_PATH = '@luma-contributors/analysis/gpu-spatial-analysis';
const RECIPES_REFERENCE = 'api/gpu-spatial-analysis/recipes';
const EXPANSION_REFERENCE = 'api/gpu-spatial-analysis/expansion-lenses';
const ECOLOGY_REFERENCE = 'api/gpu-spatial-analysis/urban-ecology-lenses';
const LINES_REFERENCE = 'api/gpu-spatial-analysis/operators-lines';
const MOVEMENT_REFERENCE = 'api/gpu-network/network-movement-coverage';

const COMPILE_AND_ENCODE = `const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`;

const idParameter: ParamDoc = {
  name: 'id',
  type: 'string | undefined',
  description: 'Prefix for every node and transient ID; set it when composing recipes.'
};
const outputOverrideParameter: ParamDoc = {
  name: 'output',
  type: 'Partial<Output> | undefined',
  description: 'Caller-owned views to keep; every other result is a graph transient.'
};
const positionsParameter: ParamDoc = {
  name: 'positions',
  type: 'GraphDataView<"float32x2">',
  required: true,
  description: 'Planar sample positions, one float32x2 per observation.'
};
const timestampsParameter: ParamDoc = {
  name: 'timestamps',
  type: 'GraphDataView<"float32"> | GraphDataView<"uint32x2">',
  required: true,
  description: 'Sample times: float32, or Int64 epoch-millisecond words.'
};
const trackOffsetsParameter: ParamDoc = {
  name: 'trackOffsets',
  type: 'GraphDataView<"uint32">',
  required: true,
  description: 'Track-to-position offsets with one terminal entry.'
};
const spatialContextParameter: ParamDoc = {
  name: 'spatialContext',
  type: 'GPUSpatialContext | undefined',
  description: 'Coordinate space and metric; planar when omitted.'
};
const eventsParameter: ParamDoc = {
  name: 'events',
  type: 'GPUFloat32OrUint32Values',
  required: true,
  description: 'Event count per feature (float32 or uint32).'
};
const populationsParameter: ParamDoc = {
  name: 'populations',
  type: 'GPUFloat32OrUint32Values',
  required: true,
  description: 'Positive population at risk per feature.'
};
const gridParameter: ParamDoc = {
  name: 'grid',
  type: 'GPURasterMetadata',
  required: true,
  description: 'Raster grid: width, height and affine transform.'
};
const patchesParameter: ParamDoc = {
  name: 'patches',
  type: 'GraphDataView<"uint32">',
  required: true,
  description: 'Connected-patch ID per cell over the complete raster.'
};
const patchClassesParameter: ParamDoc = {
  name: 'patchClasses',
  type: 'GraphDataView<"uint32">',
  required: true,
  description: 'Class ID per patch.'
};
const cellSizeParameter: ParamDoc = {
  name: 'cellSize',
  type: 'readonly [number, number]',
  required: true,
  description: 'Positive planar cell width and height.'
};

export const entries: CatalogEntry[] = [
  // ------------------------------------------------------------ hot spots, rates and regression
  {
    id: 'hot-spot-analysis-recipe',
    symbol: 'addHotSpotAnalysisRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Hot spot analysis',
    summary:
      'Turns points on a study area, or a raster, into Getis-Ord Gi* hot and cold spot cells.',
    explanation:
      'Answers where events cluster beyond chance, in one call. It bins points to cells, builds neighbors, runs Gi* and can confirm bins with conditional permutations and class colors. Change `settings` per frame with `result.setSettings` and nothing recompiles.',
    dataTypes: {input: ['points', 'cells'], output: ['cells', 'table']},
    useCases: ['find-patterns'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {
        name: 'source',
        type: 'GPUHotSpotPointsSource | GPUHotSpotLatticeSource',
        required: true,
        description: 'Points on a study area, or a raster lattice.'
      },
      {
        name: 'parameters',
        type: 'GPUParameterBuffer<"float32">',
        required: true,
        description: 'Autocorrelation parameter buffer the recipe fills from settings.'
      },
      {
        name: 'settings',
        type: 'GPUHotSpotAnalysisRecipeSettings | undefined',
        description: 'Significance level, seed and permutation count.'
      },
      {
        name: 'selfWeight',
        type: 'number | undefined',
        description: 'Weight of the focal row in Gi*.'
      },
      {
        name: 'analyze',
        type: '"count" | "density" | undefined',
        description: 'Points source only: analyze counts or area density.'
      },
      {
        name: 'multipleTesting',
        type: 'GPUMultipleTestingMethod | undefined',
        description: 'Correction applied to the Gi* bins.'
      },
      {
        name: 'permutation',
        type: 'GPUHotSpotPermutationOptions | undefined',
        description: 'Permutation confirmation; skipped when absent.'
      },
      {
        name: 'color',
        type: 'GPUHotSpotColorOptions | undefined',
        description: 'Class breaks and palette for the z-scores; skipped when absent.'
      }
    ],
    outputs: [
      {
        name: 'zScores',
        type: 'GraphDataView<"float32">',
        description: 'Gi* z-score per analyzed cell.'
      },
      {
        name: 'bins',
        type: 'GraphDataView<"sint32">',
        description: 'Confidence bin from -3 (cold) to +3 (hot).'
      },
      {
        name: 'pValues',
        type: 'GraphDataView<"float32">',
        description: 'Analytic p-value per cell.'
      },
      {
        name: 'permutation',
        type: 'object | undefined',
        description: 'Pseudo p-values and a significant mask.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, rowCount, values, weights, neighborCounts, globalStatistics, inference, setSettings',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addHotSpotAnalysisRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; the polygon views follow the GeoArrow four-level layout
const hotSpots = addHotSpotAnalysisRecipe(graph, {
  source: {
    kind: 'points', positions, family: 'quadbin', resolution: 8, cellCapacity: 4096,
    studyArea: {kind: 'polygons', positions: studyPositions, featureOffsets, polygonOffsets,
      ringOffsets, candidateCapacity: 16384}
  },
  settings: {significanceLevel: 0.05, seed: 7, permutationCount: 199},
  parameters: autocorrelationParameters, // GPUParameterBuffer the recipe fills
  output: {zScores, bins},
  permutation: {parameters: permutationParameters, maximumPermutations: 199}
});
${COMPILE_AND_ENCODE}
hotSpots.setSettings({significanceLevel: 0.01, seed: 7, permutationCount: 99});`,
    preview: {
      kind: 'hotspots',
      caption: 'Points binned to cells, then Gi* hot and cold.',
      seed: 401
    },
    related: [
      'hot-spot-analysis-gi-star',
      'local-morans-i',
      'space-time-hot-spots-recipe',
      'cell-aggregation'
    ],
    lensScenario: 'gpu-spatial-analysis.hot-spot-analysis-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'space-time-hot-spots-recipe',
    symbol: 'addSpaceTimeHotSpotsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Space-time hot spots',
    summary:
      'Turns timestamped events into an emerging hot spot map: new, sporadic, persistent, diminishing.',
    explanation:
      'Bins events into a cell-by-time cube for Gi* and trend tests. The graph can also color the categories. Bind GPU status destinations only to documented fields.',
    dataTypes: {input: ['points', 'time-series'], output: ['cells', 'table']},
    useCases: ['find-patterns', 'detect-change'],
    domains: ['spatial-statistics', 'urban'],
    params: [
      {
        name: 'timestamps',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Epoch-millisecond event times as Int64 words.'
      },
      {
        name: 'calendarParameters',
        type: 'GraphDataView<"sint32">',
        required: true,
        description: 'Calendar bucket settings from getGPUCalendarBucketsParameterValues.'
      },
      {
        name: 'slices',
        type: 'GPUSpaceTimeSlices',
        required: true,
        description: 'Time slices of the cube.'
      },
      {
        name: 'cells',
        type: 'GPUSpaceTimeCellIds | GPUSpaceTimeLattice',
        required: true,
        description: 'Spatial cells and their neighborhood.'
      },
      {
        name: 'settings',
        type: 'GPUSpaceTimeHotSpotsRecipeSettings',
        required: true,
        description: 'Temporal window, radius and confidence, changeable per frame.'
      },
      {
        name: 'parameters',
        type: 'GPUParameterBuffer<"float32">',
        required: true,
        description: 'Emerging hot spot parameter buffer filled from settings.'
      },
      {
        name: 'finalSlice',
        type: '"require" | "last-valid" | undefined',
        description: 'Whether the final slice must be valid for a category.'
      },
      {
        name: 'color',
        type: '{palette, parameters} | undefined',
        description: 'Category colors; skipped when absent.'
      }
    ],
    outputs: [
      {
        name: 'cube',
        type: 'GraphDataView<"uint32">',
        description: 'Event counts, cell * sliceCount + slice.'
      },
      {
        name: 'giZScores',
        type: 'GraphDataView<"float32">',
        description: 'Gi* z-score per cell and slice.'
      },
      {
        name: 'trendZ',
        type: 'GraphDataView<"float32">',
        description: 'Mann-Kendall trend z-score per cell.'
      },
      {
        name: 'category',
        type: 'GraphDataView<"uint32">',
        description: 'Emerging hot spot class per cell.'
      },
      {
        name: 'colors',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Packed rgba8 per cell.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates, status, cellCount, sliceCount, trendP, trendS, hotSliceCount, coldSliceCount, inference, setSettings',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addSpaceTimeHotSpotsRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; timestamps are Int64 millisecond words
const emerging = addSpaceTimeHotSpotsRecipe(graph, {
  timestamps,
  calendarParameters, // getGPUCalendarBucketsParameterValues({...})
  slices: {step: 'month', origin: {year: 2025}, count: 12},
  cells: {kind: 'lattice', positions: eventPositions, width: 64, height: 64, bounds},
  settings: {temporalWindow: 3, radius: 1, confidenceLevel: 0.95},
  parameters: emergingParameters, // GPUParameterBuffer, filled from settings
  finalSlice: 'last-valid'
});
${COMPILE_AND_ENCODE}
// emerging.category: one class per cell, emerging.giZScores: cell x slice`,
    preview: {kind: 'hotspots', caption: 'Cells heat up over time slices.', seed: 402},
    related: ['emerging-hot-spots', 'hot-spot-analysis-recipe', 'period-comparison-recipe'],
    lensScenario: 'gpu-spatial-analysis.space-time-hot-spots-recipe',
    reference: 'api/gpu-spatial-analysis/operators-statistics',
    maturity: 'stable'
  },
  {
    id: 'rate-cluster-map-recipe',
    symbol: 'addRateClusterMapRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Rate cluster map',
    summary:
      'Counts and populations in, significant local Moran clusters of smoothed rates out, colored by quadrant.',
    explanation:
      'Maps risk without small-area noise: rates are empirical-Bayes smoothed, neighbors come from polygon contiguity, and local Moran finds clusters. Add `permutation` for the reference 999-permutation confirmation.',
    dataTypes: {input: ['polygons', 'table'], output: ['polygons', 'table']},
    useCases: ['find-patterns'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      eventsParameter,
      populationsParameter,
      {
        name: 'polygons',
        type: 'GPUPolygonGeometryPort | "sourceIds">',
        required: true,
        description: 'Polygon features in the four-level layout.'
      },
      {
        name: 'neighborCapacity',
        type: 'number',
        required: true,
        description: 'Slots of the contiguity CSR.'
      },
      {
        name: 'criterion',
        type: 'GPUContiguityCriterion | undefined',
        default: "'queen'",
        description: "'queen' or 'rook' contiguity."
      },
      {
        name: 'parameters',
        type: 'GPUParameterBuffer<"float32">',
        required: true,
        description: 'Local Moran parameter buffer the recipe fills.'
      },
      {
        name: 'permutation',
        type: '{parameters, maximumPermutations} | undefined',
        description: 'Permutation inference that gates the colors.'
      },
      {
        name: 'palette',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Packed rgba8 palette for the quadrant colors.'
      }
    ],
    outputs: [
      {
        name: 'smoothedRates',
        type: 'GraphDataView<"float32">',
        description: 'Empirical-Bayes rate per feature.'
      },
      {
        name: 'zScores',
        type: 'GraphDataView<"float32">',
        description: 'Local Moran z-score per feature.'
      },
      {
        name: 'quadrants',
        type: 'GraphDataView<"uint32">',
        description: '1 HH, 2 LH, 3 LL, 4 HL; 0 not significant.'
      },
      {name: 'colors', type: 'GraphDataView<"uint32">', description: 'Packed rgba8 per feature.'},
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, rowCount, analyzedRates, standardizedRates, weights, spatialLag, inference, setSettings',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addRateClusterMapRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; polygons use the GeoArrow four-level layout
const clusterMap = addRateClusterMapRecipe(graph, {
  events, populations,
  polygons: {kind: 'polygons', featureOffsets, polygonOffsets, ringOffsets, positions},
  criterion: 'queen',
  neighborCapacity: 8 * featureCount,
  parameters: autocorrelationParameters, // GPUParameterBuffer<'float32'>
  permutation: {parameters: permutationParameters, maximumPermutations: 999},
  palette,
  output: {quadrants, colors}
});
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'hotspots', caption: 'Smoothed rates, clustered by quadrant.', seed: 403},
    related: [
      'empirical-bayes-rates',
      'local-morans-i',
      'excess-risk-recipe',
      'spatial-rate-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.rate-cluster-map-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'excess-risk-recipe',
    symbol: 'addExcessRiskRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Excess risk',
    summary:
      'Computes observed over expected counts per feature: relative risk against the overall rate.',
    explanation:
      'Flags areas with more events than their population predicts; 1 means as expected. Expected counts are population times the overall rate, so the result is dimensionless.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['find-patterns', 'summarize'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      idParameter,
      eventsParameter,
      populationsParameter,
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero rows take part, as focus and neighbor.'
      },
      {
        name: 'output',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Caller-owned output; otherwise graph-owned.'
      }
    ],
    outputs: [
      {
        name: 'outputs.excessRisk',
        type: 'GraphDataView<"float32">',
        description: 'E_i / (P_i * sum(E) / sum(P)); NaN when expected is not positive.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addExcessRiskRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; events and populations are float32 or uint32 graph views
const risk = addExcessRiskRecipe(graph, {events, populations});
${COMPILE_AND_ENCODE}
// risk.outputs.excessRisk > 1 where events exceed the population-expected count`,
    preview: {kind: 'classification', caption: 'Relative risk per area, 1 is expected.', seed: 404},
    related: ['spatial-rate-recipe', 'empirical-bayes-rates', 'rate-cluster-map-recipe'],
    lensScenario: 'gpu-spatial-analysis.excess-risk-recipe',
    reference: 'api/gpu-spatial-analysis/rate-mapping',
    maturity: 'stable'
  },
  {
    id: 'spatial-rate-recipe',
    symbol: 'addSpatialRateRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Spatial rate',
    summary:
      'Computes pooled neighborhood rates: the focus plus its neighbors, never an average of rates.',
    explanation:
      'Stabilizes small-area rates by borrowing strength from neighbors. It sums events and populations over the focus and its neighbors, then divides, as GeoDa does. Islands are undefined unless you choose `own-rate`.',
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['demographics', 'spatial-statistics'],
    params: [
      eventsParameter,
      populationsParameter,
      {
        name: 'weights',
        type: 'GPUSpatialWeights | GPUChunkedSpatialWeights',
        required: true,
        description: 'Binary neighbor structure; numeric weights are ignored.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero rows count as focus and neighbor.'
      },
      {
        name: 'scale',
        type: 'number | undefined',
        default: '1',
        description: 'Compile-time rate multiplier, for example 100000.'
      },
      {
        name: 'islandPolicy',
        type: '"undefined" | "own-rate" | undefined',
        default: "'undefined'",
        description: 'Rows without neighbors: NaN, or their own rate.'
      },
      {
        name: 'output',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Caller-owned output; otherwise graph-owned.'
      }
    ],
    outputs: [
      {
        name: 'outputs.spatialRates',
        type: 'GraphDataView<"float32">',
        description: 'scale * (E_i + sum E_neighbors) / (P_i + sum P_neighbors).'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addSpatialRateRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; weights are queen or KNN CSR from a weights contributor
const smoothed = addSpatialRateRecipe(graph, {
  events, populations, weights,
  scale: 100000,
  islandPolicy: 'own-rate'
});
${COMPILE_AND_ENCODE}
// smoothed.outputs.spatialRates: events per 100,000 people`,
    preview: {kind: 'classification', caption: 'Noisy rates pooled across neighbors.', seed: 405},
    related: ['excess-risk-recipe', 'spatial-empirical-bayes-rates', 'rate-cluster-map-recipe'],
    lensScenario: 'gpu-spatial-analysis.spatial-rate-recipe',
    reference: 'api/gpu-spatial-analysis/rate-mapping',
    maturity: 'stable'
  },
  {
    id: 'local-variability-recipe',
    symbol: 'addLocalVariabilityRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Local variability',
    summary:
      'Compares local association (Moran) with local dispersion (LOSH) on the same graph and mask.',
    explanation:
      'Separates places whose neighbors agree on average from places whose neighbors are erratic. Both statistics share one weights graph, values and mask. Corrections apply to the Moran family only; LOSH stays descriptive.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'weights',
        type: 'GPUSpatialWeights',
        required: true,
        description: 'Square CSR neighbor structure.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One value per row.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Spatial-autocorrelation parameter view.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero rows take part.'
      },
      {
        name: 'residualPower',
        type: '2 | 1 | undefined',
        description: 'Power of the LOSH residuals.'
      },
      {
        name: 'minimumNeighbors',
        type: 'number | undefined',
        description: 'Rows with fewer neighbors are not scored.'
      },
      {
        name: 'multipleTesting',
        type: 'GPUMultipleTestingMethod | undefined',
        description: 'Correction for the Moran p-values only.'
      },
      outputOverrideParameter
    ],
    outputs: [
      {
        name: 'outputs.losh',
        type: 'GraphDataView<"float32">',
        description: 'Local spatial heteroscedasticity.'
      },
      {name: 'outputs.localI', type: 'GraphDataView<"float32">', description: "Local Moran's I."},
      {
        name: 'outputs.zScores',
        type: 'GraphDataView<"float32">',
        description: 'Analytic Moran z-score.'
      },
      {
        name: 'outputs.quadrants',
        type: 'GraphDataView<"uint32">',
        description: 'Moran quadrant, 0 if not significant.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      },
      {
        name: 'inference',
        type: 'GPUInferenceMetadata',
        description: 'How p-values and bins were produced, for legends.'
      }
    ],
    example: `import {addLocalVariabilityRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; weights, values, mask and parameters are graph views
const variability = addLocalVariabilityRecipe(graph, {
  weights, values, mask,
  parameters: autocorrelationParameters.importToGraph(graph),
  multipleTesting: 'benjamini-hochberg'
});
${COMPILE_AND_ENCODE}
// variability.outputs.losh next to variability.outputs.quadrants`,
    preview: {kind: 'hotspots', caption: 'Calm clusters versus erratic neighborhoods.', seed: 406},
    related: ['local-spatial-heteroscedasticity', 'local-morans-i', 'local-permutation-test'],
    lensScenario: 'gpu-spatial-analysis.local-variability-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'quantile-lisa',
    symbol: 'GPUQuantileLISA',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Quantile LISA',
    summary: 'Finds clusters of one chosen quantile class with conditional local join counts.',
    explanation:
      'Tests whether members of a selected quantile class cluster together: `status.complete = 1` certifies every eligible row in a nonempty, failure-free analysis, and `status.ineligibleCount` counts analysis rows untested by design (nonmembers and zero joins). Use `tested = 1` to identify individual rows with inference. Zero `overflow` only clears the local neighbor-limit flag.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['find-patterns', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One value per row.'
      },
      {
        name: 'weights',
        type: 'GPUSpatialWeights | GPUChunkedSpatialWeights',
        required: true,
        description: 'Square CSR neighbor structure.'
      },
      {
        name: 'quantileParameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Resident [k, q]: class count and selected class, 1-based.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Permutation parameters from getGPUPermutationParameterValues.'
      },
      {
        name: 'maximumPermutations',
        type: 'number',
        required: true,
        description: 'Compile-time cap on permutations.'
      },
      {
        name: 'maximumNeighbors',
        type: 'number | undefined',
        default: '32',
        description: 'Neighbors considered per row, at most 64.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero rows take part.'
      },
      {
        name: 'output',
        type: 'GPUQuantileLISAOutput',
        required: true,
        description: 'Caller-owned result views.'
      }
    ],
    outputs: [
      {
        name: 'membership',
        type: 'GraphDataView<"uint32">',
        description: '1 where the row is in the selected class.'
      },
      {
        name: 'pseudoPValues',
        type: 'GraphDataView<"float32">',
        description: 'Permutation p-value per row.'
      },
      {
        name: 'tested',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional flag: 1 for each row the permutation test evaluated.'
      },
      {
        name: 'boundaries',
        type: 'GraphDataView<"float32">',
        description: 'Quantile class boundaries.'
      },
      {name: 'classes', type: 'GraphDataView<"uint32">', description: 'Cluster class per row.'},
      {
        name: 'status',
        type: '{overflow: GraphDataView<"uint32">, neighborOverflow?: GraphDataView<"uint32">, weightsOverflow?: GraphDataView<"uint32">, candidateOverflow?: GraphDataView<"uint32">, invalidInput?: GraphDataView<"uint32">, invalidCount?: GraphDataView<"uint32">, complete?: GraphDataView<"uint32">, ineligibleCount?: GraphDataView<"uint32">}',
        description:
          'Neighbor-limit flag, inherited loss, eligible-test certificate, exclusion count.'
      },
      {
        name: 'exceedances',
        type: 'GraphDataView<"uint32">',
        description: 'Permutation exceedance count per row.'
      },
      {
        name: 'validCount, invalidQuantile',
        type: 'GraphDataView<"uint32">, GraphDataView<"uint32">',
        description: 'Finite unmasked source rows; 1 when k or q is invalid.'
      }
    ],
    example: `import {GPUQuantileLISA} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; quantileParameters holds [k, q] as uint32
graph.add(new GPUQuantileLISA({
  values, weights,
  quantileParameters,
  parameters: permutationParameters.importToGraph(graph),
  maximumPermutations: 499,
  output: {
    membership, exceedances, pseudoPValues, boundaries, validCount, classes, invalidQuantile,
    tested, status: {overflow, complete, ineligibleCount}
  }
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'hotspots', caption: 'Top-quintile cells that cluster together.', seed: 407},
    related: ['local-morans-i', 'local-permutation-test', 'rate-cluster-map-recipe'],
    lensScenario: 'gpu-spatial-analysis.quantile-lisa',
    reference: 'api/gpu-spatial-analysis/quantile-lisa',
    maturity: 'stable'
  },
  {
    id: 'spatial-regression-recipe',
    symbol: 'addSpatialRegressionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Spatial regression',
    summary:
      'OLS, residual dependence tests and a lag-or-error decision, with residual local Moran.',
    explanation:
      "Fits a model and learn whether space still matters in its residuals. It runs OLS, spatial diagnostics, Anselin's decision rule and a residual local Moran; local fits (GWR) are optional. Change `settings` per frame without rebuilding.",
    dataTypes: {input: ['table', 'spatial-weights'], output: ['table']},
    useCases: ['model'],
    domains: ['spatial-statistics', 'demographics'],
    params: [
      {
        name: 'predictors',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Row-major row * predictorCount + column, no intercept.'
      },
      {
        name: 'response',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Response, one per row.'
      },
      {
        name: 'predictorCount',
        type: 'number',
        required: true,
        description: 'Number of predictor columns.'
      },
      {
        name: 'weights',
        type: 'GPUSpatialWeights',
        required: true,
        description: 'Square weights for diagnostics and residual Moran.'
      },
      {
        name: 'parameters',
        type: 'GPUParameterBuffer<"float32">',
        required: true,
        description: 'Autocorrelation parameter buffer the recipe fills.'
      },
      {
        name: 'settings',
        type: 'GPUSpatialAutocorrelationSettings | undefined',
        default: '{significanceLevel: 0.05}',
        description: 'Per-frame inference settings.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Zero excludes a row from the fit.'
      },
      {
        name: 'localFits',
        type: 'GPUSpatialRegressionLocalFitOptions | undefined',
        description: 'Geographically weighted local fits; skipped when absent.'
      }
    ],
    outputs: [
      {
        name: 'ols.coefficients',
        type: 'GraphDataView<"float32">',
        description: 'Fitted coefficients.'
      },
      {name: 'ols.residuals', type: 'GraphDataView<"float32">', description: 'Residual per row.'},
      {
        name: 'diagnostics.tests',
        type: 'GraphDataView<"float32">',
        description: 'LM lag, error and robust tests.'
      },
      {
        name: 'specification.decision',
        type: 'GraphDataView<"uint32">',
        description: '0 OLS, 1 lag, 2 error, 3 both, 4 unclear.'
      },
      {
        name: 'residualMoran.quadrants',
        type: 'GraphDataView<"uint32">',
        description: 'Residual cluster quadrant.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates, status, rowCount, inference, setSettings',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addSpatialRegressionRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; predictors are row-major, weights are square CSR
const regression = addSpatialRegressionRecipe(graph, {
  predictors, response, predictorCount: 3,
  weights,
  parameters: autocorrelationParameters, // GPUParameterBuffer, filled from settings
  settings: {significanceLevel: 0.05}
});
${COMPILE_AND_ENCODE}
// regression.specification.decision: which model the diagnostics point to`,
    preview: {kind: 'regression', caption: 'Fit, then check the residuals for pattern.', seed: 408},
    related: [
      'ordinary-least-squares',
      'spatial-regression-diagnostics',
      'geographically-weighted-regression',
      'local-morans-i'
    ],
    lensScenario: 'gpu-spatial-analysis.spatial-regression-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  // ------------------------------------------------------------ clustering, choropleth, change
  {
    id: 'cluster-and-outline-recipe',
    symbol: 'addClusterAndOutlineRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Cluster and outline',
    summary: 'DBSCAN clusters with per-cluster counts, hulls, area, perimeter and centroid.',
    explanation:
      'Use it to turn raw points into labeled blobs you can draw and measure. DBSCAN assigns labels, then each cluster gets a convex hull, or an alpha-shape outline that keeps holes. Planar only: project longitude and latitude first.',
    dataTypes: {input: ['points'], output: ['points', 'polygons', 'table']},
    useCases: ['find-patterns', 'measure'],
    domains: ['spatial-statistics', 'cartography'],
    params: [
      {
        name: 'points',
        type: 'GPUPointGeometryPort',
        required: true,
        description: 'Points in the coordinates of spatialContext.'
      },
      {
        name: 'clusteringParameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Bounds, epsilon and minimum points (getGPUDBSCANParameterValues).'
      },
      {
        name: 'gridSize',
        type: 'readonly [number, number]',
        required: true,
        description: 'Maximum neighbor-search lattice.'
      },
      {
        name: 'geometryParameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Parameters for the per-cluster geometry stage.'
      },
      {
        name: 'maximumClusterCount',
        type: 'number',
        required: true,
        description: 'Cluster capacity; labels at or above it are dropped.'
      },
      {
        name: 'maximumVerticesPerHull',
        type: 'number',
        required: true,
        description: 'Largest hull per cluster, at least 3.'
      },
      {
        name: 'hullCapacity',
        type: 'number',
        required: true,
        description: 'Capacity of the shared hull vertex list.'
      },
      {
        name: 'outline',
        type: '{kind: "convex"} | {kind: "alpha", maximumCircumradius}',
        default: "{kind: 'convex'}",
        description: 'Convex hull, or alpha shape that preserves holes.'
      }
    ],
    outputs: [
      {
        name: 'labels',
        type: 'GraphDataView<"uint32">',
        description: 'Cluster id per point, 0xffffffff for noise.'
      },
      {name: 'counts', type: 'GraphDataView<"uint32">', description: 'Points per cluster.'},
      {
        name: 'hullPositions',
        type: 'GraphDataView<"float32x2">',
        description: 'Hull vertices, with hullOffsets.'
      },
      {name: 'areas', type: 'GraphDataView<"float32">', description: 'Hull area per cluster.'},
      {
        name: 'centroids',
        type: 'GraphDataView<"float32x2">',
        description: 'Hull centroid per cluster.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates, status, spatialContext, maximumClusterCount, outlineType, clusterCount, bounds, meanCenters, hullVertexIndices, hullOffsets, hullCounts, perimeters',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addClusterAndOutlineRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; points is a GPUPointGeometryPort in planar coordinates
const clusters = addClusterAndOutlineRecipe(graph, {
  points,
  clusteringParameters, // getGPUDBSCANParameterValues({...})
  gridSize: [256, 256],
  geometryParameters,   // getGPUGeographicDistributionParameterValues({...})
  maximumClusterCount: 64,
  maximumVerticesPerHull: 128,
  hullCapacity: 64 * 128,
  outline: {kind: 'convex'}
});
${COMPILE_AND_ENCODE}
// clusters.labels, clusters.hullPositions, clusters.areas`,
    preview: {kind: 'point-clusters', caption: 'Dense groups found, then outlined.', seed: 409},
    related: ['dbscan-clustering', 'group-convex-hull', 'concave-hull', 'geometry-measures'],
    lensScenario: 'gpu-spatial-analysis.cluster-and-outline-recipe',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'points-in-polygons-choropleth-recipe',
    symbol: 'addPointsInPolygonsChoroplethRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Points-in-polygons choropleth',
    summary:
      'Counts or averages points per polygon, classifies the result and colors each polygon.',
    explanation:
      'Best for the classic choropleth: points to a statistic per polygon, class breaks, colors. The zonal back-end is the default; the group back-end keeps a row for empty polygons.',
    dataTypes: {input: ['points', 'polygons'], output: ['polygons', 'table']},
    useCases: ['summarize', 'classify'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'points',
        type: 'GPUPointGeometryPort',
        required: true,
        description: 'Points in spatialContext coordinates.'
      },
      {
        name: 'polygons',
        type: 'GPUChoroplethPolygons',
        required: true,
        description: 'Polygon features.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-point values for non-count statistics.'
      },
      {
        name: 'statistic',
        type: 'GPUChoroplethStatistic | undefined',
        description: 'Statistic to map; count by default.'
      },
      {
        name: 'backend',
        type: '"zonal" | "group" | undefined',
        description: 'Aggregation back-end.'
      },
      {
        name: 'color',
        type: 'GPUChoroplethColorOptions | undefined',
        description: 'Class breaks and colors; skipped when absent.'
      },
      {
        name: 'prepare',
        type: 'boolean | undefined',
        description: 'Prepare longitude/latitude polygons on the GPU first.'
      },
      spatialContextParameter
    ],
    outputs: [
      {name: 'counts', type: 'GraphDataView<"uint32">', description: 'Points per polygon.'},
      {
        name: 'featureValues',
        type: 'GraphDataView<"float32"> | GraphDataView<"uint32">',
        description: 'Mapped statistic per polygon.'
      },
      {
        name: 'color.classIndices',
        type: 'GraphDataView<"uint32">',
        description: 'Class index per polygon.'
      },
      {
        name: 'color.colors',
        type: 'GraphDataView<"uint32">',
        description: 'Packed rgba8 per polygon.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, spatialContext, featureCount',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addPointsInPolygonsChoroplethRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; polygons use the GeoArrow four-level layout
const choropleth = addPointsInPolygonsChoroplethRecipe(graph, {
  points,
  polygons: {kind: 'polygons', positions, featureOffsets, polygonOffsets, ringOffsets,
    candidateCapacity: 65536},
  statistic: 'count',
  color: {classBreaksParameters, maximumClassCount: 5, colorScaleParameters, palette,
    maximumPaletteCount: 5}
});
${COMPILE_AND_ENCODE}
// choropleth.color.colors: one packed rgba8 per polygon, ready to draw`,
    preview: {
      kind: 'classification',
      caption: 'Points counted per polygon, colored by class.',
      seed: 410
    },
    related: ['point-in-polygon-join', 'zonal-distribution-recipe', 'cell-aggregation'],
    lensScenario: 'gpu-spatial-analysis.points-in-polygons-choropleth-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'period-comparison-recipe',
    symbol: 'addPeriodComparisonRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Period comparison',
    summary:
      'Compares two periods of events on grid cells and returns a classified, colored change map.',
    explanation:
      'Shows where activity rose or fell between two periods. Both periods are aggregated to the same cells, differenced, classified with your breaks and colored with a diverging ramp.',
    dataTypes: {input: ['points', 'cells'], output: ['cells', 'table']},
    useCases: ['detect-change', 'classify'],
    domains: ['urban', 'spatial-statistics'],
    params: [
      {
        name: 'family',
        type: 'GPUCellAggregationFamily',
        required: true,
        description: 'Cell family shared by both periods.'
      },
      {
        name: 'resolution',
        type: 'number',
        required: true,
        description: 'Cell resolution shared by both periods.'
      },
      {
        name: 'tableCapacity',
        type: 'number',
        required: true,
        description: 'Rows of each period cell table.'
      },
      {name: 'before', type: 'GPUPeriodRows', required: true, description: 'Earlier period rows.'},
      {name: 'after', type: 'GPUPeriodRows', required: true, description: 'Later period rows.'},
      {
        name: 'sumScale',
        type: 'number',
        default: '65536',
        description: 'One fixed-point scale shared by both aggregations and the comparison.'
      },
      {
        name: 'classBreaksParameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Class break settings view.'
      },
      {
        name: 'palette',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Packed rgba8 palette, usually diverging.'
      }
    ],
    moreRequired: ['maximumClassCount', 'colorScaleParameters', 'maximumPaletteCount'],
    outputs: [
      {
        name: 'comparison',
        type: 'GPUCellTableCompareOutput',
        description: 'Per-cell change in the union of cells.'
      },
      {
        name: 'classIndices',
        type: 'GraphDataView<"uint32">',
        description: 'Change class per cell.'
      },
      {name: 'colors', type: 'GraphDataView<"uint32">', description: 'Packed rgba8 per cell.'},
      {name: 'breaks', type: 'GraphDataView<"float32">', description: 'Class break values.'},
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, unionCapacity, before, after, mask, classCount',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addPeriodComparisonRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; each period is point positions to be aggregated to cells
const change = addPeriodComparisonRecipe(graph, {
  family: 'h3', resolution: 8, tableCapacity: 8192,
  before: {positions: positionsBefore},
  after: {positions: positionsAfter},
  classBreaksParameters, maximumClassCount: 5,
  palette, colorScaleParameters, maximumPaletteCount: 5
});
${COMPILE_AND_ENCODE}
// change.colors: diverging color per cell present in either period`,
    preview: {kind: 'cells', caption: 'Cells that gained or lost between periods.', seed: 411},
    related: ['cell-table-compare', 'cell-aggregation', 'hot-spot-analysis-recipe'],
    lensScenario: 'gpu-spatial-analysis.period-comparison-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'cell-flow-topology-recipe',
    symbol: 'addCellFlowTopologyRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Cell flow topology',
    summary:
      'Splits origin-destination flows into cell totals and flows between neighboring H3 cells.',
    explanation:
      'Shows which flows travel across shared cell borders. Totals use every pair; only actual neighbors become edges, with their shared boundary geometry. The original pair table is kept as is.',
    dataTypes: {input: ['cells', 'table'], output: ['network', 'cells']},
    useCases: ['summarize', 'relate'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'cells',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Distinct H3 cells (little-endian) at one resolution.'
      },
      {
        name: 'origins',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Origin row into cells, per pair.'
      },
      {
        name: 'destinations',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Destination row into cells, per pair.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Nonnegative finite flow per pair.'
      },
      idParameter,
      {
        name: 'output',
        type: 'Partial<GPUCellFlowTopologyOutput> | undefined',
        description: 'Caller-owned views to keep.'
      }
    ],
    outputs: [
      {
        name: 'outputs.outgoingTotals',
        type: 'GraphDataView<"float32">',
        description: 'Total flow leaving each cell.'
      },
      {
        name: 'outputs.incomingTotals',
        type: 'GraphDataView<"float32">',
        description: 'Total flow entering each cell.'
      },
      {
        name: 'outputs.neighboringCells',
        type: 'GraphDataView<"uint32x2">',
        description: 'Canonical neighbor cell pairs.'
      },
      {
        name: 'outputs.edgeFlows',
        type: 'GraphDataView<"float32">',
        description: 'Flow across each neighbor edge.'
      },
      {
        name: 'outputs.boundaries',
        type: 'GraphDataView<"float32x2">',
        description: 'Shared boundary vertices.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'pairTable',
        type: '{pairs, counts}',
        description: 'Origin and destination views per flow pair.'
      },
      {
        name: 'intermediates, status',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addCellFlowTopologyRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; cells are H3 indices as uint32x2 words
const topology = addCellFlowTopologyRecipe(graph, {
  cells,
  origins, destinations, // pair rows into cells
  values                 // flow per pair
});
${COMPILE_AND_ENCODE}
// topology.outputs.edgeFlows only counts pairs of neighboring cells`,
    preview: {kind: 'flows', caption: 'Flows between neighboring cells.', seed: 412},
    related: ['cell-topology', 'cell-aggregation', 'period-comparison-recipe'],
    lensScenario: 'gpu-spatial-analysis.cell-flow-topology-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  // ------------------------------------------------------------ zones, support and rasters
  {
    id: 'change-of-support-recipe',
    symbol: 'addChangeOfSupportRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Change of support',
    summary: 'Transfers values between two polygon zone systems by area overlap.',
    explanation:
      'Moves counts or rates from, say, tracts to school districts. Both systems are rasterized on a common grid, overlap areas drive areal interpolation, and a conservation check is returned. An optional `cellWeights` raster makes it dasymetric.',
    dataTypes: {input: ['polygons', 'raster'], output: ['polygons', 'table']},
    useCases: ['relate', 'summarize'],
    domains: ['demographics', 'urban'],
    params: [
      gridParameter,
      {
        name: 'source',
        type: 'GPUChangeOfSupportZones',
        required: true,
        description: 'Source zone system.'
      },
      {
        name: 'target',
        type: 'GPUChangeOfSupportZones',
        required: true,
        description: 'Target zone system.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Rasterization parameters from getGPUPolygonRasterizationParameterValues.'
      },
      {
        name: 'pairCapacity',
        type: 'number',
        required: true,
        description: 'Capacity of the overlap pair list.'
      },
      {
        name: 'sourceValues',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Source values, sourceZoneCount * columnCount, row-major.'
      },
      {
        name: 'cellWeights',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Dasymetric raster; area becomes weighted area.'
      },
      {
        name: 'categories',
        type: 'GPUArealCategories | undefined',
        description: 'Categorical shares of the sources per target.'
      }
    ],
    outputs: [
      {
        name: 'extensiveValues',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Totals (counts) per target zone.'
      },
      {
        name: 'intensiveValues',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Densities and rates per target zone.'
      },
      {
        name: 'areas',
        type: 'GraphDataView<"float32">',
        description: 'Overlap areas of the pair list.'
      },
      {
        name: 'sourceTransferredFractions',
        type: 'GraphDataView<"float32">',
        description: 'Share of each source that landed.'
      },
      {
        name: 'status',
        type: '{count, overflow}',
        description: 'Overflow, required count and invalid count.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates, spatialContext, sourceZoneCount, targetZoneCount, sourceZones, targetZones, extensiveWeights, intensiveWeights, sourceAreas',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addChangeOfSupportRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; zones are polygon layouts, grid is the shared raster grid
const transfer = addChangeOfSupportRecipe(graph, {
  grid,
  parameters: rasterizationParameters, // getGPUPolygonRasterizationParameterValues(grid)
  source: tracts,
  target: districts,
  pairCapacity: 1 << 18,
  sourceValues: tractPopulation,
  columnCount: 1
});
${COMPILE_AND_ENCODE}
// transfer.extensiveValues: population per district; transfer.status.overflow`,
    preview: {
      kind: 'polygon-overlay',
      caption: 'Values flow from one zoning to another.',
      seed: 413
    },
    related: ['dasymetric-redistribution-recipe', 'zonal-distribution-recipe', 'polygon-overlay'],
    lensScenario: 'gpu-spatial-analysis.change-of-support-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'dasymetric-redistribution-recipe',
    symbol: 'addDasymetricRedistributionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Dasymetric redistribution',
    summary:
      'Redistributes source totals to target zones using an ancillary raster, with a mass ledger.',
    explanation:
      'Best when a total must follow where people actually are, such as population following built-up land. Eligible cells receive weight from the ancillary band, each source total is spread over its cells, and the ledger shows what was left unallocated.',
    dataTypes: {input: ['polygons', 'raster'], output: ['polygons', 'table']},
    useCases: ['relate', 'summarize'],
    domains: ['demographics', 'urban'],
    params: [
      gridParameter,
      {
        name: 'source',
        type: '{kind, zones}',
        required: true,
        description: 'Source polygons with their rasterization.'
      },
      {
        name: 'sourceTotals',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Nonnegative extensive total per source feature.'
      },
      {
        name: 'targetZones',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Owner target zone per whole cell.'
      },
      {
        name: 'targetZoneCount',
        type: 'number',
        required: true,
        description: 'Number of target zones.'
      },
      {
        name: 'ancillary',
        type: 'GPURasterBufferBand',
        required: true,
        description: 'Calibrated nonnegative density or weight.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional eligibility mask.'
      },
      {
        name: 'pairCapacity',
        type: 'number',
        required: true,
        description: 'Capacity of the overlap pair list.'
      }
    ],
    outputs: [
      {
        name: 'outputs.targetTotals',
        type: 'GraphDataView<"float32">',
        description: 'Redistributed total per target zone.'
      },
      {
        name: 'outputs.sourceAllocatedTotals',
        type: 'GraphDataView<"float32">',
        description: 'Mass placed from each source.'
      },
      {
        name: 'outputs.sourceUnallocatedTotals',
        type: 'GraphDataView<"float32">',
        description: 'Mass that found no eligible cell.'
      },
      {
        name: 'outputs.sourceValidity',
        type: 'GraphDataView<"uint32">',
        description: 'Validity flag per source feature.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'Record<string, GraphDataView>',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addDasymetricRedistributionRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; ancillary is a calibrated raster band, e.g. built-up density
const redistribution = addDasymetricRedistributionRecipe(graph, {
  grid,
  // tractRasterization: {tupleCapacity, parameters}; parameters is packed with
  // getGPURasterFractionalCoverageParameterValues(grid)
  source: {kind: 'polygons', zones: tractPolygons, ...tractRasterization},
  sourceTotals: tractPopulation,
  targetZones: districtPerCell,
  targetZoneCount: districtCount,
  ancillary: builtUpDensity,
  pairCapacity: 1 << 18
});
${COMPILE_AND_ENCODE}
// redistribution.outputs.targetTotals, and the unallocated ledger beside it`,
    preview: {kind: 'density-surface', caption: 'Totals follow the ancillary surface.', seed: 414},
    related: ['change-of-support-recipe', 'zonal-distribution-recipe', 'exposure-by-zone-recipe'],
    lensScenario: 'gpu-spatial-analysis.dasymetric-redistribution-recipe',
    reference: 'api/gpu-spatial-analysis/dasymetric-redistribution',
    maturity: 'stable'
  },
  {
    id: 'zonal-distribution-recipe',
    symbol: 'addZonalDistributionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Zonal distribution',
    summary:
      'Gives each zone its median, mode, unique count and quantiles, from zone IDs or points in polygons.',
    explanation:
      'Describes the whole distribution of values inside each zone, not just the mean. Points are assigned to one owning feature; empty zones stay in the output with zero counts and NaN order statistics.',
    dataTypes: {input: ['points', 'polygons', 'table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      {
        name: 'source',
        type: 'GPUZonalDistributionSource',
        required: true,
        description: 'Dense zone IDs, or points joined to polygons.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Calibrated values aligned with zone rows or points.'
      },
      {
        name: 'probabilities',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-frame quantile probabilities in [0, 1].'
      },
      outputOverrideParameter
    ],
    outputs: [
      {
        name: 'outputs.zoneIds',
        type: 'GraphDataView<"uint32">',
        description: 'Zone ID per output row.'
      },
      {name: 'outputs.medians', type: 'GraphDataView<"float32">', description: 'Median per zone.'},
      {
        name: 'outputs.modes',
        type: 'GraphDataView<"float32">',
        description: 'Mode per zone; ties go to the lowest.'
      },
      {
        name: 'outputs.uniqueCounts',
        type: 'GraphDataView<"uint32">',
        description: 'Distinct values per zone.'
      },
      {
        name: 'outputs.quantiles',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'One column per probability.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext | undefined',
        description: 'Resolved coordinate space and metric.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates, status',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addZonalDistributionRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; zoneIds and values are aligned graph views
const distribution = addZonalDistributionRecipe(graph, {
  source: {kind: 'zones', zones: zoneIds, zoneCount: 40},
  values,
  probabilities, // e.g. [0.1, 0.5, 0.9]
  output: {medians, quantiles}
});
${COMPILE_AND_ENCODE}
// distribution.status.stages keeps grouping overflow and join status`,
    preview: {kind: 'histogram', caption: 'A distribution per zone, not a mean.', seed: 415},
    related: [
      'raster-zonal-distribution-recipe',
      'points-in-polygons-choropleth-recipe',
      'point-in-polygon-join'
    ],
    lensScenario: 'gpu-spatial-analysis.zonal-distribution-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'raster-zonal-distribution-recipe',
    symbol: 'addRasterZonalDistributionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Raster zonal distribution',
    summary:
      'Gives each zone the median, mode and quantiles of a raster band, after nodata and calibration.',
    explanation:
      'Best for elevation, canopy or temperature statistics per district. Native nodata and validity are resolved first, then scale and offset. Whole-cell and unweighted: fractional coverage does not weight the quantiles.',
    dataTypes: {input: ['raster', 'polygons'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      gridParameter,
      {
        name: 'input',
        type: 'GPURasterBufferBand',
        required: true,
        description: 'Raster band with native validity.'
      },
      {
        name: 'zones',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Whole-cell zone ID per cell.'
      },
      {name: 'zoneCount', type: 'number', required: true, description: 'Number of zones.'},
      {
        name: 'probabilities',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Per-frame quantile probabilities in [0, 1].'
      },
      outputOverrideParameter
    ],
    outputs: [
      {name: 'outputs.medians', type: 'GraphDataView<"float32">', description: 'Median per zone.'},
      {name: 'outputs.modes', type: 'GraphDataView<"float32">', description: 'Mode per zone.'},
      {
        name: 'outputs.validCounts',
        type: 'GraphDataView<"uint32">',
        description: 'Finite cells per zone.'
      },
      {
        name: 'outputs.quantiles',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'One column per probability.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext | undefined',
        description: 'Resolved coordinate space and metric.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addRasterZonalDistributionRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; elevationBand is a buffer-backed raster band
const distributions = addRasterZonalDistributionRecipe(graph, {
  grid,
  input: elevationBand,
  zones: zoneIds,
  zoneCount: administrativeAreaCount,
  probabilities: quantileProbabilities, // [0.1, 0.5, 0.9]
  output: {medians, quantiles}
});
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'histogram', caption: 'Elevation spread inside each zone.', seed: 416},
    related: [
      'zonal-distribution-recipe',
      'exposure-by-zone-recipe',
      'regional-raster-change-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.raster-zonal-distribution-recipe',
    reference: 'api/gpu-spatial-analysis/expansion-recipes',
    maturity: 'stable'
  },
  {
    id: 'exposure-by-zone-recipe',
    symbol: 'addExposureByZoneRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Exposure by zone',
    summary:
      'Sums the population at or above a hazard threshold per zone, with observed coverage kept apart.',
    explanation:
      'Best for flood, heat or smoke exposure by district. Missing hazard cells stay in the denominator and are reported as coverage, never as safe. The threshold is a live one-row view, so you can scrub it.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['demographics', 'remote-sensing'],
    params: [
      gridParameter,
      {
        name: 'hazard',
        type: 'GPURasterBufferBand',
        required: true,
        description: 'Hazard band; missing cells are unknown.'
      },
      {
        name: 'population',
        type: 'GPURasterBufferBand',
        required: true,
        description: 'Population count or density band.'
      },
      {
        name: 'weightMeaning',
        type: '"count" | "density"',
        required: true,
        description: 'Whether population is per cell or per area.'
      },
      {
        name: 'cellAreas',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Required for density populations.'
      },
      {
        name: 'zones',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Whole-cell zone ID per cell.'
      },
      {name: 'zoneCount', type: 'number', required: true, description: 'Number of zones.'},
      {
        name: 'threshold',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One-row hazard cutoff; values >= it are exposed.'
      }
    ],
    outputs: [
      {
        name: 'outputs.totalPopulation',
        type: 'GraphDataView<"float32">',
        description: 'Known population per zone.'
      },
      {
        name: 'outputs.exposedPopulation',
        type: 'GraphDataView<"float32">',
        description: 'Population at or above the cutoff.'
      },
      {
        name: 'outputs.coverage',
        type: 'GraphDataView<"float32">',
        description: 'Share of population with an observed hazard.'
      },
      {
        name: 'outputs.exposedShare',
        type: 'GraphDataView<"float32">',
        description: 'Exposed share among observed population.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'Record<string, GraphDataView>',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addExposureByZoneRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; hazard and population are aligned buffer bands
const exposure = addExposureByZoneRecipe(graph, {
  grid,
  hazard: floodDepthBand,
  population: populationBand,
  weightMeaning: 'count',
  zones: districtPerCell,
  zoneCount: districtCount,
  threshold: thresholdView // one float32 row, rewritten per frame
});
${COMPILE_AND_ENCODE}
// exposure.outputs.exposedShare beside exposure.outputs.coverage`,
    preview: {kind: 'raster', caption: 'Hazard cells above the cutoff, by zone.', seed: 417},
    related: [
      'raster-zonal-distribution-recipe',
      'regional-raster-change-recipe',
      'dasymetric-redistribution-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.exposure-by-zone-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'regional-raster-change-recipe',
    symbol: 'addRegionalRasterChangeRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Regional raster change',
    summary: 'Differences two raster periods over common support and summarizes change per zone.',
    explanation:
      'Best for greening, burn or land-cover change by district. The difference is after minus before on cells valid in both; changed area uses a live threshold, and coverage is reported separately.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['detect-change', 'summarize'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      gridParameter,
      {
        name: 'change',
        type: 'GPUChangeDetectionProps',
        required: true,
        description: 'Aligned, calibrated slices; missing samples are NaN.'
      },
      {
        name: 'zones',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Whole-cell zone ID per cell.'
      },
      {name: 'zoneCount', type: 'number', required: true, description: 'Number of zones.'},
      {
        name: 'cellAreas',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Positive finite area per cell.'
      },
      {
        name: 'threshold',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One-row absolute change threshold.'
      }
    ],
    outputs: [
      {
        name: 'outputs.difference',
        type: 'GraphDataView<"float32">',
        description: 'After minus before, per cell.'
      },
      {
        name: 'outputs.meanChanges',
        type: 'GraphDataView<"float32">',
        description: 'Unweighted mean difference per zone.'
      },
      {
        name: 'outputs.validCounts',
        type: 'GraphDataView<"uint32">',
        description: 'Finite comparisons per zone.'
      },
      {
        name: 'outputs.coverage',
        type: 'GraphDataView<"float32">',
        description: 'Share of zone area compared.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: '{ grid: GPURasterMetadata; zones: GraphDataView<"uint32">; }',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: '{count, overflow}',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addRegionalRasterChangeRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; before/after slices are aligned, calibrated, NaN for missing
const change = addRegionalRasterChangeRecipe(graph, {
  grid,
  change: {slices: ndviStack, sliceCount: 2, parameters: changeParameters},
  zones: districtPerCell,
  zoneCount: districtCount,
  cellAreas,
  threshold: thresholdView // absolute change, one float32 row
});
${COMPILE_AND_ENCODE}
// change.outputs.meanChanges per zone, change.outputs.coverage beside it`,
    preview: {kind: 'raster', caption: 'Per-cell difference, summed by region.', seed: 418},
    related: [
      'exposure-by-zone-recipe',
      'raster-zonal-distribution-recipe',
      'surface-preparation-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.regional-raster-change-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'surface-preparation-recipe',
    symbol: 'addSurfacePreparationRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Surface preparation',
    summary:
      'Fills nodata gaps in a continuous surface and optionally rank-filters it, keeping provenance.',
    explanation:
      'Repairs a DEM or temperature grid before slope, flow or interpolation. Fill takes the nearest donor or inverse-distance weighting within `maximumDistance` pixels, and original values are never overwritten. Masks say what was filled and filtered.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'hydrology'],
    params: [
      gridParameter,
      {
        name: 'input',
        type: 'GPURasterBufferBand',
        required: true,
        description: 'Continuous band with nodata gaps.'
      },
      {
        name: 'maximumDistance',
        type: 'number',
        required: true,
        description: 'Fill search distance in pixels, a positive integer.'
      },
      {
        name: 'method',
        type: '"nearest" | "inverse-distance" | "gdal-four-quadrant" | undefined',
        description: 'Donor selection for the fill.'
      },
      {
        name: 'filter',
        type: 'GPURasterRankFilterProps | "radius" | >',
        description: 'Optional rank filter after the fill.'
      },
      outputOverrideParameter
    ],
    outputs: [
      {name: 'outputs.values', type: 'GraphDataView<"float32">', description: 'Repaired surface.'},
      {
        name: 'outputs.originalValidity',
        type: 'GraphDataView<"uint32">',
        description: 'Which cells were valid at the start.'
      },
      {
        name: 'outputs.filled',
        type: 'GraphDataView<"uint32">',
        description: 'Cells whose value was interpolated.'
      },
      {
        name: 'outputs.unresolvedCount',
        type: 'GraphDataView<"uint32">',
        description: 'Gaps left after fill and filter.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      },
      {
        name: 'band',
        type: 'GPURasterBandMetadata<"float32">',
        description: 'Prepared band with its storage.'
      }
    ],
    example: `import {addSurfacePreparationRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; demBand is a buffer-backed float band with nodata
const prepared = addSurfacePreparationRecipe(graph, {
  grid,
  input: demBand,
  maximumDistance: 8,
  method: 'inverse-distance',
  filter: {quantile: 0.5, radius: 1} // 3 x 3 median
});
${COMPILE_AND_ENCODE}
// prepared.outputs.values, prepared.outputs.filled`,
    preview: {kind: 'terrain', caption: 'Gaps filled, original cells untouched.', seed: 419},
    related: [
      'drainage-network-recipe',
      'interpolation-diagnostics-recipe',
      'regional-raster-change-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.surface-preparation-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'interpolation-diagnostics-recipe',
    symbol: 'addInterpolationDiagnosticsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Interpolation diagnostics',
    summary:
      'Ordinary kriging plus leave-one-out error: bias, MAE, RMSE and standardized residuals.',
    explanation:
      'Shows not just a kriged surface but how far to trust it. Each sample is predicted from the others, residuals are summarized, and masked samples are excluded. You supply the variogram; nothing is fitted behind your back.',
    dataTypes: {input: ['points'], output: ['raster', 'table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics', 'remote-sensing'],
    params: [
      {
        name: 'kriging',
        type: 'Omit<GPUKrigingProps, "id" | "output">',
        required: true,
        description: 'Samples, values, variogram, neighborhood and target grid.'
      },
      idParameter,
      outputOverrideParameter
    ],
    outputs: [
      {name: 'outputs.values', type: 'GraphDataView<"float32">', description: 'Predicted surface.'},
      {
        name: 'outputs.variance',
        type: 'GraphDataView<"float32">',
        description: 'Kriging variance of the surface.'
      },
      {
        name: 'outputs.residuals',
        type: 'GraphDataView<"float32">',
        description: 'Leave-one-out residual per sample.'
      },
      {
        name: 'outputs.standardizedResiduals',
        type: 'GraphDataView<"float32">',
        description: 'Residual over kriging deviation.'
      },
      {
        name: 'outputs.rootMeanSquaredError',
        type: 'GraphDataView<"float32">',
        description: 'RMSE of the held-out predictions.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addInterpolationDiagnosticsRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; kriging takes the same inputs as GPUKriging; the variogram is packed in parameters
const interpolation = addInterpolationDiagnosticsRecipe(graph, {
  kriging: {positions: samplePositions, values: sampleValues, parameters: variogramParameters, grid, indexGridSize, indexBounds}
});
${COMPILE_AND_ENCODE}
// interpolation.outputs.values (surface), .bias and .rootMeanSquaredError (trust)`,
    preview: {kind: 'interpolation', caption: 'A kriged surface and its error budget.', seed: 420},
    related: [
      'surface-preparation-recipe',
      'spatial-cross-validation',
      'nested-interpolation-validation'
    ],
    lensScenario: 'gpu-spatial-analysis.interpolation-diagnostics-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'regression-kriging-recipe',
    symbol: 'addRegressionKrigingRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Regression kriging',
    summary: 'Predicts at query points with an OLS trend and local kriging of the residuals.',
    explanation:
      'Use matched predictor columns at samples and queries in one planar distance frame. The recipe fits one residual variogram and uses up to 32 neighbors. Reported point variance treats the fitted trend and covariance as fixed.',
    interpretation: {
      summary: 'Prediction combines the fitted OLS trend and the local residual correction.',
      cautions: [
        {text: 'Point variance excludes uncertainty in the estimated trend and variogram.'},
        {
          text: 'Empirical overflow invalidates the handoff. A failed covariance fit can use a zero residual process only for exact zero residuals or a certified single-predictor affine trend.'
        },
        {
          text: 'A zero mask or nonfinite sample data excludes a row. Use a shared distance-compatible planar coordinate frame.'
        },
        {
          text: 'Size the variogram grid in columns and rows and select 1–512 omnidirectional Matheron lag bins.'
        },
        {
          text: 'Model families are spherical, exponential, Gaussian, Matérn 3/2 and Matérn 5/2. Fit weighting is by pair count, unweighted or Cressie. Defaults are spherical and pair-count weighting.'
        },
        {
          text: 'Use 3–1024 candidate effective ranges (default 200) and 0–64 refinement iterations per round (default 32). Each query uses 1–32 nearest usable residuals (default 16), including samples outside calibration bounds.'
        }
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['table']},
    useCases: ['interpolate', 'model'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'At least predictorCount + 2 planar sample rows.'
      },
      {
        name: 'queries',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'At least one planar query in the same frame as the samples.'
      },
      {
        name: 'predictors',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Packed row-major sample predictors. OLS adds the intercept.'
      },
      {
        name: 'queryPredictors',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Packed row-major query predictors in the same column order.'
      },
      {
        name: 'observations',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'One response per sample.'
      },
      {
        name: 'predictorCount',
        type: 'number',
        required: true,
        description: '1–15 columns. Combined rows are below 2²⁴ and device limits apply.'
      },
      {
        name: 'covariance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Resident calibration bounds and cutoff packed with the variogram helper.'
      },
      {
        name: 'output',
        type: 'GPURegressionKrigingOutput',
        required: true,
        description: 'Caller-owned prediction, variance and validity, plus optional fit and code.'
      }
    ],
    moreRequired: ['gridSize', 'lagCount'],
    outputs: [
      {
        name: 'outputs.values',
        type: 'GraphDataView<"float32">',
        description: 'OLS trend and residual prediction summed per query, or NaN on failure.'
      },
      {
        name: 'outputs.variance',
        type: 'GraphDataView<"float32">',
        description: 'Residual point variance in squared response units, or NaN on failure.'
      },
      {
        name: 'outputs.validity',
        type: 'GraphDataView<"uint32">',
        description: '1 for a usable prediction and variance, otherwise 0.'
      },
      {
        name: 'outputs.fittedVariogram',
        type: 'GraphDataView<"float32x4">',
        description: 'Raw nugget, partial sill, effective range and weighted residual.'
      },
      {
        name: 'outputs.status.code',
        type: 'GraphDataView<"uint32">',
        description: '0 usable, 1 trend failure, 2 empirical overflow, 3 invalid covariance.'
      },
      {
        name: 'contributors',
        type: "GPURegressionKrigingRecipeResult['contributors']",
        description: 'Graph contributors in execution order.'
      },
      {
        name: 'intermediates',
        type: "GPURegressionKrigingRecipeResult['intermediates']",
        description: 'Graph-owned trend, residual and kriging stage views.'
      },
      {
        name: 'status.stages',
        type: 'GPURecipeStatusPort["stages"]',
        description: 'Raw stage diagnostics, including the affine roundoff fallback flag.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {getGPUVariogramParameterValues, GPU_VARIOGRAM_PARAMETER_LENGTH} from '@luma-contributors/analysis/dataframe-analysis';
import {addRegressionKrigingRecipe} from '${IMPORT_PATH}';

const calibration = new GPUParameterBuffer(device, {
  id: 'residual-variogram-parameters', format: 'float32', length: GPU_VARIOGRAM_PARAMETER_LENGTH
});
calibration.write(getGPUVariogramParameterValues({bounds: [0, 0, 400, 650], maximumDistance: 550}));

const fit = addRegressionKrigingRecipe(graph, {
  positions, queries, predictors, queryPredictors, observations: response,
  predictorCount: 2,
  covariance: calibration.importToGraph(graph),
  gridSize: [8, 8],
  lagCount: 12,
  neighborCount: 8,
  output: {values: prediction, variance, validity}
});
${COMPILE_AND_ENCODE}
// fit.outputs.variance is conditional on the fitted trend and covariance.`,
    preview: {
      kind: 'interpolation',
      caption: 'Predictions from four synthetic samples.',
      seed: 423
    },
    related: ['local-kriging', 'ordinary-least-squares', 'variogram-model-fit'],
    reference: 'api/gpu-spatial-analysis/interpolation-expansion',
    maturity: 'partial'
  },
  {
    id: 'drainage-network-recipe',
    symbol: 'addDrainageNetworkRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Drainage network',
    summary:
      'D8 flow, streams, stream order, watersheds and a stream-reach network from one terrain.',
    explanation:
      'Goes from a DEM to catchments and a drawable river network in one graph. Depression filling and flat resolution stay explicit flow options, and a live parameter sets the stream threshold. Add pour points to key catchments by outlet.',
    dataTypes: {input: ['terrain'], output: ['lines', 'raster', 'network']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      {
        name: 'flow',
        type: 'Omit<GPUTerrainFlowProps, "id" | "output" | "flowRouting">',
        required: true,
        description: 'Terrain flow inputs: grid, elevations, stream threshold.'
      },
      {
        name: 'pourPoints',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Outlet cell IDs; catchments are keyed by pour point.'
      },
      {
        name: 'maximumSteps',
        type: 'number | undefined',
        description: 'Bound on downstream tracing.'
      },
      {
        name: 'reachCapacity',
        type: 'number | undefined',
        default: 'cellCount',
        description: 'Capacity of the stream reach list.'
      },
      {
        name: 'vertexCapacity',
        type: 'number | undefined',
        default: '2 * cellCount',
        description: 'Capacity of the reach vertex list.'
      },
      idParameter
    ],
    outputs: [
      {
        name: 'outputs.flowDirections',
        type: 'GraphDataView<"uint32">',
        description: 'D8 direction per cell.'
      },
      {
        name: 'outputs.accumulation',
        type: 'GraphDataView<"float32">',
        description: 'Upstream cell count per cell.'
      },
      {
        name: 'outputs.streamOrder',
        type: 'GraphDataView<"uint32">',
        description: 'Strahler order of stream cells.'
      },
      {
        name: 'outputs.catchments',
        type: 'GraphDataView<"uint32">',
        description: 'Watershed label per cell.'
      },
      {
        name: 'outputs.network',
        type: 'GPUDrainageNetworkOutput',
        description: 'Reaches: source/target cells, vertices, lengths.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'Record<string, GraphDataView>',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {addDrainageNetworkRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; flow takes the GPUTerrainFlow inputs
const drainage = addDrainageNetworkRecipe(graph, {
  flow: {grid, elevation: filledDem, fillDepressions: true, maximumFillIterations: 64, parameters: flowParameters},
  pourPoints: outletCells
});
${COMPILE_AND_ENCODE}
// drainage.outputs.network: reach polylines you can draw directly
// drainage.outputs.catchments: watershed id per cell`,
    preview: {kind: 'flow-accumulation', caption: 'Water finds a river network.', seed: 421},
    related: ['surface-preparation-recipe', 'straight-line-catchments-recipe'],
    lensScenario: 'gpu-spatial-analysis.drainage-network-recipe',
    reference: EXPANSION_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'straight-line-catchments-recipe',
    symbol: 'addStraightLineCatchmentsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Straight-line catchments',
    summary:
      'Gives every raster cell its nearest facility, then summarizes a value raster per catchment.',
    explanation:
      'Best for fast service areas when routing is overkill: Voronoi-like zones on a raster, plus population or demand per zone. Distance is Euclidean and planar, so project first.',
    dataTypes: {input: ['points', 'raster'], output: ['raster', 'table']},
    useCases: ['route', 'summarize'],
    domains: ['urban', 'transport'],
    params: [
      gridParameter,
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Origin and cell size (getGPUDistanceFieldParameterValues).'
      },
      {
        name: 'facilities',
        type: 'GPUPointGeometryPort',
        required: true,
        description: 'Facility points; sourceIds are the zone IDs.'
      },
      {
        name: 'facilityCount',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Optional one-row active facility count.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32"> | GPURasterBand',
        required: true,
        description: 'Value raster summarized per catchment.'
      },
      {
        name: 'mode',
        type: 'GPUDistanceFieldMode | undefined',
        description: 'Distance-field algorithm.'
      },
      {
        name: 'sumOrder',
        type: 'GPURasterZonalStatisticsSumOrder | undefined',
        description: 'Zonal sum accumulation order.'
      },
      spatialContextParameter
    ],
    outputs: [
      {
        name: 'allocation',
        type: 'GraphDataView<"uint32">',
        description: 'Nearest facility zone per cell.'
      },
      {
        name: 'distances',
        type: 'GraphDataView<"float32">',
        description: 'Distance to that facility, in meters.'
      },
      {
        name: 'statistics',
        type: 'GPURasterZonalStatisticsOutput',
        description: 'Sum, mean and count per catchment.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort & { overflow: GPUStatusScalar; }',
        description: 'GPU status words; zero means complete.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Resolved coordinate space and metric.'
      }
    ],
    example: `import {addStraightLineCatchmentsRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; facilities is a GPUPointGeometryPort with sourceIds as zone IDs
const catchments = addStraightLineCatchmentsRecipe(graph, {
  grid,
  parameters: distanceFieldParameters, // getGPUDistanceFieldParameterValues({...})
  facilities,
  values: populationRaster
});
${COMPILE_AND_ENCODE}
// catchments.allocation: nearest facility per cell
// catchments.statistics: population per catchment`,
    preview: {kind: 'isochrones', caption: 'Each cell joins its nearest facility.', seed: 422},
    related: ['drainage-network-recipe', 'zonal-distribution-recipe', 'voronoi-diagram'],
    lensScenario: 'gpu-spatial-analysis.straight-line-catchments-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  // ------------------------------------------------------------ landscape ecology and equity
  {
    id: 'landscape-metrics-recipe',
    symbol: 'addLandscapeMetricsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Landscape metrics',
    summary:
      'Patch, class and landscape metrics from a labeled land-cover raster: area, perimeter, contagion.',
    explanation:
      'Quantifies habitat fragmentation as landscapemetrics does. Give it patch IDs and a class per patch; it returns area, perimeter, effective mesh size, cohesion, aggregation and contagion. Perimeter and background rules are explicit options.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['ecology'],
    params: [
      patchesParameter,
      patchClassesParameter,
      {name: 'width', type: 'number', required: true, description: 'Raster width in cells.'},
      {name: 'height', type: 'number', required: true, description: 'Raster height in cells.'},
      {
        name: 'classCount',
        type: 'number',
        required: true,
        description: 'Number of land-cover classes.'
      },
      cellSizeParameter,
      {
        name: 'connectivity',
        type: '4 | 8',
        required: true,
        description: 'Connectivity used to label patches; kept as provenance.'
      },
      {
        name: 'contagionWeighting',
        type: '"area" | "adjacency" | undefined',
        default: "'area'",
        description: 'Area-weighted, or landscapemetrics 2.2.1 joint adjacency.'
      }
    ],
    outputs: [
      {
        name: 'outputs.patchMetrics',
        type: 'GraphDataView<"float32">',
        description: '[area, perimeter, cellCount, sameClassSides] per patch.'
      },
      {
        name: 'outputs.classMetrics',
        type: 'GraphDataView<"float32">',
        description: '[area, perimeter sum, mesh size, cohesion] per class.'
      },
      {
        name: 'outputs.classAdjacency',
        type: 'GraphDataView<"uint32">',
        description: 'Class by class side counts.'
      },
      {
        name: 'outputs.landscape',
        type: 'GraphDataView<"float32">',
        description: '[contagion %, mesh size, valid area, class count].'
      },
      {
        name: 'inputStatus',
        type: 'GPURasterPatchLabelsStatus | undefined',
        description: 'Dense-label convergence, overflow and component count, when supplied.'
      },
      {
        name: 'provenance',
        type: 'Record<string, GraphDataView>',
        description: 'Stage ports that show how the result was built.'
      }
    ],
    example: `import {addLandscapeMetricsRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; patches are connected-component labels over the whole raster
const metrics = addLandscapeMetricsRecipe(graph, {
  patches, patchClasses,
  width: 512, height: 512,
  classCount: 6,
  cellSize: [30, 30],
  connectivity: 8,
  countBoundary: false
});
${COMPILE_AND_ENCODE}
// metrics.outputs.landscape: contagion, mesh size, valid area, class count`,
    preview: {kind: 'raster', caption: 'Patches of land cover, measured.', seed: 423},
    related: ['patch-proximity-recipe', 'resistance-connectivity-recipe', 'shape-descriptors'],
    lensScenario: 'gpu-spatial-analysis.landscape-metrics-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'patch-proximity-recipe',
    symbol: 'addPatchProximityRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Patch proximity',
    summary:
      'Core area, nearest same-class patch distance and a proximity index per habitat patch.',
    explanation:
      'Judges how isolated patches are and how much is interior habitat. Distances are exact between cell rectangles, and edge depth is physical. Background counts as a core barrier.',
    dataTypes: {input: ['raster'], output: ['table', 'raster']},
    useCases: ['measure'],
    domains: ['ecology'],
    params: [
      patchesParameter,
      patchClassesParameter,
      {name: 'width', type: 'number', required: true, description: 'Raster width in cells.'},
      {name: 'height', type: 'number', required: true, description: 'Raster height in cells.'},
      cellSizeParameter,
      {
        name: 'edgeDepth',
        type: 'number',
        required: true,
        description: 'Core cells lie deeper than this from the patch edge.'
      },
      {
        name: 'searchRadius',
        type: 'number',
        required: true,
        description: 'Radius for proximity neighbors, in cell units.'
      },
      {
        name: 'distanceModel',
        type: '"cell-boundary" | "cell-center" | undefined',
        default: "'cell-boundary'",
        description: 'Rectangle separation, or landscapemetrics center ENN.'
      }
    ],
    outputs: [
      {
        name: 'outputs.core',
        type: 'GraphDataView<"uint32">',
        description: 'Core-cell mask per cell.'
      },
      {
        name: 'outputs.distances',
        type: 'GraphDataView<"float32">',
        description: 'Pairwise patch boundary distances.'
      },
      {
        name: 'outputs.metrics',
        type: 'GraphDataView<"float32">',
        description: '[area, core area, nearest distance, proximity].'
      },
      {
        name: 'inputStatus',
        type: 'GPURasterPatchLabelsStatus | undefined',
        description: 'Dense-label convergence, overflow and component count, when supplied.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, GraphDataView>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'provenance',
        type: 'Record<string, GraphDataView>',
        description: 'Stage ports that show how the result was built.'
      }
    ],
    example: `import {addPatchProximityRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; patch labels cover the complete raster
const proximity = addPatchProximityRecipe(graph, {
  patches, patchClasses,
  width: 512, height: 512,
  cellSize: [30, 30],
  edgeDepth: 60,
  searchRadius: 500
});
${COMPILE_AND_ENCODE}
// proximity.outputs.metrics: one [area, coreArea, nearest, proximity] row per patch`,
    preview: {kind: 'raster', caption: 'Core habitat and nearest neighbors.', seed: 424},
    related: ['landscape-metrics-recipe', 'resistance-connectivity-recipe'],
    lensScenario: 'gpu-spatial-analysis.patch-proximity-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'cpu-pairwise-resistance',
    symbol: 'CPUPairwiseResistanceOperation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Focal-pair resistance',
    summary: 'Computes effective resistance between focal nodes of a conductance network on CPU.',
    explanation:
      'Use a caller-supplied network to measure connectivity across parallel routes. The CPU stage solves every pair in focal order and reports which resistances are certified.',
    interpretation: {
      summary:
        'Each result row refers to two focal vertex IDs. Read resistance where validity is one.',
      cautions: [
        {
          text: 'A disconnected pair has NaN resistance and zero validity. An unresolved pair can have a finite candidate with zero validity.'
        },
        {
          text: 'Uses 1–1,048,576 vertices, 0–2,097,152 edges and 2–32 focal rows. The product of pair count, iteration budget and edge-plus-vertex count is capped at 2^26.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['ecology'],
    params: [
      {
        name: 'edges',
        type: 'string',
        required: true,
        description: 'Named undirected uint32x2 edge vector.'
      },
      {
        name: 'conductances',
        type: 'string',
        required: true,
        description: 'Named float32 conductance per edge.'
      },
      {
        name: 'focalNodes',
        type: 'string',
        required: true,
        description: 'Named uint32 focal vertex vector in caller order.'
      },
      {
        name: 'edgeCount',
        type: 'number',
        required: true,
        description: 'Number of edge rows, up to 2,097,152.'
      },
      {
        name: 'focalCount',
        type: 'number',
        required: true,
        description: 'Number of focal rows, from 2 to 32.'
      },
      {
        name: 'vertexCount',
        type: 'number',
        required: true,
        description: 'Number of network vertices, from 1 to 1,048,576.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '256',
        description: 'Iteration budget per focal pair.'
      },
      {
        name: 'tolerance',
        type: 'number | undefined',
        default: '1e-5',
        description: 'Absolute current-balance tolerance strictly between zero and one.'
      }
    ],
    outputs: [
      {
        name: 'pairs',
        type: 'uint32x2',
        description: 'Vertex IDs in strict upper-triangle focal order.'
      },
      {
        name: 'resistance',
        type: 'float32',
        description: 'Resistance in inverse conductance units.'
      },
      {name: 'validity', type: 'uint32', description: 'One for a certified finite resistance.'},
      {
        name: 'status',
        type: 'PairwiseResistanceOperationProps["output"]["status"]',
        description: 'Names of complete, invalid, unresolved and iteration-limit uint32 scalars.'
      }
    ],
    example: `import {CPUPairwiseResistanceOperation} from '${IMPORT_PATH}';

// graph is a GPUGraph with named edge, conductance and focal inputs.
graph.add(new CPUPairwiseResistanceOperation({
  edges: 'edges',
  conductances: 'conductances',
  focalNodes: 'focalNodes',
  edgeCount: 4,
  focalCount: 3,
  vertexCount: 4,
  output: {
    pairs: 'pairs',
    resistance: 'resistance',
    validity: 'validity',
    status: {
      complete: 'complete',
      invalidCount: 'invalidCount',
      unresolvedCount: 'unresolvedCount',
      iterationLimitReached: 'iterationLimitReached'
    }
  }
}));`,
    preview: {kind: 'histogram', caption: 'Probe the certified resistance for each focal pair.'},
    related: ['cpu-resistance-connectivity', 'sparse-resistance-connectivity-recipe'],
    reference: 'api/gpu-spatial-analysis/landscape-ecology',
    maturity: 'partial'
  },
  {
    id: 'cpu-resistance-connectivity',
    symbol: 'CPUResistanceConnectivityOperation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Resistance connectivity on CPU',
    summary: 'Computes single-pair effective resistance, vertex voltages and edge currents on CPU.',
    explanation:
      'Inject one unit of current at the source and ground the sink. The CPU stage solves in float64, then checks current balance using the published float32 voltages.',
    interpretation: {
      summary: 'Use a convergence word of one to read a certified resistance and signed currents.',
      cautions: [
        {
          text: 'Reachable solves can retain candidate voltages when precision or iteration limits withhold certification.'
        },
        {
          text: 'Uses 2–1,048,576 vertices and 0–2,097,152 edges. Iteration budget times edge-plus-vertex count is capped at 2^26.'
        }
      ]
    },
    dataTypes: {input: ['network', 'table'], output: ['table']},
    useCases: ['route', 'model'],
    domains: ['ecology'],
    params: [
      {
        name: 'edges',
        type: 'string',
        required: true,
        description: 'Named undirected uint32x2 edge vector.'
      },
      {
        name: 'conductances',
        type: 'string',
        required: true,
        description: 'Named float32 conductance per edge.'
      },
      {
        name: 'edgeCount',
        type: 'number',
        required: true,
        description: 'Number of edge rows, up to 2,097,152.'
      },
      {
        name: 'vertexCount',
        type: 'number',
        required: true,
        description: 'Number of network vertices, from 2 to 1,048,576.'
      },
      {
        name: 'source',
        type: 'number',
        required: true,
        description: 'Vertex that injects unit current.'
      },
      {
        name: 'sink',
        type: 'number',
        required: true,
        description: 'Distinct grounded vertex that extracts unit current.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '256',
        description: 'Grounded conjugate gradient iteration budget.'
      },
      {
        name: 'tolerance',
        type: 'number | undefined',
        default: '1e-5',
        description: 'Positive finite absolute current-balance tolerance.'
      }
    ],
    outputs: [
      {name: 'potentials', type: 'float32', description: 'One candidate voltage per vertex.'},
      {
        name: 'currents',
        type: 'float32',
        description: 'Signed current per edge, masked when the solve is uncertified.'
      },
      {
        name: 'diagnostics',
        type: 'float32x4',
        description: 'Resistance, true residual, energy and recursive norm.'
      },
      {
        name: 'status',
        type: 'uint32x4',
        description: 'Converged word, iterations, source reachability and invalid-edge count.'
      }
    ],
    example: `import {CPUResistanceConnectivityOperation} from '${IMPORT_PATH}';

// graph is a GPUGraph with named edge and conductance inputs.
graph.add(new CPUResistanceConnectivityOperation({
  edges: 'edges',
  conductances: 'conductances',
  edgeCount: 4,
  vertexCount: 4,
  source: 0,
  sink: 3,
  output: {
    potentials: 'potentials',
    currents: 'currents',
    diagnostics: 'diagnostics',
    status: 'status'
  }
}));`,
    preview: {kind: 'network', caption: 'Probe the grounded network to read node voltages.'},
    related: ['cpu-pairwise-resistance', 'sparse-resistance-connectivity-recipe'],
    reference: 'api/gpu-spatial-analysis/landscape-ecology',
    maturity: 'partial'
  },
  {
    id: 'resistance-connectivity-recipe',
    symbol: 'addResistanceConnectivityRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Resistance connectivity',
    summary:
      'Circuit-theory effective resistance and current flow between two nodes of a small network.',
    explanation:
      'The deprecated recipe accepts bound GPU views or named mixed-graph ports. The GPU path uses the original float32 shader and the mixed path solves on CPU in float64. Both routes are limited to 256 vertices, 65,536 edges and 4,096 iterations.',
    dataTypes: {input: ['network'], output: ['network', 'table']},
    useCases: ['route', 'model'],
    domains: ['ecology'],
    params: [
      {
        name: 'edges',
        type: 'string',
        required: true,
        description: 'Named undirected uint32x2 edges, one row per branch.'
      },
      {
        name: 'conductances',
        type: 'string',
        required: true,
        description: 'Named float32 conductance per edge.'
      },
      {
        name: 'edgeCount',
        type: 'number',
        required: true,
        description: 'Number of edge rows, from 1 to 65,536.'
      },
      {
        name: 'vertexCount',
        type: 'number',
        required: true,
        description: 'Number of vertices, from 2 to 256.'
      },
      {
        name: 'source',
        type: 'number',
        required: true,
        description: 'Vertex that injects unit current.'
      },
      {
        name: 'sink',
        type: 'number',
        required: true,
        description: 'Distinct grounded vertex that extracts it.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '256',
        description: 'Iteration budget, up to 4,096.'
      },
      {
        name: 'tolerance',
        type: 'number | undefined',
        default: '1e-5',
        description: 'Positive finite absolute current-balance tolerance.'
      }
    ],
    outputs: [
      {
        name: 'outputs.potentials',
        type: 'string',
        description: 'Name of the float32 voltage vector.'
      },
      {
        name: 'outputs.currents',
        type: 'string',
        description: 'Name of the signed float32 edge-current vector.'
      },
      {
        name: 'outputs.diagnostics',
        type: 'string',
        description: 'Name of the float32x4 resistance and residual diagnostics.'
      },
      {
        name: 'status',
        type: 'string',
        description: 'Name of the uint32x4 status. The first word is one if converged.'
      },
      {
        name: 'provenance',
        type: 'CPUResistanceConnectivityRecipeResult["provenance"]',
        description: 'Input names, terminals and solver settings.'
      }
    ],
    example: `import {addResistanceConnectivityRecipe} from '${IMPORT_PATH}';

// graph is a GPUGraph with named edge and conductance inputs.
const connectivity = addResistanceConnectivityRecipe(graph, {
  edges: 'edges',
  conductances: 'conductances',
  edgeCount: 4,
  vertexCount: 4,
  source: 0,
  sink: 3,
  output: {
    potentials: 'potentials',
    currents: 'currents',
    diagnostics: 'diagnostics',
    status: 'status'
  }
});
// Request connectivity.outputs.diagnostics and connectivity.status when compiling.`,
    preview: {kind: 'network', caption: 'Current spreads over every path.', seed: 425},
    related: [
      'landscape-metrics-recipe',
      'patch-proximity-recipe',
      'sparse-resistance-connectivity-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.resistance-connectivity-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'partial'
  },
  {
    id: 'raster-resistance-connectivity-recipe',
    symbol: 'addRasterResistanceConnectivityRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Raster resistance connectivity',
    summary:
      'Circuit-theory current and effective resistance across a resistance raster, from a source cell to a ground cell.',
    explanation:
      "Turns a resistance raster into a circuit: every cell with data is a node and every neighbouring pair an edge, with conductance from the cells' mean resistance per ground length. No-data cells leave the circuit. Unit current flows from `source` to `sink`; the current map shows the corridors it uses.",
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['route', 'model'],
    domains: ['ecology'],
    params: [
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Raster grid: width, height and affine.'
      },
      {
        name: 'resistance',
        type: 'GPURasterBand',
        required: true,
        description: 'Resistance per cell; no-data cells are removed.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Grid georeference values, 8 float32.'
      },
      {
        name: 'source',
        type: 'number',
        required: true,
        description: 'Cell index (row * width + column) that injects unit current.'
      },
      {
        name: 'sink',
        type: 'number',
        required: true,
        description: 'Grounded cell index that extracts it.'
      },
      {
        name: 'neighborhood',
        type: '4 | 8 | undefined',
        default: '8',
        description: 'Rook or queen neighbours. Compile-time.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode | undefined',
        default: "'uniform'",
        description: 'Ground model for edge lengths. Compile-time.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '1024',
        description: 'Conjugate gradient iterations, 1 to 4096. Compile-time.'
      }
    ],
    outputs: [
      {
        name: 'outputs.potentials',
        type: 'GraphDataView<"float32">',
        description: 'Voltage per cell in the sink component; NaN elsewhere.'
      },
      {
        name: 'outputs.vertexCurrents',
        type: 'GraphDataView<"float32">',
        description: 'Current through each cell (the current map).'
      },
      {
        name: 'estimatedCommandNodeCount',
        type: 'number',
        description: 'Upper bound of the command nodes added.'
      },
      {
        name: 'outputs.diagnostics',
        type: 'GraphDataView<"float32x4">',
        description: '[effective resistance, true residual, energy, norm].'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32x4">',
        description: '[converged, iterations, reachable, invalidEdges].'
      },
      {
        name: 'provenance',
        type: 'Record<string, GraphDataView>',
        description: 'Stage ports that show how the result was built.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      }
    ],
    example: `import {
  addRasterResistanceConnectivityRecipe,
  getRasterResistanceConnectivityParameterValues
} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; resistance: GPURasterBand over a float32 buffer
// parameters.write(getRasterResistanceConnectivityParameterValues(grid))
const connectivity = addRasterResistanceConnectivityRecipe(graph, {
  grid, resistance, parameters,
  neighborhood: 8,
  source: 3 * grid.width + 2,
  sink: 20 * grid.width + 60,
  output: {potentials, vertexCurrents, diagnostics, solverStatus}
});
${COMPILE_AND_ENCODE}
// connectivity.outputs.vertexCurrents: where the current flows; diagnostics[0] is the effective resistance`,
    preview: {
      kind: 'raster',
      caption: 'Current funnels through the one gap in a barrier.',
      seed: 9241
    },
    related: [
      'resistance-connectivity-recipe',
      'sparse-resistance-connectivity-recipe',
      'landscape-metrics-recipe'
    ],
    reference: ECOLOGY_REFERENCE,
    maturity: 'partial'
  },
  {
    id: 'sparse-resistance-connectivity-recipe',
    symbol: 'addSparseResistanceConnectivityRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Sparse resistance connectivity',
    summary:
      'Circuit-theory effective resistance and current flow between two nodes of a large network.',
    explanation:
      'Measures connectivity through every path of a large sparse network, not just the best one. It solves a grounded Laplacian with Jacobi-preconditioned conjugate gradients and checks a GPU-side convergence certificate. Limited to 1,048,576 vertices and 2,097,152 edges.',
    dataTypes: {input: ['network'], output: ['network', 'table']},
    useCases: ['route', 'model'],
    domains: ['ecology'],
    params: [
      {
        name: 'edges',
        type: 'GraphDataView<"uint32x2">',
        required: true,
        description: 'Undirected edges, each listed once.'
      },
      {
        name: 'conductances',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Conductance per edge; zero is a barrier.'
      },
      {
        name: 'vertexCount',
        type: 'number',
        required: true,
        description: 'Number of vertices, 2 to 1,048,576.'
      },
      {
        name: 'source',
        type: 'number',
        required: true,
        description: 'Vertex that injects unit current.'
      },
      {
        name: 'sink',
        type: 'number',
        required: true,
        description: 'Grounded vertex that extracts it.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '1024',
        description: 'Conjugate gradient iterations, 1 to 4096. Compile-time.'
      },
      {
        name: 'tolerance',
        type: 'number | undefined',
        default: '1e-4',
        description: 'Maximum current-conservation residual.'
      },
      {
        name: 'connectivityIterations',
        type: 'number | undefined',
        default: '128',
        description: 'Label-propagation rounds, 1 to 1024. Compile-time.'
      }
    ],
    outputs: [
      {
        name: 'outputs.potentials',
        type: 'GraphDataView<"float32">',
        description: 'Voltage per vertex.'
      },
      {
        name: 'outputs.currents',
        type: 'GraphDataView<"float32">',
        description: 'Signed current per edge.'
      },
      {
        name: 'outputs.vertexCurrents',
        type: 'GraphDataView<"float32">',
        description: 'Current passing through each vertex.'
      },
      {
        name: 'outputs.diagnostics',
        type: 'GraphDataView<"float32x4">',
        description: '[effective resistance, true residual, energy, norm].'
      },
      {
        name: 'estimatedCommandNodeCount',
        type: 'number',
        description: 'Command nodes the recipe added to the graph.'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32x4">',
        description: '[converged, iterations, reachable, invalidEdges].'
      },
      {
        name: 'provenance',
        type: 'Record<string, GraphDataView>',
        description: 'Stage ports that show how the result was built.'
      }
    ],
    example: `import {addSparseResistanceConnectivityRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; conductance = 1 / resistance, each undirected edge once
const connectivity = addSparseResistanceConnectivityRecipe(graph, {
  edges, conductances,
  vertexCount: 1536,
  source: 0,
  sink: 1535,
  maximumIterations: 1024,
  tolerance: 1e-4
});
${COMPILE_AND_ENCODE}
// connectivity.outputs.diagnostics[0]: effective resistance; status[0] is 1 if converged`,
    preview: {
      kind: 'network',
      caption: 'Current spreads over every path of a large network.',
      seed: 426
    },
    related: [
      'resistance-connectivity-recipe',
      'landscape-metrics-recipe',
      'patch-proximity-recipe'
    ],
    reference: ECOLOGY_REFERENCE,
    maturity: 'partial'
  },
  {
    id: 'segregation-decomposition-recipe',
    symbol: 'addSegregationDecompositionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Segregation decomposition',
    summary:
      'Splits the change in the dissimilarity index into composition and spatial parts (Shapley).',
    explanation:
      'Tests whether segregation changed because the population mix changed or because people moved. Supply four common-support tables: baseline, composition-only, spatial-only and final. Each row holds a focal and a complement count.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'detect-change'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'populations',
        type: 'readonly GraphDataView<"float32x2">[]',
        required: true,
        description: 'Four tables: baseline, composition-only, spatial-only, final.'
      },
      {
        name: 'supportId',
        type: 'string',
        required: true,
        description: 'Names the shared boundary support.'
      },
      {
        name: 'counterfactualMethod',
        type: 'string',
        required: true,
        description: 'Records how the counterfactuals were made.'
      },
      {
        name: 'randomization',
        type: "GPUSegregationDecompositionProps['randomization']",
        description:
          'Optional: {replicates, seed} generates swaps; {replicates, swaps} supplies them.'
      },
      idParameter
    ],
    outputs: [
      {
        name: 'outputs.indices',
        type: 'GraphDataView<"float32">',
        description: 'Dissimilarity of each of the four tables.'
      },
      {
        name: 'outputs.decomposition',
        type: 'GraphDataView<"float32x4">',
        description: 'One row: total change, composition and spatial contributions, and residual.'
      },
      {
        name: 'outputs.validity',
        type: 'GraphDataView<"uint32">',
        description: 'Validity flags per input.'
      },
      {
        name: 'randomization',
        type: "ReturnType<typeof addSegregationDecompositionRecipe>['randomization']",
        description: 'Change per replicate; inference row with observed change, p-value and counts.'
      },
      {
        name: 'provenance',
        type: "ReturnType<typeof addSegregationDecompositionRecipe>['provenance']",
        description:
          'Support, counterfactual method, statistic, and generated seed or supplied swaps.'
      }
    ],
    example: `import {addSegregationDecompositionRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; each table is float32x2 [focal, complement] per unit
const decomposition = addSegregationDecompositionRecipe(graph, {
  populations: [baseline, compositionOnly, spatialOnly, final],
  supportId: 'tracts-2010',
  counterfactualMethod: 'composition'
});
${COMPILE_AND_ENCODE}
// decomposition.outputs.decomposition: how much of the change is mix versus place`,
    preview: {kind: 'histogram', caption: 'A change in segregation, split in two.', seed: 426},
    related: [
      'segregation-counterfactual-recipe',
      'segregation-indices',
      'population-support-alignment-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.segregation-decomposition-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'segregation-counterfactual-recipe',
    symbol: 'addSegregationCounterfactualRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Segregation counterfactual',
    summary:
      'Builds the composition-only and spatial-only counterfactual populations between two periods.',
    explanation:
      'Prepares the inputs of a decomposition without leaving the GPU. It replaces one factor at a time with PySAL empirical-CDF conventions, average-percentile ties included. At most 2048 units.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'detect-change'],
    domains: ['demographics', 'urban'],
    params: [
      {
        name: 'baseline',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Earlier [focal, complement] per unit.'
      },
      {
        name: 'final',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Later [focal, complement] per unit.'
      },
      {
        name: 'supportId',
        type: 'string',
        required: true,
        description: 'Names the shared boundary support.'
      },
      {
        name: 'method',
        type: '"composition" | "dual-composition" | "share"',
        required: true,
        description: 'Counterfactual convention, as in PySAL.'
      },
      idParameter
    ],
    outputs: [
      {
        name: 'outputs',
        type: 'ReturnType<typeof addSegregationCounterfactualRecipe>["outputs"]',
        description: 'Generated tables, dissimilarity indices, validity and Shapley components.'
      },
      {
        name: 'counterfactuals',
        type: 'ReturnType<typeof addSegregationCounterfactualRecipe>["counterfactuals"]',
        description: 'The same composition-only and spatial-only tables exposed by outputs.'
      },
      {
        name: 'status',
        type: 'ReturnType<typeof addSegregationCounterfactualRecipe>["status"]',
        description: 'Four scenario completeness words that alias dissimilarity validity.'
      },
      {
        name: 'contributors',
        type: 'GPUCommandNodeProducer<Parameters>[]',
        description: 'Counterfactual table generation followed by dissimilarity decomposition.'
      },
      {
        name: 'intermediates',
        type: '{}',
        description: 'Empty record.'
      },
      {
        name: 'provenance',
        type: 'ReturnType<typeof addSegregationCounterfactualRecipe>["provenance"]',
        description: 'Support ID, method, population views and quantile conventions.'
      },
      {
        name: 'randomization',
        type: 'undefined',
        description: 'Always undefined for this recipe.'
      }
    ],
    example: `import {addSegregationCounterfactualRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; baseline and final are float32x2 [focal, complement] per unit
const counterfactual = addSegregationCounterfactualRecipe(graph, {
  baseline, final,
  supportId: 'tracts-2010',
  method: 'composition'
});
// counterfactual.outputs includes the Shapley decomposition and both generated tables.
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'histogram', caption: 'Two what-if populations from two periods.', seed: 427},
    related: [
      'segregation-decomposition-recipe',
      'segregation-indices',
      'population-support-alignment-recipe'
    ],
    lensScenario: 'gpu-spatial-analysis.segregation-counterfactual-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'segregation-counterfactual-tables',
    symbol: 'GPUSegregationCounterfactualTables',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Segregation Counterfactual Tables',
    summary: 'Builds composition-only and spatial-only tables from two aligned populations.',
    explanation:
      'Maps average percentile ranks to interpolated quantiles in both directions. The GPU reference path uses two serial quadratic dispatches for 1–2,048 units. The CPU graph form uses float64 sorting and arithmetic and can pack chunked host inputs.',
    interpretation: {
      summary:
        'The tables map average percentile ranks to interpolated quantiles in both directions.',
      cautions: [
        {
          text: 'Each period must contain both groups on the same support, with counts and totals in the finite float32 range.'
        },
        {
          text: 'The GPU reference path uses two serial quadratic dispatches for 1–2,048 units. The CPU graph form uses float64 sorting and arithmetic and can pack chunked host inputs.'
        },
        {text: 'Share mode with zero mapped mass gives NaN for that column.'},
        {text: 'Composition can round small complements to zero.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'detect-change'],
    domains: ['urban', 'demographics', 'spatial-statistics'],
    params: [
      {
        name: 'baseline',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Baseline focal and complement counts on the chosen unit support.'
      },
      {
        name: 'final',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Final counts in the same row order.'
      },
      {
        name: 'method',
        type: 'SegregationCounterfactualMethod',
        required: true,
        description: 'Choose composition, dual-composition or share at construction.'
      }
    ],
    outputs: [
      {
        name: 'compositionOnly',
        type: "GraphDataView<'float32x2'>",
        description: 'Final composition mapped to the baseline unit ranks.'
      },
      {
        name: 'spatialOnly',
        type: "GraphDataView<'float32x2'>",
        description: 'Baseline composition mapped to the final unit ranks.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'Optional pair of words certifying finite, nonnegative counts in table order.'
      }
    ],
    example: `import {GPUSegregationCounterfactualTables} from '${IMPORT_PATH}';

// graph: GPUCommandGraph, with aligned input views and two caller-owned float32x2 output views.
graph.add(new GPUSegregationCounterfactualTables({
  baseline, final, method: 'composition',
  output: {compositionOnly, spatialOnly, validity}
}));`,
    preview: {
      kind: 'histogram',
      seed: 426,
      caption: 'Focal and complement counts in two generated tables for four synthetic units.'
    },
    related: [
      'segregation-counterfactual-recipe',
      'population-support-alignment-recipe',
      'segregation-change'
    ],
    reference: 'api/gpu-spatial-analysis/landscape-ecology',
    maturity: 'experimental'
  },
  {
    id: 'population-support-alignment-recipe',
    symbol: 'addPopulationSupportAlignmentRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Population support alignment',
    summary:
      'Aligns population tables by ID; matchedMask selects unique matches and named stages count incomplete support.',
    explanation:
      'Gather census rows by ID before comparing them in different orders. Missing or ambiguous targets receive NaN populations, alignmentCode and matchedMask = 0; pass matchedMask downstream to retain unique matches. Read the alignment stage for the whole-support certificate and the other status.stages for named diagnostic counts.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['demographics', 'data-engineering'],
    params: [
      {
        name: 'populations',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Source [focal, complement] rows.'
      },
      {
        name: 'sourceIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Stable ID of each source row.'
      },
      {
        name: 'targetIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'IDs in the order the output should have.'
      },
      idParameter
    ],
    outputs: [
      {
        name: 'outputs.populations',
        type: 'GraphDataView<"float32x2">',
        description: 'Rows reordered to the target IDs.'
      },
      {
        name: 'outputs.alignmentCode',
        type: 'GraphDataView<"uint32">',
        description: 'Diagnostic: 0 matched, 1 missing source, 2 ambiguous source or target.'
      },
      {
        name: 'outputs.matchedMask',
        type: 'GraphDataView<"uint32">',
        description: '1 for a unique ID match, otherwise 0; pass as a downstream mask.'
      },
      {
        name: 'status.stages[3].status.complete',
        type: 'GraphDataView<"uint32">',
        description: 'The alignment stage reports 1 for a one-to-one support match and 0 otherwise.'
      },
      {
        name: 'status.stages',
        type: 'readonly GPURecipeStageStatusPort[]',
        description: 'missing-targets, ambiguous-targets, excluded-sources: invalidCount per stage.'
      },
      {
        name: 'provenance.sourceIds, provenance.targetIds',
        type: 'GraphDataView<"uint32">',
        description: 'Original source/target ID views; provenance.alignment names the join.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer[]',
        description: 'Contributors declared on the graph.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, never>',
        description: 'Empty: no retained intermediate views.'
      }
    ],
    example: `import {addPopulationSupportAlignmentRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; ids are stable feature IDs, one per row
const aligned = addPopulationSupportAlignmentRecipe(graph, {
  populations: censusRows,
  sourceIds: censusIds,
  targetIds: boundaryIds
});
${COMPILE_AND_ENCODE}
// aligned.outputs.populations follows boundaryIds row for row.
// Pass aligned.outputs.matchedMask as the mask of downstream operators.
// For a one-to-one support match, require the 'alignment' stage's status.complete to be 1.
// The missing-targets, ambiguous-targets and excluded-sources stages expose status.invalidCount.`,
    preview: {kind: 'polygons', caption: 'Rows matched to units by ID.', seed: 428},
    related: [
      'segregation-counterfactual-recipe',
      'segregation-decomposition-recipe',
      'pair-gather'
    ],
    lensScenario: 'gpu-spatial-analysis.population-support-alignment-recipe',
    reference: ECOLOGY_REFERENCE,
    maturity: 'stable'
  },
  // ------------------------------------------------------------ trajectories
  {
    id: 'trajectory-resample',
    symbol: 'GPUTrajectoryResample',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory resample',
    summary: 'Resamples every track to a fixed number of evenly spaced samples.',
    explanation:
      'Use it to make tracks comparable: the dense input for similarity, k-means or smooth fixed-vertex trails. Samples are spaced uniformly by time, arc length or a shared clock.',
    dataTypes: {input: ['trajectories'], output: ['trajectories', 'lines']},
    useCases: ['transform'],
    domains: ['transport', 'urban'],
    params: [
      positionsParameter,
      trackOffsetsParameter,
      {
        name: 'sampleCount',
        type: 'number',
        required: true,
        description: 'Samples per track, at least 1.'
      },
      {
        name: 'spacing',
        type: 'GPUTrajectoryResampleSpacing | undefined',
        default: "'time'",
        description: "'time', 'arc-length' or 'clock'."
      },
      {
        name: 'timestamps',
        type: 'GraphDataView<"float32"> | GraphDataView<"uint32x2"> | undefined',
        description: 'Sample times, needed for time and clock spacing.'
      },
      {
        name: 'clock',
        type: 'GraphDataView<"uint32"> | GraphDataView<"float32"> | undefined',
        description: "Per-frame shared clock for spacing 'clock'."
      },
      spatialContextParameter,
      {
        name: 'output',
        type: 'GPUTrajectoryResampleOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'samples',
        type: 'GraphDataView<"float32x2">',
        description: 'trackCount * sampleCount positions.'
      },
      {
        name: 'sampleTimes',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Time of each sample.'
      },
      {
        name: 'sampleElevations',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Interpolated z per sample.'
      }
    ],
    example: `import {GPUTrajectoryResample} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; tracks are packed positions with a terminal-entry offsets view
graph.add(new GPUTrajectoryResample({
  positions, timestamps, trackOffsets,
  sampleCount: 32,
  spacing: 'arc-length',
  output: {samples, sampleTimes}
}));
${COMPILE_AND_ENCODE}
// samples: trackCount * 32 positions, row t * 32 + k`,
    preview: {kind: 'trajectories', caption: 'Uneven GPS fixes become even samples.', seed: 431},
    related: ['track-similarity', 'clock-encounters', 'trajectory-playhead', 'line-segmentize'],
    lensScenario: 'gpu-spatial-analysis.trajectory-resample',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-playhead',
    symbol: 'GPUTrajectoryPlayhead',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory playhead',
    summary: 'Interpolates every track at the current time: the live positions of a trips map.',
    explanation:
      'Animates thousands of vehicles from raw fixes with one scrub value. Each track is interpolated between its bracketing samples, with heading, speed and a status for gaps; inactive tracks can be compacted away.',
    dataTypes: {input: ['trajectories'], output: ['points']},
    useCases: ['interpolate', 'simulate'],
    domains: ['transport', 'urban'],
    params: [
      positionsParameter,
      timestampsParameter,
      trackOffsetsParameter,
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32"> | GraphDataView<"float32">',
        required: true,
        description: 'Per-frame [playhead, maximumGap] from the parameter helper.'
      },
      {
        name: 'elevations',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional z per sample.'
      },
      spatialContextParameter,
      {
        name: 'output',
        type: 'GPUTrajectoryPlayheadOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'currentPositions',
        type: 'GraphDataView<"float32x2">',
        description: 'Interpolated position per track.'
      },
      {
        name: 'headings',
        type: 'GraphDataView<"float32">',
        description: 'Direction of travel per track.'
      },
      {name: 'speeds', type: 'GraphDataView<"float32">', description: 'Speed per track.'},
      {
        name: 'trackStatus',
        type: 'GraphDataView<"uint32">',
        description: 'Active, before, after or gap.'
      },
      {
        name: 'activeTracks',
        type: 'GPUCompactOutput',
        description: 'Compacted IDs of tracks active now.'
      }
    ],
    example: `import {GPUTrajectoryPlayhead, getGPUTrajectoryPlayheadParameterValues}
  from '${IMPORT_PATH}';

// graph: GPUCommandGraph; playheadParameters is a GPUParameterBuffer of 4 float32
graph.add(new GPUTrajectoryPlayhead({
  positions, timestamps, trackOffsets,
  parameters: playheadParameters.importToGraph(graph),
  output: {currentPositions, headings, speeds, trackStatus}
}));
${COMPILE_AND_ENCODE.split('\n')[0]}
// every frame
playheadParameters.write(getGPUTrajectoryPlayheadParameterValues({playhead: 125.5, maximumGap: 60}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'trajectories', caption: 'One scrub value moves every vehicle.', seed: 432},
    related: ['trajectory-resample', 'trajectory-metrics', 'line-locate'],
    lensScenario: 'gpu-spatial-analysis.trajectory-playhead',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-metrics',
    symbol: 'GPUTrajectoryMetrics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory metrics',
    summary: 'Per-track length, duration, speed and acceleration, plus stop (dwell) detection.',
    explanation:
      'Profiles GPS tracks: how far, how fast, where they stopped and for how long. A stop is a run slower than a speed threshold for at least a minimum duration; both are live parameters.',
    dataTypes: {input: ['trajectories'], output: ['table', 'points']},
    useCases: ['measure', 'summarize'],
    domains: ['transport', 'urban'],
    params: [
      positionsParameter,
      timestampsParameter,
      trackOffsetsParameter,
      {
        name: 'parameters',
        type: 'GraphDataView<"float32"> | undefined',
        description: '[stopSpeedThreshold, stopMinimumDuration, 0, 0], per frame.'
      },
      spatialContextParameter,
      {
        name: 'timestampsLow',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional low parts for double-single timestamps.'
      },
      {
        name: 'output',
        type: 'GPUTrajectoryMetricsOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'trackLengths',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Path length per track.'
      },
      {
        name: 'averageSpeeds',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Mean speed per track.'
      },
      {
        name: 'trackStopCounts',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Stops per track.'
      },
      {
        name: 'stops',
        type: 'GPUTrajectoryStopOutput | undefined',
        description: 'Stop list: centroids, durations, rows.'
      }
    ],
    example: `import {GPUTrajectoryMetrics, getGPUTrajectoryMetricsParameterValues}
  from '${IMPORT_PATH}';

// graph: GPUCommandGraph; stopParameters is a GPUParameterBuffer of 4 float32
graph.add(new GPUTrajectoryMetrics({
  positions, timestamps, trackOffsets,
  parameters: stopParameters.importToGraph(graph),
  output: {
    trackLengths, averageSpeeds, maximumSpeeds, trackStopCounts,
    stops: {ids: stopTracks, status: {count, overflow}, startRows, endRows, centroids, durations}
  }
}));
stopParameters.write(getGPUTrajectoryMetricsParameterValues({stopSpeedThreshold: 0.5, stopMinimumDuration: 300}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'trajectories', caption: 'Tracks measured, stops flagged.', seed: 433},
    related: ['fleet-dwell-recipe', 'zone-events', 'trajectory-kalman'],
    lensScenario: 'gpu-spatial-analysis.trajectory-metrics',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-kalman',
    symbol: 'GPUTrajectoryKalman',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory Kalman filter',
    summary:
      'Smooths noisy GPS tracks with a constant-velocity Kalman filter and optional RTS smoother.',
    explanation:
      'Use it to denoise positions and estimate velocity while keeping the raw fixes. Tracks run in parallel; within a track the filter is sequential. Gaps give prediction-only steps, and status bits flag resets and invalid input.',
    dataTypes: {input: ['trajectories'], output: ['trajectories']},
    useCases: ['interpolate', 'model'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Projected planar observations.'
      },
      {
        name: 'timestamps',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Relative seconds, nondecreasing per track.'
      },
      {
        name: 'trackOffsets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Track offsets with one terminal entry.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Acceleration density, measurement variance, velocity variance, maximum gap.'
      },
      {
        name: 'covarianceMode',
        type: '"full" | "isotropic" | undefined',
        description: 'Isotropic by default; full takes a correlated covariance.'
      },
      {
        name: 'output',
        type: '{filteredState, filteredCovariance, status, smoothedState?}',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'filteredState',
        type: 'GraphDataView<"float32x4">',
        description: '[x, y, vx, vy] forward estimate.'
      },
      {
        name: 'smoothedState',
        type: 'GraphDataView<"float32x4"> | undefined',
        description: 'RTS smoothed [x, y, vx, vy].'
      },
      {
        name: 'filteredCovariance',
        type: 'GraphDataView<"float32x4">',
        description: 'Position and velocity variances.'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32">',
        description: 'Bits: 1 reset, 2 predicted, 4 invalid, 8 singular.'
      }
    ],
    example: `import {GPUTrajectoryKalman} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; timestamps are relative seconds (subtract a nearby epoch first)
graph.add(new GPUTrajectoryKalman({
  positions, timestamps, trackOffsets,
  parameters: kalmanParameters, // [accelerationDensity, measurementVariance, velocityVariance, maxGap]
  output: {filteredState, filteredCovariance, status, smoothedState, smoothedCovariance}
}));
${COMPILE_AND_ENCODE}
// smoothedState: [x, y, vx, vy] per observation`,
    preview: {kind: 'trajectories', caption: 'Jittery fixes, smoothed path.', seed: 434},
    related: ['trajectory-resample', 'trajectory-metrics', 'trajectory-restriction'],
    lensScenario: 'gpu-spatial-analysis.trajectory-kalman',
    reference: MOVEMENT_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-restriction',
    symbol: 'GPUTrajectoryRestriction',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory restriction',
    summary:
      'Clips tracks to a time window and a rectangle or polygon, returning exact inside intervals.',
    explanation:
      'Finds when each track was inside an area during a period (MobilityDB atTime and atGeometry). Movement is linearly interpolated, endpoint rules are explicit, and pairwise mode gives within-distance intervals for chosen track pairs.',
    dataTypes: {input: ['trajectories', 'polygons'], output: ['trajectories', 'table']},
    useCases: ['relate', 'transform'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Planar observations.'
      },
      {
        name: 'timestamps',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Finite relative timestamps.'
      },
      {
        name: 'trackOffsets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Track offsets with one terminal entry.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: '[minTime, maxTime, minX, minY, maxX, maxY, maxGap, ...ring].'
      },
      {
        name: 'timeBoundary',
        type: '"closed" | "open" | "left-closed" | "right-closed" | undefined',
        description: 'Whether window endpoints are included.'
      },
      {
        name: 'polygonRingVertexCounts',
        type: 'readonly number[] | undefined',
        description: 'Ring sizes for polygon restriction; at most 128 vertices.'
      },
      {
        name: 'pairwiseTracks',
        type: 'readonly (readonly [number, number])[] | undefined',
        description: 'Track pairs for within-distance intervals.'
      },
      {
        name: 'mergeIntervals',
        type: 'boolean | undefined',
        description: 'Merge touching intervals.'
      }
    ],
    outputs: [
      {
        name: 'intervals',
        type: 'GraphDataView<"float32x2">',
        description: '[start, end] slots; NaN where absent.'
      },
      {
        name: 'positions',
        type: 'GraphDataView<"float32x4">',
        description: 'Start and end point of each interval.'
      },
      {
        name: 'relationships',
        type: 'GraphDataView<"uint32x4">',
        description: 'Per track [ever, always, support, unknown].'
      },
      {
        name: 'compactIntervals',
        type: 'GraphDataView<"float32x2"> | undefined',
        description: 'Written intervals only.'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32">',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {GPUTrajectoryRestriction} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; parameters = [minTime, maxTime, minX, minY, maxX, maxY, maxGap]
graph.add(new GPUTrajectoryRestriction({
  positions, timestamps, trackOffsets,
  parameters: windowParameters,
  timeBoundary: 'left-closed',
  geometryBoundary: 'closed',
  mergeIntervals: true,
  output: {intervals, positions: intervalPositions, status, relationships}
}));
${COMPILE_AND_ENCODE}
// relationships: per track [ever inside, always inside, support rows, unknown rows]`,
    preview: {kind: 'trajectories', caption: 'Only the part inside the box and window.', seed: 435},
    related: ['zone-events', 'trajectory-kalman', 'line-clip-by-polygon'],
    lensScenario: 'gpu-spatial-analysis.trajectory-restriction',
    reference: MOVEMENT_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'zone-events',
    symbol: 'GPUZoneEvents',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Zone events',
    summary:
      'Detects when trajectories enter and leave polygon zones, with interpolated event times.',
    explanation:
      'Best for geofencing and visit logs: which vehicle crossed which boundary and when. Segment edges are matched through a BVH, so times are exact crossings, not nearest fixes. Dwell time and visit counts per track come out too.',
    dataTypes: {input: ['trajectories', 'polygons'], output: ['table']},
    useCases: ['relate', 'summarize'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'tracks',
        type: 'GPUPackedGeometryPort<GPUTrajectoryGeometryPort>',
        required: true,
        description: 'Trajectories: positions, timestamps, trackOffsets.'
      },
      {
        name: 'zones',
        type: 'GPUPolygonGeometryPort',
        required: true,
        description: 'Zone polygons in the four-level layout.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Maximum segment-edge bounding-box candidates.'
      },
      {
        name: 'trackEventCapacity',
        type: 'number',
        required: true,
        description: 'Events kept per track, at least 1.'
      },
      {
        name: 'leafCapacity',
        type: 'number | undefined',
        description: 'Power-of-two BVH leaf slots.'
      },
      {
        name: 'spatialSort',
        type: 'boolean | undefined',
        description: 'Morton-sort edges before the BVH build.'
      },
      spatialContextParameter,
      {
        name: 'output',
        type: 'GPUZoneEventsOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'events.ids',
        type: 'GPUCompactOutput',
        description: 'Compacted event list with count and overflow.'
      },
      {
        name: 'events.eventTimes',
        type: 'GraphDataView<"float32">',
        description: 'Interpolated crossing time.'
      },
      {name: 'events.eventTypes', type: 'GraphDataView<"uint32">', description: 'Enter or exit.'},
      {
        name: 'dwellTimes',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Time spent inside, per track and zone.'
      },
      {
        name: 'visitCounts',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Visit count per zone.'
      },
      {
        name: 'visitTable',
        type: 'GPUZoneVisitTableOutput | undefined',
        description: 'Optional sparse `(track, zone)` table of visits, dwell, first enter a'
      },
      {
        name: 'trackEventCounts',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Events per track.'
      },
      {
        name: 'status',
        type: 'GPUZoneEventsStatus | undefined',
        description: 'Scratch loss can invalidate dwell; track and final loss truncate crossings.'
      }
    ],
    example: `import {GPUZoneEvents} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; zones use the GeoArrow four-level polygon layout
graph.add(new GPUZoneEvents({
  tracks: {kind: 'trajectories', positions, timestamps, trackOffsets},
  zones: {kind: 'polygons', positions: zonePositions, featureOffsets, polygonOffsets, ringOffsets},
  candidateCapacity: 65536,
  trackEventCapacity: 16,
  output: {
    events: {ids, status: {count, overflow, candidateOverflow: eventCandidateOverflow}, eventZones, eventTypes, eventTimes},
    dwellTimes, visitCounts,
    status: {candidateOverflow: candidateScratchOverflow}
  }
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'trajectories', caption: 'Enter and exit moments on zone borders.', seed: 436},
    related: ['fleet-dwell-zone-events-recipe', 'trajectory-restriction', 'point-in-polygon-join'],
    lensScenario: 'gpu-spatial-analysis.zone-events',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'fleet-dwell-recipe',
    symbol: 'addFleetDwellRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Fleet dwell by zone',
    summary: 'Finds where vehicles stop and for how long, rolled up per zone.',
    explanation:
      'Finds depots, curbs and hot stops. Stops are detected from speed and duration, joined to zone polygons, then summed into one dense row per zone. Planar only: project longitude and latitude first.',
    dataTypes: {input: ['trajectories', 'polygons'], output: ['table', 'points']},
    useCases: ['summarize', 'find-patterns'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'trajectories',
        type: 'GPUFleetDwellTrajectories',
        required: true,
        description: 'Planar tracks.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Stop speed threshold and minimum duration.'
      },
      {
        name: 'stopCapacity',
        type: 'number',
        required: true,
        description: 'Capacity of the bounded stop list.'
      },
      {
        name: 'zones',
        type: 'GPUFleetDwellPolygonZones',
        required: true,
        description: 'Zones joined to stop centroids.'
      },
      {
        name: 'zoneCapacity',
        type: 'number | undefined',
        default: 'zone count',
        description: 'Rows of the per-zone table.'
      },
      spatialContextParameter,
      outputOverrideParameter
    ],
    outputs: [
      {
        name: 'stops.centroids',
        type: 'GraphDataView<"float32x2">',
        description: 'Where each stop happened.'
      },
      {name: 'stops.durations', type: 'GraphDataView<"float32">', description: 'Stop duration.'},
      {name: 'stopZones', type: 'GraphDataView<"uint32">', description: 'Zone of each stop.'},
      {
        name: 'table',
        type: 'GPUFleetDwellZoneTableViews',
        description: 'Per-zone rowCount of stops, with dwell sum, mean and maximum.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, spatialContext',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addFleetDwellRecipe, getGPUTrajectoryMetricsParameterValues}
  from '${IMPORT_PATH}';

// graph: GPUCommandGraph; zones are polygons whose sourceIds are stable zone IDs
const dwell = addFleetDwellRecipe(graph, {
  trajectories: {kind: 'trajectories', positions, timestamps, trackOffsets},
  parameters: stopParameters.importToGraph(graph), // speed threshold, minimum duration
  stopCapacity: 4096,
  zones
});
${COMPILE_AND_ENCODE}
// dwell.table: dwell per zone; dwell.stops: every stop with its zone`,
    preview: {kind: 'trajectories', caption: 'Stops gather in a few zones.', seed: 437},
    related: ['fleet-dwell-zone-events-recipe', 'trajectory-metrics', 'point-in-polygon-join'],
    lensScenario: 'gpu-spatial-analysis.fleet-dwell-recipe',
    reference: RECIPES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'fleet-dwell-zone-events-recipe',
    symbol: 'addFleetDwellZoneEventsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Fleet dwell from zone events',
    summary: 'Enter and exit events per zone, dwell per track and zone, and a per-zone roll-up.',
    explanation:
      'Best when dwell should mean time inside a zone, not time stopped. It runs zone-event detection, then sums dwell into one dense row per zone. Planar only.',
    dataTypes: {input: ['trajectories', 'polygons'], output: ['table']},
    useCases: ['summarize', 'relate'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'trajectories',
        type: 'GPUFleetDwellZoneEventsTrajectories',
        required: true,
        description: 'Planar tracks: float32-relative or Int64 time; double-single unsupported.'
      },
      {
        name: 'zones',
        type: 'GPUPolygonGeometryPort',
        required: true,
        description: 'Zone polygons in the four-level layout.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Segment-edge candidate scratch rows.'
      },
      {
        name: 'trackEventCapacity',
        type: 'number',
        required: true,
        description: 'Events kept per track.'
      },
      {name: 'eventCapacity', type: 'number | undefined', description: 'Rows of the event list.'},
      spatialContextParameter,
      outputOverrideParameter,
      idParameter
    ],
    outputs: [
      {
        name: 'events.times',
        type: 'GraphDataView<"float32">',
        description: 'Crossing time of each event.'
      },
      {name: 'events.types', type: 'GraphDataView<"uint32">', description: 'Enter or exit.'},
      {
        name: 'dwellTimes',
        type: 'GraphDataView<"float32">',
        description: 'Time inside, per track and zone.'
      },
      {
        name: 'table',
        type: 'GPUFleetDwellZoneTableViews',
        description: 'Per-zone rowCount of visiting tracks, with dwell sum, mean and maximum.'
      },
      {
        name: 'contributors',
        type: 'readonly GPUCommandNodeProducer<never>[]',
        description: 'Graph nodes the recipe added, in execution order.'
      },
      {
        name: 'outputs',
        type: 'Record<string, unknown>',
        description: 'Named terminal outputs; keep them by passing `output`.'
      },
      {
        name: 'intermediates',
        type: 'Record<string, unknown>',
        description: 'Named stage ports; graph-owned, not for readback.'
      },
      {
        name: 'status, spatialContext, visitCounts, trackEventCounts',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {addFleetDwellZoneEventsRecipe} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; float32-relative or Int64 timestamps, plus the same zones as the stops variant
const dwell = addFleetDwellZoneEventsRecipe(graph, {
  trajectories: {kind: 'trajectories', positions, timestamps, trackOffsets},
  zones,
  candidateCapacity: 65536,
  trackEventCapacity: 16
});
${COMPILE_AND_ENCODE}
// dwell.table: visits and dwell per zone; dwell.events: each enter and exit`,
    preview: {kind: 'trajectories', caption: 'Time inside each zone, from crossings.', seed: 438},
    related: ['fleet-dwell-recipe', 'zone-events', 'trajectory-metrics'],
    lensScenario: 'gpu-spatial-analysis.fleet-dwell-zone-events-recipe',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-encounters',
    symbol: 'GPUTrajectoryEncounters',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory encounters',
    summary: 'Finds pairs of tracks within a distance of each other in the same time bucket.',
    explanation:
      'Best for contact tracing, convoys and near-misses on tracks already resampled to one clock. A grid hashes each bucket, so cost scales with hits, not with all pairs. The pair list is bounded and reports overflow.',
    dataTypes: {input: ['trajectories'], output: ['table']},
    useCases: ['relate', 'find-patterns'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'samples',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Dense trackCount * bucketCount positions.'
      },
      {name: 'trackCount', type: 'number', required: true, description: 'Number of tracks.'},
      {name: 'bucketCount', type: 'number', required: true, description: 'Time buckets per track.'},
      {
        name: 'distance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame encounter distance, one row.'
      },
      {
        name: 'cellSize',
        type: 'number',
        required: true,
        description: 'Compile-time grid cell width.'
      },
      {
        name: 'bounds',
        type: 'readonly [number, number, number, number]',
        required: true,
        description: 'Domain [minX, minY, maxX, maxY].'
      },
      {
        name: 'hitCapacity',
        type: 'number',
        required: true,
        description: 'Maximum (track, partner, bucket) hits.'
      },
      {
        name: 'output',
        type: 'GPUTrajectoryEncounterOutput',
        required: true,
        description: 'Caller-owned pair list and status.'
      }
    ],
    outputs: [
      {
        name: 'pairs',
        type: 'GPUTrajectoryEncounterPairs',
        description: 'Pairs with partners, minimumDistances, firstBuckets.'
      },
      {
        name: 'hits',
        type: 'NonNullable<GPUTrajectoryEncounterOutput["hits"]>',
        description: 'Optional per-bucket track pairs with independent loss and coverage status.'
      },
      {
        name: 'status',
        type: '{ candidateOverflow: GraphDataView<"uint32">; }',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {GPUTrajectoryEncounters} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; samples come from GPUTrajectoryResample on a shared clock
graph.add(new GPUTrajectoryEncounters({
  samples, trackCount: 1000, bucketCount: 96,
  distance, cellSize: 50, bounds: [0, 0, 1000, 1000],
  hitCapacity: 1 << 16,
  output: {
    pairs: {ids, status: {count, overflow}, partners, firstBuckets, minimumDistances},
    status: {candidateOverflow}
  }
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'trajectories', caption: 'Tracks that came close together.', seed: 439},
    related: [
      'clock-encounters',
      'trajectory-closest-approach',
      'track-similarity',
      'trajectory-resample'
    ],
    lensScenario: 'gpu-spatial-analysis.trajectory-encounters',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-convoys',
    symbol: 'GPUTrajectoryConvoys',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Consecutive-bucket convoy groups',
    summary:
      'Finds density-connected groups of tracks that persist across consecutive encounter buckets.',
    explanation:
      'Use per-bucket encounter edges to find persistent co-movement on a shared clock. Border tracks join the adjacent core component with the lowest core track row. A missing bucket breaks continuity.',
    interpretation: {
      summary: 'Each row gives an inclusive bucket span and a bit mask of original track rows.',
      cautions: [
        {
          text: 'Candidate loss suppresses all rows. Solver exhaustion can return provisional rows.'
        },
        {text: 'Certification requires complete source hits, convergence and enough output slots.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['find-patterns', 'relate'],
    domains: ['transport', 'urban'],
    params: [
      idParameter,
      {
        name: 'edges',
        type: 'GPUTrajectoryConvoyEdges',
        required: true,
        description: 'Packed endpoints and buckets, up to 1,048,576 rows, with source status.'
      },
      {
        name: 'trackCount',
        type: 'number',
        required: true,
        description: 'Original track rows, from 2 to 32.'
      },
      {
        name: 'bucketCount',
        type: 'number',
        required: true,
        description: 'Shared clock size, from 1 to 64. Preserve gaps in the bucket indices.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Per-frame minimum group size (2–32) and consecutive buckets (1–64).'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: 'min(trackCount + 1, 32)',
        description: 'Weak-component budget of 1–497 rounds. Device and graph budgets apply.'
      },
      {
        name: 'output',
        type: 'GPUTrajectoryConvoyOutput',
        required: true,
        description: 'Equal column capacities up to trackCount × bucketCount², plus status.'
      }
    ],
    outputs: [
      {name: 'ids', type: 'uint32', description: 'Lowest original track row in each convoy.'},
      {
        name: 'firstBuckets, lastBuckets',
        type: 'uint32',
        description: 'Inclusive endpoints on the original bucket clock.'
      },
      {name: 'memberMasks', type: 'uint32', description: 'Bit n marks original track row n.'},
      {
        name: 'status',
        type: 'GPUTrajectoryConvoyOutput["status"]',
        description: 'Live and required counts, loss, iteration evidence and completeness.'
      }
    ],
    example: `import {
  GPUTrajectoryConvoys,
  getGPUTrajectoryConvoyParameterValues
} from '${IMPORT_PATH}';

// hits: the output.hits views supplied to the encounter contributor
// parameterBuffer: backing buffer of the two-word uint32 parameters view
parameterBuffer.write(getGPUTrajectoryConvoyParameterValues({
  minimumGroupSize: 3, minimumBucketCount: 2
}));
graph.add(new GPUTrajectoryConvoys({
  edges: hits, trackCount: 4, bucketCount: 6, parameters, output
}));
${COMPILE_AND_ENCODE}`,
    preview: {
      kind: 'trajectories',
      caption: 'Convoy spans over a split, a reunion and a gap.',
      seed: 439
    },
    related: ['trajectory-encounters', 'clock-encounters', 'trajectory-resample'],
    reference: LINES_REFERENCE,
    maturity: 'partial'
  },
  {
    id: 'clock-encounters',
    symbol: 'addClockEncounters',
    kind: 'function',
    importPath: IMPORT_PATH,
    title: 'Clock encounters',
    summary: 'Resamples all tracks onto one shared clock and finds encounters on it, in one call.',
    explanation:
      'Best when raw tracks have different timestamps and you want who met whom. It chains `GPUTrajectoryResample` on a clock and `GPUTrajectoryEncounters`. Clock start and step are per-frame values.',
    dataTypes: {input: ['trajectories'], output: ['table']},
    useCases: ['relate', 'find-patterns'],
    domains: ['transport', 'urban'],
    params: [
      positionsParameter,
      timestampsParameter,
      trackOffsetsParameter,
      {
        name: 'clock',
        type: 'GraphDataView<"uint32"> | GraphDataView<"float32">',
        required: true,
        description: 'Per-frame [start, step] of the shared clock.'
      },
      {
        name: 'bucketCount',
        type: 'number',
        required: true,
        description: 'Clock buckets: the dense table width.'
      },
      {
        name: 'distance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame encounter distance, one row.'
      },
      {
        name: 'cellSize',
        type: 'number',
        required: true,
        description: 'Compile-time grid cell width.'
      },
      {
        name: 'hitCapacity',
        type: 'number',
        required: true,
        description: 'Maximum (track, partner, bucket) hits.'
      }
    ],
    moreRequired: ['bounds'],
    outputs: [
      {
        name: 'samples',
        type: 'GraphDataView<"float32x2">',
        description: 'Dense shared-clock positions the encounters read.'
      },
      {
        name: 'bucketTimes',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Time of each bucket from the clock start.'
      },
      {
        name: 'resample',
        type: 'GPUTrajectoryResample',
        description: 'Shared-clock resample node that was added.'
      },
      {
        name: 'encounters',
        type: 'GPUTrajectoryEncounters',
        description: 'Encounter node that was added.'
      }
    ],
    example: `import {addClockEncounters, getGPUTrajectoryClockParameterValues} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; clockParameters is a GPUParameterBuffer of 4 float32
const encounters = addClockEncounters(graph, {
  positions, timestamps, trackOffsets,
  clock: clockParameters.importToGraph(graph),
  bucketCount: 96,
  distance, cellSize: 50, bounds: [0, 0, 1000, 1000],
  hitCapacity: 1 << 16,
  output: {pairs: {ids, status: {count, overflow}, partners, firstTimes}, status: {candidateOverflow}}
});
clockParameters.write(getGPUTrajectoryClockParameterValues({start: 0, step: 60}));
${COMPILE_AND_ENCODE}
// encounters.samples: the shared-clock table, handy to draw`,
    preview: {kind: 'trajectories', caption: 'Mixed timestamps, one clock, who met.', seed: 440},
    related: ['trajectory-encounters', 'trajectory-resample', 'trajectory-closest-approach'],
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'trajectory-closest-approach',
    symbol: 'GPUTrajectoryClosestApproach',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Trajectory closest approach',
    summary:
      'Encounters between raw tracks tested on continuous segments: when and how close they came, with durations.',
    explanation:
      'Best when resampling would miss a brief pass. Tracks move linearly between fixes, a space-time grid prunes pairs, and each hit gets its closest time, minimum distance and duration within range. Same question as MobilityDB tdwithin and nearestApproachDistance.',
    dataTypes: {input: ['trajectories'], output: ['table']},
    useCases: ['relate', 'measure'],
    domains: ['transport', 'urban'],
    params: [
      positionsParameter,
      timestampsParameter,
      trackOffsetsParameter,
      {
        name: 'distance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Per-frame distance in position units.'
      },
      {
        name: 'cellSize',
        type: 'number',
        required: true,
        description: 'Spatial cell width of the space-time grid.'
      },
      {
        name: 'timeCellSize',
        type: 'number',
        required: true,
        description: 'Time cell length, in the declared timestamp unit.'
      },
      {
        name: 'entryCapacity',
        type: 'number',
        required: true,
        description: 'Maximum (cell, segment) entries.'
      },
      {
        name: 'hitCapacity',
        type: 'number',
        required: true,
        description: 'Maximum (segment, segment) hits.'
      }
    ],
    outputs: [
      {
        name: 'pairs',
        type: 'GPUTrajectoryClosestApproachPairs',
        description: 'Pairs with closestTimes, minimumDistances, durations.'
      },
      {
        name: 'status',
        type: '{count, overflow}',
        description: 'GPU status words; zero means complete.'
      }
    ],
    example: `import {GPUTrajectoryClosestApproach} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; raw tracks, no resampling needed
graph.add(new GPUTrajectoryClosestApproach({
  positions, timestamps, trackOffsets, distance,
  cellSize: 50, timeCellSize: 60,
  entryCapacity: 1 << 20, hitCapacity: 1 << 18,
  output: {
    pairs: {ids, status: {count, overflow}, partners, minimumDistances, closestTimes, firstTimes, durations},
    status: {entryOverflow, hitOverflow}
  }
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'trajectories', caption: 'Two paths, their closest moment.', seed: 441},
    related: ['trajectory-encounters', 'clock-encounters', 'track-similarity'],
    lensScenario: 'gpu-spatial-analysis.trajectory-closest-approach',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'track-similarity',
    symbol: 'GPUTrackSimilarity',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Track similarity',
    summary:
      'Hausdorff, Frechet, DTW, LCSS and maximum vertex distance between pairs of lines or boundaries.',
    explanation:
      'Compares routes: do these two trips follow the same path? You name the pairs (often from an encounter list) and pick the metrics through `output`. Dynamic programs are bounded by explicit vertex caps.',
    dataTypes: {input: ['lines', 'trajectories'], output: ['table']},
    useCases: ['measure', 'relate'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'linesA',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'First set of tracks: positions and lineOffsets.'
      },
      {
        name: 'linesB',
        type: 'GPULineGeometryPort | undefined',
        description: 'Second set; linesA when omitted.'
      },
      {
        name: 'pairA',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Track in the first set, per pair.'
      },
      {
        name: 'pairB',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Track in the second set, per pair.'
      },
      {
        name: 'densify',
        type: 'number | undefined',
        description: 'Densify fraction, as Shapely hausdorff_distance.'
      },
      {
        name: 'maximumFrechetVertexCount',
        type: 'number | undefined',
        description: 'Cap on the shorter track in the Frechet program.'
      },
      {
        name: 'dynamicTimeWarpingBandRadius',
        type: 'number | undefined',
        description: 'Sakoe-Chiba band radius for DTW.'
      },
      {
        name: 'output',
        type: 'GPUTrackSimilarityOutput',
        required: true,
        description: 'Caller-owned per-pair output views.'
      }
    ],
    outputs: [
      {
        name: 'hausdorff',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Hausdorff distance per pair.'
      },
      {
        name: 'frechet',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Discrete Frechet distance per pair.'
      },
      {
        name: 'dynamicTimeWarping',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'DTW cost per pair.'
      },
      {
        name: 'pairStatus',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Failure evidence per pair.'
      }
    ],
    example: `import {GPUTrackSimilarity} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; pairs come from an encounter list or any explicit index
graph.add(new GPUTrackSimilarity({
  linesA: {kind: 'lines', positions, lineOffsets},
  pairA: pairs.ids, pairB: pairs.partners,
  activePairCount: pairs.status.count,
  maximumFrechetVertexCount: 256,
  densify: 0.25,
  output: {hausdorff, frechet, maximumDistance, pairStatus}
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'lines', caption: 'How alike are two routes?', seed: 442},
    related: ['track-similarity-search', 'trajectory-resample', 'trajectory-encounters'],
    lensScenario: 'gpu-spatial-analysis.track-similarity',
    reference: LINES_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'track-similarity-search',
    symbol: 'GPUTrackSimilaritySearch',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Track similarity search',
    summary:
      'Finds the pairs within a distance threshold, pruning with lower bounds and returning the top k.',
    explanation:
      'Searches many candidate pairs for near-duplicate routes. Cheap endpoint bounds discard pairs first, survivors are compacted and only they run the dynamic program. Top-k is exact among the supplied candidates.',
    dataTypes: {input: ['lines', 'trajectories'], output: ['table']},
    useCases: ['index', 'relate'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'linesA',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'First set of tracks.'
      },
      {
        name: 'pairA',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Candidate track in the first set.'
      },
      {
        name: 'pairB',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Candidate track in the second set.'
      },
      {
        name: 'metric',
        type: '"dynamic-time-warping" | "frechet" | "longest-common-subsequence"',
        required: true,
        description: 'Distance measure.'
      },
      {
        name: 'threshold',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Maximum distance, or minimum LCSS similarity.'
      },
      {
        name: 'survivorCapacity',
        type: 'number | undefined',
        description: 'Bounds dynamic-program scratch after pruning.'
      },
      {name: 'topK', type: 'number | undefined', description: 'Keep the k best matches per query.'},
      {
        name: 'output',
        type: '{distance?, lowerBound?, matched, status}',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'distance',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Distance per pair; NaN if pruned.'
      },
      {
        name: 'lowerBound',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Endpoint lower bound per pair.'
      },
      {
        name: 'matched',
        type: 'GraphDataView<"uint32">',
        description: '1 where the pair meets the threshold.'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32">',
        description: '0 evaluated, 1 pruned, 2 invalid, 4 or 8 capacity.'
      }
    ],
    example: `import {GPUTrackSimilaritySearch} from '${IMPORT_PATH}';

// graph: GPUCommandGraph; candidate pairs are an explicit batch
graph.add(new GPUTrackSimilaritySearch({
  linesA: {kind: 'lines', positions, lineOffsets},
  pairA, pairB,
  metric: 'frechet',
  threshold,        // one float32 row, inclusive maximum distance
  survivorCapacity: 4096,
  topK: 5,
  output: {distance, lowerBound, matched, status}
}));
${COMPILE_AND_ENCODE}`,
    preview: {kind: 'lines', caption: 'Near-duplicate routes survive the cut.', seed: 443},
    related: ['track-similarity', 'trajectory-encounters', 'neighbor-search'],
    lensScenario: 'gpu-spatial-analysis.track-similarity-search',
    reference: MOVEMENT_REFERENCE,
    maturity: 'stable'
  }
];
