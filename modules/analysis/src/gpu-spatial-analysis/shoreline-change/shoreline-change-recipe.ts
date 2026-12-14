// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPULineGeometryFields} from '../../analysis-core/contracts/index';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  getRecipeDestinationKeys,
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPULinearReferencing} from '../linear-referencing/index';
import {GPUSegmentIntersection} from '../segment-intersection/index';
import {
  createBaselineSegmentFlagsNode,
  createCastTransectsNode,
  createCheckCrossingCoordinatesNode,
  createCrossingStatusNode,
  createInitializeCrossingsNode,
  createPublishCrossingsNode,
  createSelectCrossingsNode,
  createShorelineRatesNode
} from './shoreline-change-kernels';
import {
  GPU_SHORELINE_CHANGE_MAXIMUM_DATE_COUNT,
  GPU_SHORELINE_CHANGE_PARAMETER_LENGTH,
  SHORELINE_CHANGE_DEFAULT_ID
} from './shoreline-change-parameters';

// Four packed float32 words per transect row in position and rate kernel bindings.
const MAXIMUM_TRANSECT_COUNT = Math.floor(0xffffffff / 4);
// Dense crossing rows are addressed with uint32 indices in the selection and rate kernels.
const MAXIMUM_CROSSING_COUNT = 0xffffffff;
const SPATIAL_SUPPORT = {...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT, measure: 'distance'} as const;
const TEMPORAL_SUPPORT = {
  encodings: ['float32-relative'],
  units: ['second']
} as const satisfies GPUTemporalContextSupport;

/** Caller-owned shoreline change destinations. Every row is replaced on replay. */
export type GPUShorelineChangeOutput = {
  transects: GPULineGeometryFields & {
    /** One flag per query. Invalid transects have two NaN positions. */
    validity: GraphDataView<'uint32'>;
  };
  /** Signed distance from the baseline. Dense transect-major rows, NaN for missing crossings. */
  distances: GraphDataView<'float32'>;
  /** One for a resolved crossing, zero otherwise. Same shape as distances. */
  validity: GraphDataView<'uint32'>;
  /** Per transect: [EPR, EPRunc, EPR - EPRunc, EPR + EPRunc]. */
  endpointRate: GraphDataView<'float32x4'>;
  /** Per transect: [LRR, LCI half-width, LRR - LCI, LRR + LCI]. */
  regressionRate: GraphDataView<'float32x4'>;
  /** Number of selected crossings with a finite date, per transect. */
  validCount: GraphDataView<'uint32'>;
  status: {
    /**
     * One for usable casting parameters, with no capacity loss or unresolved retained crossings.
     * Zero clears all crossing and rate rows. Geometric transect validity is published separately.
     */
    complete: GraphDataView<'uint32'>;
    /** Optional caller-owned scalar for the baseline candidate retry size. */
    requiredCandidateCount?: GraphDataView<'uint32'>;
  };
};

/** Input views and caller-owned destinations for {@link addShorelineChangeRecipe}. */
export type GPUShorelineChangeRecipeProps = {
  /** Graph-wide prefix, default 'shoreline-change'. */
  id?: string;
  /** Native planar coordinates, in a common projected or local linear frame. */
  spatialContext?: GPUSpatialContext;
  /** Float32 relative seconds with a bigint epoch. Rates use a 365.25-day Julian year. */
  temporalContext: GPUTemporalContext;
  /** Directed linestrings. Vertex order determines which side is seaward. */
  baseline: GPULineGeometryFields;
  /**
   * Caller-supplied stations near the baseline. The nearest segment determines the anchor and
   * its tangent. For regularly spaced casts, supply equally spaced baseline stations.
   */
  queryPositions: GraphDataView<'float32x2'>;
  /** One uint32 application ID per query, retained as the transect axis. */
  transectIds: GraphDataView<'uint32'>;
  /** Maximum distance to snap to the baseline. One finite non-negative float32 row. */
  radius: GraphDataView<'float32'>;
  /** Optional power-of-two baseline BVH leaf capacity. The default covers all baseline vertices. */
  baselineLeafCapacity?: number;
  /** Capacity of the baseline point/segment candidate list, shared by the entire station batch. */
  baselineCandidateCapacity: number;
  /**
   * One feature per date row. With featureOffsets, each feature groups several linestring parts.
   * Without featureOffsets, each linestring is one feature.
   */
  shorelines: GPULineGeometryFields & {featureOffsets?: GraphDataView<'uint32'>};
  /** One date per feature, in input order. Nonfinite dates are skipped in the rates. */
  dates: GraphDataView<'float32'>;
  /** One positional uncertainty per feature, in coordinate units. Use NaN for unavailable. */
  positionalUncertainty: GraphDataView<'float32'>;
  /** Maximum retained segment pairs before selecting one crossing per date and transect. */
  pairCapacity: number;
  /** Packed by getGPUShorelineChangeParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Exact lengths: 2 vertices and 1 transect/fit row per query, and 1 crossing per query-date. */
  output: GPUShorelineChangeOutput;
};

/** The shoreline recipe's fixed outputs, station reference ports and stage diagnostics. */
export type GPUShorelineChangeRecipeResult = GPURecipeResult<
  GPUShorelineChangeOutput & {
    transects: GPUShorelineChangeOutput['transects'] & {
      kind: 'lines';
      sourceIds: GraphDataView<'uint32'>;
    };
    transectIds: GraphDataView<'uint32'>;
    dates: GraphDataView<'float32'>;
    temporalContext: GPUTemporalContext;
    status: {requiredCandidateCount: GraphDataView<'uint32'>};
  },
  {
    footPoints: GraphDataView<'float32x2'>;
    lineIndices: GraphDataView<'uint32'>;
    segmentIndices: GraphDataView<'uint32'>;
  }
>;

/**
 * Casts land-to-sea transects from baseline stations using GPULinearReferencing and intersects
 * dated shorelines using GPUSegmentIntersection. Signed distances are positive on the seaward
 * side, and the most seaward crossing wins. For a collinear overlap, use its seaward end.
 *
 * Estimates use finite dated crossings. Endpoint rate uses the oldest and newest successful
 * dates; equal endpoint dates select the lowest date row. OLS uses all successful observations,
 * including repeated timestamps as separate observations. EPR needs two distinct dates.
 * Regression needs temporal spread and at least three observations for both slope and interval.
 * Endpoint half-width is quadrature of supplied endpoint uncertainties divided by elapsed years.
 * A missing estimate is all NaN; a missing interval leaves the valid estimate in lane zero.
 *
 * View contents are per-frame. Shapes, capacities, and context metadata are compile-time.
 * Use local planar coordinates and time relative to a nearby epoch to preserve float32 precision.
 * Proper crossings whose normalized direction cross product has magnitude at most 2^-12 are
 * reported as unresolved. The regression interval requires the residual sum of squares to fit
 * in float32; if it overflows, the interval lanes remain NaN and the finite slope is retained.
 *
 * @see https://doi.org/10.3133/ofr20211091 USGS DSAS 5.1 user guide, sections 6.3 and 7.
 */
export function addShorelineChangeRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUShorelineChangeRecipeProps
): GPUShorelineChangeRecipeResult {
  return addPreparedRecipe(graph, props, declareShorelineChangeRecipe);
}

function declareShorelineChangeRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUShorelineChangeRecipeProps
): GPUShorelineChangeRecipeResult {
  const id = props.id ?? SHORELINE_CHANGE_DEFAULT_ID;
  const spatialContext = resolveGPUSpatialContext(id, props.spatialContext, SPATIAL_SUPPORT);
  validateRequirement(id, Boolean(props.temporalContext), 'temporalContext is required');
  const temporalContext = resolveGPUTemporalContext(id, props.temporalContext, TEMPORAL_SUPPORT);
  const {
    baseline,
    queryPositions,
    transectIds,
    radius,
    shorelines,
    dates,
    positionalUncertainty,
    parameters,
    baselineLeafCapacity,
    baselineCandidateCapacity,
    pairCapacity,
    output
  } = props;
  validateRequirement(id, Boolean(baseline), 'baseline is required');
  validateRequirement(id, Boolean(shorelines), 'shorelines is required');
  validateRequirement(id, Boolean(output?.transects), 'output.transects is required');
  validateRequirement(id, Boolean(output?.status), 'output.status is required');
  const {positions, lineOffsets, featureOffsets} = shorelines;
  const identity = {id, contributor: 'GPUShorelineChangeRecipe'};
  for (const [name, view, format] of [
    ['baseline.positions', baseline.positions, 'float32x2'],
    ['baseline.lineOffsets', baseline.lineOffsets, 'uint32'],
    ['queryPositions', queryPositions, 'float32x2'],
    ['shorelines.positions', positions, 'float32x2'],
    ['shorelines.lineOffsets', lineOffsets, 'uint32'],
    ['dates', dates, 'float32']
  ] as const) {
    validateSinglePackedView(view, [format], identity, name);
  }
  if (featureOffsets !== undefined) {
    validateSinglePackedView(featureOffsets, ['uint32'], identity, 'shorelines.featureOffsets');
  }
  const transectCount = queryPositions.length;
  const dateCount = dates.length;
  const crossingCount = transectCount * dateCount;
  validateCapacity(id, 'queryPositions rows', transectCount, 1, MAXIMUM_TRANSECT_COUNT);
  validateCapacity(id, 'dates rows', dateCount, 1, GPU_SHORELINE_CHANGE_MAXIMUM_DATE_COUNT);
  validateMaximumCount(id, 'queryPositions × dates rows', crossingCount, MAXIMUM_CROSSING_COUNT);
  validateCapacity(id, 'baseline.positions rows', baseline.positions.length, 2);
  validateCapacity(id, 'baseline.lineOffsets rows', baseline.lineOffsets.length, 2);
  validateCapacity(id, 'shorelines.positions rows', positions.length, 2);
  validateCapacity(id, 'shorelines.lineOffsets rows', lineOffsets.length, 2);
  validateViewLength(id, 'dates', dates, (featureOffsets ?? lineOffsets).length - 1);
  if (baselineLeafCapacity !== undefined) {
    validatePowerOfTwo(id, 'baselineLeafCapacity', baselineLeafCapacity);
  }
  validateCapacity(id, 'baselineCandidateCapacity', baselineCandidateCapacity);
  validateCapacity(id, 'pairCapacity', pairCapacity);
  for (const name of getRecipeDestinationKeys(output.status)) {
    validateRequirement(
      id,
      name === 'complete' ||
        name === 'requiredCandidateCount' ||
        Reflect.get(output.status, name) === undefined,
      `output.status.${name} is unsupported; use complete or requiredCandidateCount`
    );
  }

  const inputs = {
    'baseline.positions': baseline.positions,
    'baseline.lineOffsets': baseline.lineOffsets,
    queryPositions,
    transectIds,
    radius,
    'shorelines.positions': positions,
    'shorelines.lineOffsets': lineOffsets,
    'shorelines.featureOffsets': featureOffsets,
    dates,
    positionalUncertainty,
    parameters
  };
  const outputs = {
    'output.transects.positions': output.transects.positions,
    'output.transects.lineOffsets': output.transects.lineOffsets,
    'output.transects.validity': output.transects.validity,
    'output.distances': output.distances,
    'output.validity': output.validity,
    'output.endpointRate': output.endpointRate,
    'output.regressionRate': output.regressionRate,
    'output.validCount': output.validCount,
    'output.status.complete': output.status.complete,
    'output.status.requiredCandidateCount': output.status.requiredCandidateCount
  };
  for (const [name, view, format, length] of [
    ['transectIds', transectIds, 'uint32', transectCount],
    ['radius', radius, 'float32', 1],
    ['positionalUncertainty', positionalUncertainty, 'float32', dateCount],
    ['parameters', parameters, 'float32', GPU_SHORELINE_CHANGE_PARAMETER_LENGTH],
    ['output.transects.positions', output.transects.positions, 'float32x2', 2 * transectCount],
    ['output.transects.lineOffsets', output.transects.lineOffsets, 'uint32', transectCount + 1],
    ['output.transects.validity', output.transects.validity, 'uint32', transectCount],
    ['output.distances', output.distances, 'float32', crossingCount],
    ['output.validity', output.validity, 'uint32', crossingCount],
    ['output.endpointRate', output.endpointRate, 'float32x4', transectCount],
    ['output.regressionRate', output.regressionRate, 'float32x4', transectCount],
    ['output.validCount', output.validCount, 'uint32', transectCount],
    ['output.status.complete', output.status.complete, 'uint32', 1]
  ] as const) {
    validateSinglePackedView(view, [format], identity, name);
    validateViewLength(id, name, view, length);
  }
  if (output.status.requiredCandidateCount !== undefined) {
    const name = 'output.status.requiredCandidateCount';
    validateSinglePackedView(output.status.requiredCandidateCount, ['uint32'], identity, name);
    validateViewLength(id, name, output.status.requiredCandidateCount, 1);
  }
  validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(
    id,
    {
      'output.transects.lineOffsets': output.transects.lineOffsets,
      'output.transects.validity': output.transects.validity
    },
    {'output.transects.positions': output.transects.positions}
  );
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.distances': output.distances, 'output.validity': output.validity},
    {'output.status.complete': output.status.complete}
  );
  validateGraphOutputsDisjointFromInputs(
    id,
    {
      'output.endpointRate': output.endpointRate,
      'output.regressionRate': output.regressionRate,
      'output.validCount': output.validCount
    },
    {'output.distances': output.distances}
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'pairCapacity scratch',
    pairCapacity * 8,
    'reduce pairCapacity'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'baselineCandidateCapacity scratch',
    baselineCandidateCapacity * 8,
    'reduce baselineCandidateCapacity'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'crossing keys scratch',
    crossingCount * 4,
    'reduce queryPositions or dates'
  );

  const builder = new RecipeBuilder(graph);
  const scratch = `${id}-internal`;
  const footPoints = createTransientView(
    graph,
    `${scratch}-foot-points`,
    'float32x2',
    transectCount
  );
  const lineIndices = createTransientView(
    graph,
    `${scratch}-line-indices`,
    'uint32',
    transectCount
  );
  const segmentIndices = createTransientView(
    graph,
    `${scratch}-segment-indices`,
    'uint32',
    transectCount
  );
  const candidateOverflow = createTransientView(
    graph,
    `${scratch}-reference-overflow`,
    'uint32',
    1
  );
  const requiredCandidateCount =
    output.status.requiredCandidateCount ??
    createTransientView(graph, `${scratch}-required-candidates`, 'uint32', 1);
  const segmentFlags = createTransientView(
    graph,
    `${scratch}-baseline-segment-flags`,
    'uint32',
    baseline.positions.length
  );
  const segmentRanks = createTransientView(
    graph,
    `${scratch}-baseline-segment-ranks`,
    'uint32',
    baseline.positions.length
  );
  const keys = createTransientView(graph, `${scratch}-crossing-keys`, 'uint32', crossingCount);
  const count = createTransientView(graph, `${scratch}-pair-count`, 'uint32', 1);
  const overflow = createTransientView(graph, `${scratch}-pair-overflow`, 'uint32', 1);
  const requiredCount = createTransientView(graph, `${scratch}-required-pairs`, 'uint32', 1);
  const unresolvedCount = createTransientView(graph, `${scratch}-unresolved-pairs`, 'uint32', 1);
  const unresolvedCoordinates = createTransientView(
    graph,
    `${scratch}-unresolved-coordinates`,
    'uint32',
    1
  );
  const leftFeatures = createTransientView(
    graph,
    `${scratch}-left-features`,
    'uint32',
    pairCapacity
  );
  const rightFeatures = createTransientView(
    graph,
    `${scratch}-right-features`,
    'uint32',
    pairCapacity
  );
  const points = createTransientView(graph, `${scratch}-points`, 'float32x2', pairCapacity);
  const endPoints = createTransientView(graph, `${scratch}-end-points`, 'float32x2', pairCapacity);
  const kinds = createTransientView(graph, `${scratch}-intersection-kinds`, 'uint32', pairCapacity);
  const rightRows = createTransientView(graph, `${scratch}-right-rows`, 'uint32', pairCapacity);

  builder.addGlue(
    'baseline-segment-flags',
    createBaselineSegmentFlagsNode(graph, id, baseline.positions, segmentFlags)
  );
  builder.add(
    new GPUScan({
      id: `${scratch}-baseline-segment-scan`,
      input: segmentFlags,
      output: segmentRanks,
      mode: 'inclusive'
    })
  );

  builder.add(
    new GPULinearReferencing({
      id: `${scratch}-reference`,
      spatialContext,
      positions: baseline.positions,
      lineOffsets: baseline.lineOffsets,
      queryPositions,
      radius,
      leafCapacity: baselineLeafCapacity,
      candidateCapacity: baselineCandidateCapacity,
      output: {
        footPoints,
        lineIndices,
        segmentIndices,
        status: {candidateOverflow, requiredCandidateCount}
      }
    })
  );
  builder.addGlue('cast-transects', [
    createCastTransectsNode(
      graph,
      id,
      props,
      lineIndices,
      segmentIndices,
      footPoints,
      segmentRanks
    ),
    createInitializeCrossingsNode(graph, id, output.transects, keys, unresolvedCoordinates)
  ]);
  const transects = {
    kind: 'lines' as const,
    positions: output.transects.positions,
    lineOffsets: output.transects.lineOffsets,
    validity: output.transects.validity,
    sourceIds: transectIds
  };
  builder.add(
    new GPUSegmentIntersection({
      id: `${scratch}-intersection`,
      spatialContext,
      left: transects,
      right: featureOffsets
        ? {kind: 'lines', positions, lineOffsets, featureOffsets}
        : {kind: 'lines', positions, lineOffsets},
      output: {
        pairs: {
          leftRows: createTransientView(graph, `${scratch}-left-rows`, 'uint32', pairCapacity),
          rightRows,
          status: {count, requiredCount, overflow}
        },
        status: {uncertainCount: unresolvedCount},
        kinds,
        leftFeatures,
        rightFeatures,
        points,
        endPoints
      }
    })
  );
  builder.addGlue('crossing-selection', [
    createCheckCrossingCoordinatesNode(
      graph,
      id,
      props,
      {count, leftFeatures, rightRows, kinds, points},
      unresolvedCoordinates
    ),
    createSelectCrossingsNode(
      graph,
      id,
      props,
      {count, leftFeatures, rightFeatures, points, endPoints},
      footPoints,
      keys
    ),
    createCrossingStatusNode(
      graph,
      id,
      props,
      candidateOverflow,
      overflow,
      unresolvedCount,
      unresolvedCoordinates
    ),
    createPublishCrossingsNode(graph, id, props, keys)
  ]);
  builder.addGlue('shoreline-rates', createShorelineRatesNode(graph, id, props));

  return {
    contributors: builder.contributors,
    outputs: {
      transects,
      transectIds,
      dates,
      temporalContext,
      distances: output.distances,
      validity: output.validity,
      endpointRate: output.endpointRate,
      regressionRate: output.regressionRate,
      validCount: output.validCount,
      status: {complete: output.status.complete, requiredCandidateCount}
    },
    intermediates: {footPoints, lineIndices, segmentIndices},
    status: {
      stages: [
        {stage: 'baseline-referencing', status: {candidateOverflow}},
        {
          stage: 'shoreline-intersection',
          status: {count, requiredCount, overflow, unresolvedCount}
        },
        {
          stage: 'crossing-selection',
          status: {complete: output.status.complete, unresolvedCount: unresolvedCoordinates}
        }
      ]
    }
  };
}
