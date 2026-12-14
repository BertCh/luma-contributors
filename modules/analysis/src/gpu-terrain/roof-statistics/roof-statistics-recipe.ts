// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  GPURasterBandMath,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  assertCompatibleGPUVerticalDatums,
  type GPUSpatialContext,
  type GPUVerticalDatumMetadata
} from '../../analysis-core/contracts/index';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPolygonRasterization,
  GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH,
  type GPUPolygonRasterizationProps
} from '../../raster-analysis/polygon-rasterization/index';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../../raster-analysis/raster-grid/raster-view-validation';
import {GPURasterZonalDistribution} from '../../raster-analysis/raster-zonal-distribution/index';
import {
  GPUTerrainDerivatives,
  GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH
} from '../terrain-analysis/gpu-terrain-derivatives';
import {
  getReversedRoofFootprints,
  getRoofParameterValidationNode,
  getRoofSlopeValidityNode,
  getRoofStatisticsStatusNode,
  getRoofZoneNodes
} from './roof-statistics-kernels';
import {
  packRoofStatisticsParameters,
  resolveRoofSpatialSettings,
  ROOF_STATISTICS_ID
} from './roof-statistics-parameters';
import {getRoofHeightQuantileNode} from './roof-statistics-quantiles';

/** Half-integer pixel centers remain distinct in the rasterizer's float32 pixel coordinates. */
const MAXIMUM_GRID_AXIS_LENGTH = 2 ** 23;
/** Preserve the recipe's bounded raster scratch envelope even for dyadic rank arithmetic. */
const MAXIMUM_ROOF_CELL_COUNT = 2 ** 24;
/** Each rasterization crossing plane is one portable storage binding of uint32 words. */
const MAXIMUM_CROSSING_COUNT = getCoreBindingElementLimit(4);
/** Leave room for the terminal offset in the distribution's dense zone table. */
const MAXIMUM_FOOTPRINT_COUNT = getCoreBindingElementLimit(4, 1);
/** The one-invocation probability check reads at most this many words. */
const MAXIMUM_PROBABILITY_COUNT = 32;
/** At most two radix sorts, two scans and the local rasterization commands. */
const RASTERIZATION_NODE_ALLOWANCE = 1024;
/** Two Sobel commands and the slope publication, using a buffer band and no halo padding. */
const DERIVATIVES_NODE_COUNT = 3;

type RoofElevationSummary = {
  /** Median of finite accepted cells, or NaN when unavailable. One row per footprint. */
  median: GraphDataView<'float32'>;
  /** Number of accepted cells, or 0xffffffff on crossing overflow. */
  validCount: GraphDataView<'uint32'>;
  /** One when that footprint has usable cells and rasterization was complete. */
  validity: GraphDataView<'uint32'>;
};

export type GPURoofStatisticsOutput = {
  /**
   * Signed DSM minus DTM. Both calibrated elevations and their difference must be finite
   * float32 values. Overflow excludes the cell from height statistics.
   */
  height: RoofElevationSummary & {
    /** Optional feature-major linear percentiles, one column per heightProbabilities entry. */
    quantiles?: GraphDataView<'float32'>;
  };
  /** Ground elevation on all usable DTM cells assigned to the footprint. */
  ground: RoofElevationSummary;
  slope: Omit<RoofElevationSummary, 'median'> & {
    /** Footprint-major class counts. A class is [left, right), with the last right edge included. */
    classCounts: GraphDataView<'uint32'>;
  };
  status: {
    /** One when footprint rasterization ran out of crossing slots, otherwise zero. */
    candidateOverflow: GraphDataView<'uint32'>;
    /** One for invalid grid parameters, slope edges, or requested probabilities. */
    invalidInput: GraphDataView<'uint32'>;
    /** Optional count of centers claimed by multiple footprints, zero when unavailable. */
    unresolvedCount?: GraphDataView<'uint32'>;
    /** One when all requested statistics are complete for the supplied bands and footprints. */
    complete: GraphDataView<'uint32'>;
  };
};

export type GPURoofStatisticsRecipeProps = {
  id?: string;
  /** Absolute surface elevation, with its own validity and calibration. */
  surface: GPURasterBand & GPUVerticalDatumMetadata;
  surfaceGrid: GPURasterMetadata;
  /** Bare-earth elevation in the same vertical units and datum as the surface. */
  terrain: GPURasterBand & GPUVerticalDatumMetadata;
  terrainGrid: GPURasterMetadata;
  /** GeoArrow polygon buffers. The feature row identifies the corresponding output row. */
  footprints: Pick<
    GPUPolygonRasterizationProps,
    'positions' | 'featureOffsets' | 'polygonOffsets' | 'ringOffsets' | 'crossingCapacity'
  >;
  spatialContext?: GPUSpatialContext;
  /** Defaults from the recognized grid CRS, or from spatialContext when the CRS is unrecognized. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Use the rasterization plane from getGPURoofStatisticsParameterValues(surfaceGrid). */
  rasterizationParameters: GraphDataView<'float32'>;
  /** Use the derivatives plane from the same packer; zFactor may change per submission. */
  derivativeParameters: GraphDataView<'float32'>;
  /** At least two strictly increasing finite degree edges, e.g. [0, 5, 30, 90]. */
  slopeClassEdges: GraphDataView<'float32'>;
  /** Optional packed fractions in [0, 1]. An invalid fraction writes NaN for its column. */
  heightProbabilities?: GraphDataView<'float32'>;
  output: GPURoofStatisticsOutput;
};

export type GPURoofStatisticsRecipeResult = GPURecipeResult<
  GPURoofStatisticsOutput,
  {
    zones: GraphDataView<'uint32'>;
    height: GraphDataView<'float32'>;
    heightValidity: GraphDataView<'uint32'>;
  }
> & {estimatedCommandNodeCount: number};

/**
 * Computes dense per-footprint height, ground elevation and roof pitch summaries. Courtyard
 * centers remain unassigned. Overlapping center assignments suppress all footprint summaries.
 * Roof pitch is the DSM's Horn slope in degrees. Its 3×3 stencil must be valid and inside one
 * footprint. `slope.validCount` includes usable slopes outside the selected bins. Invalid
 * edges write 0xffffffff to the class counts; an empty valid histogram has zero counts.
 *
 * Grids, band metadata, layout, spatial context and the presence of percentiles are compile-time.
 * All view contents are per-frame. The placement and spacing in the parameter views must agree
 * with the declared affine on every submission. Invalid placement withholds all summaries;
 * invalid derivative settings withhold slope summaries. The recipe does not read results back.
 */
export function addRoofStatisticsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURoofStatisticsRecipeProps
): GPURoofStatisticsRecipeResult {
  return addPreparedRecipe(graph, props, declareRoofStatistics);
}

function declareRoofStatistics<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURoofStatisticsRecipeProps
): GPURoofStatisticsRecipeResult {
  const id = props.id ?? ROOF_STATISTICS_ID;
  const grid = snapshotRasterGrid(props.surfaceGrid);
  const terrainGrid = snapshotRasterGrid(props.terrainGrid);
  const surface = snapshotRasterBand(props.surface);
  const terrain = snapshotRasterBand(props.terrain);
  const footprints = captureConstructionFields(props.footprints, [
    'positions',
    'featureOffsets',
    'polygonOffsets',
    'ringOffsets',
    'crossingCapacity'
  ]);
  const output = {
    height: captureConstructionFields(props.output.height, [
      'median',
      'validCount',
      'validity',
      'quantiles'
    ]),
    ground: captureConstructionFields(props.output.ground, ['median', 'validCount', 'validity']),
    slope: captureConstructionFields(props.output.slope, ['classCounts', 'validCount', 'validity']),
    status: captureWritableStatusFields(id, props.output.status, [
      'candidateOverflow',
      'invalidInput',
      'complete',
      'unresolvedCount'
    ])
  };
  const {rasterizationParameters, derivativeParameters, slopeClassEdges, heightProbabilities} =
    props;
  const cellCount = validateRasterGrid(`${id} surfaceGrid`, grid);
  validateRasterGrid(`${id} terrainGrid`, terrainGrid);
  validateRequirement(
    id,
    grid.width === terrainGrid.width &&
      grid.height === terrainGrid.height &&
      grid.pixelInterpretation === terrainGrid.pixelInterpretation &&
      grid.affine.every((value, index) => value === terrainGrid.affine[index]),
    'surfaceGrid and terrainGrid must have identical dimensions, affine and pixel interpretation'
  );
  const [columnStep, columnShear, originX, rowShear, rowStep, originY] = grid.affine;
  validateRequirement(
    id,
    columnShear === 0 &&
      rowShear === 0 &&
      Math.fround(columnStep) > 0 &&
      Math.fround(rowStep) !== 0 &&
      [columnStep, rowStep, originX, originY].every(value => Number.isFinite(Math.fround(value))),
    'surfaceGrid.affine must be axis-aligned with positive column step, nonzero row step and finite float32 placement'
  );
  const expectedParameters = packRoofStatisticsParameters(id, grid);
  validateRequirement(
    id,
    expectedParameters.rasterization.every(Number.isFinite) &&
      expectedParameters.derivatives.every(Number.isFinite),
    'surfaceGrid.affine must pack to finite float32 rasterization and derivative parameters'
  );
  assertCompatibleGPUVerticalDatums(id, surface.verticalDatum, terrain.verticalDatum, 'surface');
  validateCapacity(id, 'surfaceGrid.width', grid.width, 1, MAXIMUM_GRID_AXIS_LENGTH);
  validateCapacity(id, 'surfaceGrid.height', grid.height, 1, MAXIMUM_GRID_AXIS_LENGTH);
  validateCapacity(id, 'surfaceGrid cell count', cellCount, 1, MAXIMUM_ROOF_CELL_COUNT);
  validateCapacity(
    id,
    'footprints.crossingCapacity',
    footprints.crossingCapacity,
    2,
    MAXIMUM_CROSSING_COUNT
  );

  for (const [name, band, bandGrid] of [
    ['surface', surface, grid],
    ['terrain', terrain, terrainGrid]
  ] as const) {
    for (const field of ['scale', 'offset'] as const) {
      validateRequirement(
        id,
        Number.isFinite(Math.fround(band[field] ?? 0)),
        `${name}.${field} must fit finite float32`
      );
    }
    validateRasterTextureBand(`${id} ${name}`, band, bandGrid);
    validateRasterBandBelongsToGraph(id, graph, band, []);
  }
  const surfaceRaster = new GPURaster({id: `${id} surface`, metadata: grid, bands: [surface]});
  const terrainRaster = new GPURaster({
    id: `${id} terrain`,
    metadata: terrainGrid,
    bands: [terrain]
  });
  validateRequirement(
    id,
    surfaceRaster.isCompatibleWith(terrainRaster),
    'surfaceGrid and terrainGrid must share a coordinate reference system and overview placement'
  );
  const {cellSizeMode, spatialContext} = resolveRoofSpatialSettings(
    id,
    grid,
    props.cellSizeMode,
    props.spatialContext
  );
  validateSinglePackedView(
    footprints.featureOffsets,
    ['uint32'],
    `${id} footprints.featureOffsets`
  );
  const footprintCount = footprints.featureOffsets.length - 1;
  validateCapacity(id, 'footprints feature count', footprintCount, 1, MAXIMUM_FOOTPRINT_COUNT);
  validateSinglePackedView(slopeClassEdges, ['float32'], `${id} slopeClassEdges`);
  const slopeClassCount = slopeClassEdges.length - 1;
  const histogramLength = footprintCount * slopeClassCount;
  validateCapacity(id, 'slopeClassEdges class count', slopeClassCount, 1, MAXIMUM_FOOTPRINT_COUNT);
  validateCapacity(
    id,
    'output.slope.classCounts length',
    histogramLength,
    1,
    MAXIMUM_CROSSING_COUNT
  );
  validateRequirement(
    id,
    Boolean(heightProbabilities) === Boolean(output.height.quantiles),
    'heightProbabilities and output.height.quantiles must be supplied together'
  );
  const quantileLength = footprintCount * (heightProbabilities?.length ?? 0);
  if (heightProbabilities) {
    validateSinglePackedView(heightProbabilities, ['float32'], `${id} heightProbabilities`);
    validateCapacity(
      id,
      'heightProbabilities.length',
      heightProbabilities.length,
      1,
      MAXIMUM_PROBABILITY_COUNT
    );
    validateCapacity(
      id,
      'output.height.quantiles length',
      quantileLength,
      1,
      MAXIMUM_CROSSING_COUNT
    );
  }

  const floatOutputs = [
    ['output.height.median', output.height.median, footprintCount],
    ['output.ground.median', output.ground.median, footprintCount],
    ...(output.height.quantiles
      ? [['output.height.quantiles', output.height.quantiles, quantileLength] as const]
      : [])
  ] as const;
  const uintOutputs = [
    ['output.height.validCount', output.height.validCount, footprintCount],
    ['output.height.validity', output.height.validity, footprintCount],
    ['output.ground.validCount', output.ground.validCount, footprintCount],
    ['output.ground.validity', output.ground.validity, footprintCount],
    ['output.slope.validCount', output.slope.validCount, footprintCount],
    ['output.slope.validity', output.slope.validity, footprintCount],
    ['output.slope.classCounts', output.slope.classCounts, histogramLength],
    ['output.status.complete', output.status.complete, 1],
    ['output.status.invalidInput', output.status.invalidInput, 1],
    ['output.status.candidateOverflow', output.status.candidateOverflow, 1],
    ...(output.status.unresolvedCount
      ? [['output.status.unresolvedCount', output.status.unresolvedCount, 1] as const]
      : [])
  ] as const;
  for (const [name, view, length] of [
    ...floatOutputs,
    [
      'rasterizationParameters',
      rasterizationParameters,
      GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH
    ],
    ['derivativeParameters', derivativeParameters, GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH]
  ] as const) {
    validateSinglePackedView(view, ['float32'], `${id} ${name}`);
    validateViewLength(id, name, view, length);
  }
  for (const [name, view, length] of uintOutputs) {
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    validateViewLength(id, name, view, length);
  }
  const inputs = [
    ...getRasterBandViews(surface),
    ...getRasterBandViews(terrain),
    footprints.positions,
    footprints.featureOffsets,
    footprints.polygonOffsets,
    footprints.ringOffsets,
    rasterizationParameters,
    derivativeParameters,
    slopeClassEdges,
    ...(heightProbabilities ? [heightProbabilities] : [])
  ];
  const destinations = [...floatOutputs, ...uintOutputs].map(([, view]) => view);
  validateRasterWritableDispatches(id, inputs, destinations);
  validateGraphViewsBelongToGraph(id, graph, [...inputs, ...destinations]);
  validateRasterStorageBindings(graph, id, [...inputs, ...destinations], {
    'raster planes': cellCount * 4
  });

  const internalId = `${id}-internal`;
  const zones = createTransientView(graph, `${internalId}-zones`, 'uint32', cellCount);
  const height = createTransientView(graph, `${internalId}-height`, 'float32', cellCount);
  const heightValidity = createTransientView(
    graph,
    `${internalId}-height-validity`,
    'uint32',
    cellCount
  );
  const slope = createTransientView(graph, `${internalId}-slope`, 'float32', cellCount);
  const derivativeValidity = createTransientView(
    graph,
    `${internalId}-derivative-validity`,
    'uint32',
    cellCount
  );
  const slopeValidity = createTransientView(
    graph,
    `${internalId}-slope-validity`,
    'uint32',
    cellCount
  );
  const builder = new RecipeBuilder(graph);
  const placementInvalid = createTransientView(
    graph,
    `${internalId}-placement-invalid`,
    'uint32',
    1
  );
  const derivativeInvalid = createTransientView(
    graph,
    `${internalId}-derivative-invalid`,
    'uint32',
    1
  );
  const unresolvedCount =
    output.status.unresolvedCount ??
    createTransientView(graph, `${internalId}-unresolved-count`, 'uint32', 1);
  builder.addGlue(
    'validate-parameters',
    getRoofParameterValidationNode(
      graph,
      internalId,
      {
        rasterization: rasterizationParameters,
        derivatives: derivativeParameters,
        expected: expectedParameters
      },
      placementInvalid,
      derivativeInvalid
    )
  );
  const forwardZones = createTransientView(
    graph,
    `${internalId}-forward-zones`,
    'uint32',
    cellCount
  );
  const reverseZones = createTransientView(
    graph,
    `${internalId}-reverse-zones`,
    'uint32',
    cellCount
  );
  const forwardOverflow = createTransientView(graph, `${internalId}-forward-overflow`, 'uint32', 1);
  const reverseOverflow = createTransientView(graph, `${internalId}-reverse-overflow`, 'uint32', 1);
  builder.add(
    new GPUPolygonRasterization({
      ...footprints,
      id: `${internalId}-footprints`,
      grid,
      spatialContext,
      parameters: rasterizationParameters,
      output: {zones: forwardZones, status: {overflow: forwardOverflow}}
    })
  );
  const reversed = getReversedRoofFootprints(graph, internalId, footprints);
  builder.addGlue('reverse-footprints', reversed.nodes);
  builder.add(
    new GPUPolygonRasterization({
      ...reversed.footprints,
      id: `${internalId}-reverse-footprints`,
      grid,
      spatialContext,
      parameters: rasterizationParameters,
      output: {zones: reverseZones, status: {overflow: reverseOverflow}}
    })
  );
  builder.addGlue(
    'qualify-zones',
    getRoofZoneNodes(
      graph,
      internalId,
      footprintCount,
      {forwardZones, reverseZones, forwardOverflow, reverseOverflow, placementInvalid},
      {zones, unresolvedCount, candidateOverflow: output.status.candidateOverflow}
    )
  );
  const surfaceSource = getRasterBufferBandNodes(
    graph,
    `${internalId}-surface`,
    surface,
    grid,
    'reuse-canonical'
  );
  const terrainSource = getRasterBufferBandNodes(
    graph,
    `${internalId}-terrain`,
    terrain,
    grid,
    'reuse-canonical'
  );
  const surfaceBand = surfaceSource.band as GPURasterBufferBand<'float32'>;
  const terrainBand = terrainSource.band as GPURasterBufferBand<'float32'>;
  const calibrationNodes = [...surfaceSource.nodes, ...terrainSource.nodes];
  if (calibrationNodes.length) builder.addGlue('calibrate-elevations', calibrationNodes);
  const heightDifference = new GPURasterBandMath({
    id: `${internalId}-height-difference`,
    width: grid.width,
    height: grid.height,
    left: surfaceBand,
    right: terrainBand,
    operation: 'subtract',
    output: height,
    outputValidity: heightValidity
  });
  builder.addAdapter(target => heightDifference.addToGraph(target));
  builder.add(
    new GPUTerrainDerivatives({
      id: `${internalId}-derivatives`,
      grid,
      elevation: surfaceBand,
      cellSizeMode,
      parameters: derivativeParameters,
      borderMode: 'clamp',
      output: {slope, validity: derivativeValidity}
    })
  );
  builder.addGlue(
    'roof-slope-support',
    getRoofSlopeValidityNode(
      graph,
      internalId,
      grid,
      zones,
      derivativeInvalid,
      derivativeValidity,
      slopeValidity
    )
  );

  const distributionComplete = createTransientView(
    graph,
    `${internalId}-distribution-complete`,
    'uint32',
    1
  );
  const invalidEdges = createTransientView(graph, `${internalId}-invalid-edges`, 'uint32', 1);
  const distributionProps = {
    grid,
    zones,
    zoneCapacity: footprintCount,
    producerOverflow: output.status.candidateOverflow
  };
  const makeLossView = (name: string) =>
    createTransientView(graph, `${internalId}-${name}-input-incomplete`, 'uint32', 1);
  const heightSummary = new GPURasterZonalDistribution({
    ...distributionProps,
    id: `${internalId}-height-summary`,
    values: {
      id: `${internalId}-height`,
      format: 'float32',
      storage: {kind: 'buffer', values: height},
      validity: heightValidity
    },
    output: {
      median: output.height.median,
      validCount: output.height.validCount,
      validity: output.height.validity,
      status: {inputIncomplete: makeLossView('height')}
    }
  });
  const heightQuantiles = output.height.quantiles;
  if (heightProbabilities && heightQuantiles) {
    builder.add({
      getCommandNodes(target) {
        const nodes = heightSummary.getCommandNodes(target);
        return [
          ...nodes,
          getRoofHeightQuantileNode(target, {
            id: `${internalId}-quantiles`,
            distributionId: heightSummary.id,
            nodes,
            cellCount,
            median: output.height.median,
            probabilities: heightProbabilities,
            quantiles: heightQuantiles
          })
        ];
      }
    });
  } else {
    builder.add(heightSummary);
  }
  const groundSummary = builder.add(
    new GPURasterZonalDistribution({
      ...distributionProps,
      id: `${internalId}-ground-summary`,
      values: terrainBand,
      output: {...output.ground, status: {inputIncomplete: makeLossView('ground')}}
    })
  );
  const slopeSummary = builder.add(
    new GPURasterZonalDistribution({
      ...distributionProps,
      id: `${internalId}-slope-summary`,
      histogramEdges: slopeClassEdges,
      values: {
        id: `${internalId}-slope`,
        format: 'float32',
        storage: {kind: 'buffer', values: slope},
        validity: slopeValidity
      },
      output: {
        histogram: output.slope.classCounts,
        validCount: output.slope.validCount,
        validity: output.slope.validity,
        status: {
          inputIncomplete: makeLossView('slope'),
          invalidInput: invalidEdges,
          complete: distributionComplete
        }
      }
    })
  );
  builder.addGlue(
    'roof-statistics',
    getRoofStatisticsStatusNode(graph, internalId, output.status, {
      distributionComplete,
      invalidEdges,
      placementInvalid,
      derivativeInvalid,
      unresolvedCount,
      probabilities: heightProbabilities
    })
  );
  const estimatedCommandNodeCount =
    2 * RASTERIZATION_NODE_ALLOWANCE +
    DERIVATIVES_NODE_COUNT +
    1 + // Published raster subtraction.
    heightSummary.estimatedCommandNodeCount +
    Number(Boolean(heightQuantiles)) +
    groundSummary.estimatedCommandNodeCount +
    slopeSummary.estimatedCommandNodeCount +
    builder.glueStages.reduce((count, stage) => count + stage.nodes.length, 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {zones, height, heightValidity},
    estimatedCommandNodeCount,
    status: {
      stages: [
        {
          stage: 'footprints',
          status: {candidateOverflow: output.status.candidateOverflow, unresolvedCount}
        },
        {stage: 'roof-statistics', status: {complete: output.status.complete}}
      ]
    }
  };
}
