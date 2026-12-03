// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUMask,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  addPreparedRecipe,
  capturePreparedRecipeStatusFields
} from '../../analysis-core/graph-support/prepared-recipe';
import {RecipeBuilder, type GPURecipeResult} from '../../analysis-core/graph-support/recipe-builder';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  GPURasterMaskPolygons,
  getGPURasterMaskPolygonsParameterValues,
  type GPURasterMaskPolygonsOutput
} from '../mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../mask-polygons/mask-polygons-kernels';
import {
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterReprojectionCRS
} from '../raster-band-utils';
import {MAXIMUM_CONTOUR_BOXPLOT_CELLS} from './contour-boxplot-parameters';
import {
  getContourBoxplotSource,
  type GPUContourBoxplot,
  type GPUContourBoxplotOutput
} from './gpu-contour-boxplot';

const BOUNDARY_FIELDS = [
  'median',
  'centralLower',
  'centralUpper',
  'nonOutlierLower',
  'nonOutlierUpper'
] as const;
const DIFFERENCE_BANDS = [
  {name: 'centralRegion', lower: 'centralLower', upper: 'centralUpper'},
  {name: 'nonOutlierEnvelope', lower: 'nonOutlierLower', upper: 'nonOutlierUpper'}
] as const;

/** Caller-owned polygon destinations, keyed by the source boxplot band. */
export type GPUContourBoxplotVectorOutput = Record<
  (typeof BOUNDARY_FIELDS)[number],
  GPURasterMaskPolygonsOutput
> & {
  /** Optional polygonization of centralUpper minus centralLower. */
  centralRegion?: GPURasterMaskPolygonsOutput;
  /** Optional polygonization of nonOutlierUpper minus nonOutlierLower. */
  nonOutlierEnvelope?: GPURasterMaskPolygonsOutput;
};

export type GPUContourBoxplotVectorRecipeProps = {
  id?: string;
  /** Origin subtracted from output positions. Defaults to the affine translation. */
  localOrigin?: readonly [number, number];
  output: GPUContourBoxplotVectorOutput;
} & (
  | {
      /** Already-added producer supplying the lattice and upstream alias checks. */
      input: GPUContourBoxplot;
      /** Optional assertion of the producer's lattice and CRS. */
      grid?: GPURasterMetadata;
    }
  | {
      input: GPUContourBoxplotOutput;
      /** Lattice of independently supplied raster masks. */
      grid: GPURasterMetadata;
    }
);

type ContourBoxplotVectorDeclarationProps = Omit<GPUContourBoxplotVectorRecipeProps, 'input'> & {
  input: GPUContourBoxplotOutput;
  grid: GPURasterMetadata;
  sourceInputViews?: Readonly<Record<string, GraphDataView | undefined>>;
};

export type GPUContourBoxplotVectorRecipeResult = GPURecipeResult<
  {
    polygons: GPUContourBoxplotVectorOutput;
    /** Common observation mask in the original raster row order. */
    validity: GraphDataView<'uint32'>;
    /** Borrowed number of observed cells. Zero means that the boxplot is unavailable. */
    validCount: GraphDataView<'uint32'>;
    /** Borrowed median source member index, or CONTOUR_BOXPLOT_MISSING_MEMBER. */
    medianMember: GraphDataView<'uint32'>;
  },
  Record<string, never>
> & {
  grid: Readonly<GPURasterMetadata>;
  /** Absolute XY can lose edge precision. Use this origin with materializeGPURasterMaskPolygonsGeoArrow. */
  localOrigin: readonly [number, number];
  estimatedCommandNodeCount: number;
};

/**
 * Vectorizes the five binary regions of a GPUContourBoxplot on the same graph, after the boxplot.
 * Only observed foreground cells contribute geometry. Four-connected components become polygons
 * with closed shells and holes, and sourceFeatureRows identify their first occupied raster cells.
 * The output key identifies the source band. Only the median represents a single ensemble member.
 *
 * Each polygon stage certifies its own capacities. An empty common domain yields empty polygon
 * stages with complete = 1 and validCount = 0. The `boxplot` status stage borrows the source
 * certificate and convergence views. Polygonization uses the published masks even when source
 * topology is partial. With independently supplied masks, keep all vector output buffers
 * separate from any upstream input buffers used to generate those masks on replay.
 * Compile-time: grid, localOrigin, view shapes and requested bands. Per-frame: boxplot contents.
 */
export function addContourBoxplotVectorRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUContourBoxplotVectorRecipeProps
): GPUContourBoxplotVectorRecipeResult {
  const {input, grid, ...captured} = captureConstructionFields(props, [
    'id',
    'grid',
    'input',
    'output',
    'localOrigin'
  ]);
  const id = captured.id ?? 'contour-boxplot-vectors';
  const source = getContourBoxplotSource(input);
  if (source) {
    if (grid !== undefined) {
      validateBoxplotVectorGrid(id, source.grid, captureBoxplotVectorGrid(id, grid));
    }
    return addPreparedRecipe(
      graph,
      {...captured, grid: source.grid, input: source.output, sourceInputViews: source.inputViews},
      declareContourBoxplotVectors
    );
  }
  const lattice = captureBoxplotVectorGrid(id, grid);
  validateRequirement(
    id,
    input != null && typeof input === 'object' && 'median' in input,
    'input must be a GPUContourBoxplot or a GPUContourBoxplotOutput with a median mask'
  );
  return addPreparedRecipe(graph, {...captured, grid: lattice, input}, declareContourBoxplotVectors);
}

function captureBoxplotVectorGrid(id: string, grid: GPURasterMetadata | undefined) {
  validateRequirement(
    id,
    grid != null && typeof grid === 'object',
    'grid must describe the boxplot raster lattice'
  );
  validateRequirement(
    id,
    Array.isArray(grid.affine) && grid.affine.length === 6,
    'grid.affine must contain six finite values'
  );
  return snapshotRasterGrid(grid);
}

function validateBoxplotVectorGrid(
  id: string,
  source: GPURasterMetadata,
  supplied: GPURasterMetadata
): void {
  validateRequirement(
    id,
    supplied.width === source.width && supplied.height === source.height,
    'grid dimensions must match the source GPUContourBoxplot'
  );
  validateRequirement(
    id,
    supplied.affine.every((value, index) => value === source.affine[index]),
    'grid.affine must match the source GPUContourBoxplot'
  );
  validateRequirement(
    id,
    supplied.pixelInterpretation === source.pixelInterpretation,
    'grid.pixelInterpretation must match the source GPUContourBoxplot'
  );
  try {
    validateRasterReprojectionCRS(id, source, supplied, false);
  } catch (error) {
    throw new Error(`${id} grid.coordinateReferenceSystem must match the source GPUContourBoxplot`, {
      cause: error
    });
  }
}

function declareContourBoxplotVectors<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ContourBoxplotVectorDeclarationProps
): GPUContourBoxplotVectorRecipeResult {
  const {
    id = 'contour-boxplot-vectors',
    grid,
    input,
    output,
    localOrigin,
    sourceInputViews
  } = props;
  const lattice = snapshotRasterGrid(grid);
  const cellCount = validateRasterGrid(id, lattice);
  validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_CONTOUR_BOXPLOT_CELLS);
  const originX = localOrigin === undefined ? lattice.affine[2] : localOrigin?.[0];
  const originY = localOrigin === undefined ? lattice.affine[5] : localOrigin?.[1];
  validateRequirement(
    id,
    (localOrigin === undefined || (Array.isArray(localOrigin) && localOrigin.length === 2)) &&
      typeof originX === 'number' &&
      typeof originY === 'number' &&
      Number.isFinite(originX) &&
      Number.isFinite(originY),
    'localOrigin must contain two finite coordinates'
  );
  const origin = Object.freeze([originX, originY] as const);
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must contain the five polygon destinations'
  );
  const {topology, status, ...rasters} = captureConstructionFields(input, [
    ...BOUNDARY_FIELDS,
    'validity',
    'depth',
    'rank',
    'outliers',
    'medianMember',
    'topology',
    'status'
  ]);
  validateRequirement(
    id,
    topology != null && typeof topology === 'object',
    'input.topology must contain the boxplot topology'
  );
  validateRequirement(
    id,
    status != null && typeof status === 'object',
    'input.status must contain boxplot status views'
  );
  const topologyViews = captureConstructionFields(topology, [
    'componentCounts',
    'holeCounts',
    'validity'
  ]);
  const rasterStatus = captureConstructionFields(status, [
    'validCount',
    'complete',
    'converged',
    'iterationCount',
    'iterationLimitReached'
  ]);
  const {validity, medianMember} = rasters;
  const {validCount, ...sourceStatus} = rasterStatus;
  validateSinglePackedView(validity, ['uint32'], `${id} input.validity`);
  validateViewLength(id, 'input.validity', validity, cellCount);
  for (const [name, view] of [
    ['input.medianMember', medianMember],
    ...Object.entries(rasterStatus).map(([name, view]) => [`input.status.${name}`, view] as const)
  ] as const) {
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    validateViewLength(id, name, view, 1);
  }

  const destinations = captureConstructionFields(output, [
    ...BOUNDARY_FIELDS,
    'centralRegion',
    'nonOutlierEnvelope'
  ]);
  const capturePolygon = (name: keyof GPUContourBoxplotVectorOutput) => {
    const destination = destinations[name];
    validateRequirement(
      id,
      destination != null && typeof destination === 'object',
      `output.${name} must be a polygon port`
    );
    const {status: polygonStatus, ...views} = captureConstructionFields(destination, [
      'positions',
      'ringOffsets',
      'polygonOffsets',
      'polygonClassValue',
      'polygonArea',
      'sourceFeatureRows',
      'status'
    ]);
    validateRequirement(
      id,
      polygonStatus != null && typeof polygonStatus === 'object',
      `output.${name}.status must contain the eight named uint32 scalar views`
    );
    return {
      ...views,
      status: capturePreparedRecipeStatusFields(
        id,
        polygonStatus,
        MASK_POLYGON_STATUS_FIELDS,
        `output.${name}.status`
      )
    };
  };
  const polygons = {
    median: capturePolygon('median'),
    centralLower: capturePolygon('centralLower'),
    centralUpper: capturePolygon('centralUpper'),
    nonOutlierLower: capturePolygon('nonOutlierLower'),
    nonOutlierUpper: capturePolygon('nonOutlierUpper'),
    centralRegion:
      destinations.centralRegion === undefined ? undefined : capturePolygon('centralRegion'),
    nonOutlierEnvelope:
      destinations.nonOutlierEnvelope === undefined
        ? undefined
        : capturePolygon('nonOutlierEnvelope')
  };

  // Resolve all caller views before reserving private IDs on either graph.
  const inputViews = Object.fromEntries([
    ...Object.entries(rasters).map(([name, view]) => [`input.${name}`, view] as const),
    ...Object.entries(topologyViews).map(([name, view]) => [`input.topology.${name}`, view] as const),
    ...Object.entries(rasterStatus).map(([name, view]) => [`input.status.${name}`, view] as const),
    ...Object.entries(sourceInputViews ?? {}).map(([name, view]) => [`source.${name}`, view] as const)
  ]);
  validateGraphViewsBelongToGraph(id, graph, Object.values(inputViews));
  const placementValues = packContourBoxplotPlacement(id, lattice, origin);
  const placement = allocateContourBoxplotResource(`${id}-polygon-placement`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, placementValues)
  );
  const builder = new RecipeBuilder(graph);
  builder.addGlue('polygon-placement', placement.nodes);
  const stageStatus: GPUContourBoxplotVectorRecipeResult['status']['stages'][number][] = [
    {stage: 'boxplot', status: sourceStatus}
  ];
  const polygonViews: Record<string, GraphDataView> = {};
  let estimatedCommandNodeCount = placement.nodes.length;
  const addPolygonizer = (
    name: keyof GPUContourBoxplotVectorOutput,
    values: GraphDataView<'uint32'>,
    destination: GPURasterMaskPolygonsOutput
  ) => {
    const polygonizer = builder.add(
      new GPURasterMaskPolygons({
        id: `${id}-${name}`,
        grid: lattice,
        input: {id: name, format: 'uint32', storage: {kind: 'buffer', values}, validity},
        connectivity: 4,
        parameters: placement.parameters,
        output: destination
      })
    );
    const {status: polygonStatus, ...views} = destination;
    for (const [field, view] of Object.entries(views)) {
      polygonViews[`output.${name}.${field}`] = view;
    }
    for (const field of MASK_POLYGON_STATUS_FIELDS) {
      polygonViews[`output.${name}.status.${field}`] = polygonStatus[field];
    }
    stageStatus.push({stage: name, status: polygonStatus});
    estimatedCommandNodeCount += polygonizer.estimatedCommandNodeCount;
  };
  for (const name of BOUNDARY_FIELDS) addPolygonizer(name, rasters[name], polygons[name]);
  for (const {name, lower, upper} of DIFFERENCE_BANDS) {
    const destination = polygons[name];
    if (destination === undefined) continue;
    const band = allocateContourBoxplotResource(`${id}-${name}-mask`, resourceId =>
      createTransientView(graph, resourceId, 'uint32', cellCount)
    );
    builder.add(
      new GPUMask({
        id: `${id}-${name}-difference`,
        inputs: [rasters[upper], rasters[lower]],
        output: band,
        operation: 'difference'
      })
    );
    // The published mask operator emits one node for these packed, nonempty views.
    estimatedCommandNodeCount++;
    addPolygonizer(name, band, destination);
  }

  validateGraphOutputsDisjointFromInputs(id, polygonViews, inputViews);
  validateDisjointWritableViews(id, polygonViews, {separateDispatches: true});
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    contributors: builder.contributors,
    outputs: {polygons, validity, validCount, medianMember},
    intermediates: {},
    status: {stages: stageStatus},
    grid: lattice,
    localOrigin: origin,
    estimatedCommandNodeCount
  };
}

/** Allocate recipe scratch through the public graph API. A duplicate ID registers no resource. */
function allocateContourBoxplotResource<Result>(
  label: string,
  allocate: (id: string) => Result
): Result {
  for (let suffix = 0; ; suffix++) {
    const id = suffix === 0 ? label : `${label}-${suffix}`;
    try {
      return allocate(id);
    } catch (error) {
      if (
        !(error instanceof Error) ||
        error.message !== `GPUCommandGraph resource id "${id}" is already in use`
      ) {
        throw error;
      }
    }
  }
}

function packContourBoxplotPlacement(
  id: string,
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number]
): Float32Array {
  try {
    return getGPURasterMaskPolygonsParameterValues({localOrigin, noDataValue: 0}, grid);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`${id} ${message.replace(/^getGPURasterMaskPolygonsParameterValues /, '')}`, {
      cause: error
    });
  }
}
