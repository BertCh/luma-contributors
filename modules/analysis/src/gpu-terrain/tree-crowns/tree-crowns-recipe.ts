// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterConvolution, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '../../analysis-core/contracts/raster-band';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainSummits,
  getGPUTerrainSummitsParameterValues,
  GPU_TERRAIN_SUMMITS_PARAMETER_LENGTH
} from '../terrain-features/gpu-terrain-summits';
import {validateTerrainFeaturesMaximumRadiusPixels} from '../terrain-features/terrain-features-utils';
import {GPURasterWatershedSegmentation} from '../../raster-analysis/gpu-raster-watershed-segmentation';
import {validateRasterBuffersDistinct} from '../../raster-analysis/raster-band-utils';
import {
  GPUPointCloudSurfaces,
  getRasterMetadataFromPointCloudGrid,
  GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH,
  validatePointCloudGrid,
  type PointCloudRasterGrid
} from '../../pointcloud-analysis/operations/gpu-pointcloud-surfaces';
import {
  createPointCloudGridIndex,
  getPointCloudRowDirection,
  validatePointCloudGridIndexBindings
} from '../../pointcloud-analysis/operations/pointcloud-grid-index';
import {validatePointCloudScratchBindings} from '../../pointcloud-analysis/operations/pointcloud-kernel-nodes';
import {
  CROWN_AGGREGATE_WORD_COUNT,
  createCrownCanopyMaskNode,
  createCrownCellNodes,
  createCrownCompleteNode,
  createCrownParameterNode,
  createCrownPointNodes,
  createCrownTreeNodes,
  createCrownWatershedInputNode
} from './tree-crown-kernels';
import {
  CROWN_POINT_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT,
  GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH,
  TREE_CROWNS_ID
} from './tree-crown-parameters';

// A packed position takes 12 bytes. The bound also keeps source-row counts well below uint32.
const MAXIMUM_POINT_COUNT = getCoreBindingElementLimit(12);
// Allowance for two point-grid sorts, one summit compaction, pyramid levels and fixed passes.
const COMMAND_NODE_ALLOWANCE = 1024;
// Each of five nonnegative taps is 1/8, bounding the intermediate sum before normalization.
const CROSS_KERNEL = [0, 0.125, 0, 0.125, 0.125, 0.125, 0, 0.125, 0] as const;
// A normal float32 squared cell size at the low end and finite squared disc offsets (up to
// 64 pixels plus a one-pixel ring probe on each axis) at the high end.
const MINIMUM_CELL_SIZE = 2 ** -60;
const MAXIMUM_CELL_SIZE = 2 ** 54;

type CrownLabelOutput = {
  /** One plus the row-major summit cell index, or 0xffffffff if unassigned. */
  labels: GraphDataView<'uint32'>;
  /** One for an assigned row, zero otherwise. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPointCloudTreeCrownsOutput = {
  /** One label and validity flag per grid cell, in raster order. */
  crowns: CrownLabelOutput;
  /** One label and validity flag per input point, in its original row order. */
  points: CrownLabelOutput;
  /** Compact ascending marker table, readable only on [0, status.count). */
  trees: {
    /** Stable positive marker IDs in the crown and point label domain. */
    ids: GraphDataView<'uint32'>;
    /** Summit cell centre X/Y in metres and smoothed canopy height in metres. */
    positions: GraphDataView<'float32x3'>;
    /** Count of labeled raster cells, including the summit. */
    cellCount: GraphDataView<'uint32'>;
    /** Count of labeled original points; all qualifying returns are counted. */
    pointCount: GraphDataView<'uint32'>;
    /** Maximum unsmoothed canopy height among labeled cells. */
    maximum: GraphDataView<'float32'>;
    status: {
      count: GraphDataView<'uint32'>;
      requiredCount: GraphDataView<'uint32'>;
      overflow: GraphDataView<'uint32'>;
    };
  };
  status: {
    /** 0 for accepted runtime parameters, 1 for malformed parameters (empty output). */
    code: GraphDataView<'uint32'>;
    /** One when the summit search clamped the requested radius to its pixel bound. */
    radiusClamped: GraphDataView<'uint32'>;
    /** One when the watershed exhausted its queue. Inspect code for parameter validity. */
    converged: GraphDataView<'uint32'>;
    /** One when the watershed exhausted the pop budget with a nonempty queue. */
    iterationLimitReached: GraphDataView<'uint32'>;
    /** One with accepted parameters, unclamped radius, completed flooding and a full tree table. */
    complete: GraphDataView<'uint32'>;
  };
};

export type GPUPointCloudTreeCrownsRecipeProps = {
  id?: string;
  /** Local planar XYZ in metres. One packed row per original point. */
  positions: GraphDataView<'float32x3'>;
  classifications: GraphDataView<'uint32'>;
  /** One uint32 parameter. Its class supplies the terrain minimum and is excluded from point labels. */
  groundClass: GraphDataView<'uint32'>;
  /** Fixed, square, metre cells, in either of the point-cloud family's row directions. */
  grid: PointCloudRasterGrid;
  spatialContext?: GPUSpatialContext;
  /** Packed by getGPUPointCloudTreeCrownsParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Maximum summit disc radius in pixels, integer 1..64. Defaults to 16. */
  maximumRadiusPixels?: number;
  /** Maximum FIFO cells popped, integer 1..cell count. Defaults to the cell count. */
  maximumSteps?: number;
  /** Caller-owned packed outputs. Each output uses separate writable storage. */
  output: GPUPointCloudTreeCrownsOutput;
};

export type GPUPointCloudTreeCrownsRecipeResult = GPURecipeResult<
  GPUPointCloudTreeCrownsOutput,
  {
    grid: GPURasterMetadata;
    canopy: GraphDataView<'float32'>;
    canopyValidity: GraphDataView<'uint32'>;
    smoothedCanopy: GraphDataView<'float32'>;
    smoothedValidity: GraphDataView<'uint32'>;
    markers: GraphDataView<'uint32'>;
  }
> & {estimatedCommandNodeCount: number};

/**
 * Builds a canopy height model from per-cell surface maximum minus classified ground minimum.
 * A cell needs valid ground and finite float32 canopy meeting minimumHeight. Surface-minus-ground
 * overflow excludes the cell from the canopy domain covered by the completeness certificate.
 * Smoothing averages the centre and four neighbours, skipping nodata and preserving the mask.
 * GPUTerrainSummits marks metric-disc maxima with the lowest cell index winning a local tie.
 * A connected flat top can have multiple disc-local maxima when the disc cannot connect their ties.
 * A four-connected FIFO marker watershed floods the negative smoothed heights. It assigns the
 * eligible cells reachable from a marker and retains marker IDs through table truncation.
 *
 * Each finite, non-ground point in an assigned cell receives the crown label when its own
 * height above the cell ground meets minimumHeight. On watershed exhaustion only the markers
 * retain labels; the tree summaries then count the retained assignments only.
 *
 * Reference tier: the FIFO flood admits at most 16,384 cells. Use a local planar metre frame.
 * Per-frame: input contents and parameters (groundClass, minimumHeight, radius and minimumDrop).
 * Compile-time: grid and row direction, spatial context, radius and flood budgets,
 * port layouts and lengths. Device binding limits also apply.
 */
export function addPointCloudTreeCrownsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPointCloudTreeCrownsRecipeProps
): GPUPointCloudTreeCrownsRecipeResult {
  return addPreparedRecipe(graph, props, declarePointCloudTreeCrownsRecipe);
}

function declarePointCloudTreeCrownsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputProps: GPUPointCloudTreeCrownsRecipeProps
): GPUPointCloudTreeCrownsRecipeResult {
  const props = captureConstructionFields(inputProps, [
    'id',
    'positions',
    'classifications',
    'groundClass',
    'grid',
    'spatialContext',
    'parameters',
    'maximumRadiusPixels',
    'maximumSteps',
    'output'
  ]);
  const {id = TREE_CROWNS_ID, positions, classifications, parameters, groundClass} = props;
  const maximumRadiusPixels = validateTerrainFeaturesMaximumRadiusPixels(
    id,
    props.maximumRadiusPixels
  );
  const spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native', 'meters'],
    measure: 'distance'
  });
  const frame = spatialContext.frame;
  const frameUnit =
    frame?.unit ??
    (frame?.crs ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase()) : undefined);
  validateRequirement(
    id,
    frameUnit === undefined || frameUnit.metersPerUnit === 1,
    'spatialContext.frame.unit.metersPerUnit must be 1 for a declared frame unit'
  );
  validateRequirement(id, props.grid != null, 'grid must specify a fixed point-cloud raster');
  const gridFields = captureConstructionFields(props.grid, [
    'origin',
    'cellSize',
    'width',
    'height',
    'rowDirection',
    'cellMembership'
  ]);
  validateRequirement(
    id,
    gridFields.origin?.length === 2,
    'grid.origin must hold exactly two finite float32 coordinates'
  );
  const grid = Object.freeze({
    ...gridFields,
    cellMembership: gridFields.cellMembership ?? 'exact',
    origin: Object.freeze([gridFields.origin[0], gridFields.origin[1]] as const)
  });
  validatePointCloudGrid(grid, id);
  const {width, height, cellSize} = grid;
  const cellCount = width * height;
  validateMaximumCount(
    id,
    'grid cell count',
    cellCount,
    GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT
  );
  validateFiniteNumber(id, 'grid.cellSize', cellSize, MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE);
  const rasterGrid = getRasterMetadataFromPointCloudGrid(grid);
  const maximumSteps = props.maximumSteps ?? cellCount;
  validateCapacity(id, 'maximumSteps', maximumSteps, 1, cellCount);
  validateCommandNodeBudget(id, COMMAND_NODE_ALLOWANCE);

  const identity = {id, contributor: TREE_CROWNS_ID};
  validateSinglePackedView(positions, ['float32x3'], identity, 'positions');
  validateMaximumCount(id, 'positions.length', positions.length, MAXIMUM_POINT_COUNT);
  validateSinglePackedView(classifications, ['uint32'], identity, 'classifications');
  validateViewLength(id, 'classifications', classifications, positions.length);
  validateSinglePackedView(groundClass, ['uint32'], identity, 'groundClass');
  validateViewLength(id, 'groundClass', groundClass, GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH);
  validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
  validateViewLength(id, 'parameters', parameters, GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH);
  const caller = props.output;
  validateRequirement(id, caller != null, 'output must supply caller-owned views');
  const outputFields = captureConstructionFields(caller, ['crowns', 'points', 'trees', 'status']);
  validateRequirement(
    id,
    outputFields.crowns != null,
    'output.crowns must supply labels and validity'
  );
  validateRequirement(
    id,
    outputFields.points != null,
    'output.points must supply labels and validity'
  );
  validateRequirement(
    id,
    outputFields.trees != null,
    'output.trees must supply compact columns and status'
  );
  validateRequirement(id, outputFields.status != null, 'output.status must supply scalar views');
  const crownFields = captureConstructionFields(outputFields.crowns, ['labels', 'validity']);
  const pointFields = captureConstructionFields(outputFields.points, ['labels', 'validity']);
  const treeFields = captureConstructionFields(outputFields.trees, [
    'ids',
    'positions',
    'cellCount',
    'pointCount',
    'maximum',
    'status'
  ]);
  validateRequirement(
    id,
    treeFields.status != null,
    'output.trees.status must supply count, requiredCount and overflow'
  );
  const output = Object.freeze({
    crowns: crownFields,
    points: pointFields,
    trees: Object.freeze({
      ...treeFields,
      status: captureWritableStatusFields(
        id,
        treeFields.status,
        ['count', 'requiredCount', 'overflow'],
        'output.trees.status'
      )
    }),
    status: captureWritableStatusFields(id, outputFields.status, [
      'code',
      'radiusClamped',
      'converged',
      'iterationLimitReached',
      'complete'
    ])
  }) satisfies GPUPointCloudTreeCrownsOutput;

  validateSinglePackedView(output.trees.ids, ['uint32'], identity, 'output.trees.ids');
  const capacity = output.trees.ids.length;
  validateCapacity(id, 'output.trees.ids.length', capacity, 0, cellCount);
  const outputPorts = {
    'output.crowns.labels': output.crowns.labels,
    'output.crowns.validity': output.crowns.validity,
    'output.points.labels': output.points.labels,
    'output.points.validity': output.points.validity,
    'output.trees.ids': output.trees.ids,
    'output.trees.positions': output.trees.positions,
    'output.trees.cellCount': output.trees.cellCount,
    'output.trees.pointCount': output.trees.pointCount,
    'output.trees.maximum': output.trees.maximum,
    'output.trees.status.count': output.trees.status.count,
    'output.trees.status.requiredCount': output.trees.status.requiredCount,
    'output.trees.status.overflow': output.trees.status.overflow,
    'output.status.code': output.status.code,
    'output.status.radiusClamped': output.status.radiusClamped,
    'output.status.converged': output.status.converged,
    'output.status.iterationLimitReached': output.status.iterationLimitReached,
    'output.status.complete': output.status.complete
  };
  for (const [name, view, format, length] of [
    ['output.crowns.labels', output.crowns.labels, 'uint32', cellCount],
    ['output.crowns.validity', output.crowns.validity, 'uint32', cellCount],
    ['output.points.labels', output.points.labels, 'uint32', positions.length],
    ['output.points.validity', output.points.validity, 'uint32', positions.length],
    ['output.trees.positions', output.trees.positions, 'float32x3', capacity],
    ['output.trees.cellCount', output.trees.cellCount, 'uint32', capacity],
    ['output.trees.pointCount', output.trees.pointCount, 'uint32', capacity],
    ['output.trees.maximum', output.trees.maximum, 'float32', capacity],
    ...Object.entries(outputPorts)
      .filter(([name]) => name.includes('.status.'))
      .map(([name, view]) => [name, view, 'uint32', 1] as const)
  ] as const) {
    validateSinglePackedView(view, [format], identity, name);
    validateViewLength(id, name, view, length);
  }
  const inputPorts = {positions, classifications, groundClass, parameters};
  const inputViews = Object.values(inputPorts);
  validateGraphViewsBelongToGraph(id, graph, [...inputViews, ...Object.values(outputPorts)]);
  // The tree table and point-label stages skip their row destinations when those views are empty.
  // A zero-row view can start at the end of its buffer because no shader binds it.
  const boundOutputPorts = Object.fromEntries(
    Object.entries(outputPorts).filter(([, view]) => view.length > 0)
  );
  validateGraphOutputsDisjointFromInputs(id, boundOutputPorts, inputPorts);
  validateRasterBuffersDistinct(id, Object.values(boundOutputPorts), inputViews);
  validateGraphChunkBindingRanges(graph, id, {...inputPorts, ...boundOutputPorts});
  const dimensions = [width, height, 1] as const;
  validatePointCloudGridIndexBindings(graph, id, positions, dimensions);
  const aggregateWordCount = cellCount * CROWN_AGGREGATE_WORD_COUNT;
  validatePointCloudScratchBindings(graph, id, {
    'crown aggregate words': aggregateWordCount * Uint32Array.BYTES_PER_ELEMENT
  });

  const allocate = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = cellCount
  ) => createTransientView(graph, `${id}-internal-${name}`, format, length);
  const surfaces = {
    terrain: allocate('terrain', 'float32'),
    surface: allocate('surface', 'float32'),
    canopy: allocate('canopy', 'float32'),
    coverage: allocate('coverage', 'uint32')
  };
  const canopyValidity = allocate('canopy-validity', 'uint32');
  const smoothedCanopy = allocate('smoothed-canopy', 'float32');
  const smoothedValidity = allocate('smoothed-validity', 'uint32');
  const summitParameters = allocate(
    'summit-parameters',
    'float32',
    GPU_TERRAIN_SUMMITS_PARAMETER_LENGTH
  );
  const locationParameters = allocate('location-parameters', 'float32', 3);
  const summitMask = allocate('summit-mask', 'uint32');
  const summitIds = allocate('summit-ids', 'uint32', capacity);
  const inverted = allocate('inverted-canopy', 'float32');
  const markers = allocate('markers', 'uint32');
  const watershedLabels = allocate('watershed-labels', 'uint32');
  const aggregates = allocate('aggregates', 'uint32', aggregateWordCount);
  const pointParameters = allocate('point-parameters', 'uint32', CROWN_POINT_PARAMETER_LENGTH);
  const surfaceParameters = graph.createDataView(pointParameters.buffer, {
    format: 'uint32',
    length: GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH
  });
  const recipe = new RecipeBuilder(graph);
  recipe.addGlue(
    'parameters',
    createCrownParameterNode(
      graph,
      id,
      parameters,
      {groundClass, pointParameters},
      summitParameters,
      getGPUTerrainSummitsParameterValues({radius: Math.fround(cellSize)}, rasterGrid),
      locationParameters,
      grid,
      output.status.code
    )
  );
  recipe.add(
    new GPUPointCloudSurfaces({
      id: `${id}-surfaces`,
      positions,
      classifications,
      parameters: surfaceParameters,
      grid,
      output: surfaces
    })
  );
  recipe.addGlue(
    'canopy-domain',
    createCrownCanopyMaskNode(graph, id, surfaces, parameters, output.status.code, canopyValidity)
  );
  const smoothing = new GPURasterConvolution({
    id: `${id}-smooth-canopy`,
    width,
    height,
    input: makeGPURasterBand(surfaces.canopy, rasterGrid, {validity: canopyValidity}),
    output: smoothedCanopy,
    outputValidity: smoothedValidity,
    kernel: CROSS_KERNEL,
    borderMode: 'nodata',
    noDataPolicy: 'ignore-renormalize',
    normalize: true
  });
  recipe.addAdapter(addGraph => smoothing.addToGraph(addGraph));
  recipe.add(
    new GPUTerrainSummits({
      id: `${id}-summits`,
      grid: rasterGrid,
      elevation: makeGPURasterBand(smoothedCanopy, rasterGrid, {validity: smoothedValidity}),
      parameters: summitParameters,
      incompleteNeighborhood: 'ignore',
      maximumRadiusPixels,
      output: {
        summitMask,
        summits: {ids: summitIds, status: output.trees.status},
        status: {radiusClamped: output.status.radiusClamped}
      }
    })
  );
  recipe.addGlue(
    'watershed-input',
    createCrownWatershedInputNode(
      graph,
      id,
      smoothedCanopy,
      smoothedValidity,
      summitMask,
      inverted,
      markers
    )
  );
  recipe.add(
    new GPURasterWatershedSegmentation({
      id: `${id}-watershed`,
      grid: rasterGrid,
      input: makeGPURasterBand(inverted, rasterGrid, {validity: smoothedValidity}),
      markers,
      connectivity: 4,
      method: 'fifo',
      maximumSteps,
      output: {
        labels: watershedLabels,
        status: {
          converged: output.status.converged,
          iterationLimitReached: output.status.iterationLimitReached
        }
      }
    })
  );
  recipe.addGlue(
    'crown-cells',
    createCrownCellNodes(graph, id, watershedLabels, surfaces.canopy, output.crowns, aggregates)
  );
  if (positions.length > 0) {
    // Use the same membership for labeling points and for the surface that defined the crowns.
    const pointIndex = createPointCloudGridIndex(
      graph,
      `${id}-internal-point-index`,
      positions,
      {origin: [...grid.origin, 0], dimensions, cellSize},
      true,
      getPointCloudRowDirection(grid),
      undefined,
      grid.cellMembership === 'exact'
    );
    recipe.addGlue('point-labels', [
      ...pointIndex.nodes,
      ...createCrownPointNodes(
        graph,
        id,
        {
          positions,
          classifications,
          pointParameters,
          terrain: surfaces.terrain,
          sortedKeys: pointIndex.sortedKeys,
          sortedIndices: pointIndex.sortedIndices,
          crownLabels: output.crowns.labels
        },
        output.points,
        aggregates
      )
    ]);
  }
  recipe.addGlue('tree-table', [
    ...createCrownTreeNodes(
      graph,
      id,
      grid,
      summitIds,
      locationParameters,
      smoothedCanopy,
      aggregates,
      output.trees
    ),
    createCrownCompleteNode(graph, id, output)
  ]);
  return {
    contributors: recipe.contributors,
    outputs: output,
    intermediates: {
      grid: rasterGrid,
      canopy: surfaces.canopy,
      canopyValidity,
      smoothedCanopy,
      smoothedValidity,
      markers
    },
    status: {
      stages: [
        {stage: 'canopy-domain', status: {}, code: output.status.code},
        {stage: 'summits', status: {}, code: output.status.radiusClamped},
        {
          stage: 'watershed',
          status: {
            converged: output.status.converged,
            iterationLimitReached: output.status.iterationLimitReached
          }
        },
        {
          stage: 'tree-table',
          status: {
            ...output.trees.status,
            complete: output.status.complete
          }
        }
      ]
    },
    estimatedCommandNodeCount: COMMAND_NODE_ALLOWANCE
  };
}
