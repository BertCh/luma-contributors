// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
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
  isGraphDataView,
  isGraphVectorView,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid
} from '../../raster-analysis/raster-band-utils';
import {GPUTerrainHeightAboveDrainage} from '../hydrology/gpu-terrain-height-above-drainage';
import {validateTerrainFlowDirectionEncoding} from '../hydrology/terrain-flow-tracing';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {GPUTerrainStaticInundationScreen} from './gpu-terrain-static-inundation-screen';
import {addStaticInundationD8Stages} from './static-inundation-d8';
import {getCenteredIntegerCalibration} from '../../raster-analysis/band-calibration/band-calibration-encoding';
import {getStaticInundationElevationNodes} from './static-inundation-elevation';
import {STATIC_INUNDATION_CLASSIFICATION_WORDS} from './static-inundation-kernels';
import {
  GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH,
  MAXIMUM_CONNECTED_STAGE_ITERATIONS,
  STATIC_INUNDATION_ID
} from './static-inundation-parameters';
import type {
  GPUTerrainStaticInundationOutput,
  GPUTerrainStaticInundationProps
} from './static-inundation-ports';

export type GPUTerrainStaticInundationResult = GPURecipeResult<
  GPUTerrainStaticInundationOutput,
  {heightAboveDrainage?: GraphDataView<'float32'>}
> & {
  /** Upper bound for all recipe stages, including HAND tracing or component labeling. */
  estimatedCommandNodeCount: number;
};

function validatePackedPort(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'uint32' | 'float32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

/**
 * Schedules a single-raster inundation screen. Use a distinct ID for each recipe in a graph.
 *
 * Connected stage: water at a common absolute height covers cells with positive potential depth
 * that are in a component reached from `sourceMask`. Nodata, nonfinite elevations, barriers and
 * cells at or above stage exclude paths. Use four neighbors to prevent corner-only connections.
 * On budget exhaustion the upstream labeler clears its labels. Eligible sources remain known wet
 * and dry cells above stage or on barriers remain known dry. Other eligible cells are unknown.
 *
 * HAND: stage is a uniform height above the first downstream stream (a weighted mean reference
 * for fractional routing). A cell is wet when `stage - HAND` is positive. Missing drainage or
 * unresolved routing leaves NaN depth and zero validity. Both routes stop at an unobserved DEM
 * cell. An observed stream terminates routing even if its outgoing direction is unresolved.
 * In D8, the invalid-cell marker takes precedence over stream membership. Explicit D8 budgets
 * take a separate pointer snapshot each round. Barriers exclude cells from the screen.
 * Use barrier-conditioned routing inputs when a barrier should change the drainage references.
 * Resolved HAND cells remain usable when another path is unresolved.
 *
 * `output.status.complete` is one when the stage is usable, iteration converged and all known
 * wet depths are representable. The documented exclusions for nodata and known missing drainage
 * are part of a complete result. Integer DEMs shift their origin before float32 conversion.
 * Observed integer samples outside the exact centered range of ±2²⁴, or whose calibration is
 * nonfinite, clear completeness and are treated as unobserved. Invalid per-frame stage clears
 * validity across the raster.
 *
 * Per-frame: stage and the contents of elevation, masks, routing inputs and output views.
 * Compile-time: ID, grid, mode, connectivity, budget, direction encoding, elevation metadata,
 * view layouts and which optional inputs are supplied. No horizontal distances are computed.
 */
export function addTerrainStaticInundationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTerrainStaticInundationProps
): GPUTerrainStaticInundationResult {
  return addPreparedRecipe(
    graph,
    snapshotStaticInundationProps(graph, props),
    declareStaticInundation
  );
}

function validatePortOwners<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: Record<string, unknown>
): void {
  for (const [name, view] of Object.entries(views)) {
    if (isGraphDataView(view) || isGraphVectorView(view)) {
      validateGraphViewsBelongToGraph(`${id} ${name}`, graph, [view]);
    }
  }
}

function snapshotStaticInundationProps<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTerrainStaticInundationProps
): GPUTerrainStaticInundationProps & {id: string} {
  const {mode} = props;
  const captured = captureConstructionFields(props, [
    'id',
    'grid',
    'elevation',
    'parameters',
    'barrierMask',
    'output'
  ]);
  const id = captured.id ?? STATIC_INUNDATION_ID;
  validateRequirement(
    id,
    mode === 'connected-stage' || mode === 'hand',
    "mode must be 'connected-stage' or 'hand'"
  );
  validateRequirement(
    id,
    Array.isArray(captured.grid?.affine),
    'grid must provide six affine coefficients'
  );
  const grid = snapshotRasterGrid(captured.grid);
  validateRequirement(
    id,
    captured.elevation?.storage != null,
    'elevation must provide a raster band with storage'
  );
  const elevation = snapshotRasterBand(captured.elevation);
  if (elevation.storage.kind === 'texture') {
    validateRequirement(
      id,
      elevation.storage.view?.texture.graph === graph,
      'elevation.storage.view must belong to the target graph'
    );
  }
  validateRequirement(
    id,
    captured.output != null,
    'output must provide wetExtent, depth, validity and status'
  );
  const destinations = captureConstructionFields(captured.output, [
    'wetExtent',
    'depth',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    destinations.status != null,
    'output.status must provide complete and three iteration views'
  );
  const status = captureWritableStatusFields(id, destinations.status, [
    'complete',
    'converged',
    'iterationCount',
    'iterationLimitReached'
  ]);
  const output = Object.freeze({...destinations, status});
  const {parameters, barrierMask} = captured;
  const common = {id, grid, elevation, parameters, barrierMask, output};
  validatePortOwners(graph, id, {
    'elevation.storage.values':
      elevation.storage.kind === 'buffer' ? elevation.storage.values : undefined,
    'elevation.validity': elevation.validity,
    parameters,
    barrierMask,
    ...getOutputViews(output)
  });
  if (mode === 'connected-stage') {
    const route = captureConstructionFields(props, [
      'sourceMask',
      'connectivity',
      'maximumIterations'
    ]);
    validatePortOwners(graph, id, {sourceMask: route.sourceMask});
    return {...common, ...route, mode};
  }
  const route = captureConstructionFields(props, [
    'flowDirections',
    'flowFractions',
    'directionEncoding',
    'streams',
    'maximumIterations'
  ]);
  validatePortOwners(graph, id, {
    flowDirections: route.flowDirections,
    flowFractions: route.flowFractions,
    streams: route.streams
  });
  return {...common, ...route, mode};
}

function getStatusViews(status: GPUTerrainStaticInundationOutput['status']) {
  return {
    'output.status.complete': status.complete,
    'output.status.converged': status.converged,
    'output.status.iterationCount': status.iterationCount,
    'output.status.iterationLimitReached': status.iterationLimitReached
  };
}

function getOutputViews(output: GPUTerrainStaticInundationOutput) {
  return {
    'output.depth': output.depth,
    'output.wetExtent': output.wetExtent,
    'output.validity': output.validity,
    ...getStatusViews(output.status)
  };
}

function declareStaticInundation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTerrainStaticInundationProps & {id: string}
): GPUTerrainStaticInundationResult {
  const {id, mode, grid, elevation, parameters, barrierMask, output} = props;
  const {complete, ...iterationStatus} = captureConstructionFields(output.status, [
    'complete',
    'converged',
    'iterationCount',
    'iterationLimitReached'
  ]);
  validateRequirement(id, graph.device.type === 'webgpu', 'graph.device.type must be webgpu');
  const cellCount = validateRasterGrid(id, grid);
  validateRequirement(id, Boolean(elevation.id), 'elevation.id must be nonempty');
  new GPURaster({id, metadata: grid, bands: [{...elevation, id: 'elevation'}]});
  if (elevation.storage.kind === 'texture') {
    validateRequirement(
      id,
      (elevation.storage.view.texture.usage & Texture.SAMPLE) !== 0,
      'elevation.storage.view.texture.usage must include Texture.SAMPLE'
    );
  }
  if (elevation.scale !== undefined) validateFiniteNumber(id, 'elevation.scale', elevation.scale);
  if (elevation.offset !== undefined)
    validateFiniteNumber(id, 'elevation.offset', elevation.offset);
  const calibration =
    elevation.format === 'float32'
      ? undefined
      : getCenteredIntegerCalibration(
          elevation.format,
          elevation.scale ?? 1,
          elevation.offset ?? 0
        );
  if (calibration) validateFiniteNumber(id, 'elevation centered offset', calibration.offset);
  validatePackedPort(
    id,
    'parameters',
    parameters,
    'float32',
    GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH
  );
  if (barrierMask) validatePackedPort(id, 'barrierMask', barrierMask, 'uint32', cellCount);
  validatePackedPort(id, 'output.depth', output.depth, 'float32', cellCount);
  validatePackedPort(id, 'output.wetExtent', output.wetExtent, 'uint32', cellCount);
  validatePackedPort(id, 'output.validity', output.validity, 'uint32', cellCount);
  for (const [name, view] of Object.entries(getStatusViews(output.status))) {
    validatePackedPort(id, name, view, 'uint32', 1);
  }
  const outputViews = getOutputViews(output);
  const outputOwners = new Set<ReturnType<typeof getGraphViewBufferIdentity>>();
  for (const [name, view] of Object.entries(outputViews)) {
    const owner = getGraphViewBufferIdentity(view);
    validateRequirement(id, !outputOwners.has(owner), `${name} must use a separate output buffer`);
    outputOwners.add(owner);
  }

  const inputs = {
    'elevation.storage.values':
      elevation.storage.kind === 'buffer' ? elevation.storage.values : undefined,
    'elevation.validity': elevation.validity,
    parameters,
    barrierMask
  };
  const builder = new RecipeBuilder(graph);
  if (mode === 'connected-stage') {
    const connectivity = props.connectivity ?? 4;
    const maximumIterations = props.maximumIterations ?? Math.ceil(Math.log2(cellCount)) + 2;
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 8,
      'connectivity must be 4 or 8'
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      MAXIMUM_CONNECTED_STAGE_ITERATIONS
    );
    validatePackedPort(id, 'sourceMask', props.sourceMask, 'uint32', cellCount);
    const connectedInputs = {...inputs, sourceMask: props.sourceMask};
    validateGraphOutputsDisjointFromInputs(id, outputViews, connectedInputs);
    validateTerrainBindings(
      graph,
      id,
      {...connectedInputs, ...outputViews},
      {
        'classification scratch': cellCount * STATIC_INUNDATION_CLASSIFICATION_WORDS * 4
      }
    );
    const preparedElevation = getStaticInundationElevationNodes(
      graph,
      id,
      grid,
      elevation,
      calibration
    );
    builder.addGlue('prepare-elevation', preparedElevation.nodes);
    const screen = builder.add(
      new GPUTerrainStaticInundationScreen(
        {...props, connectivity, maximumIterations},
        preparedElevation
      )
    );
    const estimatedCommandNodeCount =
      preparedElevation.nodes.length + screen.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    return {
      contributors: builder.contributors,
      outputs: output,
      intermediates: {},
      status: {
        stages: [
          {stage: 'connected-components', status: iterationStatus},
          {stage: 'static-inundation-screen', status: {complete}}
        ]
      },
      estimatedCommandNodeCount
    };
  }

  const {flowDirections, flowFractions, directionEncoding, streams, maximumIterations} = props;
  validateRequirement(
    id,
    Boolean(flowDirections) !== Boolean(flowFractions),
    'flowDirections and flowFractions require exactly one routing input'
  );
  validateRequirement(
    id,
    !flowFractions || directionEncoding === undefined,
    'directionEncoding requires flowDirections'
  );
  validateTerrainFlowDirectionEncoding(id, directionEncoding);
  validatePackedPort(id, 'streams', streams, 'uint32', cellCount);
  if (flowDirections) validatePackedPort(id, 'flowDirections', flowDirections, 'uint32', cellCount);
  if (flowFractions)
    validatePackedPort(id, 'flowFractions', flowFractions, 'float32', cellCount * 8);
  const handInputs = {
    ...inputs,
    flowDirections,
    flowFractions,
    streams
  };
  validateGraphOutputsDisjointFromInputs(id, outputViews, handInputs);
  validateTerrainBindings(
    graph,
    id,
    {...handInputs, ...outputViews},
    {
      'per-cell scratch': cellCount * 4
    }
  );
  const preparedElevation = getStaticInundationElevationNodes(
    graph,
    id,
    grid,
    elevation,
    calibration
  );
  builder.addGlue('prepare-elevation', preparedElevation.nodes);
  const heightAboveDrainage = createTransientView(
    graph,
    `${id}-internal-hand`,
    'float32',
    cellCount
  );
  const drainageNodeCount = flowDirections
    ? addStaticInundationD8Stages(graph, builder, {
        id,
        grid,
        elevation: preparedElevation.band,
        flowDirections,
        streams,
        maximumIterations,
        directionEncoding,
        heightAboveDrainage,
        status: iterationStatus
      })
    : builder.add(
        new GPUTerrainHeightAboveDrainage({
          id: `${id}-internal-drainage`,
          grid,
          elevation: preparedElevation.band,
          flowFractions,
          streams,
          maximumIterations,
          output: {heightAboveDrainage, status: iterationStatus}
        })
      ).estimatedCommandNodeCount;
  const screen = builder.add(
    new GPUTerrainStaticInundationScreen({...props, heightAboveDrainage}, preparedElevation)
  );
  const estimatedCommandNodeCount =
    preparedElevation.nodes.length + drainageNodeCount + screen.estimatedCommandNodeCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {heightAboveDrainage},
    status: {
      stages: [
        {stage: 'height-above-drainage', status: iterationStatus},
        {stage: 'static-inundation-screen', status: {complete}}
      ]
    },
    estimatedCommandNodeCount
  };
}
