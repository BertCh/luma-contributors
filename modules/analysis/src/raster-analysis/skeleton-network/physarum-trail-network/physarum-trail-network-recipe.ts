// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURasterThreshold, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  addPreparedRecipe,
  capturePreparedRecipeStatusFields,
  writeRecipeParameters
} from '../../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../../analysis-core/graph-support/recipe-builder';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGraphViewChunks,
  GPUParameterBuffer,
  isGraphDataView,
  isGraphVectorView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUPhysarumNetworkState, GPUPhysarumNetworkStatus} from '../../physarum-network/index';
import {snapshotRasterGrid} from '../../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  GPURasterSkeletonNetwork,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS,
  type GPURasterSkeletonNetworkOutput,
  type GPURasterSkeletonNetworkProps
} from '../gpu-raster-skeleton-network';
import {
  packSkeletonNetworkParameters,
  SKELETON_NETWORK_PARAMETER_LENGTH
} from '../skeleton-network-parameters';
import {
  getPhysarumTrailNetworkStatusNode,
  getPhysarumTrailThresholdGuardNode
} from './physarum-trail-network-kernels';

const TRAIL_NETWORK_ID = 'physarum-trail-network';
const INPUT_STATUS_FIELDS = [
  'iterationCount',
  'iterationLimitReached',
  'invalidCount',
  'complete'
] as const;
const NETWORK_STATUS_FIELDS = [
  'complete',
  'approximation',
  'converged',
  'iterationCount',
  'iterationLimitReached'
] as const;
const COMPACT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const EDGE_STATUS_FIELDS = [
  ...COMPACT_STATUS_FIELDS,
  'vertexCount',
  'requiredVertexCount'
] as const;

export type GPUPhysarumTrailNetworkRecipeProps = Pick<
  GPURasterSkeletonNetworkProps,
  | 'id'
  | 'grid'
  | 'cellSizeMode'
  | 'spatialContext'
  | 'localOrigin'
  | 'maximumIterations'
  | 'maximumThinningIterations'
> & {
  /** Raw deposited trail. Use the simulation's combined output validity when available. */
  input: GPUPhysarumNetworkState['trail'];
  /** Physarum diagnostics. On zero steps, a certificate must cover the retained snapshot. */
  inputStatus: Pick<
    GPUPhysarumNetworkStatus,
    'iterationCount' | 'iterationLimitReached' | 'invalidCount'
  > &
    GPUCompletenessStatusPort;
  /** One float32 value. Valid trail cells strictly above it become foreground. */
  threshold: GraphDataView<'float32'>;
  /** Caller-owned float32 parameter buffer of length 10, initialized by the recipe from grid. */
  parameters: GPUParameterBuffer<'float32'>;
  /** Initial minimum spur length. Defaults to zero (keep all spurs). */
  minimumSpurLength?: number;
  /** Caller-owned network and status. complete certifies the entire recipe. */
  output: GPURasterSkeletonNetworkOutput;
};

export type GPUPhysarumTrailNetworkRecipeResult = GPURecipeResult<
  GPURasterSkeletonNetworkOutput,
  {thresholded: GPURasterBufferBand<'uint32'>}
> & {
  /** Upper bound including the three recipe passes and the expanded skeleton stages. */
  estimatedCommandNodeCount: number;
};

/**
 * Extract an undirected network from a previously initialized or simulated trail. Schedule this
 * recipe after the writer of the deposited field and its diagnostics. Invalid cells and
 * nonfinite concentrations are background. The source band and simulation state are read-only.
 * GPURasterSkeletonNetwork thins the mask and publishes the source row-major start and end cells
 * in edges.sourceFeatureRows and edges.endAttachmentCells. Their paths and node positions follow
 * the source grid's affine and pixel interpretation, relative to localOrigin.
 *
 * output.status.complete requires a finite threshold, no skipped agents or clipped step request,
 * and a complete skeleton network. If supplied, inputStatus.complete must be one. A zero-step
 * submission requires a caller-provided certificate for the retained snapshot because Physarum
 * resets its submission diagnostics without changing the trail. Incomplete runs still publish
 * the current network. A nonfinite threshold yields an empty network.
 * Physarum's converged diagnostic is always zero because it runs for a requested step count.
 *
 * Compile-time: grid shape and pixel interpretation, band layout, spatial context, local origin,
 * cell size mode, iteration budgets and view shapes. Per frame: concentrations, validity, input
 * status, threshold, and packed affine and spur length. Repack with the standalone skeleton
 * parameter packer and the same compile-time grid conventions to update affine or spur length.
 */
export function addPhysarumTrailNetworkRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPhysarumTrailNetworkRecipeProps
): GPUPhysarumTrailNetworkRecipeResult {
  const prepared = prepareTrailNetworkProps(graph, props);
  const result = addPreparedRecipe(graph, prepared, declarePhysarumTrailNetwork, 'declared');
  return {...result, outputs: prepared.output};
}

function prepareTrailNetworkProps<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  original: GPUPhysarumTrailNetworkRecipeProps
) {
  const props = captureConstructionFields(original, [
    'id',
    'grid',
    'input',
    'inputStatus',
    'threshold',
    'parameters',
    'minimumSpurLength',
    'cellSizeMode',
    'spatialContext',
    'localOrigin',
    'maximumIterations',
    'maximumThinningIterations',
    'output'
  ]);
  const id = props.id ?? TRAIL_NETWORK_ID;
  validateRequirement(
    id,
    Array.isArray(props.grid?.affine),
    'grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(props.grid);
  const {width, height} = grid;
  const maximumCells = GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS;
  validateCapacity(id, 'grid.width', width, 1, maximumCells);
  validateCapacity(id, 'grid.height', height, 1, maximumCells);
  const cellCount = width * height;
  validateCapacity(id, 'grid cells', cellCount, 1, maximumCells);

  const input = snapshotTrailBand(id, props.input, cellCount);
  validateRequirement(
    id,
    props.inputStatus != null && typeof props.inputStatus === 'object',
    'inputStatus must contain iterationCount, iterationLimitReached and invalidCount'
  );
  const inputStatus = captureConstructionFields(props.inputStatus, INPUT_STATUS_FIELDS);
  for (const field of ['iterationCount', 'iterationLimitReached', 'invalidCount'] as const) {
    validateTrailView(id, `inputStatus.${field}`, inputStatus[field], 'uint32', 1);
  }
  if (inputStatus.complete !== undefined) {
    validateTrailView(id, 'inputStatus.complete', inputStatus.complete, 'uint32', 1);
  }
  const {threshold, parameters} = props;
  validateTrailView(id, 'threshold', threshold, 'float32', 1);
  validateRequirement(
    id,
    parameters instanceof GPUParameterBuffer && parameters.format === 'float32',
    'parameters must be a caller-owned float32 GPUParameterBuffer'
  );
  validateViewLength(id, 'parameters', parameters, SKELETON_NETWORK_PARAMETER_LENGTH);
  const parameterValues = packSkeletonNetworkParameters(id, {
    grid,
    spatialContext: props.spatialContext,
    localOrigin: props.localOrigin,
    cellSizeMode: props.cellSizeMode,
    minimumSpurLength: props.minimumSpurLength
  });
  const output = snapshotTrailOutput(id, props.output);
  // Name consumed ports before the shared preparation graph maps their resources.
  const views = {
    ...getTrailInputViews(input, inputStatus, threshold),
    ...getTrailOutputViews(output)
  };
  for (const [path, view] of Object.entries(views)) {
    if (isGraphDataView(view) || isGraphVectorView(view)) {
      validateRequirement(
        id,
        getGraphViewChunks(view).every(chunk => chunk.buffer.graph === graph),
        `${path} must belong to the target graph`
      );
    }
  }
  return {...props, id, grid, cellCount, input, inputStatus, output, parameterValues};
}

function declarePhysarumTrailNetwork<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ReturnType<typeof prepareTrailNetworkProps>
): GPUPhysarumTrailNetworkRecipeResult {
  const {id, grid, cellCount, input, inputStatus, threshold, parameters, output, parameterValues} =
    props;
  const parameterView = parameters.importToGraph(graph, `${id}-parameters`);
  const thresholded: GPURasterBufferBand<'uint32'> = {
    id: `${id}-thresholded`,
    format: 'uint32',
    storage: {
      kind: 'buffer',
      values: createTransientView(graph, `${id}-threshold-mask`, 'uint32', cellCount)
    },
    validity: input.validity
  };
  const classify = new GPURasterThreshold({
    id: `${id}-threshold`,
    width: grid.width,
    height: grid.height,
    input,
    threshold,
    inclusive: false,
    output: thresholded.storage.values
  });
  const word = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', 1);
  const skeletonComplete = word('skeleton-complete');
  const physarumComplete = word('physarum-complete');
  const thresholdComplete = word('threshold-complete');
  const skeletonStatus = {...output.status, complete: skeletonComplete};
  const network = new GPURasterSkeletonNetwork({
    id,
    grid,
    input: thresholded,
    parameters: parameterView,
    spatialContext: props.spatialContext,
    localOrigin: props.localOrigin,
    cellSizeMode: props.cellSizeMode,
    maximumIterations: props.maximumIterations,
    maximumThinningIterations: props.maximumThinningIterations,
    output: {...output, status: skeletonStatus}
  });
  const inputViews = getTrailInputViews(input, inputStatus, threshold);
  // Initialization writes the parameter buffer. It must also be disjoint from borrowed inputs.
  validateGraphOutputsDisjointFromInputs(id, {parameters: parameterView}, inputViews);
  const outputViews = getTrailOutputViews(output);
  const allInputs = {...inputViews, parameters: parameterView};
  validateGraphOutputsDisjointFromInputs(id, outputViews, allInputs);
  validateWritableImportHandles(id, outputViews, allInputs);
  validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
  const graphViews = [...Object.values(allInputs), ...Object.values(outputViews)];
  validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must be WebGPU');
  validateRasterStorageBindings(graph, id, graphViews, {'threshold mask': cellCount * 4});
  const estimatedCommandNodeCount = network.estimatedCommandNodeCount + 3;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);

  const builder = new RecipeBuilder(graph);
  builder.addAdapter(target => classify.addToGraph(target));
  builder.addGlue(
    'guard-threshold',
    getPhysarumTrailThresholdGuardNode(
      graph,
      id,
      input.storage.values,
      threshold,
      thresholded.storage.values,
      thresholdComplete
    )
  );
  builder.add(network);
  builder.addGlue(
    'trail-network-status',
    getPhysarumTrailNetworkStatusNode(
      graph,
      id,
      inputStatus,
      skeletonComplete,
      physarumComplete,
      thresholdComplete,
      output.status.complete
    )
  );
  writeRecipeParameters(graph, parameters, parameterValues);
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {thresholded},
    estimatedCommandNodeCount,
    status: {
      stages: [
        {stage: 'physarum', status: {...inputStatus, complete: physarumComplete}},
        {stage: 'threshold', status: {complete: thresholdComplete}},
        {stage: 'skeleton-network', status: skeletonStatus},
        {stage: 'nodes', status: {...output.nodes.status}},
        {stage: 'edges', status: {...output.edges.status}},
        {stage: 'trail-network', status: {complete: output.status.complete}}
      ]
    }
  };
}

function getTrailInputViews(
  input: GPUPhysarumTrailNetworkRecipeProps['input'],
  inputStatus: GPUPhysarumTrailNetworkRecipeProps['inputStatus'],
  threshold: GraphDataView<'float32'>
) {
  return {
    'input.storage.values': input.storage.values,
    'input.validity': input.validity,
    'inputStatus.iterationCount': inputStatus.iterationCount,
    'inputStatus.iterationLimitReached': inputStatus.iterationLimitReached,
    'inputStatus.invalidCount': inputStatus.invalidCount,
    'inputStatus.complete': inputStatus.complete,
    threshold
  };
}

function snapshotTrailBand(
  id: string,
  input: GPUPhysarumTrailNetworkRecipeProps['input'],
  cellCount: number
) {
  const band =
    input && typeof input === 'object'
      ? captureConstructionFields(input, [
          'id',
          'format',
          'storage',
          'validity',
          'scale',
          'offset',
          'noDataValue'
        ])
      : undefined;
  const storage =
    band?.storage && typeof band.storage === 'object'
      ? captureConstructionFields(band.storage, ['kind', 'values'])
      : undefined;
  validateRequirement(
    id,
    band?.format === 'float32' && storage?.kind === 'buffer',
    'input must be a buffer-backed float32 raster band'
  );
  validateRequirement(
    id,
    band.scale === undefined && band.offset === undefined && band.noDataValue === undefined,
    'input.scale, input.offset and input.noDataValue must be omitted for raw Physarum concentrations'
  );
  validateTrailView(id, 'input.storage.values', storage.values, 'float32', cellCount);
  if (band.validity !== undefined) {
    validateTrailView(id, 'input.validity', band.validity, 'uint32', cellCount);
  }
  return {...band, storage};
}

function validateTrailView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: TRAIL_NETWORK_ID}, path);
  validateViewLength(id, path, view, length);
}

function snapshotTrailOutput(id: string, output: GPURasterSkeletonNetworkOutput) {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must contain nodes, edges and status'
  );
  const {nodes, edges, status} = captureConstructionFields(output, ['nodes', 'edges', 'status']);
  validateRequirement(
    id,
    nodes != null && typeof nodes === 'object',
    'output.nodes must contain positions and status'
  );
  validateRequirement(
    id,
    edges != null && typeof edges === 'object',
    'output.edges must contain edge geometry, provenance and status'
  );
  const capturedNodes = captureConstructionFields(nodes, ['positions', 'status']);
  const capturedEdges = captureConstructionFields(edges, [
    'endpoints',
    'polylineOffsets',
    'vertices',
    'lengths',
    'sourceFeatureRows',
    'endAttachmentCells',
    'status'
  ]);
  for (const [path, record] of [
    ['output.status', status],
    ['output.nodes.status', capturedNodes.status],
    ['output.edges.status', capturedEdges.status]
  ] as const) {
    validateRequirement(
      id,
      record != null && typeof record === 'object',
      `${path} must be a status record`
    );
  }
  const capturedStatus = capturePreparedRecipeStatusFields(id, status, NETWORK_STATUS_FIELDS);
  validateTrailView(id, 'output.status.complete', capturedStatus.complete, 'uint32', 1);
  return {
    nodes: {
      positions: capturedNodes.positions,
      status: capturePreparedRecipeStatusFields(
        id,
        capturedNodes.status,
        COMPACT_STATUS_FIELDS,
        'output.nodes.status'
      )
    },
    edges: {
      ...capturedEdges,
      status: capturePreparedRecipeStatusFields(
        id,
        capturedEdges.status,
        EDGE_STATUS_FIELDS,
        'output.edges.status'
      )
    },
    status: capturedStatus
  };
}

function getTrailOutputViews(
  output: GPURasterSkeletonNetworkOutput
): Record<string, GraphDataView> {
  const {status: edgeStatus, ...edgeViews} = output.edges;
  return {
    'output.nodes.positions': output.nodes.positions,
    ...Object.fromEntries(
      [
        ['output.edges', edgeViews],
        ['output.status', output.status],
        ['output.nodes.status', output.nodes.status],
        ['output.edges.status', edgeStatus]
      ].flatMap(([path, record]) =>
        Object.entries(record).map(([field, view]) => [`${path}.${field}`, view])
      )
    )
  };
}
