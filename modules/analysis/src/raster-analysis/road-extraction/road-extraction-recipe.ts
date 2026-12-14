// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterClosing,
  GPURasterThreshold,
  type GPURasterBufferBand
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUNetworkTopology,
  GPUNodedNetworkTopologyPort
} from '../../analysis-core/contracts/network-topology';
import type {GPULineGeometryPort, GPUPackedGeometryPort} from '../../analysis-core/contracts/ports';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUOverflowStatusPort,
  GPURecipeStageStatusPort
} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {GPURasterReconstruction} from '../gpu-raster-reconstruction';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPURasterSkeletonNetwork,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS,
  type GPURasterSkeletonNetworkOutput,
  type GPURasterSkeletonNetworkProps
} from '../skeleton-network/index';
import {
  getRoadBinaryMaskNode,
  getRoadCSRNodes,
  getRoadNodingGeometryNodes,
  getRoadPublicationNodes,
  getRoadReconstructionInputNode
} from './road-extraction-kernels';
import {
  DEFAULT_MAXIMUM_HYSTERESIS_ITERATIONS,
  GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS,
  GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS,
  ROAD_EXTRACTION_ID,
  ROAD_EXTRACTION_THRESHOLD_COUNT
} from './road-extraction-parameters';
import type {
  GPURoadTilePreparationMask,
  GPURoadTilePreparationOutput
} from './tiled-preparation/gpu-road-tile-preparation';

export {
  GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS,
  GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS
} from './road-extraction-parameters';

const STATUS_FIELDS = ['count', 'complete', 'overflow'] as const;
const COMPACT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const EDGE_STATUS_FIELDS = [
  ...COMPACT_STATUS_FIELDS,
  'vertexCount',
  'requiredVertexCount'
] as const;
const SKELETON_STATUS_FIELDS = [
  'complete',
  'approximation',
  'converged',
  'iterationCount',
  'iterationLimitReached'
] as const;
/** One radix sort, four connector kernels, one connector scan and the fixed recipe passes. */
const ADAPTER_COMMAND_NODE_ALLOWANCE = 304;

export type GPURoadExtractionRecipeOutput = {
  /** Undirected topology and original attachment geometry for provenance. */
  skeleton: GPURasterSkeletonNetworkOutput;
  /** Capacity-sized CSR storage. Weights are edge lengths and spare node rows are empty. */
  csrStorage: Omit<GPUNetworkTopology, 'nodePositions'>;
  /** Noding destinations: one offset per skeleton edge plus sentinel, and space for up to two
   * connector vertices per edge in addition to the raw vertex capacity. */
  noding: Pick<GPUPackedGeometryPort<GPULineGeometryPort>, 'positions' | 'lineOffsets'>;
  /**
   * count is the number of live directed CSR slots (one per self-edge). complete certifies the
   * whole recipe: usable thresholds, converged hysteresis and skeleton, and no skeleton capacity
   * loss. overflow reports skeleton node, edge or vertex capacity loss.
   */
  status: Required<
    Pick<GPUCardinalityPort, 'count'> & GPUCompletenessStatusPort & GPUOverflowStatusPort
  >;
};

/** Live-count-bearing routing handoff with separate build completeness and capacity evidence. */
export type GPURoadExtractionRoutingPort = GPUNodedNetworkTopologyPort & {
  status: Required<NonNullable<GPUNodedNetworkTopologyPort['status']> & GPUCompletenessStatusPort>;
};

export type GPURoadExtractionRecipeProps = Pick<
  GPURasterSkeletonNetworkProps,
  | 'id'
  | 'grid'
  | 'cellSizeMode'
  | 'spatialContext'
  | 'localOrigin'
  | 'maximumIterations'
  | 'maximumThinningIterations'
> & {
  /** Calibrated probabilities in [0, 1]. Nonfinite, out-of-range or invalid samples are missing. */
  input: GPURasterBufferBand<'float32'>;
  /** Two float32 values, lowThreshold then highThreshold. See getGPURoadExtractionThresholdValues. */
  thresholds: GraphDataView<'float32'>;
  /** Affine and minimumSpurLength, packed by getGPURasterSkeletonNetworkParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Radius of square dilation then erosion, 0 to 8 pixels. Default 1. Zero bypasses closing. */
  closingRadius?: number;
  /** Maximum eight-neighbour reconstruction rounds, 1 to 1024. Default 64. */
  maximumHysteresisIterations?: number;
  /** All terminal views belong to the caller. */
  output: GPURoadExtractionRecipeOutput;
};

export type GPUPreparedRoadExtractionRecipeProps = Omit<
  GPURoadExtractionRecipeProps,
  'input' | 'thresholds' | 'closingRadius' | 'maximumHysteresisIterations'
> & {
  /** One tile's masks and the producer's batch status, retained by view identity. */
  preparation: GPURoadTilePreparationMask & {status: GPURoadTilePreparationOutput['status']};
};

type RoadPreparationInput =
  | (Pick<
      GPURoadExtractionRecipeProps,
      'input' | 'thresholds' | 'closingRadius' | 'maximumHysteresisIterations'
    > & {kind: 'probability'})
  | {kind: 'prepared'; preparation: GPUPreparedRoadExtractionRecipeProps['preparation']};

export type GPURoadExtractionRecipeResult = GPURecipeResult<
  GPURoadExtractionRecipeOutput & {
    /** Exact per-cell evidence for cross-tile retracing, before local thinning or contraction. */
    stitchingMask: {values: GraphDataView<'uint32'>; validity: GraphDataView<'uint32'>};
    /** Packed lines with connectors to the contracted representatives, for planar noding. */
    lines: GPUPackedGeometryPort<GPULineGeometryPort>;
    /** Live-row adjacency and build evidence for routing. */
    routing: GPURoadExtractionRoutingPort;
  },
  {
    /** Reconstructed binary road mask before closing. */
    hysteresis: GPURasterBufferBand<'uint32'>;
    /** Binary road mask after closing, or the hysteresis band for a zero radius. */
    closed: GPURasterBufferBand<'uint32'>;
  }
> & {
  /** Upper bound on the expanded command graph, including published primitives. */
  estimatedCommandNodeCount: number;
};

/**
 * Extracts an undirected road/path network from one road-probability raster. Weak cells connected
 * to a strong seed by an eight-neighbour weak corridor survive hysteresis. Square closing fills
 * small gaps with a clamped exterior and skips missing neighbours; missing centres stay missing.
 * The skeleton stage thins, merges adjacent junction cells and prunes short terminal branches.
 * It inherits Zhang–Suen thinning's loss of isolated 2 × 2 blocks and some two-pixel strokes.
 *
 * Per-frame: values, source validity, both thresholds and the packed affine and spur parameters.
 * Compile-time: dimensions, pixel interpretation, spatial context, localOrigin, cellSizeMode,
 * band metadata, closing radius, iteration budgets and view shapes. Node positions follow the
 * raster affine relative to localOrigin. CSR costs exclude travel inside contracted junctions.
 * On an iteration limit the recipe publishes the current network with complete = 0. A malformed
 * threshold pair supplied directly to the GPU produces an empty network with complete = 0.
 */
export function addRoadExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURoadExtractionRecipeProps
): GPURoadExtractionRecipeResult {
  return addPreparedRecipe(graph, props, (target, original) =>
    declareRoadExtractionRecipe(target, original, {
      kind: 'probability',
      ...captureConstructionFields(original, [
        'input',
        'thresholds',
        'closingRadius',
        'maximumHysteresisIterations'
      ])
    })
  );
}

/** Traces one already prepared core and forwards the preparation's completeness to the stitcher. */
export function addPreparedRoadExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPreparedRoadExtractionRecipeProps
): GPURoadExtractionRecipeResult {
  return addPreparedRecipe(graph, props, (target, original) =>
    declareRoadExtractionRecipe(target, original, {
      kind: 'prepared',
      preparation: original.preparation
    })
  );
}

function declareRoadExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  original: GPURoadExtractionRecipeProps | GPUPreparedRoadExtractionRecipeProps,
  preparation: RoadPreparationInput
): GPURoadExtractionRecipeResult {
  const props = captureConstructionFields(original, [
    'id',
    'grid',
    'parameters',
    'cellSizeMode',
    'spatialContext',
    'localOrigin',
    'maximumIterations',
    'maximumThinningIterations',
    'output'
  ]);
  const id = props.id ?? ROAD_EXTRACTION_ID;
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
  const output = snapshotRoadOutput(id, props.output);
  const {skeleton, csrStorage, noding, status} = output;
  validateRoadTopology(id, output, cellCount);

  const builder = new RecipeBuilder(graph);
  const stage =
    preparation.kind === 'probability'
      ? planRoadProbabilityPreparation(graph, builder, id, grid, preparation)
      : getPreparedRoadMasks(id, cellCount, preparation.preparation);
  const {hysteresis, closed, inputs, publication, stages} = stage;
  const {parameters} = props;
  const skeletonNetwork = new GPURasterSkeletonNetwork({
    id: `${id}-skeleton`,
    grid,
    input: closed,
    parameters,
    spatialContext: props.spatialContext,
    localOrigin: props.localOrigin,
    cellSizeMode: props.cellSizeMode,
    maximumIterations: props.maximumIterations,
    maximumThinningIterations: props.maximumThinningIterations,
    output: skeleton
  });
  const estimatedCommandNodeCount =
    stage.estimatedCommandNodeCount +
    skeletonNetwork.estimatedCommandNodeCount +
    ADAPTER_COMMAND_NODE_ALLOWANCE;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  const outputs = getRoadOutputViews(output);
  const borrowed = {...inputs, parameters};
  validateGraphOutputsDisjointFromInputs(id, outputs, borrowed);
  validateWritableImportHandles(id, outputs, borrowed);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  const statusWrites = {
    'output.status.count': status.count,
    'output.status.complete': status.complete
  };
  validateDisjointWritableViews(id, statusWrites, {strictAlignedBindings: true});
  // WebGPU checks writable versus read-only storage usage across the entire buffer per dispatch.
  validateWritableBuffersDisjointFromReadOnly(id, statusWrites, {
    'output.csrStorage.offsets': csrStorage.offsets,
    'output.skeleton.status.complete': skeleton.status.complete
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.skeleton.edges.polylineOffsets': skeleton.edges.polylineOffsets},
    {
      'output.skeleton.edges.status.count': skeleton.edges.status.count,
      'output.skeleton.edges.status.vertexCount': skeleton.edges.status.vertexCount
    }
  );
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.noding.lineOffsets': noding.lineOffsets},
    {'output.skeleton.edges.polylineOffsets': skeleton.edges.polylineOffsets}
  );
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.noding.positions': noding.positions},
    {
      'output.noding.lineOffsets': noding.lineOffsets,
      'output.skeleton.edges.polylineOffsets': skeleton.edges.polylineOffsets,
      'output.skeleton.edges.vertices': skeleton.edges.vertices,
      'output.skeleton.edges.endpoints': skeleton.edges.endpoints,
      'output.skeleton.edges.status.count': skeleton.edges.status.count,
      'output.skeleton.nodes.positions': skeleton.nodes.positions
    }
  );
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.status.overflow': status.overflow},
    {
      'output.skeleton.edges.status.overflow': skeleton.edges.status.overflow,
      'output.skeleton.nodes.status.overflow': skeleton.nodes.status.overflow
    }
  );
  const graphViews = [...Object.values(inputs), parameters, ...Object.values(outputs)];
  validateGraphViewsBelongToGraph(id, graph, graphViews);
  validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must be WebGPU');
  validateRequirement(
    id,
    graph.device.limits.maxStorageBuffersPerShaderStage >= 8,
    'graph.device maxStorageBuffersPerShaderStage must be at least 8'
  );
  validateRasterStorageBindings(graph, id, graphViews, {
    'probability preprocessing plane': preparation.kind === 'probability' ? cellCount * 4 : 0,
    'CSR slot plane': csrStorage.neighbors.length * 4,
    'noding connector scan': noding.lineOffsets.length * 4
  });

  if ('addStages' in stage) stage.addStages();
  builder.add(skeletonNetwork);
  builder.addGlue(
    'directed-csr',
    getRoadCSRNodes(graph, id, skeleton.edges, csrStorage, skeleton.edges.status.count)
  );
  const uncertainCount = createTransientView(graph, `${id}-routing-uncertain-count`, 'uint32', 1);
  builder.addGlue(
    'publish-network',
    getRoadPublicationNodes(graph, id, output, publication, uncertainCount)
  );
  builder.addGlue('noding-geometry', getRoadNodingGeometryNodes(graph, id, output));
  return {
    estimatedCommandNodeCount,
    contributors: builder.contributors,
    outputs: {
      ...output,
      stitchingMask: {values: closed.storage.values, validity: closed.validity},
      lines: {kind: 'lines', ...noding},
      routing: {
        topology: {...csrStorage, nodePositions: skeleton.nodes.positions},
        nodes: {status: skeleton.nodes.status},
        pieces: {status: skeleton.edges.status},
        status: {complete: status.complete, overflow: status.overflow, uncertainCount}
      }
    },
    intermediates: {hysteresis, closed},
    status: {
      stages: [
        ...stages,
        {stage: 'skeleton', status: skeleton.status},
        {stage: 'skeleton-nodes', status: skeleton.nodes.status},
        {stage: 'skeleton-edges', status: skeleton.edges.status},
        {stage: 'directed-csr', status: {count: status.count}}
      ]
    }
  };
}

function planRoadProbabilityPreparation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  builder: RecipeBuilder<Parameters>,
  id: string,
  grid: GPURoadExtractionRecipeProps['grid'],
  preparation: Extract<RoadPreparationInput, {kind: 'probability'}>
) {
  const {width, height} = grid;
  const cellCount = width * height;
  const closingRadius = preparation.closingRadius ?? 1;
  validateCapacity(
    id,
    'closingRadius',
    closingRadius,
    0,
    GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS
  );
  const maximumHysteresisIterations =
    preparation.maximumHysteresisIterations ?? DEFAULT_MAXIMUM_HYSTERESIS_ITERATIONS;
  validateCapacity(
    id,
    'maximumHysteresisIterations',
    maximumHysteresisIterations,
    1,
    GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS
  );
  const input = snapshotRoadInput(id, preparation.input, cellCount);
  const {thresholds} = preparation;
  validateSinglePackedView(
    thresholds,
    ['float32'],
    {id, contributor: ROAD_EXTRACTION_ID},
    'thresholds'
  );
  validateViewLength(id, 'thresholds', thresholds, ROAD_EXTRACTION_THRESHOLD_COUNT);
  const plane = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', cellCount);
  const floatPlane = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'float32', cellCount);
  const word = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', 1);
  const thresholdComplete = word('threshold-complete');
  const hysteresisStatus = {
    converged: word('hysteresis-converged'),
    iterationLimitReached: word('hysteresis-limit'),
    iterationCount: word('hysteresis-iteration')
  };
  const domain = plane('probability-domain');
  const candidates = plane('weak-candidates');
  const seeds = plane('strong-seeds');
  const marker = floatPlane('hysteresis-marker');
  const mask = floatPlane('hysteresis-constraint');
  const reconstructed = floatPlane('hysteresis-reconstructed');
  const reconstruction = new GPURasterReconstruction({
    id: `${id}-hysteresis`,
    grid,
    marker,
    mask,
    method: 'dilation',
    connectivity: 8,
    maximumIterations: maximumHysteresisIterations,
    output: {
      values: reconstructed,
      validity: plane('reconstruction-validity'),
      status: hysteresisStatus
    }
  });
  const hysteresis = binaryBand(`${id}-reconstructed-mask`, plane('hysteresis-mask'), domain);
  const closed =
    closingRadius === 0
      ? hysteresis
      : binaryBand(`${id}-closed-mask`, plane('closed-mask'), plane('closed-validity'));
  const addStages = () => {
    // The published thresholds handle calibrated values and nodata. The recipe adds the probability
    // domain and uses the two one-word views to classify weak and strong cells separately.
    const thresholdWord = (index: number) =>
      graph.createDataView(thresholds.buffer, {
        format: 'float32',
        length: 1,
        byteOffset: thresholds.byteOffset + index * 4
      });
    for (const stage of [
      new GPURasterThreshold({
        id: `${id}-domain`,
        width,
        height,
        input,
        operation: 'range',
        threshold: [0, 1],
        output: domain
      }),
      new GPURasterThreshold({
        id: `${id}-low-threshold`,
        width,
        height,
        input,
        threshold: thresholdWord(0),
        output: candidates
      }),
      new GPURasterThreshold({
        id: `${id}-high-threshold`,
        width,
        height,
        input,
        threshold: thresholdWord(1),
        output: seeds
      })
    ]) {
      builder.addAdapter(target => stage.addToGraph(target));
    }
    builder.addGlue(
      'prepare-hysteresis',
      getRoadReconstructionInputNode(graph, id, {
        thresholds,
        domain,
        candidates,
        seeds,
        marker,
        mask,
        thresholdComplete
      })
    );
    builder.add(reconstruction);
    builder.addGlue(
      'binary-mask',
      getRoadBinaryMaskNode(graph, id, reconstructed, hysteresis.storage.values)
    );
    if (closingRadius > 0) {
      const closing = new GPURasterClosing({
        id: `${id}-closing`,
        width,
        height,
        mode: 'binary',
        input: hysteresis,
        radius: closingRadius,
        structuringElement: 'square',
        borderMode: 'clamp',
        noDataPolicy: 'ignore',
        output: closed.storage.values,
        outputValidity: closed.validity
      });
      builder.addAdapter(target => closing.addToGraph(target));
    }
  };
  return {
    estimatedCommandNodeCount: reconstruction.estimatedCommandNodeCount,
    addStages,
    hysteresis,
    closed,
    inputs: {
      'input.storage.values': input.storage.values,
      'input.validity': input.validity,
      thresholds
    },
    publication: {thresholdComplete, converged: hysteresisStatus.converged},
    stages: [
      {stage: 'thresholds', status: {complete: thresholdComplete}},
      {stage: 'hysteresis', status: hysteresisStatus}
    ] satisfies GPURecipeStageStatusPort[]
  };
}

function getPreparedRoadMasks(
  id: string,
  cellCount: number,
  preparation: GPUPreparedRoadExtractionRecipeProps['preparation']
) {
  validateRequirement(
    id,
    preparation != null,
    'preparation must contain tile masks and batch status'
  );
  const captured = captureConstructionFields(preparation, [
    'hysteresis',
    'values',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    captured.status != null,
    'preparation.status must contain five uint32 scalars'
  );
  const status = captureConstructionFields(captured.status, [
    'complete',
    'validity',
    'converged',
    'iterationCount',
    'iterationLimitReached'
  ]);
  const inputs = {
    'preparation.hysteresis': captured.hysteresis,
    'preparation.values': captured.values,
    'preparation.validity': captured.validity,
    'preparation.status.complete': status.complete,
    'preparation.status.validity': status.validity,
    'preparation.status.converged': status.converged,
    'preparation.status.iterationCount': status.iterationCount,
    'preparation.status.iterationLimitReached': status.iterationLimitReached
  };
  for (const [path, view] of Object.entries(inputs)) {
    validateSinglePackedView(view, ['uint32'], {id, contributor: ROAD_EXTRACTION_ID}, path);
    validateViewLength(id, path, view, path.startsWith('preparation.status.') ? 1 : cellCount);
  }
  return {
    estimatedCommandNodeCount: 0,
    hysteresis: binaryBand(`${id}-hysteresis-mask`, captured.hysteresis, captured.validity),
    closed: binaryBand(`${id}-closed-mask`, captured.values, captured.validity),
    inputs,
    publication: {thresholdComplete: status.complete, converged: status.converged},
    stages: [{stage: 'preparation', status}] satisfies GPURecipeStageStatusPort[]
  };
}

function binaryBand(
  id: string,
  values: GraphDataView<'uint32'>,
  validity: GraphDataView<'uint32'>
) {
  return {id, format: 'uint32', storage: {kind: 'buffer', values}, validity} as const;
}

function snapshotRoadInput(id: string, input: GPURasterBufferBand<'float32'>, cellCount: number) {
  validateRequirement(id, input != null, 'input must be a buffer-backed float32 raster band');
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    band.format === 'float32' && band.storage?.kind === 'buffer',
    'input must be a buffer-backed float32 raster band'
  );
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  const identity = {id, contributor: ROAD_EXTRACTION_ID};
  validateSinglePackedView(storage.values, ['float32'], identity, 'input.storage.values');
  validateViewLength(id, 'input.storage.values', storage.values, cellCount);
  if (band.validity !== undefined) {
    validateSinglePackedView(band.validity, ['uint32'], identity, 'input.validity');
    validateViewLength(id, 'input.validity', band.validity, cellCount);
  }
  validateFiniteNumber(id, 'input.scale', band.scale ?? 1);
  validateFiniteNumber(id, 'input.offset', band.offset ?? 0);
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, 'input.noDataValue', band.noDataValue);
  }
  return {...band, storage};
}

function snapshotRoadOutput(id: string, input: GPURoadExtractionRecipeOutput) {
  validateRequirement(
    id,
    input != null,
    'output must contain skeleton, csrStorage, noding and status'
  );
  const {skeleton, csrStorage, noding, status} = captureConstructionFields(input, [
    'skeleton',
    'csrStorage',
    'noding',
    'status'
  ]);
  validateRequirement(id, skeleton != null, 'output.skeleton must contain nodes, edges and status');
  validateRequirement(
    id,
    csrStorage != null,
    'output.csrStorage must contain offsets, neighbors and weights'
  );
  validateRequirement(id, noding != null, 'output.noding must contain positions and lineOffsets');
  validateRequirement(
    id,
    status != null,
    'output.status must contain count, complete and overflow'
  );
  const skeletonPorts = captureConstructionFields(skeleton, ['nodes', 'edges', 'status']);
  validateRequirement(
    id,
    skeletonPorts.nodes != null && skeletonPorts.edges != null,
    'output.skeleton must contain nodes and edges'
  );
  const nodes = captureConstructionFields(skeletonPorts.nodes, ['positions', 'status']);
  const edges = captureConstructionFields(skeletonPorts.edges, [
    'endpoints',
    'polylineOffsets',
    'vertices',
    'lengths',
    'sourceFeatureRows',
    'endAttachmentCells',
    'status'
  ]);
  for (const [path, record] of [
    ['output.skeleton.nodes.status', nodes.status],
    ['output.skeleton.edges.status', edges.status],
    ['output.skeleton.status', skeletonPorts.status],
    ['output.status', status]
  ] as const) {
    validateRequirement(
      id,
      record != null && typeof record === 'object',
      `${path} must be a status record`
    );
  }
  return {
    skeleton: {
      nodes: {
        ...nodes,
        status: captureWritableStatusFields(
          id,
          nodes.status,
          COMPACT_STATUS_FIELDS,
          'output.skeleton.nodes.status'
        )
      },
      edges: {
        ...edges,
        status: captureWritableStatusFields(
          id,
          edges.status,
          EDGE_STATUS_FIELDS,
          'output.skeleton.edges.status'
        )
      },
      status: captureWritableStatusFields(
        id,
        skeletonPorts.status,
        SKELETON_STATUS_FIELDS,
        'output.skeleton.status'
      )
    },
    csrStorage: captureConstructionFields(csrStorage, ['offsets', 'neighbors', 'weights']),
    noding: captureConstructionFields(noding, ['positions', 'lineOffsets']),
    status: captureWritableStatusFields(id, status, STATUS_FIELDS)
  };
}

function validateRoadTopology(
  id: string,
  output: GPURoadExtractionRecipeOutput,
  cellCount: number
) {
  const {skeleton, csrStorage, noding, status} = output;
  for (const [path, view, format] of [
    ['output.skeleton.nodes.positions', skeleton.nodes.positions, 'float32x2'],
    ['output.skeleton.edges.endpoints', skeleton.edges.endpoints, 'uint32x2'],
    ['output.skeleton.edges.vertices', skeleton.edges.vertices, 'float32x2'],
    ['output.csrStorage.offsets', csrStorage.offsets, 'uint32'],
    ['output.csrStorage.neighbors', csrStorage.neighbors, 'uint32'],
    ['output.csrStorage.weights', csrStorage.weights, 'float32'],
    ['output.noding.positions', noding.positions, 'float32x2'],
    ['output.noding.lineOffsets', noding.lineOffsets, 'uint32'],
    ['output.status.count', status.count, 'uint32'],
    ['output.status.complete', status.complete, 'uint32'],
    ['output.status.overflow', status.overflow, 'uint32']
  ] as const) {
    validateSinglePackedView(view, [format], {id, contributor: ROAD_EXTRACTION_ID}, path);
  }
  // Each undirected lattice link consumes at most two vertex rows even before chain contraction.
  validateCapacity(
    id,
    'output.skeleton.nodes.positions.length',
    skeleton.nodes.positions.length,
    1,
    cellCount
  );
  validateCapacity(
    id,
    'output.skeleton.edges.endpoints.length',
    skeleton.edges.endpoints.length,
    1,
    4 * cellCount
  );
  validateCapacity(
    id,
    'output.skeleton.edges.vertices.length',
    skeleton.edges.vertices.length,
    1,
    8 * cellCount
  );
  validateViewLength(
    id,
    'output.csrStorage.offsets',
    csrStorage.offsets,
    skeleton.nodes.positions.length + 1
  );
  validateViewLength(
    id,
    'output.csrStorage.neighbors',
    csrStorage.neighbors,
    2 * skeleton.edges.endpoints.length
  );
  validateViewLength(
    id,
    'output.csrStorage.weights',
    csrStorage.weights,
    csrStorage.neighbors.length
  );
  validateViewLength(
    id,
    'output.noding.positions',
    noding.positions,
    skeleton.edges.vertices.length + 2 * skeleton.edges.endpoints.length
  );
  validateViewLength(
    id,
    'output.noding.lineOffsets',
    noding.lineOffsets,
    skeleton.edges.endpoints.length + 1
  );
  validateViewLength(id, 'output.status.count', status.count, 1);
  validateViewLength(id, 'output.status.complete', status.complete, 1);
  validateViewLength(id, 'output.status.overflow', status.overflow, 1);
}

function getRoadOutputViews(output: GPURoadExtractionRecipeOutput): Record<string, GraphDataView> {
  const {skeleton, csrStorage, noding, status} = output;
  const views = {
    'output.skeleton.nodes.positions': skeleton.nodes.positions,
    'output.skeleton.edges.endpoints': skeleton.edges.endpoints,
    'output.skeleton.edges.polylineOffsets': skeleton.edges.polylineOffsets,
    'output.skeleton.edges.vertices': skeleton.edges.vertices,
    'output.skeleton.edges.lengths': skeleton.edges.lengths,
    'output.skeleton.edges.sourceFeatureRows': skeleton.edges.sourceFeatureRows,
    'output.skeleton.edges.endAttachmentCells': skeleton.edges.endAttachmentCells,
    'output.csrStorage.offsets': csrStorage.offsets,
    'output.csrStorage.neighbors': csrStorage.neighbors,
    'output.csrStorage.weights': csrStorage.weights,
    'output.noding.positions': noding.positions,
    'output.noding.lineOffsets': noding.lineOffsets
  };
  return {
    ...views,
    ...Object.fromEntries(
      [
        ['output.status', status],
        ['output.skeleton.nodes.status', skeleton.nodes.status],
        ['output.skeleton.edges.status', skeleton.edges.status],
        ['output.skeleton.status', skeleton.status]
      ].flatMap(([path, record]) =>
        Object.entries(record).map(([name, view]) => [`${path}.${name}`, view])
      )
    )
  };
}
