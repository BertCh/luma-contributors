// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {GPUNodedNetworkTopologyPort} from '../../analysis-core/contracts/network-topology';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkNoding, type GPUNetworkNodingOutput} from '../network-noding/index';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {getStreetTracingNodes} from './street-tracing-nodes';
import {
  getStreetTracingAffineValues,
  GPU_TENSOR_STREET_BASIS_STRIDE,
  GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT,
  GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH,
  STREET_TRACING_ID
} from './street-tracing-parameters';

/** Bounds occupancy indexing and scratch per raster. */
const MAXIMUM_GRID_AXIS = 4096;
const MAXIMUM_GRID_CELL_COUNT = 1048576;
/** Bounds the seed-priority key and total candidate vertex scratch. */
const MAXIMUM_SEED_COUNT = 4096;
/** Bounds RK2 work per invocation and the number of vertices one path can offer to the grid. */
const MAXIMUM_STEPS_PER_DIRECTION = 128;
/** Bounds unrolled arbitration commands. */
const MAXIMUM_ITERATIONS = 128;
/** Caps the split candidate table and scratch used by the noding delegate. */
const MAXIMUM_INTERSECTION_CAPACITY = 262144;
/** Upper bound for fixed kernels and the nested scan, radix sort, BVH and noding pipelines. */
const COMMAND_NODE_ALLOWANCE = 4096;

type StatusWord = GraphDataView<'uint32'>;

/** Caller-owned one-row diagnostics. All are rewritten on each replay. */
export type GPUTensorFieldStreetTracingStatus = {
  /** 1 when parameter and basis contents pass GPU validation, including for an empty field. */
  validity: StatusWord;
  iterationCount: StatusWord;
  /** 1 when all candidates were decided on a valid submission. */
  converged: StatusWord;
  /** 1 when some candidates remain undecided after the supplied arbitration budget. */
  iterationLimitReached: StatusWord;
  /** 1 for valid results because cell-based separation and raster constraints are conservative. */
  approximation: StatusWord;
  /** 1 when the documented discrete result fits both stages and has no unresolved graph work. */
  complete: StatusWord;
};

/** Network outputs retain the noding delegate's layout and mandatory loss evidence. */
export type GPUTensorStreetNetworkOutput = Omit<GPUNetworkNodingOutput, 'pieces' | 'status'> & {
  pieces: Omit<GPUNetworkNodingOutput['pieces'], 'status'> & {
    status: GPUNetworkNodingOutput['pieces']['status'] & {candidateOverflow: StatusWord};
  };
  status: {
    /** 1 when tracing or noding left the source network incomplete. */
    overflow: StatusWord;
    /** Legacy noding count of uncertified pairs left unsplit. */
    uncertainCount: StatusWord;
  };
};

export type GPUTensorFieldStreetTracingOutput = {
  /** Line IDs are 2 * row-major seed index + family (0 major, 1 minor), in ascending order. */
  lines: Omit<GPUCompactOutput, 'status'> & {
    status: Pick<GPUCompactOutput['status'], 'count' | 'overflow'> &
      Required<Pick<GPUCompactOutput['status'], 'requiredCount' | 'candidateOverflow'>>;
  };
  /** One offset per line slot plus a terminal. Unused offsets repeat positionCount. */
  lineOffsets: GraphDataView<'uint32'>;
  /** Local planar polyline vertices ordered backward end, seed, forward end. */
  positions: GraphDataView<'float32x2'>;
  positionCount: StatusWord;
  /** Optional packed [majorX, majorY, minorX, minorY] at each cell center. NaN in all lanes for unsupported directions. */
  eigenvectors?: GraphDataView<'float32x4'>;
  /** Noded geometry, edge rows and undirected CSR. */
  network: GPUTensorStreetNetworkOutput;
  status: GPUTensorFieldStreetTracingStatus;
};

export type GPUTensorFieldStreetTracingProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Planar Euclidean distance. Omitted means native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Only uniform lengths in the planar frame are supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Float32 basis rows from getGPUTensorStreetBasisValues. Omit for a terrain-only tensor. */
  basis?: GraphDataView<'float32'>;
  /** Calibrated heights in the planar length unit. Raw magnitudes above 1.5e38 invalidate the stencil. */
  elevation?: GPURasterBufferBand<'float32'>;
  /** Raw nonzero marks water; invalid water-mask pixels also prohibit traversal. */
  waterMask?: GPURasterBufferBand<'uint32'>;
  /** Per-frame affine and integration settings from getGPUTensorFieldStreetTracingParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** One per-frame uint32 word for the shared streamline lattice jitter and priorities. */
  seed: GraphDataView<'uint32'>;
  /** One finite, nonnegative float32 word. Zero merges exact endpoints; positive uses noding snap cells. */
  snapTolerance: GraphDataView<'float32'>;
  seedColumns: number;
  seedRows: number;
  stepsPerDirection: number;
  /** GPU-gated pruning rounds. Defaults to 32; zero is allowed. */
  maximumIterations?: number;
  intersectionCapacity: number;
  output: GPUTensorFieldStreetTracingOutput;
};

/**
 * Bidirectional RK2 hyperstreamlines of a blended traceless tensor field (Chen et al. 2008).
 * Tensors, rather than signed eigenvectors, are interpolated. The selected eigenvector is aligned
 * with the previous direction at each step. A bounded test checks for singularities along proposed
 * segments. Approaching arms can close at the tracing resolution. Each family greedily reserves
 * conservative raster-grid footprints enlarged by separation and float32 roundoff. Families can cross, and the
 * network delegate splits their crossings and applies its endpoint snap-cell convention.
 *
 * Per-frame: input buffer contents, including affine, seed, snap tolerance and basis elements.
 * Compile-time: grid dimensions and pixel interpretation, planar spatial context, optional bands
 * and their calibration/validity layout, basis row count, seed lattice, steps, rounds, capacities
 * and optional destinations. Full affine axes (including rotation, reflection and shear) are used.
 */
export class GPUTensorFieldStreetTracing implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUTensorFieldStreetTracingProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  private readonly network: GPUNetworkNoding;
  private readonly inputViews: Record<string, GraphDataView | undefined>;
  private readonly outputViews: Record<string, GraphDataView | undefined>;

  constructor(inputProps: GPUTensorFieldStreetTracingProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'basis',
      'elevation',
      'waterMask',
      'parameters',
      'seed',
      'snapTolerance',
      'seedColumns',
      'seedRows',
      'stepsPerDirection',
      'maximumIterations',
      'intersectionCapacity',
      'output'
    ]);
    const id = captured.id ?? STREET_TRACING_ID;
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_GRID_AXIS);
    validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_GRID_AXIS);
    const cellCount = grid.width * grid.height;
    validateMaximumCount(id, 'grid.width * grid.height', cellCount, MAXIMUM_GRID_CELL_COUNT);
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      'cellSizeMode must be uniform for planar distance and network costs'
    );
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    getStreetTracingAffineValues(id, grid, [grid.affine[2], grid.affine[5]]);
    validateCapacity(id, 'seedColumns', captured.seedColumns, 1, MAXIMUM_SEED_COUNT);
    validateCapacity(id, 'seedRows', captured.seedRows, 1, MAXIMUM_SEED_COUNT);
    const seedCount = captured.seedColumns * captured.seedRows;
    validateMaximumCount(id, 'seedColumns * seedRows', seedCount, MAXIMUM_SEED_COUNT);
    validateCapacity(
      id,
      'stepsPerDirection',
      captured.stepsPerDirection,
      1,
      MAXIMUM_STEPS_PER_DIRECTION
    );
    this.maximumIterations = captured.maximumIterations ?? 32;
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, MAXIMUM_ITERATIONS);
    validateCapacity(
      id,
      'intersectionCapacity',
      captured.intersectionCapacity,
      1,
      MAXIMUM_INTERSECTION_CAPACITY
    );
    this.estimatedCommandNodeCount = COMMAND_NODE_ALLOWANCE + 4 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const elevation =
      captured.elevation && snapshotBand(id, 'elevation', captured.elevation, 'float32', cellCount);
    const waterMask =
      captured.waterMask && snapshotBand(id, 'waterMask', captured.waterMask, 'uint32', cellCount);
    validateRequirement(
      id,
      Boolean(captured.basis || elevation),
      'basis or elevation must supply a tensor field'
    );
    if (captured.basis) {
      validateSinglePackedView(
        captured.basis,
        ['float32'],
        {id, contributor: STREET_TRACING_ID},
        'basis'
      );
      validateCapacity(
        id,
        'basis row count (eight float32 words per row)',
        captured.basis.length / GPU_TENSOR_STREET_BASIS_STRIDE,
        1,
        GPU_TENSOR_STREET_MAXIMUM_BASIS_COUNT
      );
    }
    validateSinglePackedView(
      captured.parameters,
      ['float32'],
      {id, contributor: STREET_TRACING_ID},
      'parameters'
    );
    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_TENSOR_STREET_TRACING_PARAMETER_LENGTH
    );
    validateWord(id, 'seed', captured.seed);
    validateSinglePackedView(
      captured.snapTolerance,
      ['float32'],
      {id, contributor: STREET_TRACING_ID},
      'snapTolerance'
    );
    validateViewLength(id, 'snapTolerance', captured.snapTolerance, 1);

    const output = captureConstructionFields(captured.output, [
      'lines',
      'lineOffsets',
      'positions',
      'positionCount',
      'eigenvectors',
      'network',
      'status'
    ]);
    const lines = captureConstructionFields(output.lines, ['ids', 'status']);
    validateStatusFields(
      id,
      lines.status,
      ['count', 'requiredCount', 'overflow', 'candidateOverflow'],
      name => `output.lines.status.${String(name)} must name a supported compact line status`
    );
    validateStatusFields(
      id,
      output.status,
      [
        'validity',
        'iterationCount',
        'converged',
        'iterationLimitReached',
        'approximation',
        'complete'
      ],
      name => `output.status.${String(name)} must name a supported tracing status`
    );
    const lineStatus = captureConstructionFields(lines.status, [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow'
    ]);
    const status = captureConstructionFields(output.status, [
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation',
      'complete'
    ]);
    const network = captureNetwork(id, output.network);
    const lineOutput = Object.freeze({...lines, status: lineStatus});
    validateCompactOutput(id, lineOutput, 'output.lines');
    const candidateCount = 2 * seedCount;
    validateCapacity(id, 'output.lines.ids length', lines.ids.length, 1, candidateCount);
    validateSinglePackedView(
      output.lineOffsets,
      ['uint32'],
      {id, contributor: STREET_TRACING_ID},
      'output.lineOffsets'
    );
    validateViewLength(id, 'output.lineOffsets', output.lineOffsets, lines.ids.length + 1);
    validateSinglePackedView(
      output.positions,
      ['float32x2'],
      {id, contributor: STREET_TRACING_ID},
      'output.positions'
    );
    validateCapacity(
      id,
      'output.positions length',
      output.positions.length,
      2,
      candidateCount * (2 * captured.stepsPerDirection + 1)
    );
    if (output.eigenvectors) {
      validateSinglePackedView(
        output.eigenvectors,
        ['float32x4'],
        {id, contributor: STREET_TRACING_ID},
        'output.eigenvectors'
      );
      validateViewLength(id, 'output.eigenvectors', output.eigenvectors, cellCount);
    }
    const words = {
      'output.lines.status.count': lineStatus.count,
      'output.lines.status.requiredCount': lineStatus.requiredCount,
      'output.lines.status.overflow': lineStatus.overflow,
      'output.lines.status.candidateOverflow': lineStatus.candidateOverflow,
      'output.positionCount': output.positionCount,
      'output.status.validity': status.validity,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.approximation': status.approximation,
      'output.status.complete': status.complete,
      'output.network.status.overflow': network.status.overflow,
      'output.network.status.uncertainCount': network.status.uncertainCount,
      'output.network.pieces.status.candidateOverflow': network.pieces.status.candidateOverflow,
      'output.network.pieces.status.count': network.pieces.status.count,
      'output.network.pieces.status.overflow': network.pieces.status.overflow,
      'output.network.nodes.status.count': network.nodes.status.count
    };
    for (const [name, view] of Object.entries(words)) validateWord(id, name, view);
    for (const [name, view] of Object.entries({
      'output.network.pieces.status.requiredCount': network.pieces.status.requiredCount,
      'output.network.pieces.status.vertexCount': network.pieces.status.vertexCount,
      'output.network.pieces.status.requiredVertexCount': network.pieces.status.requiredVertexCount,
      'output.network.nodes.status.requiredCount': network.nodes.status.requiredCount
    })) {
      if (view) validateWord(id, name, view);
    }
    this.inputViews = {
      basis: captured.basis,
      parameters: captured.parameters,
      seed: captured.seed,
      snapTolerance: captured.snapTolerance,
      'elevation.storage.values': elevation?.storage.values,
      'elevation.validity': elevation?.validity,
      'waterMask.storage.values': waterMask?.storage.values,
      'waterMask.validity': waterMask?.validity
    };
    this.outputViews = {
      ...words,
      'output.lines.ids': lines.ids,
      'output.lineOffsets': output.lineOffsets,
      'output.positions': output.positions,
      'output.eigenvectors': output.eigenvectors,
      'output.network.pieces.geometry.positions': network.pieces.geometry.positions,
      'output.network.pieces.geometry.lineOffsets': network.pieces.geometry.lineOffsets,
      'output.network.pieces.geometry.featureOffsets': network.pieces.geometry.featureOffsets,
      'output.network.pieces.sourceFeatureRows': network.pieces.sourceFeatureRows,
      'output.network.pieces.sourceFeatureIds': network.pieces.sourceFeatureIds,
      'output.network.pieces.sourcePartRows': network.pieces.sourcePartRows,
      'output.network.pieces.vertexSourceEdges': network.pieces.vertexSourceEdges,
      'output.network.pieces.status.requiredCount': network.pieces.status.requiredCount,
      'output.network.pieces.status.vertexCount': network.pieces.status.vertexCount,
      'output.network.pieces.status.requiredVertexCount': network.pieces.status.requiredVertexCount,
      'output.network.nodes.positions': network.nodes.positions,
      'output.network.nodes.status.requiredCount': network.nodes.status.requiredCount,
      'output.network.edges.fromNodes': network.edges.fromNodes,
      'output.network.edges.toNodes': network.edges.toNodes,
      'output.network.edges.lengths': network.edges.lengths,
      'output.network.topology.offsets': network.topology.offsets,
      'output.network.topology.neighbors': network.topology.neighbors,
      'output.network.topology.weights': network.topology.weights,
      'output.network.topology.edgeIds': network.topology.edgeIds
    };
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    // Many destinations become readonly inputs to later dispatches, including the noding inputs.
    const owners = new Map<object, string>();
    for (const [name, view] of Object.entries(this.outputViews)) {
      if (!view) continue;
      const identity = getGraphViewBufferIdentity(view);
      const previous = owners.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a separate buffer from ${previous}`
      );
      owners.set(identity, name);
    }
    this.props = Object.freeze({
      ...captured,
      grid,
      spatialContext: this.spatialContext,
      elevation,
      waterMask,
      output: Object.freeze({...output, lines: lineOutput, network, status})
    });
    this.network = new GPUNetworkNoding({
      id: `${id}-network`,
      spatialContext: this.spatialContext,
      lines: {
        kind: 'lines',
        positions: output.positions,
        lineOffsets: output.lineOffsets,
        sourceIds: lines.ids
      },
      tolerance: captured.snapTolerance,
      intersectionCapacity: captured.intersectionCapacity,
      output: network
    });
  }

  /** Routing handoff retains live node count and all inherited loss flags. */
  get outputTopology(): GPUNodedNetworkTopologyPort {
    const {network} = this.props.output;
    return {...network, topology: {...network.topology, nodePositions: network.nodes.positions}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.inputViews),
      ...Object.values(this.outputViews)
    ]);
    return getStreetTracingNodes(graph, this.id, this.props, this.maximumIterations, this.network);
  }
}

function validateWord(id: string, name: string, view: StatusWord): void {
  validateSinglePackedView(view, ['uint32'], {id, contributor: STREET_TRACING_ID}, name);
  validateViewLength(id, name, view, 1);
}

function snapshotBand<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  band: GPURasterBufferBand<Format>,
  format: Format,
  cellCount: number
) {
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  const storage = captureConstructionFields(captured.storage, ['kind', 'values']);
  validateRequirement(
    id,
    captured.format === format && storage.kind === 'buffer',
    `${name} must be a ${format} buffer band`
  );
  validateSinglePackedView(
    storage.values,
    [format],
    {id, contributor: STREET_TRACING_ID},
    `${name}.storage.values`
  );
  const values: GraphDataView<Format> = storage.values;
  validateViewLength(id, `${name}.storage.values`, values, cellCount);
  if (captured.validity) {
    validateSinglePackedView(
      captured.validity,
      ['uint32'],
      {id, contributor: STREET_TRACING_ID},
      `${name}.validity`
    );
    validateViewLength(id, `${name}.validity`, captured.validity, cellCount);
  }
  if (format === 'uint32') {
    validateRequirement(
      id,
      (captured.scale ?? 1) === 1 && (captured.offset ?? 0) === 0,
      `${name} scale and offset must be 1 and 0`
    );
    if (captured.noDataValue !== undefined)
      validateCapacity(id, `${name}.noDataValue`, captured.noDataValue, 0);
  } else {
    validateFiniteNumber(id, `${name}.scale`, captured.scale ?? 1);
    validateFiniteNumber(id, `${name}.offset`, captured.offset ?? 0);
    if (captured.noDataValue !== undefined && !Number.isNaN(captured.noDataValue)) {
      validateFiniteNumber(id, `${name}.noDataValue`, captured.noDataValue);
    }
  }
  return Object.freeze({
    ...captured,
    format,
    storage: Object.freeze({kind: 'buffer' as const, values})
  });
}

function captureNetwork(
  id: string,
  output: GPUTensorStreetNetworkOutput
): GPUTensorStreetNetworkOutput {
  const captured = captureConstructionFields(output, [
    'pieces',
    'nodes',
    'edges',
    'topology',
    'status'
  ]);
  const pieces = captureConstructionFields(captured.pieces, [
    'geometry',
    'sourceFeatureRows',
    'sourceFeatureIds',
    'sourcePartRows',
    'vertexSourceEdges',
    'status'
  ]);
  const nodes = captureConstructionFields(captured.nodes, ['positions', 'status']);
  const {sourceIds, ...geometry} = captureConstructionFields(
    pieces.geometry as typeof pieces.geometry & {sourceIds?: unknown},
    ['kind', 'positions', 'lineOffsets', 'featureOffsets', 'sourceIds']
  );
  validateRequirement(
    id,
    sourceIds === undefined,
    'output.network.pieces.geometry.sourceIds must be omitted. Use output.network.pieces.sourceFeatureIds'
  );
  validateStatusFields(
    id,
    pieces.status,
    [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'vertexCount',
      'requiredVertexCount'
    ],
    name =>
      `output.network.pieces.status.${String(name)} must name a supported network piece status`
  );
  validateStatusFields(
    id,
    captured.status,
    ['overflow', 'uncertainCount'],
    name => `output.network.status.${String(name)} must name a supported network status`
  );
  validateStatusFields(
    id,
    nodes.status,
    ['count', 'requiredCount'],
    name => `output.network.nodes.status.${String(name)} must name a supported network node status`
  );
  return Object.freeze({
    pieces: Object.freeze({
      ...pieces,
      geometry: Object.freeze(geometry),
      status: captureConstructionFields(pieces.status, [
        'count',
        'requiredCount',
        'overflow',
        'candidateOverflow',
        'vertexCount',
        'requiredVertexCount'
      ])
    }),
    nodes: Object.freeze({
      ...nodes,
      status: captureConstructionFields(nodes.status, ['count', 'requiredCount'])
    }),
    edges: captureConstructionFields(captured.edges, ['fromNodes', 'toNodes', 'lengths']),
    topology: captureConstructionFields(captured.topology, [
      'offsets',
      'neighbors',
      'weights',
      'edgeIds'
    ]),
    status: captureConstructionFields(captured.status, ['overflow', 'uncertainCount'])
  });
}
