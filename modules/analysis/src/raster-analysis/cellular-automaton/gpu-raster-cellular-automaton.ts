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
import type {
  GPUCompletenessStatusPort,
  GPUGeneratedGeometryStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPULonLatPolygonStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  CELLULAR_AUTOMATON_ID,
  CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH,
  CELLULAR_AUTOMATON_UINT32_MAXIMUM,
  MAXIMUM_CELLULAR_AUTOMATON_STEPS,
  validateCellularAutomatonRuleShape,
  type GPURasterCellularAutomatonBoundary,
  type GPURasterCellularAutomatonNeighborAggregation,
  type GPURasterCellularAutomatonNeighborhood
} from './cellular-automaton-parameters';
import {
  getCellularAutomatonNodes,
  type CellularAutomatonNodeProps
} from './cellular-automaton-nodes';

/** Exactly one packed uint32 row per status word. */
export type GPURasterCellularAutomatonStatus = Required<
  Pick<GPUIterationStatusPort, 'iterationCount'> &
    Pick<GPUInvalidStatusPort, 'invalidCount'> &
    Pick<GPUCompletenessStatusPort, 'complete'>
>;

export type GPURasterCellularAutomatonOutput = {
  /** Number of cell transitions across all executed steps, including repeats at the same cell. */
  changeCount: GraphDataView<'uint32'>;
  /** Executed steps, out-of-range active input cells, and completeness of the requested run. */
  status: GPURasterCellularAutomatonStatus;
};

export type GPURasterCellularAutomatonProps = {
  id?: string;
  /** Full simulation grid. Neighborhoods are in pixel space. */
  grid: GPURasterMetadata;
  /** Persistent initial state and final destination. The optional validity view freezes cells. */
  state: GPURasterBufferBand<'uint32'>;
  /** Persistent second state plane. Its entry contents and final values are unspecified. */
  scratch: GraphDataView<'uint32'>;
  /** Persistent generation word, initialized by the caller and advanced modulo 2^32 per run. */
  generation: GraphDataView<'uint32'>;
  /** Packed rule and run parameters from getGPURasterCellularAutomatonParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Integer state count in [1, 16]. */
  stateCount: number;
  /** Defaults to 'moore'. */
  neighborhood?: GPURasterCellularAutomatonNeighborhood;
  /** Defaults to 'count', which counts one selected state. 'sum' adds neighbor state values. */
  neighborAggregation?: GPURasterCellularAutomatonNeighborAggregation;
  /** Defaults to 'fixed'. Clamp and wrap count each offset, including repeated samples. */
  boundaryMode?: GPURasterCellularAutomatonBoundary;
  /** Maximum graph step count in [0, 128]. Defaults to one. */
  maximumSteps?: number;
  output: GPURasterCellularAutomatonOutput;
};

const STATUS_FIELDS = ['iterationCount', 'invalidCount', 'complete'] as const;
const UNSUPPORTED_SHARED_STATUS_FIELDS = {
  count: true,
  requiredCount: true,
  overflow: true,
  candidateOverflow: true,
  uncertainCount: true,
  unresolvedCount: true,
  converged: true,
  iterationLimitReached: true,
  approximation: true,
  vertexCount: true,
  requiredVertexCount: true,
  ringCount: true,
  requiredRingCount: true,
  antimeridianUncertainCount: true,
  poleUncertainCount: true
} satisfies Record<
  Exclude<
    keyof (GPUGeneratedGeometryStatusPort & GPULonLatPolygonStatusPort),
    (typeof STATUS_FIELDS)[number]
  >,
  true
>;

/** A uint32 reduction has at most four 256-way levels and one finalization dispatch. */
const MAXIMUM_CELLULAR_AUTOMATON_REDUCTION_NODES = 5;
/** Offset coordinates allow one signed pixel beyond the last in-grid position. */
const MAXIMUM_CELLULAR_AUTOMATON_DIMENSION = 0x7fffffff;

/**
 * Advance an outer-totalistic automaton synchronously in row-major pixel space.
 *
 * Compile-time props are the grid, state count, neighborhood, aggregation, boundary mode, maximum
 * step count, and view layouts. Per-frame values are the view contents, including the rule,
 * step count and seed.
 * All band values are raw integer states. The optional validity mask is read-only: zero freezes
 * a cell and excludes it from neighbor counts. Out-of-range active input states also freeze and
 * are excluded; they contribute to invalidCount. A malformed packed rule executes zero steps.
 * complete means the request was well formed and no active input cell had an out-of-range state.
 */
export class GPURasterCellularAutomaton implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly kernelProps: CellularAutomatonNodeProps;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPURasterCellularAutomatonProps) {
    validateRequirement(
      CELLULAR_AUTOMATON_ID,
      props != null && typeof props === 'object',
      'props must supply the automaton configuration'
    );
    const {
      id = CELLULAR_AUTOMATON_ID,
      grid,
      state,
      stateCount,
      neighborhood = 'moore',
      neighborAggregation = 'count',
      boundaryMode = 'fixed',
      maximumSteps = 1,
      scratch,
      generation,
      parameters,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'state',
      'stateCount',
      'neighborhood',
      'neighborAggregation',
      'boundaryMode',
      'maximumSteps',
      'scratch',
      'generation',
      'parameters',
      'output'
    ]);
    this.id = id;
    validateRequirement(
      id,
      grid != null && typeof grid === 'object',
      'grid must supply raster metadata'
    );
    const capturedGrid = captureConstructionFields(grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    validateRequirement(
      id,
      typeof capturedGrid.affine?.every === 'function',
      'grid affine must be six finite values'
    );
    const cellCount = validateRasterGrid(id, capturedGrid);
    validateCapacity(id, 'grid.width', capturedGrid.width, 1, MAXIMUM_CELLULAR_AUTOMATON_DIMENSION);
    validateCapacity(
      id,
      'grid.height',
      capturedGrid.height,
      1,
      MAXIMUM_CELLULAR_AUTOMATON_DIMENSION
    );
    validateCapacity(id, 'maximumSteps', maximumSteps, 0, MAXIMUM_CELLULAR_AUTOMATON_STEPS);
    validateCapacity(
      id,
      'grid cell count for maximumSteps',
      cellCount,
      1,
      Math.floor(CELLULAR_AUTOMATON_UINT32_MAXIMUM / Math.max(maximumSteps, 1))
    );
    const transitionColumns = validateCellularAutomatonRuleShape(
      id,
      stateCount,
      neighborhood,
      neighborAggregation
    );
    validateOption(id, 'boundaryMode', boundaryMode, ['fixed', 'wrap', 'clamp']);
    validateRequirement(
      id,
      state != null && typeof state === 'object',
      'state must be a uint32 buffer band'
    );
    const band = captureConstructionFields(state, [
      'storage',
      'format',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(
      id,
      band.storage != null && typeof band.storage === 'object',
      'state.storage must supply a uint32 buffer view'
    );
    const storage = captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(
      id,
      storage.kind === 'buffer' && band.format === 'uint32',
      'state must be a uint32 buffer band'
    );
    validateRequirement(id, band.scale === undefined || band.scale === 1, 'state.scale must be 1');
    validateRequirement(
      id,
      band.offset === undefined || band.offset === 0,
      'state.offset must be 0'
    );
    validateRequirement(
      id,
      band.noDataValue === undefined,
      'state.noDataValue must be omitted; use state.validity'
    );
    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must supply changeCount and status'
    );
    const {changeCount, status} = captureConstructionFields(output, ['changeCount', 'status']);
    validateRequirement(
      id,
      status != null &&
        typeof status === 'object' &&
        Reflect.ownKeys(status).every(field =>
          STATUS_FIELDS.some(supported => supported === field)
        ) &&
        !Object.keys(UNSUPPORTED_SHARED_STATUS_FIELDS).some(field => field in status),
      'output.status must contain only iterationCount, invalidCount and complete'
    );
    const capturedStatus = captureConstructionFields(status, STATUS_FIELDS);
    const inputs = {parameters, 'state.validity': band.validity};
    const writable = {
      'state.storage.values': storage.values,
      scratch,
      generation,
      'output.changeCount': changeCount,
      'output.status.iterationCount': capturedStatus.iterationCount,
      'output.status.invalidCount': capturedStatus.invalidCount,
      'output.status.complete': capturedStatus.complete
    };
    const ports = {...inputs, ...writable};
    const identity = {id, contributor: 'GPURasterCellularAutomaton'};
    for (const [name, view] of Object.entries(ports)) {
      if (name === 'state.validity' && view === undefined) continue;
      const length =
        name === 'parameters'
          ? CELLULAR_AUTOMATON_PARAMETER_HEADER_LENGTH + stateCount * transitionColumns
          : name.startsWith('state.') || name === 'scratch'
            ? cellCount
            : 1;
      validateSinglePackedView(view!, ['uint32'], identity, name);
      validateViewLength(id, name, view!, length);
    }
    for (const [name, view] of Object.entries({
      'state.storage.values': storage.values,
      scratch,
      generation
    })) {
      validateRequirement(
        id,
        !view.buffer.transient,
        `${name} must be imported persistent storage`
      );
    }
    const buffers = new Map<object, string>();
    for (const [name, view] of Object.entries(inputs)) {
      if (view) buffers.set(getGraphViewBufferIdentity(view), name);
    }
    for (const [name, view] of Object.entries(writable)) {
      const buffer = getGraphViewBufferIdentity(view);
      const conflict = buffers.get(buffer);
      validateRequirement(
        id,
        conflict === undefined,
        `${name} must use a different buffer from ${conflict}`
      );
      buffers.set(buffer, name);
    }

    this.views = Object.values(ports);
    this.kernelProps = {
      id,
      width: capturedGrid.width,
      height: capturedGrid.height,
      stateCount,
      transitionColumns,
      neighborhood,
      neighborAggregation,
      boundaryMode,
      maximumSteps,
      state: storage.values,
      validity: band.validity,
      scratch,
      generation,
      parameters,
      output: {changeCount, status: capturedStatus}
    };
    // Init, cell diagnostics, one node per step, parity copy, publication, and two reductions.
    this.estimatedCommandNodeCount =
      4 + maximumSteps + 2 * MAXIMUM_CELLULAR_AUTOMATON_REDUCTION_NODES;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {width, height} = this.kernelProps;
    validateGraphViewsBelongToGraph(this.id, graph, this.views);
    validateRasterStorageBindings(graph, this.id, this.views, {
      'per-cell change and invalid counts (each)': width * height * 4,
      'indirect dispatch records': (this.kernelProps.maximumSteps + 1) * 3 * 4
    });
    return getCellularAutomatonNodes(graph, this.kernelProps);
  }
}
