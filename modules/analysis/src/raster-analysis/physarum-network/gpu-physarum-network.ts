// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUInvalidStatusPort,
  type GPUIterationStatusPort,
  type GPUSpatialContext,
  resolveGPUSpatialContext,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRasterBand,
  validateRasterBuffersDistinct,
  validateRasterGrid
} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getPhysarumNetworkNodes} from './physarum-network-nodes';
import {
  GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT,
  GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT,
  GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION,
  GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT,
  GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH,
  GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH,
  PHYSARUM_NETWORK_ID
} from './physarum-network-parameters';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;

/** Scalar diagnostics written on every encoding, including requests for zero steps. */
export type GPUPhysarumNetworkStatus = Required<
  Pick<GPUIterationStatusPort & GPUInvalidStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned results besides the persistent state. */
export type GPUPhysarumNetworkOutput = {
  /**
   * Optional combined trail validity, one uint32 per cell. Written on encodings that advance
   * the simulation. A nonzero value identifies cells allowed by both domain inputs.
   */
  validity?: GraphDataView<'uint32'>;
  /**
   * iterationCount is the number of steps executed. converged is always zero.
   * iterationLimitReached is one when the request exceeded maximumSteps. invalidCount counts
   * agents skipped for an invalid position or heading at the first step, or zero for a no-op.
   */
  status: GPUPhysarumNetworkStatus;
};

/** Caller-owned trajectory and trail buffers, updated in place. */
export type GPUPhysarumNetworkState = {
  /**
   * Cell coordinates (column, row) with the center of cell (0, 0) at (0.5, 0.5).
   * Use the coordinates directly with an area affine. For a point affine, subtract 0.5 from
   * both coordinates first. With affine [10, 0, 100, 0, -10, 200], (0.5, 0.5) maps to
   * (105, 195) for area pixels and (100, 200) for point pixels.
   */
  positions: GraphDataView<'float32x2'>;
  /** One heading in radians per agent, initially in [-2π, 2π]. Positive rotates toward +row. */
  headings: GraphDataView<'float32'>;
  /**
   * Raw float32 concentrations. Missing or negative input concentrations contribute zero.
   * Optional band validity is a read-only domain restriction and intersects the mask.
   */
  trail: GPURasterBufferBand<'float32'>;
  /** One uint32 time word. Initialize to zero or resume a saved value. Wraps modulo 2^32. */
  step: GraphDataView<'uint32'>;
};

/** Graph declaration for a persistent Physarum simulation. */
export type GPUPhysarumNetworkProps = {
  /** Prefix for node IDs. Defaults to 'physarum-network'. */
  id?: string;
  /** Index-aligned raster grid. Simulation distances are in cells. */
  grid: GPURasterMetadata;
  /** Only native planar raster-cell coordinates are supported. */
  spatialContext?: GPUSpatialContext;
  /** Graph budget in [0, 64]. Requests can vary up to this budget without recompiling. */
  maximumSteps: number;
  /** Caller-owned state. Upload initial positions, headings, trail values and step before use. */
  state: GPUPhysarumNetworkState;
  /** Optional positive sensing bias, aligned with the trail. Missing samples contribute zero. */
  attractor?: GPURasterBufferBand<'float32'>;
  /** Optional packed uint32 mask. Zero excludes a cell. */
  mask?: GraphDataView<'uint32'>;
  /** Float32 view filled with getGPUPhysarumNetworkParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Uint32 view filled with getGPUPhysarumNetworkUint32ParameterValues. */
  uint32Parameters: GraphDataView<'uint32'>;
  /** Optional validity and required status, all supplied by the caller. */
  output: GPUPhysarumNetworkOutput;
};

/**
 * Builds a synchronous, Jones-style Physarum transport-network simulation. Each step senses the
 * previous trail, steers and moves each agent, accumulates deposits, diffuses and decays the trail.
 * This variant allows agents to share a cell and deposits at the current cell after a blocked move.
 * Repeated blocked moves can build up trail near walls. Moves crossing a cell corner require both
 * orthogonal neighbors to be in the domain.
 *
 * A conservative 3×3 mean returns each blocked or out-of-grid share to its source. Positive
 * concentrations above 1e30 are clamped on input. Excluded trail cells are written as NaN.
 * Deposit accumulation is order independent. Small differences in floating-point sensing and
 * trigonometry may change longer trajectories across devices.
 *
 * Compile-time: ID, grid, spatial context, agent count, step budget, band metadata, view shapes
 * and optional ports. Per-encoding: parameter values, seed, request, mask, attractor and state
 * contents. Affine and CRS describe the caller's display grid. The simulation uses cell units.
 */
export class GPUPhysarumNetwork implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly agentCount: number;
  private readonly props: Readonly<GPUPhysarumNetworkProps>;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPUPhysarumNetworkProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'maximumSteps',
      'state',
      'attractor',
      'mask',
      'parameters',
      'uint32Parameters',
      'output'
    ]);
    const id = captured.id ?? PHYSARUM_NETWORK_ID;
    validatePhysarumContainer(id, 'grid', captured.grid);
    validatePhysarumContainer(id, 'state', captured.state);
    validatePhysarumContainer(id, 'output', captured.output);
    const gridShape = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const {affine} = gridShape;
    // Check the shape before accessing entries, then validate the captured values with the grid.
    const hasAffineShape = Array.isArray(affine) && affine.length === 6;
    validateRequirement(id, hasAffineShape, 'grid affine must be six finite values');
    const grid = Object.freeze({
      ...gridShape,
      affine: Object.freeze([
        affine[0],
        affine[1],
        affine[2],
        affine[3],
        affine[4],
        affine[5]
      ] as const)
    });
    const state = captureConstructionFields(captured.state, [
      'positions',
      'headings',
      'trail',
      'step'
    ]);
    const trail = capturePhysarumBand(id, 'state.trail', state.trail);
    const attractor =
      captured.attractor && capturePhysarumBand(id, 'attractor', captured.attractor);
    const output = captureConstructionFields(captured.output, ['validity', 'status']);
    validatePhysarumStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['native']
    });
    const props = Object.freeze({
      ...captured,
      grid,
      spatialContext,
      attractor,
      state: Object.freeze({...state, trail}),
      output: Object.freeze({...output, status})
    });
    for (const [name, dimension] of [
      ['grid.width', grid.width],
      ['grid.height', grid.height]
    ] as const) {
      validateCapacity(id, name, dimension, 1, GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION);
    }
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(
      id,
      'grid.width * grid.height',
      cellCount,
      GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT
    );
    validateCapacity(
      id,
      'maximumSteps',
      props.maximumSteps,
      0,
      GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT
    );
    validateSinglePackedView(state.positions, ['float32x2'], `${id} state.positions`, id);
    const agentCount = state.positions.length;
    validateCapacity(
      id,
      'state.positions rows',
      agentCount,
      1,
      GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT
    );
    validatePhysarumView(id, 'state.headings', state.headings, 'float32', agentCount);
    validatePhysarumView(id, 'state.step', state.step, 'uint32', 1);
    validatePhysarumBand(id, 'state.trail', trail, grid, cellCount);
    validateRequirement(
      id,
      trail.scale === undefined && trail.offset === undefined && trail.noDataValue === undefined,
      'state.trail scale, offset and noDataValue must be omitted for writable concentrations'
    );
    if (attractor) {
      validatePhysarumBand(id, 'attractor', attractor, grid, cellCount);
      for (const field of ['scale', 'offset', 'noDataValue'] as const) {
        const value = attractor[field];
        validateRequirement(
          id,
          value === undefined ||
            Number.isFinite(Math.fround(value)) ||
            (field === 'noDataValue' && Number.isNaN(value)),
          `attractor.${field} must fit in a finite float32${field === 'noDataValue' ? ' or be NaN' : ''}`
        );
      }
    }
    if (props.mask) validatePhysarumView(id, 'mask', props.mask, 'uint32', cellCount);
    if (output.validity)
      validatePhysarumView(id, 'output.validity', output.validity, 'uint32', cellCount);
    validatePhysarumView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH
    );
    validatePhysarumView(
      id,
      'uint32Parameters',
      props.uint32Parameters,
      'uint32',
      GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH
    );
    for (const field of STATUS_FIELDS) {
      validatePhysarumView(id, `output.status.${field}`, status[field], 'uint32', 1);
    }

    const inputs = {
      parameters: props.parameters,
      uint32Parameters: props.uint32Parameters,
      mask: props.mask,
      'state.trail.validity': trail.validity,
      attractor: attractor?.storage.values,
      'attractor.validity': attractor?.validity
    };
    const outputs = {
      'state.positions': state.positions,
      'state.headings': state.headings,
      'state.trail': trail.storage.values,
      'state.step': state.step,
      'output.validity': output.validity,
      ...Object.fromEntries(STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]]))
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateRasterBuffersDistinct(id, Object.values(outputs), []);

    const stepBudget = props.maximumSteps;
    const estimatedCommandNodeCount =
      2 + (stepBudget > 0 ? 5 * stepBudget + 1 + Number(Boolean(attractor)) : 0);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.agentCount = agentCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.props = props;
    this.inputs = inputs;
    this.outputs = outputs;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, agentCount} = this;
    const views = [...Object.values(this.inputs), ...Object.values(this.outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    const cellBytes = props.maximumSteps > 0 ? props.grid.width * props.grid.height * 4 : 0;
    validateRasterStorageBindings(graph, id, views, {cellBuffer: cellBytes});
    return getPhysarumNetworkNodes(graph, id, props, agentCount);
  }
}

function validatePhysarumContainer(id: string, name: string, value: unknown): void {
  validateRequirement(
    id,
    typeof value === 'object' && value !== null && !Array.isArray(value),
    `${name} must be an object`
  );
}

function validatePhysarumStatusFields(id: string, status: GPUPhysarumNetworkStatus): void {
  validatePhysarumContainer(id, 'output.status', status);
  // Inspect own and inherited property names without invoking any status getters.
  for (
    let owner: object | null = status;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const name of Reflect.ownKeys(owner)) {
      if (owner !== status && name === 'constructor') continue;
      validateRequirement(
        id,
        STATUS_FIELDS.some(field => field === name),
        `output.status.${String(name)} must be omitted. Supported fields are ${STATUS_FIELDS.join(', ')}`
      );
    }
  }
}

function capturePhysarumBand(id: string, name: string, band: GPURasterBufferBand<'float32'>) {
  validatePhysarumContainer(id, name, band);
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validatePhysarumContainer(id, `${name}.storage`, captured.storage);
  return Object.freeze({
    ...captured,
    storage: captureConstructionFields(captured.storage, ['kind', 'values'])
  });
}

function validatePhysarumBand(
  id: string,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  grid: GPURasterMetadata,
  cellCount: number
): void {
  validateRequirement(
    id,
    band.format === 'float32' && band.storage.kind === 'buffer',
    `${name} must be a buffer-backed float32 raster band`
  );
  validateRasterBand(band, grid, `${id} ${name}`);
  validatePhysarumView(id, `${name}.storage.values`, band.storage.values, 'float32', cellCount);
  if (band.validity)
    validatePhysarumView(id, `${name}.validity`, band.validity, 'uint32', cellCount);
}

function validatePhysarumView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateRequirement(id, Boolean(view), `${name} must contain exactly ${length} ${format} rows`);
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}
