// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {
  getInundationRecordBody,
  getInundationRecordDeclarations,
  INUNDATION_RECORD_RESET_BODY
} from './inundation-record-kernels';
import {
  GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  INUNDATION_RECORD_FLOAT_PLANES,
  INUNDATION_RECORD_ID,
  INUNDATION_RECORD_STEP_PLANES
} from './inundation-record-parameters';

const OPERATION = 'GPURasterInundationRecord';
const OUTPUT_FIELDS = ['statistics', 'steps', 'validity'] as const;

/** Caller-owned persistent buffers. Planes are contiguous and each follows the input affine. */
export type GPURasterInundationRecordOutput = {
  /** Six float32 planes: maximumDepth, durationSeconds, peakSpeed, peakMomentumFlux,
   * peakHazardRating, and persistent duration rounding remainder. */
  statistics: GraphDataView<'float32'>;
  /** Two uint32 planes: firstArrivalStep, durationSteps. */
  steps: GraphDataView<'uint32'>;
  /** Latest-step bitmask: depth/arrival (1), duration (2), speed (4), momentum (8), hazard (16).
   * Reset writes 0. A set bit certifies the corresponding update, including a valid dry sample. */
  validity: GraphDataView<'uint32'>;
};

/** Borrowed scalar planes. Validity describes the latest step and can change on every replay. */
export type GPURasterInundationRecordOutputViews = {
  /** Maximum calibrated water depth, in meters. */
  maximumDepth: GraphDataView<'float32'>;
  /** Sum of elapsed seconds for samples above the duration depth threshold. */
  durationSeconds: GraphDataView<'float32'>;
  /** Maximum speed at a positive depth, in m/s. */
  peakSpeed: GraphDataView<'float32'>;
  /** Maximum same-step depth times speed squared, in m³/s² (per unit water density). */
  peakMomentumFlux: GraphDataView<'float32'>;
  /** Maximum same-step Environment Agency hazard score with the supplied debris factor. */
  peakHazardRating: GraphDataView<'float32'>;
  /** First step strictly above the wet threshold, or the never-arrived sentinel. */
  firstArrivalStep: GraphDataView<'uint32'>;
  /** Number of submitted samples strictly above the duration depth threshold. */
  durationSteps: GraphDataView<'uint32'>;
  /** The latest-step bitmask described in GPURasterInundationRecordOutput. */
  validity: GraphDataView<'uint32'>;
};

export type GPURasterInundationRecordProps = {
  id?: string;
  /** Shared, authoritative affine and dimensions for both bands and all result planes. */
  grid: GPURasterMetadata;
  /** Packed, calibrated water depth in meters. */
  depth: GPURasterBufferBand<'float32'>;
  /** Packed cell-centered speed in m/s. */
  velocityMagnitude: GPURasterBufferBand<'float32'>;
  /** Packed uint32 words from getGPURasterInundationRecordParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPURasterInundationRecordOutput;
};

/**
 * Accumulates one post-step flow sample per encoding using one invocation per cell.
 *
 * Per-frame: input band/validity contents, step index, elapsed seconds, wet and duration
 * thresholds, debris factor, and caller-owned output contents.
 * Compile-time: grid, band metadata, view identities and layouts, and node ID.
 *
 * Reset before the first step of a record. Submit accepted steps in order, once per step.
 * Keep thresholds and debris factor fixed across the record for comparable statistics.
 * Zero-depth cells contribute zero to flow peaks. Missing speed leaves depth, arrival and duration
 * usable. Unrepresentable duration or peak updates preserve the corresponding history and clear
 * their own validity bit. Invalid depth or controls clear all bits.
 * Elapsed seconds use a rounded float32 total and a persistent float32 rounding remainder.
 */
export class GPURasterInundationRecord implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 1;

  private readonly cellCount: number;
  private readonly output: Readonly<GPURasterInundationRecordOutput>;
  private readonly stepBindings: readonly WGSLKernelBinding[];
  private readonly stepDeclarations: string;

  constructor(props: GPURasterInundationRecordProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'depth',
      'velocityMagnitude',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? INUNDATION_RECORD_ID;
    this.id = id;
    validateRequirement(
      id,
      captured.grid != null && Array.isArray(captured.grid.affine),
      'grid must provide raster metadata with six affine coefficients'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const maximumCellCount = GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT;
    validateCapacity(id, 'grid.width', grid.width, 1, maximumCellCount);
    validateCapacity(id, 'grid.height', grid.height, 1, maximumCellCount);
    const cellCount = grid.width * grid.height;
    validateCapacity(id, 'grid cell count', cellCount, 1, maximumCellCount);
    this.cellCount = cellCount;

    const depth = snapshotInputBand(id, 'depth', captured.depth, cellCount);
    const velocityMagnitude = snapshotInputBand(
      id,
      'velocityMagnitude',
      captured.velocityMagnitude,
      cellCount
    );
    const owner = depth.storage.values.buffer.graph;
    // Validate authoritative affine, raster encoding, nodata and shared graph without allocation.
    // Use semantic port names in diagnostics even when both bands have the default band ID.
    new GPURaster({
      id: `${id} grid`,
      metadata: grid,
      bands: [
        {...depth, id: 'depth'},
        {...velocityMagnitude, id: 'velocityMagnitude'}
      ]
    });

    const {parameters} = captured;
    validatePackedPort(
      id,
      'parameters',
      parameters,
      'uint32',
      GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH
    );
    validateRequirement(
      id,
      parameters.buffer.graph === owner,
      'parameters must belong to the same graph as depth'
    );
    const output = snapshotOutput(id, captured.output);
    const owners = new Map([
      [getGraphViewBufferIdentity(depth.storage.values), 'depth.storage.values'],
      [
        getGraphViewBufferIdentity(velocityMagnitude.storage.values),
        'velocityMagnitude.storage.values'
      ],
      [getGraphViewBufferIdentity(parameters), 'parameters']
    ]);
    if (depth.validity) owners.set(getGraphViewBufferIdentity(depth.validity), 'depth.validity');
    if (velocityMagnitude.validity) {
      owners.set(
        getGraphViewBufferIdentity(velocityMagnitude.validity),
        'velocityMagnitude.validity'
      );
    }
    this.output = output;
    this.stepBindings = [
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('depthValues', depth.storage.values),
      getWGSLKernelBinding('velocityMagnitudeValues', velocityMagnitude.storage.values),
      ...(depth.validity ? [getWGSLKernelBinding('depthValidity', depth.validity)] : []),
      ...(velocityMagnitude.validity
        ? [getWGSLKernelBinding('velocityMagnitudeValidity', velocityMagnitude.validity)]
        : []),
      ...getOutputBindings(id, output, cellCount, owners, owner)
    ];
    this.stepDeclarations = getInundationRecordDeclarations(depth, velocityMagnitude);
  }

  /** Borrows each named plane without copying or allocating storage. */
  getOutputViews<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPURasterInundationRecordOutputViews {
    const {cellCount, output} = this;
    const borrow = <Format extends 'float32' | 'uint32'>(
      parent: GraphDataView<Format>,
      plane: number
    ) =>
      graph.createDataView(parent.buffer, {
        format: parent.format,
        length: cellCount,
        byteOffset: parent.byteOffset + plane * cellCount * Uint32Array.BYTES_PER_ELEMENT
      });
    const floatPlane = (name: (typeof INUNDATION_RECORD_FLOAT_PLANES)[number]) =>
      borrow(output.statistics, INUNDATION_RECORD_FLOAT_PLANES.indexOf(name));
    const stepPlane = (name: (typeof INUNDATION_RECORD_STEP_PLANES)[number]) =>
      borrow(output.steps, INUNDATION_RECORD_STEP_PLANES.indexOf(name));
    return {
      maximumDepth: floatPlane('maximumDepth'),
      durationSeconds: floatPlane('durationSeconds'),
      peakSpeed: floatPlane('peakSpeed'),
      peakMomentumFlux: floatPlane('peakMomentumFlux'),
      peakHazardRating: floatPlane('peakHazardRating'),
      firstArrivalStep: stepPlane('firstArrivalStep'),
      durationSteps: stepPlane('durationSteps'),
      validity: output.validity
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getRecordNodes(
      graph,
      this.id,
      this.cellCount,
      this.stepBindings,
      'step',
      getInundationRecordBody(),
      this.stepDeclarations
    );
  }

  /**
   * Declares an independent reset pass. The validity view supplies the cell count.
   * Add the returned nodes only to encodings that start a new record.
   */
  static getResetCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    output: GPURasterInundationRecordOutput,
    id = INUNDATION_RECORD_ID
  ): readonly GPUCommandNode<Parameters>[] {
    const captured = snapshotOutput(id, output);
    validateSinglePackedView(captured.validity, ['uint32'], `${id} output.validity`, id);
    const cellCount = captured.validity.length;
    validateCapacity(
      id,
      'output.validity.length',
      cellCount,
      1,
      GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT
    );
    const bindings = getOutputBindings(id, captured, cellCount, new Map());
    return getRecordNodes(graph, id, cellCount, bindings, 'reset', INUNDATION_RECORD_RESET_BODY);
  }
}

function snapshotOutput(id: string, output: GPURasterInundationRecordOutput) {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must provide statistics, steps and validity'
  );
  return captureConstructionFields(output, OUTPUT_FIELDS);
}

function getOutputBindings(
  id: string,
  output: GPURasterInundationRecordOutput,
  cellCount: number,
  owners: Map<ReturnType<typeof getGraphViewBufferIdentity>, string>,
  graphOwner?: GraphDataView['buffer']['graph']
): WGSLKernelBinding[] {
  return (
    [
      ['statistics', 'float32', INUNDATION_RECORD_FLOAT_PLANES.length],
      ['steps', 'uint32', INUNDATION_RECORD_STEP_PLANES.length],
      ['validity', 'uint32', 1]
    ] as const
  ).map(([key, format, planeCount]) => {
    const view = output[key];
    const name = `output.${key}`;
    validatePackedPort(id, name, view, format, cellCount * planeCount);
    if (graphOwner) {
      validateRequirement(
        id,
        view.buffer.graph === graphOwner,
        `${name} must belong to the same graph as depth`
      );
    }
    validateRequirement(
      id,
      !view.buffer.transient,
      `${name} must use a persistent (non-transient) graph buffer`
    );
    const identity = getGraphViewBufferIdentity(view);
    const owner = owners.get(identity);
    validateRequirement(
      id,
      owner === undefined,
      `${name} must use a distinct physical buffer; conflicts with ${owner}`
    );
    owners.set(identity, name);
    return getWGSLKernelBinding(key, view, 'read_write');
  });
}

function getRecordNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  bindings: readonly WGSLKernelBinding[],
  command: 'step' | 'reset',
  body: string,
  declarations?: string
): readonly GPUCommandNode<Parameters>[] {
  validateCapacity(
    id,
    'storage binding count',
    bindings.length,
    1,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  validateGraphChunkBindingRanges(
    graph,
    id,
    Object.fromEntries(bindings.map(({name, view}) => [name, view]))
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-${command}`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings,
      declarations,
      body
    })
  ];
}

function validatePackedPort(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}

function snapshotInputBand(
  id: string,
  name: 'depth' | 'velocityMagnitude',
  input: GPURasterBufferBand<'float32'>,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  validateRequirement(
    id,
    input != null && typeof input === 'object',
    `${name} must provide a raster band`
  );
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
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be nonempty`
  );
  validateRequirement(id, band.format === 'float32', `${name}.format must be float32`);
  validateRequirement(id, band.storage?.kind === 'buffer', `${name}.storage must be a buffer`);
  const storage = captureConstructionFields(band.storage, ['values']);
  validatePackedPort(id, `${name}.storage.values`, storage.values, 'float32', cellCount);
  if (band.validity !== undefined)
    validatePackedPort(id, `${name}.validity`, band.validity, 'uint32', cellCount);
  if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
  return {...band, storage: {kind: 'buffer', ...storage}};
}
