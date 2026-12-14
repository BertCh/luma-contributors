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
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getAutomaticWGSLKernelWorkgroupSize,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {EROSION_MATERIAL_BIN_WORDS} from '../hydraulic-erosion/terrain-hydraulic-erosion-material';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  getStreamPowerDispatchByteLength,
  getStreamPowerDispatchRowCount,
  getStreamPowerNodes,
  getStreamPowerReductionShapes
} from './terrain-stream-power-erosion-nodes';
import {
  GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  STREAM_POWER_OPERATION,
  validateStreamPowerGrid
} from './terrain-stream-power-erosion-parameters';

/** One-row destinations written on every submission. The budget applies to fluvial levels. */
export type GPUTerrainStreamPowerErosionStatus = Required<GPUIterationStatusPort> & {
  /** Zero on malformed active D8 links, a discovered cycle, or invalid model data or parameters. */
  validity: GraphDataView<'uint32'>;
  /** Stored minus pre-thermal volume in m³, summed from exact float32 elevation–area products. */
  massResidual: GraphDataView<'float32'>;
};

export type GPUTerrainStreamPowerErosionOutput = {
  /** One float32 elevation per cell, in meters. Missing cells are NaN. */
  elevation: GraphDataView<'float32'>;
  /** One uint32 flag per cell, nonzero when its input elevation is present. */
  validity: GraphDataView<'uint32'>;
  status: GPUTerrainStreamPowerErosionStatus;
};

export type GPUTerrainStreamPowerErosionProps = {
  id?: string;
  /** Orthogonal raster grid. Latitude-dependent modes require axis alignment. */
  grid: GPURasterMetadata;
  /** Defaults to uniform projected meters. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Packed, unscaled float32 elevations in meters. Validity and nonfinite values mark no-data. */
  elevation: GPURasterBufferBand<'float32'>;
  /** ESRI D8 codes in affine raster order, with 0 for fixed fluvial outlets. */
  flowDirections: GraphDataView<'uint32'>;
  /** D8 contributing area in m², including the cell itself, for every present cell. */
  drainageArea: GraphDataView<'float32'>;
  /** Values from getGPUTerrainStreamPowerErosionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Maximum donor-to-receiver levels to discover. Defaults to 64, including the outlet level. */
  maximumIterations?: number;
  output: GPUTerrainStreamPowerErosionOutput;
};

const STATUS_FIELDS = [
  'iterationCount',
  'iterationLimitReached',
  'converged',
  'validity',
  'massResidual'
] as const;

/**
 * Advances one implicit stream-power timestep on a fixed D8 forest. Levels are discovered from
 * donors to receivers. The implicit solve visits those levels in reverse, using the newly solved
 * receiver height. Terminal cells hold their fluvial elevations fixed. Optional thermal relaxation
 * then moves material across any valid D8 edge, including outlet edges, with closed boundaries.
 *
 * A capped sweep publishes incision for fully discovered basins and leaves the fluvial elevation
 * unchanged in unfinished basins. Thermal relaxation still runs over the entire valid raster.
 * Invalid input skips both stages and publishes the source with a NaN mass residual.
 * Convergence certifies completion of one fluvial timestep, not landscape equilibrium.
 *
 * Compile-time: id, grid dimensions, cellSizeMode, maximumIterations and the bound views.
 * Per-frame: elevation and validity, D8 directions, drainage area, and the parameter contents.
 * Keep the packed geometry, routing and drainage area consistent with the grid.
 */
export class GPUTerrainStreamPowerErosion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTerrainStreamPowerErosionProps;
  private readonly cellCount: number;

  constructor(props: GPUTerrainStreamPowerErosionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'elevation',
      'flowDirections',
      'drainageArea',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'terrain-stream-power-erosion';
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    // Check the metadata required by the snapshot before accessing nested fields.
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    validateRequirement(
      id,
      Array.isArray(captured.grid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateStreamPowerGrid(id, grid, cellSizeMode);
    const maximumIterations = captured.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS
    );

    validateRequirement(
      id,
      captured.elevation != null,
      'elevation must supply a float32 raster band'
    );
    const band = captureConstructionFields(captured.elevation, [
      'id',
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(
      id,
      typeof band.id === 'string' && band.id.length > 0,
      'elevation.id must be nonempty'
    );
    validateRequirement(
      id,
      band.storage != null,
      'elevation.storage must supply float32 buffer storage'
    );
    const storage = captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(
      id,
      band.format === 'float32' && storage.kind === 'buffer',
      'elevation must have float32 buffer storage'
    );
    validateRequirement(
      id,
      (band.scale === undefined || band.scale === 1) &&
        (band.offset === undefined || band.offset === 0),
      'elevation scale must be 1 and offset must be 0 when supplied'
    );
    validateRequirement(
      id,
      band.noDataValue === undefined || Number.isNaN(band.noDataValue),
      'elevation.noDataValue must be omitted or NaN; encode finite missing values in elevation.validity'
    );
    const elevation = {...band, storage};

    validateRequirement(
      id,
      captured.output != null,
      'output must supply elevation, validity, and status views'
    );
    const destinations = captureConstructionFields(captured.output, [
      'elevation',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status != null,
      'output.status must supply erosion status views'
    );
    validateStatusFields(
      id,
      destinations.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureConstructionFields(destinations.status, STATUS_FIELDS);
    const output = {...destinations, status};

    const inputs = [
      ['elevation.storage.values', storage.values, 'float32', cellCount],
      ...(elevation.validity !== undefined
        ? [['elevation.validity', elevation.validity, 'uint32', cellCount] as const]
        : []),
      ['flowDirections', captured.flowDirections, 'uint32', cellCount],
      ['drainageArea', captured.drainageArea, 'float32', cellCount],
      [
        'parameters',
        captured.parameters,
        'float32',
        GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH
      ]
    ] as const;
    const outputs = [
      ['output.elevation', output.elevation, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ...STATUS_FIELDS.map(
        name =>
          [
            `output.status.${name}`,
            status[name],
            name === 'massResidual' ? 'float32' : 'uint32',
            1
          ] as const
      )
    ] as const;
    const owners = new Map<unknown, string>();
    for (const [name, view, format, length] of inputs) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      owners.set(getGraphViewBufferIdentity(view), name);
    }
    for (const [name, view, format, length] of outputs) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${owner}`
      );
      owners.set(identity, name);
    }

    const reductionNodes = getStreamPowerReductionShapes(cellCount).length;
    this.estimatedCommandNodeCount = 9 + reductionNodes + (5 + reductionNodes) * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.props = {...captured, grid, cellSizeMode, elevation, maximumIterations, output};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    validateGraphViewsBelongToGraph(id, graph, [
      props.elevation.storage.values,
      props.elevation.validity,
      props.flowDirections,
      props.drainageArea,
      props.parameters,
      props.output.elevation,
      props.output.validity,
      ...Object.values(props.output.status)
    ]);
    const bindingCount = props.maximumIterations !== 0 || props.elevation.validity ? 8 : 7;
    validateMaximumCount(
      id,
      'erosion storage bindings per shader stage',
      bindingCount,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const reductionShapes = getStreamPowerReductionShapes(cellCount);
    const dispatchRowCount = getStreamPowerDispatchRowCount(props.maximumIterations ?? 64);
    for (const [invocationCount, workgroupSize] of [
      [cellCount],
      [dispatchRowCount],
      [EROSION_MATERIAL_BIN_WORDS],
      ...reductionShapes
    ] as readonly (readonly [number, number?])[]) {
      preflightWGSLKernelNode(graph, {
        id,
        operation: STREAM_POWER_OPERATION,
        bindings: [],
        invocationCount,
        workgroupSize: workgroupSize ?? getAutomaticWGSLKernelWorkgroupSize(invocationCount)
      });
    }
    validateTerrainBindings(graph, id, props, {
      'thermal edge volumes': 8 * Float32Array.BYTES_PER_ELEMENT * cellCount,
      'thermal material bins': Uint32Array.BYTES_PER_ELEMENT * EROSION_MATERIAL_BIN_WORDS,
      'forward dispatch table': getStreamPowerDispatchByteLength(
        dispatchRowCount,
        2 + reductionShapes.length
      ),
      'reverse dispatch table': getStreamPowerDispatchByteLength(dispatchRowCount, 2)
    });
    return getStreamPowerNodes(graph, id, props, cellCount);
  }
}
