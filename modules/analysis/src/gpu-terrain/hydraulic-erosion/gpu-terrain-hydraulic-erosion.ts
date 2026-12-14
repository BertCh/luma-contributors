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
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getAutomaticWGSLKernelWorkgroupSize,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {EROSION_MATERIAL_BIN_WORDS} from './terrain-hydraulic-erosion-material';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  getHydraulicErosionNodes,
  getErosionReductionShapes
} from './terrain-hydraulic-erosion-nodes';
import {
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  validateErosionGrid,
  EROSION_MASS_KEYS,
  EROSION_OPERATION
} from './terrain-hydraulic-erosion-parameters';

export type GPUTerrainHydraulicErosionBoundary = 'closed' | 'open';

/** Material volumes in cubic meters, relative to the DEM's elevation datum. */
export type GPUTerrainHydraulicErosionMassBalance = {
  initialMaterial: GraphDataView<'float32'>;
  storedMaterial: GraphDataView<'float32'>;
  /** Nonnegative suspended material exported through open outer boundaries during this run. */
  outflow: GraphDataView<'float32'>;
  /** Stored minus initial material plus outflow, rounded once from the signed integer ledger. */
  residual: GraphDataView<'float32'>;
};

export type GPUTerrainHydraulicErosionStatus = Required<
  Pick<GPUCompletenessStatusPort, 'complete'> &
    Pick<GPUApproximationStatusPort, 'approximation'> &
    Pick<GPUIterationStatusPort, 'iterationCount'>
> & {
  /** One when controls, active input state, every trial step and the mass ledger were finite and usable. */
  validity: GraphDataView<'uint32'>;
  /** One when valid and absolute mass residual exceeded the configured tolerance. */
  massBalanceExceeded: GraphDataView<'uint32'>;
  massBalance: GPUTerrainHydraulicErosionMassBalance;
};

/** Caller-owned mutable simulation state and destinations. All rasters are packed row-major. */
export type GPUTerrainHydraulicErosionOutput = {
  /**
   * Elevation in meters, updated in place. Supply unscaled float32 buffer storage and use band
   * validity for finite no-data sentinels. Masked and nonfinite elevations are closed walls.
   */
  elevation: GPURasterBufferBand<'float32'>;
  /** Water depth in meters, initialized to a finite, nonnegative value per active cell. */
  waterDepth: GraphDataView<'float32'>;
  /** Waterborne sediment as equivalent bed depth in meters, initialized per active cell. */
  sediment: GraphDataView<'float32'>;
  /**
   * Four consecutive floats per cell in m³/s, in order of increasing column, increasing row,
   * decreasing column, and decreasing row. The grid affine gives their world directions.
   * Initialize to zero at rest.
   */
  outflowFlux: GraphDataView<'float32'>;
  /** Two floats per cell along increasing column and row in m/s, written after each accepted step. */
  velocity: GraphDataView<'float32'>;
  status: GPUTerrainHydraulicErosionStatus;
};

export type GPUTerrainHydraulicErosionProps = {
  id?: string;
  /** Orthogonal raster grid, axis-aligned for latitude-dependent cell sizes. */
  grid: GPURasterMetadata;
  /** Defaults to uniform with horizontal units in meters. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Values from getGPUTerrainHydraulicErosionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Defaults to closed. Open perimeter pipes drain one way to dry exterior at the local bed. */
  boundary?: GPUTerrainHydraulicErosionBoundary;
  /** Compile the optional thermal relaxation pass. Defaults to false. */
  thermalErosion?: boolean;
  /** Fixed number of steps per run. Zero publishes only the ledger and status. */
  stepCount: number;
  output: GPUTerrainHydraulicErosionOutput;
};

const OUTPUT_KEYS = [
  'elevation',
  'waterDepth',
  'sediment',
  'outflowFlux',
  'velocity',
  'status'
] as const;
const STATUS_WORDS = [
  'complete',
  'approximation',
  'iterationCount',
  'validity',
  'massBalanceExceeded'
] as const;
const STATUS_KEYS = [...STATUS_WORDS, 'massBalance'] as const;

function validateStatusFields(
  id: string,
  name: string,
  fields: object,
  supported: readonly string[]
): void {
  validateRequirement(id, typeof fields === 'object', `${name} must supply a destination object`);
  for (
    let owner: object | null = fields;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const key of Reflect.ownKeys(owner)) {
      if (owner !== fields && key === 'constructor') continue;
      validateRequirement(
        id,
        supported.some(known => known === key),
        `${name} must contain only supported fields, received ${String(key)}`
      );
    }
  }
}

/**
 * Evolves a mutable DEM with virtual pipes, sediment exchange, conservative forward semi-Lagrangian
 * sediment transport, evaporation, and optional talus relaxation.
 *
 * Compile-time: dimensions, cellSizeMode, boundary, thermalErosion, stepCount, ID and view bindings.
 * Per-frame: affine and numeric controls packed in parameters, DEM validity and simulation state.
 * Keep the grid geometry and mask fixed while continuing the same simulation. Masked cells are
 * untouched. Each encoding starts a fresh ledger. A failed step leaves persistent state at the last
 * accepted step. Complete certifies the requested duration with usable state and an in-tolerance ledger.
 */
export class GPUTerrainHydraulicErosion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTerrainHydraulicErosionProps;
  private readonly cellCount: number;

  constructor(props: GPUTerrainHydraulicErosionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'parameters',
      'boundary',
      'thermalErosion',
      'stepCount',
      'output'
    ]);
    const id = captured.id ?? 'terrain-hydraulic-erosion';
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    validateRequirement(id, captured.grid.affine != null, 'grid affine must be six finite values');
    const grid = snapshotRasterGrid(captured.grid);
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const boundary = captured.boundary ?? 'closed';
    const thermalErosion = captured.thermalErosion ?? false;
    const cellCount = validateErosionGrid(id, grid, cellSizeMode);
    validateCapacity(
      id,
      'stepCount',
      captured.stepCount,
      0,
      GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT
    );
    validateRequirement(
      id,
      boundary === 'closed' || boundary === 'open',
      'boundary must be closed or open'
    );
    validateRequirement(id, typeof thermalErosion === 'boolean', 'thermalErosion must be boolean');

    validateRequirement(
      id,
      captured.output != null,
      'output must supply mutable state views and status'
    );
    const destinations = captureConstructionFields(captured.output, OUTPUT_KEYS);
    validateRequirement(
      id,
      destinations.elevation != null,
      'output.elevation must supply a float32 raster band'
    );
    const band = captureConstructionFields(destinations.elevation, [
      'id',
      'storage',
      'format',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(
      id,
      typeof band.id === 'string' && band.id.length > 0,
      'output.elevation band id must be nonempty'
    );
    const storage = band.storage && captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(
      id,
      storage?.kind === 'buffer' && band.format === 'float32',
      'output.elevation must have float32 buffer storage'
    );
    const elevation = {...band, storage};
    validateRequirement(
      id,
      (band.scale === undefined || band.scale === 1) &&
        (band.offset === undefined || band.offset === 0),
      'output.elevation scale must be 1 and offset must be 0 when supplied'
    );
    validateRequirement(
      id,
      band.noDataValue === undefined || Number.isNaN(band.noDataValue),
      'output.elevation noDataValue must be omitted or NaN; encode finite missing values in validity'
    );
    validateRequirement(
      id,
      destinations.status != null,
      'output.status must supply erosion status views'
    );
    validateStatusFields(id, 'output.status', destinations.status, STATUS_KEYS);
    const statusViews = captureConstructionFields(destinations.status, STATUS_KEYS);
    validateRequirement(
      id,
      statusViews.massBalance != null,
      'output.status.massBalance must supply material volume views'
    );
    validateStatusFields(
      id,
      'output.status.massBalance',
      statusViews.massBalance,
      EROSION_MASS_KEYS
    );
    const massBalance = captureConstructionFields(statusViews.massBalance, EROSION_MASS_KEYS);
    const status = {...statusViews, massBalance};
    const output = {...destinations, elevation, status};

    const validateView = (
      name: string,
      view: GraphDataView,
      format: 'float32' | 'uint32',
      length: number
    ) => {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    };
    validateView(
      'parameters',
      captured.parameters,
      'float32',
      GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH
    );
    if (elevation.validity !== undefined) {
      validateView('output.elevation.validity', elevation.validity, 'uint32', cellCount);
    }
    const owners = new Map([[getGraphViewBufferIdentity(captured.parameters), 'parameters']]);
    if (elevation.validity) {
      owners.set(getGraphViewBufferIdentity(elevation.validity), 'output.elevation.validity');
    }
    for (const [name, view, format, length] of [
      ['output.elevation.storage.values', elevation.storage.values, 'float32', cellCount],
      ['output.waterDepth', output.waterDepth, 'float32', cellCount],
      ['output.sediment', output.sediment, 'float32', cellCount],
      ['output.outflowFlux', output.outflowFlux, 'float32', 4 * cellCount],
      ['output.velocity', output.velocity, 'float32', 2 * cellCount],
      ...STATUS_WORDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const),
      ...EROSION_MASS_KEYS.map(
        name => [`output.status.massBalance.${name}`, massBalance[name], 'float32', 1] as const
      )
    ] as const) {
      validateView(name, view, format, length);
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${owner}`
      );
      owners.set(identity, name);
    }

    const reductionNodes = getErosionReductionShapes(cellCount).length;
    this.estimatedCommandNodeCount =
      6 + reductionNodes + captured.stepCount * (7 + 2 * Number(thermalErosion) + reductionNodes);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.props = {...captured, grid, cellSizeMode, boundary, thermalErosion, output};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {output, parameters} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      parameters,
      output.elevation.storage.values,
      output.elevation.validity,
      output.waterDepth,
      output.sediment,
      output.outflowFlux,
      output.velocity,
      ...Object.values(output.status.massBalance),
      ...STATUS_WORDS.map(name => output.status[name])
    ]);
    const {limits} = graph.device;
    const bindingCount = props.stepCount > 0 || output.elevation.validity ? 8 : 7;
    validateMaximumCount(
      id,
      'erosion storage bindings per shader stage',
      bindingCount,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const reductionShapes = getErosionReductionShapes(cellCount);
    for (const [invocationCount, workgroupSize] of [
      [cellCount],
      [EROSION_MATERIAL_BIN_WORDS],
      ...reductionShapes
    ] as readonly (readonly [number, number?])[]) {
      preflightWGSLKernelNode(graph, {
        id,
        operation: EROSION_OPERATION,
        bindings: [],
        invocationCount,
        workgroupSize: workgroupSize ?? getAutomaticWGSLKernelWorkgroupSize(invocationCount)
      });
    }
    validateTerrainBindings(graph, id, props, {
      'erosion material snapshot': 12 * cellCount,
      'erosion material bins': 4 * EROSION_MATERIAL_BIN_WORDS,
      'erosion thermal transfers': props.stepCount > 0 && props.thermalErosion ? 32 * cellCount : 0,
      'erosion hydraulic trial': props.stepCount > 0 ? 32 * cellCount : 0,
      'erosion dispatch table': 12 * (1 + reductionShapes.length)
    });
    return getHydraulicErosionNodes(graph, id, props, cellCount);
  }
}
