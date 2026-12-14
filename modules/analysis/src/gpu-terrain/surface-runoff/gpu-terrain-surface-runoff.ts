// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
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
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {RUNOFF_LEDGER_WORD_COUNT} from './terrain-surface-runoff-kernels';
import {
  getSurfaceRunoffNodes,
  getSurfaceRunoffReductionShapes
} from './terrain-surface-runoff-nodes';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  validateRunoffGrid
} from './terrain-surface-runoff-parameters';

export type GPUTerrainSurfaceRunoffBoundary = 'closed' | 'open';
export type GPUTerrainSurfaceRunoffTimeStepping = 'adaptive' | 'fixed';

export type GPUTerrainSurfaceRunoffState = {
  /** Packed row-major cell depths in meters. Initialize dry cells to zero. */
  depth: GraphDataView<'float32'>;
  /** Signed sub-ulp depth correction in meters. Initialize to zero and persist with depth. */
  depthRemainder: GraphDataView<'float32'>;
  /**
   * Packed volumetric face discharge in m³/s. First (width + 1) * height column-normal faces,
   * then width * (height + 1) row-normal faces, each row-major. Positive points in the direction
   * of increasing column or row. Initialize to zero for water at rest.
   */
  faceDischarge: GraphDataView<'float32'>;
  /** Persistent row-major maximum depth in meters. Initialize to zero or known historical depths. */
  maximumDepth: GraphDataView<'float32'>;
};

/** Each field is a one-row float32 volume in cubic meters. Totals reset each encoding. */
export type GPUTerrainSurfaceRunoffMassBalance = {
  initialStorage: GraphDataView<'float32'>;
  rainIn: GraphDataView<'float32'>;
  infiltrationLoss: GraphDataView<'float32'>;
  outflow: GraphDataView<'float32'>;
  stored: GraphDataView<'float32'>;
  /** Sum of cell imbalances before rounding the independent storage totals, in cubic meters. */
  residual: GraphDataView<'float32'>;
};

/** `complete` certifies the requested step count, usable active state and a finite mass ledger. */
export type GPUTerrainSurfaceRunoffStatus = Required<
  Pick<GPUCompletenessStatusPort, 'complete'> &
    Pick<GPUApproximationStatusPort, 'approximation'> &
    Pick<GPUIterationStatusPort, 'iterationCount'>
> & {
  /** One when controls, active state and speeds are usable, and the mass ledger is finite. */
  validity: GraphDataView<'uint32'>;
  /** One when a fixed step exceeded the CFL bound. State stops at the last accepted step. */
  cflExceeded: GraphDataView<'uint32'>;
  /** One-row float32 seconds advanced in this encoding. */
  simulatedTime: GraphDataView<'float32'>;
  /** One-row float32 duration of the last accepted step, or zero if none ran. */
  lastTimeStep: GraphDataView<'float32'>;
  massBalance: GPUTerrainSurfaceRunoffMassBalance;
};

export type GPUTerrainSurfaceRunoffOutput = {
  /** Packed, row-major cell-centered speed in m/s. Dry and no-data cells report zero. */
  velocityMagnitude: GraphDataView<'float32'>;
  /** Packed uint32 rows. Nonzero marks a valid DEM cell with usable depth and published speed. */
  validity: GraphDataView<'uint32'>;
  status: GPUTerrainSurfaceRunoffStatus;
};

export type GPUTerrainSurfaceRunoffProps = {
  id?: string;
  /** Orthogonal raster grid. Latitude-dependent cell sizes also require axis alignment. */
  grid: GPURasterMetadata;
  /** Defaults to uniform, with affine axes measured in meters. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** DEM elevation in meters. Missing/nonfinite samples are impermeable walls. */
  elevation: GPURasterBand;
  /** Optional aligned rate band in m/s. Missing, nonfinite or negative samples use the scalar. */
  rainfall?: GPURasterBand;
  /** Optional aligned Manning band in s/m^(1/3). Missing, nonfinite or negative samples use the scalar. */
  roughness?: GPURasterBand;
  /** Optional aligned infiltration capacity in m/s. Missing, nonfinite or negative samples use the scalar. */
  infiltration?: GPURasterBand;
  /** Packed float32 georeference and controls from getGPUTerrainSurfaceRunoffParameterValues. */
  parameters: GraphDataView<'float32'>;
  state: GPUTerrainSurfaceRunoffState;
  /** Defaults to adaptive. A fixed step greater than the CFL bound is refused on the GPU. */
  timeStepping?: GPUTerrainSurfaceRunoffTimeStepping;
  /** Defaults to closed. Open outer faces drain one-way to a dry exterior at the local bed. */
  boundary?: GPUTerrainSurfaceRunoffBoundary;
  /** Requested steps per encoding. Zero publishes diagnostics without evolving persistent state. */
  stepCount: number;
  output: GPUTerrainSurfaceRunoffOutput;
};

const MASS_KEYS = [
  'initialStorage',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'stored',
  'residual'
] as const;
const STATUS_KEYS = [
  'complete',
  'approximation',
  'iterationCount',
  'validity',
  'cflExceeded',
  'simulatedTime',
  'lastTimeStep',
  'massBalance'
] as const;

function validateRunoffOutputFields(
  id: string,
  port: object,
  supported: readonly string[],
  message: string
): void {
  // Inspect property names without invoking getters on unsupported fields.
  for (
    let owner: object | null = port;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const field of Reflect.ownKeys(owner)) {
      if (owner !== port && field === 'constructor') continue;
      validateRequirement(
        id,
        supported.some(known => known === field),
        message
      );
    }
  }
}

/**
 * Advances rainfall, infiltration and staggered local-inertial shallow-water fluxes in place.
 *
 * Per-frame: parameter values, band contents, and the contents of caller-owned state/output views.
 * Compile-time: grid dimensions and metadata, cellSizeMode, band presence/metadata, all view
 * bindings, timeStepping, boundary, stepCount, and node ID. Use a consistent DEM, geometry and
 * boundary for replaying one simulation state. Each encoding publishes a fresh mass/time ledger.
 *
 * The model neglects advective momentum. This is an approximation for shallow, subcritical
 * floodplain flow. Large slopes, supercritical fronts and very low friction can reduce accuracy.
 */
export class GPUTerrainSurfaceRunoff implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTerrainSurfaceRunoffProps;
  private readonly cellCount: number;
  private readonly faceCount: number;

  constructor(props: GPUTerrainSurfaceRunoffProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'elevation',
      'rainfall',
      'roughness',
      'infiltration',
      'parameters',
      'state',
      'timeStepping',
      'boundary',
      'stepCount',
      'output'
    ]);
    const id = captured.id ?? 'terrain-surface-runoff';
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    const grid = snapshotRasterGrid(captured.grid);
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const timeStepping = captured.timeStepping ?? 'adaptive';
    const boundary = captured.boundary ?? 'closed';
    validateRequirement(
      id,
      captured.state != null,
      'state must supply depth, depthRemainder, maximumDepth and faceDischarge'
    );
    const state = captureConstructionFields(captured.state, [
      'depth',
      'depthRemainder',
      'faceDischarge',
      'maximumDepth'
    ]);
    validateRequirement(
      id,
      captured.output != null,
      'output must supply velocityMagnitude, validity and status'
    );
    const outputPorts = captureConstructionFields(captured.output, [
      'velocityMagnitude',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputPorts.status !== null && typeof outputPorts.status === 'object',
      'output.status must supply the runoff status fields'
    );
    validateRunoffOutputFields(
      id,
      outputPorts.status,
      STATUS_KEYS,
      'output.status must contain only supported runoff status fields'
    );
    const statusPorts = captureConstructionFields(outputPorts.status, STATUS_KEYS);
    validateRequirement(
      id,
      statusPorts.massBalance !== null && typeof statusPorts.massBalance === 'object',
      'output.status.massBalance must supply the volume fields'
    );
    validateRunoffOutputFields(
      id,
      statusPorts.massBalance,
      MASS_KEYS,
      'output.status.massBalance must contain only supported volume fields'
    );
    const status = {
      ...statusPorts,
      massBalance: captureConstructionFields(statusPorts.massBalance, MASS_KEYS)
    };
    const output = {...outputPorts, status};
    validateRequirement(id, captured.elevation != null, 'elevation must supply a raster band');
    const elevation = snapshotRasterBand(captured.elevation);
    const rainfall = captured.rainfall && snapshotRasterBand(captured.rainfall);
    const roughness = captured.roughness && snapshotRasterBand(captured.roughness);
    const infiltration = captured.infiltration && snapshotRasterBand(captured.infiltration);
    this.id = id;
    this.props = {
      ...captured,
      grid,
      cellSizeMode,
      timeStepping,
      boundary,
      state,
      output,
      elevation,
      rainfall,
      roughness,
      infiltration
    };
    this.cellCount = validateRunoffGrid(id, grid, cellSizeMode);
    this.faceCount = getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height);
    validateCapacity(
      id,
      'stepCount',
      captured.stepCount,
      0,
      GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT
    );
    validateRequirement(
      id,
      boundary === 'closed' || boundary === 'open',
      'boundary must be closed or open'
    );
    validateRequirement(
      id,
      timeStepping === 'adaptive' || timeStepping === 'fixed',
      'timeStepping must be adaptive or fixed'
    );
    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    );
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    const owners = new Map([[getGraphViewBufferIdentity(captured.parameters), 'parameters']]);
    const bands = {elevation, rainfall, roughness, infiltration};
    for (const [name, band] of Object.entries(bands)) {
      if (!band) continue;
      validateRasterBand(band, grid, `${id} ${name}`);
      validateRasterTextureBand(`${id} ${name}`, band, grid);
      if (band.storage.kind === 'buffer') {
        validateSinglePackedView(
          band.storage.values,
          [band.format],
          `${id} ${name}.storage.values`
        );
        validateViewLength(id, `${name}.storage.values`, band.storage.values, this.cellCount);
        if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
        if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
        owners.set(getGraphViewBufferIdentity(band.storage.values), `${name}.storage.values`);
      }
      if (band.validity) {
        validateSinglePackedView(band.validity, ['uint32'], `${id} ${name}.validity`);
        validateViewLength(id, `${name}.validity`, band.validity, this.cellCount);
        owners.set(getGraphViewBufferIdentity(band.validity), `${name}.validity`);
      }
      if (band.storage.kind === 'buffer') {
        // The published raster contract validates no-data sentinels and membership without allocation.
        new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
      }
    }
    for (const [name, view, format, length] of [
      ['state.depth', state.depth, 'float32', this.cellCount],
      ['state.depthRemainder', state.depthRemainder, 'float32', this.cellCount],
      ['state.maximumDepth', state.maximumDepth, 'float32', this.cellCount],
      ['state.faceDischarge', state.faceDischarge, 'float32', this.faceCount],
      ['output.velocityMagnitude', output.velocityMagnitude, 'float32', this.cellCount],
      ['output.validity', output.validity, 'uint32', this.cellCount],
      ...MASS_KEYS.map(
        name =>
          [`output.status.massBalance.${name}`, status.massBalance[name], 'float32', 1] as const
      ),
      ...(['complete', 'approximation', 'iterationCount', 'validity', 'cflExceeded'] as const).map(
        name => [`output.status.${name}`, status[name], 'uint32', 1] as const
      ),
      ['output.status.simulatedTime', status.simulatedTime, 'float32', 1],
      ['output.status.lastTimeStep', status.lastTimeStep, 'float32', 1]
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (name.startsWith('state.')) {
        validateRequirement(
          id,
          !view.buffer.transient,
          `${name} must use a persistent (non-transient) graph buffer`
        );
      }
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${owner}`
      );
      owners.set(identity, name);
    }

    // One canonicalization pass per band; count optional rate overlays separately.
    const forcingCount =
      Number(Boolean(rainfall)) + Number(Boolean(roughness)) + Number(Boolean(infiltration));
    const cellReductionNodes = getSurfaceRunoffReductionShapes(this.cellCount).length;
    const rowReductionNodes = getSurfaceRunoffReductionShapes(grid.height).length;
    this.estimatedCommandNodeCount =
      14 +
      2 * forcingCount +
      7 * cellReductionNodes +
      2 * rowReductionNodes +
      captured.stepCount * (15 + 7 * cellReductionNodes);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, cellCount, faceCount} = this;
    validateTerrainBindings(graph, id, props, {
      'cell budgets, ledger and forcing planes':
        Float32Array.BYTES_PER_ELEMENT * RUNOFF_LEDGER_WORD_COUNT * cellCount,
      'trial face discharges': props.stepCount > 0 ? 4 * faceCount : 0
    });
    for (const band of [props.elevation, props.rainfall, props.roughness, props.infiltration]) {
      if (band) validateRasterBandBelongsToGraph(id, graph, band, []);
    }
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      ...Object.values(props.state),
      props.output.velocityMagnitude,
      props.output.validity,
      ...Object.values(props.output.status.massBalance),
      ...STATUS_KEYS.filter(key => key !== 'massBalance').map(key => props.output.status[key])
    ]);
    return getSurfaceRunoffNodes(graph, id, props, cellCount, faceCount);
  }
}
