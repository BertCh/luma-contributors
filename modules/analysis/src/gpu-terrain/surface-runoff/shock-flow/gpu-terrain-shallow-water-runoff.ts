// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand} from '@luma.gl/graph/gpu-raster';
import type {GPUIterationStatusPort} from '../../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterTextureBand
} from '../../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../../terrain-processing/terrain-binding-preflight';
import type {
  GPUTerrainSurfaceRunoffOutput,
  GPUTerrainSurfaceRunoffProps,
  GPUTerrainSurfaceRunoffState,
  GPUTerrainSurfaceRunoffStatus
} from '../gpu-terrain-surface-runoff';
import {RUNOFF_LEDGER_WORD_COUNT} from '../terrain-surface-runoff-kernels';
import {getSurfaceRunoffReductionShapes} from '../terrain-surface-runoff-nodes';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  validateRunoffGrid
} from '../terrain-surface-runoff-parameters';
import {getShallowWaterRunoffNodes, validateShallowWaterDevice} from './shallow-water-runoff-nodes';
import {
  GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_RETRIES,
  MASS_BALANCE_FIELDS,
  PREDICTED_CELL_WORD_COUNT,
  SHALLOW_WATER_CONTROL_WORD_COUNT,
  SHALLOW_WATER_STATUS_FIELDS,
  SHALLOW_WATER_STATUS_WORDS,
  TRIAL_FACE_WORD_COUNT
} from './shallow-water-runoff-parameters';

export type GPUTerrainShallowWaterRunoffState = GPUTerrainSurfaceRunoffState & {
  /** Packed cell-average h times velocity in m²/s, ordered by increasing column and row. */
  momentum: GraphDataView<'float32x2'>;
};

export type GPUTerrainShallowWaterRunoffStatus = Omit<
  GPUTerrainSurfaceRunoffStatus,
  'cflExceeded'
> &
  Required<Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>> & {
    /** One when the terminal refusal was a CFL violation. Cleared after an accepted retry. */
    cflExceeded: GraphDataView<'uint32'>;
    /** Number of refused trials, including any terminal refusal. */
    rejectionCount: GraphDataView<'uint32'>;
    /** One when a time step was refused and its allowed adaptive retries were exhausted. */
    retryLimitReached: GraphDataView<'uint32'>;
    /** One when adaptive selection or an otherwise permitted retry needs a subnormal duration. */
    minimumDurationReached: GraphDataView<'uint32'>;
  };

export type GPUTerrainShallowWaterRunoffOutput = Omit<GPUTerrainSurfaceRunoffOutput, 'status'> & {
  status: GPUTerrainShallowWaterRunoffStatus;
};

export type GPUTerrainShallowWaterRunoffProps = Omit<
  GPUTerrainSurfaceRunoffProps,
  'state' | 'output'
> & {
  state: GPUTerrainShallowWaterRunoffState;
  /** Total trial slots in one encoding. Defaults to stepCount plus maximumRetries. */
  maximumIterations?: number;
  /** Halvings per physical step. Defaults to eight for adaptive and zero for fixed. */
  maximumRetries?: number;
  output: GPUTerrainShallowWaterRunoffOutput;
};

function captureRunoffBand(id: string, name: string, band: GPURasterBand): GPURasterBand {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must supply a raster band`
  );
  const fields = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const storage = fields.storage;
  validateRequirement(
    id,
    storage !== null && typeof storage === 'object',
    `${name}.storage must be a buffer or texture`
  );
  const kind = storage.kind;
  validateRequirement(
    id,
    kind === 'buffer' || kind === 'texture',
    `${name}.storage must be a buffer or texture`
  );
  const capturedStorage =
    kind === 'buffer'
      ? {kind: 'buffer' as const, ...captureConstructionFields(storage, ['values'])}
      : {kind: 'texture' as const, ...captureConstructionFields(storage, ['view', 'channel'])};
  validateRequirement(
    id,
    capturedStorage.kind === 'buffer'
      ? capturedStorage.values != null
      : capturedStorage.view != null,
    capturedStorage.kind === 'buffer'
      ? `${name}.storage.values must be a view`
      : `${name}.storage.view must be a texture view`
  );
  // The typed source ties format to storage. The shared raster validators check that pairing.
  return snapshotRasterBand({...fields, storage: capturedStorage} as GPURasterBand);
}

/**
 * Solves the depth-averaged shallow-water equations on an orthogonal raster with a bounded
 * MUSCL–Hancock step, hydrostatic reconstruction and an HLLC flux. Cell momentum is the persistent
 * flow state. Face discharge is the last accepted mass flux in the Tier A layout.
 *
 * Per-frame: contents of the parameter buffer, all raster bands and all state/output views.
 * Compile-time: ID, grid and metric mode, bands and view bindings, boundary, timeStepping,
 * stepCount, maximumIterations and maximumRetries.
 *
 * Adaptive steps are selected on the GPU from accepted-state wave speeds. A trial failing the
 * face CFL or numerical checks is discarded and rerun from the accepted state at half duration.
 * Fixed mode uses the requested duration and stops at the first refusal. Each encoding resets
 * the volume/time ledger. Status iterationCount counts accepted steps. Both complete and converged
 * certify all requested steps and a usable accepted checkpoint. Status validity describes that
 * checkpoint even after a refusal, including retained face discharge when no trial was accepted.
 * The cflExceeded flag describes a terminal CFL refusal.
 *
 * Terrain is represented as piecewise constant float32 elevation, with its common offset omitted.
 * Use a local elevation datum to resolve small relief. Geographic and Web Mercator modes use
 * local ground measures with no spherical curvature forces. Forcing and Manning drag are split
 * from transport. A dry cell, an active dry cardinal neighbor, or an inadmissible predictor
 * falls back to first-order states on all four edges. A face conducts only when a depth after
 * the hydrostatic cut exceeds the dry threshold.
 */
export class GPUTerrainShallowWaterRunoff implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTerrainShallowWaterRunoffProps & {
    maximumIterations: number;
    maximumRetries: number;
  };
  private readonly cellCount: number;
  private readonly faceCount: number;

  constructor(props: GPUTerrainShallowWaterRunoffProps) {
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
      'maximumIterations',
      'maximumRetries',
      'output'
    ]);
    const id = captured.id ?? 'terrain-shallow-water-runoff';
    this.id = id;
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object',
      'grid must supply raster metadata'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const boundary = captured.boundary ?? 'closed';
    const timeStepping = captured.timeStepping ?? 'adaptive';
    validateRequirement(
      id,
      boundary === 'closed' || boundary === 'open',
      'boundary must be closed or open'
    );
    validateRequirement(
      id,
      timeStepping === 'fixed' || timeStepping === 'adaptive',
      'timeStepping must be fixed or adaptive'
    );
    this.cellCount = validateRunoffGrid(id, grid, cellSizeMode);
    this.faceCount = getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height);
    validateCapacity(
      id,
      'stepCount',
      captured.stepCount,
      0,
      GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT
    );
    const retryLimit =
      timeStepping === 'fixed' ? 0 : GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_RETRIES;
    const maximumRetries = captured.maximumRetries ?? retryLimit;
    const maximumIterations =
      captured.maximumIterations ??
      (captured.stepCount === 0 ? 0 : captured.stepCount + maximumRetries);
    validateCapacity(id, 'maximumRetries', maximumRetries, 0, retryLimit);
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_TERRAIN_SHALLOW_WATER_RUNOFF_MAXIMUM_ITERATIONS
    );
    const elevation = captureRunoffBand(id, 'elevation', captured.elevation);
    const rainfall =
      captured.rainfall === undefined
        ? undefined
        : captureRunoffBand(id, 'rainfall', captured.rainfall);
    const roughness =
      captured.roughness === undefined
        ? undefined
        : captureRunoffBand(id, 'roughness', captured.roughness);
    const infiltration =
      captured.infiltration === undefined
        ? undefined
        : captureRunoffBand(id, 'infiltration', captured.infiltration);
    validateRequirement(
      id,
      captured.state != null,
      'state must supply depth, depthRemainder, momentum, faceDischarge and maximumDepth'
    );
    const state = captureConstructionFields(captured.state, [
      'depth',
      'depthRemainder',
      'momentum',
      'faceDischarge',
      'maximumDepth'
    ]);
    validateRequirement(
      id,
      captured.output != null,
      'output must supply velocityMagnitude, validity and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'velocityMagnitude',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must supply the shallow-water status fields'
    );
    const statusFields = captureWritableStatusFields(
      id,
      outputFields.status,
      SHALLOW_WATER_STATUS_FIELDS
    );
    validateRequirement(
      id,
      statusFields.massBalance !== null && typeof statusFields.massBalance === 'object',
      'output.status.massBalance must supply the volume fields'
    );
    const massBalance = captureWritableStatusFields(
      id,
      statusFields.massBalance,
      MASS_BALANCE_FIELDS,
      'output.status.massBalance'
    );
    const status = {...statusFields, massBalance};
    const output = {...outputFields, status};

    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    );
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`, id);
    const owners = new Map([[getGraphViewBufferIdentity(captured.parameters), 'parameters']]);
    for (const [name, band] of Object.entries({elevation, rainfall, roughness, infiltration})) {
      if (!band) continue;
      validateRasterBand(band, grid, `${id} ${name}`);
      if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
      if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
      if (band.storage.kind === 'buffer') {
        const values = band.storage.values;
        validateViewLength(id, `${name}.storage.values`, values, this.cellCount);
        validateSinglePackedView(values, [band.format], `${id} ${name}.storage.values`, id);
        owners.set(getGraphViewBufferIdentity(values), `${name}.storage.values`);
      }
      if (band.validity) {
        validateViewLength(id, `${name}.validity`, band.validity, this.cellCount);
        validateSinglePackedView(band.validity, ['uint32'], `${id} ${name}.validity`, id);
        owners.set(getGraphViewBufferIdentity(band.validity), `${name}.validity`);
      }
      if (band.storage.kind === 'buffer') {
        new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
      } else {
        validateRasterTextureBand(`${id} ${name}`, band, grid);
      }
    }
    for (const [name, view, format, length] of [
      ['state.depth', state.depth, 'float32', this.cellCount],
      ['state.depthRemainder', state.depthRemainder, 'float32', this.cellCount],
      ['state.maximumDepth', state.maximumDepth, 'float32', this.cellCount],
      ['state.momentum', state.momentum, 'float32x2', this.cellCount],
      ['state.faceDischarge', state.faceDischarge, 'float32', this.faceCount],
      ['output.velocityMagnitude', output.velocityMagnitude, 'float32', this.cellCount],
      ['output.validity', output.validity, 'uint32', this.cellCount],
      ...SHALLOW_WATER_STATUS_WORDS.map(
        name => [`output.status.${name}`, status[name], 'uint32', 1] as const
      ),
      ['output.status.simulatedTime', status.simulatedTime, 'float32', 1],
      ['output.status.lastTimeStep', status.lastTimeStep, 'float32', 1],
      ...MASS_BALANCE_FIELDS.map(
        name => [`output.status.massBalance.${name}`, massBalance[name], 'float32', 1] as const
      )
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      if (name.startsWith('state.')) {
        validateRequirement(
          id,
          !view.buffer.transient,
          `${name} must use a persistent graph buffer`
        );
      }
      const otherOwner = owners.get(getGraphViewBufferIdentity(view));
      validateRequirement(
        id,
        otherOwner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${otherOwner}`
      );
      owners.set(getGraphViewBufferIdentity(view), name);
    }

    this.props = {
      ...captured,
      grid,
      cellSizeMode,
      boundary,
      timeStepping,
      elevation,
      rainfall,
      roughness,
      infiltration,
      state,
      output,
      maximumIterations,
      maximumRetries
    };
    const reductionCount = getSurfaceRunoffReductionShapes(this.cellCount).length;
    const faceReductionCount = getSurfaceRunoffReductionShapes(this.faceCount).length;
    const forcingCount = [rainfall, roughness, infiltration].filter(Boolean).length;
    const scheduledAttempts = captured.stepCount > 0 ? maximumIterations : 0;
    // The final face check certifies retained discharge separately from cell diagnostics.
    this.estimatedCommandNodeCount =
      12 +
      faceReductionCount +
      2 * forcingCount +
      2 * reductionCount +
      scheduledAttempts * (15 + 7 * reductionCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, cellCount, faceCount} = this;
    const hasTrials = props.stepCount > 0 && props.maximumIterations > 0;
    const reductionCount = getSurfaceRunoffReductionShapes(cellCount).length;
    validateTerrainBindings(graph, id, props, {
      'accepted cell ledger': 4 * RUNOFF_LEDGER_WORD_COUNT * cellCount,
      'predicted cell edges': hasTrials ? 4 * PREDICTED_CELL_WORD_COUNT * cellCount : 0,
      'tentative faces': hasTrials ? 4 * TRIAL_FACE_WORD_COUNT * faceCount : 0,
      'retained face validity': 4 * faceCount,
      'rollback control': 4 * Math.max(SHALLOW_WATER_CONTROL_WORD_COUNT, 3 * (2 + reductionCount))
    });
    const bands = [props.elevation, props.rainfall, props.roughness, props.infiltration].filter(
      (band): band is GPURasterBand => Boolean(band)
    );
    for (const band of bands) validateRasterBandBelongsToGraph(id, graph, band, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      ...Object.values(props.state),
      props.output.velocityMagnitude,
      props.output.validity,
      ...Object.values(props.output.status.massBalance),
      ...SHALLOW_WATER_STATUS_WORDS.map(field => props.output.status[field]),
      props.output.status.simulatedTime,
      props.output.status.lastTimeStep
    ]);
    validateShallowWaterDevice(graph, id, props.grid, bands);
    return getShallowWaterRunoffNodes(graph, id, props, cellCount, faceCount);
  }
}
