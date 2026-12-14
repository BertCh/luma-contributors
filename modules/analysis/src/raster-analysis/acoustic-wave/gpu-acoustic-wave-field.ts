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
import {
  type GPUApproximationStatusPort,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUSpatialContext,
  type GPUStatusScalar,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterBand, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateReactionDiffusionGridUnits} from '../reaction-diffusion/reaction-diffusion-grid';
import {
  ACOUSTIC_WAVE_DISPATCH_TEMPLATE_BYTE_LENGTH,
  createAcousticWaveNodes,
  getAcousticWaveDispatchWordCount
} from './acoustic-wave-nodes';
import {
  ACOUSTIC_WAVE_ID,
  ACOUSTIC_WAVE_VOLUME_ID,
  captureAcousticWaveGrid,
  captureAcousticWaveVolume,
  getAcousticWavePlan,
  GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT,
  GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS,
  GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT,
  GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT,
  GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT,
  GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH,
  GPU_ACOUSTIC_WAVE_VOLUME_PARAMETER_LENGTH,
  type GPUAcousticWaveFieldSettings,
  type GPUAcousticWaveVolume
} from './acoustic-wave-parameters';

const STATUS_FIELDS = [
  'stepCount',
  'complete',
  'invalidCount',
  'approximation',
  'propagationLimitReached',
  'cursorLimitReached',
  'numericalFailure'
] as const;

/** Three levels of 256-way reduction cover 2^24 cells; allow one final write pass. */
const INVALID_COUNT_NODE_ALLOWANCE = 4;
/** The published raster neighborhood pass dispatches in 8×8 tiles. */
const CALIBRATION_WORKGROUP_SIDE = 8;

export type GPUAcousticWaveCell = {column: number; row: number};
export type GPUAcousticWaveVoxel = GPUAcousticWaveCell & {layer: number};

export type GPUAcousticWaveFieldState = {
  /**
   * One packed pair per cell, on its positive column and row faces. These are particle velocities
   * multiplied by the constant reference impedance (density × maximumSoundSpeed). A closed face
   * is treated as zero. At pressure time t these faces are at time t - timeStep / 2.
   */
  particleVelocity: GraphDataView<'float32x2'>;
  /** One uint32 row. Initialize to zero for a new simulation. Also indexes waveform samples. */
  elapsedStepCount: GPUStatusScalar;
};

export type GPUAcousticWaveFieldStatus = Required<
  GPUApproximationStatusPort & GPUCompletenessStatusPort & GPUInvalidStatusPort
> & {
  /** Steps committed this submission. */
  stepCount: GPUStatusScalar;
  /** One if the cumulative propagation budget prevented further requested steps. */
  propagationLimitReached: GPUStatusScalar;
  /** One if the absolute elapsed-step capacity prevented further requested steps. */
  cursorLimitReached: GPUStatusScalar;
  /** One if a trial step or its source increment exceeded the mode's finite amplitude range. */
  numericalFailure: GPUStatusScalar;
};

export type GPUAcousticWaveFieldOutput = {
  /** Caller-owned persistent pressure at cell centers. Serves as both input and output. */
  pressure: GraphDataView<'float32'>;
  /** Maximum absolute pressure over the usable start and committed steps of this submission. */
  peakPressure: GraphDataView<'float32'>;
  /** Nonzero for open cells when initial input validation succeeds. */
  validity: GraphDataView<'uint32'>;
  receivers?: {
    /** Ordered receiver locations. Multiple receivers may read the same cell. */
    locations: readonly GPUAcousticWaveCell[];
    /**
     * Step-major pressure samples after each committed step. A wall sample is NaN.
     * Supply at least max(1, stepCount × receiverCount) rows, where receiverCount is locations.length
     * and stepCount is the requested number of time steps.
     */
    samples: GraphDataView<'float32'>;
  };
  /** Each status is one packed uint32 row, rewritten every submission. */
  status: GPUAcousticWaveFieldStatus;
};

export type GPUAcousticWaveFieldProps = GPUAcousticWaveFieldSettings & {
  id?: string;
  /** Omit for a 2D field. Use GPUAcousticWaveVolumeProps for a volume. */
  volume?: never;
  /** Planar orthogonal reference grid. Its affine bounds the minimum active axis spacings. */
  grid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  cellSizeMode?: 'uniform';
  /** Calibrated speed in affine distance units per second, aligned with grid. */
  soundSpeed: GPURasterBufferBand<'float32'>;
  /** Nonzero marks a rigid cell and closes all its incident faces. */
  rigidWall?: GraphDataView<'uint32'>;
  /** Active affine metrics and sponge width from getGPUAcousticWaveFieldParameterValues. */
  parameters: GraphDataView<'float32'>;
  state: GPUAcousticWaveFieldState;
  sources?: {
    /** Distinct open cells receiving additive pressure increments. */
    locations: readonly GPUAcousticWaveCell[];
    /** Number of samples per source. All sources are silent after this many elapsed steps. */
    sampleCount: number;
    /** Step-major pressure increments at the absolute simulation step. */
    samples: GraphDataView<'float32'>;
  };
  /** Number of physical time steps requested per submission, including zero. */
  stepCount: number;
  output: GPUAcousticWaveFieldOutput;
};

/**
 * Three-dimensional form of GPUAcousticWaveField on equally spaced, orthogonal layers.
 * Pressure, scaled velocity and source increments use GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE.
 * Cancellation can still lose small signals within this float32 range.
 */
export type GPUAcousticWaveVolumeProps = Omit<
  GPUAcousticWaveFieldProps,
  'volume' | 'state' | 'sources' | 'output'
> & {
  volume: GPUAcousticWaveVolume;
  /** Layer-major views with column fastest. The parameter view takes the four-word volume packet. */
  state: Omit<GPUAcousticWaveFieldState, 'particleVelocity'> & {
    /** Packed positive column, row and layer face velocities in reference-impedance units. */
    particleVelocity: GraphDataView<'float32x3'>;
  };
  sources?: Omit<NonNullable<GPUAcousticWaveFieldProps['sources']>, 'locations'> & {
    locations: readonly GPUAcousticWaveVoxel[];
  };
  output: Omit<GPUAcousticWaveFieldOutput, 'receivers'> & {
    receivers?: Omit<NonNullable<GPUAcousticWaveFieldOutput['receivers']>, 'locations'> & {
      locations: readonly GPUAcousticWaveVoxel[];
    };
  };
};

/** Graph bindings after locations have been snapshotted into flat cell indices. @internal */
export type AcousticWaveNodeProps = Pick<
  GPUAcousticWaveFieldProps,
  'grid' | 'soundSpeed' | 'rigidWall' | 'parameters' | 'stepCount'
> & {
  volume?: GPUAcousticWaveVolume;
  state: {
    particleVelocity: GraphDataView<'float32x2'> | GraphDataView<'float32x3'>;
    elapsedStepCount: GPUStatusScalar;
  };
  sources?: Pick<NonNullable<GPUAcousticWaveFieldProps['sources']>, 'sampleCount' | 'samples'>;
  output: Omit<GPUAcousticWaveFieldOutput, 'receivers'> & {
    receivers?: Pick<NonNullable<GPUAcousticWaveFieldOutput['receivers']>, 'samples'>;
  };
};

/**
 * Advances constant-density linear acoustics on a 2D grid or a layered 3D volume, with staggered
 * particle velocity, rigid faces and a centered-drag boundary sponge. The caller supplies
 * initial pressure, half-step particle velocity and a persistent elapsed-step cursor. For a new
 * source-driven run initialize all three to zero. Keep the active grid and medium consistent to
 * continue the same simulation.
 *
 * Compile-time: reference grid and optional volume, spatial context, spacing mode, CFL and
 * dispersion envelope, step count, point locations, band metadata, view shapes and optional ports.
 * Per-frame: active axis spacings, sponge width, input and state buffer contents. The fixed
 * time step is in seconds on an implicit relative axis.
 *
 * Status.invalidCount counts rejected open grid cells, sources on rigid cells, an invalid
 * parameter packet and an out-of-range cursor (one count for each). Invalid initial data refuses
 * the run and leaves persistent state untouched. Failed trials and elapsed limits preserve the
 * last committed state. Receiver samples after status.stepCount are untouched. A validity-zero pressure cell
 * has no meaningful value; its peak is NaN. Status.complete certifies that the inputs were
 * usable and all requested steps committed; approximation indicates a usable numerical result.
 */
export class GPUAcousticWaveField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Cumulative number of time steps allowed by the propagation budget and cursor capacity. */
  readonly maximumElapsedSteps: number;
  private readonly plan: ReturnType<typeof getAcousticWavePlan>;
  private readonly props: Readonly<AcousticWaveNodeProps>;
  private readonly sourceCells: readonly number[];
  private readonly receiverCells: readonly number[];
  private readonly views: readonly GraphDataView[];

  constructor(props: GPUAcousticWaveFieldProps | GPUAcousticWaveVolumeProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'volume',
      'spatialContext',
      'cellSizeMode',
      'soundSpeed',
      'rigidWall',
      'parameters',
      'state',
      'sources',
      'stepCount',
      'timeStep',
      'minimumSoundSpeed',
      'maximumSoundSpeed',
      'maximumFrequency',
      'maximumPropagationWavelengths',
      'output'
    ]);
    const id =
      captured.id ?? (captured.volume === undefined ? ACOUSTIC_WAVE_ID : ACOUSTIC_WAVE_VOLUME_ID);
    this.id = id;
    const grid = captureAcousticWaveGrid(id, captured.grid);
    const layerCellCount = validateRasterGrid(id, grid);
    const volume =
      captured.volume === undefined
        ? undefined
        : captureAcousticWaveVolume(id, captured.volume, layerCellCount);
    const cellCount = layerCellCount * (volume?.depth ?? 1);
    if (!volume) {
      validateCapacity(id, 'grid cell count', cellCount, 1, GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT);
    }
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      "grid.pixelInterpretation must be 'area' or 'point'"
    );
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      "cellSizeMode must be 'uniform' for planar ground spacing"
    );
    validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, captured.spatialContext);
    this.plan = getAcousticWavePlan(id, grid, captured, volume);
    this.maximumElapsedSteps = this.plan.maximumElapsedSteps;
    validateAcousticView(
      id,
      'parameters',
      captured.parameters,
      'float32',
      volume ? GPU_ACOUSTIC_WAVE_VOLUME_PARAMETER_LENGTH : GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH
    );
    validateCapacity(id, 'stepCount', captured.stepCount, 0, GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT);

    const soundSpeed = captureSoundSpeedBand(id, captured.soundSpeed, cellCount);
    const {rigidWall} = captured;
    if (rigidWall !== undefined)
      validateAcousticView(id, 'rigidWall', rigidWall, 'uint32', cellCount);
    validateRequirement(
      id,
      captured.state != null,
      'state must supply particleVelocity and elapsedStepCount'
    );
    const state = captureConstructionFields(captured.state, [
      'particleVelocity',
      'elapsedStepCount'
    ]);
    validateAcousticView(
      id,
      'state.particleVelocity',
      state.particleVelocity,
      volume ? 'float32x3' : 'float32x2',
      cellCount
    );
    validateAcousticView(id, 'state.elapsedStepCount', state.elapsedStepCount, 'uint32', 1);
    validateRequirement(
      id,
      captured.output != null,
      'output must supply pressure, peakPressure, validity and status'
    );
    const capturedOutput = captureConstructionFields(captured.output, [
      'pressure',
      'peakPressure',
      'validity',
      'receivers',
      'status'
    ]);
    validateAcousticView(id, 'output.pressure', capturedOutput.pressure, 'float32', cellCount);
    validateAcousticView(
      id,
      'output.peakPressure',
      capturedOutput.peakPressure,
      'float32',
      cellCount
    );
    validateAcousticView(id, 'output.validity', capturedOutput.validity, 'uint32', cellCount);

    validateRequirement(
      id,
      capturedOutput.status != null,
      `output.status must supply ${STATUS_FIELDS.join(', ')}`
    );
    validateStatusFields(
      id,
      capturedOutput.status,
      STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported (allowed: ${STATUS_FIELDS.join(', ')})`
    );
    const status = captureConstructionFields(capturedOutput.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      validateAcousticView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }

    const sources =
      captured.sources &&
      captureConstructionFields(captured.sources, ['locations', 'sampleCount', 'samples']);
    const receivers =
      capturedOutput.receivers &&
      captureConstructionFields(capturedOutput.receivers, ['locations', 'samples']);
    this.sourceCells = captureLocationCells(
      id,
      'sources',
      sources?.locations,
      grid,
      volume,
      Boolean(sources)
    );
    this.receiverCells = captureLocationCells(
      id,
      'output.receivers',
      receivers?.locations,
      grid,
      volume,
      Boolean(receivers)
    );
    validateRequirement(
      id,
      new Set(this.sourceCells).size === this.sourceCells.length,
      'sources.locations must use distinct cells'
    );
    if (sources) {
      validateCapacity(
        id,
        'sources.sampleCount',
        sources.sampleCount,
        1,
        GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS
      );
      const waveformValueCount = sources.sampleCount * this.sourceCells.length;
      validateCapacity(
        id,
        'sources.samples row count',
        waveformValueCount,
        1,
        GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT
      );
      validateAcousticView(id, 'sources.samples', sources.samples, 'float32', waveformValueCount);
    }
    if (receivers) {
      validateSinglePackedView(
        receivers.samples,
        ['float32'],
        `${id} output.receivers.samples`,
        id
      );
      const minimumSampleCapacity = Math.max(1, this.receiverCells.length * captured.stepCount);
      validateRequirement(
        id,
        receivers.samples.length >= minimumSampleCapacity,
        `output.receivers.samples must have at least ${minimumSampleCapacity} rows`
      );
    }

    const inputs = [
      soundSpeed.storage.values,
      soundSpeed.validity,
      rigidWall,
      sources?.samples,
      captured.parameters
    ];
    const buffers = new Map<object, string>();
    for (const view of inputs) {
      if (view) buffers.set(getGraphViewBufferIdentity(view), 'a read-only input');
    }
    const persistent = [
      ['output.pressure', capturedOutput.pressure],
      ['state.particleVelocity', state.particleVelocity],
      ['state.elapsedStepCount', state.elapsedStepCount]
    ] as const;
    for (const [name, view] of persistent) {
      validateRequirement(
        id,
        !view.buffer.transient,
        `${name} must use an imported nontransient buffer for replay`
      );
    }
    const writes = [
      ...persistent,
      ['output.peakPressure', capturedOutput.peakPressure],
      ['output.validity', capturedOutput.validity],
      ['output.receivers.samples', receivers?.samples],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]] as const)
    ] as const;
    for (const [name, view] of writes) {
      if (!view) continue;
      const buffer = getGraphViewBufferIdentity(view);
      const conflict = buffers.get(buffer);
      validateRequirement(
        id,
        conflict === undefined,
        `${name} must use a distinct buffer from ${conflict}`
      );
      buffers.set(buffer, name);
    }

    this.views = [...inputs, ...writes.map(([, view]) => view)].filter(view => view !== undefined);
    this.estimatedCommandNodeCount =
      INVALID_COUNT_NODE_ALLOWANCE +
      5 +
      Number(captured.stepCount > 0) +
      Number(Boolean(sources)) +
      captured.stepCount * (4 + Number(Boolean(sources)) + Number(Boolean(receivers)));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    this.props = {
      ...captured,
      grid,
      volume,
      soundSpeed,
      state,
      sources,
      output: {
        ...capturedOutput,
        receivers,
        status
      }
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, plan, sourceCells, receiverCells, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    const {grid, soundSpeed, volume} = props;
    const packedHeight = grid.height * (volume?.depth ?? 1);
    const needsCalibration =
      soundSpeed.validity === undefined ||
      soundSpeed.noDataValue !== undefined ||
      soundSpeed.scale !== undefined ||
      soundSpeed.offset !== undefined;
    if (needsCalibration) {
      const maximumAxis =
        CALIBRATION_WORKGROUP_SIDE * graph.device.limits.maxComputeWorkgroupsPerDimension;
      validateMaximumCount(id, 'grid.width for soundSpeed calibration', grid.width, maximumAxis);
      validateMaximumCount(
        id,
        volume
          ? 'grid.height × volume.depth for soundSpeed calibration'
          : 'grid.height for soundSpeed calibration',
        packedHeight,
        maximumAxis
      );
    }
    const cellCount = grid.width * packedHeight;
    validateRasterStorageBindings(graph, id, views, {
      'calibrated soundSpeed and validity': needsCalibration ? cellCount * 4 : 0,
      'cell speed coefficients and invalid-count flags': cellCount * 4,
      'trial pressure': props.stepCount ? cellCount * 4 : 0,
      'trial particle velocity': props.stepCount ? cellCount * (volume ? 12 : 8) : 0,
      'submission control': 16,
      'indirect dispatch template': props.stepCount
        ? ACOUSTIC_WAVE_DISPATCH_TEMPLATE_BYTE_LENGTH
        : 0,
      'each indirect dispatch table': getAcousticWaveDispatchWordCount(props.stepCount) * 4
    });
    return createAcousticWaveNodes(graph, id, props, plan, sourceCells, receiverCells);
  }
}

function validateAcousticView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'float32x3' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function captureSoundSpeedBand(
  id: string,
  input: GPURasterBufferBand<'float32'>,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  const captured =
    input &&
    captureConstructionFields(input, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
  validateRequirement(id, captured?.storage != null, 'soundSpeed must be a float32 buffer band');
  const band = snapshotRasterBand(captured);
  validateRequirement(
    id,
    band.format === 'float32' && band.storage.kind === 'buffer',
    'soundSpeed must be a float32 buffer band'
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    'soundSpeed.id must be a nonempty string'
  );
  if (band.scale !== undefined) validateFiniteNumber(id, 'soundSpeed.scale', band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, 'soundSpeed.offset', band.offset);
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, 'soundSpeed.noDataValue', band.noDataValue);
  }
  validateAcousticView(id, 'soundSpeed.storage.values', band.storage.values, 'float32', cellCount);
  if (band.validity !== undefined) {
    validateAcousticView(id, 'soundSpeed.validity', band.validity, 'uint32', cellCount);
  }
  return band as GPURasterBufferBand<'float32'>;
}

function captureLocationCells(
  id: string,
  name: string,
  locations: readonly (GPUAcousticWaveCell & {layer?: number})[] | undefined,
  grid: GPURasterMetadata,
  volume: GPUAcousticWaveVolume | undefined,
  present: boolean
): readonly number[] {
  if (!present) return [];
  validateRequirement(id, Array.isArray(locations), `${name}.locations must be an array`);
  validateCapacity(
    id,
    `${name}.locations length`,
    locations.length,
    1,
    GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT
  );
  return Array.from(locations, (location: GPUAcousticWaveCell & {layer?: number}, index) => {
    const path = `${name}.locations[${index}]`;
    validateRequirement(
      id,
      location != null,
      `${path} must supply ${volume ? 'column, row and layer' : 'column and row'}`
    );
    const captured = captureConstructionFields(location, ['column', 'row']);
    validateCapacity(id, `${path}.column`, captured.column, 0, grid.width - 1);
    validateCapacity(id, `${path}.row`, captured.row, 0, grid.height - 1);
    const cell = captured.row * grid.width + captured.column;
    if (!volume) return cell;
    const {layer = NaN} = captureConstructionFields(location, ['layer']);
    validateCapacity(id, `${path}.layer`, layer, 0, volume.depth - 1);
    return layer * grid.width * grid.height + cell;
  });
}
