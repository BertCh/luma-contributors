// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateDisjointWritableViews,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  type GPUStatusScalar
} from '@luma-contributors/analysis/analysis-core';
import {WAVE_FACE_WORDS} from './ms-wave-wgsl';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  importGraphBuffer,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph
} from '../raster-band-utils';
import {
  createNearshoreWaveNodes,
  getNearshoreWaveReductionCount,
  getNearshoreWaveNodeCount
} from './nearshore-waves-nodes';
import {
  GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_COUNT,
  GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_SAMPLES,
  GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH,
  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,
  NEARSHORE_WAVE_COMPONENT_STRIDE,
  NEARSHORE_WAVES_ID,
  resolveNearshoreWavesOptions,
  type NearshoreWavesConfiguration,
  type NearshoreWavesOptions
} from './nearshore-waves-parameters';
import {
  WAVE_CONTROL_WORDS,
  WAVE_MEDIUM_WORDS,
  WAVE_STATE_WORDS,
  WAVE_STATISTICS_WORDS
} from './nearshore-waves-wgsl';

const STATISTIC_FIELDS = [
  'significantHeight',
  'maximumCrest',
  'breakingShare',
  'meanCurrent'
] as const;
const GAUGE_FIELDS = ['cells', 'sampleCapacity', 'surfaceElevation', 'time', 'cursor'] as const;
const OUTPUT_FIELDS = [
  'surfaceElevation',
  'wet',
  'velocity',
  'breaking',
  'status',
  'statistics',
  'gauges'
] as const;

/** Row-major statistics for the caller's accumulation window. */
export type GPUNearshoreWavesStatistics = {
  /** Four times the population standard deviation of sampled eta, in metres. */
  significantHeight: GraphDataView<'float32'>;
  /** Highest sampled eta in metres, NaN for an empty window. */
  maximumCrest: GraphDataView<'float32'>;
  /** Fraction of sampled steps with positive breaking intensity. */
  breakingShare: GraphDataView<'float32'>;
  /** Time-weighted depth-averaged velocity in column and row axes, in m/s. */
  meanCurrent: GraphDataView<'float32x2'>;
};

/** Fixed gauge count and caller-owned sample-major ring. */
export type GPUNearshoreWavesGauges = {
  /** Each word is a row-major cell index. View length sets the compiled gauge count. */
  cells: GraphDataView<'uint32'>;
  /** Number of sample slots in the ring. */
  sampleCapacity: number;
  /** One float32 for each [sample slot, gauge]; out-of-range gauge cells write NaN. */
  surfaceElevation: GraphDataView<'float32'>;
  /** End-of-step solver time in seconds for each slot. */
  time: GraphDataView<'float32'>;
  /** A single packed [next slot, number of valid slots] uint32x2. */
  cursor: GraphDataView<'uint32x2'>;
};

/** Caller-owned row-major destinations. */
export type GPUNearshoreWavesOutput = {
  /** Free-surface elevation relative to still water in metres; dry cells hold relative bed height. */
  surfaceElevation: GraphDataView<'float32'>;
  /** One when the local water depth is greater than the wet threshold, zero otherwise. */
  wet: GraphDataView<'uint32'>;
  /** Cell-centred, depth-averaged current in grid axes [column, row], in m/s. */
  velocity: GraphDataView<'float32x2'>;
  /** Optional instantaneous breaking intensity, between zero and one. */
  breaking?: GraphDataView<'float32'>;
  /** Sticky failure flag. One on invalid input, a CFL or depth violation, or numerical blow-up. */
  status: {unstable: GPUStatusScalar};
  /** Optional destinations for an independently controlled accumulation window. */
  statistics?: GPUNearshoreWavesStatistics;
  /** Optional gauge sample ring. Updated independently of statistics. */
  gauges?: GPUNearshoreWavesGauges;
};

/** Properties for {@link GPUNearshoreWaves}. */
export type GPUNearshoreWavesProps = NearshoreWavesOptions & {
  /** Node and resource prefix. Defaults to 'nearshore-waves'. */
  id?: string;
  /** Axis-aligned grid with square metre cells and columns advancing east. */
  grid: GPURasterMetadata;
  /** Packed float32 buffer band in metres positive up, with identity calibration. */
  elevation: GPURasterBand;
  /** Packed values from getGPUNearshoreWavesParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Packed [amplitude in m, period in s, direction from in degrees, phase in radians]. */
  components?: GraphDataView<'float32' | 'float32x4'>;
  /** Optional reset state [eta, east face velocity, south face velocity, unused] per cell. */
  initialState?: GraphDataView<'float32x4'>;
  /** Read Manning roughness from parameter word 11. Defaults to the fixed coefficient 0.02. */
  useManningParameter?: boolean;
  /** Caller-owned solver and diagnostic views. */
  output: GPUNearshoreWavesOutput;
};

/**
 * Advances one step of a nonlinear depth-integrated, phase-resolving wave model per encoding.
 * Compile-time: grid, maximumDepth, component capacity, wave-maker side, solid sides, sponge
 * width, ring shape and presence of optional views. Per frame: view contents, including still
 * water level, time step, incident components and reset/statistics controls.
 *
 * Each instance belongs to one graph. Destroy the compiled graph before calling destroy().
 */
export class GPUNearshoreWaves implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Number of parallel line-reduction passes per Runge–Kutta stage. */
  readonly pressureIterationCount: number;
  private readonly configuration: NearshoreWavesConfiguration;
  private readonly props: Readonly<GPUNearshoreWavesProps>;
  private readonly elevationValues: GraphDataView<'float32'>;
  private readonly inputs: Record<string, GraphDataView | undefined>;
  private readonly outputs: Record<string, GraphDataView | undefined>;
  private readonly buffers: Buffer[] = [];
  private destroyed = false;

  constructor(props: GPUNearshoreWavesProps) {
    validateRequirement(
      NEARSHORE_WAVES_ID,
      props !== null && typeof props === 'object',
      'props must be a record'
    );
    const values = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'parameters',
      'components',
      'initialState',
      'useManningParameter',
      'output',
      'maximumDepth',
      'maximumComponentCount',
      'waveMakerSide',
      'solidSides',
      'spongeWidth',
      'lateralWaveMakerSide',
      'maximumFroude',
      'manningAtAllDepths',
      'breakingViscosity',
      'breakingCessationRatio',
      'breakingDiffusionLimit'
    ]);
    const id = values.id ?? NEARSHORE_WAVES_ID;
    this.id = id;
    validateRequirement(
      id,
      Boolean(values.grid) && Array.isArray(values.grid.affine),
      'grid must provide an affine'
    );
    validateRequirement(
      id,
      Boolean(values.elevation?.storage),
      'elevation.storage must provide a buffer band'
    );
    validateRequirement(
      id,
      Boolean(values.output) && typeof values.output === 'object',
      'output must be a record'
    );
    const grid = snapshotRasterGrid(values.grid);
    const elevation = snapshotRasterBand(values.elevation);
    this.configuration = resolveNearshoreWavesOptions(id, grid, values);
    const outputFields = captureConstructionFields(values.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status.unstable must be provided'
    );
    validateStatusFields(
      id,
      outputFields.status,
      ['unstable'],
      field => `output.status.${String(field)} is unsupported (allowed: unstable)`
    );
    const status = captureConstructionFields(outputFields.status, ['unstable']);
    const statistics =
      outputFields.statistics &&
      captureConstructionFields(outputFields.statistics, STATISTIC_FIELDS);
    const gauges =
      outputFields.gauges && captureConstructionFields(outputFields.gauges, GAUGE_FIELDS);
    const output = {...outputFields, status, statistics, gauges};
    this.props = {...values, grid, elevation, output, solidSides: values.solidSides?.slice()};
    const cellCount = grid.width * grid.height;
    const validateView = (
      name: string,
      view: GraphDataView | undefined,
      format: GraphDataView['format'],
      length: number
    ) => {
      validateRequirement(
        id,
        Boolean(view),
        `${name} must be a packed ${format} view of length at least ${length}`
      );
      if (!view) return;
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateRequirement(id, view.length >= length, `${name} must have at least ${length} rows`);
    };
    validateRequirement(
      id,
      elevation.storage.kind === 'buffer' &&
        elevation.format === 'float32' &&
        (elevation.scale ?? 1) === 1 &&
        (elevation.offset ?? 0) === 0 &&
        elevation.noDataValue === undefined,
      'elevation must be a packed float32 buffer band with identity calibration and validity or NaN for no data'
    );
    if (elevation.storage.kind !== 'buffer') {
      throw new Error(`${id} elevation.storage.kind must be buffer`);
    }
    this.elevationValues = elevation.storage.values as GraphDataView<'float32'>;
    validateView('elevation.storage.values', this.elevationValues, 'float32', cellCount);
    if (elevation.validity)
      validateView('elevation.validity', elevation.validity, 'uint32', cellCount);
    validateRequirement(
      id,
      values.useManningParameter === undefined || typeof values.useManningParameter === 'boolean',
      'useManningParameter must be a boolean'
    );
    validateView(
      'parameters',
      values.parameters,
      'float32',
      values.useManningParameter
        ? GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH
        : GPU_NEARSHORE_WAVES_PARAMETER_LENGTH
    );
    if (this.configuration.maker >= 0 || values.components) {
      const scalarWords = values.components?.format === 'float32';
      validateView(
        'components',
        values.components,
        scalarWords ? 'float32' : 'float32x4',
        this.configuration.maximumComponentCount *
          (scalarWords ? NEARSHORE_WAVE_COMPONENT_STRIDE : 1)
      );
    }
    if (values.initialState)
      validateView('initialState', values.initialState, 'float32x4', cellCount);
    validateView('output.surfaceElevation', output.surfaceElevation, 'float32', cellCount);
    validateView('output.wet', output.wet, 'uint32', cellCount);
    validateView('output.velocity', output.velocity, 'float32x2', cellCount);
    if (output.breaking) validateView('output.breaking', output.breaking, 'float32', cellCount);
    validateView('output.status.unstable', status.unstable, 'uint32', 1);
    validateCapacity(id, 'output.status.unstable.length', status.unstable.length, 1, 1);
    this.inputs = {
      'elevation.storage.values': this.elevationValues,
      'elevation.validity': elevation.validity,
      parameters: values.parameters,
      components: values.components,
      initialState: values.initialState,
      'output.gauges.cells': gauges?.cells
    };
    this.outputs = {
      'output.surfaceElevation': output.surfaceElevation,
      'output.wet': output.wet,
      'output.velocity': output.velocity,
      'output.breaking': output.breaking,
      'output.status.unstable': status.unstable
    };
    if (statistics) {
      for (const field of STATISTIC_FIELDS) {
        const view = statistics[field];
        const name = `output.statistics.${field}`;
        validateView(name, view, field === 'meanCurrent' ? 'float32x2' : 'float32', cellCount);
        this.outputs[name] = view;
      }
    }
    if (gauges) {
      validateView('output.gauges.cells', gauges.cells, 'uint32', 1);
      validateCapacity(
        id,
        'output.gauges.cells.length',
        gauges.cells.length,
        1,
        GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_COUNT
      );
      validateCapacity(
        id,
        'output.gauges.sampleCapacity',
        gauges.sampleCapacity,
        1,
        GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_SAMPLES
      );
      validateView(
        'output.gauges.surfaceElevation',
        gauges.surfaceElevation,
        'float32',
        gauges.cells.length * gauges.sampleCapacity
      );
      validateView('output.gauges.time', gauges.time, 'float32', gauges.sampleCapacity);
      validateView('output.gauges.cursor', gauges.cursor, 'uint32x2', 1);
      validateCapacity(id, 'output.gauges.cursor.length', gauges.cursor.length, 1, 1);
      this.outputs['output.gauges.surfaceElevation'] = gauges.surfaceElevation;
      this.outputs['output.gauges.time'] = gauges.time;
      this.outputs['output.gauges.cursor'] = gauges.cursor;
    }
    validateDisjointWritableViews(id, this.outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, this.outputs, this.inputs);
    this.pressureIterationCount = getNearshoreWaveReductionCount(this.configuration);
    this.estimatedCommandNodeCount = getNearshoreWaveNodeCount(this.configuration, output);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, configuration} = this;
    validateRequirement(
      id,
      !this.destroyed && this.buffers.length === 0,
      'a resident solver must be declared once before destroy'
    );
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.outputs)
    ]);
    const cellCount = configuration.width * configuration.height;
    validateRequirement(
      id,
      graph.device.limits.maxStorageBuffersPerShaderStage >= 8,
      'solver stepping needs at least eight storage bindings per compute stage'
    );
    for (const [name, elements] of [
      ['cell geometry', WAVE_MEDIUM_WORDS * cellCount],
      ['face fluxes', WAVE_FACE_WORDS * cellCount],
      ['resident state', WAVE_STATE_WORDS * cellCount],
      ['statistics state', props.output.statistics ? WAVE_STATISTICS_WORDS * cellCount : 0]
    ] as const) {
      validateGPUStorageBindingByteLength(graph.device, id, name, elements * 4, 'reduce grid size');
      validateCapacity(
        id,
        `${name} byteLength`,
        elements * 4,
        0,
        graph.device.limits.maxBufferSize
      );
    }
    // Caller views can be larger than the prefix this contributor accesses, but the full binding must fit.
    for (const [name, view] of Object.entries({...this.inputs, ...this.outputs})) {
      if (view)
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          view.rowByteLength * view.length + getViewElementOffset(view) * 4,
          'reduce view capacity'
        );
    }
    const resident = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ): GraphDataView<Format> => {
      const buffer = graph.device.createBuffer({
        id: `${id}-internal-${name}`,
        byteLength: length * 4,
        usage: Buffer.STORAGE
      });
      this.buffers.push(buffer);
      return allocateScratchResource(`${id}-internal-${name}`, resourceId =>
        importGraphBuffer(graph, resourceId, buffer, format, length)
      );
    };
    try {
      return createNearshoreWaveNodes(graph, id, configuration, props, this.elevationValues, {
        state: resident('state', 'float32', WAVE_STATE_WORDS * cellCount),
        control: resident('control', 'uint32', WAVE_CONTROL_WORDS),
        statistics:
          props.output.statistics &&
          resident('statistics', 'float32', WAVE_STATISTICS_WORDS * cellCount)
      });
    } catch (error) {
      this.destroy();
      throw error;
    }
  }

  /** Release resident state after destroying the compiled graph. */
  destroy(): void {
    this.destroyed = true;
    for (const buffer of this.buffers.splice(0)) buffer.destroy();
  }
}
