// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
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
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {DIFFUSION_MASS_NODE_COUNT} from './raster-diffusion-mass-nodes';
import {getRasterDiffusionNodes} from './raster-diffusion-nodes';
import {
  getDiffusionCellSize,
  validateDiffusionEnvelope,
  GPU_RASTER_DIFFUSION_MAXIMUM_CELL_COUNT,
  GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS,
  GPU_RASTER_DIFFUSION_MAXIMUM_STEP_COUNT,
  GPU_RASTER_DIFFUSION_PARAMETER_LENGTH
} from './raster-diffusion-parameters';

const STATUS_KEYS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'complete',
  'approximation',
  'massConserved'
] as const;

/** Published raster neighborhood and texture conversion both use 8 × 8 workgroups. */
const DIFFUSION_BAND_WORKGROUP_SIZE = 8;
/** The implicit update adds the fixed right-hand-side state to the explicit update's bindings. */
const DIFFUSION_EXPLICIT_UPDATE_BINDINGS = 7;
const DIFFUSION_IMPLICIT_UPDATE_BINDINGS = 8;
/** State, settings, control, domain and forcing, before optional input bands and validity. */
const DIFFUSION_DOMAIN_BASE_BINDINGS = 5;

export type GPURasterDiffusionMethod = 'explicit' | 'implicit-jacobi';
export type GPURasterDiffusionBoundary = 'neumann' | 'dirichlet';

/**
 * Scalar uint32 diagnostics rewritten on every encoding. `complete` has the same predicate as
 * `converged`. `iterationCount` counts committed explicit steps or accepted Jacobi updates of
 * committed steps. `iterationLimitReached` and `approximation` record a budget exit in any
 * committed solve. `invalidCount` counts rejected cells at input validation or the first failed
 * pass, plus one if the parameter record is invalid. Closed no-data cells do not count.
 */
export type GPURasterDiffusionStatus = GPUIterationStatusPort &
  GPUInvalidStatusPort &
  GPUCompletenessStatusPort &
  GPUApproximationStatusPort & {
    /** One if all steps finished and every implicit solve met tolerance. */
    converged: GraphDataView<'uint32'>;
    /** Neumann only. One if the conservative error bound meets the per-encoding tolerance. */
    massConserved?: GraphDataView<'uint32'>;
  };

export type GPURasterDiffusionOutput = {
  /** Second packed float32 state buffer. Its contents after a run are scratch. */
  alternate: GraphDataView<'float32'>;
  /** Packed [massBefore, massAfter, sourceMass, massBalanceError]. Neumann only. */
  massBalance?: GraphDataView<'float32'>;
  status: GPURasterDiffusionStatus;
};

export type GPURasterDiffusionProps = {
  id?: string;
  /** Axis-aligned square raster in a planar coordinate system. Its spacing sets the safety floor. */
  grid: GPURasterMetadata;
  /** Ground distances are uniform in the coordinate units of grid.affine. */
  cellSizeMode?: 'uniform';
  /** Imported current field, updated in place. Use identity calibration and NaN for no-data. */
  state: GPURasterBufferBand<'float32'>;
  /** Optional nonnegative diffusivity, in squared grid units per unit time. */
  diffusivity?: GPURasterBand;
  /** Optional signed source/sink, in field units per unit time. */
  source?: GPURasterBand;
  /** Maximum timeStep accepted on the GPU. Used in the explicit stability check. */
  maximumTimeStep: number;
  /** Maximum accepted scalar or calibrated raster diffusivity. Used in the explicit stability check. */
  maximumDiffusivity: number;
  /** Float32 values from getGPURasterDiffusionParameterValues, hosted in a GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  /** Defaults to explicit FTCS. */
  method?: GPURasterDiffusionMethod;
  /** Defaults to zero-flux Neumann. Dirichlet pins valid outermost cells. */
  boundary?: GPURasterDiffusionBoundary;
  /** Time steps declared per execution. */
  stepCount: number;
  /** Jacobi updates per time step, default 64. Zero checks the initial guess without updating it. */
  maximumIterations?: number;
  output: GPURasterDiffusionOutput;
};

/**
 * Diffuses a persistent field with symmetric harmonic face conductance and four-neighbor flux.
 *
 * Per-frame: state, validity, optional diffusivity and source band contents, and packed parameters.
 * Compile-time: grid, cellSizeMode, maximumTimeStep, maximumDiffusivity, method, boundary, stepCount,
 * maximumIterations, band metadata and view bindings. Every encoding starts from state and returns
 * the last completed time step there, independent of the parity of the swaps. Graph and buffer
 * ownership, submission and readback stay with the caller.
 *
 * State validity zero or NaN excludes a cell and closes its faces. Active cells require valid
 * diffusivity, and active unpinned cells require valid source rates. Invalid controls or input
 * prevent evolution. If arithmetic fails during evolution, the last completed state is kept.
 * An open face whose positive weight rounds to zero after implicit diagonal scaling counts
 * as an arithmetic failure for that cell.
 * An exhausted implicit solve commits its latest iterate and later time steps continue from it.
 */
export class GPURasterDiffusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterDiffusionProps;
  private readonly minimumCellSize: number;

  constructor(props: GPURasterDiffusionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'state',
      'diffusivity',
      'source',
      'maximumTimeStep',
      'maximumDiffusivity',
      'parameters',
      'method',
      'boundary',
      'stepCount',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'raster-diffusion';
    this.id = id;
    const method = captured.method ?? 'explicit';
    const boundary = captured.boundary ?? 'neumann';
    const maximumIterations = captured.maximumIterations ?? (method === 'explicit' ? 0 : 64);
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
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
      Array.isArray(gridFields.affine),
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'grid cell count', cellCount, 1, GPU_RASTER_DIFFUSION_MAXIMUM_CELL_COUNT);
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      "cellSizeMode must be 'uniform' (planar ground distances)"
    );
    const cellSize = getDiffusionCellSize(id, grid.affine);
    validateRequirement(
      id,
      method === 'explicit' || method === 'implicit-jacobi',
      "method must be 'explicit' or 'implicit-jacobi'"
    );
    validateRequirement(
      id,
      boundary === 'neumann' || boundary === 'dirichlet',
      "boundary must be 'neumann' or 'dirichlet'"
    );
    validateCapacity(
      id,
      'stepCount',
      captured.stepCount,
      1,
      GPU_RASTER_DIFFUSION_MAXIMUM_STEP_COUNT
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      method === 'explicit' ? 0 : GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS
    );
    this.minimumCellSize = validateDiffusionEnvelope(
      id,
      captured.maximumTimeStep,
      captured.maximumDiffusivity,
      cellSize,
      method
    );
    validateRequirement(id, captured.state != null, 'state must supply a float32 buffer band');
    const stateFields = captureConstructionFields(captured.state, [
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
      stateFields.storage?.kind === 'buffer',
      'state.storage must use float32 buffer storage'
    );
    const stateBand = snapshotRasterBand(stateFields);
    validateRequirement(
      id,
      stateBand.format === 'float32',
      'state must use float32 buffer storage'
    );
    const stateStorage = stateBand.storage;
    validateRequirement(
      id,
      stateStorage.kind === 'buffer',
      'state must use float32 buffer storage'
    );
    const state: GPURasterBufferBand<'float32'> = {...stateBand, storage: stateStorage};
    validateRequirement(
      id,
      stateStorage.values != null,
      'state.storage.values must supply a packed float32 view'
    );
    validateRequirement(
      id,
      (state.scale ?? 1) === 1 &&
        (state.offset ?? 0) === 0 &&
        (state.noDataValue === undefined || Number.isNaN(state.noDataValue)),
      'state must use identity calibration and NaN for no-data'
    );
    const diffusivity = snapshotOptionalDiffusionBand(id, 'diffusivity', captured.diffusivity);
    const source = snapshotOptionalDiffusionBand(id, 'source', captured.source);
    validateRequirement(id, captured.output != null, 'output must supply alternate and status');
    const capturedOutput = captureConstructionFields(captured.output, [
      'alternate',
      'massBalance',
      'status'
    ]);
    validateRequirement(id, capturedOutput.status != null, 'output.status must supply converged');
    const status = capturedOutput.status;
    validateStatusFields(
      id,
      status,
      STATUS_KEYS,
      () => `output.status accepts only ${STATUS_KEYS.join(', ')}`
    );
    const output = {
      ...capturedOutput,
      status: captureConstructionFields(status, STATUS_KEYS)
    };
    const {parameters} = captured;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_RASTER_DIFFUSION_PARAMETER_LENGTH);
    for (const [name, band] of [
      ['state', state],
      ['diffusivity', diffusivity],
      ['source', source]
    ] as const) {
      if (band) validateDiffusionBand(id, name, band, grid, cellCount);
    }
    validateRequirement(
      id,
      !state.storage.values.buffer.transient,
      'state.storage.values must use an imported nontransient buffer for replay'
    );
    validateSinglePackedView(output.alternate, ['float32'], `${id} output.alternate`, id);
    validateViewLength(id, 'output.alternate', output.alternate, cellCount);
    validateRequirement(
      id,
      output.status.converged != null,
      'output.status.converged must supply one packed uint32 row'
    );
    for (const name of STATUS_KEYS) {
      const view = output.status[name];
      if (!view) continue;
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    const hasMass = Boolean(output.massBalance || output.status.massConserved);
    validateRequirement(
      id,
      !hasMass || boundary === 'neumann',
      "output.massBalance and output.status.massConserved require boundary 'neumann'"
    );
    if (output.massBalance) {
      validateSinglePackedView(output.massBalance, ['float32'], `${id} output.massBalance`, id);
      validateViewLength(id, 'output.massBalance', output.massBalance, 4);
    }

    // Writable buffers are distinct even for disjoint views, since their roles change by pass.
    const usedBuffers = new Map<object, string>();
    const inputs = [
      parameters,
      state.validity,
      ...(diffusivity ? getRasterBandViews(diffusivity) : []),
      ...(source ? getRasterBandViews(source) : [])
    ];
    for (const input of inputs) {
      if (input) usedBuffers.set(getGraphViewBufferIdentity(input), 'an input');
    }
    const writable = {
      'state.storage.values': state.storage.values,
      'output.alternate': output.alternate,
      'output.massBalance': output.massBalance,
      ...Object.fromEntries(STATUS_KEYS.map(name => [`output.status.${name}`, output.status[name]]))
    };
    for (const [name, view] of Object.entries(writable)) {
      if (!view) continue;
      const buffer = getGraphViewBufferIdentity(view);
      const previous = usedBuffers.get(buffer);
      validateRequirement(id, !previous, `${name} must use a distinct buffer from ${previous}`);
      usedBuffers.set(buffer, name);
    }

    this.estimatedCommandNodeCount =
      7 +
      Number(Boolean(diffusivity)) +
      Number(Boolean(source)) +
      captured.stepCount * (method === 'explicit' ? 2 : 4 + 2 * (maximumIterations + 1)) +
      (hasMass ? DIFFUSION_MASS_NODE_COUNT : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {
      ...captured,
      grid,
      state,
      diffusivity,
      source,
      method,
      boundary,
      maximumIterations,
      output
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {grid, state, diffusivity, source, output} = props;
    const views = [
      ...getRasterBandViews(state),
      ...(diffusivity ? getRasterBandViews(diffusivity) : []),
      ...(source ? getRasterBandViews(source) : []),
      props.parameters,
      output.alternate,
      output.massBalance,
      ...Object.values(output.status)
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    if (diffusivity) validateRasterBandBelongsToGraph(id, graph, diffusivity, []);
    if (source) validateRasterBandBelongsToGraph(id, graph, source, []);
    const updateBindings =
      props.method === 'implicit-jacobi'
        ? DIFFUSION_IMPLICIT_UPDATE_BINDINGS
        : DIFFUSION_EXPLICIT_UPDATE_BINDINGS;
    const domainBindings =
      DIFFUSION_DOMAIN_BASE_BINDINGS +
      Number(Boolean(state.validity)) +
      Number(Boolean(diffusivity)) +
      Number(Boolean(source));
    // All other passes, including the status and mass passes, use at most seven bindings.
    const requiredBindings = Math.max(updateBindings, domainBindings);
    const bindingLimit = graph.device.limits.maxStorageBuffersPerShaderStage;
    validateRequirement(
      id,
      requiredBindings <= bindingLimit,
      `method '${props.method}' requires ${requiredBindings} storage bindings per shader stage ` +
        `(device limit ${bindingLimit})`
    );
    validateRasterStorageBindings(graph, id, views, {
      'four packed face weights per cell': grid.width * grid.height * 16
    });
    if (diffusivity || source) {
      const {limits} = graph.device;
      const size = DIFFUSION_BAND_WORKGROUP_SIZE;
      const maximumDimension = size * limits.maxComputeWorkgroupsPerDimension;
      validateRequirement(
        id,
        Math.max(grid.width, grid.height) <= maximumDimension,
        `optional band conversion grid width and height must each be <= ${maximumDimension} for the device dispatch limit`
      );
      validateRequirement(
        id,
        limits.maxComputeWorkgroupSizeX >= size &&
          limits.maxComputeWorkgroupSizeY >= size &&
          limits.maxComputeInvocationsPerWorkgroup >= size * size,
        `optional band conversion requires device workgroups of at least ${size} by ${size} and ${size * size} invocations`
      );
    }
    return getRasterDiffusionNodes(graph, id, props, this.minimumCellSize);
  }
}

function snapshotOptionalDiffusionBand(
  id: string,
  name: 'diffusivity' | 'source',
  band: GPURasterBand | undefined
): GPURasterBand | undefined {
  if (band === undefined) return undefined;
  validateRequirement(
    id,
    band != null && typeof band === 'object',
    `${name} must supply a raster band`
  );
  // Guard the same storage read that the shared snapshot uses, including getter-backed bands.
  return snapshotRasterBand(
    new Proxy(band, {
      get(target, field) {
        const value: unknown = Reflect.get(target, field);
        if (field === 'storage') {
          validateRequirement(
            id,
            value !== null && typeof value === 'object',
            `${name}.storage must be a buffer or texture`
          );
        }
        return value;
      }
    })
  );
}

function validateDiffusionBand(
  id: string,
  name: string,
  band: GPURasterBand,
  grid: GPURasterMetadata,
  cellCount: number
): void {
  const label = `${id} ${name}`;
  const {storage} = band;
  validateRequirement(
    id,
    storage.kind === 'buffer' || storage.kind === 'texture',
    `${name}.storage must be a buffer or texture`
  );
  if (storage.kind === 'buffer') {
    validateSinglePackedView(storage.values, [band.format], `${label}.storage.values`, id);
  } else {
    const {view} = storage;
    // Graph texture views from the import and require entries have different constructors.
    validateRequirement(
      id,
      view != null &&
        typeof view === 'object' &&
        typeof view.width === 'number' &&
        typeof view.height === 'number' &&
        typeof view.format === 'string' &&
        typeof view.dimension === 'string' &&
        typeof view.aspect === 'string' &&
        typeof view.baseMipLevel === 'number' &&
        typeof view.mipLevelCount === 'number' &&
        typeof view.baseArrayLayer === 'number' &&
        typeof view.arrayLayerCount === 'number' &&
        view.texture != null &&
        typeof view.texture === 'object' &&
        typeof view.texture.id === 'string' &&
        typeof view.texture.usage === 'number' &&
        view.texture.graph != null &&
        typeof view.texture.graph === 'object',
      `${name}.storage.view must be a graph texture view`
    );
  }
  validateRasterBand(band, grid, label);
  if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
  if (band.validity) {
    validateSinglePackedView(band.validity, ['uint32'], `${label}.validity`, id);
    validateViewLength(id, `${name}.validity`, band.validity, cellCount);
  }
  if (band.storage.kind === 'buffer') {
    validateViewLength(id, `${name}.storage.values`, band.storage.values, cellCount);
    // Use the published raster contract for native nodata and metadata checks.
    new GPURaster({id: label, metadata: grid, bands: [band]});
  } else {
    validateRasterTextureBand(label, band, grid);
  }
}
