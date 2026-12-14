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
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../../../analysis-core/contracts/status';
import {getScenarioEnsembleModelNode} from '../../../../analysis-core/scenario-ensemble/scenario-ensemble-model';
import type {
  GPUScenarioEnsembleLayout,
  GPUScenarioEnsembleModelContext
} from '../../../../analysis-core/scenario-ensemble/scenario-ensemble-parameters';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../../../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../../../terrain-processing/terrain-binding-preflight';
import {
  GPUTerrainSurfaceRunoff,
  type GPUTerrainSurfaceRunoffProps
} from '../../gpu-terrain-surface-runoff';
import {
  getGPUTerrainSurfaceRunoffParameterValues,
  RUNOFF_PARAMETER_SLOT,
  validateRunoffGrid
} from '../../terrain-surface-runoff-parameters';
import {
  GPUTerrainShallowWaterRunoff,
  type GPUTerrainShallowWaterRunoffProps
} from '../../shock-flow/gpu-terrain-shallow-water-runoff';
import {validateRunoffScenarioPorts} from '../terrain-runoff-scenario-level';
import {
  getRunoffEnsembleFoldNodes,
  prepareRunoffEnsembleParameters
} from './runoff-ensemble-kernels';
import {
  GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT,
  RUNOFF_ENSEMBLE_MASS_FIELDS,
  RUNOFF_ENSEMBLE_OPERATION,
  RUNOFF_ENSEMBLE_SHALLOW_WATER_STATUS_WORDS,
  RUNOFF_ENSEMBLE_STATUS_WORDS,
  RUNOFF_ENSEMBLE_TIME_FIELDS
} from './runoff-ensemble-parameters';

type CommonRunoffOptions = Pick<
  GPUTerrainSurfaceRunoffProps,
  'grid' | 'cellSizeMode' | 'boundary' | 'timeStepping' | 'stepCount'
>;

export type GPUTerrainRunoffEnsembleWorld = Pick<
  GPUTerrainSurfaceRunoffProps,
  'parameters' | 'state' | 'output'
>;

export type GPUTerrainShallowWaterRunoffEnsembleWorld = Pick<
  GPUTerrainShallowWaterRunoffProps,
  'parameters' | 'state' | 'output'
>;

export type GPUTerrainRunoffEnsembleOutput = {
  /** Per cell, count of complete worlds with valid depth at that cell. */
  readonly validCount: GraphDataView<'uint32'>;
  /** Per cell, one iff validCount is nonzero and the threshold is usable. */
  readonly validity: GraphDataView<'uint32'>;
  /** Per cell, strict exceedances divided by validCount, or NaN when validity is zero. */
  readonly exceedanceProbability: GraphDataView<'float32'>;
  readonly status: Required<
    Pick<GPUCompletenessStatusPort, 'complete'> & Pick<GPUInvalidStatusPort, 'invalidCount'>
  >;
};

export type GPUTerrainRunoffEnsembleProps = CommonRunoffOptions & {
  id?: string;
  /** Shared read-only elevation with the native raster units, calibration and NoData rules. */
  elevation: GPURasterBufferBand;
  /** One float32 threshold in meters. Must be finite and nonnegative for the fold to be valid. */
  depthThreshold: GraphDataView<'float32'>;
  output: GPUTerrainRunoffEnsembleOutput;
} & (
    | {
        solver?: 'surface';
        worlds: readonly GPUTerrainRunoffEnsembleWorld[];
        maximumIterations?: never;
        maximumRetries?: never;
      }
    | {
        solver: 'shallow-water';
        worlds: readonly GPUTerrainShallowWaterRunoffEnsembleWorld[];
        maximumIterations?: number;
        maximumRetries?: number;
      }
  );

type RunoffOptions = CommonRunoffOptions &
  Pick<GPUTerrainShallowWaterRunoffProps, 'maximumIterations' | 'maximumRetries'> & {
    elevation: GPURasterBufferBand;
    geometryWords: Uint32Array;
  };

type CapturedWorld =
  | ({solver: 'surface'} & GPUTerrainRunoffEnsembleWorld)
  | ({solver: 'shallow-water'} & GPUTerrainShallowWaterRunoffEnsembleWorld);

const STATE_FIELDS = ['depth', 'depthRemainder', 'maximumDepth', 'faceDischarge'] as const;
const OUTPUT_FIELDS = ['velocityMagnitude', 'validity', 'status'] as const;
const SURFACE_STATUS_FIELDS = [
  ...RUNOFF_ENSEMBLE_STATUS_WORDS,
  ...RUNOFF_ENSEMBLE_TIME_FIELDS,
  'massBalance'
] as const;
const SHALLOW_WATER_STATUS_FIELDS = [
  ...SURFACE_STATUS_FIELDS,
  ...RUNOFF_ENSEMBLE_SHALLOW_WATER_STATUS_WORDS
] as const;
const SUMMARY_STATUS_FIELDS = ['complete', 'invalidCount'] as const;

/**
 * Advances independent native runoff worlds through one compiled forward graph. Each world
 * supplies its own scalar forcing, persistent state, outputs and native mass/time ledger.
 * Replays continue from each world's accepted checkpoint. Only complete worlds contribute
 * to the fold. A cell's event compares the compensated depth pair to the threshold.
 * Every world uses geometry packed from the ensemble grid. Only the forcing and time controls
 * are read from each world's native parameter record.
 * Summary status.complete is one iff the threshold is usable and every world completed.
 * Summary status.invalidCount counts worlds with an incomplete native result.
 *
 * Compile-time: grid metadata, metric, elevation band metadata, solver and its step and retry
 * budgets, world count, and all views and layouts. Per-frame: contents of all views.
 * Use tight, byte-zero views for the rebound elevation and world ports. World ports must
 * use distinct storage, including parameters packed by getGPUTerrainSurfaceRunoffParameterValues.
 * The fold has its own outputs, and leaves every native output word in place.
 * Destroy caller-compiled graphs first. Call destroy() after a failed compilation to retry
 * any pending disposals.
 */
export class GPUTerrainRunoffEnsemble implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly maximumModelCommandNodes: number;
  private readonly cellCount: number;
  private readonly options: RunoffOptions;
  private readonly worlds: readonly CapturedWorld[];
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly worldPorts: Readonly<Record<string, GraphDataView>>;
  private readonly summaryPorts: Readonly<Record<string, GraphDataView>>;
  private readonly depthThreshold: GraphDataView<'float32'>;
  private readonly output: GPUTerrainRunoffEnsembleOutput;
  private readonly pendingReleases = new Map<() => void, unknown>();
  private destroyed = false;

  constructor(props: GPUTerrainRunoffEnsembleProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'elevation',
      'boundary',
      'timeStepping',
      'stepCount',
      'maximumIterations',
      'maximumRetries',
      'solver',
      'worlds',
      'depthThreshold',
      'output'
    ]);
    const {id = RUNOFF_ENSEMBLE_OPERATION, solver = 'surface'} = fields;
    this.id = id;
    validateOption(id, 'solver', solver, ['surface', 'shallow-water']);
    if (solver === 'surface') {
      validateRequirement(
        id,
        fields.maximumIterations === undefined,
        'maximumIterations requires solver shallow-water'
      );
      validateRequirement(
        id,
        fields.maximumRetries === undefined,
        'maximumRetries requires solver shallow-water'
      );
    }
    validateRequirement(id, Array.isArray(fields.worlds), 'worlds must be an array');
    const worldCount = fields.worlds.length;
    validateCapacity(
      id,
      'worlds.length',
      worldCount,
      1,
      GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT
    );
    validateRequirement(id, isPortRecord(fields.grid), 'grid must supply raster metadata');
    const gridFields = captureConstructionFields(fields.grid, [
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
    const cellSizeMode = fields.cellSizeMode ?? 'uniform';
    this.cellCount = validateRunoffGrid(id, grid, cellSizeMode);
    const elevation = captureElevation(id, fields.elevation);
    const gridParameters = getGPUTerrainSurfaceRunoffParameterValues({}, grid, cellSizeMode);
    // The first forcing slot follows the four geometry words in the native record.
    const geometryWords = new Uint32Array(
      gridParameters.buffer,
      gridParameters.byteOffset,
      RUNOFF_PARAMETER_SLOT.rainfallRate
    );
    this.options = {
      grid,
      cellSizeMode,
      elevation,
      geometryWords,
      boundary: fields.boundary,
      timeStepping: fields.timeStepping,
      stepCount: fields.stepCount,
      maximumIterations: fields.maximumIterations,
      maximumRetries: fields.maximumRetries
    };

    validateViewLength(id, 'depthThreshold', fields.depthThreshold, 1);
    validateSinglePackedView(fields.depthThreshold, ['float32'], `${id} depthThreshold`, id);
    this.depthThreshold = fields.depthThreshold;
    this.inputs = {
      depthThreshold: fields.depthThreshold,
      'elevation.storage.values': elevation.storage.values,
      'elevation.validity': elevation.validity
    };

    validateRequirement(id, isPortRecord(fields.output), 'output must supply the exceedance views');
    const output = captureConstructionFields(fields.output, [
      'validCount',
      'validity',
      'exceedanceProbability',
      'status'
    ]);
    validateRequirement(
      id,
      isPortRecord(output.status),
      'output.status must supply complete and invalidCount'
    );
    const status = captureWritableStatusFields(id, output.status, SUMMARY_STATUS_FIELDS);
    this.output = {...output, status};
    this.summaryPorts = {
      'output.validCount': output.validCount,
      'output.validity': output.validity,
      'output.exceedanceProbability': output.exceedanceProbability,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    };
    for (const [name, view] of Object.entries(this.summaryPorts)) {
      validateViewLength(id, name, view, name.startsWith('output.status.') ? 1 : this.cellCount);
      validateSinglePackedView(
        view,
        [name === 'output.exceedanceProbability' ? 'float32' : 'uint32'],
        `${id} ${name}`,
        id
      );
    }

    const worldPorts: Record<string, GraphDataView> = {};
    let maximumModelCommandNodes = 0;
    const worldEntries = Array.from({length: worldCount}, (_, index) => fields.worlds[index]);
    this.worlds = worldEntries.map((world, index) => {
      const path = `worlds[${index}]`;
      const captured = captureWorld(id, path, solver, world);
      const native = createNativeRunoff(`${id} ${path}`, this.options, captured);
      maximumModelCommandNodes = Math.max(
        maximumModelCommandNodes,
        native.estimatedCommandNodeCount
      );
      const {velocityMagnitude, validity} = captured.output;
      worldPorts[`${path}.parameters`] = captured.parameters;
      worldPorts[`${path}.output.velocityMagnitude`] = velocityMagnitude;
      worldPorts[`${path}.output.validity`] = validity;
      for (const [name, view] of Object.entries(getWorldStatePorts(captured))) {
        worldPorts[`${path}.${name}`] = view;
      }
      return captured;
    });
    this.worldPorts = worldPorts;
    validateRunoffScenarioPorts(id, this.inputs, {...worldPorts, ...this.summaryPorts});
    for (const [name, view] of Object.entries({
      ...this.inputs,
      ...worldPorts,
      ...this.summaryPorts
    })) {
      if (view === undefined) continue;
      validateRequirement(
        id,
        Boolean(view.buffer.usage & Buffer.STORAGE),
        `${name} must use Buffer.STORAGE`
      );
      if (name !== 'depthThreshold' && !(name in this.summaryPorts)) {
        validateRequirement(
          id,
          view.byteOffset === 0,
          `${name}.byteOffset must be 0 for graph rebinding`
        );
      }
    }
    this.maximumModelCommandNodes = maximumModelCommandNodes + 1;
    // Bound expanded forward work as well as the reset, per-world fold and publication.
    this.estimatedCommandNodeCount = worldCount * (this.maximumModelCommandNodes + 1) + 3;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, options, worlds, cellCount, depthThreshold, output} = this;
    validateRequirement(id, !this.destroyed, 'ensemble must be live');
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.worldPorts),
      ...Object.values(this.summaryPorts)
    ]);
    validateTerrainBindings(
      graph,
      id,
      {...this.inputs, ...this.worldPorts, ...this.summaryPorts},
      {'exceedance counts': 2 * Uint32Array.BYTES_PER_ELEMENT * cellCount}
    );
    const shared = {
      elevation: options.elevation.storage.values,
      ...(options.elevation.validity && {elevationValidity: options.elevation.validity})
    };
    const forward = getScenarioEnsembleModelNode<Parameters>(
      graph.device,
      id,
      {
        cellCount,
        scenarioCount: worlds.length,
        scenariosPerBatch: 1,
        scenarioOffset: 0,
        maximumModelCommandNodes: this.maximumModelCommandNodes,
        // The deterministic runoff model does not read the rebinder's RNG seed port.
        seed: graph.createDataView(depthThreshold.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset: depthThreshold.byteOffset
        }),
        shared,
        batches: worlds.map(world => ({
          parameters: world.parameters,
          state: Object.fromEntries(
            Object.entries(getWorldStatePorts(world)).map(([name, view]) => [
              name,
              view.format === 'float32x2'
                ? graph.createDataView(view.buffer, {format: 'float32', length: 2 * view.length})
                : (view as GraphDataView<GPUScenarioEnsembleLayout['format']>)
            ])
          ),
          values: world.output.velocityMagnitude,
          validity: world.output.validity
        })),
        addModelNodes: context => getNativeModelNodes(context, id, options, worlds[0].solver)
      },
      cleanup => this.release(cleanup)
    );
    return [
      forward,
      ...getRunoffEnsembleFoldNodes(graph, id, cellCount, depthThreshold, worlds, output)
    ];
  }

  /** Destroy caller-compiled graphs first. Retries pending disposals after a cleanup failure. */
  destroy(): void {
    this.destroyed = true;
    for (const cleanup of [...this.pendingReleases.keys()]) this.release(cleanup);
    if (this.pendingReleases.size > 0) {
      throw new AggregateError(
        [...this.pendingReleases.values()],
        `${this.id} resource cleanup failed`
      );
    }
  }

  private release(cleanup: () => void): void {
    try {
      cleanup();
      this.pendingReleases.delete(cleanup);
    } catch (error) {
      this.pendingReleases.set(cleanup, error);
    }
  }
}

function isPortRecord(value: unknown): value is object {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function captureElevation(id: string, band: GPURasterBufferBand): GPURasterBufferBand {
  validateRequirement(id, isPortRecord(band), 'elevation must supply a buffer raster band');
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
    isPortRecord(storage) && storage.kind === 'buffer',
    'elevation.storage must be a buffer'
  );
  validateOption(id, 'elevation.format', fields.format, ['float32', 'sint32', 'uint32']);
  const values = storage.values;
  validateRequirement(
    id,
    isGraphDataView(values),
    'elevation.storage.values must be a graph data view'
  );
  validateSinglePackedView(values, [fields.format], `${id} elevation.storage.values`, id);
  // The format check restores the relationship between the captured band and view discriminants.
  return {...fields, storage: {kind: 'buffer', values}} as GPURasterBufferBand;
}

function captureWorld(
  id: string,
  path: string,
  solver: CapturedWorld['solver'],
  world: GPUTerrainRunoffEnsembleWorld
): CapturedWorld {
  validateRequirement(id, isPortRecord(world), `${path} must supply parameters, state and output`);
  const {parameters, state, output} = captureConstructionFields(world, [
    'parameters',
    'state',
    'output'
  ]);
  validateRequirement(id, isPortRecord(state), `${path}.state must supply the native state views`);
  validateRequirement(id, isPortRecord(output), `${path}.output must supply the native outputs`);
  const {velocityMagnitude, validity, status} = captureConstructionFields(output, OUTPUT_FIELDS);
  validateRequirement(
    id,
    isPortRecord(status),
    `${path}.output.status must supply the native status views`
  );
  if (solver === 'shallow-water') {
    const shallowState = state as GPUTerrainShallowWaterRunoffEnsembleWorld['state'];
    const shallowStatus = status as GPUTerrainShallowWaterRunoffEnsembleWorld['output']['status'];
    const nativeStatus = captureWritableStatusFields(
      id,
      shallowStatus,
      SHALLOW_WATER_STATUS_FIELDS,
      `${path}.output.status`
    );
    return {
      solver,
      parameters,
      state: captureConstructionFields(shallowState, [...STATE_FIELDS, 'momentum']),
      output: {
        velocityMagnitude,
        validity,
        status: {
          ...nativeStatus,
          massBalance: captureMassBalance(id, path, nativeStatus.massBalance)
        }
      }
    };
  }
  const nativeStatus = captureWritableStatusFields(
    id,
    status,
    SURFACE_STATUS_FIELDS,
    `${path}.output.status`
  );
  return {
    solver,
    parameters,
    state: captureConstructionFields(state, STATE_FIELDS),
    output: {
      velocityMagnitude,
      validity,
      status: {...nativeStatus, massBalance: captureMassBalance(id, path, nativeStatus.massBalance)}
    }
  };
}

function captureMassBalance(
  id: string,
  path: string,
  massBalance: GPUTerrainRunoffEnsembleWorld['output']['status']['massBalance']
) {
  validateRequirement(
    id,
    isPortRecord(massBalance),
    `${path}.output.status.massBalance must supply the native volume views`
  );
  return captureWritableStatusFields(
    id,
    massBalance,
    RUNOFF_ENSEMBLE_MASS_FIELDS,
    `${path}.output.status.massBalance`
  );
}

function createNativeRunoff(id: string, options: RunoffOptions, world: CapturedWorld) {
  return world.solver === 'shallow-water'
    ? new GPUTerrainShallowWaterRunoff({...options, ...world, id})
    : new GPUTerrainSurfaceRunoff({...options, ...world, id});
}

function getWorldStatePorts(
  world: CapturedWorld
): Record<string, GraphDataView<'float32' | 'float32x2' | 'uint32'>> {
  const {massBalance, ...status} = world.output.status;
  return {
    ...Object.fromEntries(
      Object.entries(world.state).map(([name, view]) => [`state.${name}`, view])
    ),
    ...Object.fromEntries(
      Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
    ),
    ...Object.fromEntries(
      Object.entries(massBalance).map(([name, view]) => [`output.status.massBalance.${name}`, view])
    )
  };
}

function getNativeModelNodes(
  context: GPUScenarioEnsembleModelContext,
  id: string,
  options: RunoffOptions,
  solver: CapturedWorld['solver']
) {
  const {graph, cellCount, shared, state: modelState, output} = context;
  const {parameters, prepare} = prepareRunoffEnsembleParameters(
    graph,
    id,
    context.parameters,
    options.geometryWords
  );
  const elevation = {
    ...options.elevation,
    storage: {kind: 'buffer', values: shared['elevation']},
    validity: shared['elevationValidity']
  } as GPURasterBufferBand;
  const getPorts = <Field extends string, Format extends 'float32' | 'uint32'>(
    prefix: string,
    names: readonly Field[],
    format: Format
  ): Record<Field, GraphDataView<Format>> =>
    Object.fromEntries(
      names.map(name => {
        const view = modelState[`${prefix}.${name}`];
        return [name, graph.createDataView(view.buffer, {format, length: view.length})];
      })
    ) as Record<Field, GraphDataView<Format>>;
  const state = getPorts('state', STATE_FIELDS, 'float32');
  const status = {
    ...getPorts('output.status', RUNOFF_ENSEMBLE_STATUS_WORDS, 'uint32'),
    ...getPorts('output.status', RUNOFF_ENSEMBLE_TIME_FIELDS, 'float32'),
    massBalance: getPorts('output.status.massBalance', RUNOFF_ENSEMBLE_MASS_FIELDS, 'float32')
  };
  const {validity} = output;
  validateRequirement(
    id,
    validity !== undefined,
    'model output.validity must supply the native cell validity'
  );
  const nativeOutput = {velocityMagnitude: output.values, validity, status};
  const modelOptions = {...options, elevation};
  const world: CapturedWorld =
    solver === 'shallow-water'
      ? {
          solver,
          parameters,
          state: {
            ...state,
            momentum: graph.createDataView(modelState['state.momentum'].buffer, {
              format: 'float32x2',
              length: cellCount
            })
          },
          output: {
            ...nativeOutput,
            status: {
              ...status,
              ...getPorts('output.status', RUNOFF_ENSEMBLE_SHALLOW_WATER_STATUS_WORDS, 'uint32')
            }
          }
        }
      : {solver, parameters, state, output: nativeOutput};
  return [
    prepare,
    ...createNativeRunoff(`${id}-native`, modelOptions, world).getCommandNodes(graph)
  ];
}
