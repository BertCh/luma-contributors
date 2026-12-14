// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph
} from '../../../raster-analysis/raster-band-utils';
import {validateReactionDiffusionGridUnits} from '../../../raster-analysis/reaction-diffusion/reaction-diffusion-grid';
import {validateTerrainBindings} from '../../terrain-processing/terrain-binding-preflight';
import {
  GPUTerrainSurfaceRunoff,
  type GPUTerrainSurfaceRunoffProps
} from '../gpu-terrain-surface-runoff';
import {RUNOFF_LEDGER_WORD_COUNT} from '../terrain-surface-runoff-kernels';
import {getSurfaceRunoffReductionShapes} from '../terrain-surface-runoff-nodes';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '../terrain-surface-runoff-parameters';
import {
  getPrepareRunoffScenarioWGSL,
  getPublishRunoffScenarioWGSL,
  PREPARE_RUNOFF_SCENARIO_DECLARATIONS_WGSL,
  PUBLISH_RUNOFF_SCENARIO_DECLARATIONS_WGSL,
  RESET_RUNOFF_SCENARIO_WGSL
} from './terrain-runoff-scenario-kernels';
import {
  MAXIMUM_RUNOFF_OBSERVATION_COUNT,
  MAXIMUM_RUNOFF_SCENARIO_CELL_COUNT,
  RUNOFF_FORCING_WORD_COUNT,
  RUNOFF_SCENARIO_OPERATION
} from './terrain-runoff-scenario-parameters';

export type GPUTerrainRunoffObservation = Pick<
  GPUTerrainSurfaceRunoffProps,
  'stepCount' | 'state' | 'output'
>;

export type GPUTerrainRunoffScenarioLevel = Pick<
  GPUTerrainSurfaceRunoffProps,
  'grid' | 'elevation' | 'boundary'
> & {
  /** Seconds per fixed step. The rounded f32 value determines every observation time. */
  readonly timeStep: number;
  /** Base runoff parameter values packed using this grid. The adapter supplies rainfall and time step. */
  readonly parameterTemplate: GraphDataView<'float32'>;
  /** Writable, caller-owned runoff parameter workspace, reused across paths and observations. */
  readonly parameters: GraphDataView<'float32'>;
  /**
   * Strictly increasing absolute step counts from time zero. Each observation runs from dry
   * with its own caller-owned state, velocity, validity and cumulative ledger.
   */
  readonly observations: readonly GPUTerrainRunoffObservation[];
};

export function validateRunoffScenarioView(
  id: string,
  name: string,
  view: GraphDataView,
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, ['float32'], {id, contributor: RUNOFF_SCENARIO_OPERATION}, name);
  validateRequirement(
    id,
    Boolean(view.buffer.usage & Buffer.STORAGE),
    `${name} must use Buffer.STORAGE`
  );
}

export function captureRunoffScenarioLevel(id: string, props: GPUTerrainRunoffScenarioLevel) {
  validateRequirement(id, props != null, 'level must supply a runoff scenario workspace');
  const level = captureConstructionFields(props, [
    'grid',
    'elevation',
    'boundary',
    'timeStep',
    'parameterTemplate',
    'parameters',
    'observations'
  ]);
  validateRequirement(id, level.grid != null, 'grid must supply metric raster metadata');
  validateRequirement(id, level.elevation != null, 'elevation must supply a raster band');
  const grid = snapshotRasterGrid(level.grid);
  const elevation = snapshotRasterBand(level.elevation);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area',
    'grid.pixelInterpretation must be area'
  );
  validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters'
  });
  validateFiniteNumber(id, 'timeStep', level.timeStep, 2 ** -149);
  validateCapacity(
    id,
    'grid cell count',
    grid.width * grid.height,
    1,
    MAXIMUM_RUNOFF_SCENARIO_CELL_COUNT
  );
  validateRequirement(id, Array.isArray(level.observations), 'observations must be an array');
  const observationCount = level.observations.length;
  validateCapacity(
    id,
    'observations.length',
    observationCount,
    1,
    MAXIMUM_RUNOFF_OBSERVATION_COUNT
  );
  validateRunoffScenarioView(
    id,
    'parameterTemplate',
    level.parameterTemplate,
    GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
  );
  validateRunoffScenarioView(
    id,
    'parameters',
    level.parameters,
    GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
  );
  const timeStep = Math.fround(level.timeStep);
  let previousStepCount = 0;
  const observations = Array.from(
    {length: observationCount},
    (_, observationIndex): GPUTerrainRunoffObservation => {
      const path = `observations[${observationIndex}]`;
      const observation: GPUTerrainRunoffObservation = level.observations[observationIndex];
      validateRequirement(
        id,
        observation != null,
        `${path} must supply stepCount, state and output`
      );
      const {stepCount, state, output} = captureConstructionFields(observation, [
        'stepCount',
        'state',
        'output'
      ]);
      validateCapacity(
        id,
        `${path}.stepCount`,
        stepCount,
        previousStepCount + 1,
        GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT
      );
      validateFiniteNumber(id, `${path} observation time`, stepCount * timeStep, 2 ** -149);
      previousStepCount = stepCount;
      validateRequirement(
        id,
        state != null,
        `${path}.state must supply the native runoff state views`
      );
      validateRequirement(
        id,
        output != null,
        `${path}.output must supply the native runoff output views`
      );
      const outputFields = captureConstructionFields(output, [
        'velocityMagnitude',
        'validity',
        'status'
      ]);
      validateRequirement(
        id,
        outputFields.status != null,
        `${path}.output.status must supply the native status views`
      );
      const status = captureWritableStatusFields(
        id,
        outputFields.status,
        [
          'complete',
          'validity',
          'approximation',
          'iterationCount',
          'cflExceeded',
          'simulatedTime',
          'lastTimeStep',
          'massBalance'
        ],
        `${path}.output.status`
      );
      validateRequirement(
        id,
        status.massBalance != null,
        `${path}.output.status.massBalance must supply the native volume views`
      );
      const massBalance = captureWritableStatusFields(
        id,
        status.massBalance,
        ['initialStorage', 'rainIn', 'infiltrationLoss', 'outflow', 'stored', 'residual'],
        `${path}.output.status.massBalance`
      );
      return {
        stepCount,
        state: captureConstructionFields(state, [
          'depth',
          'depthRemainder',
          'maximumDepth',
          'faceDischarge'
        ]),
        output: {...outputFields, status: {...status, massBalance}}
      };
    }
  );
  const forward = {
    grid,
    elevation,
    parameters: level.parameters,
    cellSizeMode: 'uniform',
    boundary: level.boundary ?? 'closed',
    timeStepping: 'fixed'
  } as const;
  const estimatedForwardNodes = observations.reduce(
    (count, observation, index) =>
      count +
      new GPUTerrainSurfaceRunoff({
        ...forward,
        ...observation,
        id: `${id} observations[${index}]`
      }).estimatedCommandNodeCount,
    0
  );
  const {parameterTemplate} = level;
  const inputs = {
    parameterTemplate,
    'elevation.storage.values':
      elevation.storage.kind === 'buffer' ? elevation.storage.values : undefined,
    'elevation.validity': elevation.validity
  };
  const outputs: Record<string, GraphDataView> = {parameters: level.parameters};
  for (const [index, {state, output}] of observations.entries()) {
    const {status, ...bands} = output;
    const {massBalance, ...statusWords} = status;
    for (const [name, view] of Object.entries({
      ...state,
      ...bands,
      ...Object.fromEntries(
        Object.entries(statusWords).map(([word, view]) => [`status.${word}`, view])
      ),
      ...massBalance
    })) {
      outputs[`observations[${index}].${name}`] = view;
    }
  }
  const spacing = getGPUTerrainSurfaceRunoffParameterValues({}, grid);
  return {
    forward,
    observations,
    parameterTemplate,
    timeStep,
    inputs,
    outputs,
    columnSpacing: spacing[0],
    rowSpacing: spacing[1],
    cellCount: grid.width * grid.height,
    faceCount: getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height),
    estimatedCommandNodeCount: estimatedForwardNodes + 1 + 2 * observations.length
  };
}

export type RunoffScenarioLevel = ReturnType<typeof captureRunoffScenarioLevel>;

export function validateRunoffScenarioPorts(
  id: string,
  inputs: Readonly<Record<string, GraphDataView | undefined>>,
  outputs: Readonly<Record<string, GraphDataView>>,
  rangeCheckedOutputs: Readonly<Record<string, GraphDataView>> = {}
): void {
  const allOutputs = {...outputs, ...rangeCheckedOutputs};
  validateGraphOutputsDisjointFromInputs(id, allOutputs, inputs);
  validateGraphOutputsDisjointFromInputs(id, outputs, rangeCheckedOutputs);
  const writable = new Map<unknown, string>();
  for (const [name, view] of Object.entries(outputs)) {
    const identity = getGraphViewBufferIdentity(view);
    const previous = writable.get(identity);
    validateRequirement(
      id,
      previous === undefined,
      `${name} must use a distinct buffer; conflicts with ${previous}`
    );
    writable.set(identity, name);
  }
  validateWritableImportHandles(id, allOutputs, inputs);
}

export function preflightRunoffScenario<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  ports: Readonly<Record<string, GraphDataView | undefined>>,
  levels: Readonly<Record<string, RunoffScenarioLevel>>
): void {
  validateGraphViewsBelongToGraph(id, graph, Object.values(ports));
  validateGraphChunkBindingRanges(graph, id, ports);
  validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
  for (const [name, {forward, cellCount, faceCount}] of Object.entries(levels)) {
    const levelId = `${id} ${name}`;
    const {elevation, grid} = forward;
    const {limits} = graph.device;
    validateRasterBandBelongsToGraph(`${levelId}.elevation`, graph, elevation, []);
    const reductionShapes = getSurfaceRunoffReductionShapes(cellCount);
    const [, reductionWidth] = reductionShapes[0];
    validateTerrainBindings(
      graph,
      levelId,
      {},
      {
        'runoff cell scratch':
          Float32Array.BYTES_PER_ELEMENT * RUNOFF_LEDGER_WORD_COUNT * cellCount,
        'runoff face scratch': Float32Array.BYTES_PER_ELEMENT * faceCount,
        'runoff dispatch arguments':
          Uint32Array.BYTES_PER_ELEMENT * 3 * (2 + reductionShapes.length)
      }
    );
    // The solver uses this same width for its GPUReduction levels.
    validateCapacity(
      levelId,
      'runoff reduction workgroup size',
      reductionWidth!,
      1,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    validateCapacity(
      levelId,
      'runoff storage bindings',
      8,
      1,
      limits.maxStorageBuffersPerShaderStage
    );
    // The native portable reduction declares two float32 arrays and one uint32 array.
    // This also covers the neighborhood converter and the estimator's smaller moment tree.
    validateCapacity(
      levelId,
      'runoff workgroup storage bytes',
      3 * Float32Array.BYTES_PER_ELEMENT * reductionWidth!,
      1,
      limits.maxComputeWorkgroupStorageSize
    );
    preflightWGSLKernelNode(graph, {
      id: `${levelId} faces`,
      operation: RUNOFF_SCENARIO_OPERATION,
      bindings: [],
      invocationCount: faceCount
    });
    // Match the native radius-zero conversion dispatch. Integer buffer DEMs skip this pass.
    const tileSize = 8;
    if (elevation.format === 'float32' || elevation.storage.kind === 'texture') {
      validateCapacity(
        levelId,
        'elevation conversion workgroup height',
        tileSize,
        1,
        limits.maxComputeWorkgroupSizeY
      );
      validateCapacity(
        levelId,
        'elevation conversion workgroups per axis',
        Math.ceil(Math.max(grid.width, grid.height) / tileSize),
        1,
        limits.maxComputeWorkgroupsPerDimension
      );
    }
    if (elevation.storage.kind === 'texture') {
      validateCapacity(
        levelId,
        'elevation sampled textures',
        1,
        1,
        limits.maxSampledTexturesPerShaderStage
      );
      const {width, height} = elevation.storage.view.texture;
      validateCapacity(
        levelId,
        'elevation texture dimension',
        Math.max(width, height),
        1,
        limits.maxTextureDimension2D
      );
    }
  }
}

type RunoffScenarioPath = {
  readonly forcing: GraphDataView<'float32'>;
  readonly seedWords: GraphDataView<'uint32'>;
  /** With a table, row is the offset within the lane; the seed record also holds scenarioOffset. */
  readonly tableStride?: number;
  readonly scenarioLane: number;
  readonly sampleIndex: number;
  readonly result: GraphDataView<'float32'>;
  readonly outputRow: number;
  readonly objective?: {
    readonly observedVolume: GraphDataView<'float32'>;
    readonly multipliers: GraphDataView<'float32'>;
    readonly multiplierRow: number;
    readonly forcingSeed: number;
  };
};

export function declareRunoffScenarioPath<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  level: RunoffScenarioLevel,
  path: RunoffScenarioPath
): GPUCommandNode<Parameters>[] {
  const {forward, observations, parameterTemplate, timeStep, cellCount, faceCount} = level;
  const {forcing, seedWords, tableStride, scenarioLane, sampleIndex, result, outputRow, objective} =
    path;
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: RUNOFF_SCENARIO_OPERATION,
      invocationCount: GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
      bindings: [
        read('forcing', forcing),
        ...(objective ? [] : [read('seedWords', seedWords)]),
        read('templateWords', parameterTemplate),
        ...(objective ? [read('multipliers', objective.multipliers)] : []),
        write('settings', forward.parameters)
      ],
      constants: {
        TIME_STEP: timeStep,
        COLUMN_SPACING: level.columnSpacing,
        ROW_SPACING: level.rowSpacing,
        SCENARIO_LANE: scenarioLane,
        SAMPLE_INDEX: sampleIndex,
        ...(objective ? {FORCING_SEED: objective.forcingSeed} : {})
      },
      declarations: PREPARE_RUNOFF_SCENARIO_DECLARATIONS_WGSL,
      body: getPrepareRunoffScenarioWGSL(tableStride !== undefined, objective?.multiplierRow)
    })
  ];
  for (const [observationIndex, observation] of observations.entries()) {
    const prefix = `${id}-observation-${observationIndex}`;
    const {state, output} = observation;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-reset`,
        operation: RUNOFF_SCENARIO_OPERATION,
        invocationCount: faceCount,
        bindings: [
          write('depth', state.depth),
          write('remainder', state.depthRemainder),
          write('maximumDepth', state.maximumDepth),
          write('discharge', state.faceDischarge)
        ],
        declarations: 'override CELL_COUNT: u32;',
        constants: {CELL_COUNT: cellCount},
        body: RESET_RUNOFF_SCENARIO_WGSL
      })
    );
    nodes.push(
      ...new GPUTerrainSurfaceRunoff({
        ...forward,
        ...observation,
        id: prefix
      }).getCommandNodes(graph)
    );
    if (!objective && observationIndex !== observations.length - 1) continue;
    // Four consecutive scenario IDs have distinct low two bits for any starting offset.
    // This addresses the same row as the model callback using just its published key.
    const outputIndex =
      tableStride === undefined
        ? `${outputRow}u`
        : `((seedWords[seedWordsOffset + 1u] + ${scenarioLane}u) & 3u) * ${2 * tableStride}u + ${outputRow}u`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-response`,
        operation: RUNOFF_SCENARIO_OPERATION,
        invocationCount: 1,
        bindings: [
          read('complete', output.status.complete),
          read('stored', output.status.massBalance.stored),
          ...(objective ? [read('observedVolume', objective.observedVolume)] : []),
          ...(tableStride === undefined ? [] : [read('seedWords', seedWords)]),
          write('result', result)
        ],
        declarations: PUBLISH_RUNOFF_SCENARIO_DECLARATIONS_WGSL,
        body: getPublishRunoffScenarioWGSL(
          outputIndex,
          observationIndex,
          observations.length,
          Boolean(objective)
        )
      })
    );
  }
  return nodes;
}

export function validateRunoffForcing(id: string, forcing: GraphDataView<'float32'>): void {
  validateRunoffScenarioView(id, 'forcing', forcing, RUNOFF_FORCING_WORD_COUNT);
}
