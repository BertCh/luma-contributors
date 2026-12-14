// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUScenarioEnsemble,
  type GPUScenarioEnsembleFold,
  type GPUScenarioEnsembleLayout,
  type GPUScenarioEnsembleModelContext,
  type GPUScenarioEnsembleProps,
  type GPUScenarioEnsembleSummary
} from '../../../analysis-core/scenario-ensemble/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {snapshotRasterGrid} from '../../raster-grid/raster-construction-snapshot';
import {GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH} from '../fire-spread-parameters';
import {
  GPURasterFireSpread,
  resolveFireSpreadPlan,
  type GPURasterFireSpreadProps
} from '../gpu-raster-fire-spread';

const OPERATION = 'raster-fire-spread-ensemble';
const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'candidateOverflow'
] as const;
const SHARED_FIELDS = [
  'headRate',
  'headRateValidity',
  'barrierMask',
  'lengthToBreadth',
  'headDirectionRadians',
  'arrivalDeadline'
] as const;

/** Mutable buffers use disjoint storage for each world. Every buffer is a packed prefix at byte zero. */
export type GPURasterFireSpreadWorld = {
  /** Float32 words from getGPURasterFireSpreadParameterValues in storage exclusive to this world. */
  readonly parameters: Buffer;
  /** Packed uint32, nonzero starts a fire in a passable cell. */
  readonly ignitionMask: Buffer;
  readonly output: {
    /** Float32 seconds, including infinity for unreached cells. */
    readonly arrivalTime: Buffer;
    /** Two adjacent float32 words per cell, in [column, row] order. */
    readonly spreadDirection: Buffer;
    /** Float32 1 for a known arrival by the deadline, 0 otherwise. Use validity when folding. */
    readonly values: Buffer;
    /** Uint32, one per cell. A failed world or invalid deadline clears every cell. */
    readonly validity: Buffer;
    /** One uint32 per field, with the same meanings as GPURasterFireSpread. */
    readonly status: Readonly<Record<(typeof STATUS_FIELDS)[number], Buffer>>;
  };
};

export type GPURasterFireSpreadEnsembleProps = Pick<
  GPURasterFireSpreadProps,
  'grid' | 'cellSizeMode' | 'stencil' | 'maximumIterations' | 'dispatchMode' | 'frontierCapacity'
> & {
  readonly id?: string;
  readonly device: Device;
  /** Required by GPUScenarioEnsemble. A single uint32 word. This deterministic model does not read it. */
  readonly seed: Buffer;
  readonly shared: {
    /** Already calibrated float32 meters per second, one sample per cell. */
    readonly headRate: Buffer;
    /** Uint32 validity per head-rate sample. */
    readonly headRateValidity: Buffer;
    /** Optional uint32 barrier mask per cell. */
    readonly barrierMask?: Buffer;
    /** Optional float32 ellipse shape per cell, replacing the world's scalar default. */
    readonly lengthToBreadth?: Buffer;
    /** Optional float32 head direction per cell, replacing the world's scalar default. */
    readonly headDirectionRadians?: Buffer;
    /** One nonnegative finite float32 time in seconds, shared by all worlds. */
    readonly arrivalDeadline: Buffer;
  };
  readonly worlds: readonly GPURasterFireSpreadWorld[];
  readonly fold: GPUScenarioEnsembleFold;
  readonly summary: GPUScenarioEnsembleSummary;
};

/**
 * Rebinds one compiled fire model to independent caller buffers, then folds its binary arrival
 * events with GPUScenarioEnsemble. A complete world contributes at every cell, including zero
 * where there is no arrival by the deadline. With moment origin zero and unit one, read
 * summary.mean for the fraction of converged worlds with an arrival by that deadline and
 * summary.validCount for its denominator. A strict 0.5 threshold counts the same events and
 * divides by all accepted worlds in summary.exceedanceProbability.
 *
 * One world per batch. Shared head rate, validity, barriers and optional ellipse maps are
 * read-only. Every encoding initializes the world from its own ignition and parameter buffers.
 * Graph scratch, including frontier stamps and live counts, is reset before reuse between worlds.
 * Compile-time: grid, cellSizeMode, stencil, maximumIterations, dispatchMode, frontierCapacity,
 * buffer identities and layouts, world count and fold layout. Per-frame: buffer contents.
 */
export class GPURasterFireSpreadEnsemble
  extends GPUScenarioEnsemble
  implements GPUCommandNodeProducer
{
  constructor(input: GPURasterFireSpreadEnsembleProps) {
    super(getEnsembleProps(input));
  }
}

function getEnsembleProps(input: GPURasterFireSpreadEnsembleProps): GPUScenarioEnsembleProps {
  const captured = captureConstructionFields(input, [
    'id',
    'device',
    'grid',
    'cellSizeMode',
    'stencil',
    'maximumIterations',
    'dispatchMode',
    'frontierCapacity',
    'seed',
    'shared',
    'worlds',
    'fold',
    'summary'
  ]);
  const {id = OPERATION, device, seed, summary} = captured;
  const options = {
    grid: snapshotRasterGrid(captured.grid),
    cellSizeMode: captured.cellSizeMode,
    stencil: captured.stencil,
    maximumIterations: captured.maximumIterations,
    dispatchMode: captured.dispatchMode === undefined ? 'active-set' : captured.dispatchMode,
    frontierCapacity: captured.frontierCapacity
  };
  const {cellCount, estimatedCommandNodeCount} = resolveFireSpreadPlan(id, options, true);
  validateRequirement(
    id,
    captured.shared !== null && typeof captured.shared === 'object',
    'shared must provide the fire input buffers'
  );
  validateRequirement(
    id,
    Array.isArray(captured.worlds) && captured.worlds.length > 0,
    'worlds must be an array with at least one scenario'
  );
  const shared = captureConstructionFields(captured.shared, SHARED_FIELDS);
  const fold =
    captured.fold &&
    captureConstructionFields(captured.fold, [
      'binCount',
      'thresholdCount',
      'parameters',
      'percentileParameters',
      'state'
    ]);
  const parameterOwners = new Map<object, string>();
  const sharedBuffers = [
    ['seed', seed],
    ...SHARED_FIELDS.map(field => [`shared.${field}`, shared[field]] as const),
    ['fold.parameters', fold?.parameters],
    ['fold.percentileParameters', fold?.percentileParameters]
  ] as const;
  for (const [path, buffer] of sharedBuffers) {
    if (buffer instanceof Buffer) parameterOwners.set(getPhysicalBufferIdentity(buffer), path);
  }
  const worlds = [...captured.worlds].map((world: GPURasterFireSpreadWorld, worldIndex) => {
    const path = `worlds[${worldIndex}]`;
    validateRequirement(
      id,
      world !== null && typeof world === 'object',
      `${path} must supply parameters, ignitionMask and output`
    );
    const {parameters, ignitionMask, output} = captureConstructionFields(world, [
      'parameters',
      'ignitionMask',
      'output'
    ]);
    validateRequirement(
      id,
      output !== null && typeof output === 'object',
      `${path}.output must supply the world result buffers`
    );
    const ports = captureConstructionFields(output, [
      'arrivalTime',
      'spreadDirection',
      'values',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      ports.status !== null && typeof ports.status === 'object',
      `${path}.output.status must supply all four fire status buffers`
    );
    if (parameters instanceof Buffer) {
      const identity = getPhysicalBufferIdentity(parameters);
      const previous = parameterOwners.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${path}.parameters must not alias ${previous}`
      );
      parameterOwners.set(identity, `${path}.parameters`);
    }
    return {
      parameters,
      ignitionMask,
      ...ports,
      status: captureWritableStatusFields(id, ports.status, STATUS_FIELDS, `${path}.output.status`)
    };
  });
  const floatCells = {format: 'float32', length: cellCount} as const;
  const uintCells = {format: 'uint32', length: cellCount} as const;
  const uintScalar = {format: 'uint32', length: 1} as const;
  return {
    id,
    device,
    seed,
    cellCount,
    scenarioCount: worlds.length,
    scenariosPerBatch: 1,
    parameterCount: GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
    maximumModelCommandNodes: estimatedCommandNodeCount + 1,
    shared: {
      headRate: {...floatCells, buffer: shared.headRate},
      headRateValidity: {...uintCells, buffer: shared.headRateValidity},
      arrivalDeadline: {format: 'float32', length: 1, buffer: shared.arrivalDeadline},
      ...(shared.barrierMask && {barrierMask: {...uintCells, buffer: shared.barrierMask}}),
      ...(shared.lengthToBreadth && {
        lengthToBreadth: {...floatCells, buffer: shared.lengthToBreadth}
      }),
      ...(shared.headDirectionRadians && {
        headDirectionRadians: {...floatCells, buffer: shared.headDirectionRadians}
      })
    },
    stateLayout: {
      ignitionMask: uintCells,
      arrivalTime: floatCells,
      spreadDirection: {format: 'float32', length: 2 * cellCount},
      iterationCount: uintScalar,
      converged: uintScalar,
      iterationLimitReached: uintScalar,
      candidateOverflow: uintScalar
    },
    batches: worlds.map(world => ({
      parameters: world.parameters,
      state: {
        ignitionMask: world.ignitionMask,
        arrivalTime: world.arrivalTime,
        spreadDirection: world.spreadDirection,
        ...world.status
      }
    })),
    addModelNodes: context => getModelNodes(context, id, options),
    fold,
    output: {
      values: worlds.map(world => world.values),
      validity: worlds.map(world => world.validity),
      summary
    }
  };
}

function getPhysicalBufferIdentity(buffer: Buffer): object {
  const {handle} = buffer;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}

function getModelNodes(
  {graph, cellCount, parameters, shared, state, output}: GPUScenarioEnsembleModelContext,
  id: string,
  options: Pick<
    GPURasterFireSpreadProps,
    'grid' | 'cellSizeMode' | 'stencil' | 'maximumIterations' | 'dispatchMode' | 'frontierCapacity'
  >
) {
  // These ports come only from the fixed layouts declared above. The scenario graph rebinds
  // each handle to the corresponding caller buffer for the current world.
  const formatView = <Format extends GPUScenarioEnsembleLayout['format']>(
    view: GraphDataView<GPUScenarioEnsembleLayout['format']>,
    format: Format
  ) => graph.createDataView(view.buffer, {format, length: view.length});
  const arrivalTime = formatView(state['arrivalTime'], 'float32');
  const converged = formatView(state['converged'], 'uint32');
  const validity = output.validity;
  validateRequirement(
    id,
    validity !== undefined,
    'model output.validity must supply the fold validity view'
  );
  const fire = new GPURasterFireSpread({
    ...options,
    id: `${id}-fire`,
    headRate: {
      id: `${id}-head-rate`,
      format: 'float32',
      storage: {kind: 'buffer', values: formatView(shared['headRate'], 'float32')},
      validity: formatView(shared['headRateValidity'], 'uint32')
    },
    parameters,
    ignitionMask: formatView(state['ignitionMask'], 'uint32'),
    barrierMask: shared['barrierMask'] && formatView(shared['barrierMask'], 'uint32'),
    lengthToBreadth: shared['lengthToBreadth'] && formatView(shared['lengthToBreadth'], 'float32'),
    headDirectionRadians:
      shared['headDirectionRadians'] && formatView(shared['headDirectionRadians'], 'float32'),
    output: {
      arrivalTime,
      spreadDirection: graph.createDataView(state['spreadDirection'].buffer, {
        format: 'float32x2',
        length: cellCount
      }),
      status: {
        iterationCount: formatView(state['iterationCount'], 'uint32'),
        converged,
        iterationLimitReached: formatView(state['iterationLimitReached'], 'uint32'),
        candidateOverflow: formatView(state['candidateOverflow'], 'uint32')
      }
    }
  });
  return [
    ...fire.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-arrival-by-deadline`,
      operation: OPERATION,
      variant: 'arrival-by-deadline',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('arrivalTime', arrivalTime),
        getWGSLKernelBinding('arrivalDeadline', formatView(shared['arrivalDeadline'], 'float32')),
        getWGSLKernelBinding('converged', converged),
        getWGSLKernelBinding('values', output.values, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  let deadline = arrivalDeadline[arrivalDeadlineOffset];
  let arrival = arrivalTime[arrivalTimeOffset + index];
  let usable = converged[convergedOffset] != 0u && isFiniteValue(deadline) && deadline >= 0.0;
  validity[validityOffset + index] = select(0u, 1u, usable);
  values[valuesOffset + index] = select(0.0, 1.0, usable && isFiniteValue(arrival) && arrival <= deadline);`
    })
  ];
}
