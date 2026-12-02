// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_RELAXATION_TILE_SIZE} from '../cost-distance/raster-relaxation';
import {
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal,
  validateRasterTextureBand
} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH} from './fire-spread-parameters';
import {getRasterFireSpreadNodes} from './fire-spread-kernels';

/** Cap graph growth to at most 1024 gated Jacobi relaxation rounds per execution. */
export const GPU_RASTER_FIRE_SPREAD_MAXIMUM_ITERATIONS = 1024;

const DEFAULT_MAXIMUM_ITERATIONS = 128;
/** Each cell uses four scalar words in the precomputed physics binding, addressed by uint32. */
const MAXIMUM_CELL_COUNT = 0x40000000;
/** Covers band canonicalization, physics, seeds, gate reset and publication including approximation. */
const FIXED_COMMAND_NODE_ALLOWANCE = 10;
const OPERATION = 'GPURasterFireSpread';
/** The published neighborhood and texture converters dispatch in 8 × 8 workgroups. */
const BAND_CONVERSION_WORKGROUP_SIDE = 8;
const ITERATION_STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;
const STATUS_FIELDS = [...ITERATION_STATUS_FIELDS, 'approximation'] as const;

/** Single-row uint32 flags. The iteration fields are required. */
export type GPURasterFireSpreadStatus = Required<GPUIterationStatusPort> &
  GPUApproximationStatusPort;

/** Caller-owned outputs, each in a separate buffer disjoint from all inputs. */
export type GPURasterFireSpreadOutput = {
  /**
   * Elapsed seconds, zero at valid ignitions and positive infinity at blocked or unreached cells.
   * On a budget exit, finite values are the lowest travel times found so far in the numerical
   * model. Infinity can also mean not yet reached. Float32 results are not certified bounds on
   * real-valued travel times.
   */
  arrivalTime: GraphDataView<'float32'>;
  /**
   * Unit ground vector [column, row] of the last incoming step on the published route. Ignition,
   * blocked and unreached cells get [0, 0]. Equal costs keep the earliest discovered route; ties
   * within one round use D8 order starting at +column, followed by knight moves.
   */
  spreadDirection: GraphDataView<'float32x2'>;
  /**
   * `iterationCount` includes the first unchanged round. `converged` certifies the discrete
   * numerical fixed point. `iterationLimitReached` is its complement, including at zero budget.
   * Optional `approximation` is always one, since the stencil samples the continuous front.
   */
  status: GPURasterFireSpreadStatus;
};

/**
 * Compile-time: grid dimensions, cellSizeMode, stencil, maximumIterations, band metadata, and
 * view layouts/presence. Per-frame: the contents of all input views, including the ground scale
 * and scalar ellipse in parameters. Input and cell output views have exactly width * height rows.
 */
export type GPURasterFireSpreadProps = {
  id?: string;
  /** Orthogonal affine. Latitude-dependent modes require axis alignment. Geographic row edges must be in [-90, 90]. */
  grid: GPURasterMetadata;
  /** Ground size model. Defaults to uniform, where affine lengths are in meters. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Head spread rate in ground meters per second. Integer calibration is centered before float32 conversion. */
  headRate: GPURasterBand;
  /** One uint32 per cell. A nonzero value ignites a passable cell at time zero. */
  ignitionMask: GraphDataView<'uint32'>;
  /** Optional burnout/barrier mask. A nonzero uint32 blocks the cell, including ignition. */
  barrierMask?: GraphDataView<'uint32'>;
  /** Optional float32 major-to-minor axis ratios in [1, 16], overriding the parameter scalar. */
  lengthToBreadth?: GraphDataView<'float32'>;
  /** Optional float32 head directions in [-2π, 2π], overriding the parameter scalar. */
  headDirectionRadians?: GraphDataView<'float32'>;
  /** Packed scalar defaults and georeference from getGPURasterFireSpreadParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Cardinal and diagonal moves (8), plus knight moves (16, the default). */
  stencil?: 8 | 16;
  /** Gated relaxation rounds, 0 to 1024. Defaults to 128. Zero publishes ignitions only. */
  maximumIterations?: number;
  output: GPURasterFireSpreadOutput;
};

/**
 * Computes minimum travel times over an implicit directed raster stencil using parallel,
 * synchronous Bellman–Ford relaxation. Each edge integrates directional slowness over the
 * cells crossed by its center-to-center segment. The ignition is at the rear focus of the
 * spread ellipse. Diagonal corner touches also require passable cells. Invalid or nonpositive
 * rates, missing data, invalid ellipse samples, and out-of-range geographic replay edges are
 * treated as barriers. Each encoding starts afresh.
 * Relaxation retains float32 rounding residuals in a second word. A travel time outside the
 * representable range or an edge time that rounds to zero cannot relax the field.
 *
 * Off-stencil directions can be much slower than continuous elliptical spread at high ratios.
 * With unit cells and speed, a ratio of 16 aimed from (0, 0) toward (4, 1) takes about 61.9 s on
 * the 16-neighbor stencil versus 4.12 s in the continuous model, even after convergence.
 */
export class GPURasterFireSpread implements GPUCommandNodeProducer {
  readonly id: string;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterFireSpreadProps>;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(input: GPURasterFireSpreadProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'grid',
      'cellSizeMode',
      'headRate',
      'ignitionMask',
      'barrierMask',
      'lengthToBreadth',
      'headDirectionRadians',
      'parameters',
      'stencil',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'raster-fire-spread';
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    const headRate = snapshotRasterBand(captured.headRate);
    const output = captureConstructionFields(captured.output, [
      'arrivalTime',
      'spreadDirection',
      'status'
    ]);
    const suppliedStatus = output.status;
    validateRequirement(
      id,
      suppliedStatus !== null && typeof suppliedStatus === 'object',
      'output.status must provide the three iteration views'
    );
    // Inspect own and inherited property names without calling accessors for unsupported words.
    for (
      let owner: object | null = suppliedStatus;
      owner && owner !== Object.prototype;
      owner = Object.getPrototypeOf(owner)
    ) {
      for (const field of Reflect.ownKeys(owner)) {
        if (owner !== suppliedStatus && field === 'constructor') continue;
        validateRequirement(
          id,
          STATUS_FIELDS.some(known => known === field),
          `output.status.${String(field)} is not supported; allowed fields are ${STATUS_FIELDS.join(', ')}`
        );
      }
    }
    const status = captureConstructionFields(suppliedStatus, STATUS_FIELDS);
    this.props = Object.freeze({
      ...captured,
      grid,
      headRate,
      output: Object.freeze({...output, status})
    });
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_CELL_COUNT);
    validateRasterCellSizeMode(id, captured.cellSizeMode);
    validateRasterGridAxisAligned(id, grid, captured.cellSizeMode);
    validateRasterGridOrthogonal(id, grid);
    if (captured.cellSizeMode === 'geographic') {
      const {northEdge, southEdge} = getRasterGridGeoreference(grid);
      validateRequirement(
        id,
        Math.abs(northEdge) <= 90 && Math.abs(southEdge) <= 90,
        'grid.affine geographic row edges must lie in [-90, 90] degrees'
      );
    }
    validateFiniteNumber(id, 'headRate.scale', headRate.scale ?? 1);
    validateFiniteNumber(id, 'headRate.offset', headRate.offset ?? 0);
    validateRequirement(
      id,
      Number.isFinite(Math.fround(headRate.scale ?? 1)) &&
        Number.isFinite(Math.fround(headRate.offset ?? 0)),
      'headRate.scale and headRate.offset must fit in finite float32 values'
    );
    if (headRate.storage.kind === 'texture') {
      validateRasterTextureBand(`${id} headRate`, headRate, grid);
    } else {
      new GPURaster({id: `${id} headRate`, metadata: grid, bands: [headRate]});
    }
    validateRequirement(
      id,
      captured.stencil === undefined || captured.stencil === 8 || captured.stencil === 16,
      'stencil must be 8 or 16'
    );
    this.maximumIterations = captured.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_RASTER_FIRE_SPREAD_MAXIMUM_ITERATIONS
    );
    this.estimatedCommandNodeCount = FIXED_COMMAND_NODE_ALLOWANCE + 2 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    this.inputs = {
      'headRate.values': headRate.storage.kind === 'buffer' ? headRate.storage.values : undefined,
      'headRate.validity': headRate.validity,
      parameters: captured.parameters,
      ignitionMask: captured.ignitionMask,
      barrierMask: captured.barrierMask,
      lengthToBreadth: captured.lengthToBreadth,
      headDirectionRadians: captured.headDirectionRadians
    };
    this.outputs = {
      'output.arrivalTime': output.arrivalTime,
      'output.spreadDirection': output.spreadDirection,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.approximation': status.approximation
    };
    for (const [name, view, format, length, optional] of [
      [
        'parameters',
        captured.parameters,
        'float32',
        GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
        false
      ],
      ['ignitionMask', captured.ignitionMask, 'uint32', cellCount, false],
      ['barrierMask', captured.barrierMask, 'uint32', cellCount, true],
      ['lengthToBreadth', captured.lengthToBreadth, 'float32', cellCount, true],
      ['headDirectionRadians', captured.headDirectionRadians, 'float32', cellCount, true],
      ['output.arrivalTime', output.arrivalTime, 'float32', cellCount, false],
      ['output.spreadDirection', output.spreadDirection, 'float32x2', cellCount, false],
      ...ITERATION_STATUS_FIELDS.map(
        field => [`output.status.${field}`, status[field], 'uint32', 1, false] as const
      ),
      ['output.status.approximation', status.approximation, 'uint32', 1, true]
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(
        id,
        view !== undefined,
        `${name} must be a packed ${format} view with ${length} rows`
      );
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    }

    const bufferOwners = new Map(
      Object.entries(this.inputs).flatMap(([name, view]) =>
        view ? [[getGraphViewBufferIdentity(view), name] as const] : []
      )
    );
    for (const [name, view] of Object.entries(this.outputs)) {
      if (!view) continue;
      const buffer = getGraphViewBufferIdentity(view);
      const owner = bufferOwners.get(buffer);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a buffer distinct from ${owner}`
      );
      bufferOwners.set(buffer, name);
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations} = this;
    const {width, height} = props.grid;
    const cellCount = width * height;
    const {headRate} = props;
    // An integer band with an offset must reach the physics kernel before conversion to float32.
    const calibrateIntegerRate = headRate.format !== 'float32' && (headRate.offset ?? 0) !== 0;
    const needsConversion =
      !calibrateIntegerRate &&
      (headRate.storage.kind !== 'buffer' ||
        headRate.format !== 'float32' ||
        !headRate.validity ||
        headRate.scale !== undefined ||
        headRate.offset !== undefined ||
        headRate.noDataValue !== undefined);
    validateRasterBandBelongsToGraph(id, graph, props.headRate, []);
    const views = [...Object.values(this.inputs), ...Object.values(this.outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      'canonical head-rate band values or validity': needsConversion ? cellCount * 4 : 0,
      'fire physics': cellCount * 16,
      'one fire relaxation state': cellCount * 12
    });
    const {limits} = graph.device;
    if (headRate.storage.kind === 'texture' && !needsConversion) {
      validateMaximumCount(
        id,
        'sampled textures per fire kernel',
        1,
        limits.maxSampledTexturesPerShaderStage
      );
    }
    if (needsConversion) {
      // The conversion helper registers its destinations before adding the upstream pass.
      // Check the selected route before the graph can acquire any of these resource IDs.
      const side = BAND_CONVERSION_WORKGROUP_SIDE;
      validateMaximumCount(
        id,
        'headRate conversion horizontal workgroups',
        Math.ceil(width / side),
        limits.maxComputeWorkgroupsPerDimension
      );
      validateMaximumCount(
        id,
        'headRate conversion vertical workgroups',
        Math.ceil(height / side),
        limits.maxComputeWorkgroupsPerDimension
      );
      validateMaximumCount(
        id,
        'headRate conversion workgroup size Y',
        side,
        limits.maxComputeWorkgroupSizeY
      );
      if (headRate.storage.kind === 'buffer') {
        // The radius-zero neighborhood holds one value and one validity word per invocation.
        validateMaximumCount(
          id,
          'headRate conversion workgroup storage bytes',
          side * side * 8,
          limits.maxComputeWorkgroupStorageSize
        );
      }
    }
    validateMaximumCount(
      id,
      'storage bindings per fire kernel',
      Math.max(
        6,
        4 +
          Number(Boolean(props.barrierMask)) +
          Number(Boolean(props.lengthToBreadth)) +
          Number(Boolean(props.headDirectionRadians))
      ),
      limits.maxStorageBuffersPerShaderStage
    );
    preflightWGSLKernelNode(graph, {
      id,
      operation: OPERATION,
      bindings: [],
      invocationCount: cellCount,
      workgroupSize: RASTER_RELAXATION_TILE_SIZE ** 2
    });
    return getRasterFireSpreadNodes(
      graph,
      id,
      OPERATION,
      props,
      maximumIterations,
      needsConversion
    );
  }
}
