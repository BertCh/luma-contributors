// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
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
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBandViews} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {getResidenceTimeInverseAffine} from '../residence-time/residence-time-parameters';
import {validateSpectralPoissonPlanarCRS} from '../spectral-poisson/spectral-poisson-parameters';
import {
  FLOW_PATHLINES_NUMERIC_WGSL,
  FLOW_PATHLINES_RIBBON_BODY,
  getClearFlowPathlinesBody,
  getFlowPathlinesPlanBody,
  getFlowPathlinesPlanWGSL,
  getFlowPathlinesRibbonWGSL,
  getFlowPathlinesTraceBody,
  getFlowPathlinesTraceWGSL,
  getVelocityStackBody
} from './flow-pathlines-kernels';
import {
  FLOW_PATHLINES_GRID_WORD_COUNT,
  FLOW_PATHLINES_OPERATION,
  FLOW_PATHLINES_TIMES_START,
  GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS,
  GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT,
  GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT,
  GPU_FLOW_PATHLINES_MAXIMUM_STACKED_CELL_COUNT,
  GPU_FLOW_PATHLINES_MAXIMUM_VERTEX_COUNT
} from './flow-pathlines-parameters';

const TEMPORAL_SUPPORT = {
  encodings: ['float32-relative'],
  axisKinds: ['irregular']
} as const satisfies GPUTemporalContextSupport;
const STATUS_FIELDS = ['approximation'] as const;
const VALIDATION_IDENTITY = {id: FLOW_PATHLINES_OPERATION, contributor: FLOW_PATHLINES_OPERATION};

/** Path and ribbon slots are in integration order. Streakline slots are in release order. */
export type GPUFlowPathlinesMode = 'pathline' | 'streakline' | 'ribbon';

/** Dense, caller-owned polylines. Seed i occupies vertex rows [i * slots, (i + 1) * slots). */
export type GPUFlowPathlinesOutput = {
  /** XY per vertex, or (seed edge XY, partner edge XY) for a ribbon's paired polylines. */
  positions: GraphDataView<'float32x2'> | GraphDataView<'float32x4'>;
  /**
   * (sample time, release time) in float32 ticks. Adjacent accepted vertices can round to the same
   * sample time. Every valid streakline vertex is at the observation time.
   */
  times: GraphDataView<'float32x2'>;
  /** Zero for unused or unavailable vertices. A zero splits a streakline into separate segments. */
  validity: GraphDataView<'uint32'>;
  /**
   * (termination code, iterationCount, iterationLimitReached, converged), using
   * GPUFlowPathlinesTermination. Counts accepted advances. One row per seed for paths and
   * ribbons, one per vertex (release) for streaklines. converged means the trace reached endTime.
   */
  traceDiagnostics: GraphDataView<'uint32x4'>;
  /**
   * Required for streaklines. (X, Y, last accepted time, release time), one row per release,
   * including releases that fail to reach the observation. All NaN if the plan or seed failed
   * before a valid release. Uses the same frame and time encoding as positions and times.
   */
  lastAcceptedState?: GraphDataView<'float32x4'>;
  /**
   * Ribbon only. (Width in planar world units, signed change of cross-section bearing in radians
   * since the previous vertex). Twist is zero at slot zero when the initial section has nonzero
   * width and NaN across a collapsed section. Width and twist are NaN at invalid vertices.
   */
  ribbonGeometry?: GraphDataView<'float32x2'>;
  /** approximation is 1 for a valid timing plan using fixed-step RK2 and sampled releases. */
  status: Required<Pick<GPUApproximationStatusPort, 'approximation'>>;
};

export type GPUFlowPathlinesProps = {
  /** Graph-wide node prefix. Defaults to 'flow-pathlines'. */
  id?: string;
  /** Shared area-pixel grid. Signed, rotated and sheared planar affines are supported. */
  grid: GPURasterMetadata;
  /**
   * Native planar coordinates in the grid CRS. In a relative-origin frame, seeds and outputs
   * are relative to frame.origin. The affine is always supplied in its native CRS.
   */
  spatialContext?: GPUSpatialContext;
  /** Relative float32 tick unit and epoch. Supply an irregular axis with explicit timestamps. */
  temporalContext: GPUTemporalContext;
  /** Number of velocity snapshots, in [2, GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT]. */
  snapshotCount: number;
  /** Packed X component, in world units per tick. Snapshot-major, then raster row-major. */
  velocityX: GPURasterBufferBand<'float32'>;
  /** Packed Y component with the same layout. Validity, no-data and calibration apply per band. */
  velocityY: GPURasterBufferBand<'float32'>;
  /** One XY row per seed in the declared frame. */
  seeds: GraphDataView<'float32x2'>;
  /** Ribbon only. One matching partner seed per primary seed. */
  ribbonSeeds?: GraphDataView<'float32x2'>;
  mode: GPUFlowPathlinesMode;
  /**
   * Streakline only. Number of uniformly spaced releases, including both endpoints.
   * Times must be distinct after rounding.
   */
  releaseCount?: number;
  /** Maximum accepted RK2 advances per trace. Paths and ribbons reserve this many plus one slots. */
  maximumIterations: number;
  /** Caller-owned parameter view packed by getGPUFlowPathlinesParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUFlowPathlinesOutput;
};

type FlowPathlinesPorts = Pick<
  GPUFlowPathlinesProps,
  'seeds' | 'ribbonSeeds' | 'parameters' | 'velocityX' | 'velocityY' | 'output'
>;

/**
 * Traces fixed-resolution pathlines, streaklines or paired ribbon edges on time-sliced planar
 * velocity rasters. Uses the particle-advection midpoint rule, bilinear samples at pixel centers
 * and linear interpolation between snapshots. Integration is forward and stops after a failed
 * release, stage or landing sample. The four corners of each sampled spatial stencil must be
 * valid. Exact snapshot timestamps need only that snapshot. There is no extrapolation.
 *
 * Path/ribbon prefixes survive a field exit or an exhausted budget. A ribbon advances only when
 * both edges advance. A streakline stores each release's endpoint at the common observation
 * time, leaving a gap when a release fails to arrive. Width and twist describe planar paired
 * edges. No mesh or three-dimensional frame is constructed.
 *
 * Compile-time: mode, limits, grid, contexts, band metadata, view layouts and optional ports.
 * Per-frame: band, seed and parameter view contents. No particle state carries across submissions.
 */
export class GPUFlowPathlines implements GPUCommandNodeProducer {
  readonly id: string;
  readonly seedCount: number;
  readonly slotsPerSeed: number;
  readonly estimatedCommandNodeCount: number;
  private readonly ports: Readonly<FlowPathlinesPorts>;
  private readonly gridParameters: Float32Array;
  private readonly width: number;
  private readonly height: number;
  private readonly snapshotCount: number;
  private readonly maximumIterations: number;
  private readonly mode: GPUFlowPathlinesMode;

  constructor(inputProps: GPUFlowPathlinesProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'temporalContext',
      'snapshotCount',
      'velocityX',
      'velocityY',
      'seeds',
      'ribbonSeeds',
      'mode',
      'releaseCount',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const operation = FLOW_PATHLINES_OPERATION;
    const {mode, snapshotCount, maximumIterations, parameters, seeds, ribbonSeeds} = props;
    const ribbon = mode === 'ribbon';
    const streakline = mode === 'streakline';
    validateRequirement(
      operation,
      mode === 'pathline' || ribbon || streakline,
      "mode must be 'pathline', 'streakline' or 'ribbon'"
    );
    validateCapacity(
      operation,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS
    );
    let slots = maximumIterations + 1;
    if (streakline) {
      validateRequirement(
        operation,
        props.releaseCount !== undefined,
        'releaseCount is required for streakline mode'
      );
      validateCapacity(
        operation,
        'releaseCount',
        props.releaseCount,
        2,
        GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT
      );
      slots = props.releaseCount;
    } else {
      validateRequirement(
        operation,
        props.releaseCount === undefined,
        'releaseCount is only supported in streakline mode'
      );
    }

    validateRequirement(
      operation,
      props.grid != null,
      'grid must supply raster metadata and a six-value affine'
    );
    const gridFields = captureConstructionFields(props.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      operation,
      Array.isArray(gridFields.affine),
      'grid.affine must supply six values'
    );
    const grid = snapshotRasterGrid(gridFields);
    validateSpectralPoissonPlanarCRS(operation, grid.coordinateReferenceSystem);
    const {frame} = resolveGPUSpatialContext(`${operation} spatialContext`, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metricsByCoordinateSpace: {planar: ['none', 'native']}
    });
    validateRequirement(
      operation,
      frame?.precision !== 'float64-split' && frame?.unit?.degreesPerUnit === undefined,
      'spatialContext.frame must describe float32 planar linear coordinates'
    );
    if (frame?.crs) {
      validateSpectralPoissonPlanarCRS(`${operation} spatialContext.frame`, {authority: frame.crs});
      validateMatchingGridCRS(frame.crs, grid.coordinateReferenceSystem);
    }
    const inverse = getResidenceTimeInverseAffine(operation, grid);
    const isRelativeFrame =
      frame?.anchor === 'relative-origin' ||
      (frame?.precision === 'float32-origin-relative' && frame.anchor !== 'projection-center');
    const origin = isRelativeFrame ? frame?.origin : undefined;
    const originX = grid.affine[2] - (origin?.[0] ?? 0);
    const originY = grid.affine[5] - (origin?.[1] ?? 0);
    validateFiniteNumber(operation, 'grid.affine[2] relative to the frame origin', originX);
    validateFiniteNumber(operation, 'grid.affine[5] relative to the frame origin', originY);
    this.gridParameters = Float32Array.of(...inverse, originX, originY);

    validateRequirement(
      operation,
      props.temporalContext != null,
      'temporalContext must declare a float32-relative irregular time axis'
    );
    resolveGPUTemporalContext(
      `${operation} temporalContext`,
      captureConstructionFields(props.temporalContext, [
        'axis',
        'encoding',
        'epoch',
        'unit',
        'timeZone'
      ]),
      TEMPORAL_SUPPORT
    );
    validateCapacity(
      operation,
      'snapshotCount',
      snapshotCount,
      2,
      GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT
    );
    const stackedCellCount = grid.width * grid.height * snapshotCount;
    validateMaximumCount(
      operation,
      'grid cell count times snapshotCount',
      stackedCellCount,
      GPU_FLOW_PATHLINES_MAXIMUM_STACKED_CELL_COUNT
    );
    const velocityX = captureVelocityBand('velocityX', props.velocityX, stackedCellCount);
    const velocityY = captureVelocityBand('velocityY', props.velocityY, stackedCellCount);
    validatePackedLength(
      'parameters',
      parameters,
      'float32',
      FLOW_PATHLINES_TIMES_START + snapshotCount
    );
    validateSinglePackedView(seeds, ['float32x2'], VALIDATION_IDENTITY, 'seeds');
    validateCapacity(
      operation,
      'seeds.length',
      seeds.length,
      1,
      GPU_FLOW_PATHLINES_MAXIMUM_VERTEX_COUNT
    );
    const vertexCount = seeds.length * slots;
    validateMaximumCount(
      operation,
      'seeds.length times slotsPerSeed',
      vertexCount,
      GPU_FLOW_PATHLINES_MAXIMUM_VERTEX_COUNT
    );
    validateModeView('ribbonSeeds', ribbonSeeds, 'ribbon', ribbon, 'float32x2', seeds.length);

    validateRequirement(
      operation,
      props.output != null,
      'output must supply the caller-owned destinations'
    );
    const capturedOutput = captureConstructionFields(props.output, [
      'positions',
      'times',
      'validity',
      'traceDiagnostics',
      'lastAcceptedState',
      'ribbonGeometry',
      'status'
    ]);
    validateRequirement(
      operation,
      capturedOutput.status != null,
      'output.status must supply approximation'
    );
    const output = Object.freeze({
      ...capturedOutput,
      status: captureWritableStatusFields(VALIDATION_IDENTITY, capturedOutput.status, STATUS_FIELDS)
    });
    validatePackedLength(
      'output.positions',
      output.positions,
      ribbon ? 'float32x4' : 'float32x2',
      vertexCount
    );
    validatePackedLength('output.times', output.times, 'float32x2', vertexCount);
    validatePackedLength('output.validity', output.validity, 'uint32', vertexCount);
    validatePackedLength(
      'output.traceDiagnostics',
      output.traceDiagnostics,
      'uint32x4',
      streakline ? vertexCount : seeds.length
    );
    validatePackedLength('output.status.approximation', output.status.approximation, 'uint32', 1);
    validateModeView(
      'output.ribbonGeometry',
      output.ribbonGeometry,
      'ribbon',
      ribbon,
      'float32x2',
      vertexCount
    );
    validateModeView(
      'output.lastAcceptedState',
      output.lastAcceptedState,
      'streakline',
      streakline,
      'float32x4',
      vertexCount
    );

    const ports = Object.freeze({seeds, ribbonSeeds, velocityX, velocityY, parameters, output});
    const vertices = getVertexViews(output);
    const traceInputs = ribbonSeeds ? [seeds, ribbonSeeds] : [seeds];
    const traceOutputs = [
      ...vertices,
      output.traceDiagnostics,
      ...(output.lastAcceptedState ? [output.lastAcceptedState] : [])
    ];
    validateRasterWritableDispatches(operation, getInputViews(ports), getOutputViews(output), [
      {inputs: [parameters], outputs: [output.status.approximation]},
      {inputs: [], outputs: vertices},
      {inputs: traceInputs, outputs: traceOutputs},
      ...(output.ribbonGeometry
        ? [{inputs: [output.positions, output.validity], outputs: [output.ribbonGeometry]}]
        : [])
    ]);

    this.estimatedCommandNodeCount = ribbon ? 6 : 5;
    validateCommandNodeBudget(operation, this.estimatedCommandNodeCount);
    this.id = props.id ?? 'flow-pathlines';
    this.seedCount = seeds.length;
    this.slotsPerSeed = slots;
    this.width = grid.width;
    this.height = grid.height;
    this.snapshotCount = snapshotCount;
    this.maximumIterations = maximumIterations;
    this.mode = mode;
    this.ports = ports;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, ports, width, height, snapshotCount, maximumIterations, slotsPerSeed, mode} = this;
    const {output, seeds, ribbonSeeds, velocityX, velocityY, parameters} = ports;
    const operation = FLOW_PATHLINES_OPERATION;
    const streakline = mode === 'streakline';
    const ribbon = mode === 'ribbon';
    const stackedCellCount = width * height * snapshotCount;
    const releaseCount = streakline ? slotsPerSeed : 0;
    const frameLength = parameters.length + FLOW_PATHLINES_GRID_WORD_COUNT + 1 + releaseCount;
    const views = [...getInputViews(ports), ...getOutputViews(output)];
    validateGraphViewsBelongToGraph(operation, graph, views);
    validateRasterStorageBindings(graph, operation, views, {
      field: stackedCellCount * 8,
      frame: frameLength * 4,
      gridParameters: this.gridParameters.byteLength
    });

    const grid = createSpatialStatisticsParameterNodes(graph, `${id}-grid`, this.gridParameters);
    const frame = createTransientView(graph, `${id}-frame`, 'float32', frameLength);
    const field = createTransientView(graph, `${id}-field`, 'float32x2', stackedCellCount);
    const vertexBindings = [
      getWGSLKernelBinding('positions', output.positions, 'read_write'),
      getWGSLKernelBinding('times', output.times, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ];
    const vertexCount = this.seedCount * slotsPerSeed;

    return [
      ...grid.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-plan`,
        operation,
        bindings: [
          getWGSLKernelBinding('gridParameters', grid.parameters),
          getWGSLKernelBinding('timing', parameters),
          getWGSLKernelBinding('frame', frame, 'read_write'),
          getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
        ],
        invocationCount: GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT,
        workgroupSize: GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT,
        guardIndex: false,
        declarations: getFlowPathlinesPlanWGSL(snapshotCount, releaseCount),
        body: getFlowPathlinesPlanBody(streakline)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-velocity`,
        operation,
        bindings: [
          getWGSLKernelBinding('velocityX', velocityX.storage.values),
          getWGSLKernelBinding('velocityY', velocityY.storage.values),
          ...(velocityX.validity ? [getWGSLKernelBinding('validityX', velocityX.validity)] : []),
          ...(velocityY.validity ? [getWGSLKernelBinding('validityY', velocityY.validity)] : []),
          getWGSLKernelBinding('field', field, 'read_write')
        ],
        invocationCount: stackedCellCount,
        declarations: FLOW_PATHLINES_NUMERIC_WGSL,
        body: getVelocityStackBody(getBandEncoding(velocityX), getBandEncoding(velocityY))
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-clear-history`,
        operation,
        bindings: vertexBindings,
        invocationCount: vertexCount,
        declarations: GET_NAN_WGSL,
        body: getClearFlowPathlinesBody(ribbon)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-trace`,
        operation,
        variant: mode,
        bindings: [
          getWGSLKernelBinding('seeds', seeds),
          ...(ribbonSeeds ? [getWGSLKernelBinding('ribbonSeeds', ribbonSeeds)] : []),
          getWGSLKernelBinding('frame', frame),
          getWGSLKernelBinding('field', field),
          ...vertexBindings,
          ...(output.lastAcceptedState
            ? [getWGSLKernelBinding('lastAcceptedState', output.lastAcceptedState, 'read_write')]
            : []),
          getWGSLKernelBinding('traceDiagnostics', output.traceDiagnostics, 'read_write')
        ],
        invocationCount: streakline ? vertexCount : this.seedCount,
        declarations: getFlowPathlinesTraceWGSL({
          width,
          height,
          snapshotCount,
          maximumIterations,
          slots: slotsPerSeed,
          ribbon,
          streakline
        }),
        body: getFlowPathlinesTraceBody(ribbon, streakline)
      }),
      ...(output.ribbonGeometry
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-measure-ribbon`,
              operation,
              bindings: [
                getWGSLKernelBinding('positions', output.positions),
                getWGSLKernelBinding('validity', output.validity),
                getWGSLKernelBinding('ribbonGeometry', output.ribbonGeometry, 'read_write')
              ],
              invocationCount: vertexCount,
              declarations: getFlowPathlinesRibbonWGSL(slotsPerSeed),
              body: FLOW_PATHLINES_RIBBON_BODY
            })
          ]
        : [])
    ];
  }
}

function validateMatchingGridCRS(
  frameCRS: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem']
): void {
  if (!metadata) return;
  const {authority, projectionJson, wellKnownText} = metadata;
  const identifier = projectionJson?.['id'];
  const jsonAuthority =
    identifier &&
    typeof identifier === 'object' &&
    'authority' in identifier &&
    typeof identifier.authority === 'string' &&
    'code' in identifier &&
    (typeof identifier.code === 'string' || typeof identifier.code === 'number')
      ? `${identifier.authority}:${identifier.code}`
      : undefined;
  // The planar CRS check has already validated WKT syntax. Only compare the root CRS ID.
  const rootIdentifier =
    wellKnownText === undefined
      ? undefined
      : parseWKTCRS(wellKnownText).root.values.find(
          value =>
            value.type === 'node' && (value.keyword === 'ID' || value.keyword === 'AUTHORITY')
        );
  const [authorityName, authorityCode] =
    rootIdentifier?.type === 'node' ? rootIdentifier.values : [];
  const wktAuthority =
    authorityName?.type === 'string' &&
    (authorityCode?.type === 'number' || authorityCode?.type === 'string')
      ? `${authorityName.value}:${authorityCode.value}`
      : undefined;
  const frameIdentity = normalizeCRSIdentifier(frameCRS);
  const mismatch = [authority, jsonAuthority, wktAuthority].find(
    declared => declared && normalizeCRSIdentifier(declared) !== frameIdentity
  );
  validateRequirement(
    FLOW_PATHLINES_OPERATION,
    mismatch === undefined,
    `grid.coordinateReferenceSystem (${mismatch}) must match spatialContext.frame.crs (${frameCRS})`
  );
}

function validateModeView(
  name: string,
  view: GraphDataView | undefined,
  mode: 'ribbon' | 'streakline',
  enabled: boolean,
  format: 'float32x2' | 'float32x4',
  length: number
): void {
  const message = `${name} is required in ${mode} mode and only supported there`;
  if (enabled) {
    validateRequirement(FLOW_PATHLINES_OPERATION, view != null, message);
    validatePackedLength(name, view, format, length);
  } else {
    validateRequirement(FLOW_PATHLINES_OPERATION, view === undefined, message);
  }
}

function validatePackedLength(
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x4',
  length: number
): void {
  validateSinglePackedView(view, [format], VALIDATION_IDENTITY, name);
  validateViewLength(FLOW_PATHLINES_OPERATION, name, view, length);
}

function captureVelocityBand(
  name: string,
  input: GPURasterBufferBand<'float32'>,
  stackedCellCount: number
): Readonly<GPURasterBufferBand<'float32'>> {
  const operation = FLOW_PATHLINES_OPERATION;
  validateRequirement(operation, input != null, `${name} must be a float32 buffer band`);
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(operation, band.storage != null, `${name} must be a float32 buffer band`);
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    operation,
    band.format === 'float32' && storage.kind === 'buffer',
    `${name} must be a float32 buffer band`
  );
  validateRequirement(
    operation,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be a nonempty string`
  );
  validatePackedLength(`${name}.storage.values`, storage.values, 'float32', stackedCellCount);
  if (band.validity !== undefined) {
    validatePackedLength(`${name}.validity`, band.validity, 'uint32', stackedCellCount);
  }
  if (band.scale !== undefined) validateFiniteNumber(operation, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(operation, `${name}.offset`, band.offset);
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(operation, `${name}.noDataValue`, band.noDataValue);
  }
  return Object.freeze({...band, storage});
}

function getBandEncoding(band: GPURasterBufferBand<'float32'>) {
  return {
    hasValidity: Boolean(band.validity),
    scale: band.scale ?? 1,
    offset: band.offset ?? 0,
    noDataValue: band.noDataValue
  };
}

function getInputViews(ports: Omit<FlowPathlinesPorts, 'output'>): GraphDataView[] {
  return [
    ports.seeds,
    ...(ports.ribbonSeeds ? [ports.ribbonSeeds] : []),
    ...getRasterBandViews(ports.velocityX),
    ...getRasterBandViews(ports.velocityY),
    ports.parameters
  ];
}

function getVertexViews(output: GPUFlowPathlinesOutput): GraphDataView[] {
  return [output.positions, output.times, output.validity];
}

function getOutputViews(output: GPUFlowPathlinesOutput): GraphDataView[] {
  return [
    ...getVertexViews(output),
    output.traceDiagnostics,
    output.status.approximation,
    ...(output.lastAcceptedState ? [output.lastAcceptedState] : []),
    ...(output.ribbonGeometry ? [output.ribbonGeometry] : [])
  ];
}
