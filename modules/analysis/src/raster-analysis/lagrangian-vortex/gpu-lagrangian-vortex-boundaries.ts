// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterBuffersDistinct} from '../raster-band-utils';
import {getLagrangianVortexNodes} from './lagrangian-vortex-nodes';
import {
  getLagrangianVortexSliceSpacing,
  GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS,
  GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH,
  isKnownVortexAngularCRS,
  LAGRANGIAN_VORTEX_ID,
  validateLagrangianVortexShape
} from './lagrangian-vortex-parameters';

const INTEGRATION_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;
const CENTRE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;

// Two band canonicalizations, curl, statistics clear, accumulation, and mean publication.
const MAXIMUM_NODES_PER_SLICE = 6;
// Replay plan validation, integration, completion reduction (at most four nodes), and status.
const MAXIMUM_INTEGRATION_NODES = 7;
// One flag pass, a hierarchical scan (at most seven nodes), and count and ID publication passes.
const MAXIMUM_CENTRE_NODES = 10;

/** One collocated snapshot. The bands hold planar world x/y velocity per temporal tick. */
export type GPULagrangianVortexVelocitySlice = {
  u: GPURasterBand<'float32'>;
  v: GPURasterBand<'float32'>;
};

/** Exact cardinality of accepted centre candidates before and after final capacity clipping. */
export type GPULagrangianVortexCentres = Omit<GPUCompactOutput, 'status'> & {
  /** Only the first `status.count` rows are live. IDs are raster-order seed cell indices. */
  ids: GraphDataView<'uint32'>;
  status: Required<Pick<GPUCompactOutput['status'], (typeof CENTRE_STATUS_FIELDS)[number]>>;
};

/** GPU-written, one-row uint32 integration status. */
export type GPULagrangianVortexStatus = Required<
  Pick<
    GPUIterationStatusPort & GPUApproximationStatusPort,
    (typeof INTEGRATION_STATUS_FIELDS)[number]
  >
>;

/** Caller-owned results, in the same row-major order as the velocity bands. */
export type GPULagrangianVortexBoundariesOutput = {
  /** Integral of absolute vorticity deviation. A budget exit publishes the integrated prefix. */
  lavd: GraphDataView<'float32'>;
  /** One for a usable LAVD value, including a budgeted prefix. Zero for a lost trajectory. */
  validity: GraphDataView<'uint32'>;
  /** Instantaneous vorticity deviation at the requested start time. */
  ivd: GraphDataView<'float32'>;
  /** One for a usable IVD value, including when a subsequent trajectory is lost. */
  ivdValidity: GraphDataView<'uint32'>;
  /** One spatial mean of signed vorticity per snapshot. NaN for a slice with no usable curl. */
  meanVorticity: GraphDataView<'float32'>;
  /** Aggregate work and stopping status. Consult per-cell masks for usable trajectories and IVD. */
  status: GPULagrangianVortexStatus;
  /** Optional compact list of strict interior 8-neighbour LAVD maxima. */
  centres?: GPULagrangianVortexCentres;
};

export type GPULagrangianVortexBoundariesProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Regularly spaced, buffer-backed float32 snapshots in increasing time order. */
  slices: readonly GPULagrangianVortexVelocitySlice[];
  /** Planar Cartesian space, with uniform ground scale. */
  spatialContext?: GPUSpatialContext;
  cellSizeMode?: GPURasterCellSizeMode;
  /** Regular float32-relative time with a positive numeric axis step and origin at snapshot zero. */
  temporalContext: GPUTemporalContext;
  /** Maximum intervals executed in parallel over the seed grid, including zero for a zero budget. */
  maximumIterations: number;
  /** Use `getGPULagrangianVortexBoundariesParameterValues` to fill this packed view. */
  parameters: GraphDataView<'float32'>;
  output: GPULagrangianVortexBoundariesOutput;
};

type CapturedSlice = {u: GPURasterBufferBand<'float32'>; v: GPURasterBufferBand<'float32'>};

/**
 * Computes LAVD over a forward time window, IVD at its start and optional vortex-centre candidates.
 * Signed curl uses central differences (one-sided at the edge) and the inverse raster affine.
 * Spatial means are area averages over finite curl cells; a fixed affine makes all cell areas equal.
 * No-data can change the contributing area between snapshots. Both sampled curl and these per-slice
 * means are linearly interpolated in time before taking their absolute difference.
 *
 * Each raster cell seeds a trajectory. Midpoint Runge–Kutta advection and midpoint quadrature use
 * bilinear samples with clamped edge centres inside the raster footprint. A missing stencil or a
 * trajectory leaving the raster writes NaN and zero validity for affected results. IVD can remain
 * valid after a trajectory is lost. Each snapshot boundary splits the integration, and each
 * resulting interval uses one budget unit. `status.iterationCount` is the maximum number of
 * successful intervals across seeds, including work before a later loss. `converged` means at
 * least one seed reached the requested end (including a usable zero-duration result).
 * `iterationLimitReached` means at least one usable seed reached the budget with time left.
 * `approximation` is one for a usable numerical schedule. Centre detection requires a completed
 * window and nine valid LAVD samples; plateau cells and outer rows/columns are excluded.
 * A sign change within one midpoint quadrature interval is resolved only by refining the step.
 *
 * Per-frame: velocity, validity and parameter contents (affine, window, step and threshold).
 * Compile-time: id, grid shape and pixel interpretation, coordinate and temporal contexts, band
 * metadata and view layout, slice count, maximumIterations and output views/centre capacity.
 */
export class GPULagrangianVortexBoundaries implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPURasterMetadata;
  private readonly slices: readonly CapturedSlice[];
  private readonly maximumIterations: number;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPULagrangianVortexBoundariesOutput;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPULagrangianVortexBoundariesProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'slices',
      'spatialContext',
      'cellSizeMode',
      'temporalContext',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? LAGRANGIAN_VORTEX_ID;
    validateRequirement(
      id,
      Array.isArray(captured.slices),
      'slices must be an array of velocity snapshots'
    );
    const slices = [...captured.slices];
    const {cellCount, grid} = validateLagrangianVortexShape(id, captured.grid, slices.length);
    const {frame} = resolveGPUSpatialContext(`${id} spatialContext`, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metricsByCoordinateSpace: {planar: ['none', 'native']}
    });
    validateRequirement(
      id,
      frame?.unit?.degreesPerUnit === undefined &&
        (frame?.crs === undefined || !isKnownVortexAngularCRS(frame.crs)),
      'spatialContext.frame must identify planar linear coordinates'
    );
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      'cellSizeMode must be uniform for planar vorticity and advection'
    );
    getLagrangianVortexSliceSpacing(id, captured.temporalContext);
    validateCapacity(
      id,
      'maximumIterations',
      captured.maximumIterations,
      0,
      GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS
    );
    const velocitySlices = slices.map((slice, index) => {
      const path = `slices[${index}]`;
      validateRequirement(
        id,
        slice && typeof slice === 'object',
        `${path} must contain u and v bands`
      );
      const snapshot = captureConstructionFields(slice, ['u', 'v']);
      return {
        u: captureVelocityBand(id, `${path}.u`, snapshot.u, cellCount),
        v: captureVelocityBand(id, `${path}.v`, snapshot.v, cellCount)
      };
    });
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must contain raster and status views'
    );
    const output = captureConstructionFields(captured.output, [
      'lavd',
      'ivd',
      'validity',
      'ivdValidity',
      'meanVorticity',
      'status',
      'centres'
    ]);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must contain one uint32 view per status field'
    );
    validateStatusFields(
      id,
      output.status,
      INTEGRATION_STATUS_FIELDS,
      key => `output.status.${String(key)} must be one of ${INTEGRATION_STATUS_FIELDS.join(', ')}`
    );
    const status = captureConstructionFields(output.status, INTEGRATION_STATUS_FIELDS);
    const centres = captureCentres(id, output.centres, cellCount);
    for (const [path, view, format, length] of [
      ['output.lavd', output.lavd, 'float32', cellCount],
      ['output.ivd', output.ivd, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.ivdValidity', output.ivdValidity, 'uint32', cellCount],
      ['output.meanVorticity', output.meanVorticity, 'float32', slices.length],
      ...INTEGRATION_STATUS_FIELDS.map(
        field => [`output.status.${field}`, status[field], 'uint32', 1] as const
      )
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${path}`, id);
      validateViewLength(id, path, view, length);
    }
    const inputs = {
      parameters: captured.parameters,
      ...Object.fromEntries(
        velocitySlices.flatMap(({u, v}, index) =>
          (
            [
              ['u', u],
              ['v', v]
            ] as const
          ).flatMap(([component, band]) => [
            [`slices[${index}].${component}.storage.values`, band.storage.values],
            [`slices[${index}].${component}.validity`, band.validity]
          ])
        )
      )
    };
    const outputs = {
      'output.lavd': output.lavd,
      'output.ivd': output.ivd,
      'output.validity': output.validity,
      'output.ivdValidity': output.ivdValidity,
      'output.meanVorticity': output.meanVorticity,
      ...Object.fromEntries(
        INTEGRATION_STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])
      ),
      ...(centres && {
        'output.centres.ids': centres.ids,
        ...Object.fromEntries(
          CENTRE_STATUS_FIELDS.map(field => [
            `output.centres.status.${field}`,
            centres.status[field]
          ])
        )
      })
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateRasterBuffersDistinct(id, Object.values(outputs), []);
    this.estimatedCommandNodeCount =
      MAXIMUM_NODES_PER_SLICE * slices.length +
      MAXIMUM_INTEGRATION_NODES +
      (centres ? MAXIMUM_CENTRE_NODES : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.grid = grid;
    this.slices = velocitySlices;
    this.maximumIterations = captured.maximumIterations;
    this.parameters = captured.parameters;
    this.output = {...output, status, centres};
    this.bindingViews = {...inputs, ...outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.bindingViews));
    validateGraphChunkBindingRanges(
      graph,
      this.id,
      Object.fromEntries(
        Object.entries(this.bindingViews).filter(([, view]) => view && view.length > 0)
      )
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'velocity and vorticity scratch',
      this.grid.width * this.grid.height * this.slices.length * 16,
      'use fewer slices or a smaller grid'
    );
    return getLagrangianVortexNodes(
      graph,
      this.id,
      this.grid,
      this.slices,
      this.maximumIterations,
      this.parameters,
      this.output
    );
  }
}

function captureVelocityBand(
  id: string,
  path: string,
  band: GPURasterBand<'float32'>,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, band && typeof band === 'object', `${path} must be a raster band`);
  const {storage, ...metadata} = captureConstructionFields(band, [
    'storage',
    'format',
    'id',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  const kind = storage?.kind;
  validateRequirement(
    id,
    kind === 'buffer' && metadata.format === 'float32',
    `${path} must be a buffer-backed float32 raster band`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateRequirement(
    id,
    typeof metadata.id === 'string' && metadata.id.length > 0,
    `${path}.id must be a nonempty raster band identifier`
  );
  for (const name of ['scale', 'offset', 'noDataValue'] as const) {
    const value = metadata[name];
    if (value !== undefined && !(name === 'noDataValue' && Number.isNaN(value))) {
      validateFiniteNumber(id, `${path}.${name}`, value);
    }
  }
  validateSinglePackedView(values, ['float32'], `${id} ${path}.storage.values`, id);
  validateViewLength(id, `${path}.storage.values`, values, cellCount);
  if (metadata.validity !== undefined) {
    validateSinglePackedView(metadata.validity, ['uint32'], `${id} ${path}.validity`, id);
    validateViewLength(id, `${path}.validity`, metadata.validity, cellCount);
  }
  return {...metadata, storage: {kind, values}};
}

function captureCentres(
  id: string,
  centres: GPULagrangianVortexCentres | undefined,
  cellCount: number
): GPULagrangianVortexCentres | undefined {
  if (centres === undefined) return undefined;
  const path = 'output.centres';
  validateRequirement(
    id,
    centres && typeof centres === 'object',
    `${path} must contain a compact ID view and status`
  );
  const {ids, status} = captureConstructionFields(centres, ['ids', 'status']);
  validateRequirement(
    id,
    status && typeof status === 'object',
    `${path}.status must contain count, requiredCount and overflow`
  );
  validateStatusFields(
    id,
    status,
    CENTRE_STATUS_FIELDS,
    key => `${path}.status.${String(key)} must be one of ${CENTRE_STATUS_FIELDS.join(', ')}`
  );
  const capturedStatus = captureConstructionFields(status, CENTRE_STATUS_FIELDS);
  validateCompactOutput(id, {ids, status: capturedStatus}, path);
  validateCapacity(id, `${path}.ids capacity`, ids.length, 0, cellCount);
  for (const field of CENTRE_STATUS_FIELDS) {
    validateViewLength(id, `${path}.status.${field}`, capturedStatus[field], 1);
  }
  return {ids, status: capturedStatus};
}
