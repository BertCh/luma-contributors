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
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {getSurfaceRunoffReductionShapes} from '../surface-runoff/terrain-surface-runoff-nodes';
import {getTracerTransportNodes} from './raster-tracer-transport-nodes';
import {
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  TRACER_MASS_BALANCE_FIELDS,
  TRACER_TRANSPORT_OPERATION,
  validateTracerTransportGrid
} from './raster-tracer-transport-parameters';

export type GPURasterTracerTransportBoundary = 'closed' | 'open' | 'periodic';
export type GPURasterTracerTransportScheme = 'upwind' | 'muscl';
export type GPURasterTracerTransportCarrier = 'fixed-depth' | 'continuity';

/** One float32 row per domain-integrated quantity, in tracer mass units. */
export type GPURasterTracerTransportMassBalance = {
  initialMass: GraphDataView<'float32'>;
  totalMass: GraphDataView<'float32'>;
  inflow: GraphDataView<'float32'>;
  outflow: GraphDataView<'float32'>;
  reactionLoss: GraphDataView<'float32'>;
  /** Sum of local budget errors using the published mass per cell, including storage rounding. */
  residual: GraphDataView<'float32'>;
};

export type GPURasterTracerTransportStatus = Required<
  GPUCompletenessStatusPort & GPUApproximationStatusPort & GPUIterationStatusPort
> & {
  /** One if the data, parameters, and result are numerically usable. Partial results can be usable. */
  validity: GraphDataView<'uint32'>;
  /** Wet cells with final concentration beyond either bound by more than the absolute tolerance. */
  boundViolationCount: GraphDataView<'uint32'>;
  /** Seconds actually advanced. */
  simulatedTime: GraphDataView<'float32'>;
  massBalance: GPURasterTracerTransportMassBalance;
};

export type GPURasterTracerTransportOutput = {
  /** Packed cell-average tracer mass per unit ground area. Includes stored dry-cell mass. */
  mass: GraphDataView<'float32'>;
  /** Packed tracer mass per unit water volume. NaN where validity is zero. */
  concentration: GraphDataView<'float32'>;
  /** One for a wet, active cell with a finite published concentration. */
  validity: GraphDataView<'uint32'>;
  status: GPURasterTracerTransportStatus;
};

export type GPURasterTracerTransportProps = {
  id?: string;
  grid: GPURasterMetadata;
  cellSizeMode?: GPURasterCellSizeMode;
  /** Packed float32 water depths in meters at the start of the interval, with optional validity. */
  depth: GPURasterBufferBand<'float32'>;
  /** Packed tracer mass per unit ground area. For initialization use depth × concentration. */
  mass: GraphDataView<'float32'>;
  /** Volumetric water flux in m³/s. Row-major (width + 1) × height, positive toward increasing column. */
  faceDischargeX: GraphDataView<'float32'>;
  /** Volumetric water flux in m³/s. Row-major width × (height + 1), positive toward increasing row. */
  faceDischargeY: GraphDataView<'float32'>;
  /** Packed floats from getGPURasterTracerTransportParameterValues. */
  parameters: GraphDataView<'float32'>;
  /**
   * Defaults to closed. Open faces permit advection with zero diffusive flux. Periodic wraps
   * advection and diffusion on both axes and requires uniform cell sizes. The first face on
   * each axis supplies the seam discharge. Its duplicate at the far edge is unused.
   */
  boundary?: GPURasterTracerTransportBoundary;
  /** Defaults to upwind. MUSCL uses minmod reconstruction and SSP RK2. */
  scheme?: GPURasterTracerTransportScheme;
  /** Defaults to fixed-depth. Continuity advances the supplied depth using the same face discharges. */
  carrier?: GPURasterTracerTransportCarrier;
  /** Maximum stable substeps per encoding. Zero publishes the initial state and diagnostics. */
  maximumIterations: number;
  output: GPURasterTracerTransportOutput;
};

const COMPLETION_STATUS_FIELDS = [
  'complete',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'validity'
] as const;
const WORD_STATUS_FIELDS = [...COMPLETION_STATUS_FIELDS, 'boundViolationCount'] as const;
const STATUS_FIELDS = [...WORD_STATUS_FIELDS, 'simulatedTime', 'massBalance'] as const;

/**
 * Advances a passive tracer over one interval of fixed signed face discharges.
 *
 * Per-frame: contents of all views, including geometry and settings packed in parameters.
 * Compile-time: grid metadata and dimensions, cellSizeMode, depth band metadata and optional
 * validity, view identities, boundary, scheme, carrier, maximumIterations, and node ID.
 * Select continuity for a flux-only runoff handoff with start-of-step water depths and the
 * matching accepted discharges and time interval. Rainfall and infiltration require separate forcing.
 *
 * Dry cells retain their stored mass (subject to decay) and can receive advected tracer. They
 * donate no tracer and do not diffuse or settle. No-data depth is an impermeable wall and
 * preserves finite stored mass. Open inflow defaults to extrapolating from the adjacent cell.
 *
 * `status.complete` certifies traversal of the requested interval with finite results and no
 * reported bound violations. `converged` describes time integration reaching the requested
 * interval, including when some concentrations violate bounds. Bounds clamp only face flux
 * evaluation. Input and output mass are distinct; callers can swap views between intervals.
 */
export class GPURasterTracerTransport implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterTracerTransportProps;
  private readonly bindingViews: Record<string, GraphDataView | undefined>;

  constructor(props: GPURasterTracerTransportProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'depth',
      'mass',
      'faceDischargeX',
      'faceDischargeY',
      'parameters',
      'boundary',
      'scheme',
      'carrier',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? TRACER_TRANSPORT_OPERATION;
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const boundary = captured.boundary ?? 'closed';
    const scheme = captured.scheme ?? 'upwind';
    const carrier = captured.carrier ?? 'fixed-depth';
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
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateTracerTransportGrid(id, grid, cellSizeMode);
    validateCapacity(
      id,
      'maximumIterations',
      captured.maximumIterations,
      0,
      GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS
    );
    validateRequirement(
      id,
      boundary === 'closed' || boundary === 'open' || boundary === 'periodic',
      'boundary must be closed, open or periodic'
    );
    validateRequirement(
      id,
      boundary !== 'periodic' || cellSizeMode === 'uniform',
      'cellSizeMode must be uniform for a periodic boundary'
    );
    validateRequirement(
      id,
      scheme === 'upwind' || scheme === 'muscl',
      'scheme must be upwind or muscl'
    );
    validateRequirement(
      id,
      carrier === 'fixed-depth' || carrier === 'continuity',
      'carrier must be fixed-depth or continuity'
    );

    validateRequirement(id, captured.depth != null, 'depth must supply a raster band');
    const depthFields = captureConstructionFields(captured.depth, [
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
      typeof depthFields.id === 'string' && depthFields.id.length > 0,
      'depth.id must be a nonempty band identifier'
    );
    const storage =
      depthFields.storage && captureConstructionFields(depthFields.storage, ['kind', 'values']);
    validateRequirement(
      id,
      depthFields.format === 'float32' && storage?.kind === 'buffer',
      'depth must use a float32 buffer raster band'
    );
    const depth = {...depthFields, storage};
    for (const key of ['scale', 'offset', 'noDataValue'] as const) {
      const value = depth[key];
      if (value !== undefined && !(key === 'noDataValue' && Number.isNaN(value))) {
        validateFiniteNumber(id, `depth.${key}`, value);
      }
    }

    validateRequirement(
      id,
      captured.output != null,
      'output must supply mass, concentration, validity and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'mass',
      'concentration',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must supply transport status views'
    );
    validateStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      key => `output.status.${String(key)} must be a supported status field`
    );
    const statusFields = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    validateRequirement(
      id,
      statusFields.massBalance != null && typeof statusFields.massBalance === 'object',
      'output.status.massBalance must supply the tracer mass ledger views'
    );
    validateStatusFields(
      id,
      statusFields.massBalance,
      TRACER_MASS_BALANCE_FIELDS,
      key => `output.status.massBalance.${String(key)} must be a supported mass-balance field`
    );
    const status = {
      ...statusFields,
      massBalance: captureConstructionFields(statusFields.massBalance, TRACER_MASS_BALANCE_FIELDS)
    };
    const output = {...outputFields, status};
    const inputViews = {
      'depth.storage.values': depth.storage.values,
      'depth.validity': depth.validity,
      mass: captured.mass,
      faceDischargeX: captured.faceDischargeX,
      faceDischargeY: captured.faceDischargeY,
      parameters: captured.parameters
    };
    const outputViews: Record<string, GraphDataView> = {};
    let graphOwner: GraphDataView['buffer']['graph'] | undefined;
    for (const [name, view, format, length] of [
      ['depth.storage.values', depth.storage.values, 'float32', cellCount],
      ...(depth.validity === undefined
        ? []
        : [['depth.validity', depth.validity, 'uint32', cellCount] as const]),
      ['mass', captured.mass, 'float32', cellCount],
      ['faceDischargeX', captured.faceDischargeX, 'float32', (grid.width + 1) * grid.height],
      ['faceDischargeY', captured.faceDischargeY, 'float32', grid.width * (grid.height + 1)],
      ['parameters', captured.parameters, 'float32', GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH],
      ['output.mass', output.mass, 'float32', cellCount],
      ['output.concentration', output.concentration, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ...WORD_STATUS_FIELDS.map(key => [`output.status.${key}`, status[key], 'uint32', 1] as const),
      ['output.status.simulatedTime', status.simulatedTime, 'float32', 1],
      ...TRACER_MASS_BALANCE_FIELDS.map(
        key => [`output.status.massBalance.${key}`, status.massBalance[key], 'float32', 1] as const
      )
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
      graphOwner ??= view.buffer.graph;
      validateRequirement(
        id,
        view.buffer.graph === graphOwner,
        `${name} must belong to the same graph as depth`
      );
      if (name.startsWith('output.')) outputViews[name] = view;
    }
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    const publicationGroups = [
      ['output.mass', 'output.concentration', 'output.validity'],
      [
        'output.status.boundViolationCount',
        ...TRACER_MASS_BALANCE_FIELDS.map(key => `output.status.massBalance.${key}`)
      ],
      COMPLETION_STATUS_FIELDS.map(key => `output.status.${key}`)
    ];
    for (const names of publicationGroups) {
      validateDisjointWritableViews(
        id,
        Object.fromEntries(names.map(name => [name, outputViews[name]])),
        {strictAlignedBindings: true}
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    this.id = id;
    this.props = {...captured, grid, cellSizeMode, boundary, scheme, carrier, depth, output};
    this.bindingViews = {...inputViews, ...outputViews};

    // Eight ledger reductions plus the stability reduction, each with a hierarchical tree and finalizer.
    this.estimatedCommandNodeCount =
      10 + 2 * captured.maximumIterations + 9 * getSurfaceRunoffReductionShapes(cellCount).length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.bindingViews));
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return getTracerTransportNodes(graph, this.id, this.props);
  }
}
