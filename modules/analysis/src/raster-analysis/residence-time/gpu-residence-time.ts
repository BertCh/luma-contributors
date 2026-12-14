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
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {isKnownVortexAngularCRS} from '../lagrangian-vortex/lagrangian-vortex-parameters';
import {snapshotRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {validateSpectralPoissonPlanarCRS} from '../spectral-poisson/spectral-poisson-parameters';
import {
  getResidenceTimeWGSL,
  RESIDENCE_TIME_INTEGRATE_BODY,
  RESIDENCE_TIME_PACK_FRAME_BODY,
  RESIDENCE_TIME_PREPARE_VELOCITY_BODY,
  RESIDENCE_TIME_PUBLISH_BODY,
  RESIDENCE_TIME_PUBLISH_ORIGIN_BODY
} from './residence-time-kernels';
import {
  getResidenceTimeInverseAffine,
  GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from './residence-time-parameters';

const OPERATION = 'GPUResidenceTime';
const INVERSE_AFFINE_LENGTH = 4;
const FRAME_PARAMETER_LENGTH = GPU_RESIDENCE_TIME_PARAMETER_LENGTH + INVERSE_AFFINE_LENGTH;
const SUPPORTED_STATUS_FIELDS = [
  'iterationCount',
  'iterationLimitReached',
  'approximation'
] as const;
const TEMPORAL_SUPPORT = {
  encodings: ['float32-relative']
} as const satisfies GPUTemporalContextSupport;

/** Shared-grid velocity samples. Each packed pair is a planar world vector per temporal tick. */
export type GPUResidenceTimeVelocitySlice = {
  values: GraphDataView<'float32x2'>;
  /** Optional validity, zero invalidates both components at that cell. */
  validity?: GraphDataView<'uint32'>;
};

/** Caller-owned row-major result columns. Each accepts at least grid.width * grid.height rows. */
export type GPUResidenceTimeOutput = {
  /** First exit duration, or the measured inside prefix if no exit was found. */
  residenceTime: GraphDataView<'float32'>;
  /** Sum of durations inside the ROI over the measured prefix, including after re-entry. */
  exposureTime: GraphDataView<'float32'>;
  /** 1 for a usable result; 0 for cells without a seed or whose trajectory could not be evaluated. */
  validity: GraphDataView<'uint32'>;
  /** 1 when the measured observation ends inside without a first exit or unresolved event. */
  censored: GraphDataView<'uint32'>;
  /** 1 when the cell visit cap or crossing resolution stopped traversal. The measured prefix is usable. */
  traversalLimitReached: GraphDataView<'uint32'>;
  /** First labelled cell visited backward, or 0xffffffff. Requires sourceRegions. */
  originRegionId?: GraphDataView<'uint32'>;
  status: GPUApproximationStatusPort & {
    /** Accepted RK4 advances per cell. Each slice-induced split consumes its own iteration. */
    iterationCount: GraphDataView<'uint32'>;
    /** 1 for a cell whose valid trajectory used its budget before the horizon or field exit. */
    iterationLimitReached: GraphDataView<'uint32'>;
  };
};

/** Inputs and destinations of {@link GPUResidenceTime}. All rasters share the supplied grid. */
export type GPUResidenceTimeProps = {
  /** Graph node prefix. Defaults to 'residence-time'. */
  id?: string;
  /** Area-pixel grid. Signed, rotated and sheared planar affines are supported. */
  grid: GPURasterMetadata;
  /** Native planar coordinates by default. Velocities use the grid's world unit. */
  spatialContext?: GPUSpatialContext;
  /** Declares the velocity denominator and the units of all times. Accepts float32-relative. */
  temporalContext: GPUTemporalContext;
  /** Valid nonzero cells seed particles and define the region of interest. */
  mask: GPURasterBufferBand<'uint32'>;
  /** First slice, or the steady field when velocitiesEnd is omitted. */
  velocitiesStart: GPUResidenceTimeVelocitySlice;
  /** Optional second slice for time interpolation on the same grid. */
  velocitiesEnd?: GPUResidenceTimeVelocitySlice;
  /** Optional labels for backward attribution. The sentinel 0xffffffff marks an unlabelled cell. */
  sourceRegions?: GPURasterBufferBand<'uint32'>;
  /** Fixed cap per particle, between zero and GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS. */
  maximumIterations: number;
  /** Timing record from getGPUResidenceTimeParameterValues in a GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  output: GPUResidenceTimeOutput;
};

/**
 * Integrates one particle from each valid ROI cell center with signed, fixed-step RK4. Spatial
 * bilinear interpolation samples cell centers. Two time slices blend linearly and hold their
 * endpoint velocities outside the interval. One slice is steady. Each nominal step is split at
 * slice timestamps and the horizon in either direction. Each RK4 advance consumes one iteration.
 *
 * Raster traversal follows a cubic path built from the four RK4 stages. It counts cell visits
 * with positive duration, including at step joins, and skips isolated boundary or corner
 * contacts. Leaving the field ends observation. RK4 stage sampling extends its edge velocities
 * and retries with a shorter trial if an exterior stage is unusable. Each contributing slice
 * requires a valid full bilinear stencil, including zero-weight corners. An unusable in-field
 * stencil, unknown mask cell or numerical failure yields NaN times and a
 * missing origin. A traversal limit instead preserves the first exit, measured exposure and
 * first origin available in the prefix. A source label at release is eligible at time zero.
 *
 * Compile-time: ID, grid metadata, spatial and temporal context, maximumIterations, band metadata,
 * view layouts and which optional ports exist. Per-frame: view contents, including the signed
 * step, time horizon and slice times. The inverse linear affine is uploaded from the captured
 * grid. Translation cancels because the seeds, mask and velocity samples share the pixel lattice.
 * The graph declares at most eight commands. Particles advance independently and stop on the GPU
 * at a field exit, the horizon, an invalid sample or the fixed budget.
 */
export class GPUResidenceTime implements GPUCommandNodeProducer {
  readonly id: string;
  readonly cellCount: number;
  /** Exact number of graph nodes for the selected ports. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<
    Omit<GPUResidenceTimeProps, 'spatialContext' | 'temporalContext'>
  >;
  private readonly inverseAffine: Float32Array;

  constructor(inputProps: GPUResidenceTimeProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'temporalContext',
      'mask',
      'velocitiesStart',
      'velocitiesEnd',
      'sourceRegions',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'residence-time';
    const grid = snapshotRasterGrid(captured.grid);
    const inverseAffine = getResidenceTimeInverseAffine(id, grid);
    const cellCount = grid.width * grid.height;
    validateSpectralPoissonPlanarCRS(id, grid.coordinateReferenceSystem);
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
    validateRequirement(id, captured.temporalContext != null, 'temporalContext is required');
    resolveGPUTemporalContext(
      `${id} temporalContext`,
      captureConstructionFields(captured.temporalContext, [
        'axis',
        'encoding',
        'epoch',
        'unit',
        'timeZone'
      ]),
      TEMPORAL_SUPPORT
    );
    const mask = captureBand(id, 'mask', captured.mask, cellCount);
    const sourceRegions =
      captured.sourceRegions && captureBand(id, 'sourceRegions', captured.sourceRegions, cellCount);
    const velocitiesStart = captureVelocitySlice(
      id,
      'velocitiesStart',
      captured.velocitiesStart,
      cellCount
    );
    const velocitiesEnd =
      captured.velocitiesEnd &&
      captureVelocitySlice(id, 'velocitiesEnd', captured.velocitiesEnd, cellCount);
    const outputFields = captureConstructionFields(captured.output, [
      'residenceTime',
      'exposureTime',
      'validity',
      'censored',
      'traversalLimitReached',
      'originRegionId',
      'status'
    ]);
    const status = outputFields.status;
    validateRequirement(id, Boolean(status), 'output.status is required');
    validateStatusFields(
      id,
      status,
      SUPPORTED_STATUS_FIELDS,
      key =>
        `output.status.${String(key)} has no writer; supported fields are ${SUPPORTED_STATUS_FIELDS.join(', ')}`
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureConstructionFields(status, SUPPORTED_STATUS_FIELDS)
    });
    const approximation = output.status.approximation;
    if (approximation !== undefined) {
      validateSinglePackedView(approximation, ['uint32'], `${id} output.status.approximation`);
      validateViewLength(id, 'output.status.approximation', approximation, 1);
    }
    validateCapacity(
      id,
      'maximumIterations',
      captured.maximumIterations,
      0,
      GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS
    );
    validateRequirement(
      id,
      Boolean(sourceRegions) === Boolean(output.originRegionId),
      'sourceRegions and output.originRegionId must be supplied together'
    );
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_RESIDENCE_TIME_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_RESIDENCE_TIME_PARAMETER_LENGTH} float32 rows`
    );
    const publishBindings = getOutputBindings(output);
    const originBinding = getOriginBinding(output);
    for (const binding of [...publishBindings, ...(originBinding ? [originBinding] : [])]) {
      const name =
        binding.name === 'iterationCount' || binding.name === 'iterationLimitReached'
          ? `output.status.${binding.name}`
          : `output.${binding.name}`;
      validateSinglePackedView(
        binding.view,
        [binding.type === 'f32' ? 'float32' : 'uint32'],
        `${id} ${name}`
      );
      validateRequirement(
        id,
        binding.view.length >= cellCount,
        `${name} must contain at least ${cellCount} rows`
      );
    }

    const props = Object.freeze({
      grid,
      maximumIterations: captured.maximumIterations,
      parameters: captured.parameters,
      mask,
      sourceRegions,
      velocitiesStart,
      velocitiesEnd,
      output
    });
    const publishViews = publishBindings.map(binding => binding.view);
    const originViews = originBinding ? [originBinding.view] : [];
    const approximationViews = approximation ? [approximation] : [];
    validateRasterWritableDispatches(
      id,
      getInputViews(props).filter(view => view !== undefined),
      [...publishViews, ...originViews, ...approximationViews],
      [
        {inputs: [], outputs: publishViews},
        {inputs: [], outputs: originViews},
        {inputs: [], outputs: approximationViews}
      ]
    );
    this.estimatedCommandNodeCount =
      4 +
      Number(Boolean(velocitiesStart.validity)) +
      Number(Boolean(velocitiesEnd?.validity)) +
      Number(Boolean(originBinding)) +
      Number(Boolean(approximation));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.props = props;
    this.inverseAffine = Float32Array.from(inverseAffine);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, props} = this;
    const {grid, mask, sourceRegions, output} = props;
    const outputBindings = getOutputBindings(output);
    const originBinding = getOriginBinding(output);
    const approximation = output.status.approximation;
    const inputViews = getInputViews(props);
    const views = [
      ...inputViews,
      ...outputBindings.map(binding => binding.view),
      originBinding?.view,
      approximation
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      inverseAffine: this.inverseAffine.byteLength,
      frameParameters: FRAME_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT,
      trajectory: cellCount * 16,
      velocitiesStart: props.velocitiesStart.validity ? cellCount * 8 : 0,
      velocitiesEnd: props.velocitiesEnd?.validity ? cellCount * 8 : 0
    });

    const affine = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-inverse-affine`,
      this.inverseAffine
    );
    const frame = createTransientView(graph, `${id}-frame`, 'float32', FRAME_PARAMETER_LENGTH);
    const start = prepareVelocitySlice(graph, `${id}-start`, props.velocitiesStart, cellCount);
    const end =
      props.velocitiesEnd &&
      prepareVelocitySlice(graph, `${id}-end`, props.velocitiesEnd, cellCount);
    const trajectory = createTransientView(graph, `${id}-trajectory`, 'uint32x4', cellCount);
    return [
      ...affine.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-pack-frame`,
        operation: OPERATION,
        invocationCount: GPU_RESIDENCE_TIME_PARAMETER_LENGTH,
        bindings: [
          {name: 'timing', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'inverseAffine', view: affine.parameters, type: 'f32', access: 'read'},
          {name: 'parameters', view: frame, type: 'f32', access: 'read_write'}
        ],
        body: RESIDENCE_TIME_PACK_FRAME_BODY
      }),
      ...(start.node ? [start.node] : []),
      ...(end?.node ? [end.node] : []),
      createWGSLKernelNode(graph, {
        id: `${id}-integrate`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          {name: 'parameters', view: frame, type: 'f32', access: 'read'},
          {name: 'velocitiesStart', view: start.view, type: 'f32', access: 'read'},
          ...(end
            ? [{name: 'velocitiesEnd', view: end.view, type: 'f32', access: 'read'} as const]
            : []),
          ...getBandBindings('mask', mask),
          ...(sourceRegions
            ? getBandBindings('sourceRegions', sourceRegions, 'sourceValidity')
            : []),
          {name: 'trajectory', view: trajectory, type: 'u32', access: 'read_write'}
        ],
        declarations: getResidenceTimeWGSL({
          width: grid.width,
          height: grid.height,
          maximumIterations: props.maximumIterations,
          hasEndSlice: Boolean(end),
          maskNoDataValue: mask.noDataValue,
          hasMaskValidity: Boolean(mask.validity),
          hasSourceRegions: Boolean(sourceRegions),
          sourceNoDataValue: sourceRegions?.noDataValue,
          hasSourceValidity: Boolean(sourceRegions?.validity)
        }),
        body: RESIDENCE_TIME_INTEGRATE_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          {name: 'trajectory', view: trajectory, type: 'u32', access: 'read'},
          ...outputBindings
        ],
        body: RESIDENCE_TIME_PUBLISH_BODY
      }),
      ...(originBinding
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-publish-origin`,
              operation: OPERATION,
              invocationCount: cellCount,
              bindings: [
                {name: 'trajectory', view: trajectory, type: 'u32', access: 'read'},
                originBinding
              ],
              body: RESIDENCE_TIME_PUBLISH_ORIGIN_BODY
            })
          ]
        : []),
      ...(approximation
        ? [
            createFillNode(graph, {
              id: `${id}-publish-approximation`,
              operation: OPERATION,
              view: approximation,
              type: 'u32',
              value: '1u'
            })
          ]
        : [])
    ];
  }
}

function captureBand(
  id: string,
  name: string,
  input: GPURasterBufferBand<'uint32'>,
  cellCount: number
): GPURasterBufferBand<'uint32'> {
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    id,
    band.format === 'uint32' && storage.kind === 'buffer',
    `${name} must be a uint32 buffer band`
  );
  validateRequirement(
    id,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
    `${name}.scale and ${name}.offset must be 1 and 0`
  );
  if (band.noDataValue !== undefined) {
    validateCapacity(id, `${name}.noDataValue`, band.noDataValue, 0);
  }
  validateRasterView(id, `${name}.storage.values`, storage.values, 'uint32', cellCount);
  if (band.validity) validateRasterView(id, `${name}.validity`, band.validity, 'uint32', cellCount);
  return Object.freeze({...band, storage});
}

function captureVelocitySlice(
  id: string,
  name: string,
  input: GPUResidenceTimeVelocitySlice,
  cellCount: number
): Readonly<GPUResidenceTimeVelocitySlice> {
  const slice = captureConstructionFields(input, ['values', 'validity']);
  validateRasterView(id, `${name}.values`, slice.values, 'float32x2', cellCount);
  if (slice.validity)
    validateRasterView(id, `${name}.validity`, slice.validity, 'uint32', cellCount);
  return slice;
}

function validateRasterView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'uint32' | 'float32x2',
  cellCount: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, cellCount);
}

function getInputViews(
  props: Pick<
    GPUResidenceTimeProps,
    'parameters' | 'mask' | 'velocitiesStart' | 'velocitiesEnd' | 'sourceRegions'
  >
): (GraphDataView | undefined)[] {
  return [
    props.parameters,
    props.mask.storage.values,
    props.mask.validity,
    props.velocitiesStart.values,
    props.velocitiesStart.validity,
    props.velocitiesEnd?.values,
    props.velocitiesEnd?.validity,
    props.sourceRegions?.storage.values,
    props.sourceRegions?.validity
  ];
}

function getBandBindings(
  name: string,
  band: GPURasterBufferBand<'uint32'>,
  validityName = 'maskValidity'
): WGSLKernelBinding[] {
  return [
    {name, view: band.storage.values, type: 'u32', access: 'read'},
    ...(band.validity
      ? [{name: validityName, view: band.validity, type: 'u32', access: 'read'} as const]
      : [])
  ];
}

function getOutputBindings(output: GPUResidenceTimeOutput): WGSLKernelBinding[] {
  return [
    {name: 'residenceTime', view: output.residenceTime, type: 'f32', access: 'read_write'},
    {name: 'exposureTime', view: output.exposureTime, type: 'f32', access: 'read_write'},
    {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
    {name: 'censored', view: output.censored, type: 'u32', access: 'read_write'},
    {name: 'iterationCount', view: output.status.iterationCount, type: 'u32', access: 'read_write'},
    {
      name: 'iterationLimitReached',
      view: output.status.iterationLimitReached,
      type: 'u32',
      access: 'read_write'
    },
    {
      name: 'traversalLimitReached',
      view: output.traversalLimitReached,
      type: 'u32',
      access: 'read_write'
    }
  ];
}

function getOriginBinding(output: GPUResidenceTimeOutput): WGSLKernelBinding | undefined {
  return (
    output.originRegionId && {
      name: 'originRegionId',
      view: output.originRegionId,
      type: 'u32',
      access: 'read_write'
    }
  );
}

function prepareVelocitySlice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  slice: GPUResidenceTimeVelocitySlice,
  cellCount: number
): {view: GraphDataView<'float32x2'>; node?: GPUCommandNode<Parameters>} {
  if (!slice.validity) return {view: slice.values};
  const view = createTransientView(graph, `${id}-velocity`, 'float32x2', cellCount);
  return {
    view,
    node: createWGSLKernelNode(graph, {
      id: `${id}-prepare-velocity`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        {name: 'sourceVelocity', view: slice.values, type: 'f32', access: 'read'},
        {name: 'sourceValidity', view: slice.validity, type: 'u32', access: 'read'},
        {name: 'preparedVelocity', view, type: 'f32', access: 'read_write'}
      ],
      declarations: GET_NAN_WGSL,
      body: RESIDENCE_TIME_PREPARE_VELOCITY_BODY
    })
  };
}
