// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import type {AnalysisValidationIdentity} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {createParticleFootprintNodes} from './particle-footprint-nodes';
import {
  captureParticleFootprintComposition,
  getParticleFootprintCompositionRowCount,
  type GPUParticleFootprintCompositionOutput
} from './particle-footprint-composition';
import {
  captureParticleFootprintOriginAttribution,
  captureParticleFootprintOriginOutput,
  getParticleFootprintOriginAccumulatorLength,
  type GPUParticleFootprintOriginAttribution,
  type GPUParticleFootprintOriginOutput
} from './particle-footprint-origin-attribution';
import {PARTICLE_FOOTPRINT_ORIGIN_NODE_COUNT} from './particle-footprint-origin-nodes';
import {
  getParticleFootprintInverseAxes,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_VELOCITY_ROWS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
  PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER,
  PARTICLE_FOOTPRINT_OPERATION,
  validateParticleFootprintSliceSpacing
} from './particle-footprint-parameters';

/** Two aligned planar velocity components in grid CRS units per temporal tick. */
export type GPUParticleFootprintVelocitySlice = {
  horizontal: GPURasterBufferBand<'float32'>;
  vertical: GPURasterBufferBand<'float32'>;
};

/** Deterministic particle placement at receptor cell centers. */
export type GPUParticleFootprintRelease =
  | {
      kind: 'cells';
      /** One row-major cell index per particle, in release order. Repeats give a cell more weight. */
      receptorCells: GraphDataView<'uint32'>;
    }
  | {
      kind: 'mask';
      /** One flag per cell. Nonzero selects a receptor. */
      mask: GraphDataView<'uint32'>;
      /** Requested number of particles, assigned cyclically to the selected cells in row-major order. */
      particleCount: number;
    };

/** Caller-owned, one-row uint32 status views. */
export type GPUParticleFootprintStatus = Required<
  GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUApproximationStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
> & {
  /** Actual releases. An in-range seed counts even when it starts on missing velocity. */
  particleCount: GPUStatusScalar;
  /** Particles whose chord heads out of the raster without first hitting unsupported velocity. */
  escapedCount: GPUStatusScalar;
  /** Maximum number of attempted steps by any one particle. Zero when no particle took a step. */
  stepCount: GPUStatusScalar;
};

/** Caller-owned outputs, one row per grid cell unless otherwise specified. */
export type GPUParticleFootprintOutput = {
  /** Total particle-time per cell in temporal ticks across all releases. */
  dwellTime: GraphDataView<'float32'>;
  /** Number of supported sample instants per cell, divided by actual releases. */
  visitDensity: GraphDataView<'float32'>;
  /** Dwell time divided by actual releases, in ticks per unit release. */
  sensitivity: GraphDataView<'float32'>;
  /** First entry along a resolved numerical chord, or initial seed time, in ticks. NaN if untouched. */
  firstArrivalTime?: GraphDataView<'float32'>;
  /** Opt in to bounded flow-map composition and its per-release diagnostics. */
  composition?: GPUParticleFootprintCompositionOutput;
  /**
   * `invalidCount` counts out-of-range seeds and trajectories stopped by unusable velocity
   * at a sample or within a chord's interpolation stencil.
   * `unresolvedCount` counts trajectories stopped by the cell traversal bound. It can also
   * include an escaping particle when the unreported part of its chord reaches the boundary,
   * or a composed particle whose validated chord could not be replayed.
   * `complete` is one when at least one release reached the requested horizon or exited normally,
   * with zero invalidCount and zero unresolvedCount over all releases. With composition, it
   * accounts for in-budget paths and resolved direct fallbacks.
   * `approximation` is one for midpoint integration and the piecewise-linear trajectory.
   */
  status: GPUParticleFootprintStatus;
  /** Optional transition counts and endpoint labels. Supply originAttribution inputs as well. */
  originAttribution?: GPUParticleFootprintOriginOutput;
};

/** Properties for {@link GPUParticleFootprint}. */
export type GPUParticleFootprintProps = {
  id?: string;
  /** Planar only. Velocities must use the CRS units and axes of the encoding's grid. */
  spatialContext?: GPUSpatialContext;
  /** Initial numeric regular axis with float32-relative encoding. Pack the spacing for each encoding. */
  temporalContext: GPUTemporalContext;
  /** Grid shape and initial affine. Pack the authoritative affine for each encoding. */
  grid: GPURasterMetadata;
  /** One steady field or regularly spaced fields ordered oldest to newest. */
  velocitySlices: readonly GPUParticleFootprintVelocitySlice[];
  release: GPUParticleFootprintRelease;
  /** Fixed backward integration horizon in time steps, including zero. */
  maximumSteps: number;
  /** Per-frame values from `getGPUParticleFootprintParameterValues` or, with composition,
   * `getGPUParticleFootprintCompositionParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Optional categorical attribution on the same grid and affine as the velocity bands. */
  originAttribution?: GPUParticleFootprintOriginAttribution;
  output: GPUParticleFootprintOutput;
};

const STATUS_FIELDS = [
  'particleCount',
  'escapedCount',
  'invalidCount',
  'stepCount',
  'unresolvedCount',
  'complete',
  'approximation'
] as const satisfies readonly (keyof GPUParticleFootprintStatus)[];

// The published packed compaction uses a bounded hierarchical scan. At most two recursive
// levels above the base for our field-row limit; sixteen nodes cover normalization, scan,
// scatter and the cell-ID pass, including future differences in scan scheduling.
const MASK_COMPACTION_NODE_ALLOWANCE = 16;

// One storage word per explicitly seeded release on a core device. Apply the same cap to masks.
const MAXIMUM_PARTICLE_COUNT = getCoreBindingElementLimit(4);
// Counts and two dwell words occupy three words per cell. First entry adds a fourth word.
const MAXIMUM_ACCUMULATOR_CELL_COUNT = getCoreBindingElementLimit(12);
const MAXIMUM_FIRST_ARRIVAL_CELL_COUNT = getCoreBindingElementLimit(16);

function captureVelocityBand(
  label: AnalysisValidationIdentity,
  name: string,
  band: GPURasterBufferBand<'float32'>
) {
  validateRequirement(
    label,
    band && typeof band === 'object',
    `${name} must be a named float32 buffer raster band`
  );
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'validity',
    'noDataValue',
    'offset',
    'scale',
    'storage'
  ]);
  validateRequirement(
    label,
    Boolean(captured.id) && captured.format === 'float32' && captured.storage?.kind === 'buffer',
    `${name} must be a named float32 buffer raster band`
  );
  return Object.freeze({
    ...captured,
    storage: captureConstructionFields(captured.storage, ['kind', 'values'])
  });
}

/**
 * Backward receptor footprint on a planar raster. Integrates the negated, deterministic velocity
 * as field time decreases, with the particle-advection family's midpoint (RK2) convention and
 * shared center-based bilinear sampler. This reverses the exact deterministic flow in the
 * continuous limit. The published luma.gl tracers are forward-only (LM-09).
 *
 * Visit density samples the supported release and landings. Dwell and first arrival trace
 * the straight numerical chords between them, including transit cells. A chord clips at the
 * raster edge. If the midpoint predictor crosses the edge before a midpoint velocity can be
 * sampled, the start velocity determines the predictor chord. An unsupported midpoint prevents
 * a corrected chord from being formed. A formed chord deposits only the prefix with usable
 * spatial and temporal interpolation support. At most 256 positive-length cell intervals are
 * resolved per step, with unresolved prefixes reported in status. Dwell and entry use 1/65536
 * of a step as their time quantum.
 * Integer atomics are order independent and cannot overflow under the declared visit budget.
 *
 * Supplying `output.composition` builds one backward map per step at the grid's cell centers.
 * Queries compose bilinearly interpolated displacements and their Jacobians. The maximum
 * position discrepancy over the numerical chords is estimated against direct RK2 in pixel
 * coordinates. The budget includes terminal float32 rounding, which must keep the reported
 * position in its endpoint cell. The Jacobian and per-cell statistics have no separate error
 * guarantee. A query that fails these position checks, encounters unusable support or exits
 * the grid runs the direct route from its seed.
 *
 * Sensitivity is average residence time per release. It estimates the response of a conservative
 * tracer to a source expressed as a mixing-ratio rate. Domain exits contribute no subsequent
 * time. The model follows deterministic advection without diffusion or decay.
 *
 * When attribution is enabled, each in-grid release contributes one transition, one unknown or
 * one resolved exit. Categorical labels are read in the cell containing the release or the
 * accepted horizon endpoint, including the seed for a usable zero-step trajectory. Cells are
 * half-open towards increasing column and row indices. No-data or incomplete traces produce
 * unknowns, and a resolved raster exit takes precedence over missing labels. Invalid seed
 * indices and empty masks produce no release. Attribution counts particles with unit weight.
 *
 * Per-frame: contents of velocity bands, validity and release views, the raster affine,
 * release time, step duration, slice spacing and optional error budget packed into the parameter
 * view, and contents of the region label and label validity views.
 * Compile-time: grid shape, spatial and temporal interpretation, slice count and band metadata, release
 * mode and capacity, maximumSteps, region count, view layouts and which optional ports exist.
 */
export class GPUParticleFootprint implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUParticleFootprintProps>;
  private readonly particleCount: number;
  private readonly cellCount: number;
  private readonly inputs: readonly GraphDataView[];
  private readonly outputs: readonly GraphDataView[];

  constructor(inputProps: GPUParticleFootprintProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'temporalContext',
      'velocitySlices',
      'release',
      'maximumSteps',
      'parameters',
      'originAttribution',
      'output'
    ]);
    const id = captured.id ?? 'particle-footprint';
    const label = {id, contributor: PARTICLE_FOOTPRINT_OPERATION};
    const spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext
    );
    validateRequirement(
      label,
      captured.temporalContext && typeof captured.temporalContext === 'object',
      'temporalContext must describe a fixed regular float32-relative axis'
    );
    const temporal = captureConstructionFields(captured.temporalContext, [
      'unit',
      'epoch',
      'encoding',
      'timeZone',
      'axis'
    ]);
    const temporalAxis = temporal.axis;
    const axisKind = temporalAxis?.kind;
    const axis =
      axisKind === 'regular' ? {kind: axisKind, step: temporalAxis.step} : {kind: axisKind};
    const temporalContext = resolveGPUTemporalContext(
      `${id} temporalContext`,
      Object.freeze({...temporal, axis: Object.freeze(axis)}),
      {encodings: ['float32-relative'], axisKinds: ['regular']}
    );
    validateRequirement(
      label,
      temporalContext.axis.kind === 'regular' && typeof temporalContext.axis.step === 'number',
      'temporalContext.axis.step must be a fixed numeric interval'
    );
    validateRequirement(
      label,
      captured.grid && Array.isArray(captured.grid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(captured.grid);
    validateCapacity(label, 'grid.width', grid.width, 1, GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS);
    validateCapacity(
      label,
      'grid.height',
      grid.height,
      1,
      GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS
    );
    const cellCount = grid.width * grid.height;
    validateRequirement(
      label,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    getParticleFootprintInverseAxes(label, grid.affine);
    validateRequirement(
      label,
      Array.isArray(captured.velocitySlices),
      'velocitySlices must be an array of raster velocity slices'
    );
    const slices = Array.from(captured.velocitySlices);
    validateCapacity(
      label,
      'velocitySlices.length',
      slices.length,
      1,
      GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES
    );
    validateMaximumCount(
      label,
      'grid cell count * velocitySlices.length',
      cellCount * slices.length,
      GPU_PARTICLE_FOOTPRINT_MAXIMUM_VELOCITY_ROWS
    );
    validateParticleFootprintSliceSpacing(
      label,
      'temporalContext.axis.step',
      temporalContext.axis.step,
      slices.length
    );
    validateMaximumCount(
      label,
      'grid cell count for dwell accumulators',
      cellCount,
      MAXIMUM_ACCUMULATOR_CELL_COUNT
    );
    const inputs: GraphDataView[] = [];
    const velocitySlices = Object.freeze(
      slices.map((slice, sliceIndex) => {
        const name = `velocitySlices[${sliceIndex}]`;
        validateRequirement(
          label,
          slice && typeof slice === 'object',
          `${name} must contain horizontal and vertical bands`
        );
        const capturedSlice = captureConstructionFields(slice, ['horizontal', 'vertical']);
        const horizontal = captureVelocityBand(
          label,
          `${name}.horizontal`,
          capturedSlice.horizontal
        );
        const vertical = captureVelocityBand(label, `${name}.vertical`, capturedSlice.vertical);
        for (const [component, band] of [
          ['horizontal', horizontal],
          ['vertical', vertical]
        ] as const) {
          const bandName = `${name}.${component}`;
          validateRequirement(
            label,
            Number.isFinite(Math.fround(band.scale ?? 1)) &&
              Number.isFinite(Math.fround(band.offset ?? 0)),
            `${bandName}.scale and offset must be finite in float32`
          );
          validateRequirement(
            label,
            band.noDataValue === undefined ||
              Number.isNaN(band.noDataValue) ||
              Number.isFinite(Math.fround(band.noDataValue)),
            `${bandName}.noDataValue must be NaN or finite in float32`
          );
          validateSinglePackedView(
            band.storage.values,
            ['float32'],
            label,
            `${bandName}.storage.values`
          );
          validateViewLength(label, `${bandName}.storage.values`, band.storage.values, cellCount);
          inputs.push(band.storage.values);
          if (band.validity) {
            validateSinglePackedView(band.validity, ['uint32'], label, `${bandName}.validity`);
            validateViewLength(label, `${bandName}.validity`, band.validity, cellCount);
            inputs.push(band.validity);
          }
        }
        return Object.freeze({horizontal, vertical});
      })
    );
    const kind = captured.release?.kind;
    validateRequirement(
      label,
      kind === 'cells' || kind === 'mask',
      'release.kind must be cells or mask'
    );
    const release: GPUParticleFootprintRelease =
      kind === 'cells'
        ? Object.freeze({kind, ...captureConstructionFields(captured.release, ['receptorCells'])})
        : Object.freeze({
            kind,
            ...captureConstructionFields(captured.release, ['mask', 'particleCount'])
          });
    const releaseView = release.kind === 'cells' ? release.receptorCells : release.mask;
    const releaseName = release.kind === 'cells' ? 'release.receptorCells' : 'release.mask';
    validateSinglePackedView(releaseView, ['uint32'], label, releaseName);
    if (release.kind === 'mask') validateViewLength(label, releaseName, release.mask, cellCount);
    const particleCount =
      release.kind === 'cells' ? release.receptorCells.length : release.particleCount;
    validateCapacity(
      label,
      release.kind === 'cells' ? 'release.receptorCells.length' : 'release.particleCount',
      particleCount,
      1,
      MAXIMUM_PARTICLE_COUNT
    );
    validateCapacity(
      label,
      'maximumSteps',
      captured.maximumSteps,
      0,
      GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS
    );
    validateMaximumCount(
      label,
      'release particle count * (maximumSteps + 1)',
      particleCount * (captured.maximumSteps + 1),
      GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS
    );
    validateSinglePackedView(captured.parameters, ['float32'], label, 'parameters');
    validateRequirement(
      label,
      captured.parameters.length >= GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
      `parameters must hold at least ${GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH} float32 rows`
    );
    inputs.push(releaseView, captured.parameters);

    validateRequirement(
      label,
      captured.output && typeof captured.output === 'object',
      'output must contain caller-owned footprint destinations'
    );
    const capturedOutput = captureConstructionFields(captured.output, [
      'dwellTime',
      'visitDensity',
      'sensitivity',
      'firstArrivalTime',
      'composition',
      'status',
      'originAttribution'
    ]);
    validateRequirement(
      label,
      (captured.originAttribution === undefined) ===
        (capturedOutput.originAttribution === undefined),
      'originAttribution and output.originAttribution must be supplied together'
    );
    const originAttribution =
      captured.originAttribution === undefined
        ? undefined
        : captureParticleFootprintOriginAttribution(label, captured.originAttribution, cellCount);
    const originOutput =
      originAttribution && capturedOutput.originAttribution !== undefined
        ? captureParticleFootprintOriginOutput(
            label,
            capturedOutput.originAttribution,
            originAttribution.regionCount,
            particleCount
          )
        : undefined;
    if (originAttribution) {
      const {storage, validity} = originAttribution.regionLabels;
      inputs.push(storage.values);
      if (validity) inputs.push(validity);
    }
    validateRequirement(
      label,
      capturedOutput.status && typeof capturedOutput.status === 'object',
      'output.status must contain the named one-row uint32 destinations'
    );
    validateWritableStatusFields(label, capturedOutput.status, STATUS_FIELDS);
    const status = captureConstructionFields(capturedOutput.status, STATUS_FIELDS);
    const composition =
      capturedOutput.composition === undefined
        ? undefined
        : captureParticleFootprintComposition(
            label,
            capturedOutput.composition,
            captured.parameters,
            particleCount,
            cellCount * captured.maximumSteps
          );
    const output = Object.freeze({
      ...capturedOutput,
      status,
      originAttribution: originOutput?.output,
      composition: composition?.output
    });
    if (output.firstArrivalTime) {
      validateMaximumCount(
        label,
        'grid cell count with output.firstArrivalTime',
        cellCount,
        MAXIMUM_FIRST_ARRIVAL_CELL_COUNT
      );
    }
    const mapOutputs: Record<string, GraphDataView> = {};
    for (const field of ['dwellTime', 'visitDensity', 'sensitivity', 'firstArrivalTime'] as const) {
      const view = output[field];
      if (view === undefined && field === 'firstArrivalTime') continue;
      const name = `output.${field}`;
      validateSinglePackedView(view!, ['float32'], label, name);
      validateViewLength(label, name, view!, cellCount);
      mapOutputs[name] = view!;
    }
    const statusOutputs: Record<string, GraphDataView> = {};
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      const view = status[field];
      validateSinglePackedView(view, ['uint32'], label, name);
      validateViewLength(label, name, view, 1);
      statusOutputs[name] = view;
    }
    const namedOutputs: Record<string, GraphDataView> = {
      ...mapOutputs,
      ...statusOutputs,
      ...originOutput?.publishOutputs,
      ...composition?.views
    };
    const originRegionId = originOutput?.output.originRegionId;
    if (originRegionId) namedOutputs['output.originAttribution.originRegionId'] = originRegionId;
    validateGraphOutputsDisjointFromInputs(id, namedOutputs, inputs);
    validateDisjointWritableViews(id, namedOutputs, {separateDispatches: true});
    validateDisjointWritableViews(id, mapOutputs);
    validateDisjointWritableViews(id, statusOutputs);
    if (composition) validateDisjointWritableViews(id, composition.views);
    if (originOutput) {
      validateDisjointWritableViews(id, originOutput.publishOutputs);
      validateWritableBuffersDisjointFromReadOnly(label, originOutput.publishOutputs, {
        'output.status.complete': status.complete
      });
    }

    this.id = id;
    this.cellCount = cellCount;
    this.particleCount = particleCount;
    this.inputs = inputs;
    this.outputs = Object.values(namedOutputs);
    this.props = Object.freeze({
      ...captured,
      grid,
      spatialContext,
      temporalContext,
      velocitySlices,
      release,
      originAttribution,
      output
    });
    this.estimatedCommandNodeCount =
      4 +
      slices.length +
      (composition ? 1 + Number(captured.maximumSteps > 0) : 0) +
      (release.kind === 'mask' ? MASK_COMPACTION_NODE_ALLOWANCE : 0) +
      (originAttribution ? PARTICLE_FOOTPRINT_ORIGIN_NODE_COUNT : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, particleCount} = this;
    const views = [...this.inputs, ...this.outputs];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      'packed velocity slices': cellCount * props.velocitySlices.length * 8,
      'visit and dwell accumulators': cellCount * (props.output.firstArrivalTime ? 16 : 12),
      'mask compaction view': props.release.kind === 'mask' ? cellCount * 4 : 0,
      'particle counters':
        4 *
        (PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER +
          Number(Boolean(props.output.composition))),
      ...(props.output.composition
        ? {
            'short maps and composition diagnostics':
              8 *
              getParticleFootprintCompositionRowCount(particleCount, cellCount * props.maximumSteps)
          }
        : {}),
      ...(props.originAttribution
        ? {
            'particle endpoints': particleCount * 4,
            'origin transition counts':
              getParticleFootprintOriginAccumulatorLength(props.originAttribution.regionCount) * 4
          }
        : {})
    });
    return createParticleFootprintNodes(graph, id, props, particleCount);
  }
}
