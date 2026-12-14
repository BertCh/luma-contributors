// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateDisjointWritableViews,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUOverflowStatusPort,
  type GPUIterationStatusPort
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateStatusFields} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../raster-band-utils';
import {getWaveBoundaryCellCount} from './wave-refraction-boundary';
import {createWaveRefractionNodes} from './wave-refraction-kernels';
import {
  getWaveRefractionRaysPerBin,
  GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS,
  GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  WAVE_REFRACTION_ID,
  WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH,
  WAVE_REFRACTION_STEPS_PER_COORDINATE,
  validateWaveRefractionGrid,
  validateWaveRefractionGridDimensions
} from './wave-refraction-parameters';

/**
 * Most rays per cell across the incoming front. Eight already puts the ray-density estimate well
 * under the error of the bathymetry; more only multiplies the dispatch.
 */
export const GPU_WAVE_REFRACTION_MAXIMUM_RAYS_PER_CELL = 8;

/**
 * Largest step capacity of one ray. Each ray is one invocation, so this bounds the longest loop a
 * single invocation runs.
 */
export const GPU_WAVE_REFRACTION_MAXIMUM_STEPS = 65536;

const DEFAULT_RAYS_PER_CELL = 2;
const WAVE_REFRACTION_STATUS_FIELDS = [
  'converged',
  'iterationLimitReached',
  'overflow',
  'inputIncomplete'
] as const;
const WAVE_REFRACTION_OUTPUT_FIELDS = [
  'energyRatio',
  'direction',
  'rayDensity',
  'boundaryShare',
  'arrivalTime',
  'validity',
  'status'
] as const;

/** Status of {@link GPUWaveRefraction}. */
export type GPUWaveRefractionStatus = Pick<
  GPUIterationStatusPort,
  'converged' | 'iterationLimitReached'
> & {
  /** One if an extended deposit exceeded the energy-to-density cap beyond float32 roundoff. */
  overflow?: GPUOverflowStatusPort['overflow'];
  /** One if the packed counts disagree with the compiled counts of an extended solve. */
  inputIncomplete?: GraphDataView<'uint32'>;
};

/** Packed per-cell inputs for the varying open boundary of one wave train. */
export type GPUWaveRefractionBoundary = {
  /** Energy relative to the train's reference energy, in perimeter order. */
  energyRatio: GraphDataView<'float32'>;
  /** Direction the waves come from, clockwise from grid north in degrees, in perimeter order. */
  directionFromDegrees: GraphDataView<'float32'>;
};

/** Caller-owned packed row-major raster views of {@link GPUWaveRefraction}. */
export type GPUWaveRefractionOutput = {
  /**
   * Local wave energy over the train's reference energy, the square of the height ratio, with
   * shoaling and refraction. Zero on dry cells and where no ray arrives.
   */
  energyRatio: GraphDataView<'float32'>;
  /**
   * Energy-weighted mean of the unit directions of travel, in grid axes `[column, row]`. Its
   * length is the directional concentration: one where all the energy travels one way, shorter
   * where rays of different directions meet. Zero where no ray arrives.
   */
  direction?: GraphDataView<'float32x2'>;
  /**
   * Ray density relative to the incoming front, the square of the refraction coefficient: above
   * one where rays converge and below one where they spread.
   */
  rayDensity?: GraphDataView<'float32'>;
  /**
   * Share of the local energy, 0 to 1, that entered through open-boundary cells shallower than
   * `deepWaterDepth`. With a uniform boundary, a high share marks cells sensitive to the
   * assumption that a ray starts with its offshore direction.
   */
  boundaryShare?: GraphDataView<'float32'>;
  /**
   * Travel time of a wave crest, in seconds, along the rays of the direction bin nearest the
   * mean direction, at the period bin nearest the spectral peak. Time starts when the crest of a
   * deep-water plane wave reaches the first grid corner (uniform launch) or at each ray's
   * entry point (varying boundary). Where rays cross it is the earliest. Crests move at the
   * phase speed; the energy of a newly arriving swell moves at the group speed and takes up to
   * twice as long. NaN on dry cells and where no ray of that bin arrives.
   */
  arrivalTime?: GraphDataView<'float32'>;
  /** One on wet cells with elevation (depth above `minimumDepth`), zero elsewhere. */
  validity: GraphDataView<'uint32'>;
  /**
   * `iterationLimitReached` is one when any ray used its whole step capacity, and `converged` is
   * one when none did. The fields hold what the rays deposited either way.
   */
  status?: GPUWaveRefractionStatus;
};

/** Properties for {@link GPUWaveRefraction}. */
export type GPUWaveRefractionProps = {
  /** Node and resource prefix. Defaults to `'wave-refraction'`. */
  id?: string;
  /**
   * Raster grid in metres: axis aligned, square cells, columns advancing east, at least two cells
   * on each axis. Only `'uniform'` cell sizes are supported; on a Web Mercator tile grid supply
   * the ground cell size at the latitude of the area.
   */
  grid: GPURasterMetadata;
  /**
   * Bed elevation in metres, positive up, in the datum of `waterLevel`. A packed float32 buffer
   * band with identity calibration; validity and NaN mark cells without data, which are dry.
   */
  elevation: GPURasterBand;
  /** Packed float32 parameters from `getGPUWaveRefractionParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Optional boundary views in the order given by `getWaveBoundaryCellIndices`. */
  boundary?: GPUWaveRefractionBoundary;
  /** Rays per cell across the incoming front or along each boundary edge, 1 to 8. Defaults to 2. */
  raysPerCell?: number;
  /** Direction bins traced, 1 to 16. Defaults to 1. Use an odd count so one bin is the mean direction. */
  directionBinCount?: number;
  /** Period bins traced, 1 to 8. Defaults to 1. */
  periodBinCount?: number;
  /** Step capacity of one ray. Defaults to `4 * (width + height)`, enough for half-cell steps. */
  maximumSteps?: number;
  output: GPUWaveRefractionOutput;
};

/**
 * Refracts and shoals one wave train over a bed elevation raster by forward ray tracing.
 *
 * Rays (wave orthogonals) start on the open boundary and bend toward lower phase speed:
 * `dd/ds = -((grad c . n) / c) n` for direction `d`
 * with normal `n`, where `c` follows the linear dispersion relation for the local depth. The
 * energy flux between neighbouring rays is conserved. Each step distributes flux into the four
 * nearest cells, and the local group speed converts the flux of each period into energy.
 * Crossing rays add their energy, which stays finite at caustics at the resolution of the grid.
 * Direction bins follow a `cos^2s` distribution and period bins follow a JONSWAP spectrum.
 *
 * The model is stationary and phase-averaged. It has no diffraction, reflection, wave-current
 * interaction, wind input, bottom friction or breaking. With a uniform boundary the rays are
 * spaced across a plane wave. With a varying boundary their flux depends on each entry cell's
 * energy, direction and projected edge spacing. A ray stops where the interpolated depth falls
 * to `minimumDepth`, tested at the end of each step and where it crosses a line between cell centres.
 *
 * Deposits are summed in 64-bit fixed point with integer atomics, so the result does not depend
 * on thread order and a cell that rays visit many times cannot wrap. One invocation traces one
 * ray; its loop is bounded by the `maximumSteps` capacity.
 *
 * Compile-time: id, grid dimensions, raysPerCell, directionBinCount, periodBinCount,
 * maximumSteps, boundary presence and which optional outputs exist. Per-frame: elevation,
 * validity, boundary values and the parameters buffer (cell size, period, spectrum,
 * direction and spreading, water level, minimum depth, step size, deep-water depth).
 */
export class GPUWaveRefraction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly raysPerCell: number;
  readonly directionBinCount: number;
  readonly periodBinCount: number;
  readonly maximumSteps: number;
  /** Rays dispatched per encoding: launch capacity times the direction and period bin counts. */
  readonly rayCount: number;
  private readonly props: Readonly<GPUWaveRefractionProps>;
  private readonly elevationValues: GraphDataView<'float32'>;

  constructor(props: GPUWaveRefractionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'parameters',
      'boundary',
      'raysPerCell',
      'directionBinCount',
      'periodBinCount',
      'maximumSteps',
      'output'
    ]);
    this.id = captured.id ?? WAVE_REFRACTION_ID;
    const {id} = this;
    const grid = snapshotRasterGrid(captured.grid);
    const elevation = snapshotRasterBand(captured.elevation);
    const output = captureConstructionFields(captured.output, WAVE_REFRACTION_OUTPUT_FIELDS);
    if (output.status) {
      validateStatusFields(
        id,
        output.status,
        WAVE_REFRACTION_STATUS_FIELDS,
        field =>
          `output.status.${String(field)} is unsupported (allowed: ${WAVE_REFRACTION_STATUS_FIELDS.join(', ')})`
      );
    }
    const status = output.status
      ? captureConstructionFields(output.status, WAVE_REFRACTION_STATUS_FIELDS)
      : undefined;
    const boundary = captured.boundary
      ? captureConstructionFields(captured.boundary, ['energyRatio', 'directionFromDegrees'])
      : undefined;
    this.props = Object.freeze({
      ...captured,
      grid,
      elevation,
      boundary,
      output: Object.freeze({...output, status})
    });

    const cellCount = validateRasterGrid(id, grid);
    validateWaveRefractionGrid(id, grid);
    validateWaveRefractionGridDimensions(id, grid);

    validateRequirement(
      id,
      elevation.storage.kind === 'buffer' && elevation.format === 'float32',
      'elevation must be a packed float32 buffer band'
    );
    validateRequirement(
      id,
      (elevation.scale ?? 1) === 1 &&
        (elevation.offset ?? 0) === 0 &&
        elevation.noDataValue === undefined,
      'elevation must have identity calibration and mark no data through validity or NaN'
    );
    const elevationValues = (
      elevation.storage as {kind: 'buffer'; values: GraphDataView<'float32'>}
    ).values;
    validateSinglePackedView(elevationValues, ['float32'], `${id} elevation.storage.values`);
    validateViewLength(id, 'elevation.storage.values', elevationValues, cellCount);
    if (elevation.validity) {
      validateSinglePackedView(elevation.validity, ['uint32'], `${id} elevation.validity`);
      validateViewLength(id, 'elevation.validity', elevation.validity, cellCount);
    }
    this.elevationValues = elevationValues;

    this.raysPerCell = captured.raysPerCell ?? DEFAULT_RAYS_PER_CELL;
    validateCapacity(
      id,
      'raysPerCell',
      this.raysPerCell,
      1,
      GPU_WAVE_REFRACTION_MAXIMUM_RAYS_PER_CELL
    );
    this.directionBinCount = captured.directionBinCount ?? 1;
    validateCapacity(
      id,
      'directionBinCount',
      this.directionBinCount,
      1,
      GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS
    );
    this.periodBinCount = captured.periodBinCount ?? 1;
    validateCapacity(
      id,
      'periodBinCount',
      this.periodBinCount,
      1,
      GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS
    );
    this.maximumSteps = captured.maximumSteps ?? 4 * (grid.width + grid.height);
    validateCapacity(id, 'maximumSteps', this.maximumSteps, 1, GPU_WAVE_REFRACTION_MAXIMUM_STEPS);
    this.rayCount =
      getWaveRefractionRaysPerBin(grid.width, grid.height, this.raysPerCell, Boolean(boundary)) *
      this.directionBinCount *
      this.periodBinCount;

    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    const extended = Boolean(boundary) || this.periodBinCount > 1;
    if (extended) {
      validateMaximumCount(
        id,
        'grid longest side',
        Math.max(grid.width, grid.height),
        WAVE_REFRACTION_STEPS_PER_COORDINATE
      );
    }
    const parameterLength = extended
      ? GPU_WAVE_REFRACTION_PARAMETER_LENGTH
      : WAVE_REFRACTION_LEGACY_PARAMETER_LENGTH;
    validateRequirement(
      id,
      captured.parameters.length >= parameterLength,
      `parameters must contain at least ${parameterLength} float32 values`
    );
    if (boundary) {
      const boundaryCount = getWaveBoundaryCellCount(grid);
      for (const name of ['energyRatio', 'directionFromDegrees'] as const) {
        const path = `boundary.${name}`;
        validateViewLength(id, path, boundary[name], boundaryCount);
        validateSinglePackedView(boundary[name], ['float32'], `${id} ${path}`);
      }
    }

    validateRequirement(
      id,
      output.energyRatio !== undefined && output.validity !== undefined,
      'output must provide energyRatio and validity'
    );
    validateSinglePackedView(output.energyRatio, ['float32'], `${id} output.energyRatio`);
    validateViewLength(id, 'output.energyRatio', output.energyRatio, cellCount);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    if (output.direction) {
      validateSinglePackedView(output.direction, ['float32x2'], `${id} output.direction`);
      validateViewLength(id, 'output.direction', output.direction, cellCount);
    }
    for (const name of ['rayDensity', 'boundaryShare', 'arrivalTime'] as const) {
      const view = output[name];
      if (!view) continue;
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, cellCount);
    }
    for (const field of WAVE_REFRACTION_STATUS_FIELDS) {
      const view = status?.[field];
      if (!view) continue;
      const path = `output.status.${field}`;
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
    }
    const publishViews = {
      'output.energyRatio': output.energyRatio,
      'output.direction': output.direction,
      'output.rayDensity': output.rayDensity,
      'output.validity': output.validity
    };
    const diagnosticViews = {
      'output.boundaryShare': output.boundaryShare,
      'output.arrivalTime': output.arrivalTime
    };
    const statusViews = {
      'output.status.converged': status?.converged,
      'output.status.iterationLimitReached': status?.iterationLimitReached,
      'output.status.overflow': status?.overflow,
      'output.status.inputIncomplete': status?.inputIncomplete
    };
    const writableViews = {...publishViews, ...diagnosticViews, ...statusViews};
    validateDisjointWritableViews(id, writableViews, {separateDispatches: true});
    if (extended) {
      for (const views of [publishViews, diagnosticViews, statusViews]) {
        validateDisjointWritableViews(id, views, {strictAlignedBindings: true});
      }
    }
    validateGraphOutputsDisjointFromInputs(id, writableViews, {
      'elevation.storage.values': elevationValues,
      'elevation.validity': elevation.validity,
      parameters: captured.parameters,
      'boundary.energyRatio': boundary?.energyRatio,
      'boundary.directionFromDegrees': boundary?.directionFromDegrees
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    return createWaveRefractionNodes(graph, {
      id,
      width: props.grid.width,
      height: props.grid.height,
      raysPerCell: this.raysPerCell,
      directionBinCount: this.directionBinCount,
      periodBinCount: this.periodBinCount,
      maximumSteps: this.maximumSteps,
      elevation: this.elevationValues,
      elevationValidity: props.elevation.validity,
      parameters: props.parameters,
      boundary: props.boundary,
      output: props.output
    });
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
