// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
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
import {createWaveRefractionNodes, getWaveRefractionRaysPerBin} from './wave-refraction-kernels';
import {
  GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  WAVE_REFRACTION_ID,
  validateWaveRefractionGrid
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
const WAVE_REFRACTION_STATUS_FIELDS = ['converged', 'iterationLimitReached'] as const;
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
>;

/** Caller-owned packed row-major raster views of {@link GPUWaveRefraction}. */
export type GPUWaveRefractionOutput = {
  /**
   * Local wave energy over the energy on the open boundary, the square of the height ratio, with
   * shoaling and refraction and no dissipation. Zero on dry cells and where no ray arrives.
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
   * `deepWaterDepth`. Those rays start with the offshore direction although the wave has already
   * refracted there, so a high share marks cells the boundary assumption controls.
   */
  boundaryShare?: GraphDataView<'float32'>;
  /**
   * Travel time of a wave crest, in seconds, along the rays of the direction bin nearest the
   * mean direction, measured from the moment the crest of a deep-water plane wave reaches the
   * first grid corner. Where rays cross it is the earliest. Crests move at the phase speed; the
   * energy of a newly arriving swell moves at the group speed and takes up to twice as long. NaN
   * on dry cells and where no ray of that bin arrives.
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
  /** Rays per cell across the incoming front, 1 to 8. Defaults to 2. */
  raysPerCell?: number;
  /** Direction bins traced, 1 to 16. Defaults to 1. Use an odd count so one bin is the mean direction. */
  directionBinCount?: number;
  /** Step capacity of one ray. Defaults to `4 * (width + height)`, enough for half-cell steps. */
  maximumSteps?: number;
  output: GPUWaveRefractionOutput;
};

/**
 * Refracts and shoals one wave train over a bed elevation raster by forward ray tracing.
 *
 * Rays (wave orthogonals) start on the open boundary, evenly spaced across the direction of
 * travel, and bend toward lower phase speed: `dd/ds = -((grad c . n) / c) n` for direction `d`
 * with normal `n`, where `c` follows the linear dispersion relation for the local depth. The
 * energy flux between neighbouring rays is conserved, so each ray step deposits its flux into the
 * four nearest cells, and the sum over a cell divided by the local group speed is the local energy
 * relative to the boundary. Crossing rays add their energy, which stays finite at caustics at the
 * resolution of the grid. With several direction bins the deposits are weighted by a `cos^2s`
 * distribution.
 *
 * The model is stationary and phase-averaged. It has no diffraction, reflection, wave-current
 * interaction, wind input, bottom friction or breaking. The open boundary carries a uniform height
 * and direction on every up-wave edge, which is wrong where that edge is shallow; `boundaryShare`
 * reports how much of each cell's energy came from such cells. Rays that leave through a side
 * edge are not replaced, so a strip beside each lateral edge is under-supplied. A ray stops where
 * the interpolated depth falls to `minimumDepth`, which is tested at the end of each step and
 * where the step crosses a line between cell centres, so no energy passes a dry cell.
 *
 * Deposits are summed in 64-bit fixed point with integer atomics, so the result does not depend
 * on thread order and a cell that rays visit many times cannot wrap. One invocation traces one
 * ray; its loop is bounded by the `maximumSteps` capacity.
 *
 * Compile-time: id, grid dimensions, raysPerCell, directionBinCount, maximumSteps and which
 * optional outputs exist. Per-frame: elevation values and validity, and the parameters buffer
 * (cell size, period, direction and spreading, water level, minimum depth, step size,
 * deep-water depth).
 */
export class GPUWaveRefraction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly raysPerCell: number;
  readonly directionBinCount: number;
  readonly maximumSteps: number;
  /** Rays dispatched per encoding: the front capacity times the direction bins. */
  readonly rayCount: number;
  private readonly props: Readonly<GPUWaveRefractionProps>;
  private readonly elevationValues: GraphDataView<'float32'>;

  constructor(props: GPUWaveRefractionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'parameters',
      'raysPerCell',
      'directionBinCount',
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
    this.props = Object.freeze({
      ...captured,
      grid,
      elevation,
      output: Object.freeze({...output, status})
    });

    const cellCount = validateRasterGrid(id, grid);
    validateWaveRefractionGrid(id, grid);
    validateRequirement(
      id,
      grid.width >= 2 && grid.height >= 2,
      'grid must have at least two cells on each axis for bilinear sampling'
    );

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
    this.maximumSteps = captured.maximumSteps ?? 4 * (grid.width + grid.height);
    validateCapacity(id, 'maximumSteps', this.maximumSteps, 1, GPU_WAVE_REFRACTION_MAXIMUM_STEPS);
    this.rayCount =
      getWaveRefractionRaysPerBin(grid.width, grid.height, this.raysPerCell) *
      this.directionBinCount;

    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_WAVE_REFRACTION_PARAMETER_LENGTH} float32 values`
    );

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
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.energyRatio': output.energyRatio,
        'output.direction': output.direction,
        'output.rayDensity': output.rayDensity,
        'output.boundaryShare': output.boundaryShare,
        'output.arrivalTime': output.arrivalTime,
        'output.validity': output.validity,
        'output.status.converged': status?.converged,
        'output.status.iterationLimitReached': status?.iterationLimitReached
      },
      {
        'elevation.storage.values': elevationValues,
        'elevation.validity': elevation.validity,
        parameters: captured.parameters
      }
    );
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
      maximumSteps: this.maximumSteps,
      elevation: this.elevationValues,
      elevationValidity: props.elevation.validity,
      parameters: props.parameters,
      output: props.output
    });
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
