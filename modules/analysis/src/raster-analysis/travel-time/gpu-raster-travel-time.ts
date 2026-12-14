// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUIterationStatusPort,
  type GPURasterCellSizeMode
} from '@luma-contributors/analysis/analysis-core';
import {validateRasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateStatusFields} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../raster-band-utils';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
  RASTER_TRAVEL_TIME_ID
} from './travel-time-parameters';
import {
  createRasterTravelTimeNodes,
  getRasterTravelTimeReductionInputLengths
} from './travel-time-kernels';

/** Maximum number of unrolled red-black sweeps, bounding graph declaration and encode cost. */
export const GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS = 1024;
const DEFAULT_MAXIMUM_ITERATIONS = 128;

// Reset, initialize, publish fields and publish status, plus one upstream band conversion node.
const FIXED_COMMAND_NODE_ALLOWANCE = 5;
const TRAVEL_TIME_STATUS_FIELDS = ['converged', 'iterationLimitReached', 'iterationCount'] as const;

export type GPURasterTravelTimeStatus = Required<
  Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>
> &
  Pick<GPUIterationStatusPort, 'iterationCount'>;

/** Caller-owned packed row-major raster views and named one-row status views. */
export type GPURasterTravelTimeOutput = {
  /** Time from the earliest seed. NaN for barriers and cells not yet reached. */
  travelTimes: GraphDataView<'float32'>;
  /** One where a finite time is published, including tentative times on a budget exit. */
  validity: GraphDataView<'uint32'>;
  /**
   * Converged when a complete two-color sweep discovers no cells and has no decrease above
   * tolerance. The limit flag is one for an exhausted budget, including a zero budget.
   */
  status: GPURasterTravelTimeStatus;
};

export type GPURasterTravelTimeProps = {
  /** Node and resource prefix. Defaults to 'raster-travel-time'. */
  id?: string;
  /** An orthogonal raster grid. Latitude-dependent modes also require axis-aligned pixels. */
  grid: GPURasterMetadata;
  /** Calibrated positive speed or slowness, as selected by mediumKind. */
  medium: GPURasterBand;
  /** Speed is ground distance per time and slowness is time per ground distance. Defaults to speed. */
  mediumKind?: 'speed' | 'slowness';
  /** A nonzero mask cell with usable medium data starts at time zero. */
  seedMask: GraphDataView<'uint32'>;
  /** Packed float32 parameters from getGPURasterTravelTimeParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Ground cell-size interpretation. Defaults to uniform. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Two-color sweeps to budget, 0–1024. Defaults to 128. */
  maximumIterations?: number;
  output: GPURasterTravelTimeOutput;
};

/** @internal Reject status words without writers before capturing the supported ports. */
export function validateTravelTimeStatusFields(id: string, status: object): void {
  validateRequirement(
    id,
    Boolean(status),
    'output.status must provide converged and iterationLimitReached'
  );
  validateStatusFields(
    id,
    status,
    TRAVEL_TIME_STATUS_FIELDS,
    field =>
      `output.status.${String(field)} is unsupported (allowed: ${TRAVEL_TIME_STATUS_FIELDS.join(', ')})`
  );
}

/**
 * Solves the first-order upwind isotropic Eikonal equation from seed cell centers using
 * red-black sweeps. A cell uses its local speed or slowness and the nearer axial neighbor on
 * each axis. A nonzero sweep budget on a uniform grid initializes the first diagonal next to a
 * seed with the straight-line travel time when all four cells in that 2 × 2 block share usable medium.
 * With latitude-dependent cell sizes, spacing is evaluated at the updating cell's
 * row center. Masked, non-finite or non-positive medium and steps are barriers. Every
 * submission starts from the current seeds. Direction-dependent speed is outside this solver.
 * Each update rounds its time to float32. In media with extreme dynamic range, increments
 * below the local rounding threshold can be lost repeatedly, even if their sum is representable.
 *
 * Compile-time: id, grid dimensions, medium band metadata and storage, mediumKind, cellSizeMode,
 * maximumIterations, and port identities. Per-frame: medium values and validity, seedMask,
 * and the parameters buffer (affine-derived cell sizes and row edges, convergenceTolerance).
 */
export class GPURasterTravelTime implements GPUCommandNodeProducer {
  readonly id: string;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterTravelTimeProps>;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPURasterTravelTimeProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'medium',
      'mediumKind',
      'seedMask',
      'parameters',
      'cellSizeMode',
      'maximumIterations',
      'output'
    ]);
    this.id = captured.id ?? RASTER_TRAVEL_TIME_ID;
    const {id} = this;
    const grid = snapshotRasterGrid(captured.grid);
    const medium = snapshotRasterBand(captured.medium);
    const output = captureConstructionFields(captured.output, [
      'travelTimes',
      'validity',
      'status'
    ]);
    validateTravelTimeStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, TRAVEL_TIME_STATUS_FIELDS);
    this.props = Object.freeze({
      ...captured,
      grid,
      medium,
      output: Object.freeze({...output, status})
    });

    const cellCount = validateRasterGrid(id, grid);
    validateRasterCellSizeMode(id, captured.cellSizeMode);
    validateRasterGridAxisAligned(id, grid, captured.cellSizeMode);
    validateRasterGridOrthogonal(id, grid);
    validateRequirement(
      id,
      captured.mediumKind === undefined ||
        captured.mediumKind === 'speed' ||
        captured.mediumKind === 'slowness',
      'mediumKind must be speed or slowness'
    );
    validateFiniteNumber(id, 'medium.scale', medium.scale ?? 1);
    validateFiniteNumber(id, 'medium.offset', medium.offset ?? 0);
    new GPURaster({id: `${id} medium`, metadata: grid, bands: [medium]});
    if (medium.storage.kind === 'texture') {
      validateRequirement(
        id,
        (medium.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'medium.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }

    this.maximumIterations = captured.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS
    );
    const reductionLevels = getRasterTravelTimeReductionInputLengths(grid).length;
    // Two colors, one finalize beyond the reduction levels, and the scalar gate update.
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_ALLOWANCE + this.maximumIterations * (reductionLevels + 4);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH} float32 values`
    );
    validateSinglePackedView(captured.seedMask, ['uint32'], `${id} seedMask`);
    validateViewLength(id, 'seedMask', captured.seedMask, cellCount);
    validateSinglePackedView(output.travelTimes, ['float32'], `${id} output.travelTimes`);
    validateViewLength(id, 'output.travelTimes', output.travelTimes, cellCount);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    for (const name of TRAVEL_TIME_STATUS_FIELDS) {
      const view = status[name];
      if (name === 'iterationCount' && view === undefined) continue;
      const path = `output.status.${name}`;
      validateRequirement(id, view !== undefined, `${path} must contain one packed uint32 row`);
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
    }
    const outputViews = {
      'output.travelTimes': output.travelTimes,
      'output.validity': output.validity,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.iterationCount': status.iterationCount
    };
    const inputViews = {
      'medium.storage.values': medium.storage.kind === 'buffer' ? medium.storage.values : undefined,
      'medium.validity': medium.validity,
      seedMask: captured.seedMask,
      parameters: captured.parameters
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const fieldViews = [output.travelTimes, output.validity];
    const statusViews = [
      status.converged,
      status.iterationLimitReached,
      status.iterationCount
    ].filter(view => view !== undefined);
    validateRasterWritableDispatches(
      id,
      [],
      [...fieldViews, ...statusViews],
      [
        {inputs: [], outputs: fieldViews},
        {inputs: [], outputs: statusViews}
      ]
    );
    this.bindingViews = Object.freeze({...inputViews, ...outputViews});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRasterBandBelongsToGraph(this.id, graph, this.props.medium, []);
    return createRasterTravelTimeNodes(
      graph,
      this.props,
      this.id,
      this.maximumIterations,
      this.bindingViews
    );
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
