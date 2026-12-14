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
import type {GPUApproximationStatusPort} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterGridOrthogonal
} from '../../raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {getRasterFireFuelNodes} from './fire-fuel-kernels';
import {GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH} from './fire-fuel-parameters';

/** The transient fuel state has four scalar words addressed with a uint32 index. */
const MAXIMUM_FIRE_FUEL_CELL_COUNT = 0x40000000;
/** The directional pass binds the fuel state, parameters, two vectors, and four outputs. */
const FIRE_FUEL_STORAGE_BINDING_COUNT = 8;
const STATUS_FIELDS = ['approximation'] as const;

/** Caller-owned outputs. Each uses a separate buffer disjoint from all inputs. */
export type GPURasterFireFuelOutput = {
  /** Head-fire spread rate in meters per second. Zero on unusable or nonburnable cells. */
  headRate: GraphDataView<'float32'>;
  /** Ellipse major-to-minor axis ratio in [1, 16]. Defaults to one on unusable or nonburnable cells. */
  lengthToBreadth: GraphDataView<'float32'>;
  /** Radians in [-π, π] (float32 endpoints) from +column toward +row. Zero without a heading. */
  headDirectionRadians: GraphDataView<'float32'>;
  /** Zero for excluded or invalid data. One includes valid bare or moisture-extinguished cells. */
  validity: GraphDataView<'uint32'>;
  /** `approximation` is one for the empirical surface model and its planar ellipse. */
  status: Required<GPUApproximationStatusPort>;
};

/** All cell views have exactly `grid.width * grid.height` rows. */
export type GPURasterFireFuelProps = {
  id?: string;
  /** Common orthogonal raster grid and row ordering for every input and output. */
  grid: GPURasterMetadata;
  /** Dry fine fuel in kg/m². Zero means bare. Positive loads must be in [1e-6, 10]. */
  fuelLoad: GPURasterBufferBand<'float32'>;
  /** kg of water per kg of oven-dry fuel, in [0, 1]. */
  fuelMoisture: GPURasterBufferBand<'float32'>;
  /**
   * Downwind midflame vector in m/s along the unit +column/+row axes, with magnitude ≤ 20.
   * A nonzero vector must have an absolute component of at least 2⁻⁶³ m/s.
   */
  windVelocity: GraphDataView<'float32x2'>;
  /** Upslope gradient along unit +column/+row axes, rise/run as a fraction, with magnitude ≤ 1. */
  slopeGradient: GraphDataView<'float32x2'>;
  /** Optional uint32 mask. Zero excludes the cell. */
  mask?: GraphDataView<'uint32'>;
  /** Packed bed depth, surface-area-to-volume ratio and extinction moisture. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterFireFuelOutput;
};

/**
 * Produces cell-local Rothermel single-dead-fuel-class rates and rear-focus ellipse inputs for
 * GPURasterFireSpread. The Albini-adjusted rate uses a fixed particle density of 32 lb/ft³, heat of
 * combustion of 8000 Btu/lb, and total/effective mineral fractions of 0.0555/0.01. Wind and slope
 * contributions add as vectors. The original 0.9 × reaction-intensity wind limit applies to the
 * combined effective wind. The ellipse is used in the plane of the raster without a terrain-surface
 * projection. Fuel bands are packed float32 in physical units with no calibration or sentinel.
 * A fuel-band validity flag, `mask`, or a nonfinite or out-of-domain sample can exclude a cell.
 *
 * Compile-time: the grid and all view layouts and presence. Per-frame: all input view contents,
 * including the bed properties from getGPURasterFireFuelParameterValues. Weather and fuel are
 * fixed for each downstream arrival solve.
 */
export class GPURasterFireFuel implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 3;
  private readonly props: Readonly<GPURasterFireFuelProps>;
  private readonly cellCount: number;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(input: GPURasterFireFuelProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'grid',
      'fuelLoad',
      'fuelMoisture',
      'windVelocity',
      'slopeGradient',
      'mask',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'raster-fire-fuel';
    this.id = id;
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object',
      'grid must be an orthogonal raster grid descriptor'
    );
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
      typeof gridFields.affine?.[Symbol.iterator] === 'function',
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_FIRE_FUEL_CELL_COUNT);
    validateRasterGridOrthogonal(id, grid);
    this.cellCount = cellCount;

    const fuelLoad = captureFuelBand(id, 'fuelLoad', captured.fuelLoad);
    const fuelMoisture = captureFuelBand(id, 'fuelMoisture', captured.fuelMoisture);
    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must be an object containing the caller-owned result views'
    );
    const output = captureConstructionFields(captured.output, [
      'headRate',
      'lengthToBreadth',
      'headDirectionRadians',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must provide the approximation view'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is not supported; allowed field is approximation`
    );
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    this.props = Object.freeze({
      ...captured,
      grid,
      fuelLoad,
      fuelMoisture,
      output: Object.freeze({...output, status})
    });

    const inputs = [
      ['fuelLoad.storage.values', fuelLoad.storage.values, 'float32', cellCount, false],
      ['fuelLoad.validity', fuelLoad.validity, 'uint32', cellCount, true],
      ['fuelMoisture.storage.values', fuelMoisture.storage.values, 'float32', cellCount, false],
      ['fuelMoisture.validity', fuelMoisture.validity, 'uint32', cellCount, true],
      ['windVelocity', captured.windVelocity, 'float32x2', cellCount, false],
      ['slopeGradient', captured.slopeGradient, 'float32x2', cellCount, false],
      ['mask', captured.mask, 'uint32', cellCount, true],
      ['parameters', captured.parameters, 'float32', GPU_RASTER_FIRE_FUEL_PARAMETER_LENGTH, false]
    ] as const;
    const outputs = [
      ['output.headRate', output.headRate, 'float32', cellCount, false],
      ['output.lengthToBreadth', output.lengthToBreadth, 'float32', cellCount, false],
      ['output.headDirectionRadians', output.headDirectionRadians, 'float32', cellCount, false],
      ['output.validity', output.validity, 'uint32', cellCount, false],
      ['output.status.approximation', status.approximation, 'uint32', 1, false]
    ] as const;
    for (const [name, view, format, length, optional] of [...inputs, ...outputs]) {
      if (optional && view === undefined) continue;
      validateRequirement(
        id,
        view != null,
        `${name} must be a packed ${format} view with ${length} rows`
      );
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    }
    const bufferOwners = new Map<unknown, string>(
      inputs.flatMap(([name, view]) =>
        view ? [[getGraphViewBufferIdentity(view), name] as const] : []
      )
    );
    for (const [name, view] of outputs) {
      const buffer = getGraphViewBufferIdentity(view);
      const owner = bufferOwners.get(buffer);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a buffer distinct from ${owner}`
      );
      bufferOwners.set(buffer, name);
    }
    validateWritableImportHandles(
      id,
      Object.fromEntries(outputs.map(([name, view]) => [name, view])),
      Object.fromEntries(inputs.map(([name, view]) => [name, view]))
    );
    this.views = [...inputs, ...outputs].map(([, view]) => view);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {'fire fuel state': cellCount * 16});
    validateMaximumCount(
      id,
      'storage bindings per fire fuel kernel',
      FIRE_FUEL_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    preflightWGSLKernelNode(graph, {id, operation: id, bindings: [], invocationCount: cellCount});
    return getRasterFireFuelNodes(graph, id, this.props, cellCount);
  }
}

function captureFuelBand(
  id: string,
  name: 'fuelLoad' | 'fuelMoisture',
  input: GPURasterBufferBand<'float32'>
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, input != null, `${name} must be a buffer-backed float32 raster band`);
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  const storageKind = band.storage?.kind;
  validateRequirement(
    id,
    band.format === 'float32' && storageKind === 'buffer',
    `${name} must be a buffer-backed float32 raster band`
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be a nonempty band identifier`
  );
  validateRequirement(
    id,
    band.scale === undefined || band.scale === 1,
    `${name}.scale must be 1 for physical units`
  );
  validateRequirement(
    id,
    band.offset === undefined || band.offset === 0,
    `${name}.offset must be 0 for physical units`
  );
  validateRequirement(
    id,
    band.noDataValue === undefined,
    `${name}.noDataValue must be omitted; use ${name}.validity for missing cells`
  );
  const storage = captureConstructionFields(band.storage, ['values']);
  return Object.freeze({...band, storage: Object.freeze({kind: storageKind, ...storage})});
}
