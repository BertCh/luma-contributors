// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  assertCompatibleGPUVerticalDatums,
  type GPUVerticalDatumMetadata
} from '../../analysis-core/contracts/vertical-datum';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type AnalysisValidationIdentity
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBufferBandNodes,
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {
  validateRasterBandConversionDispatch,
  validateRasterStorageBindings
} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {
  createTerrainDEMDifferenceNodes,
  getTerrainDEMDifferencePlaneStride,
  TERRAIN_DEM_DIFFERENCE_COUNT_PLANE_COUNT,
  TERRAIN_DEM_DIFFERENCE_REDUCTION_COUNT
} from './terrain-dem-difference-nodes';
import {
  GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
  resolveTerrainDEMDifferenceGrid
} from './terrain-dem-difference-parameters';

const IDENTIFIER = 'terrain-dem-difference';
const STATUS_FIELDS = ['invalidCount', 'complete', 'approximation'] as const;
/** Conservative allowance for the published reduction tree plus publication per plane. */
const REDUCTION_NODE_ALLOWANCE = 6;

export type GPUTerrainDEMDifferenceStatus = Required<
  GPUInvalidStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort
>;

export type GPUTerrainDEMDifferenceOutput = {
  /** Three float32 rows in cubic length units, ordered as positive fill, positive cut, signed net. */
  volume: GraphDataView<'float32'>;
  /** One when the published volumes are usable. Zero accompanies three NaNs. */
  validity: GPUStatusScalar;
  /** Single-row invalid-cell count, completeness certificate and area-model approximation flag. */
  status: GPUTerrainDEMDifferenceStatus;
};

export type GPUTerrainDEMDifferenceProps = {
  id?: string;
  /** Common grid to which the coverage and both epochs have already been aligned. */
  grid: GPURasterMetadata;
  cellSizeMode?: GPURasterCellSizeMode;
  /** Earlier elevation or reference surface, as a raster band with optional calibration and datum. */
  before: GPURasterBand & GPUVerticalDatumMetadata;
  /** Later elevation, on the same grid and in the same unit and vertical datum. */
  after: GPURasterBand & GPUVerticalDatumMetadata;
  /** Packed row-major fraction in [0, 1] for one footprint, zero outside. */
  coverage: GraphDataView<'float32'>;
  /** Four float32 words from getGPUTerrainDEMDifferenceParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainDEMDifferenceOutput;
};

function captureElevationBand(
  identity: Exclude<AnalysisValidationIdentity, string>,
  name: 'before' | 'after',
  band: GPURasterBand & GPUVerticalDatumMetadata,
  grid: GPURasterMetadata
) {
  const {id} = identity;
  const bandLabel = `${id} ${name}`;
  // The datum was compared before reading either storage descriptor.
  const rasterFields = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const captured = snapshotRasterBand(rasterFields as GPURasterBand);
  if (captured.storage.kind === 'buffer') {
    validateSinglePackedView(
      captured.storage.values,
      [captured.format],
      identity,
      `${name}.storage.values`
    );
    validateViewLength(
      id,
      `${name}.storage.values`,
      captured.storage.values,
      grid.width * grid.height
    );
  } else {
    validateRequirement(
      id,
      captured.storage.view != null,
      `${name}.storage.view must be a texture view`
    );
  }
  if (captured.validity) {
    validateSinglePackedView(captured.validity, ['uint32'], identity, `${name}.validity`);
    validateViewLength(id, `${name}.validity`, captured.validity, grid.width * grid.height);
  }
  if (
    captured.format === 'float32' &&
    captured.noDataValue !== undefined &&
    !Number.isNaN(captured.noDataValue)
  ) {
    validateFiniteNumber(id, `${name}.noDataValue`, captured.noDataValue);
  }
  if (captured.storage.kind === 'texture') {
    validateRasterTextureBand(bandLabel, captured, grid);
  } else {
    if (captured.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, captured.scale);
    if (captured.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, captured.offset);
    new GPURaster({id: bandLabel, metadata: grid, bands: [captured]});
  }
  return captured;
}

function needsElevationCalibration(band: GPURasterBand): boolean {
  return (
    band.storage.kind !== 'buffer' ||
    band.format !== 'float32' ||
    (band.scale ?? 1) !== 1 ||
    (band.offset ?? 0) !== 0 ||
    (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue))
  );
}

/**
 * Integrates detected elevation change over one caller-supplied footprint. The signed difference
 * is after minus before. The full difference contributes when its magnitude strictly exceeds
 * the threshold. Each term is multiplied by the cell area and polygon coverage fraction.
 *
 * In uniform mode the affine's horizontal length unit must match the elevation unit. For an
 * axis-aligned geographic (degrees) or Web Mercator (EPSG:3857 meters) grid, the WGS84 scale at
 * the row center approximates ground area, and elevations must be in meters. Both epochs must
 * share a vertical datum. Conflicting declared datums are refused at construction. When a tag
 * is absent, the caller must establish compatibility. Recognized CRS declarations must agree
 * with the area model, and the full latitude extent of a geographic grid must lie within
 * [-90, 90] degrees. Raw bands are converted to float32 elevations with their scale, offset, nodata
 * and validity. Canonical float32 buffers also treat nonfinite elevations as missing.
 *
 * With any usable covered cells, volumes describe that observed overlap. Missing epochs,
 * malformed fractions and unrepresentable covered-cell arithmetic raise invalidCount and
 * clear complete. A well-formed empty footprint yields three zeros. Invalid settings,
 * a footprint without usable covered data, and unsupported arithmetic yield three NaNs
 * and clear validity and complete. The independent invalid-cell count survives bad settings.
 * Status approximation identifies the selected row-center ground-area model.
 *
 * Detected changes require a normal float32 covered-area intermediate. Each weighted term
 * must have magnitude less than 2^(127 - ceil(log2(grid cell count))) to keep the gross sums
 * in range for any reduction order. Signed net accumulates the original signed float32 terms
 * in the shared 96-bit fixed-point format before decoding once to float32.
 *
 * Compile-time: id, grid dimensions and pixel interpretation, cellSizeMode, view shapes,
 * and presence of the optional validity bands. Per-frame: elevations, masks, coverage,
 * affine-derived scale and row coordinates, threshold, and output contents.
 */
export class GPUTerrainDEMDifference implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPURasterMetadata;
  private readonly cellSizeMode: GPURasterCellSizeMode;
  private readonly cellCount: number;
  private readonly before: ReturnType<typeof captureElevationBand>;
  private readonly after: ReturnType<typeof captureElevationBand>;
  private readonly coverage: GraphDataView<'float32'>;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPUTerrainDEMDifferenceOutput;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUTerrainDEMDifferenceProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'before',
      'after',
      'coverage',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? IDENTIFIER;
    const identity = {id, contributor: 'GPUTerrainDEMDifference'};
    validateRequirement(id, fields.output != null, 'output must be supplied');
    const cellSizeMode = fields.cellSizeMode ?? 'uniform';
    const {grid, cellCount} = resolveTerrainDEMDifferenceGrid(id, fields.grid, cellSizeMode);
    validateMaximumCount(
      id,
      'grid cell count',
      cellCount,
      GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT,
      'GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT'
    );
    validateRequirement(id, fields.before != null, 'before must be an elevation band');
    validateRequirement(id, fields.after != null, 'after must be an elevation band');
    assertCompatibleGPUVerticalDatums(
      id,
      fields.before.verticalDatum,
      fields.after.verticalDatum,
      'before'
    );
    const before = captureElevationBand(identity, 'before', fields.before, grid);
    const after = captureElevationBand(identity, 'after', fields.after, grid);
    const outputs = captureConstructionFields(fields.output, ['volume', 'validity', 'status']);
    validateRequirement(id, outputs.status != null, 'output.status must be supplied');
    const status = captureWritableStatusFields(id, outputs.status, STATUS_FIELDS);
    const output = Object.freeze({...outputs, status});
    const frameInputs = [
      ['coverage', fields.coverage, 'float32', cellCount],
      ['parameters', fields.parameters, 'float32', GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH]
    ] as const;
    const inputs = [
      ...(before.storage.kind === 'buffer'
        ? [['before.storage.values', before.storage.values, before.format, cellCount] as const]
        : []),
      ...(after.storage.kind === 'buffer'
        ? [['after.storage.values', after.storage.values, after.format, cellCount] as const]
        : []),
      ...(before.validity !== undefined
        ? [['before.validity', before.validity, 'uint32', cellCount] as const]
        : []),
      ...(after.validity !== undefined
        ? [['after.validity', after.validity, 'uint32', cellCount] as const]
        : []),
      ...frameInputs
    ] as const;
    const writable = [
      ['output.volume', output.volume, 'float32', 3],
      ['output.validity', output.validity, 'uint32', 1],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const)
    ] as const;
    const ports = [...inputs, ...writable];
    for (const [name, view, format, length] of [...frameInputs, ...writable]) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    const occupied = new Map(
      inputs.map(([name, view]) => [getGraphViewBufferIdentity(view), String(name)])
    );
    for (const [name, view] of writable) {
      const buffer = getGraphViewBufferIdentity(view);
      const alias = occupied.get(buffer);
      validateRequirement(
        id,
        alias === undefined,
        `${name} must use a distinct buffer from ${alias}`
      );
      occupied.set(buffer, name);
    }

    this.id = id;
    this.estimatedCommandNodeCount =
      8 +
      Number(needsElevationCalibration(before)) +
      Number(needsElevationCalibration(after)) +
      TERRAIN_DEM_DIFFERENCE_REDUCTION_COUNT * REDUCTION_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.grid = grid;
    this.cellSizeMode = cellSizeMode;
    this.cellCount = cellCount;
    this.before = before;
    this.after = after;
    this.coverage = fields.coverage;
    this.parameters = fields.parameters;
    this.output = output;
    this.bindingViews = Object.freeze(
      Object.fromEntries(ports.map(([name, view]) => [name, view]))
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    const planeStride = getTerrainDEMDifferencePlaneStride(this.cellCount);
    const countScratchByteLength =
      planeStride * TERRAIN_DEM_DIFFERENCE_COUNT_PLANE_COUNT * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'count scratch planes',
      countScratchByteLength,
      'reduce grid cell count'
    );
    validateMaximumCount(
      this.id,
      'count scratch allocation byte length',
      countScratchByteLength,
      graph.device.limits.maxBufferSize
    );
    const beforeNeedsCalibration = needsElevationCalibration(this.before);
    const afterNeedsCalibration = needsElevationCalibration(this.after);
    const {limits} = graph.device;
    if (beforeNeedsCalibration) {
      validateRasterBandConversionDispatch(this.id, 'before', limits, this.before, this.grid);
    }
    if (afterNeedsCalibration) {
      validateRasterBandConversionDispatch(this.id, 'after', limits, this.after, this.grid);
    }
    const elevationBytes = this.cellCount * Float32Array.BYTES_PER_ELEMENT;
    validateRasterStorageBindings(graph, this.id, [], {
      beforeCalibration: beforeNeedsCalibration ? elevationBytes : 0,
      afterCalibration: afterNeedsCalibration ? elevationBytes : 0
    });
    validateRasterBandBelongsToGraph(this.id, graph, this.before, []);
    validateRasterBandBelongsToGraph(this.id, graph, this.after, []);
    const before = getRasterBufferBandNodes(
      graph,
      `${this.id}-internal-before`,
      this.before,
      this.grid,
      beforeNeedsCalibration
    );
    const after = getRasterBufferBandNodes(
      graph,
      `${this.id}-internal-after`,
      this.after,
      this.grid,
      afterNeedsCalibration
    );
    const getElevationViews = (band: GPURasterBufferBand) => ({
      values: band.storage.values as GraphDataView<'float32'>,
      validity: band.validity
    });
    const difference = createTerrainDEMDifferenceNodes(graph, this.id, {
      grid: this.grid,
      cellSizeMode: this.cellSizeMode,
      cellCount: this.cellCount,
      planeStride,
      before: getElevationViews(before.band),
      after: getElevationViews(after.band),
      coverage: this.coverage,
      parameters: this.parameters,
      output: this.output
    });
    return [...before.nodes, ...after.nodes, ...difference];
  }
}
