// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getAnalysisTransformSupport,
  MINIMUM_TRANSFORM_SIDE
} from '../../analysis-core/kernels/analysis-spectral-limits';
import {makeGPUFFT2DStats} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid, validateRasterGridOrthogonal} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION} from '../spectral-poisson/index';
import {SPECTRAL_POISSON_MEAN_BIN_COUNT} from '../spectral-poisson/spectral-poisson-arithmetic';
import {
  SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES,
  SPECTRAL_POISSON_WORKGROUP_SIZE
} from '../spectral-poisson/spectral-poisson-kernels';
import {
  getTerrainWindNodes,
  TERRAIN_WIND_MAXIMUM_STORAGE_BINDINGS,
  TERRAIN_WIND_NODE_COUNT
} from './terrain-wind-kernels';
import {
  GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH,
  packTerrainWindGeometry,
  validateTerrainWindMetricCRS
} from './terrain-wind-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount'] as const;
/** Periodic Poisson with a completeness word uses at most ten nodes besides its two FFTs. */
const PERIODIC_POISSON_NODE_ALLOWANCE = 10;

export type GPURasterTerrainWindStatus = Required<GPUCompletenessStatusPort & GPUInvalidStatusPort>;

export type GPURasterTerrainWindOutput = {
  /** One layer thickness in metres per DEM cell. */
  depth: GraphDataView<'float32'>;
  /** Cell-centered adjusted velocity in world x/y (metres per second). */
  velocity: GraphDataView<'float32x2'>;
  /** (width + 1) × height, positive toward increasing column, in m³/s at unit density. */
  faceDischargeX: GraphDataView<'float32'>;
  /** width × (height + 1), positive toward increasing row, in m³/s at unit density. */
  faceDischargeY: GraphDataView<'float32'>;
  /** One uint32 per DEM cell. The entire frame is valid or missing together. */
  validity: GraphDataView<'uint32'>;
  /**
   * complete is one when the entire finite projection passes the discrete divergence tolerance.
   * invalidCount counts rejected input cells once each, including cells outside the input
   * magnitude or thickness limits. Solver, range and residual failures clear complete and can
   * leave invalidCount at zero. An incomplete frame writes NaN to all numeric fields.
   */
  status: GPURasterTerrainWindStatus;
};

export type GPURasterTerrainWindProps = {
  id?: string;
  /** Orthogonal planar raster with affine units of metres. Periodic along both affine axes. */
  grid: GPURasterMetadata;
  /** Defaults to uniform. Only constant metric spacing is supported. */
  cellSizeMode?: 'uniform';
  /** Calibrated float32 DEM in metres, in the upper surface's vertical datum. */
  elevation: GPURasterBufferBand<'float32'>;
  /** One packed world x/y velocity in metres per second per DEM cell. */
  velocity: GraphDataView<'float32x2'>;
  /** Upper surface elevation from getGPURasterTerrainWindParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterTerrainWindOutput;
};

/**
 * Constant-density, depth-integrated wind projection. Average the two adjacent cell fluxes
 * (thickness × ambient velocity) onto each face, then subtract the periodic forward gradient
 * of the potential from GPURasterSpectralPoisson. The backward face divergence of that gradient
 * is the solver's five-point Laplacian. The published velocity averages opposing corrected
 * faces and divides by the cell's thickness. Face discharges retain the conservative layout,
 * including matching copies on both sides of each periodic seam.
 *
 * Compile-time: id, grid, cellSizeMode, elevation band metadata and view layouts.
 * Per-frame: DEM, validity, ambient velocity and upper surface. Thickness must be in
 * [2^-30, 2^30] metres. The magnitude limit is 2^30 for raw DEM samples, scale, offset,
 * upper surface and each ambient velocity component. The solved potential must be within
 * ±2^70 m³/s. Both axes must be powers of two within the periodic FFT limits.
 *
 * Each cell's net rounded discharge per ground area must be within 1e-6 m/s plus 2^-16 times
 * the larger local sum of absolute face contributions, before and after projection.
 */
export class GPURasterTerrainWind implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterTerrainWindProps;
  private readonly bindingViews: readonly (GraphDataView | undefined)[];
  private readonly geometry: Float32Array;

  constructor(props: GPURasterTerrainWindProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'elevation',
      'velocity',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'raster-terrain-wind';
    this.id = id;
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      "cellSizeMode must be 'uniform' on a metric grid"
    );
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
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const {width, height} = grid;
    for (const [name, dimension] of [
      ['grid.width', width],
      ['grid.height', height]
    ] as const) {
      validatePowerOfTwo(
        id,
        name,
        dimension,
        MINIMUM_TRANSFORM_SIDE,
        MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION
      );
    }
    const cellCount = validateRasterGrid(id, grid);
    validateRasterGridOrthogonal(id, grid);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      "grid.pixelInterpretation must be 'area' or 'point'"
    );
    validateTerrainWindMetricCRS(id, grid.coordinateReferenceSystem);

    validateRequirement(id, captured.elevation != null, 'elevation must supply a float32 band');
    const band = captureConstructionFields(captured.elevation, [
      'id',
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(id, band.storage != null, 'elevation.storage must supply a buffer');
    const storage = captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(id, band.format === 'float32', "elevation.format must be 'float32'");
    validateRequirement(id, storage.kind === 'buffer', "elevation.storage.kind must be 'buffer'");
    validateRequirement(
      id,
      typeof band.id === 'string' && band.id.length > 0,
      'elevation.id must be a nonempty band identifier'
    );
    const elevation = {...band, storage};
    this.geometry = packTerrainWindGeometry(id, grid, elevation);

    validateRequirement(id, captured.output != null, 'output must supply projected raster views');
    const outputFields = captureConstructionFields(captured.output, [
      'depth',
      'velocity',
      'faceDischargeX',
      'faceDischargeY',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null,
      'output.status must supply complete and invalidCount views'
    );
    validateStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      () => 'output.status accepts only complete and invalidCount'
    );
    const status = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    const inputs = {
      'elevation.storage.values': storage.values,
      'elevation.validity': elevation.validity,
      velocity: captured.velocity,
      parameters: captured.parameters
    };
    const outputs = {
      'output.depth': output.depth,
      'output.velocity': output.velocity,
      'output.faceDischargeX': output.faceDischargeX,
      'output.faceDischargeY': output.faceDischargeY,
      'output.validity': output.validity,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    };
    const views = [
      ['elevation.storage.values', storage.values, 'float32', cellCount],
      ['velocity', captured.velocity, 'float32x2', cellCount],
      ['parameters', captured.parameters, 'float32', GPU_RASTER_TERRAIN_WIND_PARAMETER_LENGTH],
      ['output.depth', output.depth, 'float32', cellCount],
      ['output.velocity', output.velocity, 'float32x2', cellCount],
      ['output.faceDischargeX', output.faceDischargeX, 'float32', (width + 1) * height],
      ['output.faceDischargeY', output.faceDischargeY, 'float32', width * (height + 1)],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1],
      ...(elevation.validity !== undefined
        ? ([['elevation.validity', elevation.validity, 'uint32', cellCount]] as const)
        : [])
    ] as const;
    for (const [name, view, format, length] of views) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const outputEntries = Object.entries(outputs);
    outputEntries.forEach(([name, view], index) =>
      validateGraphOutputsDisjointFromInputs(
        id,
        {[name]: view},
        Object.fromEntries(outputEntries.slice(index + 1))
      )
    );
    this.bindingViews = [...Object.values(inputs), ...Object.values(outputs)];
    this.props = {...captured, grid, elevation, output};
    this.estimatedCommandNodeCount =
      TERRAIN_WIND_NODE_COUNT +
      PERIODIC_POISSON_NODE_ALLOWANCE +
      2 * makeGPUFFT2DStats(width, height).dispatchCountPerEncode;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, bindingViews, geometry} = this;
    const {width, height} = props.grid;
    const cellCount = width * height;
    const {device} = graph;
    const {limits} = device;
    validateGraphViewsBelongToGraph(id, graph, bindingViews);
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= TERRAIN_WIND_MAXIMUM_STORAGE_BINDINGS,
      `output publication requires maxStorageBuffersPerShaderStage >= ${TERRAIN_WIND_MAXIMUM_STORAGE_BINDINGS}`
    );
    // Check the nested periodic solve before either stage reserves graph IDs. Its bindings fit
    // under the publication bound above and its packed input/output scalars fit under our
    // scratch bounds below.
    const support = getAnalysisTransformSupport(device, {width, height});
    validateRequirement(
      id,
      support.supported,
      `grid.width and grid.height must fit device FFT limits: ${support.reason}`
    );
    validateRequirement(
      id,
      limits.maxComputeInvocationsPerWorkgroup >= SPECTRAL_POISSON_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeX >= SPECTRAL_POISSON_WORKGROUP_SIZE,
      `grid reduction requires ${SPECTRAL_POISSON_WORKGROUP_SIZE} invocations in a 1D workgroup`
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupStorageSize >= SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES,
      `grid reduction requires ${SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES} workgroup bytes`
    );
    const largestDispatch = Math.ceil((2 * cellCount) / SPECTRAL_POISSON_WORKGROUP_SIZE);
    validateRequirement(
      id,
      largestDispatch <= limits.maxComputeWorkgroupsPerDimension ** 3,
      `grid complex response needs ${largestDispatch} workgroups (maxComputeWorkgroupsPerDimension ${limits.maxComputeWorkgroupsPerDimension})`
    );
    validateRasterStorageBindings(graph, id, bindingViews, {
      geometry: geometry.byteLength,
      'prepared cells': 3 * cellCount * Float32Array.BYTES_PER_ELEMENT,
      'projected cells': 4 * cellCount * Float32Array.BYTES_PER_ELEMENT,
      'Poisson exact mean bins': SPECTRAL_POISSON_MEAN_BIN_COUNT * Int32Array.BYTES_PER_ELEMENT
    });
    return getTerrainWindNodes(graph, id, props, geometry);
  }
}
