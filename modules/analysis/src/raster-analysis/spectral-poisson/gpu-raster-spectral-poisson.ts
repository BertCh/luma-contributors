// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MAXIMUM_TRANSFORM_SIDE,
  MINIMUM_TRANSFORM_SIDE,
  getAnalysisTransformSupport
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
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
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
import {SPECTRAL_POISSON_MEAN_BIN_COUNT} from './spectral-poisson-arithmetic';
import {
  GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH,
  MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA,
  MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA,
  validateSpectralPoissonPlanarCRS
} from './spectral-poisson-parameters';
import {
  getSpectralPoissonNodeAllowance,
  getSpectralPoissonNodes,
  getSpectralPoissonStorageBindingCount,
  SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES,
  SPECTRAL_POISSON_WORKGROUP_SIZE
} from './spectral-poisson-kernels';

/** Published maximum radix-two transform dimension in the periodic route. */
export const MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION = MAXIMUM_TRANSFORM_SIDE;
/** Mirroring doubles each raster axis before applying the published transform bound. */
export const MAXIMUM_RASTER_SPECTRAL_POISSON_MIRRORED_DIMENSION = MAXIMUM_TRANSFORM_SIDE / 2;

/** The maximum axis term shares the denominator's float32 headroom with alpha and the other axis. */
const MAXIMUM_LAPLACIAN_AXIS_COEFFICIENT = MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA;
const STATUS_FIELDS = ['invalidCount', 'complete'] as const;

export type GPURasterSpectralPoissonBoundary = 'periodic' | 'neumann' | 'dirichlet';

export type GPURasterSpectralPoissonOutput = {
  /** One float32 solution per input cell, in the same row-major affine order. */
  values: GraphDataView<'float32'>;
  /** One uint32 per cell. The whole raster is valid (1) or missing (0) together. */
  validity: GraphDataView<'uint32'>;
  /**
   * Optional one-row float32. The calibrated forcing mean removed when alpha is zero and the
   * boundary is periodic or Neumann. Zero when the operator is nonsingular, NaN on invalid results.
   */
  removedMean?: GraphDataView<'float32'>;
  /**
   * invalidCount counts missing, nonfinite or subnormal input cells before mirroring, including
   * cells whose calibration would leave the supported range. complete is one when all
   * cells have been solved and none of the documented range or validity checks failed.
   */
  status?: GPUInvalidStatusPort & GPUCompletenessStatusPort;
};

export type GPURasterSpectralPoissonProps = {
  id?: string;
  /** Orthogonal planar grid, possibly rotated, reflected or anisotropic. */
  grid: GPURasterMetadata;
  /** Constant affine axis lengths across the raster. Defaults to uniform. */
  cellSizeMode?: 'uniform';
  /** One complete float32 buffer band of forcing values, with optional validity and calibration. */
  input: GPURasterBufferBand<'float32'>;
  /** Neumann and zero Dirichlet boundaries are on the outer cell faces. */
  boundary: GPURasterSpectralPoissonBoundary;
  /** Packed alpha from getGPURasterSpectralPoissonParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterSpectralPoissonOutput;
};

/**
 * Direct float32 solution of `(-laplacian + alpha) solution = forcing` using the separable,
 * affine-scaled five-point stencil. Periodic wraps, Neumann mirrors evenly (zero normal flux),
 * and Dirichlet mirrors oddly (zero value at each boundary face). When alpha is zero, periodic
 * and Neumann solves subtract the forcing mean and choose the zero-mean solution.
 *
 * Compile-time: id, grid, cellSizeMode, boundary, input band metadata and all view layouts.
 * Per-frame: forcing values, input validity and alpha. Raw and calibrated forcing must be zero
 * or normal float32. Periodic and Neumann solves exactly subtract a common offset when the
 * forcing shares one sign and lies within a factor of two. Power-of-two scaling uses the
 * maximum exponent of the original forcing and of the spectral response, respectively.
 * A frame is invalid if a nonzero scaled FFT input would be subnormal or if the reconstructed
 * solution would overflow. Periodic and Neumann frames are also invalid when the ratio of the
 * largest to the smallest nonconstant-mode divisor (including alpha) exceeds 2^22.
 * Caller views may have padding beyond the used rows.
 *
 * Each axis must be a power of two: 2–2048 periodic, 1–1024 mirrored, subject to device limits.
 * Mirroring stores four times as many complex samples per FFT field as the same periodic grid.
 */
export class GPURasterSpectralPoisson implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterSpectralPoissonProps;
  private readonly transform: SpectralPoissonTransform;

  constructor(props: GPURasterSpectralPoissonProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'input',
      'boundary',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'raster-spectral-poisson';
    this.id = id;
    validateRequirement(
      id,
      captured.boundary === 'periodic' ||
        captured.boundary === 'neumann' ||
        captured.boundary === 'dirichlet',
      "boundary must be 'periodic', 'neumann' or 'dirichlet'"
    );
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      "cellSizeMode must be 'uniform' (constant planar affine spacing)"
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
    validateSpectralPoissonPlanarCRS(id, grid.coordinateReferenceSystem);
    const mirrored = captured.boundary !== 'periodic';
    const maximumDimension = mirrored
      ? MAXIMUM_RASTER_SPECTRAL_POISSON_MIRRORED_DIMENSION
      : MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION;
    const minimumDimension = mirrored ? MINIMUM_TRANSFORM_SIDE / 2 : MINIMUM_TRANSFORM_SIDE;
    validatePowerOfTwo(id, 'grid.width', grid.width, minimumDimension, maximumDimension);
    validatePowerOfTwo(id, 'grid.height', grid.height, minimumDimension, maximumDimension);
    const cellCount = validateRasterGrid(id, grid);
    validateRasterGridOrthogonal(id, grid);
    const [columnX, rowX, , columnY, rowY] = grid.affine;
    const extensionFactor = mirrored ? 2 : 1;
    const width = grid.width * extensionFactor;
    const height = grid.height * extensionFactor;
    this.transform = {
      width,
      height,
      columnCoefficient: getAxisCoefficient(id, 'column', Math.hypot(columnX, columnY), width),
      rowCoefficient: getAxisCoefficient(id, 'row', Math.hypot(rowX, rowY), height)
    };

    validateRequirement(id, captured.input != null, 'input must supply a float32 buffer band');
    const inputFields = captureConstructionFields(captured.input, [
      'id',
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(id, inputFields.storage != null, 'input.storage must supply a buffer');
    const storage = captureConstructionFields(inputFields.storage, ['kind', 'values']);
    const input = {...inputFields, storage};
    validateRequirement(id, input.format === 'float32', "input.format must be 'float32'");
    validateRequirement(id, storage.kind === 'buffer', "input.storage.kind must be 'buffer'");
    validateRequirement(id, Boolean(input.id), 'input.id must be a nonempty band identifier');
    validateFiniteNumber(id, 'input.scale', input.scale ?? 1);
    validateFiniteNumber(id, 'input.offset', input.offset ?? 0);
    // NaN is also rejected directly from the forcing word, regardless of the nodata sentinel.
    if (input.noDataValue !== undefined && !Number.isNaN(input.noDataValue)) {
      validateFiniteNumber(id, 'input.noDataValue', input.noDataValue);
    }

    validateRequirement(
      id,
      captured.output != null,
      'output must supply values and validity views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'values',
      'validity',
      'removedMean',
      'status'
    ]);
    const statusFields = outputFields.status ?? {};
    validateStatusFields(
      id,
      statusFields,
      STATUS_FIELDS,
      () => 'output.status accepts only invalidCount and complete'
    );
    const status = captureConstructionFields(statusFields, STATUS_FIELDS);
    const output = {...outputFields, status};
    const inputViews = {
      'input.storage.values': input.storage.values,
      'input.validity': input.validity,
      parameters: captured.parameters
    };
    const outputViews = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.removedMean': output.removedMean,
      'output.status.invalidCount': status.invalidCount,
      'output.status.complete': status.complete
    };
    validateRasterView(id, 'input.storage.values', input.storage.values, 'float32', cellCount);
    if (input.validity) {
      validateRasterView(id, 'input.validity', input.validity, 'uint32', cellCount);
    }
    validateRasterView(
      id,
      'parameters',
      captured.parameters,
      'float32',
      GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH
    );
    validateRasterView(id, 'output.values', output.values, 'float32', cellCount);
    validateRasterView(id, 'output.validity', output.validity, 'uint32', cellCount);
    for (const [name, view] of Object.entries({
      'output.status.invalidCount': status.invalidCount,
      'output.status.complete': status.complete
    })) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
        validateViewLength(id, name, view, 1);
      }
    }
    if (output.removedMean) {
      validateSinglePackedView(output.removedMean, ['float32'], `${id} output.removedMean`, id);
      validateViewLength(id, 'output.removedMean', output.removedMean, 1);
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const outputs = Object.entries(outputViews);
    outputs.forEach(([name, view], index) =>
      validateGraphOutputsDisjointFromInputs(
        id,
        {[name]: view},
        Object.fromEntries(outputs.slice(index + 1))
      )
    );

    this.props = {...captured, grid, input, output};
    this.estimatedCommandNodeCount =
      getSpectralPoissonNodeAllowance(captured.boundary, output) +
      2 * makeGPUFFT2DStats(width, height).dispatchCountPerEncode;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, transform} = this;
    const {width, height} = transform;
    const views = [
      props.input.storage.values,
      props.input.validity,
      props.parameters,
      props.output.values,
      props.output.validity,
      props.output.removedMean,
      props.output.status?.invalidCount,
      props.output.status?.complete
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    const {limits} = graph.device;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid complex scratch',
      width * height * Float32Array.BYTES_PER_ELEMENT * 2,
      'reduce grid.width or grid.height'
    );
    const support = getAnalysisTransformSupport(graph.device, {width, height});
    validateRequirement(
      id,
      support.supported,
      `grid.width and grid.height must fit device FFT limits: ${support.reason}`
    );
    const requiredBindings = getSpectralPoissonStorageBindingCount(props.boundary, props.output);
    validateRequirement(
      id,
      requiredBindings <= limits.maxStorageBuffersPerShaderStage,
      `output diagnostics and solver need ${requiredBindings} storage bindings (device maxStorageBuffersPerShaderStage ${limits.maxStorageBuffersPerShaderStage})`
    );
    const reductionBytes =
      props.boundary === 'dirichlet'
        ? 2 * Uint32Array.BYTES_PER_ELEMENT
        : SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES;
    validateRequirement(
      id,
      reductionBytes <= limits.maxComputeWorkgroupStorageSize,
      `grid reduction needs ${reductionBytes} workgroup bytes (device maxComputeWorkgroupStorageSize ${limits.maxComputeWorkgroupStorageSize})`
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= SPECTRAL_POISSON_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= SPECTRAL_POISSON_WORKGROUP_SIZE,
      `grid reduction requires ${SPECTRAL_POISSON_WORKGROUP_SIZE} invocations in a 1D workgroup`
    );
    // The largest linear pass reads both components of every complex cell.
    const largestDispatch = Math.ceil((width * height * 2) / SPECTRAL_POISSON_WORKGROUP_SIZE);
    validateRequirement(
      id,
      largestDispatch <= limits.maxComputeWorkgroupsPerDimension ** 3,
      `grid complex response requires ${largestDispatch} workgroups (device maxComputeWorkgroupsPerDimension ${limits.maxComputeWorkgroupsPerDimension})`
    );
    const count = props.grid.width * props.grid.height;
    const forcing = getWordPrefix(graph, props.input.storage.values, count);
    const validity = props.input.validity && getWordPrefix(graph, props.input.validity, count);
    const parameters = getWordPrefix(
      graph,
      props.parameters,
      GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH
    );
    const values = getWordPrefix(graph, props.output.values, count);
    const outputValidity = getWordPrefix(graph, props.output.validity, count);
    validateRasterStorageBindings(
      graph,
      id,
      [
        forcing,
        validity,
        parameters,
        values,
        outputValidity,
        props.output.removedMean,
        props.output.status?.invalidCount,
        props.output.status?.complete
      ],
      {
        'exact mean bins':
          props.boundary === 'dirichlet'
            ? 0
            : SPECTRAL_POISSON_MEAN_BIN_COUNT * Int32Array.BYTES_PER_ELEMENT
      }
    );
    return getSpectralPoissonNodes(graph, id, props, transform, {
      forcing,
      validity,
      parameters,
      values,
      outputValidity
    });
  }
}

function getWordPrefix<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView,
  length: number
): GraphDataView<'uint32'> {
  return graph.createDataView(view.buffer, {format: 'uint32', byteOffset: view.byteOffset, length});
}

export type SpectralPoissonTransform = {
  width: number;
  height: number;
  columnCoefficient: number;
  rowCoefficient: number;
};

function getAxisCoefficient(id: string, axis: string, spacing: number, dimension: number): number {
  // Two times the normal threshold leaves room for rounding the first nonzero sine and product.
  const minimumCoefficient =
    (2 * MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA) / Math.sin(Math.PI / dimension) ** 2;
  const coefficient = Math.fround(4 / spacing ** 2);
  validateFiniteNumber(
    id,
    `grid.affine ${axis} 4 / spacing squared`,
    coefficient,
    minimumCoefficient,
    MAXIMUM_LAPLACIAN_AXIS_COEFFICIENT
  );
  return coefficient;
}

function validateRasterView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  minimumLength: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateRequirement(
    id,
    view.length >= minimumLength,
    `${name} must have at least ${minimumLength} rows`
  );
}
