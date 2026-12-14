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
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../raster-band-utils';
import {createStructureTensorNode, createTensorFieldEigenNode} from './tensor-field-eigen-kernels';
import {createTensorFieldSuperquadricNode} from './tensor-field-superquadric';
import {
  GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS,
  GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS,
  GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH,
  TENSOR_FIELD_EIGEN_ID,
  validateTensorFieldEigenShape
} from './tensor-field-eigen-parameters';

// The published raster neighborhood and texture gather dispatch 8×8 tiles in luma.gl 10.
const GRADIENT_CONVERSION_TILE_SIZE = 8;

/** Fixed-size caller-owned outputs. Every row is rewritten each submission. */
export type GPUTensorFieldEigenOutput = {
  /** Signed eigenvalues in descending algebraic order, dimension values per tensor. */
  eigenvalues: GraphDataView<'float32'>;
  /** Right-handed rotation, packed column-major, dimension squared components per tensor. */
  eigenvectors: GraphDataView<'float32'>;
  /** One-sigma semiaxes sqrt(abs(eigenvalue)), paired with the rotation columns. */
  axes: GraphDataView<'float32'>;
  /** Fractional anisotropy, Westin linear, planar and spherical coefficients, in that order. */
  anisotropy: GraphDataView<'float32x4'>;
  /** Superquadric shape tuple (alpha, beta, betaPrime, poleAxis) in the published eigenbasis.
   * In 3D use the z-pole parameterization for column 2 and rotate (x, y, z) to (z, -y, x)
   * for column 0. Use the hybrid parameterization when betaPrime differs from beta.
   * In 2D, use alpha for both signed sine/cosine powers and ignore the pole. */
  superquadric: GraphDataView<'float32x4'>;
  /** Zero is invalid. Otherwise bit 0 is validity, bit 1 is converged, bit 2 is
   * iterationLimitReached and bits 8–11 hold iterationCount. All other bits are zero. */
  validity: GraphDataView<'uint32'>;
};

/** Precomputed, co-registered gradient components in the same orthonormal basis and units. */
export type GPUTensorFieldEigenRasterGradient = {
  grid: GPURasterMetadata;
  column: GPURasterBand;
  row: GPURasterBand;
  /** Clipped square box radius in cells, 0–4, default 0. */
  smoothingRadius?: number;
};

/** Packed tensors or a two-component raster gradient, with one result per row or cell. */
export type GPUTensorFieldEigenProps = {
  id?: string;
  /** Local Jacobi sweep budget, 0–10, default 10. */
  maximumIterations?: number;
  /** One float32 value from getGPUTensorFieldEigenParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Nonzero keeps an output row. On the gradient route, band validity governs the smoothing window. */
  mask?: GraphDataView<'uint32'>;
  output: GPUTensorFieldEigenOutput;
} & (
  | {
      dimension: 2 | 3;
      tensorCount: number;
      /** Row-major upper triangle: [xx, xy, yy] or [xx, xy, xz, yy, yz, zz]. The 3D
       * order matches GPUPointCloudFeatures and GPUSplatPrincipalAxes covariance outputs. */
      tensors: GraphDataView<'float32'>;
      gradient?: never;
    }
  | {
      dimension: 2;
      gradient: GPUTensorFieldEigenRasterGradient;
      tensors?: never;
      tensorCount?: never;
    }
);

/**
 * Decomposes a field of real symmetric tensors, one invocation per row. The shared cyclic Jacobi
 * solver stops per row on the relative off-diagonal criterion or at the sweep budget. A budget
 * exit publishes the current diagonal and basis, with the limit bit set. The eigenvalue of each
 * axis is signed. The first one (2D) or two (3D) axes have nonnegative largest-magnitude components;
 * ties prefer the lowest coordinate. The last axis makes the rotation right-handed. Repeated
 * eigenvalues have a deterministic basis for fixed arithmetic, with no unique orientation across
 * perturbations of the tensor. Float32 error is measured relative to tensor scale, and eigenvector
 * sensitivity increases as eigengaps close. Subnormals can flush to zero on the device.
 *
 * Fractional anisotropy uses the signed n-dimensional spectrum. It may exceed 1 for indefinite
 * tensors. Westin coefficients use trace-normalized sorted magnitudes (in 2D, pad with zero).
 * The all-zero tensor gives four zero measures and unit shape exponents. The 3D shape uses
 * Kindlmann (2004), Eq. 7 at sharpness 1, and Schultz and Kindlmann (2010), Fig. 5(d) for
 * mixed signs. Shape exponents on budget-limited rows describe the provisional diagonal.
 * A row rejected by its mask, nonfinite inputs or
 * tolerance, or an out-of-range tolerance has validity zero and NaN numeric outputs. Near the
 * float32 range boundary, both shifted tensors must pass a positive semidefiniteness check before
 * iteration. Coupled rows within the check's rounding margin also have zero validity, while
 * isolated diagonals may reach the exact limit. A usable budget-limited row has nonzero validity and requires checking the
 * iterationLimitReached bit before use as a converged eigensystem.
 *
 * The raster route averages gradient outer products at valid centers over valid neighboring
 * pairs, with a clipped square window and no edge replication. It honours band validity and
 * calibration. Gradients are supplied in physical or pixel units in a common orthonormal basis.
 * The radius is measured in cells, and the contributor performs no coordinate transformation or
 * derivative. The caller applies cell spacing while computing physical gradients.
 *
 * Compile-time: dimensions, tensor count, maximumIterations, raster grid/band metadata and
 * smoothingRadius, mask presence and all view layouts. Per-frame: tensor or gradient samples,
 * band validity, mask contents and parameters. Output buffers must be separate from inputs,
 * and output binding ranges must be disjoint.
 */
export class GPUTensorFieldEigen implements GPUCommandNodeProducer {
  readonly id: string;
  /** A solve and shape pass, optionally with a structure pass and up to two band conversions. */
  readonly estimatedCommandNodeCount: number;
  private readonly dimension: 2 | 3;
  private readonly tensorCount: number;
  private readonly maximumIterations: number;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly mask?: GraphDataView<'uint32'>;
  private readonly tensors?: GraphDataView<'float32'>;
  private readonly gradient?: Readonly<Required<GPUTensorFieldEigenRasterGradient>>;
  private readonly output: Readonly<GPUTensorFieldEigenOutput>;

  constructor(props: GPUTensorFieldEigenProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'dimension',
      'tensorCount',
      'tensors',
      'gradient',
      'maximumIterations',
      'parameters',
      'mask',
      'output'
    ]);
    const id = captured.id ?? TENSOR_FIELD_EIGEN_ID;
    this.id = id;
    this.dimension = captured.dimension;
    this.maximumIterations = captured.maximumIterations ?? GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS;
    this.parameters = captured.parameters;
    this.mask = captured.mask;
    this.tensors = captured.tensors;
    validateRequirement(
      id,
      (captured.gradient != null &&
        this.tensors === undefined &&
        captured.tensorCount === undefined) ||
        (captured.gradient === undefined && this.tensors != null),
      'tensors or gradient must supply exactly one input; tensorCount belongs to the tensors route'
    );
    validateRequirement(id, captured.output != null, 'output must supply the six result views');
    this.output = captureConstructionFields(captured.output, [
      'eigenvalues',
      'eigenvectors',
      'axes',
      'anisotropy',
      'superquadric',
      'validity'
    ]);

    if (captured.gradient) {
      const gradient = captureConstructionFields(captured.gradient, [
        'grid',
        'column',
        'row',
        'smoothingRadius'
      ]);
      validateRequirement(id, this.dimension === 2, 'dimension must be 2 for gradient input');
      validateRequirement(
        id,
        gradient.grid?.affine != null,
        'gradient.grid must provide raster metadata with a six-value affine'
      );
      validateRequirement(
        id,
        gradient.column?.storage != null,
        'gradient.column must be a raster band with storage'
      );
      validateRequirement(
        id,
        gradient.row?.storage != null,
        'gradient.row must be a raster band with storage'
      );
      this.gradient = Object.freeze({
        grid: snapshotRasterGrid(gradient.grid),
        column: Object.freeze(snapshotRasterBand(gradient.column)),
        row: Object.freeze(snapshotRasterBand(gradient.row)),
        smoothingRadius: gradient.smoothingRadius ?? 0
      });
      this.tensorCount = validateRasterGrid(`${id} gradient`, this.gradient.grid);
      validateCapacity(
        id,
        'gradient.smoothingRadius',
        this.gradient.smoothingRadius,
        0,
        GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS
      );
      validateGradientBand(
        id,
        'gradient.column',
        this.gradient.column,
        this.gradient.grid,
        this.tensorCount
      );
      validateGradientBand(
        id,
        'gradient.row',
        this.gradient.row,
        this.gradient.grid,
        this.tensorCount
      );
    } else {
      this.tensorCount = captured.tensorCount ?? Number.NaN;
    }
    validateTensorFieldEigenShape(
      id,
      this.dimension,
      this.tensorCount,
      this.maximumIterations,
      this.gradient ? 'gradient.grid cell count' : 'tensorCount'
    );
    this.estimatedCommandNodeCount = this.gradient ? 5 : this.tensorCount > 0 ? 2 : 0;

    const {dimension, tensorCount, output} = this;
    if (this.tensors) {
      validateTensorView(
        id,
        'tensors',
        this.tensors,
        'float32',
        (tensorCount * dimension * (dimension + 1)) / 2
      );
    }
    validateTensorView(
      id,
      'parameters',
      this.parameters,
      'float32',
      GPU_TENSOR_FIELD_EIGEN_PARAMETER_LENGTH
    );
    if (this.mask !== undefined) validateTensorView(id, 'mask', this.mask, 'uint32', tensorCount);
    validateTensorView(
      id,
      'output.eigenvalues',
      output.eigenvalues,
      'float32',
      tensorCount * dimension
    );
    validateTensorView(
      id,
      'output.eigenvectors',
      output.eigenvectors,
      'float32',
      tensorCount * dimension ** 2
    );
    validateTensorView(id, 'output.axes', output.axes, 'float32', tensorCount * dimension);
    validateTensorView(id, 'output.anisotropy', output.anisotropy, 'float32x4', tensorCount);
    validateTensorView(id, 'output.superquadric', output.superquadric, 'float32x4', tensorCount);
    validateTensorView(id, 'output.validity', output.validity, 'uint32', tensorCount);
    const namedOutputs = {
      'output.eigenvalues': output.eigenvalues,
      'output.eigenvectors': output.eigenvectors,
      'output.axes': output.axes,
      'output.anisotropy': output.anisotropy,
      'output.superquadric': output.superquadric,
      'output.validity': output.validity
    };
    validateGraphOutputsDisjointFromInputs(id, namedOutputs, {
      tensors: this.tensors,
      parameters: this.parameters,
      mask: this.mask,
      'gradient.column.storage.values':
        this.gradient?.column.storage.kind === 'buffer'
          ? this.gradient.column.storage.values
          : undefined,
      'gradient.column.validity': this.gradient?.column.validity,
      'gradient.row.storage.values':
        this.gradient?.row.storage.kind === 'buffer' ? this.gradient.row.storage.values : undefined,
      'gradient.row.validity': this.gradient?.row.validity
    });
    if (tensorCount > 0)
      validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, dimension, tensorCount, maximumIterations, parameters, output, mask, gradient} =
      this;
    let tensors = this.tensors;
    if (tensorCount === 0) {
      validateGraphViewsBelongToGraph(id, graph, [
        tensors,
        parameters,
        mask,
        ...Object.values(output)
      ]);
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, {
      tensors,
      parameters,
      mask,
      ...output,
      'gradient.column.storage.values':
        gradient?.column.storage.kind === 'buffer' ? gradient.column.storage.values : undefined,
      'gradient.column.validity': gradient?.column.validity,
      'gradient.row.storage.values':
        gradient?.row.storage.kind === 'buffer' ? gradient.row.storage.values : undefined,
      'gradient.row.validity': gradient?.row.validity
    });
    const nodes: GPUCommandNode<Parameters>[] = [];
    if (gradient) {
      const {grid, smoothingRadius} = gradient;
      validateRasterBandBelongsToGraph(`${id} gradient.column`, graph, gradient.column, []);
      validateRasterBandBelongsToGraph(`${id} gradient.row`, graph, gradient.row, []);
      validateGradientConversions(graph, id, gradient);
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'gradient.grid tensor scratch',
        tensorCount * 3 * Float32Array.BYTES_PER_ELEMENT,
        'use a smaller raster grid'
      );
      const column = getRasterBufferBandNodes(
        graph,
        `${id}-column`,
        gradient.column,
        grid,
        'reuse-canonical'
      );
      const row = getRasterBufferBandNodes(
        graph,
        `${id}-row`,
        gradient.row,
        grid,
        'reuse-canonical'
      );
      tensors = createTransientView(graph, `${id}-structure-tensors`, 'float32', 3 * tensorCount);
      nodes.push(
        ...column.nodes,
        ...row.nodes,
        createStructureTensorNode(graph, {
          id,
          width: grid.width,
          height: grid.height,
          radius: smoothingRadius,
          column: column.band.storage.values,
          row: row.band.storage.values,
          columnValidity: column.band.validity!,
          rowValidity: row.band.validity!,
          tensors
        })
      );
    }
    nodes.push(
      createTensorFieldEigenNode(graph, {
        id,
        dimension,
        tensorCount,
        maximumIterations,
        parameters,
        mask,
        tensors: tensors!,
        output
      }),
      createTensorFieldSuperquadricNode(graph, {id, dimension, tensorCount, output})
    );
    return nodes;
  }
}

function validateTensorView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x4' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

function validateGradientBand(
  id: string,
  name: string,
  band: GPURasterBand,
  grid: GPURasterMetadata,
  tensorCount: number
): void {
  const label = `${id} ${name}`;
  if (band.storage.kind === 'buffer') {
    validateRequirement(
      id,
      band.storage.values != null,
      `${name}.storage.values must supply a packed raster view`
    );
  } else if (band.storage.kind === 'texture') {
    validateRequirement(
      id,
      band.storage.view != null,
      `${name}.storage.view must supply a raster texture view`
    );
  }
  validateRasterBand(band, grid, label);
  validateRequirement(
    id,
    Number.isFinite(Math.fround(band.scale ?? 1)),
    `${name}.scale must fit in finite float32`
  );
  validateRequirement(
    id,
    Number.isFinite(Math.fround(band.offset ?? 0)),
    `${name}.offset must fit in finite float32`
  );
  if (band.storage.kind === 'buffer') {
    validateSinglePackedView(band.storage.values, [band.format], `${label}.storage.values`);
    validateViewLength(id, `${name}.storage.values`, band.storage.values, tensorCount);
  }
  if (band.validity !== undefined) {
    validateSinglePackedView(band.validity, ['uint32'], `${label}.validity`);
    validateViewLength(id, `${name}.validity`, band.validity, tensorCount);
  }
  if (band.storage.kind === 'texture') {
    validateRasterTextureBand(label, band, grid);
  } else {
    // The published raster validates the band's no-data representation and graph ownership.
    new GPURaster({id: label, metadata: grid, bands: [band]});
  }
}

function validateGradientConversions<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  gradient: Readonly<Required<GPUTensorFieldEigenRasterGradient>>
): void {
  const conversions = [gradient.column, gradient.row].filter(
    band =>
      band.storage.kind !== 'buffer' ||
      band.format !== 'float32' ||
      !band.validity ||
      band.scale !== undefined ||
      band.offset !== undefined ||
      band.noDataValue !== undefined
  );
  if (conversions.length === 0) return;
  const limits = graph.device.limits;
  const tileSize = GRADIENT_CONVERSION_TILE_SIZE;
  validateMaximumCount(
    id,
    'gradient.grid.width conversion workgroups',
    Math.ceil(gradient.grid.width / tileSize),
    limits.maxComputeWorkgroupsPerDimension
  );
  validateMaximumCount(
    id,
    'gradient.grid.height conversion workgroups',
    Math.ceil(gradient.grid.height / tileSize),
    limits.maxComputeWorkgroupsPerDimension
  );
  validateMaximumCount(
    id,
    'gradient band conversion tile width',
    tileSize,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'gradient band conversion tile height',
    tileSize,
    limits.maxComputeWorkgroupSizeY
  );
  validateMaximumCount(
    id,
    'gradient band conversion tile invocations',
    tileSize ** 2,
    limits.maxComputeInvocationsPerWorkgroup
  );
  if (conversions.some(band => band.storage.kind === 'buffer')) {
    validateMaximumCount(
      id,
      'gradient band conversion workgroup storage bytes',
      tileSize ** 2 * 2 * Float32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize
    );
  }
}
