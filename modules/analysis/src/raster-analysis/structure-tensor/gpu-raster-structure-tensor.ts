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
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {
  GPUCompactOutput,
  GPUStatusScalar
} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph
} from '../raster-band-utils';
import {getStructureTensorNodes} from './raster-structure-tensor-nodes';
import {
  getStructureTensorCellCount,
  getStructureTensorGaussianWeights,
  getStructureTensorGradientTransform,
  GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH,
  MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS,
  MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA
} from './structure-tensor-parameters';

/** Up to four 256-wide scan levels and three passes to propagate their offsets. */
const CORNER_SCAN_NODE_ALLOWANCE = 7;

/** Optional compact peaks, in ascending source-cell order. Only the first status.count are live. */
export type GPURasterStructureTensorCornerOutput = {
  /** Zero-based row-major cell indices, independent of the affine's direction. */
  ids: GPUCompactOutput['ids'];
  status: {
    count: GPUStatusScalar;
    /** Exact number of peaks before truncation. */
    requiredCount: GPUStatusScalar;
    overflow: GPUStatusScalar;
  };
};

/** Dense views have one row per cell and share the input grid and affine. */
export type GPURasterStructureTensorOutput = {
  /** Packed [Axx, Axy, Ayy] in the affine's world x/y basis. */
  tensor: GraphDataView<'float32x3'>;
  /** Packed [largest, smallest]; the smallest eigenvalue is the Shi–Tomasi response. */
  eigenvalues: GraphDataView<'float32x2'>;
  /** (largest - smallest)/(largest + smallest), or zero for a zero tensor. */
  coherence: GraphDataView<'float32'>;
  /** Dominant gradient axis in radians from world +x toward +y, modulo pi. */
  orientation: GraphDataView<'float32'>;
  /** det(A) - harrisK * trace(A)^2. */
  harrisResponse: GraphDataView<'float32'>;
  /** 1 for a usable tensor and responses; invalid cells have NaN in all dense float views. */
  validity: GraphDataView<'uint32'>;
  corners?: GPURasterStructureTensorCornerOutput;
};

export type GPURasterStructureTensorProps = {
  id?: string;
  input: GPURasterBand;
  grid: GPURasterMetadata;
  /** Planar coordinates in the native units of the raster affine. */
  spatialContext?: GPUSpatialContext;
  /** Only uniform (native affine units) is supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Raw Sobel (default) or central differences divided by two. */
  gradientOperator?: 'sobel' | 'central-difference';
  /** Gaussian standard deviation in pixels, default 1. Zero disables integration. */
  integrationSigma?: number;
  /** Edge-repeating reflect (default) or clamp to the nearest edge pixel. */
  boundaryMode?: 'nearest' | 'reflect';
  /** Radius of the square peak window in pixels. Defaults to 1. */
  cornerSuppressionRadius?: number;
  /** Response scanned by peak suppression. Defaults to Harris. */
  cornerResponse?: 'harris' | 'shi-tomasi';
  /** Values from getGPURasterStructureTensorParameterValues, packed for the input grid. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterStructureTensorOutput;
};

/** @internal Compile-time defaults resolved before graph declaration. */
export type PreparedStructureTensorProps = GPURasterStructureTensorProps &
  Required<
    Pick<
      GPURasterStructureTensorProps,
      'gradientOperator' | 'boundaryMode' | 'cornerSuppressionRadius' | 'cornerResponse'
    >
  >;

/**
 * Forms a single-band raster structure tensor from world-space gradients.
 *
 * Preserves input row order, and transforms pixel derivatives by the affine's inverse transpose
 * before taking outer products. Native sample differences are taken before scale, and the
 * additive calibration offset cancels. Rotation, unequal pixel sizes, negative axes and shear are
 * supported. Translation is irrelevant. Gaussian integration uses a separable square pixel
 * window of radius floor(4 * integrationSigma + 0.5). Scales are in source pixels.
 *
 * A derivative needs a valid center and all of its nonzero stencil taps. Both derivatives must
 * be usable at a cell. Integration omits unusable neighbor gradients, with one shared weight
 * normalization after both passes. An unusable center stays invalid. Latitude-dependent
 * cell sizes and geodesic angles are outside this planar coordinate model. An encoded singular
 * or non-finite affine basis invalidates the entire frame. Dense results outside float32 range
 * are invalid. An outer product outside float32 range invalidates any output whose integration
 * window gives it positive weight, even when Gaussian averaging could make the result fit.
 * Subnormal values follow the device's float32 behavior.
 *
 * Orientation is the principal gradient axis in [-pi/2, pi/2], with +pi/2 chosen for a vertical
 * axis and 0 for an exactly isotropic tensor. Integrated Harris determinants within the
 * float32 rounding bound are treated as zero. Peak ties within the clipped window go to the earliest
 * row-major cell. The list retains the first peaks in row-major order up to capacity.
 *
 * The caller provides a separate buffer for each writable view, disjoint from the inputs.
 *
 * Per-frame: input values and validity, parameter contents (affine basis, Harris k, threshold).
 * Compile-time: grid shape, spatial context and cell size mode, gradient operator, integration
 * sigma, boundary mode, corner window and response, band metadata, and view identities/shapes.
 */
export class GPURasterStructureTensor implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: PreparedStructureTensorProps;
  private readonly weights: readonly number[];
  private readonly cellCount: number;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPURasterStructureTensorProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'input',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'gradientOperator',
      'integrationSigma',
      'boundaryMode',
      'cornerSuppressionRadius',
      'cornerResponse',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'GPURasterStructureTensor';
    const grid = snapshotRasterGrid(captured.grid);
    const input = Object.freeze(snapshotRasterBand(captured.input));
    const dense = captureConstructionFields(captured.output, [
      'tensor',
      'eigenvalues',
      'coherence',
      'orientation',
      'harrisResponse',
      'validity',
      'corners'
    ]);
    const corners = dense.corners && captureConstructionFields(dense.corners, ['ids', 'status']);
    if (corners) {
      validateRequirement(
        id,
        corners.status !== null && typeof corners.status === 'object',
        'output.corners.status must contain count, requiredCount and overflow uint32 views'
      );
    }
    const output = Object.freeze({
      ...dense,
      corners:
        corners &&
        Object.freeze({
          ids: corners.ids,
          status: captureWritableStatusFields(
            id,
            corners.status,
            ['count', 'requiredCount', 'overflow'],
            'output.corners.status'
          )
        })
    });
    const cellCount = getStructureTensorCellCount(id, grid);
    const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext);
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const gradientOperator = captured.gradientOperator ?? 'sobel';
    const integrationSigma = captured.integrationSigma ?? 1;
    const boundaryMode = captured.boundaryMode ?? 'reflect';
    const cornerSuppressionRadius = captured.cornerSuppressionRadius ?? 1;
    const cornerResponse = captured.cornerResponse ?? 'harris';
    validateRequirement(id, cellSizeMode === 'uniform', 'cellSizeMode must be uniform');
    validateRequirement(
      id,
      gradientOperator === 'sobel' || gradientOperator === 'central-difference',
      'gradientOperator must be sobel or central-difference'
    );
    validateRequirement(
      id,
      Number.isFinite(integrationSigma) &&
        integrationSigma >= 0 &&
        integrationSigma <= MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA,
      `integrationSigma must be in [0, ${MAXIMUM_STRUCTURE_TENSOR_INTEGRATION_SIGMA}]`
    );
    validateRequirement(
      id,
      boundaryMode === 'nearest' || boundaryMode === 'reflect',
      'boundaryMode must be nearest or reflect'
    );
    validateCapacity(
      id,
      'cornerSuppressionRadius',
      cornerSuppressionRadius,
      0,
      MAXIMUM_STRUCTURE_TENSOR_CORNER_SUPPRESSION_RADIUS
    );
    validateRequirement(
      id,
      cornerResponse === 'harris' || cornerResponse === 'shi-tomasi',
      'cornerResponse must be harris or shi-tomasi'
    );
    getStructureTensorGradientTransform(id, grid);
    new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});
    if (input.scale !== undefined) validateFiniteNumber(id, 'input.scale', input.scale);
    if (input.offset !== undefined) validateFiniteNumber(id, 'input.offset', input.offset);
    if (input.storage.kind === 'texture') {
      validateRequirement(
        id,
        (input.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'input.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }

    const parameters = captured.parameters;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, GPU_RASTER_STRUCTURE_TENSOR_PARAMETER_LENGTH);
    const denseViews = [
      ['output.tensor', output.tensor, 'float32x3'],
      ['output.eigenvalues', output.eigenvalues, 'float32x2'],
      ['output.coherence', output.coherence, 'float32'],
      ['output.orientation', output.orientation, 'float32'],
      ['output.harrisResponse', output.harrisResponse, 'float32'],
      ['output.validity', output.validity, 'uint32']
    ] as const;
    const outputViews: [string, GraphDataView][] = denseViews.map(([name, view, format]) => {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, cellCount);
      return [name, view];
    });
    if (output.corners) {
      const {ids, status} = output.corners;
      validateCompactOutput(id, output.corners, 'output.corners');
      validateViewLength(id, 'output.corners.status.requiredCount', status.requiredCount, 1);
      validateCapacity(id, 'output.corners.ids.length', ids.length, 0, cellCount);
      outputViews.push(
        ['output.corners.ids', ids],
        ['output.corners.status.count', status.count],
        ['output.corners.status.requiredCount', status.requiredCount],
        ['output.corners.status.overflow', status.overflow]
      );
    }
    const inputViews = {
      'input.storage.values': input.storage.kind === 'buffer' ? input.storage.values : undefined,
      'input.validity': input.validity,
      parameters
    };
    validateGraphOutputsDisjointFromInputs(id, Object.fromEntries(outputViews), inputViews);
    for (const [index, [name, view]] of outputViews.entries()) {
      validateGraphOutputsDisjointFromInputs(
        id,
        {[name]: view},
        Object.fromEntries(outputViews.slice(index + 1))
      );
    }

    this.id = id;
    this.props = Object.freeze({
      ...captured,
      input,
      grid,
      spatialContext,
      cellSizeMode,
      gradientOperator,
      integrationSigma,
      boundaryMode,
      cornerSuppressionRadius,
      cornerResponse,
      output
    });
    this.weights = getStructureTensorGaussianWeights(integrationSigma);
    this.cellCount = cellCount;
    this.bindingViews = {
      ...inputViews,
      ...Object.fromEntries(outputViews.filter(([, view]) => view.length > 0))
    };
    this.estimatedCommandNodeCount =
      (input.storage.kind === 'texture' ? 1 : 0) +
      (this.weights.length > 1 ? 5 : 3) +
      (output.corners ? CORNER_SCAN_NODE_ALLOWANCE + 3 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    validateGraphViewsBelongToGraph(id, graph, [props.output.corners?.ids]);
    const scratchByteLength = cellCount * 4 * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid tensor scratch',
      scratchByteLength,
      'reduce grid.width or grid.height'
    );
    validateMaximumCount(
      id,
      'grid tensor scratch byteLength',
      scratchByteLength,
      graph.device.limits.maxBufferSize
    );
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    return getStructureTensorNodes(graph, id, props, this.weights, cellCount);
  }
}
