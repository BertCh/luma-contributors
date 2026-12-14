// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureVarianceProductGrid,
  getVarianceInputShader,
  planVarianceInput,
  preflightVarianceProduct,
  snapshotVarianceProductStatus,
  validateVarianceProductPorts,
  validateVarianceProductView,
  type GPUVarianceProductInput,
  type GPUVarianceProductStatus,
  type VarianceInputPlan
} from './variance-products-inputs';
import {
  createPackedVarianceEstimateNode,
  createVarianceProductScratch,
  createVarianceProductStatusNode,
  VARIANCE_FINITE_WGSL,
  VARIANCE_NORMAL_TAIL_WGSL
} from './variance-products-kernels';
import {
  EXCEEDANCE_ID,
  GPU_RASTER_GAUSSIAN_EXCEEDANCE_PARAMETER_LENGTH
} from './variance-products-parameters';

/** Caller-owned outputs, with one row per cell and distinct backing buffers. */
export type GPURasterGaussianExceedanceOutput = {
  /** Strict exceedance probability in [0, 1], or NaN at invalid cells. */
  probability: GraphDataView<'float32'>;
  /** One for a usable probability, including an exact zero or one, otherwise zero. */
  validity: GraphDataView<'uint32'>;
  status: GPUVarianceProductStatus;
};

export type GPURasterGaussianExceedanceProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Cell estimates in the declared grid's order and in compatible units. */
  input: GPUVarianceProductInput;
  /** Per-frame threshold, packed by getGPURasterGaussianExceedanceParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterGaussianExceedanceOutput;
};

/**
 * Estimates the per-cell probability P(X > threshold) for X with the supplied Gaussian moments.
 * A zero variance is a point mass, so equality gives zero. Positive variance at equality gives
 * 0.5. Negative or subnormal variance words, missing inputs, and nonfinite thresholds produce
 * NaN and validity zero. A positive variance word must be at least 2^-126.
 * A supplied incomplete source suppresses all its cells. status.approximation is always one.
 *
 * Per-frame: all view contents, including threshold, optional live calibration, and producer status. Compile-time: grid,
 * input kind, band metadata, views and layouts. The caller aligns all data to this grid and matches
 * threshold units to the mean. No resampling or distribution fitting occurs.
 */
export class GPURasterGaussianExceedance implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly cellCount: number;
  private readonly input: VarianceInputPlan;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: Readonly<GPURasterGaussianExceedanceOutput>;

  constructor(props: GPURasterGaussianExceedanceProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? EXCEEDANCE_ID;
    this.id = id;
    const {grid, cellCount} = captureVarianceProductGrid(id, fields.grid);
    this.cellCount = cellCount;
    this.input = planVarianceInput(id, 'input', fields.input, grid, this.cellCount);
    const parameterLength = GPU_RASTER_GAUSSIAN_EXCEEDANCE_PARAMETER_LENGTH;
    validateVarianceProductView(
      id,
      'parameters',
      fields.parameters,
      'float32',
      parameterLength,
      parameterLength
    );
    this.parameters = fields.parameters;

    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, ['probability', 'validity', 'status']);
    const status = snapshotVarianceProductStatus(id, output.status);
    validateVarianceProductView(
      id,
      'output.probability',
      output.probability,
      'float32',
      this.cellCount
    );
    validateVarianceProductView(id, 'output.validity', output.validity, 'uint32', this.cellCount);
    this.output = {...output, status};
    validateVarianceProductPorts(
      id,
      {...this.input.views, parameters: this.parameters},
      this.getOutputViews(),
      {'input.mean.cameraParameters': this.input.sampling?.cameraParameters}
    );
  }

  private getOutputViews() {
    const {probability, validity, status} = this.output;
    return {
      'output.probability': probability,
      'output.validity': validity,
      'output.status.approximation': status.approximation,
      'output.status.inputIncomplete': status.inputIncomplete
    };
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, cellCount, input, parameters, output} = this;
    const operation = 'GPURasterGaussianExceedance';
    const shader = getVarianceInputShader(input);
    const scratchLength = cellCount * 2;
    preflightVarianceProduct(
      graph,
      id,
      {...input.views, parameters, ...this.getOutputViews()},
      scratchLength,
      scratchLength,
      Math.max(shader.bindings.length + 2, input.losses.length + 2, 4)
    );
    const packed = createVarianceProductScratch(graph, id, scratchLength);
    return [
      createVarianceProductStatusNode(graph, id, operation, output.status, input.losses),
      createPackedVarianceEstimateNode(
        graph,
        id,
        operation,
        'input',
        cellCount,
        shader,
        packed,
        output.status.inputIncomplete
      ),
      createWGSLKernelNode(graph, {
        id,
        operation,
        invocationCount: cellCount,
        bindings: [
          {name: 'packedEstimate', view: packed, access: 'read', type: 'f32'},
          {name: 'parameters', view: parameters, access: 'read', type: 'f32'},
          {name: 'probability', view: output.probability, access: 'read_write', type: 'f32'},
          {name: 'validity', view: output.validity, access: 'read_write', type: 'u32'}
        ],
        declarations: VARIANCE_FINITE_WGSL + VARIANCE_NORMAL_TAIL_WGSL,
        body: /* wgsl */ `
let packedIndex = packedEstimateOffset + index * 2u;
let cellMean = packedEstimate[packedIndex];
let cellVariance = packedEstimate[packedIndex + 1u];
let thresholdValue = parameters[parametersOffset];
var cellProbability = getNaN();
let usable = isFiniteValue(cellMean) && isUsableVariance(cellVariance) && isFiniteValue(thresholdValue);
if (usable) {
  if (cellVariance == 0.0) {
    cellProbability = select(0.0, 1.0, cellMean > thresholdValue);
  } else {
    let standardized = abs(thresholdValue - cellMean) / sqrt(cellVariance);
    let smallTail = getVarianceSmallNormalTail(standardized);
    cellProbability = select(smallTail, 1.0 - smallTail, cellMean > thresholdValue);
  }
}
probability[probabilityOffset + index] = cellProbability;
validity[validityOffset + index] = select(0u, 1u, usable);`
      })
    ];
  }
}
