// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {getAnalysisConvolutionSupport} from '../../analysis-core/kernels/analysis-spectral-limits';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {MAXIMUM_SKY_REDUCTION_NODES} from './guided-filter-nodes';
import {resolveGuidedFilterParameters} from './guided-filter-parameters';
import {
  checkSkyView,
  resolveSkyBand,
  resolveSkyCompleteStatus,
  resolveSkyRasterGrid,
  validateSkyDispatch,
  validateSkyRasterDevice,
  validateSkyScratch,
  type SkyRasterGrid
} from './sky-raster-validation';
import {resolveSkyResize} from './sky-resize';
import {getDefaultSkyModelGrid} from './sky-segmentation-parameters';
import {createSkySegmentationNodes} from './sky-segmentation-nodes';
import {resolveU2NetP} from './u2netp-plan';

export type GPUImageSkySegmentationOutput = {
  /** Row-major sky probability after refinement, in [0, 1]. Missing pixels receive NaN. */
  skyProbability: GraphDataView<'float32'>;
  /** Optional unrefined probability resampled to the input image grid. */
  rawSkyProbability?: GraphDataView<'float32'>;
  /** Row-major mask, 1 where the valid refined probability is at least 0.5. */
  skyMask: GraphDataView<'uint32'>;
  /** One at each pixel with a valid refined probability, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** One fractional row coordinate per column, measured from the upper edge. */
  skylineRow: GraphDataView<'float32'>;
  /** One per column. Zero means no falling crossing and the row is NaN. */
  skylineValidity: GraphDataView<'uint32'>;
  /** Complete certifies all probability pixels. A column can legitimately have no crossing. */
  status?: GPUCompletenessStatusPort;
};

export type GPUImageSkySegmentationProps = {
  id?: string;
  /** The WebGPU device that will run the graph. */
  device: Device;
  /** Row-major image grid. Increasing row goes down the photograph. */
  grid: SkyRasterGrid;
  /** Packed RGBA8, red in the low byte. Alpha is ignored. */
  image: GPURasterBufferBand<'uint32'>;
  /** Caller-supplied Rigi rigi-u2netp-1 safetensors, with F16 or F32 parameters. */
  weights: ArrayBuffer | Uint8Array;
  /** Network and coefficient grid. Defaults to the Rigi 512-pixel long side, rounded to multiples of 32 with a 64-pixel minimum axis. */
  modelSize?: SkyRasterGrid;
  /** Guided coefficient radius in model pixels, default min(3, max(modelWidth, modelHeight) - 1). */
  radius?: number;
  /** Static colour covariance regularization, default 2e-3. */
  epsilon?: number;
  /** Alternative to epsilon. One float32 from getGPURasterGuidedFilterParameterValues. */
  parameters?: GraphDataView<'float32'>;
  output: GPUImageSkySegmentationOutput;
};

/**
 * U²-Net-P with ImageNet input normalization and fast colour guided refinement near uncertain
 * boundaries. Reports the first sky-to-non-sky 0.5 crossing between adjacent pixel centers.
 * A zero image validity sample invalidates the result because the model mixes spatial evidence.
 *
 * Compile-time: device, grid and model size, checkpoint, radius, static epsilon and view topology.
 * Per-frame: image pixels, image validity and optional packed epsilon.
 */
export class GPUImageSkySegmentation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolveSkySegmentation>;

  constructor(props: GPUImageSkySegmentationProps) {
    this.plan = resolveSkySegmentation(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, device, inputs, outputs} = this.plan;
    validateRequirement(id, graph.device === device, 'device must match the target graph device');
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    return createSkySegmentationNodes(graph, this.plan);
  }
}

export type SkySegmentationPlan = ReturnType<typeof resolveSkySegmentation>;

function resolveSkySegmentation(props: GPUImageSkySegmentationProps) {
  const {
    id = 'image-sky-segmentation',
    device,
    grid,
    image,
    weights,
    modelSize,
    radius,
    epsilon,
    parameters,
    output
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'image',
    'weights',
    'modelSize',
    'radius',
    'epsilon',
    'parameters',
    'output'
  ]);
  validateSkyRasterDevice(id, device, 7);
  const imageGrid = resolveSkyRasterGrid(id, 'grid', grid);
  const modelGrid = resolveSkyRasterGrid(
    id,
    'modelSize',
    modelSize === undefined ? getDefaultSkyModelGrid(imageGrid) : modelSize
  );
  const {width, pixelCount} = imageGrid;
  validateSkyScratch(id, device, 'grid RGB and validity scratch', 4 * pixelCount);
  validateSkyScratch(id, device, 'modelSize RGB and validity scratch', 4 * modelGrid.pixelCount);
  const resize = {
    guide: resolveSkyResize(id, device, 'modelSize guide', 4, imageGrid, modelGrid),
    probability: resolveSkyResize(id, device, 'grid probability', 1, modelGrid, imageGrid),
    coefficients: resolveSkyResize(id, device, 'grid coefficients', 4, modelGrid, imageGrid)
  };
  validateSkyScratch(id, device, 'grid skyline segment offsets', width + 1);
  validateSkyDispatch(id, device, 'grid skyline segments', width);
  const bandSupport = getAnalysisConvolutionSupport(device, {
    width: modelGrid.width,
    height: modelGrid.height,
    kernelWidth: 3,
    kernelHeight: 3,
    strategy: 'direct',
    boundary: 'zero'
  });
  validateRequirement(
    id,
    bandSupport.supported,
    `modelSize must fit band convolution limits: ${bandSupport.reason ?? 'unsupported'}`
  );
  const source = resolveSkyBand(id, device, 'image', image, 'uint32', pixelCount);
  if (source.validity) validateSkyRasterDevice(id, device, 8);
  validateRequirement(
    id,
    parameters === undefined || epsilon === undefined,
    'parameters and epsilon are mutually exclusive'
  );
  if (parameters !== undefined) checkSkyView(id, device, 'parameters', parameters, 'float32', 1);
  const filter = resolveGuidedFilterParameters(
    id,
    device,
    modelGrid,
    radius ?? Math.min(3, Math.max(modelGrid.width, modelGrid.height) - 1),
    epsilon ?? 2e-3
  );
  validateRequirement(
    id,
    Boolean(output),
    'output must supply probability, mask, validity and skyline views'
  );
  const ports = captureConstructionFields(output, [
    'skyProbability',
    'rawSkyProbability',
    'skyMask',
    'validity',
    'skylineRow',
    'skylineValidity',
    'status'
  ]);
  const outputs: Record<string, GraphDataView | undefined> = {};
  for (const [name, format, length] of [
    ['skyProbability', 'float32', pixelCount],
    ['rawSkyProbability', 'float32', pixelCount],
    ['skyMask', 'uint32', pixelCount],
    ['validity', 'uint32', pixelCount],
    ['skylineRow', 'float32', width],
    ['skylineValidity', 'uint32', width]
  ] as const) {
    const view = ports[name];
    if (name !== 'rawSkyProbability' || view !== undefined) {
      checkSkyView(id, device, `output.${name}`, view, format, length);
      outputs[`output.${name}`] = view;
    }
  }
  const complete = resolveSkyCompleteStatus(id, device, ports.status);
  outputs['output.status.complete'] = complete;
  const inputs = {
    'image.storage.values': source.values,
    'image.validity': source.validity,
    parameters
  };
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.skylineRow': ports.skylineRow, 'output.skylineValidity': ports.skylineValidity},
    {'output.skyProbability': ports.skyProbability}
  );
  // One guide resize, one coefficient resize and two scalar resizes.
  const resizeNodes =
    resize.guide.commandNodeCount +
    resize.coefficients.commandNodeCount +
    2 * resize.probability.commandNodeCount;
  // Four band nodes, two input nodes, five output nodes, plus optional publication.
  const fixedNodes =
    resizeNodes +
    4 +
    2 +
    5 +
    filter.commandNodeCount +
    Number(!parameters) +
    Number(Boolean(ports.rawSkyProbability)) +
    (source.validity ? MAXIMUM_SKY_REDUCTION_NODES : 0) +
    (complete ? MAXIMUM_SKY_REDUCTION_NODES + 1 : 0);
  const network = resolveU2NetP(id, device, modelGrid, weights, fixedNodes);
  return {
    id,
    device,
    imageGrid,
    modelGrid,
    resize,
    source,
    parameters,
    filter,
    network,
    output: ports,
    complete,
    inputs,
    outputs,
    estimatedCommandNodeCount: fixedNodes + network.commandNodeCount
  };
}
