// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterMetadata,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureGraphCommandNodes,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterTextureBand} from '../raster-band-utils';
import type {
  GPUModelCapability,
  GPUModelMemoryEstimate,
  GPUModelTensorSize
} from './model-capability';
import {
  getModelHalfPackingBody,
  getModelInputKernel,
  getModelInputStatusKernel,
  MODEL_TENSOR_HALF_MODULE,
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorDispatch,
  validateModelTensorResources,
  validateModelTensorScratch,
  validateModelTensorView
} from './model-tensor-kernels';
import {
  packModelInputParameters,
  prepareModelTensor,
  selectModelBands,
  type GPUModelTensorGeometry
} from './model-tensor-parameters';

export type GPUModelTensorInputOutput = {
  /** Contiguous float32 elements, or two binary16 elements per uint32 (low half first). */
  tensor: GraphDataView<'float32'> | GraphDataView<'uint32'>;
  /** uint32, [1, height, width]. One means inside the unpadded tile and valid in every band. */
  validity: GraphDataView<'uint32'>;
  /** One means dense publication with well-formed parameter words. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUModelTensorInputProps = {
  id?: string;
  device: Device;
  model: GPUModelCapability;
  /** Optional aggregate budget for reported model weights and peak activations. */
  memoryBudgetBytes?: number;
  sourceGrid: GPURasterMetadata;
  /** Named bands on sourceGrid. Only channels in the model input schema are read. */
  bands: readonly GPURasterBand[];
  /** Unpadded tile dimensions. Defaults to sourceGrid dimensions. */
  modelSize?: GPUModelTensorSize;
  /** Half-pixel resize with edge clamping. Defaults to bilinear. */
  method?: 'nearest' | 'bilinear';
  /** Finite fill in normalized units. Defaults to zero. */
  fillValue?: number;
  /** Optional per-frame uint32 words from getGPUModelTensorInputParameterValues. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUModelTensorInputOutput;
};

/** Published GPURasterTextureToBuffer uses 8 by 8 workgroups for native channel gathering. */
const RASTER_TEXTURE_GATHER_WORKGROUP_AXIS = 8;

/**
 * Prepares one raster tile for a dense model. Compile-time: model schema, grid, modelSize, method,
 * band identifiers, formats, and all declared views. Per-frame: band values and validity, and the
 * parameters view (fill, normalization, raw nodata and calibration). Padding extends the right and
 * bottom. Zero padding writes zero. Reflection excludes the edge pixel and repeats singleton axes.
 * Calibration and centering use float32 before division. At extreme magnitudes, intermediate
 * overflow can invalidate a sample even when the normalized value would fit.
 */
export class GPUModelTensorInput implements GPUCommandNodeProducer {
  readonly id: string;
  readonly geometry: GPUModelTensorGeometry;
  readonly memory: GPUModelMemoryEstimate;
  readonly estimatedCommandNodeCount: number;
  private readonly model: GPUModelCapability;
  private readonly graph: GPUCommandGraph;
  private readonly bands: readonly GPURasterBand[];
  private readonly method: 'nearest' | 'bilinear';
  private readonly parameterValues: GraphDataView<'uint32'> | Uint32Array;
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly scratch: Readonly<Record<string, number>>;
  private readonly output: Readonly<GPUModelTensorInputOutput>;

  constructor(inputProps: GPUModelTensorInputProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'device',
      'model',
      'memoryBudgetBytes',
      'sourceGrid',
      'bands',
      'modelSize',
      'method',
      'fillValue',
      'parameters',
      'output'
    ]);
    const {device} = props;
    const id = props.id ?? 'model-tensor-input';
    const {model, geometry, memory} = prepareModelTensor(
      id,
      props.sourceGrid,
      props.model,
      device,
      props.modelSize,
      props.memoryBudgetBytes
    );
    const method = props.method ?? 'bilinear';
    validateRequirement(
      id,
      method === 'nearest' || method === 'bilinear',
      'method must be nearest or bilinear'
    );
    const bands = selectModelBands(id, model.input, props.bands);
    const parameterValues = packModelInputParameters(id, model.input, bands, props.fillValue);
    const isHalf = model.input.dtype === 'float16';
    const pixelCount = geometry.tensorGrid.width * geometry.tensorGrid.height;
    const sourceCellCount = geometry.sourceGrid.width * geometry.sourceGrid.height;

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply tensor, validity and status.complete'
    );
    const output = captureConstructionFields(props.output, ['tensor', 'validity', 'status']);
    validateRequirement(id, Boolean(output.status), 'output.status must supply complete');
    const status = captureWritableStatusFields(id, output.status, ['complete']);
    validateModelTensorView(
      id,
      'output.tensor',
      output.tensor,
      isHalf ? 'uint32' : 'float32',
      geometry.tensorWordCount
    );
    validateModelTensorView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    validateModelTensorView(id, 'output.status.complete', status.complete, 'uint32', 1);
    const graph = output.validity.buffer.graph as GPUCommandGraph;
    const inputs: Record<string, GraphDataView | undefined> = {parameters: props.parameters};
    if (props.parameters !== undefined) {
      validateModelTensorView(id, 'parameters', props.parameters, 'uint32', parameterValues.length);
    }
    let textureCount = 0;
    let hasBandValidity = false;
    for (const band of bands) {
      const name = `bands["${band.id}"]`;
      if (band.validity !== undefined) {
        validateModelTensorView(id, `${name}.validity`, band.validity, 'uint32', sourceCellCount);
        inputs[`${name}.validity`] = band.validity;
        hasBandValidity = true;
      }
      if (band.storage.kind === 'buffer') {
        validateModelTensorView(
          id,
          `${name}.storage.values`,
          band.storage.values,
          band.format,
          sourceCellCount
        );
        inputs[`${name}.storage.values`] = band.storage.values;
      } else {
        const textureBand = getNativeTextureBand(band);
        validateRequirement(
          id,
          textureBand.storage.view?.texture.graph === graph,
          `${name}.storage.view must belong to the output graph`
        );
        validateRasterTextureBand(`${id} ${name}`, textureBand, geometry.sourceGrid);
        textureCount++;
      }
    }
    const scratch: Record<string, number> = {};
    if (props.parameters === undefined) scratch['parameters'] = parameterValues.byteLength;
    if (isHalf) scratch['float16 tensor staging'] = pixelCount * bands.length * 4;
    if (textureCount > 0) scratch['texture gather staging'] = sourceCellCount * 4;
    this.callerViews = validateModelTensorResources(id, device, graph, inputs, {
      'output.tensor': output.tensor,
      'output.validity': output.validity,
      'output.status.complete': status.complete
    });
    validateModelTensorDispatch(
      id,
      device,
      pixelCount,
      textureCount > 0 || hasBandValidity ? 5 : 4
    );
    if (isHalf) validateModelTensorDispatch(id, device, geometry.tensorWordCount, 2);
    if (textureCount > 0) {
      const {limits} = device;
      validateMaximumCount(
        id,
        'texture gather workgroupSize.y',
        RASTER_TEXTURE_GATHER_WORKGROUP_AXIS,
        limits.maxComputeWorkgroupSizeY
      );
      validateMaximumCount(
        id,
        'texture gather sampled texture count',
        1,
        limits.maxSampledTexturesPerShaderStage
      );
      for (const [axis, size] of [
        ['width', geometry.sourceGrid.width],
        ['height', geometry.sourceGrid.height]
      ] as const) {
        validateMaximumCount(
          id,
          `sourceGrid.${axis} texture dimension`,
          size,
          limits.maxTextureDimension2D
        );
        validateMaximumCount(
          id,
          `sourceGrid.${axis} texture gather workgroup count`,
          Math.ceil(size / RASTER_TEXTURE_GATHER_WORKGROUP_AXIS),
          limits.maxComputeWorkgroupsPerDimension
        );
      }
    }
    const estimatedCommandNodeCount =
      bands.length + textureCount + Number(isHalf) + Number(!props.parameters) + 1;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.model = model;
    this.geometry = geometry;
    this.memory = memory;
    this.graph = graph;
    this.bands = bands;
    this.method = method;
    this.parameterValues = props.parameters ?? parameterValues;
    this.scratch = Object.freeze(scratch);
    this.output = Object.freeze({...output, status});
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, model, geometry, output, bands} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    validateModelTensorScratch(id, graph.device, this.scratch);
    const pixelCount = geometry.tensorGrid.width * geometry.tensorGrid.height;
    const elementCount = pixelCount * bands.length;
    const isHalf = model.input.dtype === 'float16';
    const {parameters, nodes} = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      this.parameterValues
    );
    const tensorValues = isHalf
      ? createTransientView(graph, `${id}-half-staging`, 'float32', elementCount)
      : output.tensor;
    for (const [channel, band] of bands.entries()) {
      const bandId = `${id}-band-${channel}`;
      const {values, validity} =
        band.storage.kind === 'buffer'
          ? {values: band.storage.values, validity: band.validity}
          : gatherTextureBand(graph, nodes, bandId, getNativeTextureBand(band));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: bandId,
          operation: id,
          variant: `tensor-input-${this.method}-${model.input.padding}`,
          invocationCount: pixelCount,
          workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
          bindings: [
            getWGSLKernelBinding('modelParameters', parameters),
            getWGSLKernelBinding('rasterValues', values),
            ...(validity ? [getWGSLKernelBinding('bandValidity', validity)] : []),
            getWGSLKernelBinding('tensorValues', tensorValues, 'read_write'),
            getWGSLKernelBinding('pixelValidity', output.validity, 'read_write')
          ],
          ...getModelInputKernel({
            geometry,
            channel,
            channelCount: bands.length,
            layout: model.input.layout,
            dtype: model.input.dtype,
            padding: model.input.padding,
            method: this.method,
            bandFormat: band.format,
            hasValidity: Boolean(validity)
          })
        })
      );
    }
    if (isHalf) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-pack-float16`,
          operation: id,
          variant: 'tensor-input-pack-float16',
          invocationCount: geometry.tensorWordCount,
          workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
          modules: [MODEL_TENSOR_HALF_MODULE],
          bindings: [
            getWGSLKernelBinding('floatValues', tensorValues),
            getWGSLKernelBinding('halfWords', output.tensor, 'read_write')
          ],
          body: getModelHalfPackingBody(elementCount)
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-complete`,
        operation: id,
        invocationCount: 1,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('modelParameters', parameters),
          getWGSLKernelBinding('complete', output.status.complete, 'read_write')
        ],
        ...getModelInputStatusKernel(
          bands.map(band => band.format),
          model.input.dtype
        )
      })
    );
    return nodes;
  }
}

function getNativeTextureBand(band: GPURasterBand): GPURasterTextureBand {
  // Apply runtime calibration and raw nodata in the model gather, after extracting native samples.
  return captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity'
  ]) as GPURasterTextureBand;
}

function gatherTextureBand<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  band: GPURasterTextureBand
) {
  const cellCount = band.storage.view.width * band.storage.view.height;
  const values = createTransientView(graph, `${id}-native-values`, band.format, cellCount);
  const validity = createTransientView(graph, `${id}-native-validity`, 'uint32', cellCount);
  const gather = new GPURasterTextureToBuffer({
    id: `${id}-gather-texture`,
    input: band,
    output: values,
    outputValidity: validity
  });
  nodes.push(...captureGraphCommandNodes(graph, () => gather.addToGraph(graph)));
  return {values, validity};
}
