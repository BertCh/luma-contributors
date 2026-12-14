// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '../../analysis-core/contracts/raster-band';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUModelCapability, GPUModelMemoryEstimate} from './model-capability';
import {
  getModelOutputKernel,
  MODEL_TENSOR_HALF_MODULE,
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorDispatch,
  validateModelTensorResources,
  validateModelTensorView
} from './model-tensor-kernels';
import {
  getTensorElementCount,
  prepareModelTensor,
  type GPUModelTensorGeometry
} from './model-tensor-parameters';

export type GPUModelTensorOutputOutput = {
  /** Planar float32 bands in schema order. Invalid values are NaN. */
  values?: GraphDataView<'float32'>;
  /** uint32 ids for a class-id tensor or argmax of score bands. Invalid is 0xffffffff. */
  classIds?: GraphDataView<'uint32'>;
  /** uint32, one per source pixel. Nonzero means a valid prediction in every published band. */
  validity: GraphDataView<'uint32'>;
  /** Completeness of raster publication, including any supplied prediction completeness. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUModelTensorOutputProps = {
  id?: string;
  device: Device;
  model: GPUModelCapability;
  /** Optional aggregate budget for reported model weights and peak activations. */
  memoryBudgetBytes?: number;
  /** Reuse GPUModelTensorInput.geometry or supply the same source grid and unpadded size. */
  geometry: Pick<GPUModelTensorGeometry, 'sourceGrid' | 'modelSize'>;
  /** Contiguous float32 elements, binary16 as packed uint32 words, or uint32 class ids. */
  predictions: GraphDataView<'float32'> | GraphDataView<'uint32'>;
  /** Spatial mask produced by GPUModelTensorInput, sampled at the nearest unpadded input pixel. */
  inputValidity: GraphDataView<'uint32'>;
  /** Mask on the full prediction grid. Omit to derive tap validity from its nearest input center. */
  predictionValidity?: GraphDataView<'uint32'>;
  /** Optional exact source mask, applied after resizing the input mask back to the source grid. */
  sourceValidity?: GraphDataView<'uint32'>;
  /** An incomplete prediction invalidates all raster cells and clears output.status.complete. */
  predictionStatus?: Required<GPUCompletenessStatusPort>;
  /** Defaults to nearest for class ids and bilinear for dense continuous predictions. */
  method?: 'nearest' | 'bilinear';
  /** Apply stable softmax after resampling logits. Requires output.values. */
  softmax?: boolean;
  output: GPUModelTensorOutputOutput;
};

/**
 * Maps one dense prediction tile to its source raster grid. Compile-time: model and geometry,
 * resampling, softmax, and all declared views. Per-frame: prediction values, masks and completeness.
 * Argmax uses resampled scores and breaks ties in favor of the first class. Class ids use nearest.
 */
export class GPUModelTensorOutput implements GPUCommandNodeProducer {
  readonly id: string;
  readonly geometry: GPUModelTensorGeometry;
  readonly memory: GPUModelMemoryEstimate;
  readonly estimatedCommandNodeCount = 2;
  /** Zero-copy named bands on geometry.sourceGrid for output.values, in schema order. */
  readonly bands: readonly GPURasterBufferBand<'float32'>[];
  /** Zero-copy band on geometry.sourceGrid when output.classIds was requested. */
  readonly classIdBand?: GPURasterBufferBand<'uint32'>;
  private readonly graph: GPUCommandGraph;
  private readonly inputComplete?: GraphDataView<'uint32'>;
  private readonly complete: GraphDataView<'uint32'>;
  private readonly kernel: ReturnType<typeof getModelOutputKernel>;
  private readonly bindings: readonly ReturnType<typeof getWGSLKernelBinding>[];
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly isHalf: boolean;

  constructor(inputProps: GPUModelTensorOutputProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'device',
      'model',
      'memoryBudgetBytes',
      'geometry',
      'predictions',
      'inputValidity',
      'predictionValidity',
      'sourceValidity',
      'predictionStatus',
      'method',
      'softmax',
      'output'
    ]);
    const id = props.id ?? 'model-tensor-output';
    const {device} = props;
    validateRequirement(
      id,
      Boolean(props.geometry),
      'geometry must supply sourceGrid and modelSize'
    );
    const placement = captureConstructionFields(props.geometry, ['sourceGrid', 'modelSize']);
    const {model, geometry, memory} = prepareModelTensor(
      id,
      placement.sourceGrid,
      props.model,
      device,
      placement.modelSize,
      props.memoryBudgetBytes
    );
    const schema = model.output;
    const classTensor = schema.kind === 'class-id';
    const method = props.method ?? (classTensor ? 'nearest' : 'bilinear');
    validateRequirement(
      id,
      method === 'nearest' || method === 'bilinear',
      'method must be nearest or bilinear'
    );
    validateRequirement(
      id,
      !classTensor || method === 'nearest',
      'method must be nearest for a class-id tensor'
    );
    const softmax = props.softmax ?? false;
    validateRequirement(id, typeof softmax === 'boolean', 'softmax must be boolean');

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply raster destinations, validity and status.complete'
    );
    const output = captureConstructionFields(props.output, [
      'values',
      'classIds',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(output.status), 'output.status must supply complete');
    const {complete} = captureWritableStatusFields(id, output.status, ['complete']);
    validateRequirement(
      id,
      output.values !== undefined || output.classIds !== undefined,
      'output must supply values or classIds'
    );
    validateRequirement(
      id,
      !classTensor || output.values === undefined,
      'output.values requires a floating-point prediction tensor'
    );
    validateRequirement(
      id,
      schema.kind !== 'regression' || output.classIds === undefined,
      'output.classIds requires a class-id, logit or probability tensor'
    );
    validateRequirement(
      id,
      !softmax || (schema.kind === 'logit' && output.values !== undefined),
      'softmax requires a logit tensor and output.values'
    );
    if (props.predictionStatus !== undefined) {
      validateRequirement(
        id,
        Boolean(props.predictionStatus),
        'predictionStatus must supply complete'
      );
    }
    const inputComplete =
      props.predictionStatus === undefined
        ? undefined
        : captureWritableStatusFields(id, props.predictionStatus, ['complete'], 'predictionStatus')
            .complete;
    if (props.predictionStatus !== undefined) {
      validateModelTensorView(id, 'predictionStatus.complete', inputComplete!, 'uint32', 1);
    }
    const {sourceGrid, tensorGrid, predictionSize} = geometry;
    const sourceCellCount = sourceGrid.width * sourceGrid.height;
    const names = schema.kind === 'regression' ? schema.bandNames : schema.classNames;
    validateModelTensorView(
      id,
      'predictions',
      props.predictions,
      schema.dtype === 'float32' ? 'float32' : 'uint32',
      geometry.predictionWordCount
    );
    validateModelTensorView(
      id,
      'inputValidity',
      props.inputValidity,
      'uint32',
      tensorGrid.width * tensorGrid.height
    );
    if (props.predictionValidity !== undefined) {
      validateModelTensorView(
        id,
        'predictionValidity',
        props.predictionValidity,
        'uint32',
        predictionSize[0] * predictionSize[1]
      );
    }
    if (props.sourceValidity !== undefined) {
      validateModelTensorView(
        id,
        'sourceValidity',
        props.sourceValidity,
        'uint32',
        sourceCellCount
      );
    }
    if (output.values !== undefined) {
      const rasterElementCount = getTensorElementCount(
        id,
        'output.values element count',
        sourceGrid.width,
        sourceGrid.height,
        names.length
      );
      validateModelTensorView(id, 'output.values', output.values, 'float32', rasterElementCount);
    }
    if (output.classIds !== undefined)
      validateModelTensorView(id, 'output.classIds', output.classIds, 'uint32', sourceCellCount);
    validateModelTensorView(id, 'output.validity', output.validity, 'uint32', sourceCellCount);
    validateModelTensorView(id, 'output.status.complete', complete, 'uint32', 1);
    const graph = output.validity.buffer.graph as GPUCommandGraph;
    this.callerViews = validateModelTensorResources(
      id,
      device,
      graph,
      {
        predictions: props.predictions,
        inputValidity: props.inputValidity,
        sourceValidity: props.sourceValidity,
        predictionValidity: props.predictionValidity,
        'predictionStatus.complete': inputComplete
      },
      {
        'output.values': output.values,
        'output.classIds': output.classIds,
        'output.validity': output.validity,
        'output.status.complete': complete
      }
    );
    const bindings = [
      getWGSLKernelBinding('predictions', props.predictions),
      getWGSLKernelBinding('inputValidity', props.inputValidity),
      ...(props.sourceValidity
        ? [getWGSLKernelBinding('sourceValidity', props.sourceValidity)]
        : []),
      ...(props.predictionValidity
        ? [getWGSLKernelBinding('predictionValidity', props.predictionValidity)]
        : []),
      ...(inputComplete ? [getWGSLKernelBinding('predictionComplete', inputComplete)] : []),
      ...(output.values ? [getWGSLKernelBinding('rasterValues', output.values, 'read_write')] : []),
      ...(output.classIds ? [getWGSLKernelBinding('classIds', output.classIds, 'read_write')] : []),
      getWGSLKernelBinding('pixelValidity', output.validity, 'read_write')
    ];
    validateModelTensorDispatch(id, device, sourceCellCount, bindings.length);
    this.bindings = bindings;
    this.graph = graph;
    this.id = id;
    this.geometry = geometry;
    this.memory = memory;
    this.complete = complete;
    this.inputComplete = inputComplete;
    this.isHalf = schema.dtype === 'float16';
    this.kernel = getModelOutputKernel({
      geometry,
      outputStride: schema.outputStride,
      channelCount: names.length,
      layout: schema.layout,
      dtype: schema.dtype,
      method,
      probability: schema.kind === 'probability',
      softmax,
      hasRasterValues: Boolean(output.values),
      hasClassIds: Boolean(output.classIds),
      hasSourceValidity: Boolean(props.sourceValidity),
      hasPredictionValidity: Boolean(props.predictionValidity),
      hasPredictionComplete: Boolean(inputComplete)
    });
    const rasterValues = output.values;
    this.bands = Object.freeze(
      rasterValues
        ? names.map((name, channel) => {
            const values = graph.createDataView(rasterValues.buffer, {
              format: 'float32',
              length: sourceCellCount,
              byteOffset: rasterValues.byteOffset + channel * sourceCellCount * 4
            });
            return makeGPURasterBand(values, sourceGrid, {id: name, validity: output.validity});
          })
        : []
    );
    this.classIdBand =
      output.classIds &&
      makeGPURasterBand(output.classIds, sourceGrid, {
        id: 'classId',
        validity: output.validity,
        noDataValue: 0xffffffff
      });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputComplete, complete} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    const {width, height} = this.geometry.sourceGrid;
    const publication = inputComplete
      ? createWGSLKernelNode(graph, {
          id: `${id}-complete`,
          operation: id,
          invocationCount: 1,
          workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
          bindings: [
            getWGSLKernelBinding('predictionComplete', inputComplete),
            getWGSLKernelBinding('complete', complete, 'read_write')
          ],
          body: 'complete[completeOffset] = u32(predictionComplete[predictionCompleteOffset] == 1u);'
        })
      : createFillNode(graph, {
          id: `${id}-complete`,
          operation: id,
          view: complete,
          type: 'u32',
          value: '1u'
        });
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-rasterize`,
        operation: id,
        variant: 'tensor-output-rasterize',
        invocationCount: width * height,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        modules: this.isHalf ? [MODEL_TENSOR_HALF_MODULE] : undefined,
        bindings: this.bindings,
        ...this.kernel
      }),
      publication
    ];
  }
}
