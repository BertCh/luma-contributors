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
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '../../../analysis-core/contracts/raster-band';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {MAXIMUM_CLASS_COUNT} from '../../prediction-confidence/prediction-confidence-parameters';
import type {GPUModelTensorOutputProps} from '../gpu-model-tensor-output';
import type {GPUModelTensorLayout} from '../model-capability';
import {
  getModelOutputKernel,
  MODEL_TENSOR_HALF_MODULE,
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorDispatch,
  validateModelTensorResources,
  validateModelTensorScratch,
  validateModelTensorView
} from '../model-tensor-kernels';
import {
  getTensorElementCount,
  prepareModelTensor,
  type GPUModelTensorGeometry
} from '../model-tensor-parameters';
import {getMaskDecodeKernel} from './mask-decode-kernels';
import {GPU_MODEL_MASK_UNKNOWN_LABEL, MASK_DECODER_ID} from './mask-decode-parameters';
import {
  createMaskMeanLogitNodes,
  MASK_MEAN_COMMAND_NODE_ALLOWANCE,
  MASK_MEAN_STORAGE_BINDING_COUNT,
  validateMaskMeanInputs,
  type GPUModelMaskDecoderNearestClassMean
} from './mask-mean-logits';

export type GPUModelMaskDecoderOutput = {
  /** Winning class per source pixel, or GPU_MODEL_MASK_UNKNOWN_LABEL when withheld. */
  classIds: GraphDataView<'uint32'>;
  /** One where a valid winning probability meets the threshold, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Rank-major class indices, retained below the threshold. Invalid ranks use the unknown label. */
  topClassIds: GraphDataView<'uint32'>;
  /** Rank-major softmax probabilities normalized over all available classes. Invalid values are NaN. */
  topProbabilities: GraphDataView<'float32'>;
  /** Complete means parameters were valid and any supplied prediction certificate was 1. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUModelMaskDecoderProps = Pick<
  GPUModelTensorOutputProps,
  | 'id'
  | 'device'
  | 'model'
  | 'memoryBudgetBytes'
  | 'geometry'
  | 'predictions'
  | 'inputValidity'
  | 'predictionValidity'
  | 'sourceValidity'
  | 'predictionStatus'
  | 'method'
> & {
  /** Number of ranked classes per pixel. Defaults to one. */
  topK?: number;
  /** One float32 from getGPUModelMaskDecoderParameterValues. Omit for a zero threshold. */
  parameters?: GraphDataView<'float32'>;
  output: GPUModelMaskDecoderOutput;
};

export type GPUModelMaskDecoderNearestClassMeanProps = Omit<
  GPUModelMaskDecoderProps,
  'predictions'
> & {
  predictions?: never;
  /** Synthesizes logits for a model.output with kind 'logit' and dtype 'float32'. */
  nearestClassMean: GPUModelMaskDecoderNearestClassMean;
};

/**
 * Maps a dense logit tensor to its georeferenced source raster and decodes each pixel.
 * Interpolation precedes softmax. Equal mapped logits rank by ascending schema class index.
 * The label band is paired with geometry.sourceGrid, including its affine and pixel interpretation.
 * Placement follows GPUModelTensorOutput, including output stride, prediction origin and crop.
 * For bilinear float32, keep logit magnitudes at or below 2^125 for guaranteed finite interpolation.
 * Larger finite logits may overflow the weighted sum and give missing results. Nearest accepts
 * the full finite float32 range.
 * With nearestClassMean, embeddings and class means supply float32 squared distances on the
 * prediction grid. The decoder interpolates the negative distances before applying softmax.
 * See GPUModelMaskDecoderNearestClassMean for class availability and numeric limits.
 *
 * Compile-time: id, device, model, geometry, memoryBudgetBytes, method, topK, view presence
 * and view layouts, including nearestClassMean dimensions. Per-frame: prediction words or
 * the nearest-class-mean inputs, masks, predictionStatus.complete and threshold.
 * Only complete is read from the optional prediction status. An invalid threshold or incomplete
 * prediction withholds all ranks and labels on that replay.
 * Per-pixel NoData and confidence rejection do not invalidate the completeness certificate.
 */
export class GPUModelMaskDecoder implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly geometry: GPUModelTensorGeometry;
  readonly classNames: readonly string[];
  readonly classIdBand: GPURasterBufferBand<'uint32'>;
  private readonly graph: GPUCommandGraph;
  private readonly cellCount: number;
  private readonly logitCount: number;
  private readonly validity: GraphDataView<'uint32'>;
  private readonly mappingKernel: ReturnType<typeof getModelOutputKernel>;
  private readonly decodeKernel: ReturnType<typeof getMaskDecodeKernel>;
  private readonly predictionInput:
    | {predictions: GraphDataView<'float32'> | GraphDataView<'uint32'>}
    | {nearestClassMean: GPUModelMaskDecoderNearestClassMean; layout: GPUModelTensorLayout};
  private readonly mappingInputs: readonly ReturnType<typeof getWGSLKernelBinding>[];
  private readonly decodeBindings: readonly ReturnType<typeof getWGSLKernelBinding>[];
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly isHalf: boolean;

  constructor(
    inputProps:
      | (GPUModelMaskDecoderProps & {nearestClassMean?: never})
      | GPUModelMaskDecoderNearestClassMeanProps
  ) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'device',
      'model',
      'memoryBudgetBytes',
      'geometry',
      'predictions',
      'nearestClassMean',
      'inputValidity',
      'predictionValidity',
      'sourceValidity',
      'predictionStatus',
      'method',
      'topK',
      'parameters',
      'output'
    ]);
    const id = props.id ?? MASK_DECODER_ID;
    const {device} = props;
    validateRequirement(
      id,
      Boolean(props.geometry),
      'geometry must supply sourceGrid and modelSize'
    );
    const placement = captureConstructionFields(props.geometry, ['sourceGrid', 'modelSize']);
    const {geometry, model} = prepareModelTensor(
      id,
      placement.sourceGrid,
      props.model,
      device,
      placement.modelSize,
      props.memoryBudgetBytes
    );
    const schema = model.output;
    validateRequirement(id, schema.kind === 'logit', 'model.output.kind must be logit');
    const classCount = schema.classNames.length;
    validateCapacity(id, 'model.output.classNames count', classCount, 1, MAXIMUM_CLASS_COUNT);
    const topK = props.topK === undefined ? 1 : props.topK;
    validateCapacity(id, 'topK', topK, 1, classCount);
    const method = props.method === undefined ? 'bilinear' : props.method;
    validateRequirement(
      id,
      method === 'nearest' || method === 'bilinear',
      'method must be nearest or bilinear'
    );

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply classIds, validity, ranked views and status.complete'
    );
    const output = captureConstructionFields(props.output, [
      'classIds',
      'validity',
      'topClassIds',
      'topProbabilities',
      'status'
    ]);
    validateRequirement(id, Boolean(output.status), 'output.status must supply complete');
    const {complete} = captureWritableStatusFields(id, output.status, ['complete']);
    const {sourceGrid, tensorGrid, predictionSize, predictionWordCount} = geometry;
    const cellCount = sourceGrid.width * sourceGrid.height;
    const logitCount = getTensorElementCount(
      id,
      'mapped logit element count',
      sourceGrid.width,
      sourceGrid.height,
      classCount
    );
    const rankedCount = getTensorElementCount(
      id,
      'ranked output element count',
      sourceGrid.width,
      sourceGrid.height,
      topK
    );
    const {predictions, inputValidity, predictionValidity, sourceValidity, parameters} = props;
    const predictionCellCount = predictionSize[0] * predictionSize[1];
    let nearestClassMean: GPUModelMaskDecoderNearestClassMean | undefined;
    if (props.nearestClassMean !== undefined) {
      validateRequirement(
        id,
        predictions === undefined,
        'predictions must be omitted with nearestClassMean'
      );
      validateRequirement(
        id,
        schema.dtype === 'float32',
        'model.output.dtype must be float32 with nearestClassMean'
      );
      nearestClassMean = validateMaskMeanInputs(
        id,
        props.nearestClassMean,
        predictionCellCount,
        classCount
      );
      this.predictionInput = {nearestClassMean, layout: schema.layout};
    } else {
      validateRequirement(
        id,
        predictions !== undefined,
        'predictions must supply the logit view when nearestClassMean is omitted'
      );
      validateModelTensorView(
        id,
        'predictions',
        predictions,
        schema.dtype === 'float32' ? 'float32' : 'uint32',
        predictionWordCount
      );
      this.predictionInput = {predictions};
    }
    let predictionComplete: GraphDataView<'uint32'> | undefined;
    if (props.predictionStatus !== undefined) {
      validateRequirement(
        id,
        Boolean(props.predictionStatus),
        'predictionStatus must supply complete'
      );
      predictionComplete = captureConstructionFields(props.predictionStatus, ['complete']).complete;
      validateModelTensorView(id, 'predictionStatus.complete', predictionComplete, 'uint32', 1);
    }
    validateModelTensorView(
      id,
      'inputValidity',
      inputValidity,
      'uint32',
      tensorGrid.width * tensorGrid.height
    );
    if (predictionValidity !== undefined) {
      validateModelTensorView(
        id,
        'predictionValidity',
        predictionValidity,
        'uint32',
        predictionCellCount
      );
    }
    if (sourceValidity !== undefined) {
      validateModelTensorView(id, 'sourceValidity', sourceValidity, 'uint32', cellCount);
    }
    if (parameters !== undefined) {
      validateModelTensorView(id, 'parameters', parameters, 'float32', 1);
    }
    validateModelTensorView(id, 'output.classIds', output.classIds, 'uint32', cellCount);
    validateModelTensorView(id, 'output.validity', output.validity, 'uint32', cellCount);
    validateModelTensorView(id, 'output.topClassIds', output.topClassIds, 'uint32', rankedCount);
    validateModelTensorView(
      id,
      'output.topProbabilities',
      output.topProbabilities,
      'float32',
      rankedCount
    );
    validateModelTensorView(id, 'output.status.complete', complete, 'uint32', 1);

    const graph = output.classIds.buffer.graph as GPUCommandGraph;
    const inputs = {
      predictions,
      'nearestClassMean.embeddings': nearestClassMean?.embeddings,
      'nearestClassMean.classMeans': nearestClassMean?.classMeans,
      'nearestClassMean.classMeanValidity': nearestClassMean?.classMeanValidity,
      inputValidity,
      predictionValidity,
      sourceValidity,
      parameters,
      'predictionStatus.complete': predictionComplete
    };
    const outputs = {
      'output.classIds': output.classIds,
      'output.validity': output.validity,
      'output.topClassIds': output.topClassIds,
      'output.topProbabilities': output.topProbabilities,
      'output.status.complete': complete
    };
    for (const [port, view] of Object.entries({...inputs, ...outputs})) {
      validateRequirement(
        id,
        view === undefined || view.buffer.graph === graph,
        `${port} must belong to the graph of output.classIds`
      );
    }
    this.callerViews = validateModelTensorResources(id, device, graph, inputs, outputs);
    const completenessBindings = predictionComplete
      ? [getWGSLKernelBinding('predictionComplete', predictionComplete)]
      : [];
    this.mappingInputs = [
      getWGSLKernelBinding('inputValidity', inputValidity),
      ...(predictionValidity
        ? [getWGSLKernelBinding('predictionValidity', predictionValidity)]
        : []),
      ...(sourceValidity ? [getWGSLKernelBinding('sourceValidity', sourceValidity)] : []),
      ...completenessBindings
    ];
    this.decodeBindings = [
      ...(parameters ? [getWGSLKernelBinding('parameters', parameters)] : []),
      ...completenessBindings,
      getWGSLKernelBinding('classIds', output.classIds, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('topClassIds', output.topClassIds, 'read_write'),
      getWGSLKernelBinding('topProbabilities', output.topProbabilities, 'read_write'),
      getWGSLKernelBinding('complete', complete, 'read_write')
    ];
    validateModelTensorDispatch(
      id,
      device,
      nearestClassMean ? Math.max(cellCount, predictionCellCount, classCount) : cellCount,
      Math.max(
        this.mappingInputs.length + 3,
        this.decodeBindings.length + 1,
        nearestClassMean ? MASK_MEAN_STORAGE_BINDING_COUNT : 0
      )
    );
    this.estimatedCommandNodeCount = 2 + (nearestClassMean ? MASK_MEAN_COMMAND_NODE_ALLOWANCE : 0);
    if (nearestClassMean) validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.mappingKernel = getModelOutputKernel({
      geometry,
      outputStride: schema.outputStride,
      channelCount: classCount,
      layout: schema.layout,
      dtype: schema.dtype,
      method,
      probability: false,
      softmax: false,
      hasRasterValues: true,
      hasClassIds: false,
      hasSourceValidity: Boolean(sourceValidity),
      hasPredictionValidity: Boolean(predictionValidity),
      hasPredictionComplete: Boolean(predictionComplete)
    });
    this.decodeKernel = getMaskDecodeKernel(
      cellCount,
      classCount,
      topK,
      Boolean(parameters),
      Boolean(predictionComplete),
      Boolean(nearestClassMean)
    );
    this.id = id;
    this.graph = graph;
    this.geometry = geometry;
    this.classNames = schema.classNames;
    this.cellCount = cellCount;
    this.logitCount = logitCount;
    this.validity = output.validity;
    this.isHalf = schema.dtype === 'float16';
    this.classIdBand = makeGPURasterBand(output.classIds, sourceGrid, {
      id: 'classId',
      validity: output.validity,
      noDataValue: GPU_MODEL_MASK_UNKNOWN_LABEL
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, logitCount} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    validateModelTensorScratch(id, graph.device, {
      'mapped logits': logitCount * Float32Array.BYTES_PER_ELEMENT
    });
    const {predictionInput} = this;
    const {predictions, nodes} =
      'predictions' in predictionInput
        ? {predictions: predictionInput.predictions, nodes: []}
        : createMaskMeanLogitNodes(
            graph,
            id,
            this.geometry,
            this.classNames.length,
            predictionInput
          );
    const logits = createTransientView(
      graph,
      `${id}-internal-mapped-logits`,
      'float32',
      logitCount
    );
    return [
      ...nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-map-logits`,
        operation: MASK_DECODER_ID,
        variant: 'tensor-output-rasterize',
        invocationCount: cellCount,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        modules: this.isHalf ? [MODEL_TENSOR_HALF_MODULE] : undefined,
        bindings: [
          getWGSLKernelBinding('predictions', predictions),
          ...this.mappingInputs,
          getWGSLKernelBinding('rasterValues', logits, 'read_write'),
          // The decode dispatch rewrites each flag after applying the confidence threshold.
          getWGSLKernelBinding('pixelValidity', this.validity, 'read_write')
        ],
        ...this.mappingKernel
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-decode-mask`,
        operation: MASK_DECODER_ID,
        variant: 'rank-and-threshold',
        invocationCount: cellCount,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [getWGSLKernelBinding('predictions', logits), ...this.decodeBindings],
        ...this.decodeKernel
      })
    ];
  }
}
