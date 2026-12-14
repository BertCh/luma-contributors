// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView,
  GPUGraphExternalTextureHandle,
  GPUGraphTextureView as GraphTextureView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUModelTensorInputOutput} from '../model-tensor/index';
import {
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorDispatch,
  validateModelTensorResources,
  validateModelTensorScratch,
  validateModelTensorView
} from '../model-tensor/model-tensor-kernels';
import {getVideoFrameFilters} from './video-frame-filters';
import {declareSmolVLMByteResize, planSmolVLMByteResize} from './smolvlm-frame-kernels';
import {
  createExternalVideoFrameRenderNode,
  getVideoFrameHalfPackingKernel,
  getVideoFrameHorizontalKernel,
  getVideoFramePublicationKernel,
  getVideoFrameResizeChannelCount,
  getVideoFrameVerticalKernel,
  VIDEO_FRAME_RENDER_FORMAT
} from './video-frame-tensor-kernels';
import {
  packVideoFrameTensorParameters,
  planVideoFrameTensor,
  VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT,
  VIDEO_FRAME_DEFAULT_ID,
  VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT,
  type GPUVideoFrameCropOrigin,
  type GPUVideoFrameTensorPlan,
  type GPUVideoFrameTensorSettings
} from './video-frame-tensor-parameters';
import {
  captureVideoFrameStamp,
  VIDEO_FRAME_IDENTITY_WORD_COUNT,
  VIDEO_FRAME_STAMP_WORD_COUNT,
  type GPUVideoFrameIdentity,
  type GPUVideoFrameStamp
} from './video-frame-replay-source';

/** Published graph texture view of encoded RGBA/BGRA, or per-encoding external image import. */
export type GPUVideoFrameTextureSource =
  | Readonly<{kind: 'texture'; view: GraphTextureView}>
  | Readonly<{
      kind: 'external';
      texture: GPUGraphExternalTextureHandle;
      /** Alpha encoding of the imported binding. Defaults to WebGPU's straight-alpha contract. */
      alphaMode?: 'straight' | 'premultiplied';
    }>;

export type GPUVideoFrameTensorOutput = GPUModelTensorInputOutput & {
  /**
   * Optional 20-word uint32 identity. Words 0–3 are frameStamp, 4–7 the source and tensor
   * width/height, 8–11 the source crop and 12–15 the tensor content (left, top, width, height).
   * Words 16–19 are float32 bit patterns for the edge-origin tensorToSource affine. Use
   * getGPUVideoFrameTensorIntrinsics when handing resized output to a pixel-centre camera consumer.
   */
  frameIdentity?: GraphDataView<'uint32'>;
};

export type GPUVideoFrameTensorProps = GPUVideoFrameTensorSettings & {
  id?: string;
  device: Device;
  source: GPUVideoFrameTextureSource;
  /** Optional float32 parameters filled with getGPUVideoFrameTensorParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Optional two uint32 words [left, top]. Crop extents stay fixed at sourceCrop.width/height. */
  cropOrigin?: GraphDataView<'uint32'>;
  /** Optional GPU stamp packed by getGPUVideoFrameStampWords. Supply together with frameIdentity. */
  frameStamp?: GraphDataView<'uint32'>;
  output: GPUVideoFrameTensorOutput;
};

/**
 * Converts one top-left-origin video image into one batch-one RGB model tensor. Compile-time:
 * source size and binding kind, model shape and filter, crop extent, dtype, layout and port
 * identities. Per-frame: source texels, optional crop origin, normalization and frame stamp.
 *
 * Padding writes the normalized fill and validity zero. Invalid replay parameters clear the tensor,
 * validity and status.complete. Otherwise status.complete certifies the dense publication.
 * Identity reports the requested crop origin and zeros its affine if that origin is invalid.
 * The SmolVLM single-view profile resizes premultiplied RGBA before compositing onto white.
 */
export class GPUVideoFrameTensor implements GPUCommandNodeProducer {
  readonly id: string;
  readonly plan: GPUVideoFrameTensorPlan;
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph;
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly source: GPUVideoFrameTextureSource;
  private readonly output: Readonly<GPUVideoFrameTensorOutput>;
  private readonly parameterValues: Float32Array | GraphDataView<'float32'>;
  private readonly cropOrigin: Uint32Array | GraphDataView<'uint32'>;
  private readonly hasDynamicCrop: boolean;
  private readonly frameStamp?: GraphDataView<'uint32'>;
  private readonly coefficientWords: Uint32Array;
  private readonly filterPlan: GPUVideoFrameTensorPlan;
  private readonly initialResize?: ReturnType<typeof planSmolVLMByteResize>;
  private readonly horizontalStride: number;
  private readonly verticalStride: number;
  private readonly verticalStart: number;
  private readonly affineOffsetsStart?: number;
  private readonly scratch: Readonly<Record<string, number>>;

  constructor(inputProps: GPUVideoFrameTensorProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'device',
      'source',
      'preset',
      'tensorSize',
      'smolvlmInitialResize',
      'sourceCrop',
      'resizeMode',
      'filter',
      'antialias',
      'layout',
      'dtype',
      'mean',
      'standardDeviation',
      'fillValue',
      'parameters',
      'cropOrigin',
      'frameStamp',
      'output'
    ]);
    const {device} = props;
    const id = props.id ?? VIDEO_FRAME_DEFAULT_ID;
    validateRequirement(id, device?.type === 'webgpu', 'device must be WebGPU');
    const source = captureVideoFrameTextureSource(id, props.source);
    const texture = source.kind === 'texture' ? source.view : source.texture;
    const plan = planVideoFrameTensor(id, [texture.width, texture.height], props);
    const parameterValues = packVideoFrameTensorParameters(id, props);
    const outputProps = props.output;
    validateRequirement(
      id,
      Boolean(outputProps),
      'output must supply tensor, validity and status.complete'
    );
    const output = captureConstructionFields(outputProps, [
      'tensor',
      'validity',
      'status',
      'frameIdentity'
    ]);
    validateRequirement(id, Boolean(output.status), 'output.status must supply complete');
    const status = captureWritableStatusFields(id, output.status, ['complete']);
    const pixelCount = plan.tensorSize[0] * plan.tensorSize[1];
    validateModelTensorView(
      id,
      'output.tensor',
      output.tensor,
      plan.dtype === 'float16' ? 'uint32' : 'float32',
      plan.tensorWordCount
    );
    validateModelTensorView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    validateModelTensorView(id, 'output.status.complete', status.complete, 'uint32', 1);
    validateRequirement(
      id,
      (output.frameIdentity === undefined) === (props.frameStamp === undefined),
      'frameStamp and output.frameIdentity must be supplied together'
    );
    if (output.frameIdentity !== undefined) {
      validateModelTensorView(
        id,
        'output.frameIdentity',
        output.frameIdentity,
        'uint32',
        VIDEO_FRAME_IDENTITY_WORD_COUNT
      );
    }
    if (props.frameStamp !== undefined) {
      validateModelTensorView(
        id,
        'frameStamp',
        props.frameStamp,
        'uint32',
        VIDEO_FRAME_STAMP_WORD_COUNT
      );
    }
    if (props.parameters !== undefined) {
      validateModelTensorView(
        id,
        'parameters',
        props.parameters,
        'float32',
        VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
      );
    }
    if (props.cropOrigin !== undefined) {
      validateModelTensorView(
        id,
        'cropOrigin',
        props.cropOrigin,
        'uint32',
        VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT
      );
    }
    const graph = output.validity.buffer.graph as GPUCommandGraph;
    const {limits} = device;
    const {sourceCrop, tensorContent} = plan.cropTransform;
    validateVideoFrameTextureSource(id, device, graph, source);
    this.callerViews = validateModelTensorResources(
      id,
      device,
      graph,
      {parameters: props.parameters, cropOrigin: props.cropOrigin, frameStamp: props.frameStamp},
      {
        'output.tensor': output.tensor,
        'output.validity': output.validity,
        'output.status.complete': status.complete,
        'output.frameIdentity': output.frameIdentity
      }
    );
    // The public affine always maps all the way to the caller's source. The final
    // filters run on the intermediate byte grid when the checkpoint resize is enabled.
    const initialSize = plan.initialResizeSize;
    const initialResize = initialSize
      ? planSmolVLMByteResize(id, plan.sourceSize, initialSize)
      : undefined;
    const filterPlan = initialSize
      ? planVideoFrameTensor(id, initialSize, {
          ...props,
          sourceCrop: undefined,
          smolvlmInitialResize: false
        })
      : plan;
    if (initialResize) {
      validateModelTensorDispatch(id, device, initialResize.horizontalPixelCount, 3);
      validateModelTensorDispatch(id, device, initialResize.destinationPixelCount, 3);
    }
    const horizontalPixelCount = tensorContent.width * filterPlan.cropTransform.sourceCrop.height;
    const horizontalChannels = getVideoFrameResizeChannelCount(filterPlan);
    const isHalf = plan.dtype === 'float16';
    validateModelTensorDispatch(id, device, horizontalPixelCount, initialResize ? 4 : 3);
    validateMaximumCount(
      id,
      'horizontal bindings per bind group',
      4,
      limits.maxBindingsPerBindGroup
    );
    validateModelTensorDispatch(id, device, pixelCount, 6);
    validateModelTensorDispatch(id, device, 1, props.frameStamp === undefined ? 3 : 6);
    if (isHalf) validateModelTensorDispatch(id, device, plan.tensorWordCount, 2);
    const [horizontal, vertical] = getVideoFrameFilters(id, filterPlan);
    const coefficientCount = horizontal.words.length + vertical.words.length;
    const affineOffsets =
      props.frameStamp === undefined ? undefined : packVideoFrameCropAffineOffsets(plan);
    const coefficientWords = new Uint32Array(coefficientCount + (affineOffsets?.length ?? 0));
    coefficientWords.set(horizontal.words);
    coefficientWords.set(vertical.words, horizontal.words.length);
    if (affineOffsets) coefficientWords.set(affineOffsets, coefficientCount);
    this.scratch = Object.freeze({
      ...(initialResize
        ? {
            'initial resize coefficients': initialResize.coefficients.byteLength,
            'initial horizontal byte RGBA':
              initialResize.horizontalPixelCount * Uint32Array.BYTES_PER_ELEMENT,
            'initial vertical byte RGBA':
              initialResize.destinationPixelCount * Uint32Array.BYTES_PER_ELEMENT
          }
        : {}),
      'resize coefficients': coefficientWords.byteLength,
      'horizontal resize':
        horizontalPixelCount * horizontalChannels * Float32Array.BYTES_PER_ELEMENT,
      ...(props.parameters === undefined ? {parameters: parameterValues.byteLength} : {}),
      ...(props.cropOrigin === undefined
        ? {'crop origin': VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT}
        : {}),
      ...(isHalf ? {'float16 tensor staging': 3 * pixelCount * Float32Array.BYTES_PER_ELEMENT} : {})
    });
    const estimatedCommandNodeCount =
      4 +
      (initialResize ? 3 : 0) +
      Number(props.parameters === undefined) +
      Number(props.cropOrigin === undefined) +
      Number(isHalf) +
      Number(source.kind === 'external');
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.plan = plan;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.graph = graph;
    this.source = source;
    this.output = Object.freeze({...output, status});
    this.parameterValues = props.parameters ?? parameterValues;
    this.cropOrigin = props.cropOrigin ?? Uint32Array.of(sourceCrop.left, sourceCrop.top);
    this.hasDynamicCrop = props.cropOrigin !== undefined;
    this.frameStamp = props.frameStamp;
    this.coefficientWords = coefficientWords;
    this.filterPlan = filterPlan;
    this.initialResize = initialResize;
    this.horizontalStride = horizontal.stride;
    this.verticalStride = vertical.stride;
    this.verticalStart = horizontal.words.length;
    this.affineOffsetsStart = affineOffsets ? coefficientCount : undefined;
  }

  /** Host identity. Supply the submitted crop origin when using a replay crop view. */
  getFrameIdentity(
    stamp: GPUVideoFrameStamp,
    cropOrigin?: GPUVideoFrameCropOrigin
  ): GPUVideoFrameIdentity {
    const identity = captureVideoFrameStamp(this.id, stamp);
    const {sourceSize, tensorSize, cropTransform} = this.plan;
    validateRequirement(
      this.id,
      (cropOrigin !== undefined) === this.hasDynamicCrop,
      'cropOrigin must be supplied for host identity exactly when a replay crop view is configured'
    );
    if (cropOrigin === undefined) {
      return Object.freeze({...identity, sourceSize, tensorSize, cropTransform});
    }
    const [left, top] = cropOrigin;
    const {width, height} = cropTransform.sourceCrop;
    validateCapacity(this.id, 'cropOrigin.left', left, 0, sourceSize[0] - width);
    validateCapacity(this.id, 'cropOrigin.top', top, 0, sourceSize[1] - height);
    const [scaleX, scaleY] = cropTransform.tensorToSource;
    const {tensorContent} = cropTransform;
    const {resizedOrigin} = this.plan;
    return Object.freeze({
      ...identity,
      sourceSize,
      tensorSize,
      cropTransform: Object.freeze({
        pixelOrigin: cropTransform.pixelOrigin,
        sourceCrop: Object.freeze({left, top, width, height}),
        tensorContent,
        tensorToSource: Object.freeze([
          scaleX,
          scaleY,
          left + (resizedOrigin[0] - tensorContent.left) * scaleX,
          top + (resizedOrigin[1] - tensorContent.top) * scaleY
        ] as const)
      })
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan, filterPlan, initialResize, source, output, frameStamp} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    validateModelTensorScratch(id, graph.device, this.scratch);
    const coefficientUpload = allocateScratchResource(
      `${id}-internal-resize-coefficients`,
      resourceId => createSpatialStatisticsParameterNodes(graph, resourceId, this.coefficientWords)
    );
    const parameterUpload = allocateScratchResource(`${id}-internal-parameters`, resourceId =>
      createSpatialStatisticsParameterNodes(graph, resourceId, this.parameterValues)
    );
    const cropUpload = allocateScratchResource(`${id}-internal-crop-origin`, resourceId =>
      createSpatialStatisticsParameterNodes(graph, resourceId, this.cropOrigin)
    );
    const coefficients = coefficientUpload.parameters;
    const parameters = parameterUpload.parameters;
    const cropOrigin = cropUpload.parameters;
    const {tensorContent, sourceCrop} = filterPlan.cropTransform;
    const horizontalPixelCount = tensorContent.width * sourceCrop.height;
    const horizontalChannels = getVideoFrameResizeChannelCount(filterPlan);
    const pixelCount = plan.tensorSize[0] * plan.tensorSize[1];
    const intermediate = createContributorTransientView(
      graph,
      `${id}-internal-horizontal`,
      'float32',
      horizontalChannels * horizontalPixelCount
    );
    const tensorValues =
      plan.dtype === 'float16'
        ? createContributorTransientView(graph, `${id}-internal-float32`, 'float32', 3 * pixelCount)
        : output.tensor;
    const nodes = [...coefficientUpload.nodes, ...parameterUpload.nodes, ...cropUpload.nodes];
    const sampledVideo = declareSampledVideoFrame(graph, id, source, nodes);
    const resizedVideo = initialResize
      ? declareSmolVLMByteResize(graph, id, 'initial-resize', initialResize, sampledVideo, nodes)
      : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-horizontal`,
        operation: id,
        variant: 'video-texture',
        invocationCount: horizontalPixelCount,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('coefficients', coefficients),
          getWGSLKernelBinding('cropOrigin', cropOrigin),
          getWGSLKernelBinding('intermediate', intermediate, 'read_write'),
          ...(resizedVideo ? [getWGSLKernelBinding('sourcePixels', resizedVideo)] : [])
        ],
        textures: resizedVideo
          ? []
          : [{name: 'videoImage', texture: sampledVideo, sampleType: 'float'}],
        ...getVideoFrameHorizontalKernel(
          filterPlan,
          this.horizontalStride,
          initialResize?.destination[0]
        )
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-vertical`,
        operation: id,
        variant: `video-${plan.filter}-${plan.layout}`,
        invocationCount: pixelCount,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('coefficients', coefficients),
          getWGSLKernelBinding('intermediate', intermediate),
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('tensorValues', tensorValues, 'read_write'),
          getWGSLKernelBinding('pixelValidity', output.validity, 'read_write'),
          getWGSLKernelBinding('cropOrigin', cropOrigin)
        ],
        ...getVideoFrameVerticalKernel(filterPlan, this.verticalStart, this.verticalStride)
      })
    );
    if (plan.dtype === 'float16') {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-pack-float16`,
          operation: id,
          invocationCount: plan.tensorWordCount,
          workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
          bindings: [
            getWGSLKernelBinding('floatValues', tensorValues),
            getWGSLKernelBinding('halfWords', output.tensor, 'read_write')
          ],
          body: getVideoFrameHalfPackingKernel(plan)
        })
      );
    }
    nodes.push({
      ...createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: id,
        invocationCount: 1,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('cropOrigin', cropOrigin),
          getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
          ...(frameStamp && output.frameIdentity
            ? [
                getWGSLKernelBinding('coefficients', coefficients),
                getWGSLKernelBinding('frameStamp', frameStamp),
                getWGSLKernelBinding('frameIdentity', output.frameIdentity, 'read_write')
              ]
            : [])
        ],
        ...getVideoFramePublicationKernel(plan, this.affineOffsetsStart)
      }),
      // The certificate follows the final writer, even with no same-buffer hazard.
      dependsOn: [`${id}-${plan.dtype === 'float16' ? 'pack-float16' : 'vertical'}`]
    });
    return nodes;
  }
}

/** Snapshot the binding selector while retaining the graph resource identity. */
export function captureVideoFrameTextureSource(
  id: string,
  input: GPUVideoFrameTextureSource,
  path = 'source'
): GPUVideoFrameTextureSource {
  const kind = input?.kind;
  validateRequirement(
    id,
    kind === 'texture' || kind === 'external',
    `${path}.kind must be texture or external`
  );
  if (kind === 'texture') {
    const {view} = input;
    validateRequirement(id, Boolean(view), `${path} must supply a graph texture binding`);
    return Object.freeze({kind, view});
  }
  const {texture, alphaMode = 'straight'} = input;
  validateRequirement(id, Boolean(texture), `${path} must supply a graph texture binding`);
  validateRequirement(
    id,
    alphaMode === 'straight' || alphaMode === 'premultiplied',
    `${path}.alphaMode must be straight or premultiplied`
  );
  return Object.freeze({kind, texture, alphaMode});
}

export function validateVideoFrameTextureSource(
  id: string,
  device: Device,
  graph: GPUCommandGraph,
  source: GPUVideoFrameTextureSource
): void {
  const {limits} = device;
  const owningGraph = source.kind === 'texture' ? source.view.texture.graph : source.texture.graph;
  validateRequirement(id, owningGraph === graph, 'source must belong to the output graph');
  if (source.kind === 'texture') {
    const {view} = source;
    validateRequirement(
      id,
      view.dimension === '2d' && view.texture.samples === 1,
      'source.view must be 2D and single sampled'
    );
    validateRequirement(
      id,
      view.format === 'rgba8unorm' || view.format === 'bgra8unorm',
      'source.view.format must be rgba8unorm or bgra8unorm'
    );
    validateRequirement(
      id,
      (view.texture.usage & Texture.SAMPLE) !== 0,
      'source.view texture usage must include Texture.SAMPLE'
    );
  } else {
    // WebGPU counts an external binding as four sampled textures, one sampler and one uniform.
    validateMaximumCount(id, 'source external sampler count', 1, limits.maxSamplersPerShaderStage);
    validateMaximumCount(
      id,
      'source external uniform count',
      1,
      limits.maxUniformBuffersPerShaderStage
    );
  }
  validateMaximumCount(
    id,
    'source sampled texture count',
    source.kind === 'external' ? 4 : 1,
    limits.maxSampledTexturesPerShaderStage
  );
}

// Each valid origin shares the same geometry, so the lookup is O(width + height).
// Round the complete host affine once; a float32 sum on the GPU loses bits near cancellation.
export function packVideoFrameCropAffineOffsets(plan: GPUVideoFrameTensorPlan): Uint32Array {
  const {
    sourceCrop,
    tensorContent,
    tensorToSource: [scaleX, scaleY]
  } = plan.cropTransform;
  const columns = plan.sourceSize[0] - sourceCrop.width + 1;
  const rows = plan.sourceSize[1] - sourceCrop.height + 1;
  const offsets = new Float32Array(columns + rows);
  const horizontal = (plan.resizedOrigin[0] - tensorContent.left) * scaleX;
  const vertical = (plan.resizedOrigin[1] - tensorContent.top) * scaleY;
  for (let column = 0; column < columns; column++) offsets[column] = column + horizontal;
  for (let row = 0; row < rows; row++) offsets[columns + row] = row + vertical;
  return new Uint32Array(offsets.buffer);
}

export function declareSampledVideoFrame<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUVideoFrameTextureSource,
  nodes: GPUCommandNode<Parameters>[]
): GraphTextureView {
  if (source.kind === 'texture') return source.view;
  const staging = allocateScratchResource(`${id}-internal-video-image`, resourceId =>
    graph.createTransientTexture({
      id: resourceId,
      width: source.texture.width,
      height: source.texture.height,
      format: VIDEO_FRAME_RENDER_FORMAT,
      usage: Texture.RENDER | Texture.SAMPLE
    })
  );
  const sampledVideo = graph.createTextureView(staging);
  nodes.push(
    createExternalVideoFrameRenderNode<Parameters>(
      id,
      source.texture,
      sampledVideo,
      source.alphaMode === 'premultiplied'
    )
  );
  return sampledVideo;
}
