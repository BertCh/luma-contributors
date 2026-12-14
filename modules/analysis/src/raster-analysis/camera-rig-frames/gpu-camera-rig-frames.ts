// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer, Texture, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  GPUGraphExternalTextureHandle,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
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
import {captureVideoFrameTextureSource} from '../video-frame-tensor/gpu-video-frame-tensor';
import {
  GPUVideoFrameTensor,
  getGPUVideoFrameTensorParameterValues,
  getGPUVideoFrameTensorPlan,
  VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT,
  type GPUVideoFrameTensorPlan,
  type GPUVideoFrameTensorSettings,
  type GPUVideoFrameTextureSource
} from '../video-frame-tensor/index';
import {CameraRigFrameSynchronizer} from './camera-rig-frame-synchronizer';
import {getCameraRigPublishKernel} from './camera-rig-frames-kernels';
import type {CameraRigFrameSynchronizerProps} from './camera-rig-frames-parameters';

const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;
// Preserve tensor value indices and their two-lane packing in u32 shader arithmetic.
const MAXIMUM_TENSOR_VALUE_COUNT = 0xffffffff;

export type GPUCameraRigFramesOutput = GPUModelTensorInputOutput & {
  /** One uint32 per camera. One means selected and preprocessed, including intentional padding. */
  cameraValidity: GraphDataView<'uint32'>;
  /** Four source stamp words per camera, including stale selections. Requires STORAGE and COPY_DST. */
  frameStamps?: GraphDataView<'uint32'>;
};

export type GPUCameraRigFramesProps = CameraRigFrameSynchronizerProps & {
  device: Device;
  /** One stable texture binding per camera, in camera description order. */
  sources: readonly GPUVideoFrameTextureSource[];
  /** One model profile per batch. Set tensorSize explicitly if sources infer different sizes. */
  model: GPUVideoFrameTensorSettings;
  /** One uint32 availability word per camera. Exactly one admits the camera. */
  parameters: GraphDataView<'uint32'>;
  /** Source stamp words packed by getGPUCameraRigFrameStampValues. Requires STORAGE and COPY_SRC. */
  frameStamps?: GraphDataView<'uint32'>;
  /** Shared float32 view packed with getGPUVideoFrameTensorParameterValues. Defaults to model values. */
  normalizationParameters?: GraphDataView<'float32'>;
  output: GPUCameraRigFramesOutput;
};

/**
 * Matches host frame metadata and publishes one contiguous GPU tensor in camera order. Output
 * validity has shape [cameraCount, height, width]. Rejected cameras publish zero tensor values
 * and zero validity. status.complete certifies preprocessing of an accepted frame for every
 * camera, including admissible stale frames and intentional padding. Float16 packs low half first
 * continuously across camera boundaries, with zero in the unused final lane when present.
 *
 * Compile-time: rig descriptions, tolerance, model shape, default settings, source count,
 * dimensions and binding kinds, and graph port identities. Per-frame: the reference timestamp,
 * host frame windows, prior selection, texture contents/bindings, acceptance flags, optional
 * source stamps and normalization words. The mapper applies the model's crop and resize.
 */
export class GPUCameraRigFrames
  extends CameraRigFrameSynchronizer
  implements GPUCommandNodeProducer
{
  readonly inputShape: readonly [cameraCount: number, number, number, number];
  readonly cameraPlans: readonly GPUVideoFrameTensorPlan[];
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph;
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly sources: readonly GPUVideoFrameTextureSource[];
  private readonly model: Readonly<GPUVideoFrameTensorSettings>;
  private readonly parameters: GraphDataView<'uint32'>;
  private readonly frameStamps?: GraphDataView<'uint32'>;
  private readonly normalizationParameters?: GraphDataView<'float32'>;
  private readonly output: Readonly<GPUCameraRigFramesOutput>;
  private readonly pixelCount: number;
  private readonly tensorWordCount: number;

  constructor(inputProps: GPUCameraRigFramesProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'cameras',
      'toleranceMicroseconds',
      'device',
      'sources',
      'model',
      'parameters',
      'frameStamps',
      'normalizationParameters',
      'output'
    ]);
    super(props);
    const {id, cameras} = this;
    const cameraCount = cameras.length;
    const {device, parameters, frameStamps, normalizationParameters} = props;
    validateRequirement(id, device?.type === 'webgpu', 'device must be WebGPU');
    validateRequirement(
      id,
      Array.isArray(props.sources),
      'sources must be an array in camera order'
    );
    validateViewLength(id, 'sources', props.sources, cameraCount);
    validateRequirement(
      id,
      props.model != null && typeof props.model === 'object',
      'model must supply video tensor settings'
    );
    const model = captureModelSettings(id, props.model);
    getGPUVideoFrameTensorParameterValues(model, `${id} model`);
    validateRequirement(
      id,
      props.output != null,
      'output must supply the batch tensor, validity, cameraValidity and status.complete'
    );
    const output = captureConstructionFields(props.output, [
      'tensor',
      'validity',
      'cameraValidity',
      'frameStamps',
      'status'
    ]);
    validateRequirement(id, output.status != null, 'output.status must supply complete');
    const status = captureWritableStatusFields(id, output.status, ['complete']);
    validateModelTensorView(id, 'parameters', parameters, 'uint32', cameraCount);
    validateRequirement(
      id,
      (frameStamps === undefined) === (output.frameStamps === undefined),
      'frameStamps and output.frameStamps must be supplied together'
    );
    if (frameStamps !== undefined && output.frameStamps !== undefined) {
      const wordCount = cameraCount * GPU_FRAME_STAMP_LAYOUT.wordCount;
      validateModelTensorView(id, 'frameStamps', frameStamps, 'uint32', wordCount);
      validateModelTensorView(id, 'output.frameStamps', output.frameStamps, 'uint32', wordCount);
      validateRequirement(
        id,
        (frameStamps.buffer.usage & Buffer.COPY_SRC) !== 0,
        'frameStamps buffer usage must include Buffer.COPY_SRC'
      );
      validateRequirement(
        id,
        (output.frameStamps.buffer.usage & Buffer.COPY_DST) !== 0,
        'output.frameStamps buffer usage must include Buffer.COPY_DST'
      );
    }
    if (normalizationParameters !== undefined) {
      validateModelTensorView(
        id,
        'normalizationParameters',
        normalizationParameters,
        'float32',
        VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
      );
    }
    const graph = parameters.buffer.graph as GPUCommandGraph;
    const sources = Object.freeze(
      Array.from({length: cameraCount}, (_, cameraIndex) =>
        captureTextureSource(id, `sources[${cameraIndex}]`, props.sources[cameraIndex], graph)
      )
    );
    const cameraPlans = Object.freeze(
      sources.map((source, cameraIndex) => {
        const texture = source.kind === 'texture' ? source.view : source.texture;
        return getGPUVideoFrameTensorPlan(
          [texture.width, texture.height],
          model,
          `${id} model for sources[${cameraIndex}]`
        );
      })
    );
    const firstPlan = cameraPlans[0];
    const [width, height] = firstPlan.tensorSize;
    validateRequirement(
      id,
      cameraPlans.every(plan => plan.tensorSize[0] === width && plan.tensorSize[1] === height),
      'model.tensorSize must resolve to the same width and height for every source'
    );
    const pixelCount = width * height;
    const valueCount = 3 * cameraCount * pixelCount;
    validateCapacity(id, 'output.tensor value count', valueCount, 3, MAXIMUM_TENSOR_VALUE_COUNT);
    const packedHalf = firstPlan.dtype === 'float16';
    const tensorWordCount = packedHalf ? Math.ceil(valueCount / 2) : valueCount;
    validateModelTensorView(
      id,
      'output.tensor',
      output.tensor,
      packedHalf ? 'uint32' : 'float32',
      tensorWordCount
    );
    validateModelTensorView(
      id,
      'output.validity',
      output.validity,
      'uint32',
      cameraCount * pixelCount
    );
    validateModelTensorView(
      id,
      'output.cameraValidity',
      output.cameraValidity,
      'uint32',
      cameraCount
    );
    validateModelTensorView(id, 'output.status.complete', status.complete, 'uint32', 1);
    this.callerViews = validateModelTensorResources(
      id,
      device,
      graph,
      {parameters, frameStamps, normalizationParameters},
      {
        'output.tensor': output.tensor,
        'output.validity': output.validity,
        'output.cameraValidity': output.cameraValidity,
        'output.frameStamps': output.frameStamps,
        'output.status.complete': status.complete
      }
    );
    validateModelTensorDispatch(id, device, tensorWordCount, 8);
    let estimatedCommandNodeCount = 1 + Number(frameStamps !== undefined);
    for (const [cameraIndex, source] of sources.entries()) {
      estimatedCommandNodeCount += preflightVideoMapper(
        getVideoMapperId(id, cameraIndex),
        device,
        source,
        model,
        cameraPlans[cameraIndex],
        normalizationParameters !== undefined
      );
    }
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.graph = graph;
    this.sources = sources;
    this.model = model;
    this.parameters = parameters;
    this.frameStamps = frameStamps;
    this.normalizationParameters = normalizationParameters;
    this.output = Object.freeze({...output, status});
    this.cameraPlans = cameraPlans;
    this.pixelCount = pixelCount;
    this.tensorWordCount = tensorWordCount;
    const [, firstAxis, secondAxis, thirdAxis] = firstPlan.inputShape;
    this.inputShape = Object.freeze([cameraCount, firstAxis, secondAxis, thirdAxis] as const);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output, parameters, frameStamps, pixelCount, tensorWordCount} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    const cameraCount = this.cameras.length;
    const plan = this.cameraPlans[0];
    const packedHalf = plan.dtype === 'float16';
    const alignment = Math.max(
      WORD_BYTE_LENGTH,
      graph.device.limits.minStorageBufferOffsetAlignment
    );
    const alignWords = (length: number) =>
      (Math.ceil((length * WORD_BYTE_LENGTH) / alignment) * alignment) / WORD_BYTE_LENGTH;
    const tensorStride = alignWords(plan.tensorWordCount);
    const validityStride = alignWords(pixelCount);
    const completeStride = alignWords(1);
    const tensorLength = cameraCount * tensorStride;
    const validityLength = cameraCount * validityStride;
    const completeLength = cameraCount * completeStride;
    validateModelTensorScratch(id, graph.device, {
      'camera tensor staging': tensorLength * WORD_BYTE_LENGTH,
      'camera validity staging': validityLength * WORD_BYTE_LENGTH,
      'camera completeness staging': completeLength * WORD_BYTE_LENGTH
    });
    const tensorFormat = packedHalf ? 'uint32' : 'float32';
    const cameraTensor = createContributorTransientView(
      graph,
      `${id}-internal-camera-tensor`,
      tensorFormat,
      tensorLength
    );
    const cameraPixels = createContributorTransientView(
      graph,
      `${id}-internal-camera-pixels`,
      'uint32',
      validityLength
    );
    const cameraComplete = createContributorTransientView(
      graph,
      `${id}-internal-camera-complete`,
      'uint32',
      completeLength
    );
    const nodes = this.sources.flatMap((source, cameraIndex) => {
      const tensorRange = {
        length: plan.tensorWordCount,
        byteOffset: cameraIndex * tensorStride * WORD_BYTE_LENGTH
      };
      const tensor = packedHalf
        ? graph.createDataView(cameraTensor.buffer, {...tensorRange, format: 'uint32'})
        : graph.createDataView(cameraTensor.buffer, {...tensorRange, format: 'float32'});
      const validity = graph.createDataView(cameraPixels.buffer, {
        format: 'uint32',
        length: pixelCount,
        byteOffset: cameraIndex * validityStride * WORD_BYTE_LENGTH
      });
      const complete = graph.createDataView(cameraComplete.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: cameraIndex * completeStride * WORD_BYTE_LENGTH
      });
      return new GPUVideoFrameTensor({
        ...this.model,
        id: getVideoMapperId(id, cameraIndex),
        device: graph.device,
        source,
        parameters: this.normalizationParameters,
        output: {tensor, validity, status: {complete}}
      }).getCommandNodes(graph);
    });
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: id,
        invocationCount: tensorWordCount,
        workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('frameMask', parameters),
          getWGSLKernelBinding('cameraTensor', cameraTensor),
          getWGSLKernelBinding('cameraPixels', cameraPixels),
          getWGSLKernelBinding('cameraComplete', cameraComplete),
          getWGSLKernelBinding('tensorValues', output.tensor, 'read_write'),
          getWGSLKernelBinding('pixelValidity', output.validity, 'read_write'),
          getWGSLKernelBinding('cameraValidity', output.cameraValidity, 'read_write'),
          getWGSLKernelBinding('batchComplete', output.status.complete, 'read_write')
        ],
        ...getCameraRigPublishKernel({
          cameraCount,
          pixelCount,
          tensorStride,
          validityStride,
          completeStride,
          packedHalf
        })
      })
    );
    const outputFrameStamps = output.frameStamps;
    if (frameStamps !== undefined && outputFrameStamps !== undefined) {
      const size = frameStamps.length * WORD_BYTE_LENGTH;
      nodes.push({
        type: 'copy',
        id: `${id}-publish-stamps`,
        dependsOn: [`${id}-publish`],
        resources: [
          {buffer: frameStamps, usage: 'copy-source'},
          {buffer: outputFrameStamps, usage: 'copy-destination'}
        ],
        workload: {operation: id, commandCount: 1, readByteLength: size, writeByteLength: size},
        compile: () => ({
          encode: ({commandEncoder, getBuffer}) => {
            commandEncoder.copyBufferToBuffer({
              sourceBuffer: getBuffer(frameStamps),
              sourceOffset: frameStamps.byteOffset,
              destinationBuffer: getBuffer(outputFrameStamps),
              destinationOffset: outputFrameStamps.byteOffset,
              size
            });
          }
        })
      } satisfies GPUCommandGraphCopyNode<Parameters>);
    }
    return nodes;
  }
}

function getVideoMapperId(id: string, cameraIndex: number): string {
  return `${id}-internal-camera-${cameraIndex}`;
}

/** Use the mapper's own scratch preflight and node estimate on a graph of metadata only. */
function preflightVideoMapper(
  id: string,
  device: Device,
  source: GPUVideoFrameTextureSource,
  model: Readonly<GPUVideoFrameTensorSettings>,
  plan: GPUVideoFrameTensorPlan,
  hasNormalizationParameters: boolean
): number {
  const preparation = new GPUCommandGraph(device, {id: `${id}-preflight`});
  const [width, height] = plan.sourceSize;
  const preparedSource: GPUVideoFrameTextureSource =
    source.kind === 'external'
      ? {
          kind: 'external',
          texture: preparation.importExternalTexture({id: 'source', width, height})
        }
      : {
          kind: 'texture',
          view: preparation.createTextureView(
            preparation.importTexture({
              id: 'source',
              width,
              height,
              format: source.view.format,
              usage: source.view.texture.usage
            })
          )
        };
  const parameters = hasNormalizationParameters
    ? createContributorTransientView(
        preparation,
        `${id}-internal-preflight-normalization`,
        'float32',
        VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
      )
    : undefined;
  const tensorId = `${id}-internal-preflight-tensor`;
  const tensor =
    plan.dtype === 'float16'
      ? createContributorTransientView(preparation, tensorId, 'uint32', plan.tensorWordCount)
      : createContributorTransientView(preparation, tensorId, 'float32', plan.tensorWordCount);
  const validity = createContributorTransientView(
    preparation,
    `${id}-internal-preflight-validity`,
    'uint32',
    plan.tensorSize[0] * plan.tensorSize[1]
  );
  const complete = createContributorTransientView(
    preparation,
    `${id}-internal-preflight-complete`,
    'uint32',
    1
  );
  const mapper = new GPUVideoFrameTensor({
    ...model,
    id,
    device,
    source: preparedSource,
    parameters,
    output: {tensor, validity, status: {complete}}
  });
  // Declaration checks storage limits. No GPU resources are allocated without compilation.
  preparation.add(mapper);
  return mapper.estimatedCommandNodeCount;
}

function captureModelSettings(
  id: string,
  input: GPUVideoFrameTensorSettings
): Readonly<GPUVideoFrameTensorSettings> {
  const fields = captureConstructionFields(input, [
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
    'fillValue'
  ]);
  const {tensorSize, sourceCrop, mean, standardDeviation} = fields;
  validateRequirement(
    id,
    tensorSize === undefined || (Array.isArray(tensorSize) && tensorSize.length === 2),
    'model.tensorSize must be [width, height]'
  );
  validateRequirement(
    id,
    mean === undefined || (Array.isArray(mean) && mean.length === 3),
    'model.mean must have three RGB values'
  );
  validateRequirement(
    id,
    standardDeviation === undefined ||
      (Array.isArray(standardDeviation) && standardDeviation.length === 3),
    'model.standardDeviation must have three RGB values'
  );
  validateRequirement(
    id,
    sourceCrop === undefined || (sourceCrop !== null && typeof sourceCrop === 'object'),
    'model.sourceCrop must contain left, top, width and height'
  );
  return Object.freeze({
    ...fields,
    tensorSize: tensorSize && Object.freeze([tensorSize[0], tensorSize[1]] as const),
    sourceCrop:
      sourceCrop && captureConstructionFields(sourceCrop, ['left', 'top', 'width', 'height']),
    mean: mean && Object.freeze([mean[0], mean[1], mean[2]] as const),
    standardDeviation:
      standardDeviation &&
      Object.freeze([standardDeviation[0], standardDeviation[1], standardDeviation[2]] as const)
  });
}

function captureTextureSource(
  id: string,
  path: string,
  input: GPUVideoFrameTextureSource,
  graph: GPUCommandGraph
): GPUVideoFrameTextureSource {
  const kind = input?.kind;
  validateRequirement(
    id,
    kind === 'texture' || kind === 'external',
    `${path}.kind must be texture or external`
  );
  if (input.kind === 'external') {
    const {texture} = input;
    validateRequirement(
      id,
      texture instanceof GPUGraphExternalTextureHandle && texture.graph === graph,
      `${path}.texture must be an external texture in the caller graph`
    );
    return captureVideoFrameTextureSource(
      id,
      {kind: input.kind, texture, alphaMode: input.alphaMode},
      path
    );
  }
  const {view} = input;
  validateRequirement(
    id,
    view?.texture?.graph === graph,
    `${path}.view must be a texture view in the caller graph`
  );
  validateRequirement(
    id,
    view.dimension === '2d' && view.texture.samples === 1,
    `${path}.view must be 2D and single sampled`
  );
  validateRequirement(
    id,
    view.format === 'rgba8unorm' || view.format === 'bgra8unorm',
    `${path}.view.format must be rgba8unorm or bgra8unorm`
  );
  validateRequirement(
    id,
    (view.texture.usage & Texture.SAMPLE) !== 0,
    `${path}.view texture usage must include Texture.SAMPLE`
  );
  return Object.freeze({kind: 'texture', view});
}
