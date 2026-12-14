// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeuralResidualLayerNorm} from '../../analysis-core/neural-kernels/index';
import {
  getDepthAttentionKernel,
  getDepthAttentionWorkgroupByteLength,
  getDepthLayerNormBody
} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import type {PrithviEncoderPlan} from './gpu-raster-prithvi-encoder';
import {
  getPrithviGatherBody,
  getPrithviMetadataKernel,
  getPrithviProjectionKernel,
  getPrithviPublishBody,
  getPrithviTokenKernel,
  PRITHVI_COMPLETE_WGSL
} from './prithvi-encoder-kernels';
import {
  PRITHVI_BLOCK_COUNT,
  PRITHVI_EMBEDDING_WIDTH,
  PRITHVI_FEED_FORWARD_WIDTH,
  PRITHVI_HEAD_COUNT,
  PRITHVI_HLS_BANDS,
  PRITHVI_LAYER_NORM_EPSILON,
  PRITHVI_MAXIMUM_FINAL_HIDDEN_MAGNITUDE,
  PRITHVI_PATCH_ELEMENTS
} from './prithvi-encoder-parameters';

const OPERATION = 'GPURasterPrithviEncoder';
const WORKGROUP_SIZE = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

export function getPrithviEncoderNodeCount(frameCount: number, withMetadata: boolean): number {
  // Gather per band, initialize flag and epsilon, project and assemble tokens, optional metadata.
  // A block has four matmuls with epilogues, two norms and one attention dispatch.
  // The shared final norm uses four nodes. Two more publish the raster and its certificate.
  return (
    PRITHVI_HLS_BANDS.length * frameCount +
    4 +
    Number(withMetadata) +
    11 * PRITHVI_BLOCK_COUNT +
    4 +
    2
  );
}

export function buildPrithviEncoderNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: PrithviEncoderPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    shape,
    frames,
    standardize,
    weightLayout,
    weights,
    output,
    temporalCoordinates,
    locationCoordinates
  } = plan;
  const {patchCount, frameCount, width, height, dimensions} = shape;
  const withMetadata = temporalCoordinates !== undefined || locationCoordinates !== undefined;
  const patchTokenCount = patchCount * frameCount;
  const tokenCount = 1 + patchTokenCount;
  const hiddenLength = tokenCount * PRITHVI_EMBEDDING_WIDTH;
  const scratch = {
    patches: patchTokenCount * PRITHVI_PATCH_ELEMENTS,
    patchProjection: patchTokenCount * PRITHVI_EMBEDDING_WIDTH,
    hidden: hiddenLength,
    normalized: hiddenLength,
    projections: 3 * hiddenLength,
    attended: hiddenLength,
    residual: hiddenLength,
    expanded: tokenCount * PRITHVI_FEED_FORWARD_WIDTH,
    encodedMetadata: withMetadata ? 2 * dimensions : 0,
    invalid: 1,
    epsilon: 1,
    normalizedComplete: 1
  };
  preflightPrithviDevice(graph, plan, scratch, tokenCount, withMetadata);

  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        workgroupSize: WORKGROUP_SIZE,
        ...description
      })
    );
  };
  const read = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view);
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const allocate = (name: keyof typeof scratch) =>
    createTransientView(graph, `${id}-${name}-storage`, 'float32', scratch[name]);
  const patches = allocate('patches');
  const patchProjection = allocate('patchProjection');
  const hidden = allocate('hidden');
  const normalized = allocate('normalized');
  const projections = allocate('projections');
  const attended = allocate('attended');
  const residualValues = allocate('residual');
  const expanded = allocate('expanded');
  const encodedMetadata = withMetadata ? allocate('encodedMetadata') : undefined;
  const epsilon = allocate('epsilon');
  const invalid = createTransientView(graph, `${id}-invalid-storage`, 'uint32', scratch.invalid);
  const normalizedComplete = createTransientView(
    graph,
    `${id}-final-complete-storage`,
    'uint32',
    scratch.normalizedComplete
  );
  const invalidAtomic = getWGSLKernelBinding('invalid', invalid, 'atomic');

  const tensors = new Map<string, GraphDataView<'float32'>>();
  const tensor = (name: string): GraphDataView<'float32'> => {
    const existing = tensors.get(name);
    if (existing) return existing;
    const {buffer, offset, shape: tensorShape} = weightLayout.tensors[name];
    const shard = weights[buffer];
    const view = graph.createDataView(shard.buffer, {
      format: 'float32',
      byteOffset: shard.byteOffset + offset * WORD_BYTES,
      length: tensorShape.reduce((product, size) => product * size, 1)
    });
    tensors.set(name, view);
    return view;
  };
  const addMatrixProduct = (
    name: string,
    layer: string,
    rowCount: number,
    source: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>
  ) => {
    const tensorName = `${layer}.weight`;
    const [innerWidth, columnCount] = weightLayout.tensors[tensorName].shape;
    nodes.push(
      ...new GPUMatMul({
        id: `${id}-${name}-matmul`,
        left: source,
        right: tensor(tensorName),
        output: destination,
        m: rowCount,
        k: innerWidth,
        n: columnCount
      }).getCommandNodes(graph)
    );
  };
  const project = (
    name: string,
    layer: string,
    source: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>,
    residual?: GraphDataView<'float32'>,
    activate = false,
    maximumMagnitude?: number
  ) => {
    const [, columnCount] = weightLayout.tensors[`${layer}.weight`].shape;
    addMatrixProduct(name, layer, tokenCount, source, destination);
    kernel(`${name}-epilogue`, {
      invocationCount: tokenCount * columnCount,
      bindings: [
        write('destination', destination),
        read('bias', tensor(`${layer}.bias`)),
        invalidAtomic,
        ...(residual ? [read('residual', residual)] : [])
      ],
      ...getPrithviProjectionKernel(columnCount, residual !== undefined, activate, maximumMagnitude)
    });
  };
  const normalize = (name: string, layer: string, source: GraphDataView<'float32'>) => {
    kernel(name, {
      invocationCount: tokenCount,
      bindings: [
        read('source', source),
        read('gain', tensor(`${layer}.weight`)),
        read('shift', tensor(`${layer}.bias`)),
        write('destination', normalized)
      ],
      // The shared Depth Anything norm uses a smaller epsilon than Prithvi's torch LayerNorm.
      body: getDepthLayerNormBody(PRITHVI_EMBEDDING_WIDTH, 0).replace(
        'sqrt(1e-6)',
        `sqrt(${PRITHVI_LAYER_NORM_EPSILON})`
      )
    });
  };

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-invalid`,
      operation: OPERATION,
      view: invalid,
      type: 'u32',
      value: '0u'
    })
  );
  for (const [frameIndex, frame] of frames.entries()) {
    for (const [bandIndex, band] of frame.entries()) {
      kernel(`gather-${frameIndex}-${PRITHVI_HLS_BANDS[bandIndex]}`, {
        invocationCount: width * height,
        bindings: [
          read('band', band.values),
          write('destination', patches),
          invalidAtomic,
          ...(band.validity ? [read('bandValidity', band.validity)] : [])
        ],
        declarations: RASTER_FINITE_WGSL,
        body: getPrithviGatherBody(
          shape,
          frameIndex,
          bandIndex,
          band.validity !== undefined,
          standardize
        )
      });
    }
  }
  addMatrixProduct(
    'patch-projection',
    'patch_embed.proj',
    patchTokenCount,
    patches,
    patchProjection
  );
  if (encodedMetadata) {
    kernel('metadata', {
      invocationCount: dimensions,
      bindings: [
        ...(temporalCoordinates
          ? [
              read('temporalCoordinates', temporalCoordinates),
              read('timeScale', tensor('temporal_embed_enc.scale'))
            ]
          : []),
        ...(locationCoordinates
          ? [
              read('locationCoordinates', locationCoordinates),
              read('locationScale', tensor('location_embed_enc.scale'))
            ]
          : []),
        write('destination', encodedMetadata),
        invalidAtomic
      ],
      ...getPrithviMetadataKernel(
        temporalCoordinates !== undefined,
        locationCoordinates !== undefined
      )
    });
  }
  kernel('assemble-tokens', {
    invocationCount: hiddenLength,
    bindings: [
      read('projected', patchProjection),
      read('bias', tensor('patch_embed.proj.bias')),
      read('source', tensor('pos_embed')),
      read('classToken', tensor('cls_token')),
      ...(encodedMetadata ? [read('encodedMetadata', encodedMetadata)] : []),
      write('destination', hidden),
      invalidAtomic
    ],
    ...getPrithviTokenKernel(shape, withMetadata)
  });

  const attention = getDepthAttentionKernel(
    tokenCount,
    PRITHVI_EMBEDDING_WIDTH,
    PRITHVI_HEAD_COUNT
  );
  for (let blockIndex = 0; blockIndex < PRITHVI_BLOCK_COUNT; blockIndex++) {
    const stage = `block-${blockIndex}`;
    const layer = `blocks.${blockIndex}`;
    normalize(`${stage}-norm1`, `${layer}.norm1`, hidden);
    project(`${stage}-qkv`, `${layer}.attn.qkv`, normalized, projections);
    kernel(`${stage}-attention`, {
      invocationCount: tokenCount * PRITHVI_HEAD_COUNT * WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [read('projections', projections), write('destination', attended)],
      ...attention
    });
    project(`${stage}-attention-output`, `${layer}.attn.proj`, attended, residualValues, hidden);
    normalize(`${stage}-norm2`, `${layer}.norm2`, residualValues);
    project(`${stage}-expand`, `${layer}.mlp.fc1`, normalized, expanded, undefined, true);
    project(
      `${stage}-contract`,
      `${layer}.mlp.fc2`,
      expanded,
      hidden,
      residualValues,
      false,
      blockIndex === PRITHVI_BLOCK_COUNT - 1 ? PRITHVI_MAXIMUM_FINAL_HIDDEN_MAGNITUDE : undefined
    );
  }

  nodes.push(
    createFillNode(graph, {
      id: `${id}-epsilon`,
      operation: OPERATION,
      view: epsilon,
      type: 'f32',
      value: String(PRITHVI_LAYER_NORM_EPSILON)
    })
  );
  nodes.push(
    ...new GPUNeuralResidualLayerNorm({
      id: `${id}-final-norm`,
      device: graph.device,
      rowCount: tokenCount,
      width: PRITHVI_EMBEDDING_WIDTH,
      input: hidden,
      scale: tensor('norm.weight'),
      shift: tensor('norm.bias'),
      parameters: epsilon,
      output: {values: normalized, status: {complete: normalizedComplete}}
    }).getCommandNodes(graph)
  );
  kernel('publish-vectors', {
    invocationCount: patchCount * dimensions,
    bindings: [
      read('invalid', invalid),
      read('normalizedComplete', normalizedComplete),
      read('normalized', normalized),
      write('vectors', output.vectors),
      write('validity', output.validity)
    ],
    declarations: RASTER_FINITE_WGSL,
    body: getPrithviPublishBody(shape)
  });
  kernel('publish-status', {
    invocationCount: 1,
    bindings: [
      read('invalid', invalid),
      read('normalizedComplete', normalizedComplete),
      write('complete', output.status.complete)
    ],
    body: `complete[completeOffset] = u32(${PRITHVI_COMPLETE_WGSL});`
  });
  return nodes;
}

function preflightPrithviDevice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: PrithviEncoderPlan,
  scratch: Readonly<Record<string, number>>,
  tokenCount: number,
  withMetadata: boolean
): void {
  const {device} = graph;
  const {limits} = device;
  const {id, views} = plan;
  validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU compute');
  validateGraphChunkBindingRanges(graph, id, views);
  for (const [name, view] of Object.entries(views)) {
    if (view)
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        limits.maxBufferSize
      );
  }
  // Published matmul uses a 16×16 tile. The shared fill uses 256 lanes on X.
  validateMaximumCount(id, 'workgroup invocations', 256, limits.maxComputeInvocationsPerWorkgroup);
  validateMaximumCount(id, 'workgroup size X', 256, limits.maxComputeWorkgroupSizeX);
  validateMaximumCount(id, 'workgroup size Y', 16, limits.maxComputeWorkgroupSizeY);
  validateMaximumCount(id, 'workgroup size Z', 1, limits.maxComputeWorkgroupSizeZ);
  validateMaximumCount(
    id,
    'workgroup storage bytes',
    Math.max(2048, getDepthAttentionWorkgroupByteLength(tokenCount)),
    limits.maxComputeWorkgroupStorageSize
  );
  const bindingCount = withMetadata ? 7 : 6;
  validateMaximumCount(
    id,
    'storage buffer bindings',
    bindingCount,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(id, 'bindings per group', bindingCount, limits.maxBindingsPerBindGroup);
  validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
  const {width, height} = plan.shape;
  const largestDispatch = Math.max(
    Math.ceil((width * height) / WORKGROUP_SIZE),
    Math.ceil((tokenCount * PRITHVI_FEED_FORWARD_WIDTH) / WORKGROUP_SIZE),
    tokenCount * PRITHVI_HEAD_COUNT,
    Math.ceil(tokenCount / 16) * Math.ceil(PRITHVI_FEED_FORWARD_WIDTH / 16)
  );
  validateMaximumCount(
    id,
    'workgroups per dispatch',
    largestDispatch,
    limits.maxComputeWorkgroupsPerDimension ** 3
  );
  for (const [name, length] of Object.entries(scratch)) {
    if (length === 0) continue;
    const byteLength = length * WORD_BYTES;
    validateGPUStorageBindingByteLength(
      device,
      id,
      `${name} scratch`,
      byteLength,
      'reduce grid dimensions or frame count'
    );
    validateMaximumCount(
      id,
      `${name} scratch byteLength`,
      byteLength,
      limits.maxBufferSize,
      'maxBufferSize'
    );
  }
}
