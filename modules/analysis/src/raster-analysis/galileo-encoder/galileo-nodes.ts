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
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeuralFlashAttention} from '../../analysis-core/neural-kernels/index';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import {NEURAL_WORKGROUP_SIZE} from '../../analysis-core/neural-kernels/neural-kernel';
import {DEPTH_GELU_WGSL, getDepthLayerNormBody} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {GalileoConfiguration} from './gpu-raster-galileo-encoder';
import {
  getGalileoEncodingBody,
  getGalileoGatherBody,
  getGalileoGroupMaskBody,
  getGalileoPoolBody
} from './galileo-kernels';
import {GALILEO_MLP_RATIO} from './galileo-parameters';

// The published GPUMatMul tiles each axis in groups of 16, with two f32 tiles in shared memory.
const MATRIX_TILE_EDGE = 16;
const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

export function getGalileoCommandNodeBudget(configuration: GalileoConfiguration): number {
  const {blockCount, tokenCount, groupPlans, outputs} = configuration;
  const groupNodes = groupPlans.reduce((count, group) => count + group.bands.length + 3, 0);
  // Eleven explicit nodes and three attention nodes per block, plus at most one merge
  // per bit of the key count. Each packed GPUMatMul has one left/right/output chunk.
  const blockNodes = 14 + Math.ceil(Math.log2(tokenCount));
  return groupNodes + blockCount * blockNodes + 5 + Number(outputs.pixels !== undefined);
}

export function createGalileoNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  configuration: GalileoConfiguration
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    patchGrid,
    patchSize,
    patchCount,
    pixelCount,
    embeddingWidth: width,
    headCount,
    blockCount,
    tokenCount,
    groupPlans,
    layout,
    weights,
    parameters,
    months,
    outputs
  } = configuration;
  const headWidth = width / headCount;
  const expandedWidth = GALILEO_MLP_RATIO * width;
  const tensorLength = tokenCount * width;
  const matrixLength = tokenCount * expandedWidth;
  const groupSampleLength = Math.max(...groupPlans.map(group => group.rows * group.elements));
  const {device} = graph;
  validateRequirement(id, device.type === 'webgpu', 'graph.device must be a WebGPU device');
  for (const [name, length] of Object.entries({
    'group sample scratch': groupSampleLength,
    'token scratch': tensorLength,
    'feed-forward and matrix scratch': matrixLength,
    'patch pooling scratch': patchCount * width
  })) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      length * WORD_BYTES,
      'reduce grid size or timeCount'
    );
    validateMaximumCount(
      id,
      `${name} byteLength (maxBufferSize)`,
      length * WORD_BYTES,
      device.limits.maxBufferSize
    );
  }
  const maximumBindings = Math.max(
    5,
    ...groupPlans.map(group => 5 + 2 * Number(group.temporal) + Number(group.spatial))
  );
  validateMaximumCount(
    id,
    'storage buffer count',
    maximumBindings,
    device.limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'bindings per bind group',
    maximumBindings,
    device.limits.maxBindingsPerBindGroup
  );
  validateMaximumCount(
    id,
    'matrix workgroup size x',
    MATRIX_TILE_EDGE,
    device.limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'matrix workgroup size y',
    MATRIX_TILE_EDGE,
    device.limits.maxComputeWorkgroupSizeY
  );
  validateMaximumCount(
    id,
    'matrix workgroup invocation count',
    MATRIX_TILE_EDGE ** 2,
    device.limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'matrix workgroup storage bytes',
    2 * MATRIX_TILE_EDGE ** 2 * WORD_BYTES,
    device.limits.maxComputeWorkgroupStorageSize
  );
  validateMaximumCount(id, 'bind group count', 1, device.limits.maxBindGroups);
  validateMaximumCount(id, 'workgroup size z', 1, device.limits.maxComputeWorkgroupSizeZ);
  validateMaximumCount(
    id,
    'weights buffer byteLength',
    weights.buffer.byteLength,
    device.limits.maxBufferSize
  );
  validateMaximumCount(
    id,
    'matrix dispatch workgroup count',
    Math.ceil(tokenCount / MATRIX_TILE_EDGE) * Math.ceil(expandedWidth / MATRIX_TILE_EDGE),
    device.limits.maxComputeWorkgroupsPerDimension ** 3
  );
  // FlashAttention uses this same planner. Check its device-dependent summary allocation
  // and dispatch before any transient ID is registered on the caller's graph.
  const attentionShape = {
    batchSize: 1,
    headCount,
    queryCount: tokenCount,
    keyCount: tokenCount,
    queryWidth: headWidth,
    valueWidth: headWidth
  };
  const attentionLayout = planNeuralAttention(id, device, {...attentionShape, parameters: false});
  validateMaximumCount(
    id,
    'attention workgroup storage bytes',
    attentionLayout.tile.bytes,
    device.limits.maxComputeWorkgroupStorageSize
  );
  preflightWGSLKernelNode(graph, {
    id,
    operation: id,
    bindings: [],
    workgroupSize: NEURAL_WORKGROUP_SIZE,
    invocationCount: Math.max(
      attentionLayout.invocationCount,
      matrixLength,
      groupSampleLength,
      (outputs.pixels ? pixelCount : patchCount) * width
    )
  });

  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const groupSamples = floats('group-samples', groupSampleLength);
  const attentionMask = floats('attention-mask', tokenCount);
  const hidden = floats('hidden', tensorLength);
  const attentionResidual = floats('attention-residual', tensorLength);
  const normalized = floats('normalized', tensorLength);
  const matrix = floats('matrix', matrixLength);
  const query = floats('query', tensorLength);
  const key = floats('key', tensorLength);
  const values = floats('values', tensorLength);
  const attentionHeads = floats('attention-heads', tensorLength);
  const attentionRows = floats('attention-rows', tensorLength);
  const expanded = floats('expanded', matrixLength);
  const pooled = floats('pooled', patchCount * width);
  const attentionComplete = createTransientView(graph, `${id}-attention-complete`, 'uint32', 1);
  const attention = Array.from(
    {length: blockCount},
    (_, block) =>
      new GPUNeuralFlashAttention({
        id: `${id}-block-${block}-attention`,
        device,
        ...attentionShape,
        query,
        key,
        inputValues: values,
        mask: {values: attentionMask, shape: [1, 1, 1, tokenCount]},
        output: {values: attentionHeads, status: {complete: attentionComplete}}
      })
  );

  const tensors = new Map<string, GraphDataView<'float32'>>();
  const weight = (name: string) => {
    const existing = tensors.get(name);
    if (existing) return existing;
    const {offset, length} = layout.tensors.get(name)!;
    const view = graph.createDataView(weights.buffer, {
      format: 'float32',
      byteOffset: weights.byteOffset + offset * WORD_BYTES,
      length
    });
    tensors.set(name, view);
    return view;
  };

  const nodes: GPUCommandNode<Parameters>[] = [];
  const read = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view);
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const kernel = (
    name: string,
    invocationCount: number,
    bindings: readonly WGSLKernelBinding[],
    body: string,
    declarations?: string
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: id,
        invocationCount,
        bindings,
        body,
        declarations,
        workgroupSize: NEURAL_WORKGROUP_SIZE
      })
    );
  };
  const multiply = (
    stage: string,
    layer: string,
    input: GraphDataView<'float32'>,
    rows: number,
    inputWidth: number,
    outputWidth: number
  ) => {
    nodes.push(
      ...new GPUMatMul({
        id: `${id}-${stage}`,
        left: input,
        right: weight(`${layer}.weight`),
        output: matrix,
        m: rows,
        k: inputWidth,
        n: outputWidth
      }).getCommandNodes(graph)
    );
  };

  for (const group of groupPlans) {
    for (const [bandIndex, band] of group.bands.entries()) {
      kernel(
        `${group.name}-gather-${bandIndex}`,
        group.rows * (group.spatial ? patchSize ** 2 : 1),
        [
          read('values', band.values),
          ...(band.validity === undefined ? [] : [read('sourceValidity', band.validity)]),
          write('groupSamples', groupSamples)
        ],
        getGalileoGatherBody(group, band, bandIndex, grid, patchSize),
        RASTER_FINITE_WGSL
      );
    }
    kernel(
      `${group.name}-mask`,
      group.rows,
      [
        read('parameters', parameters),
        ...(group.temporal ? [read('months', months!)] : []),
        read('groupSamples', groupSamples),
        write('attentionMask', attentionMask)
      ],
      getGalileoGroupMaskBody(group),
      RASTER_FINITE_WGSL
    );
    multiply(
      `${group.name}-projection`,
      group.projection,
      groupSamples,
      group.rows,
      group.elements,
      width
    );
    kernel(
      `${group.name}-encode`,
      group.rows * width,
      [
        read('matrix', matrix),
        read('bias', weight(`${group.projection}.bias`)),
        read('channelEmbedding', weight(group.channelTensor)),
        read('attentionMask', attentionMask),
        ...(group.temporal ? [read('months', months!), read('temporal', weight('temporal'))] : []),
        ...(group.spatial ? [read('parameters', parameters)] : []),
        write('hidden', hidden)
      ],
      getGalileoEncodingBody(group, width, patchGrid.width, patchSize)
    );
  }

  // Galileo uses the PyTorch LayerNorm default epsilon, 1e-5.
  const normBody = getDepthLayerNormBody(width, 0).replace('sqrt(1e-6)', 'sqrt(1e-5)');
  const normalize = (stage: string, layer: string, source: GraphDataView<'float32'>) =>
    kernel(
      stage,
      tokenCount,
      [
        read('source', source),
        read('gain', weight(`${layer}.weight`)),
        read('shift', weight(`${layer}.bias`)),
        write('destination', normalized)
      ],
      normBody
    );
  const addResidual = (
    stage: string,
    layer: string,
    residual: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>
  ) =>
    kernel(
      stage,
      tensorLength,
      [
        read('matrix', matrix),
        read('bias', weight(`${layer}.bias`)),
        read('residual', residual),
        write('destination', destination)
      ],
      /* wgsl */ `
destination[destinationOffset + index] = residual[residualOffset + index] +
  (matrix[matrixOffset + index] + bias[biasOffset + index % ${width}u]);
`
    );

  nodes.push(
    createFillNode(graph, {
      id: `${id}-initialize-complete`,
      operation: id,
      view: outputs.complete,
      type: 'u32',
      value: '1u'
    })
  );
  for (const [block, attend] of attention.entries()) {
    const stage = `block-${block}`;
    const layer = `blocks.${block}`;
    const attentionLayer = `${layer}.attn`;
    normalize(`${stage}-norm1`, `${layer}.norm1`, hidden);
    multiply(`${stage}-qkv`, `${attentionLayer}.qkv`, normalized, tokenCount, width, 3 * width);
    kernel(
      `${stage}-attention-input`,
      tensorLength,
      [
        read('matrix', matrix),
        read('bias', weight(`${attentionLayer}.qkv.bias`)),
        write('query', query),
        write('key', key),
        write('values', values)
      ],
      /* wgsl */ `
let token = index / ${width}u;
let channel = index % ${width}u;
let head = channel / ${headWidth}u;
let headIndex = (head * ${tokenCount}u + token) * ${headWidth}u + channel % ${headWidth}u;
let base = matrixOffset + token * ${3 * width}u + channel;
query[queryOffset + headIndex] = matrix[base] + bias[biasOffset + channel];
key[keyOffset + headIndex] = matrix[base + ${width}u] + bias[biasOffset + ${width}u + channel];
values[valuesOffset + headIndex] = matrix[base + ${2 * width}u] + bias[biasOffset + ${2 * width}u + channel];
`
    );
    nodes.push(...attend.getCommandNodes(graph));
    kernel(
      `${stage}-attention-output`,
      tensorLength,
      [
        read('attentionHeads', attentionHeads),
        read('attentionMask', attentionMask),
        read('attentionComplete', attentionComplete),
        write('attentionRows', attentionRows),
        getWGSLKernelBinding('complete', outputs.complete, 'atomic')
      ],
      /* wgsl */ `
let token = index / ${width}u;
if (bitcast<u32>(attentionMask[attentionMaskOffset + token]) != 0u) {
  attentionRows[attentionRowsOffset + index] = 0.0;
  return;
}
let channel = index % ${width}u;
let head = channel / ${headWidth}u;
let headIndex = (head * ${tokenCount}u + token) * ${headWidth}u + channel % ${headWidth}u;
let value = attentionHeads[attentionHeadsOffset + headIndex];
// The shared certificate also covers masked query slots. Only visible failures count here.
if (attentionComplete[attentionCompleteOffset] == 0u && !finite(value)) {
  atomicAnd(&complete[completeOffset], 0u);
}
attentionRows[attentionRowsOffset + index] = value;
`,
      RASTER_FINITE_WGSL
    );
    multiply(
      `${stage}-attention-projection`,
      `${attentionLayer}.proj`,
      attentionRows,
      tokenCount,
      width,
      width
    );
    addResidual(`${stage}-attention-residual`, `${attentionLayer}.proj`, hidden, attentionResidual);
    normalize(`${stage}-norm2`, `${layer}.norm2`, attentionResidual);
    multiply(`${stage}-expand`, `${layer}.mlp.fc1`, normalized, tokenCount, width, expandedWidth);
    kernel(
      `${stage}-gelu`,
      matrixLength,
      [
        read('matrix', matrix),
        read('bias', weight(`${layer}.mlp.fc1.bias`)),
        write('expanded', expanded)
      ],
      /* wgsl */ `
expanded[expandedOffset + index] = gelu(matrix[matrixOffset + index] + bias[biasOffset + index % ${expandedWidth}u]);
`,
      DEPTH_GELU_WGSL
    );
    multiply(`${stage}-contract`, `${layer}.mlp.fc2`, expanded, tokenCount, expandedWidth, width);
    addResidual(`${stage}-mlp-residual`, `${layer}.mlp.fc2`, attentionResidual, hidden);
  }

  normalize('final-norm', 'norm', hidden);
  kernel(
    'pool',
    pooled.length,
    [read('source', normalized), read('attentionMask', attentionMask), write('pooled', pooled)],
    getGalileoPoolBody(groupPlans, width),
    RASTER_FINITE_WGSL
  );
  kernel(
    'patch-validity',
    patchCount,
    [
      read('pooled', pooled),
      write('validity', outputs.patches.validity),
      getWGSLKernelBinding('complete', outputs.complete, 'atomic')
    ],
    /* wgsl */ `
var valid = true;
for (var channel = 0u; channel < ${width}u && valid; channel += 1u) {
  valid = finite(pooled[pooledOffset + index * ${width}u + channel]);
}
validity[validityOffset + index] = u32(valid);
if (!valid) { atomicAnd(&complete[completeOffset], 0u); }
`,
    RASTER_FINITE_WGSL
  );
  kernel(
    'patch-vectors',
    pooled.length,
    [
      read('pooled', pooled),
      read('validity', outputs.patches.validity),
      write('vectors', outputs.patches.vectors)
    ],
    /* wgsl */ `
let valid = validity[validityOffset + index / ${width}u] != 0u;
vectors[vectorsOffset + index] = select(missing(), pooled[pooledOffset + index], valid);
`,
    RASTER_FINITE_WGSL
  );
  if (outputs.pixels) {
    kernel(
      'pixel-vectors',
      pixelCount * width,
      [
        read('patchVectors', outputs.patches.vectors),
        read('patchValidity', outputs.patches.validity),
        write('vectors', outputs.pixels.vectors),
        write('validity', outputs.pixels.validity)
      ],
      /* wgsl */ `
let pixel = index / ${width}u;
let channel = index % ${width}u;
let column = (pixel % ${grid.width}u) / ${patchSize}u;
let row = (pixel / ${grid.width}u) / ${patchSize}u;
let patchIndex = row * ${patchGrid.width}u + column;
vectors[vectorsOffset + index] = patchVectors[patchVectorsOffset + patchIndex * ${width}u + channel];
if (channel == 0u) { validity[validityOffset + pixel] = patchValidity[patchValidityOffset + patchIndex]; }
`
    );
  }
  return nodes;
}
