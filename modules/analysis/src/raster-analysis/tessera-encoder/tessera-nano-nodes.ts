// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUMatMul,
  GPUReduction,
  type GraphDataView,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {GPUTesseraNanoEncoderProps} from './gpu-tessera-nano-encoder';
import {
  getTesseraNanoAttentionBody,
  getTesseraNanoBiasBody,
  getTesseraNanoLayerNormBody,
  getTesseraNanoObservationKernel,
  getTesseraNanoPoolBody,
  getTesseraNanoPositionBody,
  getTesseraNanoPublishKernel,
  getTesseraNanoQuantizeKernel,
  getTesseraNanoQueryKeyBody,
  getTesseraNanoSoftmaxDeclarations,
  TESSERA_NANO_ATTENTION_WORKGROUP_SIZE
} from './tessera-nano-kernels';
import {
  getTesseraNanoSequenceCapacity,
  TESSERA_NANO_EMBEDDING_DIMENSIONS,
  TESSERA_NANO_MODEL
} from './tessera-nano-parameters';

const OPERATION = 'GPUTesseraNanoEncoder';
const {width, headCount, layerCount, feedForwardWidth, fusionInputWidth, fusionHiddenWidth} =
  TESSERA_NANO_MODEL;
const ATTENTION_WORKGROUP_SIZE = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
// Per backbone: preprocess (1), embed (4), layers (9 each), pool (2).
// Fusion and publication (4), optional quantization (1), and two published reduction nodes.
export const TESSERA_NANO_COMMAND_NODE_BUDGET = 2 * (7 + 9 * layerCount) + 4 + 1 + 2;

export function getTesseraNanoViewMaps(props: GPUTesseraNanoEncoderProps): {
  inputs: Record<string, GraphDataView | undefined>;
  outputs: Record<string, GraphDataView | undefined>;
} {
  const {sentinel2, sentinel1Ascending, sentinel1Descending, output} = props;
  return {
    inputs: {
      'sentinel2.observations': sentinel2?.observations,
      'sentinel2.mask': sentinel2?.mask,
      'sentinel1Ascending.observations': sentinel1Ascending?.observations,
      'sentinel1Ascending.mask': sentinel1Ascending?.mask,
      'sentinel1Descending.observations': sentinel1Descending?.observations,
      'sentinel1Descending.mask': sentinel1Descending?.mask,
      weights: props.weights
    },
    outputs: {
      'output.vectors': output.vectors,
      'output.validity': output.validity,
      'output.status.invalidCount': output.status.invalidCount,
      'output.quantized.words': output.quantized?.words,
      'output.quantized.scales': output.quantized?.scales
    }
  };
}

export function buildTesseraNanoNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTesseraNanoEncoderProps
): readonly GPUCommandNode<Parameters>[] {
  const {
    pixelCount,
    sentinel2,
    sentinel1Ascending,
    sentinel1Descending,
    weights,
    weightLayout,
    output
  } = props;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...description})
    );
  };
  if (pixelCount === 0) {
    validateGraphChunkBindingRanges(graph, id, {
      'output.status.invalidCount': output.status.invalidCount
    });
    return [
      createFillNode(graph, {
        id: `${id}-empty`,
        operation: OPERATION,
        view: output.status.invalidCount,
        type: 'u32',
        value: '0u'
      })
    ];
  }

  const opticalCount = sentinel2?.observationCount ?? 0;
  const ascendingCount = sentinel1Ascending?.observationCount ?? 0;
  const descendingCount = sentinel1Descending?.observationCount ?? 0;
  const opticalCapacity = getTesseraNanoSequenceCapacity(opticalCount);
  const radarCapacity = getTesseraNanoSequenceCapacity(ascendingCount + descendingCount);
  const maximumRows = pixelCount * Math.max(opticalCapacity, radarCapacity);
  const bandElements = pixelCount * Math.max(10 * opticalCapacity, 2 * radarCapacity);
  const scratchLengths = {
    invalidObservations: pixelCount * 2,
    bands: bandElements,
    days: maximumRows,
    hidden: maximumRows * width,
    next: maximumRows * width,
    expanded: maximumRows * Math.max(3 * width, feedForwardWidth),
    attention: maximumRows * width,
    poolLogits: maximumRows,
    fused: pixelCount * fusionInputWidth,
    fusionHidden: pixelCount * fusionHiddenWidth,
    projected: pixelCount * TESSERA_NANO_EMBEDDING_DIMENSIONS
  };
  preflightTesseraNanoDevice(graph, id, props, scratchLengths);

  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const opticalCounts = scratch('optical-counts', 'uint32', pixelCount);
  const radarCounts = scratch('radar-counts', 'uint32', pixelCount);
  const invalidObservations = scratch(
    'invalid-observations',
    'uint32',
    scratchLengths.invalidObservations
  );
  const invalid = scratch('invalid', 'uint32', pixelCount);
  const bands = scratch('bands', 'float32', scratchLengths.bands);
  const days = scratch('days', 'float32', scratchLengths.days);
  const hidden = scratch('hidden', 'float32', scratchLengths.hidden);
  const next = scratch('next', 'float32', scratchLengths.next);
  const expanded = scratch('expanded', 'float32', scratchLengths.expanded);
  const attention = scratch('attention-values', 'float32', scratchLengths.attention);
  const poolLogits = scratch('pool-logits', 'float32', scratchLengths.poolLogits);
  const fused = scratch('fused', 'float32', scratchLengths.fused);
  const fusionHidden = scratch('fusion-hidden', 'float32', scratchLengths.fusionHidden);
  const projected = scratch('projected', 'float32', scratchLengths.projected);
  const tensorOffset = (name: string) => weightLayout.tensors[name].offset;
  const weightBinding = rasterBinding('weights', weights);

  const project = (
    name: string,
    input: GraphDataView<'float32'>,
    result: GraphDataView<'float32'>,
    rows: number
  ) => {
    const {
      shape: [inputWidth, outputWidth],
      offset
    } = weightLayout.tensors[`${name}.weight`];
    const matrix = graph.createDataView(weights.buffer, {
      format: 'float32',
      byteOffset: weights.byteOffset + offset * 4,
      length: inputWidth * outputWidth
    });
    nodes.push(
      ...new GPUMatMul({
        id: `${id}-${name}-matmul`,
        left: input,
        right: matrix,
        output: result,
        m: rows,
        k: inputWidth,
        n: outputWidth
      }).getCommandNodes(graph)
    );
  };
  const bias = (
    name: string,
    values: GraphDataView<'float32'>,
    rows: number,
    channels: number,
    relu = false
  ) => {
    kernel(`${name}-bias`, {
      invocationCount: rows * channels,
      bindings: [weightBinding, rasterBinding('values', values, true)],
      body: getTesseraNanoBiasBody(channels, tensorOffset(`${name}.bias`), relu)
    });
  };
  const norm = (
    name: string,
    normName: string,
    values: GraphDataView<'float32'>,
    rows: number,
    channels: number,
    residual?: GraphDataView<'float32'>
  ) => {
    kernel(`${normName}-normalize`, {
      invocationCount: rows,
      bindings: [
        weightBinding,
        rasterBinding('values', values, true),
        ...(residual ? [rasterBinding('residual', residual)] : [])
      ],
      body: getTesseraNanoLayerNormBody({
        width: channels,
        bias: tensorOffset(`${name}.bias`),
        gain: tensorOffset(`${normName}.weight`),
        shift: tensorOffset(`${normName}.bias`),
        residual: Boolean(residual),
        relu: !residual
      })
    });
  };
  const sensorInputs = {
    s2: [
      ...(sentinel2 ? [rasterBinding('opticalFrames', sentinel2.observations)] : []),
      ...(sentinel2?.mask ? [rasterBinding('opticalMask', sentinel2.mask)] : [])
    ],
    s1: [
      ...(sentinel1Ascending
        ? [rasterBinding('ascendingFrames', sentinel1Ascending.observations)]
        : []),
      ...(sentinel1Ascending?.mask
        ? [rasterBinding('ascendingMask', sentinel1Ascending.mask)]
        : []),
      ...(sentinel1Descending
        ? [rasterBinding('descendingFrames', sentinel1Descending.observations)]
        : []),
      ...(sentinel1Descending?.mask
        ? [rasterBinding('descendingMask', sentinel1Descending.mask)]
        : [])
    ]
  };
  for (const sensor of [
    {name: 's2', capacity: opticalCapacity, counts: opticalCounts, fusedOffset: 0},
    {name: 's1', capacity: radarCapacity, counts: radarCounts, fusedOffset: width}
  ] as const) {
    const {name, capacity, counts, fusedOffset} = sensor;
    const rows = pixelCount * capacity;
    kernel(`${name}-preprocess`, {
      invocationCount: pixelCount,
      bindings: [
        ...sensorInputs[name],
        rasterBinding('counts', counts, true),
        rasterBinding('invalidObservations', invalidObservations, true),
        rasterBinding('bands', bands, true),
        rasterBinding('days', days, true)
      ],
      ...getTesseraNanoObservationKernel({
        optical: name === 's2',
        useOpticalMask: Boolean(sentinel2?.mask),
        useAscendingMask: Boolean(sentinel1Ascending?.mask),
        useDescendingMask: Boolean(sentinel1Descending?.mask),
        opticalCount,
        ascendingCount,
        descendingCount,
        capacity,
        standardize: props.standardize ?? true
      })
    });
    project(`${name}.embedFirst`, bands, next, rows);
    bias(`${name}.embedFirst`, next, rows, width, true);
    project(`${name}.embedSecond`, next, hidden, rows);
    kernel(`${name}-position`, {
      invocationCount: rows * width,
      bindings: [weightBinding, rasterBinding('days', days), rasterBinding('values', hidden, true)],
      body: getTesseraNanoPositionBody(tensorOffset(`${name}.embedSecond.bias`))
    });

    const softmax = getTesseraNanoSoftmaxDeclarations(capacity);
    for (let layer = 0; layer < layerCount; layer++) {
      const layerName = `${name}.layer${layer}`;
      const projectionName = `${layerName}.queryKeyValue`;
      project(projectionName, hidden, expanded, rows);
      if (weightLayout.qkNorm) {
        kernel(`${layerName}-query-key-normalize`, {
          invocationCount: rows * headCount,
          bindings: [weightBinding, rasterBinding('values', expanded, true)],
          body: getTesseraNanoQueryKeyBody(
            tensorOffset(`${projectionName}.bias`),
            tensorOffset(`${layerName}.queryNorm`),
            tensorOffset(`${layerName}.keyNorm`)
          )
        });
      } else {
        bias(projectionName, expanded, rows, 3 * width);
      }
      kernel(`${layerName}-attention`, {
        invocationCount: rows * headCount * ATTENTION_WORKGROUP_SIZE,
        workgroupSize: ATTENTION_WORKGROUP_SIZE,
        guardIndex: false,
        bindings: [
          rasterBinding('counts', counts),
          rasterBinding('projections', expanded),
          rasterBinding('attention', attention, true)
        ],
        declarations: softmax,
        body: getTesseraNanoAttentionBody()
      });
      project(`${layerName}.attentionOutput`, attention, next, rows);
      norm(`${layerName}.attentionOutput`, `${layerName}.attentionNorm`, next, rows, width, hidden);
      project(`${layerName}.expand`, next, expanded, rows);
      bias(`${layerName}.expand`, expanded, rows, feedForwardWidth, true);
      project(`${layerName}.contract`, expanded, hidden, rows);
      norm(`${layerName}.contract`, `${layerName}.feedForwardNorm`, hidden, rows, width, next);
    }
    project(`${name}.pool`, hidden, poolLogits, rows);
    kernel(`${name}-pool`, {
      invocationCount: pixelCount * ATTENTION_WORKGROUP_SIZE,
      workgroupSize: ATTENTION_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        weightBinding,
        rasterBinding('counts', counts),
        rasterBinding('values', hidden),
        rasterBinding('poolLogits', poolLogits),
        rasterBinding('fused', fused, true)
      ],
      declarations: softmax,
      body: getTesseraNanoPoolBody(fusedOffset, tensorOffset(`${name}.pool.bias`))
    });
  }
  project('fusion.expand', fused, fusionHidden, pixelCount);
  norm('fusion.expand', 'fusion.norm', fusionHidden, pixelCount, fusionHiddenWidth);
  project('fusion.project', fusionHidden, projected, pixelCount);
  kernel('publish', {
    invocationCount: pixelCount,
    bindings: [
      weightBinding,
      rasterBinding('values', projected),
      rasterBinding('opticalCounts', opticalCounts),
      rasterBinding('radarCounts', radarCounts),
      rasterBinding('invalidObservations', invalidObservations),
      rasterBinding('vectors', output.vectors, true),
      rasterBinding('validity', output.validity, true),
      rasterBinding('invalid', invalid, true)
    ],
    ...getTesseraNanoPublishKernel(tensorOffset('fusion.project.bias'))
  });
  if (output.quantized) {
    kernel('quantize', {
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('vectors', output.vectors),
        rasterBinding('validity', output.validity),
        rasterBinding('words', output.quantized.words, true),
        rasterBinding('scales', output.quantized.scales, true)
      ],
      ...getTesseraNanoQuantizeKernel()
    });
  }
  nodes.push(
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalid,
      output: output.status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  return nodes;
}

function preflightTesseraNanoDevice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTesseraNanoEncoderProps,
  scratchLengths: Readonly<Record<string, number>>
) {
  const {device} = graph;
  const {limits} = device;
  validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU compute');
  // The published matmul requires a 16×16 tile and 2 KiB of workgroup memory.
  // The published invalid-count reduction uses a 256-wide workgroup.
  validateMaximumCount(
    id,
    'workgroup invocations',
    256,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  validateMaximumCount(
    id,
    'workgroup size X',
    256,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'workgroup size Y',
    16,
    limits.maxComputeWorkgroupSizeY,
    'maxComputeWorkgroupSizeY'
  );
  validateMaximumCount(
    id,
    'workgroup memory bytes',
    2048,
    limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  validateMaximumCount(
    id,
    'publication storage bindings',
    8,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const {inputs, outputs} = getTesseraNanoViewMaps(props);
  const views = {...inputs, ...outputs};
  validateGraphChunkBindingRanges(graph, id, views);
  for (const [name, view] of Object.entries(views)) {
    if (view)
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        limits.maxBufferSize,
        'maxBufferSize'
      );
  }
  for (const [name, length] of Object.entries(scratchLengths)) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      `${name} scratch`,
      length * 4,
      'reduce pixelCount or observationCount'
    );
    validateMaximumCount(
      id,
      `${name} scratch byteLength`,
      length * 4,
      limits.maxBufferSize,
      'maxBufferSize'
    );
  }
}
