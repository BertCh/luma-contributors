// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUMatMul, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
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

/** Scratch views required by the Tessera graph. An empty pixel batch needs no workspace. */
export function getTesseraNanoWorkspace(
  props: Pick<
    GPUTesseraNanoEncoderProps,
    'pixelCount' | 'sentinel2' | 'sentinel1Ascending' | 'sentinel1Descending'
  >
) {
  const {pixelCount, sentinel2, sentinel1Ascending, sentinel1Descending} = props;
  const opticalCount = sentinel2?.observationCount ?? 0;
  const ascendingCount = sentinel1Ascending?.observationCount ?? 0;
  const descendingCount = sentinel1Descending?.observationCount ?? 0;
  const opticalCapacity = getTesseraNanoSequenceCapacity(opticalCount);
  const radarCapacity = getTesseraNanoSequenceCapacity(ascendingCount + descendingCount);
  const maximumRows = pixelCount * Math.max(opticalCapacity, radarCapacity);
  const scratch = {
    opticalCounts: {name: 'optical-counts', format: 'uint32', length: pixelCount},
    radarCounts: {name: 'radar-counts', format: 'uint32', length: pixelCount},
    invalidObservations: {name: 'invalid-observations', format: 'uint32', length: pixelCount * 2},
    invalid: {name: 'invalid', format: 'uint32', length: pixelCount},
    bands: {
      name: 'bands',
      format: 'float32',
      length: pixelCount * Math.max(10 * opticalCapacity, 2 * radarCapacity)
    },
    days: {name: 'days', format: 'float32', length: maximumRows},
    hidden: {name: 'hidden', format: 'float32', length: maximumRows * width},
    next: {name: 'next', format: 'float32', length: maximumRows * width},
    expanded: {
      name: 'expanded',
      format: 'float32',
      length: maximumRows * Math.max(3 * width, feedForwardWidth)
    },
    attention: {name: 'attention-values', format: 'float32', length: maximumRows * width},
    poolLogits: {name: 'pool-logits', format: 'float32', length: maximumRows},
    fused: {name: 'fused', format: 'float32', length: pixelCount * fusionInputWidth},
    fusionHidden: {
      name: 'fusion-hidden',
      format: 'float32',
      length: pixelCount * fusionHiddenWidth
    },
    projected: {
      name: 'projected',
      format: 'float32',
      length: pixelCount * TESSERA_NANO_EMBEDDING_DIMENSIONS
    }
  } as const;
  return {opticalCount, ascendingCount, descendingCount, opticalCapacity, radarCapacity, scratch};
}

export function buildTesseraNanoNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTesseraNanoEncoderProps,
  allocateScratch?: <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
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

  const {opticalCount, ascendingCount, descendingCount, opticalCapacity, radarCapacity, scratch} =
    getTesseraNanoWorkspace(props);
  preflightTesseraNanoDevice(graph, id, props, Object.values(scratch));

  const allocate = <Format extends 'float32' | 'uint32'>({
    name,
    format,
    length
  }: {
    name: string;
    format: Format;
    length: number;
  }): GraphDataView<Format> => {
    if (!allocateScratch) return createTransientView(graph, `${id}-${name}`, format, length);
    const view = allocateScratch(name, format, length);
    const path = `scratch.${name}`;
    validateSinglePackedView(view, [format], `${id} ${path}`, id);
    validateViewLength(id, path, view, length);
    validateGraphViewsBelongToGraph(id, graph, [view]);
    return view;
  };
  const opticalCounts = allocate(scratch.opticalCounts);
  const radarCounts = allocate(scratch.radarCounts);
  const invalidObservations = allocate(scratch.invalidObservations);
  const invalid = allocate(scratch.invalid);
  const bands = allocate(scratch.bands);
  const days = allocate(scratch.days);
  const hidden = allocate(scratch.hidden);
  const next = allocate(scratch.next);
  const expanded = allocate(scratch.expanded);
  const attention = allocate(scratch.attention);
  const poolLogits = allocate(scratch.poolLogits);
  const fused = allocate(scratch.fused);
  const fusionHidden = allocate(scratch.fusionHidden);
  const projected = allocate(scratch.projected);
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
  scratch: readonly {name: string; length: number}[]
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
  for (const {name, length} of scratch) {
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
