// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMatMul, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPUNeuralConvolution,
  GPUNeuralDepthwiseConvolution,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm,
  type GPUNeuralActivationKind
} from '../../analysis-core/neural-kernels/index';
import {
  RAFT_CORRELATION_POOL_BODY,
  RAFT_CORRELATION_POOL_DECLARATIONS,
  RAFT_FRAME_ROUNDING_ZERO_INDEX,
  RAFT_INSTANCE_MOMENTS,
  RAFT_ROUNDING_WGSL
} from '../optical-flow/optical-flow-kernels';
import type {VideoPointTrackingPlan} from './gpu-video-point-tracking';
import {
  BOOTS_TAPIR_GELU_WGSL,
  BOOTS_TAPIR_WORKGROUP_SIZE,
  featureSamplingWGSL,
  heatmapPeakWGSL,
  initializeTrajectoriesWGSL,
  localCorrelationWGSL,
  prepareQueriesWGSL,
  PREPARE_VIDEO_WGSL,
  PUBLISH_TRACKING_DECLARATIONS,
  PUBLISH_TRACKING_WGSL,
  queryFeaturesWGSL
} from './video-point-tracking-kernels';
import {
  BOOTS_TAPIR_COST_HEAD,
  BOOTS_TAPIR_EXTRA_BLOCK_COUNT,
  BOOTS_TAPIR_HIGH_CHANNELS,
  BOOTS_TAPIR_ITERATIONS_PER_GRID,
  BOOTS_TAPIR_LOW_CHANNELS,
  BOOTS_TAPIR_MIXER,
  BOOTS_TAPIR_MIXER_BLOCK_COUNT,
  BOOTS_TAPIR_MIXER_INPUT_WIDTH,
  BOOTS_TAPIR_MIXER_WIDTH,
  BOOTS_TAPIR_RESNET_CHANNELS,
  BOOTS_TAPIR_RESNET_STRIDES,
  BOOTS_TAPIR_STATE_WIDTH,
  BOOTS_TAPIR_STEM,
  BOOTS_TAPIR_TORCH_TEMPERATURE,
  getBootsTapirExtraBlock,
  getBootsTapirMixerBlock,
  getBootsTapirResNetBlock,
  type BootsTapirGrid
} from './video-point-tracking-parameters';

type FloatView = GraphDataView<'float32'>;
type FeatureMap = BootsTapirGrid & {channels: number; batch: number; values: FloatView};
type Pyramid = {high: FeatureMap; low: FeatureMap};
const binding = getWGSLKernelBinding;
const LANES = BOOTS_TAPIR_WORKGROUP_SIZE;

function addPackedPlaneSums<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodes: GPUCommandNode<Parameters>[],
  input: FloatView,
  output: FloatView,
  planeSize: number
): void {
  const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', output.length + 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-offsets`,
      operation: id,
      bindings: [binding('offsets', offsets, 'read_write')],
      invocationCount: offsets.length,
      body: `offsets[offsetsOffset + index] = index * ${planeSize}u;`
    }),
    ...new GPUSegmentedReduction({
      id,
      input,
      output,
      segmentOffsets: offsets,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
}

/** @internal Builds the initialization heatmap path independently of the learned cost heads. */
export function createVideoPointTrackingHeatmapNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    width: number;
    height: number;
    frameCount: number;
    videoWidth: number;
    videoHeight: number;
    scores: FloatView;
    logits: FloatView;
    preparedQueries: FloatView;
    destination: FloatView;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    width,
    height,
    frameCount,
    videoWidth,
    videoHeight,
    scores,
    logits,
    preparedQueries,
    destination
  } = props;
  const rowCount = destination.length / 4;
  const spatialCount = width * height;
  const tileCount = Math.ceil(spatialCount / LANES);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  function kernel(
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: id,
        workgroupSize: LANES
      })
    );
  }
  function reducePeaks(name: string, source: FloatView, peaks: GraphDataView<'uint32'>): void {
    const partials = createTransientView(
      graph,
      `${id}-${name}-tiles`,
      'uint32',
      rowCount * tileCount
    );
    const scoresBinding = binding('scoresIn', source);
    kernel(`${name}-tiles`, {
      bindings: [scoresBinding, binding('destination', partials, 'read_write')],
      invocationCount: rowCount * tileCount * LANES,
      guardIndex: false,
      ...heatmapPeakWGSL(spatialCount, false)
    });
    kernel(name, {
      bindings: [
        scoresBinding,
        binding('partials', partials),
        binding('destination', peaks, 'read_write')
      ],
      invocationCount: rowCount * LANES,
      guardIndex: false,
      ...heatmapPeakWGSL(spatialCount, true)
    });
  }

  // Separate stores preserve the float32 rounding of the temperature multiplication
  // and final probabilities before either value is used to select a peak.
  const scaled = floats('scaled', scores.length);
  kernel('scale', {
    bindings: [binding('scoresIn', scores), binding('scaled', scaled, 'read_write')],
    invocationCount: scores.length,
    body: `scaled[scaledOffset + index] = scoresIn[scoresInOffset + index] * ${BOOTS_TAPIR_TORCH_TEMPERATURE}.0;`
  });
  const maximumIndices = createTransientView(graph, `${id}-maxima`, 'uint32', rowCount);
  reducePeaks('find-maxima', scaled, maximumIndices);
  const exponentials = floats('exponentials', scores.length);
  kernel('exponentials', {
    bindings: [
      binding('scaled', scaled),
      binding('maxima', maximumIndices),
      binding('exponentials', exponentials, 'read_write')
    ],
    invocationCount: scores.length,
    declarations: PUBLISH_TRACKING_DECLARATIONS,
    body: `
let row = index / ${spatialCount}u;
let winningIndex = maxima[maximaOffset + row];
let maximumScore = scaled[scaledOffset + row * ${spatialCount}u + winningIndex];
var value = getQuietNaN();
if (isFiniteValue(maximumScore)) { value = exp(scaled[scaledOffset + index] - maximumScore); }
exponentials[exponentialsOffset + index] = value;
`
  });
  const normalizers = floats('normalizers', rowCount);
  addPackedPlaneSums(graph, `${id}-softmax-sums`, nodes, exponentials, normalizers, spatialCount);
  const probabilities = floats('probabilities', scores.length);
  kernel('probabilities', {
    bindings: [
      binding('exponentials', exponentials),
      binding('normalizers', normalizers),
      binding('probabilities', probabilities, 'read_write')
    ],
    invocationCount: scores.length,
    body: `
let row = index / ${spatialCount}u;
probabilities[probabilitiesOffset + index] = exponentials[exponentialsOffset + index] /
  normalizers[normalizersOffset + row];
`
  });
  const peaks = createTransientView(graph, `${id}-peaks`, 'uint32', rowCount);
  reducePeaks('find-peaks', probabilities, peaks);
  kernel('initialize-trajectories', {
    bindings: [
      binding('probabilities', probabilities),
      binding('preparedQueries', preparedQueries),
      binding('peaks', peaks),
      binding('logits', logits),
      binding('destination', destination, 'read_write')
    ],
    invocationCount: rowCount,
    declarations: PUBLISH_TRACKING_DECLARATIONS,
    body: initializeTrajectoriesWGSL(width, height, frameCount, videoWidth, videoHeight)
  });
  return nodes;
}

function preflight(plan: VideoPointTrackingPlan): void {
  const {
    device,
    id,
    frameCount,
    rowCount,
    pixelCount,
    initialGrid,
    refinementGrids,
    iterationCount
  } = plan;
  const {limits} = device;
  function checkScratch(name: string, words: number): void {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      4 * words,
      'reduce the clip, model grid or query count'
    );
    validateMaximumCount(
      id,
      `${name} buffer bytes`,
      4 * words,
      limits.maxBufferSize,
      'maxBufferSize'
    );
  }
  // Published segmented reduction uses a 256-lane workgroup.
  validateMaximumCount(
    id,
    'workgroup width',
    256,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'matrix tile height',
    16,
    limits.maxComputeWorkgroupSizeY,
    'maxComputeWorkgroupSizeY'
  );
  validateMaximumCount(
    id,
    'workgroup invocations',
    256,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  validateMaximumCount(
    id,
    'storage buffers per shader',
    8,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  checkScratch('normalized video scratch', pixelCount * 3);
  for (const {width, height} of [
    initialGrid,
    ...refinementGrids.slice(0, Math.ceil(iterationCount / BOOTS_TAPIR_ITERATIONS_PER_GRID))
  ]) {
    checkScratch(
      'backbone activation scratch',
      frameCount *
        Math.max(
          (width + 6) * (height + 6) * 3,
          (width / 2) * (height / 2) * 64,
          (width / 2 + 2) * (height / 2 + 2) * 64,
          (width / 4 + 2) * (height / 4 + 2) * 128,
          (width / 8) * (height / 8) * 1024
        )
    );
  }
  checkScratch(
    'initial cost head scratch',
    rowCount * 16 * (initialGrid.width / 8 + 2) * (initialGrid.height / 8 + 2)
  );
  if (iterationCount > 0) checkScratch('mixer activation scratch', rowCount * 2048);
}

export function createVideoPointTrackingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: VideoPointTrackingPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    device,
    grid,
    frameCount,
    queryCount,
    rowCount,
    pixelCount,
    video,
    mask,
    queries,
    weights,
    output,
    initialGrid,
    refinementGrids,
    iterationCount,
    requiredIterations
  } = plan;
  validateRequirement(id, graph.device === device, 'graph.device must match device');
  validateGraphViewsBelongToGraph(id, graph, plan.views);
  preflight(plan);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const add = (producer: GPUCommandNodeProducer<Parameters>) =>
    nodes.push(...producer.getCommandNodes(graph));
  function kernel(
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: id,
        workgroupSize: props.workgroupSize ?? LANES
      })
    );
  }
  function fill(
    name: string,
    view: GraphDataView<'float32' | 'uint32'>,
    type: 'f32' | 'u32',
    value: string
  ): void {
    nodes.push(createFillNode(graph, {id: `${id}-${name}`, operation: id, view, type, value}));
  }
  function feature(
    name: string,
    width: number,
    height: number,
    channels: number,
    batch: number
  ): FeatureMap {
    return {
      width,
      height,
      channels,
      batch,
      values: floats(name, width * height * channels * batch)
    };
  }
  const neuralComplete = words('neural-complete', 1);
  const neuralOutput = (values: FloatView) => ({values, status: {complete: neuralComplete}});
  const frameState = words('frame-state', RAFT_FRAME_ROUNDING_ZERO_INDEX + 1);
  const readFrame = binding('frameState', frameState);
  function addNeural(producer: GPUCommandNodeProducer<Parameters> & {id: string}): void {
    add(producer);
    // Capture stage evidence before the next neural producer resets its shared word.
    kernel(`${producer.id.slice(id.length + 1)}-record-stage-failure`, {
      bindings: [
        binding('stageComplete', neuralComplete),
        binding('frameState', frameState, 'atomic')
      ],
      invocationCount: 1,
      body: 'if (stageComplete[stageCompleteOffset] == 0u) { atomicOr(&frameState[frameStateOffset], 2u); }'
    });
  }
  function activateGelu(name: string, input: FloatView): FloatView {
    const result = floats(name, input.length);
    kernel(name, {
      bindings: [binding('source', input), binding('destination', result, 'read_write')],
      invocationCount: input.length,
      declarations: BOOTS_TAPIR_GELU_WGSL,
      body: 'destination[destinationOffset + index] = activateBootsTapirGelu(source[sourceOffset + index]);'
    });
    return result;
  }
  const epsilon = floats('layer-norm-epsilon', 1);
  fill('reset-frame', frameState, 'u32', '0u');
  fill('set-epsilon', epsilon, 'f32', '0.00001');
  const preparedVideo = floats('prepared-video', pixelCount * 3);
  const videoBindings = [
    binding('video', video),
    binding('destination', preparedVideo, 'read_write'),
    binding('frameState', frameState, 'atomic')
  ];
  if (mask) videoBindings.push(binding('mask', mask));
  kernel('prepare-video', {
    bindings: videoBindings,
    invocationCount: pixelCount,
    declarations: IS_FINITE_VALUE_WGSL,
    body: PREPARE_VIDEO_WGSL(Boolean(mask))
  });
  const preparedQueries = floats('prepared-queries', queryCount * 4);
  const queryBinding = binding('preparedQueries', preparedQueries);
  kernel('prepare-queries', {
    bindings: [binding('queries', queries), binding('destination', preparedQueries, 'read_write')],
    invocationCount: queryCount,
    declarations: IS_FINITE_VALUE_WGSL,
    body: prepareQueriesWGSL(grid.width, grid.height, frameCount)
  });

  function convolution(
    name: string,
    layer: string,
    input: FeatureMap,
    channels: number,
    size: number,
    stride = 1,
    padding = 0,
    activation: GPUNeuralActivationKind = 'identity',
    residual?: FloatView
  ): FeatureMap {
    const width = 1 + Math.floor((input.width + 2 * padding - size) / stride);
    const height = 1 + Math.floor((input.height + 2 * padding - size) / stride);
    const result = feature(name, width, height, channels, input.batch);
    addNeural(
      new GPUNeuralConvolution({
        id: `${id}-${name}`,
        device,
        shape: {
          batchSize: input.batch,
          inputChannels: input.channels,
          outputChannels: channels,
          inputHeight: input.height,
          inputWidth: input.width,
          kernelHeight: size,
          kernelWidth: size,
          strideY: stride,
          strideX: stride,
          paddingY: padding,
          paddingX: padding
        },
        input: input.values,
        weights: {format: 'float32', values: weights[`${layer}.weight`]},
        bias: weights[`${layer}.bias`],
        activation,
        residual,
        output: neuralOutput(result.values)
      })
    );
    return result;
  }

  function padBottomRight(name: string, input: FeatureMap): FeatureMap {
    const {width, height, channels, batch, values} = input;
    const result = feature(name, width + 2, height + 2, channels, batch);
    kernel(name, {
      bindings: [binding('source', values), binding('destination', result.values, 'read_write')],
      invocationCount: result.values.length,
      body: `
let x = index % ${result.width}u;
let y = index / ${result.width}u % ${result.height}u;
let plane = index / ${result.width * result.height}u;
var value = 0.0;
if (x < ${width}u && y < ${height}u) {
  value = source[sourceOffset + (plane * ${height}u + y) * ${width}u + x];
}
destination[destinationOffset + index] = value;
`
    });
    return result;
  }

  function normalizeInstance(name: string, layer: string, input: FeatureMap): FeatureMap {
    const {width, height, channels, batch, values} = input;
    const pixels = width * height;
    const planes = batch * channels;
    const tiles = Math.ceil(pixels / LANES);
    const partials = floats(`${name}-partials`, planes * tiles * 3);
    const moments = floats(`${name}-moments`, planes * 2);
    const result = feature(name, width, height, channels, batch);
    const declarations = `const PIXELS = ${pixels}u; ${RAFT_INSTANCE_MOMENTS}`;
    kernel(`${name}-partials`, {
      bindings: [binding('source', values), binding('destination', partials, 'read_write')],
      invocationCount: planes * tiles * LANES,
      guardIndex: false,
      declarations,
      body: `
if (workgroupIndex >= INVOCATION_COUNT / ${LANES}u) { return; }
let plane = workgroupIndex / ${tiles}u;
let pixel = workgroupIndex % ${tiles}u * ${LANES}u + localInvocationIndex;
let first = sourceOffset + plane * PIXELS;
var summary = vec3<f32>(0.0);
if (pixel < PIXELS) {
  summary = vec3<f32>(source[first + pixel] - source[first], 0.0, 1.0);
}
reduceMoments(summary, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let start = destinationOffset + workgroupIndex * 3u;
  destination[start] = sharedMoments[0].x;
  destination[start + 1u] = sharedMoments[0].y;
  destination[start + 2u] = sharedMoments[0].z;
}
`
    });
    kernel(`${name}-moments`, {
      bindings: [binding('source', partials), binding('destination', moments, 'read_write')],
      invocationCount: planes * LANES,
      guardIndex: false,
      declarations,
      body: `
if (workgroupIndex >= INVOCATION_COUNT / ${LANES}u) { return; }
var summary = vec3<f32>(0.0);
// Each lane consumes at most 16 tile summaries at the largest admitted resolution.
for (var tile = localInvocationIndex; tile < ${tiles}u; tile += ${LANES}u) {
  let start = sourceOffset + (workgroupIndex * ${tiles}u + tile) * 3u;
  summary = mergeMoments(summary, vec3<f32>(source[start], source[start + 1u], source[start + 2u]));
}
reduceMoments(summary, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let start = destinationOffset + workgroupIndex * 2u;
  destination[start] = sharedMoments[0].x;
  destination[start + 1u] = inverseSqrt(sharedMoments[0].y + 0.00001);
}
`
    });
    kernel(name, {
      bindings: [
        binding('source', values),
        binding('moments', moments),
        binding('scale', weights[`${layer}.weight`]),
        binding('shift', weights[`${layer}.bias`]),
        readFrame,
        binding('destination', result.values, 'read_write')
      ],
      invocationCount: values.length,
      declarations: RAFT_ROUNDING_WGSL,
      body: `
let plane = index / ${pixels}u;
let channel = plane % ${channels}u;
let start = momentsOffset + plane * 2u;
let relative = getRaftRoundedValue(source[sourceOffset + index] -
  source[sourceOffset + plane * ${pixels}u], frameState[frameStateOffset + ${RAFT_FRAME_ROUNDING_ZERO_INDEX}u]);
let centered = relative - moments[start];
let normalized = centered * moments[start + 1u];
destination[destinationOffset + index] = max(0.0, normalized * scale[scaleOffset + channel] + shift[shiftOffset + channel]);
`
    });
    return result;
  }

  function layerNorm(
    name: string,
    layer: string,
    input: FloatView,
    rows: number,
    width: number
  ): FloatView {
    const result = floats(name, rows * width);
    addNeural(
      new GPUNeuralResidualLayerNorm({
        id: `${id}-${name}`,
        device,
        rowCount: rows,
        width,
        input,
        parameters: epsilon,
        scale: weights[`${layer}.weight`],
        shift: weights[`${layer}.bias`],
        output: neuralOutput(result)
      })
    );
    return result;
  }

  function toChannelsLast(name: string, input: FeatureMap): FloatView {
    const {width, height, channels, values} = input;
    const pixels = width * height;
    const result = floats(name, values.length);
    kernel(name, {
      bindings: [binding('source', values), binding('destination', result, 'read_write')],
      invocationCount: result.length,
      body: `
let row = index / ${channels}u;
let plane = (row / ${pixels}u) * ${channels}u + index % ${channels}u;
destination[destinationOffset + index] = source[sourceOffset + plane * ${pixels}u + row % ${pixels}u];
`
    });
    return result;
  }

  function toChannelsFirst(
    name: string,
    values: FloatView,
    width: number,
    height: number,
    channels: number,
    batch: number
  ): FeatureMap {
    const pixels = width * height;
    const result = feature(name, width, height, channels, batch);
    kernel(name, {
      bindings: [binding('source', values), binding('destination', result.values, 'read_write')],
      invocationCount: values.length,
      body: `
let plane = index / ${pixels}u;
let row = (plane / ${channels}u) * ${pixels}u + index % ${pixels}u;
destination[destinationOffset + index] = source[sourceOffset + row * ${channels}u + plane % ${channels}u];
`
    });
    return result;
  }

  function unitFeatures(name: string, input: FeatureMap): FeatureMap {
    const {width, height, channels, batch, values} = input;
    const pixels = width * height;
    const sizes = floats(`${name}-sizes`, pixels * batch);
    const result = feature(name, width, height, channels, batch);
    kernel(`${name}-sizes`, {
      bindings: [binding('source', values), binding('destination', sizes, 'read_write')],
      invocationCount: sizes.length,
      body: `
let base = sourceOffset + index / ${pixels}u * ${pixels * channels}u + index % ${pixels}u;
var squaredNorm = 0.0;
// Fixed checkpoint channel width.
for (var channel = 0u; channel < ${channels}u; channel++) {
  let value = source[base + channel * ${pixels}u];
  squaredNorm = fma(value, value, squaredNorm);
}
destination[destinationOffset + index] = inverseSqrt(max(squaredNorm, 0.000000000001));
`
    });
    kernel(name, {
      bindings: [
        binding('source', values),
        binding('sizes', sizes),
        binding('destination', result.values, 'read_write')
      ],
      invocationCount: result.values.length,
      body: `
let row = index / ${pixels * channels}u * ${pixels}u + index % ${pixels}u;
destination[destinationOffset + index] = source[sourceOffset + index] * sizes[sizesOffset + row];
`
    });
    return result;
  }

  function encode(name: string, resolution: BootsTapirGrid): Pyramid {
    const {width, height} = resolution;
    // Stem pad is left/top 2 and right/bottom 4, as in the checkpoint's JAX SAME origin.
    const padded = feature(`${name}-resize`, width + 6, height + 6, 3, frameCount);
    kernel(`${name}-resize`, {
      bindings: [
        binding('source', preparedVideo),
        binding('destination', padded.values, 'read_write')
      ],
      invocationCount: padded.values.length,
      declarations: `
fn readColor(frame: u32, channel: u32, point: vec2<i32>) -> f32 {
  let pixel = clamp(point, vec2<i32>(0), vec2<i32>(${grid.width - 1}, ${grid.height - 1}));
  let row = (frame * ${grid.height}u + u32(pixel.y)) * ${grid.width}u + u32(pixel.x);
  return source[sourceOffset + row * 3u + channel];
}
`,
      body: `
let x = i32(index % ${padded.width}u) - 2;
let y = i32(index / ${padded.width}u % ${padded.height}u) - 2;
let plane = index / ${padded.width * padded.height}u;
var value = 0.0;
if (x >= 0 && x < ${width} && y >= 0 && y < ${height}) {
  let frame = plane / 3u;
  let channel = plane % 3u;
  let point = (vec2<f32>(f32(x), f32(y)) + 0.5) *
    vec2<f32>(${grid.width}.0 / ${width}.0, ${grid.height}.0 / ${height}.0) - 0.5;
  let corner = vec2<i32>(floor(point));
  let fraction = fract(point);
  let upper = mix(readColor(frame, channel, corner), readColor(frame, channel, corner + vec2<i32>(1, 0)), fraction.x);
  let lower = mix(readColor(frame, channel, corner + vec2<i32>(0, 1)),
    readColor(frame, channel, corner + vec2<i32>(1, 1)), fraction.x);
  value = mix(upper, lower, fraction.y);
}
destination[destinationOffset + index] = value;
`
    });
    let state = convolution(`${name}-stem`, BOOTS_TAPIR_STEM, padded, 64, 7, 2);
    let high = state;
    for (const [group, channels] of BOOTS_TAPIR_RESNET_CHANNELS.entries()) {
      for (const block of [0, 1]) {
        const layer = getBootsTapirResNetBlock(group, block);
        const prefix = `${name}-group-${group}-block-${block}`;
        const stride = block === 0 ? BOOTS_TAPIR_RESNET_STRIDES[group] : 1;
        const norm = normalizeInstance(`${prefix}-norm-0`, `${layer}.bn_0`, state);
        const shortcut =
          block === 0
            ? convolution(`${prefix}-projection`, `${layer}.proj_conv`, norm, channels, 1, stride)
            : state;
        const paddedNorm = stride === 2 ? padBottomRight(`${prefix}-pad`, norm) : norm;
        const first = convolution(
          `${prefix}-first`,
          `${layer}.conv_0`,
          paddedNorm,
          channels,
          3,
          stride,
          stride === 1 ? 1 : 0
        );
        const normalized = normalizeInstance(`${prefix}-norm-1`, `${layer}.bn_1`, first);
        state = convolution(
          `${prefix}-second`,
          `${layer}.conv_1`,
          normalized,
          channels,
          3,
          1,
          1,
          'identity',
          shortcut.values
        );
      }
      if (group === 1) high = state;
    }
    for (let block = 0; block < BOOTS_TAPIR_EXTRA_BLOCK_COUNT; block++) {
      const layer = getBootsTapirExtraBlock(block);
      const prefix = `${name}-extra-${block}`;
      const stacked = toChannelsLast(`${prefix}-channels-last`, state);
      const norm = layerNorm(
        `${prefix}-norm`,
        `${layer}.layer_norm`,
        stacked,
        state.width * state.height * frameCount,
        BOOTS_TAPIR_LOW_CHANNELS
      );
      const normalized = toChannelsFirst(
        `${prefix}-channels-first`,
        norm,
        state.width,
        state.height,
        BOOTS_TAPIR_LOW_CHANNELS,
        frameCount
      );
      const expanded = convolution(`${prefix}-expand`, `${layer}.conv`, normalized, 1024, 3, 1, 1);
      state = convolution(
        `${prefix}-project`,
        `${layer}.conv_1`,
        {...expanded, values: activateGelu(`${prefix}-gelu`, expanded.values)},
        BOOTS_TAPIR_LOW_CHANNELS,
        3,
        1,
        1,
        'identity',
        normalized.values
      );
    }
    return {high: unitFeatures(`${name}-high`, high), low: unitFeatures(`${name}-low`, state)};
  }

  function queryDescriptors(name: string, input: FeatureMap): FloatView {
    const {width, height, channels, values} = input;
    const result = floats(name, queryCount * channels);
    kernel(name, {
      bindings: [
        binding('source', values),
        queryBinding,
        binding('destination', result, 'read_write')
      ],
      invocationCount: result.length,
      declarations: IS_FINITE_VALUE_WGSL + featureSamplingWGSL(width, height, channels),
      body: queryFeaturesWGSL(width, height, channels, grid.width, grid.height)
    });
    return result;
  }

  function linear(
    name: string,
    layer: string,
    source: FloatView,
    innerWidth: number,
    columnCount: number,
    activation: GPUNeuralActivationKind = 'identity',
    residual?: FloatView
  ): FloatView {
    const result = floats(name, rowCount * columnCount);
    addNeural(
      new GPUNeuralMatMul({
        id: `${id}-${name}`,
        device,
        rowCount,
        innerWidth,
        columnCount,
        left: source,
        right: {format: 'float32', values: weights[`${layer}.weight`]},
        transposeRight: true,
        bias: weights[`${layer}.bias`],
        activation,
        residual,
        output: neuralOutput(result)
      })
    );
    return result;
  }

  function initialize(low: FeatureMap, descriptors: FloatView): FloatView {
    const {width, height, channels, values} = low;
    const pixels = width * height;
    const transposed = floats('cost-keys', values.length);
    kernel('cost-keys', {
      bindings: [binding('source', values), binding('destination', transposed, 'read_write')],
      invocationCount: transposed.length,
      body: `
let channel = index / ${frameCount * pixels}u;
let frame = index / ${pixels}u % ${frameCount}u;
destination[destinationOffset + index] = source[sourceOffset + (frame * ${channels}u + channel) * ${pixels}u + index % ${pixels}u];
`
    });
    const cost = feature('initial-cost', width, height, 1, rowCount);
    add(
      new GPUMatMul({
        id: `${id}-cost-matmul`,
        left: descriptors,
        right: transposed,
        output: cost.values,
        m: queryCount,
        k: channels,
        n: frameCount * pixels
      })
    );
    const hidden = convolution(
      'cost-hidden',
      `${BOOTS_TAPIR_COST_HEAD}.hid1`,
      cost,
      16,
      3,
      1,
      1,
      'relu'
    );
    const scores = convolution(
      'cost-position',
      `${BOOTS_TAPIR_COST_HEAD}.hid2`,
      hidden,
      1,
      3,
      1,
      1
    );
    const padded = padBottomRight('cost-occ-pad', hidden);
    const occlusion = convolution(
      'cost-occ-conv',
      `${BOOTS_TAPIR_COST_HEAD}.hid3`,
      padded,
      32,
      3,
      2,
      0,
      'relu'
    );
    const pooled = floats('cost-occ-pool', rowCount * 32);
    const sums = floats('cost-occ-sums', pooled.length);
    const spatialCount = occlusion.width * occlusion.height;
    addPackedPlaneSums(graph, `${id}-cost-occ-sums`, nodes, occlusion.values, sums, spatialCount);
    kernel('cost-occ-pool', {
      bindings: [binding('sums', sums), binding('destination', pooled, 'read_write')],
      invocationCount: pooled.length,
      body: `destination[destinationOffset + index] = sums[sumsOffset + index] / ${spatialCount}.0;`
    });
    const hiddenLogits = linear(
      'cost-occ-linear',
      `${BOOTS_TAPIR_COST_HEAD}.hid4`,
      pooled,
      32,
      16,
      'relu'
    );
    const logits = linear('cost-logits', `${BOOTS_TAPIR_COST_HEAD}.occ_out`, hiddenLogits, 16, 2);
    const result = floats('initial-trajectories', rowCount * 4);
    nodes.push(
      ...createVideoPointTrackingHeatmapNodes(graph, `${id}-heatmap`, {
        width,
        height,
        frameCount,
        videoWidth: grid.width,
        videoHeight: grid.height,
        scores: scores.values,
        logits,
        preparedQueries,
        destination: result
      })
    );
    return result;
  }

  function poolLow(name: string, source: FeatureMap): FeatureMap {
    const {width, height, channels, batch, values} = source;
    const result = feature(name, width / 2, height / 2, channels, batch);
    kernel(name, {
      bindings: [
        binding('sourceVolume', values),
        binding('destination', result.values, 'read_write'),
        readFrame
      ],
      invocationCount: result.values.length,
      declarations: RAFT_CORRELATION_POOL_DECLARATIONS,
      constants: {
        LEVEL_WIDTH: result.width,
        LEVEL_HEIGHT: result.height,
        SOURCE_WIDTH: width,
        SOURCE_HEIGHT: height
      },
      // Each NCHW channel plane stands in for one independent RAFT correlation grid.
      body: RAFT_CORRELATION_POOL_BODY
    });
    return result;
  }

  function temporalConvolution(
    name: string,
    layer: string,
    input: FeatureMap,
    channels: number
  ): FeatureMap {
    const result = feature(name, frameCount, 1, channels, queryCount);
    addNeural(
      new GPUNeuralDepthwiseConvolution({
        id: `${id}-${name}`,
        device,
        shape: {
          batchSize: queryCount,
          inputChannels: input.channels,
          outputChannels: channels,
          inputHeight: 1,
          inputWidth: frameCount,
          kernelHeight: 1,
          kernelWidth: 3,
          paddingX: 1
        },
        input: input.values,
        weights: {format: 'float32', values: weights[`${layer}.weight`]},
        bias: weights[`${layer}.bias`],
        output: neuralOutput(result.values)
      })
    );
    return result;
  }

  function mixTime(name: string, input: FloatView): FloatView {
    const width = BOOTS_TAPIR_MIXER_WIDTH;
    let state = linear(
      `${name}-input-projection`,
      `${BOOTS_TAPIR_MIXER}.linear`,
      input,
      BOOTS_TAPIR_MIXER_INPUT_WIDTH,
      width
    );
    for (let block = 0; block < BOOTS_TAPIR_MIXER_BLOCK_COUNT; block++) {
      const layer = getBootsTapirMixerBlock(block);
      const prefix = `${name}-block-${block}`;
      const normalized = layerNorm(`${prefix}-norm`, `${layer}.layer_norm`, state, rowCount, width);
      // Query is the batch dimension, so zero padding at the ends never sees another query.
      const temporalInput = toChannelsFirst(
        `${prefix}-pack-time`,
        normalized,
        frameCount,
        1,
        width,
        queryCount
      );
      const expanded = temporalConvolution(
        `${prefix}-time-up`,
        `${layer}.mlp1_up`,
        temporalInput,
        4 * width
      );
      const time = temporalConvolution(
        `${prefix}-time-filter`,
        `${layer}.mlp1_up_1`,
        {...expanded, values: activateGelu(`${prefix}-time-gelu`, expanded.values)},
        4 * width
      );
      const temporalResidual = floats(`${prefix}-time-residual`, rowCount * width);
      kernel(`${prefix}-time-residual`, {
        bindings: [
          binding('source', time.values),
          binding('residual', state),
          binding('destination', temporalResidual, 'read_write')
        ],
        invocationCount: temporalResidual.length,
        body: `
let query = index / ${frameCount * width}u;
let frame = index / ${width}u % ${frameCount}u;
let channel = index % ${width}u;
let first = sourceOffset + ((query * ${width}u + channel) * 4u) * ${frameCount}u + frame;
destination[destinationOffset + index] =
  source[first] + source[first + ${frameCount}u] +
  source[first + ${2 * frameCount}u] + source[first + ${3 * frameCount}u] +
  residual[residualOffset + index];
`
      });
      const channelInput = layerNorm(
        `${prefix}-channel-norm`,
        `${layer}.layer_norm_1`,
        temporalResidual,
        rowCount,
        width
      );
      const channelExpanded = linear(
        `${prefix}-channel-up`,
        `${layer}.conv_channels_mixer.mlp2_up`,
        channelInput,
        width,
        4 * width
      );
      state = linear(
        `${prefix}-channel-down`,
        `${layer}.conv_channels_mixer.mlp2_down`,
        activateGelu(`${prefix}-channel-gelu`, channelExpanded),
        4 * width,
        width,
        'identity',
        temporalResidual
      );
    }
    const normalized = layerNorm(
      `${name}-final-norm`,
      `${BOOTS_TAPIR_MIXER}.layer_norm`,
      state,
      rowCount,
      width
    );
    return linear(
      `${name}-delta`,
      `${BOOTS_TAPIR_MIXER}.linear_1`,
      normalized,
      width,
      BOOTS_TAPIR_STATE_WIDTH
    );
  }

  function refine(
    name: string,
    resolution: BootsTapirGrid,
    pyramid: readonly FeatureMap[],
    highQuery: FloatView,
    lowQuery: FloatView,
    state: FloatView,
    recurrent: boolean
  ): FloatView {
    const patches = pyramid.map(({width, height, channels, values}, level) => {
      const result = floats(`${name}-patch-${level}`, rowCount * 49);
      kernel(`${name}-patch-${level}`, {
        bindings: [
          binding('source', values),
          binding('state', state),
          binding('descriptors', recurrent ? state : level === 0 ? highQuery : lowQuery),
          binding('destination', result, 'read_write')
        ],
        invocationCount: result.length,
        declarations: IS_FINITE_VALUE_WGSL + featureSamplingWGSL(width, height, channels),
        body: localCorrelationWGSL(
          width,
          height,
          channels,
          frameCount,
          grid.width,
          grid.height,
          level,
          recurrent
        )
      });
      return result;
    });
    const mixerInput = floats(`${name}-mixer-input`, rowCount * BOOTS_TAPIR_MIXER_INPUT_WIDTH);
    kernel(`${name}-mixer-input`, {
      bindings: [
        binding('state', state),
        binding('highQuery', highQuery),
        binding('lowQuery', lowQuery),
        binding('highPatch', patches[0]),
        binding('lowPatch', patches[1]),
        binding('pooledPatch', patches[2]),
        binding('destination', mixerInput, 'read_write')
      ],
      invocationCount: mixerInput.length,
      body: `
let row = index / ${BOOTS_TAPIR_MIXER_INPUT_WIDTH}u;
let channel = index % ${BOOTS_TAPIR_MIXER_INPUT_WIDTH}u;
let origin = stateOffset + row * ${recurrent ? BOOTS_TAPIR_STATE_WIDTH : 4}u;
let query = row / ${frameCount}u;
var value = 0.0;
if (channel >= ${BOOTS_TAPIR_STATE_WIDTH}u) {
  let patchIndex = channel - ${BOOTS_TAPIR_STATE_WIDTH}u;
  let start = row * 49u;
  if (patchIndex < 49u) { value = highPatch[highPatchOffset + start + patchIndex]; }
  else if (patchIndex < 98u) { value = lowPatch[lowPatchOffset + start + patchIndex - 49u]; }
  else { value = pooledPatch[pooledPatchOffset + start + patchIndex - 98u]; }
} else if (channel >= 2u) {
  ${
    recurrent
      ? 'value = state[origin + channel];'
      : `
  if (channel < 4u) { value = state[origin + channel]; }
  else if (channel < ${4 + BOOTS_TAPIR_HIGH_CHANNELS}u) {
    value = highQuery[highQueryOffset + query * ${BOOTS_TAPIR_HIGH_CHANNELS}u + channel - 4u];
  } else {
    value = lowQuery[lowQueryOffset + query * ${BOOTS_TAPIR_LOW_CHANNELS}u +
      channel - ${4 + BOOTS_TAPIR_HIGH_CHANNELS}u];
  }`
  }
}
destination[destinationOffset + index] = value;
`
    });
    const delta = mixTime(name, mixerInput);
    const result = floats(`${name}-state`, rowCount * BOOTS_TAPIR_STATE_WIDTH);
    kernel(`${name}-update`, {
      bindings: [
        binding('state', state),
        binding('mixerInput', mixerInput),
        binding('delta', delta),
        binding('destination', result, 'read_write')
      ],
      invocationCount: result.length,
      body: `
let row = index / ${BOOTS_TAPIR_STATE_WIDTH}u;
let channel = index % ${BOOTS_TAPIR_STATE_WIDTH}u;
var change = delta[deltaOffset + index];
var previous = mixerInput[mixerInputOffset + row * ${BOOTS_TAPIR_MIXER_INPUT_WIDTH}u + channel];
if (channel < 2u) {
  change *= select(${grid.height}.0 / ${resolution.height}.0, ${grid.width}.0 / ${resolution.width}.0, channel == 0u);
  previous = state[stateOffset + row * ${recurrent ? BOOTS_TAPIR_STATE_WIDTH : 4}u + channel];
}
destination[destinationOffset + index] = previous + change;
`
    });
    return result;
  }

  let currentGrid = initialGrid;
  let currentFeatures = encode('initial-features', initialGrid);
  const initialLowQuery = queryDescriptors('initial-low-query', currentFeatures.low);
  const initial = initialize(currentFeatures.low, initialLowQuery);
  let sum: FloatView | undefined;
  let levelCount = 0;
  let remaining = iterationCount;
  let state = initial;
  for (const [level, resolution] of refinementGrids.entries()) {
    if (remaining === 0) break;
    const levelName = `level-${level}`;
    if (currentGrid.width !== resolution.width || currentGrid.height !== resolution.height) {
      currentGrid = resolution;
      currentFeatures = encode(`${levelName}-features`, resolution);
    }
    const {high, low} = currentFeatures;
    const highQuery = queryDescriptors(`${levelName}-high-query`, high);
    const lowQuery = queryDescriptors(`${levelName}-low-query`, low);
    const pyramid = [high, low, poolLow(`${levelName}-pool`, low)];
    if (levelCount > 0) {
      const next = floats(`${levelName}-reset`, rowCount * 4);
      kernel(`${levelName}-reset`, {
        bindings: [
          binding('state', state),
          binding('initial', initial),
          binding('destination', next, 'read_write')
        ],
        invocationCount: next.length,
        body: `
let row = index / 4u;
let channel = index % 4u;
var value = initial[initialOffset + index];
if (channel < 2u) { value = state[stateOffset + row * ${BOOTS_TAPIR_STATE_WIDTH}u + channel]; }
destination[destinationOffset + index] = value;
`
      });
      state = next;
    }
    const budget = Math.min(remaining, BOOTS_TAPIR_ITERATIONS_PER_GRID);
    for (let iteration = 0; iteration < budget; iteration++) {
      state = refine(
        `${levelName}-round-${iteration}`,
        resolution,
        pyramid,
        highQuery,
        lowQuery,
        state,
        iteration > 0
      );
    }
    const next = floats(`${levelName}-sum`, rowCount * 4);
    const bindings = [binding('state', state), binding('destination', next, 'read_write')];
    if (sum) bindings.push(binding('earlier', sum));
    kernel(`${levelName}-sum`, {
      bindings,
      invocationCount: next.length,
      body: `
let row = index / 4u;
let channel = index % 4u;
destination[destinationOffset + index] = state[stateOffset + row * ${BOOTS_TAPIR_STATE_WIDTH}u + channel]
  ${sum ? '+ earlier[earlierOffset + index]' : ''};
`
    });
    sum = next;
    levelCount++;
    remaining -= budget;
  }

  fill(
    'initialize-complete',
    output.status.complete,
    'u32',
    iterationCount === requiredIterations ? '1u' : '0u'
  );
  kernel('publish-trajectories', {
    bindings: [
      binding('result', sum ?? initial),
      queryBinding,
      readFrame,
      binding('positions', output.positions, 'read_write'),
      binding('occlusion', output.occlusion, 'read_write'),
      binding('expectedDistance', output.expectedDistance, 'read_write'),
      binding('validity', output.validity, 'read_write'),
      binding('complete', output.status.complete, 'atomic')
    ],
    invocationCount: rowCount,
    declarations: PUBLISH_TRACKING_DECLARATIONS,
    body: PUBLISH_TRACKING_WGSL(frameCount, Math.max(1, levelCount))
  });
  fill('publish-iteration-count', output.status.iterationCount, 'u32', `${iterationCount}u`);
  fill(
    'publish-iteration-limit',
    output.status.iterationLimitReached,
    'u32',
    iterationCount < requiredIterations ? '1u' : '0u'
  );
  return nodes;
}
