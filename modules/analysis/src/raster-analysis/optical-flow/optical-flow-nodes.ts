// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  getViewElementOffset,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUMatMul, GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {ANALYSIS_TRANSPOSE_TILE_SIZE} from '../../analysis-core/kernels/analysis-spectral-limits';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateGraphViewsBelongToGraph} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  WGSLKernelBinding,
  WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL, GET_QUIET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {
  GPURasterOpticalFlowComponents,
  resolveRasterOpticalFlowProps
} from './gpu-raster-optical-flow';
import {
  getRaftConvolutionBody,
  getRaftConvolutionConstants,
  RAFT_CONVOLUTION_DECLARATIONS,
  type ConvolutionActivation,
  type OpticalFlowTensor
} from './optical-flow-convolution';
import {
  RAFT_CORRELATION_LOOKUP_BODY,
  RAFT_CORRELATION_LOOKUP_DECLARATIONS,
  RAFT_CORRELATION_POOL_BODY,
  RAFT_CORRELATION_POOL_DECLARATIONS,
  RAFT_FRAME_ROUNDING_ZERO_INDEX,
  RAFT_INSTANCE_MERGE_BODY,
  RAFT_INSTANCE_MOMENTS,
  RAFT_INSTANCE_PARTIAL_BODY,
  RAFT_MOMENT_WORKGROUP_SIZE,
  RAFT_ROUNDING_WGSL,
  RAFT_UPSAMPLE_BODY
} from './optical-flow-kernels';
import {
  CONTEXT_ENCODER,
  FEATURE_ENCODER,
  FLOW_HEAD_FIRST,
  FLOW_HEAD_SECOND,
  MOTION_CORRELATION,
  MOTION_FLOW_FIRST,
  MOTION_FLOW_SECOND,
  MOTION_OUTPUT,
  RAFT_SMALL_CONTEXT_CHANNELS,
  RAFT_SMALL_CORRELATION_CHANNELS,
  RAFT_SMALL_DOWNSAMPLE,
  RAFT_SMALL_FEATURE_CHANNELS,
  RAFT_SMALL_HIDDEN_CHANNELS,
  RECURRENT_CANDIDATE,
  RECURRENT_INPUT_CHANNELS,
  RECURRENT_RESET,
  RECURRENT_UPDATE,
  type RaftConvolution
} from './optical-flow-parameters';

type OpticalFlowPlan = ReturnType<typeof resolveRasterOpticalFlowProps>;
type FloatView = GraphDataView<'float32'>;
type Stage =
  | 'featureFirst'
  | 'featureSecond'
  | 'firstStem'
  | 'context'
  | 'correlation0'
  | 'correlation1'
  | 'correlation2'
  | 'correlation3'
  | 'firstLookup'
  | 'secondLookup'
  | 'firstHidden';

const OPERATION = 'GPURasterOpticalFlow';
const FLOAT_VALIDITY_WGSL = IS_FINITE_VALUE_WGSL + GET_QUIET_NAN_WGSL;
const RAFT_LINEAR_WORKGROUP_SIZE = 256;
// GPUMatMul has two 16 by 16 float32 tiles, larger than transpose or the moment reductions.
const RAFT_WORKGROUP_STORAGE_BYTES = 2 * 16 ** 2 * Float32Array.BYTES_PER_ELEMENT;

function floatBinding(name: string, view: FloatView, write = false): WGSLKernelBinding {
  return {name, view, type: 'f32', access: write ? 'read_write' : 'read'};
}

/** Declare the native RAFT Small passes. The optional observer can instrument individual stages. @internal */
export function createRasterOpticalFlowNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: OpticalFlowPlan,
  observe?: (stage: Stage, view: FloatView) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  const {id, width, height, pixelCount, iterations, weights, output} = plan;
  const lowWidth = width / RAFT_SMALL_DOWNSAMPLE;
  const lowHeight = height / RAFT_SMALL_DOWNSAMPLE;
  const lowPixels = lowWidth * lowHeight;
  preflight(graph, plan, lowPixels);

  const nodes: GPUCommandNode<Parameters>[] = [];
  const groupSizes = [
    ...new Set([
      RAFT_SMALL_CORRELATION_CHANNELS,
      MOTION_CORRELATION.outputChannels,
      MOTION_FLOW_FIRST.outputChannels,
      MOTION_FLOW_SECOND.outputChannels,
      MOTION_OUTPUT.inputChannels,
      MOTION_OUTPUT.outputChannels,
      RECURRENT_INPUT_CHANNELS,
      RAFT_SMALL_HIDDEN_CHANNELS,
      FLOW_HEAD_FIRST.outputChannels,
      FLOW_HEAD_SECOND.outputChannels
    ])
  ].map(channels => channels * lowPixels);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-refinement-dispatch`,
    operation: OPERATION,
    shapes: groupSizes.map(count => [count])
  });
  let refinements = false;
  function kernel(name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) {
    const gated = refinements ? gate.getGate(groupSizes.indexOf(props.invocationCount)) : {};
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        ...props,
        ...gated
      })
    );
  }

  const transient = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const tensor = (name: string, tensorWidth: number, tensorHeight: number, channels: number) => ({
    data: transient(name, tensorWidth * tensorHeight * channels),
    width: tensorWidth,
    height: tensorHeight,
    channels
  });
  const lowTensor = (name: string, channels: number) => tensor(name, lowWidth, lowHeight, channels);
  // Invalid input, invalid final flow, completed refinements, and a zero for rounding.
  const frameState = createTransientView(
    graph,
    `${id}-frame-state`,
    'uint32',
    RAFT_FRAME_ROUNDING_ZERO_INDEX + 1
  );
  const frameBinding: WGSLKernelBinding = {
    name: 'frameState',
    view: frameState,
    type: 'atomic<u32>',
    access: 'read_write'
  };
  const readFrameBinding: WGSLKernelBinding = {
    name: 'frameState',
    view: frameState,
    type: 'u32',
    access: 'read'
  };
  kernel('reset', {
    bindings: [frameBinding],
    invocationCount: frameState.length,
    body: 'atomicStore(&frameState[frameStateOffset + index], 0u);'
  });

  function prepareImage(name: string, image: OpticalFlowPlan['first']) {
    const destination = tensor(`${name}-rgb`, width, height, 3);
    const hasMask = image.map(band => Boolean(band.validity));
    const readBand = (band: number) => `
let value${band} = channel${band}[channel${band}Offset + index];
let valid${band} = isFiniteValue(value${band}) && value${band} >= ${plan.normalization === 'zero-to-one' ? '0.0' : '-1.0'} &&
  value${band} <= 1.0${hasMask[band] ? ` && mask${band}[mask${band}Offset + index] != 0u` : ''};
let normalized${band} = select(0.0, ${plan.normalization === 'zero-to-one' ? `2.0 * value${band} - 1.0` : `value${band}`}, valid${band});
`;
    kernel(`${name}-prepare-image`, {
      bindings: [
        ...image.map((band, index) => floatBinding(`channel${index}`, band.values)),
        ...image.flatMap((band, index): WGSLKernelBinding[] =>
          band.validity
            ? [
                {
                  name: `mask${index}`,
                  view: band.validity,
                  type: 'u32',
                  access: 'read'
                }
              ]
            : []
        ),
        floatBinding('destination', destination.data, true),
        frameBinding
      ],
      invocationCount: pixelCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `
${image.map((_, channel) => readBand(channel)).join('\n')}
if (!(${image.map((_, channel) => `valid${channel}`).join(' && ')})) {
  atomicOr(&frameState[frameStateOffset], 1u);
}
let start = destinationOffset + index * 3u;
destination[start] = normalized0;
destination[start + 1u] = normalized${image.length === 1 ? 0 : 1};
destination[start + 2u] = normalized${image.length === 1 ? 0 : 2};
`
    });
    return destination;
  }

  const firstImage = prepareImage('first', plan.first);
  const secondImage = prepareImage('second', plan.second);
  kernel('arm-refinements', {
    invocationCount: 1,
    bindings: [frameBinding, gate.binding],
    body: `if (atomicLoad(&frameState[frameStateOffset]) == 0u) {
  ${gate.armWGSL}
} else {
  ${gate.disarmWGSL}
}`
  });

  function convolve(
    name: string,
    layer: RaftConvolution,
    source: OpticalFlowTensor,
    activation: ConvolutionActivation,
    destination: OpticalFlowTensor
  ) {
    kernel(name, {
      bindings: [
        floatBinding('source', source.data),
        floatBinding('weights', weights.values),
        floatBinding('destination', destination.data, true)
      ],
      invocationCount: destination.data.length,
      declarations: RAFT_CONVOLUTION_DECLARATIONS,
      constants: getRaftConvolutionConstants(layer, source, destination, weights.layout),
      body: getRaftConvolutionBody(activation)
    });
  }

  function normalize(name: string, source: OpticalFlowTensor, activate: boolean) {
    const {width: tensorWidth, height: tensorHeight, channels} = source;
    const pixels = tensorWidth * tensorHeight;
    const tiles = Math.ceil(pixels / RAFT_MOMENT_WORKGROUP_SIZE);
    const partials = transient(`${name}-partials-data`, channels * tiles * 3);
    const stats = transient(`${name}-stats-data`, 2 * channels);
    const destination = tensor(`${name}-norm-data`, tensorWidth, tensorHeight, channels);
    kernel(`${name}-partial-moments`, {
      bindings: [floatBinding('source', source.data), floatBinding('destination', partials, true)],
      invocationCount: channels * tiles * RAFT_MOMENT_WORKGROUP_SIZE,
      workgroupSize: RAFT_MOMENT_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: `override CHANNELS: u32; override PIXELS: u32; ${RAFT_INSTANCE_MOMENTS}`,
      constants: {CHANNELS: channels, PIXELS: pixels},
      body: RAFT_INSTANCE_PARTIAL_BODY
    });
    kernel(`${name}-merge-moments`, {
      bindings: [floatBinding('source', partials), floatBinding('destination', stats, true)],
      invocationCount: channels * RAFT_MOMENT_WORKGROUP_SIZE,
      workgroupSize: RAFT_MOMENT_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: `override CHANNELS: u32; override TILES: u32; override PIXELS: u32; ${RAFT_INSTANCE_MOMENTS}`,
      constants: {CHANNELS: channels, TILES: tiles, PIXELS: pixels},
      body: RAFT_INSTANCE_MERGE_BODY
    });
    kernel(`${name}-normalize`, {
      bindings: [
        floatBinding('source', source.data),
        floatBinding('moments', stats),
        floatBinding('destination', destination.data, true),
        readFrameBinding
      ],
      invocationCount: destination.data.length,
      declarations: `override CHANNELS: u32; ${RAFT_ROUNDING_WGSL}`,
      constants: {CHANNELS: channels},
      body: `
let channel = index % CHANNELS;
let start = momentsOffset + channel * 2u;
// Keep the anchor subtraction ahead of subtracting the small mean offset.
let relative = getRaftRoundedValue(
  source[sourceOffset + index] - source[sourceOffset + channel],
  frameState[frameStateOffset + ${RAFT_FRAME_ROUNDING_ZERO_INDEX}u]);
let centered = relative - moments[start];
let normalized = centered * moments[start + 1u];
destination[destinationOffset + index] = ${activate ? 'max(0.0, normalized)' : 'normalized'};
`
    });
    return destination;
  }

  function encode(
    name: string,
    model: typeof FEATURE_ENCODER,
    initial: OpticalFlowTensor,
    instanceNorm: boolean
  ) {
    function runLayer(
      suffix: string,
      layer: RaftConvolution,
      source: OpticalFlowTensor,
      activate: boolean
    ) {
      const label = `${name}-${suffix}`;
      const destination = tensor(
        `${label}-data`,
        source.width / layer.stride,
        source.height / layer.stride,
        layer.outputChannels
      );
      convolve(label, layer, source, activate && !instanceNorm ? 'relu' : 'linear', destination);
      return instanceNorm && layer !== model.output
        ? normalize(label, destination, activate)
        : destination;
    }

    let state = runLayer('stem', model.stem, initial, true);
    if (observe && name === 'first-feature') nodes.push(...observe('firstStem', state.data));
    model.stages.forEach(({layers, projection}, block) => {
      let activation = state;
      layers.forEach((layer, index) => {
        activation = runLayer(`block-${block}-layer-${index}`, layer, activation, true);
      });
      // The projected shortcut keeps feature instance normalization and skips the pre-add ReLU.
      const shortcut = projection
        ? runLayer(`block-${block}-shortcut`, projection, state, false)
        : state;
      const next = tensor(
        `${name}-block-${block}-residual-data`,
        activation.width,
        activation.height,
        activation.channels
      );
      kernel(`${name}-block-${block}-residual`, {
        bindings: [
          floatBinding('source', activation.data),
          floatBinding('shortcut', shortcut.data),
          floatBinding('destination', next.data, true)
        ],
        invocationCount: next.data.length,
        body: 'destination[destinationOffset + index] = max(0.0, source[sourceOffset + index] + shortcut[shortcutOffset + index]);'
      });
      state = next;
    });
    return runLayer('encoded', model.output, state, false);
  }

  const firstFeature = encode('first-feature', FEATURE_ENCODER, firstImage, true);
  const secondFeature = encode('second-feature', FEATURE_ENCODER, secondImage, true);
  if (observe) {
    nodes.push(...observe('featureFirst', firstFeature.data));
    nodes.push(...observe('featureSecond', secondFeature.data));
  }

  const transposed = transient('correlation-right-data', secondFeature.data.length);
  nodes.push(
    ...new GPUTranspose({
      id: `${id}-correlation-transpose`,
      input: secondFeature.data,
      output: transposed,
      rows: lowPixels,
      columns: RAFT_SMALL_FEATURE_CHANNELS
    }).getCommandNodes(graph)
  );
  kernel('correlation-scale', {
    bindings: [floatBinding('matrix', transposed, true)],
    invocationCount: transposed.length,
    body: `matrix[matrixOffset + index] *= inverseSqrt(${RAFT_SMALL_FEATURE_CHANNELS}.0);`
  });

  const levelZero = transient('correlation-level-0-data', lowPixels ** 2);
  nodes.push(
    ...new GPUMatMul({
      id: `${id}-correlation-matmul`,
      left: firstFeature.data,
      right: transposed,
      output: levelZero,
      m: lowPixels,
      k: RAFT_SMALL_FEATURE_CHANNELS,
      n: lowPixels
    }).getCommandNodes(graph)
  );
  const pyramid = [levelZero];
  for (const level of [1, 2, 3] as const) {
    const levelWidth = lowWidth >> level;
    const levelHeight = lowHeight >> level;
    const destination = transient(
      `correlation-level-${level}-data`,
      lowPixels * levelWidth * levelHeight
    );
    kernel(`correlation-pool-${level}`, {
      bindings: [
        floatBinding('sourceVolume', pyramid[level - 1]),
        floatBinding('destination', destination, true),
        readFrameBinding
      ],
      invocationCount: destination.length,
      declarations: RAFT_CORRELATION_POOL_DECLARATIONS,
      constants: {
        LEVEL_WIDTH: levelWidth,
        LEVEL_HEIGHT: levelHeight,
        SOURCE_WIDTH: lowWidth >> (level - 1),
        SOURCE_HEIGHT: lowHeight >> (level - 1)
      },
      body: RAFT_CORRELATION_POOL_BODY
    });
    pyramid.push(destination);
  }
  if (observe) {
    for (const level of [0, 1, 2, 3] as const) {
      nodes.push(...observe(`correlation${level}`, pyramid[level]));
    }
  }

  const contextEncoded = encode('context', CONTEXT_ENCODER, firstImage, false);
  if (observe) nodes.push(...observe('context', contextEncoded.data));
  const hidden = lowTensor('hidden', RAFT_SMALL_HIDDEN_CHANNELS);
  const context = lowTensor('context-relu', RAFT_SMALL_CONTEXT_CHANNELS);
  const coordinates = lowTensor('coordinates', 2);
  const flow = lowTensor('low-flow', 2);
  const geometry = {LOW_WIDTH: lowWidth, LOW_HEIGHT: lowHeight};
  kernel('initialize-refinement', {
    bindings: [
      floatBinding('source', contextEncoded.data),
      floatBinding('hidden', hidden.data, true),
      floatBinding('context', context.data, true),
      floatBinding('coordinates', coordinates.data, true),
      floatBinding('flow', flow.data, true)
    ],
    invocationCount: contextEncoded.data.length,
    declarations: `
override LOW_WIDTH: u32; override PIXELS: u32;
override HIDDEN_CHANNELS: u32; override CONTEXT_CHANNELS: u32;
`,
    constants: {
      LOW_WIDTH: lowWidth,
      PIXELS: lowPixels,
      HIDDEN_CHANNELS: hidden.channels,
      CONTEXT_CHANNELS: context.channels
    },
    body: `
let channels = HIDDEN_CHANNELS + CONTEXT_CHANNELS;
let pixel = index / channels;
let channel = index % channels;
let value = source[sourceOffset + index];
if (channel < HIDDEN_CHANNELS) {
  hidden[hiddenOffset + pixel * HIDDEN_CHANNELS + channel] = tanh(value);
} else {
  context[contextOffset + pixel * CONTEXT_CHANNELS + channel - HIDDEN_CHANNELS] = max(value, 0.0);
}
if (index < PIXELS) {
  coordinates[coordinatesOffset + index * 2u] = f32(index % LOW_WIDTH);
  coordinates[coordinatesOffset + index * 2u + 1u] = f32(index / LOW_WIDTH);
  flow[flowOffset + index * 2u] = 0.0;
  flow[flowOffset + index * 2u + 1u] = 0.0;
}
`
  });

  function publish(
    name: string,
    destination: GPURasterOpticalFlowComponents,
    iterationOffset: number,
    final: boolean
  ) {
    const validity = final && output.validity;
    kernel(name, {
      bindings: [
        floatBinding('flow', flow.data),
        frameBinding,
        floatBinding('outputU', destination.u, true),
        floatBinding('outputV', destination.v, true),
        ...(validity
          ? [{name: 'validity', view: validity, type: 'u32', access: 'read_write'} as const]
          : [])
      ],
      invocationCount: pixelCount,
      declarations: `
override WIDTH: u32; override HEIGHT: u32;
override LOW_WIDTH: u32; override LOW_HEIGHT: u32;
override ITERATION_OFFSET: u32;
${FLOAT_VALIDITY_WGSL}
fn readFlow(column: u32, row: u32) -> vec2<f32> {
  let start = flowOffset + (row * LOW_WIDTH + column) * 2u;
  return vec2<f32>(flow[start], flow[start + 1u]);
}
`,
      constants: {WIDTH: width, HEIGHT: height, ...geometry, ITERATION_OFFSET: iterationOffset},
      body: `
${RAFT_UPSAMPLE_BODY}
outputU[outputUOffset + ITERATION_OFFSET + index] = select(getQuietNaN(), result.x, valid);
outputV[outputVOffset + ITERATION_OFFSET + index] = select(getQuietNaN(), result.y, valid);
${validity ? 'validity[validityOffset + index] = u32(valid);' : ''}
${final ? 'if (!valid) { atomicOr(&frameState[frameStateOffset + 1u], 1u); }' : ''}
`
    });
  }

  const lookup = lowTensor('lookup-data', RAFT_SMALL_CORRELATION_CHANNELS);
  const correlationMotion = lowTensor('motion-correlation-data', MOTION_CORRELATION.outputChannels);
  const firstMotion = lowTensor('motion-flow-first-data', MOTION_FLOW_FIRST.outputChannels);
  const secondMotion = lowTensor('motion-flow-second-data', MOTION_FLOW_SECOND.outputChannels);
  const joinedMotion = lowTensor('motion-joined-data', MOTION_OUTPUT.inputChannels);
  const motion = lowTensor('motion-encoded-data', MOTION_OUTPUT.outputChannels);
  const recurrent = lowTensor('recurrent-input-data', RECURRENT_INPUT_CHANNELS);
  const update = lowTensor('recurrent-update-data', hidden.channels);
  const reset = lowTensor('recurrent-reset-data', hidden.channels);
  const candidate = lowTensor('recurrent-candidate-data', hidden.channels);
  const head = lowTensor('head-latent-data', FLOW_HEAD_FIRST.outputChannels);
  const delta = lowTensor('head-delta-data', 2);
  for (let iteration = 0; iteration < iterations; iteration++) {
    const name = `refinement-${iteration}`;
    refinements = true;
    kernel(`${name}-lookup`, {
      bindings: [
        ...['levelZero', 'levelOne', 'levelTwo', 'levelThree'].map((level, index) =>
          floatBinding(level, pyramid[index])
        ),
        floatBinding('coordinates', coordinates.data),
        floatBinding('destination', lookup.data, true)
      ],
      invocationCount: lookup.data.length,
      declarations: FLOAT_VALIDITY_WGSL + RAFT_CORRELATION_LOOKUP_DECLARATIONS,
      constants: {LEVEL_ZERO_WIDTH: lowWidth, LEVEL_ZERO_HEIGHT: lowHeight},
      body: RAFT_CORRELATION_LOOKUP_BODY
    });
    if (observe && iteration < 2) {
      nodes.push(...observe(iteration === 0 ? 'firstLookup' : 'secondLookup', lookup.data));
    }
    convolve(`${name}-motion-correlation`, MOTION_CORRELATION, lookup, 'relu', correlationMotion);
    convolve(`${name}-motion-flow-first`, MOTION_FLOW_FIRST, flow, 'relu', firstMotion);
    convolve(`${name}-motion-flow-second`, MOTION_FLOW_SECOND, firstMotion, 'relu', secondMotion);
    kernel(`${name}-join-motion`, {
      bindings: [
        floatBinding('correlation', correlationMotion.data),
        floatBinding('flowLatent', secondMotion.data),
        floatBinding('destination', joinedMotion.data, true)
      ],
      invocationCount: joinedMotion.data.length,
      body: `
let pixel = index / 128u;
let channel = index % 128u;
var value = 0.0;
if (channel < 96u) {
  value = correlation[correlationOffset + pixel * 96u + channel];
} else {
  value = flowLatent[flowLatentOffset + pixel * 32u + channel - 96u];
}
destination[destinationOffset + index] = value;
`
    });
    convolve(`${name}-motion-output`, MOTION_OUTPUT, joinedMotion, 'relu', motion);
    kernel(`${name}-join-recurrent`, {
      bindings: [
        floatBinding('hidden', hidden.data),
        floatBinding('context', context.data),
        floatBinding('motion', motion.data),
        floatBinding('flow', flow.data),
        floatBinding('destination', recurrent.data, true)
      ],
      invocationCount: recurrent.data.length,
      body: `
let pixel = index / 242u;
let channel = index % 242u;
var value = 0.0;
if (channel < 96u) {
  value = hidden[hiddenOffset + pixel * 96u + channel];
} else if (channel < 160u) {
  value = context[contextOffset + pixel * 64u + channel - 96u];
} else if (channel < 240u) {
  value = motion[motionOffset + pixel * 80u + channel - 160u];
} else {
  value = flow[flowOffset + pixel * 2u + channel - 240u];
}
destination[destinationOffset + index] = value;
`
    });
    convolve(`${name}-update-gate`, RECURRENT_UPDATE, recurrent, 'sigmoid', update);
    convolve(`${name}-reset-gate`, RECURRENT_RESET, recurrent, 'sigmoid', reset);
    kernel(`${name}-reset-hidden`, {
      bindings: [
        floatBinding('resetGate', reset.data),
        floatBinding('destination', recurrent.data, true)
      ],
      invocationCount: reset.data.length,
      body: `
let start = destinationOffset + (index / 96u) * 242u + index % 96u;
destination[start] *= resetGate[resetGateOffset + index];
`
    });
    convolve(`${name}-candidate`, RECURRENT_CANDIDATE, recurrent, 'tanh', candidate);
    kernel(`${name}-commit-hidden`, {
      bindings: [
        floatBinding('hidden', hidden.data, true),
        floatBinding('updateGate', update.data),
        floatBinding('candidate', candidate.data)
      ],
      invocationCount: hidden.data.length,
      body: `
let amount = updateGate[updateGateOffset + index];
let previous = hidden[hiddenOffset + index];
hidden[hiddenOffset + index] = (1.0 - amount) * previous + amount * candidate[candidateOffset + index];
`
    });
    if (observe && iteration === 0) nodes.push(...observe('firstHidden', hidden.data));
    convolve(`${name}-flow-head`, FLOW_HEAD_FIRST, hidden, 'relu', head);
    convolve(`${name}-flow-delta`, FLOW_HEAD_SECOND, head, 'linear', delta);
    kernel(`${name}-advance-coordinates`, {
      bindings: [
        floatBinding('coordinates', coordinates.data, true),
        floatBinding('flow', flow.data, true),
        floatBinding('delta', delta.data),
        frameBinding
      ],
      invocationCount: delta.data.length,
      declarations: 'override LOW_WIDTH: u32;',
      constants: {LOW_WIDTH: lowWidth},
      body: `
let pixel = index / 2u;
let origin = select(pixel % LOW_WIDTH, pixel / LOW_WIDTH, index % 2u == 1u);
let coordinate = coordinates[coordinatesOffset + index] + delta[deltaOffset + index];
coordinates[coordinatesOffset + index] = coordinate;
flow[flowOffset + index] = coordinate - f32(origin);
if (index == 0u) { atomicAdd(&frameState[frameStateOffset + 2u], 1u); }
`
    });
    refinements = false;
    if (output.perIteration)
      publish(`${name}-publish`, output.perIteration, iteration * pixelCount, false);
  }
  publish('publish-final', output.flow, 0, true);

  const status = output.status;
  const statusValues = {
    complete: 'u32(finished && atomicLoad(&frameState[frameStateOffset + 1u]) == 0u)',
    iterationCount: 'iterationsDone',
    converged: '0u',
    iterationLimitReached: 'u32(finished)'
  };
  const statusBindings = (Object.keys(statusValues) as (keyof typeof statusValues)[]).flatMap(
    name => {
      const view = status?.[name];
      return view ? [{name, view, type: 'u32', access: 'read_write'} as const] : [];
    }
  );
  if (statusBindings.length) {
    kernel('publish-status', {
      bindings: [frameBinding, ...statusBindings],
      invocationCount: 1,
      declarations: 'override ITERATIONS: u32;',
      constants: {ITERATIONS: iterations},
      body: `
let iterationsDone = atomicLoad(&frameState[frameStateOffset + 2u]);
let finished = iterationsDone == ITERATIONS;
${statusBindings.map(({name}) => `${name}[${name}Offset] = ${statusValues[name]};`).join('\n')}
`
    });
  }
  return nodes;
}

function preflight<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: OpticalFlowPlan,
  lowPixels: number
) {
  const {device} = graph;
  const {id, namedInputs, namedOutputs, pixelCount} = plan;
  validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU compute');
  const computeLimits = {
    maxComputeWorkgroupSizeX: RAFT_LINEAR_WORKGROUP_SIZE,
    maxComputeWorkgroupSizeY: ANALYSIS_TRANSPOSE_TILE_SIZE,
    maxComputeWorkgroupSizeZ: 1,
    maxComputeInvocationsPerWorkgroup: RAFT_LINEAR_WORKGROUP_SIZE,
    maxComputeWorkgroupStorageSize: RAFT_WORKGROUP_STORAGE_BYTES
  } as const;
  for (const limit of Object.keys(computeLimits) as (keyof typeof computeLimits)[]) {
    const required = computeLimits[limit];
    const available = device.limits[limit];
    validateRequirement(
      id,
      available >= required,
      `device.${limit} must be at least ${required}; received ${available}`
    );
  }
  const checkBytes = (name: string, bytes: number) =>
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      bytes,
      'use a smaller co-registered raster or a larger device binding limit'
    );
  checkBytes('level-zero correlation volume', lowPixels ** 2 * 4);
  // The widest high-resolution activation is 32 channels on the half-resolution grid.
  checkBytes('encoder activation scratch', (pixelCount / 4) * 32 * 4);
  const namedViews = {...namedInputs, ...namedOutputs};
  validateGraphViewsBelongToGraph(id, graph, Object.values(namedViews));
  for (const [name, view] of Object.entries(namedViews)) {
    if (view) checkBytes(name, 4 * (view.length + getViewElementOffset(view)));
  }
  const maximumBindings = Math.max(
    6,
    ...[plan.first, plan.second].map(
      image => image.length + image.filter(band => band.validity).length + 2
    )
  );
  const bindingLimit = device.limits.maxStorageBuffersPerShaderStage;
  validateRequirement(
    id,
    maximumBindings <= bindingLimit,
    `storage buffer bindings require ${maximumBindings}; device limit is ${bindingLimit}`
  );
}
