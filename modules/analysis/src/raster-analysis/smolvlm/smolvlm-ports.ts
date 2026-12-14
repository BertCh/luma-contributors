// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureWritableStatusFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSmolVLMOutput} from './gpu-smolvlm';
import {SMOLVLM_STATE_WORDS} from './smolvlm-kernels';
import {
  SMOLVLM_WORD_BYTES,
  smolVLMTensorLength,
  smolVLMWeightShapes,
  type SmolVLMShape
} from './smolvlm-parameters';
import {preflightSmolVLMStorage, type GPUSmolVLMWeights} from './smolvlm-weights';

export type GPUSmolVLMContinuation = {
  /** KV rows per head, including prompt rows. Must fit the model's position limit. */
  capacity: number;
  /** One entry per decoder layer. Keys and values are [KV head, capacity, head width]. */
  layers: readonly {
    key: GraphDataView<'float32'>;
    values: GraphDataView<'float32'>;
    count: GraphDataView<'uint32'>;
  }[];
  /** Generated count, health and EOS, initialized by GPUSmolVLM. */
  state: GraphDataView<'uint32'>;
  /** Position of the last generated token, which has yet to be appended to the cache. */
  position: GraphDataView<'uint32'>;
  token: GraphDataView<'uint32'>;
  /** Split-half RoPE tables [capacity, headWidth / 2], populated by GPUSmolVLM. */
  cosine: GraphDataView<'float32'>;
  sine: GraphDataView<'float32'>;
};

const SMOLVLM_STATUS_FIELDS = [
  'count',
  'complete',
  'converged',
  'iterationLimitReached',
  'weightMismatch'
] as const;

export function validateSmolVLMView<Format extends 'uint32' | 'float32'>(
  device: Device,
  id: string,
  port: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${port}`, id);
  validateViewLength(id, port, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${port} usage must include Buffer.STORAGE`
  );
  const prefixBytes = getViewElementOffset(view) * SMOLVLM_WORD_BYTES;
  validateRequirement(
    id,
    (view.byteOffset - prefixBytes) % device.limits.minStorageBufferOffsetAlignment === 0,
    `${port} binding offset must be a multiple of ${device.limits.minStorageBufferOffsetAlignment}`
  );
  validateMaximumCount(
    id,
    `${port} buffer byteLength`,
    view.buffer.byteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  preflightSmolVLMStorage(device, id, port, prefixBytes + length * SMOLVLM_WORD_BYTES);
}

export function captureSmolVLMOutput(
  device: Device,
  id: string,
  output: GPUSmolVLMOutput,
  length: number
) {
  validateRequirement(id, Boolean(output), 'output must supply tokenIds and status');
  const {tokenIds, status: sourceStatus} = output;
  validateRequirement(id, Boolean(sourceStatus), 'output.status must supply its five destinations');
  const status = captureWritableStatusFields(id, sourceStatus, SMOLVLM_STATUS_FIELDS);
  validateSmolVLMView(device, id, 'output.tokenIds', tokenIds, 'uint32', length);
  for (const name of SMOLVLM_STATUS_FIELDS) {
    validateSmolVLMView(device, id, `output.status.${name}`, status[name], 'uint32', 1);
  }
  const graph = tokenIds.buffer.graph as GPUCommandGraph;
  validateRequirement(
    id,
    graph.device === device,
    'device must match the graph owning output.tokenIds'
  );
  return {graph, output: {tokenIds, status}};
}

export function captureSmolVLMWeights(
  device: Device,
  id: string,
  model: SmolVLMShape,
  weights: GPUSmolVLMWeights
) {
  validateRequirement(
    id,
    Boolean(weights),
    'weights must supply tensor views or a checkpoint mismatch'
  );
  const tensors = new Map<string, GraphDataView<'float32'>>();
  let weightMismatch = 'mismatch' in weights;
  if ('tensors' in weights) {
    for (const [name, shape] of Object.entries(smolVLMWeightShapes(model))) {
      const length = smolVLMTensorLength(shape);
      const view = weights.tensors.get(name);
      if (!view || view.format !== 'float32' || view.length !== length) {
        weightMismatch = true;
        continue;
      }
      validateSmolVLMView(device, id, `weights.${name}`, view, 'float32', length);
      tensors.set(name, view);
    }
  }
  return {tensors, weightMismatch};
}

export function captureSmolVLMContinuation(
  device: Device,
  id: string,
  model: SmolVLMShape,
  input: GPUSmolVLMContinuation,
  minimumCapacity: number
) {
  validateRequirement(id, Boolean(input), 'continuation must supply caller-owned decoder state');
  const {capacity, layers, state, position, token, cosine, sine} = input;
  validateCapacity(
    id,
    'continuation.capacity',
    capacity,
    minimumCapacity,
    model.maximumPositionCount
  );
  validateRequirement(
    id,
    Array.isArray(layers),
    'continuation.layers must supply one cache per decoder layer'
  );
  validateCapacity(
    id,
    'continuation.layers.length',
    layers.length,
    model.textLayerCount,
    model.textLayerCount
  );
  const {headWidth, keyValueHeadCount} = model;
  const layerWords = capacity * keyValueHeadCount * headWidth;
  const tableWords = (capacity * headWidth) / 2;
  const views: Record<string, GraphDataView> = {};
  const caches = Array.from({length: model.textLayerCount}, (_, index) => {
    const layer = layers[index];
    const path = `continuation.layers[${index}]`;
    validateRequirement(id, Boolean(layer), `${path} must supply key, values and count`);
    const {key, values, count} = layer;
    validateSmolVLMView(device, id, `${path}.key`, key, 'float32', layerWords);
    validateSmolVLMView(device, id, `${path}.values`, values, 'float32', layerWords);
    validateSmolVLMView(device, id, `${path}.count`, count, 'uint32', 1);
    views[`${path}.key`] = key;
    views[`${path}.values`] = values;
    views[`${path}.count`] = count;
    return {
      key,
      values,
      status: {count},
      capacity,
      keyValueHeadCount,
      queryWidth: headWidth,
      valueWidth: headWidth
    };
  });
  validateSmolVLMView(device, id, 'continuation.state', state, 'uint32', SMOLVLM_STATE_WORDS);
  validateSmolVLMView(device, id, 'continuation.position', position, 'uint32', 1);
  validateSmolVLMView(device, id, 'continuation.token', token, 'uint32', 1);
  validateSmolVLMView(device, id, 'continuation.cosine', cosine, 'float32', tableWords);
  validateSmolVLMView(device, id, 'continuation.sine', sine, 'float32', tableWords);
  const rotary = {
    rotaryWidth: headWidth,
    positionCount: capacity,
    pairing: 'split-half' as const,
    cosine,
    sine
  };
  const ports = {
    ...views,
    'continuation.state': state,
    'continuation.position': position,
    'continuation.token': token,
    'continuation.cosine': cosine,
    'continuation.sine': sine
  };
  for (const [name, view] of Object.entries(ports)) {
    validateRequirement(
      id,
      !view.buffer.transient,
      `${name} must be backed by an imported persistent buffer`
    );
  }
  return {capacity, state, position, token, rotary, caches, views: ports};
}

export function validateSmolVLMPorts(
  graph: GPUCommandGraph,
  id: string,
  output: GPUSmolVLMOutput,
  inputs: Record<string, GraphDataView | undefined>,
  continuation: Record<string, GraphDataView> = {}
) {
  const outputs = {
    'output.tokenIds': output.tokenIds,
    ...Object.fromEntries(
      Object.entries(output.status).map(([name, view]) => [`output.status.${name}`, view])
    ),
    ...continuation
  };
  const previous: Record<string, GraphDataView> = {};
  for (const [port, view] of Object.entries(outputs)) {
    validateGraphOutputsDisjointFromInputs(id, {[port]: view}, previous);
    previous[port] = view;
  }
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const callerViews = {...inputs, ...outputs};
  validateGraphChunkBindingRanges(graph, id, callerViews);
  return callerViews;
}
