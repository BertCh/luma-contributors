// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {
  importGraphBuffer,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  type NeuralSafetensorsTensor
} from '../../analysis-core/neural-kernels/index';
import {
  getSmolVLMWeightShapes,
  SMOLVLM_256M_INSTRUCT,
  SMOLVLM_ID,
  SMOLVLM_WORD_BYTES,
  smolVLMTensorLength,
  type SmolVLMModel
} from './smolvlm-parameters';

export type GPUSmolVLMWeights =
  | {readonly tensors: ReadonlyMap<string, GraphDataView<'float32'>>}
  | {readonly mismatch: readonly string[]};

export type LoadedSmolVLMWeights = {
  weights: GPUSmolVLMWeights;
  /** Borrows the same uploaded buffers in another command graph on the same device. */
  importToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): GPUSmolVLMWeights;
  /** Release the uploaded buffers after destroying every compiled graph that uses them. */
  destroy(): void;
};

export function preflightSmolVLMStorage(
  device: Device,
  id: string,
  port: string,
  byteLength: number
) {
  validateMaximumCount(
    id,
    `${port} byteLength`,
    byteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  validateGPUStorageBindingByteLength(device, id, port, byteLength, 'reduce the tensor shape');
}

/**
 * Uploads caller-supplied F16, BF16 or F32 safetensors, one float32 buffer per tensor.
 * Invalid archives, duplicate tensor names and missing or incompatible tensors yield mismatch.
 * Every required tensor is checked against device limits before an upload is attempted.
 */
export function loadSmolVLMWeights<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  sources: readonly (ArrayBuffer | Uint8Array)[],
  model: SmolVLMModel = SMOLVLM_256M_INSTRUCT,
  id = SMOLVLM_ID
): LoadedSmolVLMWeights {
  const device = graph.device;
  validateRequirement(id, device.type === 'webgpu', 'device must support WebGPU compute');
  const required = Object.entries(getSmolVLMWeightShapes(model));
  const mismatch: string[] = [];
  const tensors = new Map<string, NeuralSafetensorsTensor>();
  for (const [index, source] of sources.entries()) {
    let parsed: ReturnType<typeof parseNeuralSafetensors>;
    try {
      parsed = parseNeuralSafetensors(source);
    } catch (error) {
      mismatch.push(`weights[${index}]: ${error instanceof Error ? error.message : String(error)}`);
      continue;
    }
    for (const [name, tensor] of parsed.tensors) {
      if (tensors.has(name)) mismatch.push(`duplicate tensor ${name}`);
      tensors.set(name, tensor);
    }
  }
  for (const [name, shape] of required) {
    const tensor = tensors.get(name);
    if (
      !tensor ||
      !['F16', 'BF16', 'F32'].includes(tensor.dtype) ||
      tensor.shape.length !== shape.length ||
      shape.some((dimension, index) => tensor.shape[index] !== dimension)
    ) {
      mismatch.push(`weights.${name} must be F16, BF16 or F32 with shape [${shape.join(', ')}]`);
    }
  }
  if (mismatch.length) {
    const weights: GPUSmolVLMWeights = {mismatch};
    return {weights, importToGraph: () => weights, destroy() {}};
  }

  for (const [name, shape] of required) {
    preflightSmolVLMStorage(
      device,
      id,
      `weights.${name}`,
      smolVLMTensorLength(shape) * SMOLVLM_WORD_BYTES
    );
  }
  const buffers = new Map<string, Buffer>();
  const imports = new WeakMap<object, GPUSmolVLMWeights>();
  let destroyed = false;
  const destroy = () => {
    destroyed = true;
    for (const [name, buffer] of buffers) {
      buffer.destroy();
      buffers.delete(name);
    }
  };
  const importToGraph = <GraphParameters>(destination: GPUCommandGraph<GraphParameters>) => {
    validateRequirement(id, !destroyed, 'weights must still own their uploaded buffers');
    validateRequirement(
      id,
      destination.device === device,
      'weights must use a graph on the upload device'
    );
    const existing = imports.get(destination);
    if (existing) return existing;
    const views = new Map<string, GraphDataView<'float32'>>();
    for (const [name, buffer] of buffers) {
      views.set(
        name,
        allocateScratchResource(`${id}-internal-weight-${name}`, resourceId =>
          importGraphBuffer(destination, resourceId, buffer, 'float32')
        )
      );
    }
    const weights: GPUSmolVLMWeights = {tensors: views};
    imports.set(destination, weights);
    return weights;
  };
  try {
    for (const [name] of required) {
      const data = getNeuralSafetensorsFloat32(tensors.get(name)!);
      buffers.set(
        name,
        device.createBuffer({
          id: `${id}-weight-${name}`,
          usage: Buffer.STORAGE | Buffer.COPY_DST,
          data
        })
      );
    }
    return {weights: importToGraph(graph), importToGraph, destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}
