// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getViewElementOffset, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement
} from '../../kernels/gpu-contributor-utils';

type DecodeViews = Readonly<Record<string, GraphDataView>>;

export function validateDecodeDispatch(
  id: string,
  device: Device,
  invocationCount: number,
  workgroupSize: number,
  bindingCount: number
): void {
  const {limits} = device;
  validateMaximumCount(id, 'workgroupSize.x', workgroupSize, limits.maxComputeWorkgroupSizeX);
  validateMaximumCount(
    id,
    'workgroup invocation count',
    workgroupSize,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'dispatch workgroup count',
    Math.ceil(invocationCount / workgroupSize),
    Math.min(Number.MAX_SAFE_INTEGER, limits.maxComputeWorkgroupsPerDimension ** 3)
  );
  validateMaximumCount(
    id,
    'storage buffer count',
    bindingCount,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
  validateMaximumCount(id, 'bindings per bind group', bindingCount, limits.maxBindingsPerBindGroup);
}

/** Preflight for state and integer-token outputs, which do not use NeuralKernel's float output. */
export function validateDecodeBindings(
  id: string,
  device: Device,
  inputs: DecodeViews,
  outputs: DecodeViews
): void {
  validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const previousOutputs: Record<string, GraphDataView> = {};
  for (const [name, view] of Object.entries(outputs)) {
    validateGraphOutputsDisjointFromInputs(id, {[name]: view}, previousOutputs);
    previousOutputs[name] = view;
  }

  for (const [name, view] of Object.entries({...inputs, ...outputs})) {
    const prefixBytes = getViewElementOffset(view) * 4;
    const bindingBytes = prefixBytes + view.length * 4;
    const bindingOffset = view.byteOffset - prefixBytes;
    const {limits} = device;
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    validateRequirement(
      id,
      bindingOffset % limits.minStorageBufferOffsetAlignment === 0,
      `${name} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
    );
    validateMaximumCount(
      id,
      `${name} binding end`,
      bindingOffset + bindingBytes,
      view.buffer.byteLength
    );
    validateMaximumCount(
      id,
      `${name} buffer byteLength`,
      view.buffer.byteLength,
      limits.maxBufferSize
    );
    validateGPUStorageBindingByteLength(device, id, name, bindingBytes, 'reduce the tensor shape');
  }
}
