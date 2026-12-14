// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {
  GPUGraphBufferHandle as GraphBufferHandle,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  readPackedBuffer,
  type GPUPackedReadbackFormat
} from '../../analysis-core/kernels/packed-readback';

export type MeshBufferResolver = (handle: GraphBufferHandle) => Buffer | undefined;

export const MESH_GEOMETRY_STATUS_FIELDS = [
  'vertexCount',
  'requiredVertexCount',
  'count',
  'requiredCount',
  'overflow',
  'complete'
] as const;

// Mesh Arrow's row-zero index list stores its end offset in a signed 32-bit word.
export const MAXIMUM_MESH_ARROW_INDEX_COUNT = 0x7fffffff;

const pendingMeshMappings = new WeakMap<object, Promise<void>>();

/** Wrappers of the same native allocation share its write ranges and mapping state. */
export function getMeshBufferIdentity(buffer: Buffer): object {
  const handle = buffer.handle;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}

export function resolveMeshBuffer(
  id: string,
  name: string,
  view: GraphDataView,
  device: Device,
  resolveBuffer: MeshBufferResolver,
  access: 'read' | 'write'
): Buffer {
  const buffer = resolveBuffer(view.buffer);
  validateRequirement(
    id,
    !view.buffer.transient && buffer !== undefined,
    name + ' must resolve to a caller-owned imported buffer'
  );
  validateRequirement(id, !buffer.destroyed, name + ' buffer must be live');
  validateRequirement(
    id,
    buffer.device === device,
    name + ' buffer must belong to the graph device'
  );
  const end = view.byteOffset + view.length * view.byteStride;
  validateRequirement(id, end <= buffer.byteLength, name + ' view must fit its buffer byteLength');
  if (access === 'write') {
    validateRequirement(
      id,
      (buffer.usage & Buffer.COPY_DST) !== 0,
      name + ' buffer must allow COPY_DST'
    );
  } else {
    validateRequirement(
      id,
      (buffer.usage & (Buffer.COPY_SRC | Buffer.MAP_READ)) !== 0,
      name + ' buffer must allow COPY_SRC or MAP_READ'
    );
  }
  return buffer;
}

/** Direct WebGPU mappings share a queue, including when export calls use different wrappers. */
export async function readMeshBuffer<Format extends GPUPackedReadbackFormat>(
  buffer: Buffer,
  byteOffset: number,
  format: Format,
  elementCount: number
) {
  const read = () => readPackedBuffer(buffer, byteOffset, format, elementCount);
  if (
    buffer.device.type !== 'webgpu' ||
    (buffer.usage & Buffer.MAP_READ) === 0 ||
    elementCount === 0
  ) {
    return read();
  }

  const identity = getMeshBufferIdentity(buffer);
  const previous = pendingMeshMappings.get(identity) ?? Promise.resolve();
  const result = previous.then(read);
  // Each caller sees its own failure. A later read can still proceed.
  const settled = result.then(
    () => undefined,
    () => undefined
  );
  pendingMeshMappings.set(identity, settled);
  try {
    return await result;
  } finally {
    if (pendingMeshMappings.get(identity) === settled) pendingMeshMappings.delete(identity);
  }
}
