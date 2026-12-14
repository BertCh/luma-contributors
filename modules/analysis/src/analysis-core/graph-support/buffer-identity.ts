// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {DynamicBuffer, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

/** Resolves a default import to its current core buffer across module formats. */
export function getCoreDefaultBuffer(buffer: Buffer | DynamicBuffer): Buffer {
  // The published dynamic wrapper exposes its current core allocation through `buffer`.
  // Constructor identity differs between ESM and CommonJS; core Buffer has no such property.
  return 'buffer' in buffer ? buffer.buffer : buffer;
}

/** Returns the actual wrapper for resource access. Use physical identity for overlap checks. */
export function getGraphViewBufferIdentity(view: GraphDataView): Buffer | GraphDataView['buffer'] {
  return view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer;
}

/**
 * Identifies the current default allocation, including distinct wrappers over a native buffer.
 * The null backend's shared string handle conveys no identity. Unbound imports and transient
 * views keep graph identity until encode resolves their storage. @internal
 */
export function getGraphViewPhysicalBufferIdentity(view: GraphDataView): object {
  const {defaultBuffer} = view.buffer;
  if (!defaultBuffer) return view.buffer;
  const buffer = getCoreDefaultBuffer(defaultBuffer);
  const {handle} = buffer;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}
