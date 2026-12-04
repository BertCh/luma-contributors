// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {DynamicBuffer} from '@luma.gl/core/dynamic';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';

/** Resolves a default import to its current core buffer. @internal */
export function getCoreDefaultBuffer(buffer: Buffer | DynamicBuffer): Buffer {
  // The published dynamic wrapper exposes its current core allocation through `buffer`.
  // Constructor identity differs between ESM and CommonJS; core Buffer has no such property.
  return 'buffer' in buffer ? buffer.buffer : buffer;
}

/** Identifies a default core wrapper or a graph handle. */
export function getGraphViewBufferIdentity(view: GraphDataView): Buffer | GraphDataView['buffer'] {
  return view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer;
}

/** Identifies storage as graph encoding does, including multiple wrappers over a native buffer. @internal */
export function getGraphViewPhysicalBufferIdentity(view: GraphDataView): object {
  const {defaultBuffer} = view.buffer;
  if (!defaultBuffer) return view.buffer;
  const buffer = getCoreDefaultBuffer(defaultBuffer);
  const {handle} = buffer;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}
