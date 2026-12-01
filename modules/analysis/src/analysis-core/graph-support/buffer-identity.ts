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

/** Identifies imported storage by its physical buffer and transient storage by its graph handle. */
export function getGraphViewBufferIdentity(view: GraphDataView): Buffer | GraphDataView['buffer'] {
  return view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer;
}
