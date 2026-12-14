// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGraphViewPhysicalBufferIdentity} from '../graph-support/buffer-identity';
import {validateRequirement} from '../kernels/gpu-contributor-utils';

/** Checks that active views of a writable default import use one graph handle. */
export function validateWritableImportHandles(
  id: string,
  outputs: Readonly<Record<string, GraphDataView | undefined>>,
  inputs: Readonly<Record<string, GraphDataView | undefined>>
): void {
  // Use the native buffer identity when it is available, as graph encoding does.
  const writableBuffers = new Map<object, {port: string; handle: GraphDataView['buffer']}>();
  const checkViews = (
    views: Readonly<Record<string, GraphDataView | undefined>>,
    writable: boolean
  ) => {
    for (const [port, view] of Object.entries(views)) {
      if (!view?.buffer.defaultBuffer) continue;
      const physicalBuffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = writableBuffers.get(physicalBuffer);
      if (previous) {
        validateRequirement(
          id,
          previous.handle === view.buffer,
          `${port} and ${previous.port} must use one graph handle for the same writable physical buffer`
        );
      } else if (writable) {
        writableBuffers.set(physicalBuffer, {port, handle: view.buffer});
      }
    }
  };
  checkViews(outputs, true);
  checkViews(inputs, false);
}
