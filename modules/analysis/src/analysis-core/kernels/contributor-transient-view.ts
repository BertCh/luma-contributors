// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';

function isResourceIdCollision(error: unknown, id: string): error is Error {
  return (
    error instanceof Error && error.message === `GPUCommandGraph resource id "${id}" is already in use`
  );
}

/**
 * Creates a contributor-owned transient view and attributes an ID collision to the contributor.
 *
 * When replaying an archived declaration, the caller can supply its recorded ID as the first
 * choice. A collision on that ID falls back to the regular scratch ID. A collision on the regular
 * ID fails with the graph's error as `cause`.
 *
 * @param operation Contributor class name, such as `'GPUCostDistance'`.
 * @param ownerId The ID of the contributor or dispatch gate that owns the resource.
 * @param transientId The generated resource ID to create.
 * @internal
 */
export function createContributorTransientView<
  Format extends 'uint32' | 'float32',
  Parameters = unknown
>(
  graph: GPUCommandGraph<Parameters>,
  operation: string,
  ownerId: string,
  transientId: string,
  format: Format,
  length: number,
  options?: {usage?: number; recordedId?: string}
): GraphDataView<Format> {
  const {usage, recordedId} = options ?? {};
  if (recordedId !== undefined && recordedId !== transientId) {
    try {
      return createTransientView(graph, recordedId, format, length, usage);
    } catch (error) {
      // luma.gl checks for duplicate IDs before it adds a handle to the graph.
      if (!isResourceIdCollision(error, recordedId)) throw error;
    }
  }
  try {
    return createTransientView(graph, transientId, format, length, usage);
  } catch (error) {
    if (isResourceIdCollision(error, transientId)) {
      throw new Error(
        `${operation} "${ownerId}": internal transient resource "${transientId}" is already in use; choose a different contributor id or rename the resource`,
        {cause: error}
      );
    }
    throw error;
  }
}
