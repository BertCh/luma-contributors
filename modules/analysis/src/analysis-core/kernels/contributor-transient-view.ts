// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VertexFormat} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from './allocate-scratch-resource';

/**
 * Creates a contributor-owned transient view using the shared numbered scratch ID policy.
 *
 * When replaying an archived declaration, the caller can supply its distinct recorded ID as the
 * first choice. If it is occupied, try the regular scratch ID and its numbered suffixes.
 *
 * @param transientId The generated resource ID to create.
 * @internal
 */
export function createContributorTransientView<Format extends VertexFormat, Parameters = unknown>(
  graph: GPUCommandGraph<Parameters>,
  transientId: string,
  format: Format,
  length: number,
  options?: {usage?: number; recordedId?: string}
): GraphDataView<Format> {
  const {usage, recordedId} = options ?? {};
  return allocateScratchResource(
    recordedId ?? transientId,
    resourceId => createTransientView(graph, resourceId, format, length, usage),
    transientId
  );
}
