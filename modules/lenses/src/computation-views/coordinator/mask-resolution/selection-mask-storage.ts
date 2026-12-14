// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {getViewElementOffset, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

function getDefaultBuffer(view: GraphDataView) {
  const imported = view.buffer.defaultBuffer;
  return imported && ('buffer' in imported ? imported.buffer : imported);
}

/** Resident views must resolve without encode-time overrides. Plan-owned scratch may be transient. */
export function validateSelectionBufferBacking(
  id: string,
  path: string,
  view: GraphDataView,
  allowTransient: boolean
): void {
  if (allowTransient && view.buffer.transient) return;
  const buffer = getDefaultBuffer(view);
  validateRequirement(
    id,
    !view.buffer.transient && buffer !== undefined && !buffer.destroyed,
    `${path} must have a live default imported buffer`
  );
}

/** Identifies native storage across luma Buffer wrappers, with a fallback for test devices. */
export function getSelectionStorageIdentity(view: GraphDataView): object {
  const buffer = getDefaultBuffer(view);
  const handle = buffer?.handle;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : (buffer ?? view.buffer);
}

/** Checks native aliases across plans before any graph is populated. */
export function validateSelectionStorageAliases(
  id: string,
  writable: Readonly<Record<string, GraphDataView>>,
  readOnly: Readonly<Record<string, GraphDataView>>
): void {
  const inputNames = new Map<object, string>();
  for (const [name, view] of Object.entries(readOnly)) {
    inputNames.set(getSelectionStorageIdentity(view), name);
  }
  const writableRanges = new Map<
    object,
    {name: string; view: GraphDataView; start: number; end: number}[]
  >();
  const bytesPerWord = Uint32Array.BYTES_PER_ELEMENT;
  for (const [name, view] of Object.entries(writable)) {
    const identity = getSelectionStorageIdentity(view);
    const input = inputNames.get(identity);
    validateRequirement(
      id,
      input === undefined,
      `outputs must not share buffers with inputs: ${name} conflicts with ${input}`
    );
    const ranges = writableRanges.get(identity) ?? [];
    ranges.push({
      name,
      view,
      start: view.byteOffset - getViewElementOffset(view) * bytesPerWord,
      end: view.byteOffset + Math.max(1, view.length) * bytesPerWord
    });
    writableRanges.set(identity, ranges);
  }
  for (const ranges of writableRanges.values()) {
    if (ranges.length < 2) continue;
    const graphHandles = new Map<GraphDataView['buffer']['graph'], GraphDataView['buffer']>();
    ranges.sort((first, second) => first.start - second.start);
    let previousEnd = 0;
    let previousName = '';
    for (const {name, view, start, end} of ranges) {
      validateRequirement(
        id,
        start >= previousEnd,
        `${name} must have a disjoint writable storage range from ${previousName}`
      );
      const graph = view.buffer.graph;
      const handle = graphHandles.get(graph);
      validateRequirement(
        id,
        handle === undefined || handle === view.buffer,
        `${name} must use one graph buffer handle per writable native buffer`
      );
      graphHandles.set(graph, view.buffer);
      previousEnd = end;
      previousName = name;
    }
  }
}
