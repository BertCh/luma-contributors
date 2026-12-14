// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

/** Each field is metadata under the status contract, including the reference to a real view. */
export function createStatusMetadata(view: GraphDataView) {
  let metadataReads = 0;
  function readMetadata(): never {
    metadataReads++;
    throw new Error('status metadata must remain unread');
  }
  const lazyRows: unknown[] = [];
  Object.defineProperty(lazyRows, '0', {enumerable: true, get: readMetadata});
  return {
    getReadCount: () => metadataReads,
    status: {
      get label() {
        return readMetadata();
      },
      manifest: {id: 'images', name: 'photos', format: 'png', length: 0, data: [], chunks: []},
      attachment: {
        buffer: new ArrayBuffer(16),
        byteOffset: 0,
        byteStride: 4,
        rowByteLength: 4,
        length: 4,
        get format() {
          return readMetadata();
        }
      },
      provenance: {label: 'input provenance', data: [view]},
      lazyRows,
      lazyVector: {format: 'uint32', length: 1, data: lazyRows}
    }
  };
}

export const STATUS_EDGE_EVENTS = [
  {monthOffset: -1, position: [0.5, 0.5]},
  {monthOffset: 0, position: [0.5, 0.5]},
  {monthOffset: 1, position: [0.5, 0.5]},
  {monthOffset: 1, position: [0.5, 0.5]},
  {monthOffset: 2, position: [0.5, 0.5]},
  {monthOffset: 2, position: [2, 0.5]}
] as const;

/** Count January and February for a single unit cell. An outside cell never counts as skipped. */
export function countStatusEdgeEventsOnCPU() {
  const monthCounts = [0, 0];
  let skippedEventCount = 0;
  for (const {
    monthOffset,
    position: [horizontal, vertical]
  } of STATUS_EDGE_EVENTS) {
    if (horizontal < 0 || horizontal >= 1 || vertical < 0 || vertical >= 1) continue;
    if (monthOffset < 0 || monthOffset >= monthCounts.length) skippedEventCount++;
    else monthCounts[monthOffset]++;
  }
  return {monthCounts, skippedEventCount};
}
