// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeSpatialFixture, readIntegers} from '../spatial-test-utils';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

/** Allocates caller-owned output views with poisoned data and status. */
export function makeMeshOutput(
  fixture: SpatialFixture,
  capacity: number,
  normals = false,
  includeExtractionCellIndices = false
) {
  const positions = fixture.view('float32x3', new Float32Array(capacity * 9).fill(NaN));
  const normalRows = normals
    ? fixture.view('float32x3', new Float32Array(capacity * 9).fill(NaN))
    : undefined;
  const extractionCellIndices = includeExtractionCellIndices
    ? fixture.view('uint32', new Uint32Array(capacity).fill(0xffffffff))
    : undefined;
  const statusViews = {
    count: fixture.view('uint32', new Uint32Array([0xffffffff])),
    requiredCount: fixture.view('uint32', new Uint32Array([0xffffffff])),
    overflow: fixture.view('uint32', new Uint32Array([0xffffffff]))
  };
  return {
    positions,
    normalRows,
    extractionCellIndices,
    output: {
      positions: positions.view,
      normals: normalRows?.view,
      extractionCellIndices: extractionCellIndices?.view,
      status: {
        count: statusViews.count.view,
        requiredCount: statusViews.requiredCount.view,
        overflow: statusViews.overflow.view
      }
    },
    async readStatus() {
      const [[count], [requiredCount], [overflow]] = await Promise.all([
        readIntegers(statusViews.count.buffer),
        readIntegers(statusViews.requiredCount.buffer),
        readIntegers(statusViews.overflow.buffer)
      ]);
      return {count, requiredCount, overflow};
    }
  };
}
