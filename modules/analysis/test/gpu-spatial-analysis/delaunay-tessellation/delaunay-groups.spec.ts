// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getDelaunayMaximumTriangleCount,
  GPUDelaunayTessellation
} from '../../../src/gpu-spatial-analysis/delaunay-tessellation/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {checkLocallyDelaunay, mulberry32, toTriangleRows} from './delaunay-reference';
import {requireTestDevice} from '../../../src/testing/require-test-device';

type RunResult = {
  triangles: number[][];
  counts: number[];
  offsets: number[];
  converged: number[];
  invalid: number;
  duplicates: number;
};

/** Runs the tessellation with or without groups; without groups the group arrays are empty. */
async function runDelaunay(
  device: Device,
  coordinates: Float32Array,
  groupIds?: Uint32Array,
  groupCount = 0
): Promise<RunResult> {
  const graph = new GPUCommandGraph(device, {id: 'delaunay-groups'});
  const buffers: Buffer[] = [];
  const pointCount = coordinates.length / 2;
  const capacity = Math.max(getDelaunayMaximumTriangleCount(pointCount), 1);
  const positionsBuffer = createInputBuffer(device, coordinates);
  const triangleBuffer = createOutputBuffer(device, 3 * capacity);
  buffers.push(positionsBuffer, triangleBuffer);
  const output = (name: string, length: number) => {
    const buffer = createOutputBuffer(device, Math.max(length, 1));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', Math.max(length, 1))};
  };
  const count = output('count', 1);
  const requiredCount = output('required-count', 1);
  const overflow = output('overflow', 1);
  const invalidCount = output('invalid-count', 1);
  const duplicateCount = output('duplicate-count', 1);
  const groupViews = groupIds
    ? {
        counts: output('group-counts', groupCount),
        offsets: output('group-offsets', groupCount),
        converged: output('group-converged', groupCount)
      }
    : undefined;
  let groups: {ids: GraphDataView<'uint32'>; count: number} | undefined;
  if (groupIds) {
    const idsBuffer = createInputBuffer(device, groupIds);
    buffers.push(idsBuffer);
    groups = {
      ids: importGraphBuffer(graph, 'group-ids', idsBuffer, 'uint32', groupIds.length),
      count: groupCount
    };
  }
  graph.add(
    new GPUDelaunayTessellation({
      positions: importGraphBuffer(graph, 'positions', positionsBuffer, 'float32x2', pointCount),
      groups,
      output: {
        triangles: importGraphBuffer(graph, 'triangles', triangleBuffer, 'uint32x3', capacity),
        status: {
          count: count.view,
          requiredCount: requiredCount.view,
          overflow: overflow.view,
          invalidCount: invalidCount.view,
          duplicateCount: duplicateCount.view
        },
        groups: groupViews
          ? {
              triangleCounts: groupViews.counts.view,
              triangleOffsets: groupViews.offsets.view,
              status: {converged: groupViews.converged.view}
            }
          : undefined
      }
    })
  );
  const compiled = graph.compile();
  submitGraph(device, compiled, undefined);
  const written = (await readUint32(count.buffer, 1))[0];
  const result: RunResult = {
    triangles: toTriangleRows(await readUint32(triangleBuffer, 3 * written)),
    counts: groupViews ? Array.from(await readUint32(groupViews.counts.buffer, groupCount)) : [],
    offsets: groupViews ? Array.from(await readUint32(groupViews.offsets.buffer, groupCount)) : [],
    converged: groupViews
      ? Array.from(await readUint32(groupViews.converged.buffer, groupCount))
      : [],
    invalid: (await readUint32(invalidCount.buffer, 1))[0],
    duplicates: (await readUint32(duplicateCount.buffer, 1))[0]
  };
  compiled.destroy();
  for (const buffer of buffers) {
    buffer.destroy();
  }
  return result;
}

function canonicalSet(rows: readonly (readonly number[])[]): string[] {
  return rows.map(row => [...row].sort((a, b) => a - b).join(',')).sort();
}

/** Four interleaved groups of random points, plus a group of two points and a stray label. */
function createGroupedFixture() {
  const random = mulberry32(2024);
  const coordinates: number[] = [];
  const groupIds: number[] = [];
  for (let row = 0; row < 120; row++) {
    coordinates.push(Math.fround(random() * 10), Math.fround(random() * 10));
    groupIds.push(row % 4);
  }
  // Group 4 has two points (no triangle). Row 122 has a label outside every group.
  coordinates.push(1, 1, 2, 2, 5, 5);
  groupIds.push(4, 4, 99);
  // The same coordinates in two groups are not duplicates of each other.
  coordinates.push(3, 3, 3, 3);
  groupIds.push(0, 1);
  return {coordinates: Float32Array.from(coordinates), groupIds: Uint32Array.from(groupIds)};
}

it('GPUDelaunayTessellation groups equal independent per-group triangulations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {coordinates, groupIds} = createGroupedFixture();
  const groupCount = 5;
  const grouped = await runDelaunay(device, coordinates, groupIds, groupCount);
  expect(grouped.invalid).toBe(0);
  expect(grouped.converged).toEqual([1, 1, 1, 1, 1]);
  expect(grouped.counts.reduce((sum, value) => sum + value, 0)).toBe(grouped.triangles.length);
  expect(grouped.offsets[0]).toBe(0);
  for (let group = 0; group < groupCount; group++) {
    const rows = Array.from({length: groupIds.length}, (_, row) => row).filter(
      row => groupIds[row] === group
    );
    const groupCoordinates = Float32Array.from(
      rows.flatMap(row => [coordinates[2 * row], coordinates[2 * row + 1]])
    );
    const alone = await runDelaunay(device, groupCoordinates);
    // Alone, rows are local indices into `rows`.
    const expected = canonicalSet(alone.triangles.map(triangle => triangle.map(v => rows[v])));
    const slice = grouped.triangles.slice(
      grouped.offsets[group],
      grouped.offsets[group] + grouped.counts[group]
    );
    expect(canonicalSet(slice), `group ${group}`).toEqual(expected);
    // Every triangle uses only rows of its group and is locally Delaunay among them.
    for (const triangle of slice) {
      for (const vertex of triangle) {
        expect(groupIds[vertex]).toBe(group);
      }
    }
    if (slice.length) {
      const local = slice.map(triangle => triangle.map(vertex => rows.indexOf(vertex)));
      expect(checkLocallyDelaunay(groupCoordinates, local).circleViolations).toBe(0);
    }
  }
  // Packed order: group-major with ascending canonical rows inside each group.
  expect(grouped.triangles.length).toBeGreaterThan(100);
});

it('GPUDelaunayTessellation invalidates only the group with a non-finite site', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {coordinates, groupIds} = createGroupedFixture();
  const broken = Float32Array.from(coordinates);
  broken[2 * 1] = NaN; // a member of group 1
  const clean = await runDelaunay(device, coordinates, groupIds, 5);
  const grouped = await runDelaunay(device, broken, groupIds, 5);
  expect(grouped.converged).toEqual([1, 0, 1, 1, 1]);
  expect(grouped.counts[1]).toBe(0);
  for (const group of [0, 2, 3, 4]) {
    expect(
      canonicalSet(
        grouped.triangles.slice(
          grouped.offsets[group],
          grouped.offsets[group] + grouped.counts[group]
        )
      )
    ).toEqual(
      canonicalSet(
        clean.triangles.slice(clean.offsets[group], clean.offsets[group] + clean.counts[group])
      )
    );
  }
});

it('grouped Delaunay excludes leading, inter-group and trailing garbage from sites and exponent ranges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const coordinates = Float32Array.of(0, 0, 3, 0, 2, 2, 0, 2, 10, 0, 13, 0, 12, 2, 10, 2);
  const groupIds = Uint32Array.of(0, 0, 0, 0, 1, 1, 1, 1);
  const reference = await runDelaunay(device, coordinates, groupIds, 3);
  // Each trapezoid has the unique diagonal from its first to its third vertex: the fourth
  // point is strictly outside the circumcircle of (first, second, third).
  expect(canonicalSet(reference.triangles)).toEqual(
    canonicalSet([
      [0, 1, 2],
      [0, 2, 3],
      [4, 5, 6],
      [4, 6, 7]
    ])
  );
  expect(reference.counts).toEqual([2, 2, 0]);
  expect(reference.converged).toEqual([1, 1, 1]);
  expect(reference.invalid).toBe(0);
  expect(reference.duplicates).toBe(0);
  // 2^-100 would make the exponent span uncertifiable if included. A duplicate of a real
  // site also checks that excluded rows cannot steal ownership. Group 2 deliberately stays empty.
  for (const value of [Number.NaN, 3e30, 2 ** -100]) {
    const padded: number[] = [value, value, 0, 0];
    const labels = [0xffffffff, 99];
    const originalRows = [-1, -1];
    for (let row = 0; row < groupIds.length; row++) {
      if (row === 4) {
        padded.push(value, value, 0, 0);
        labels.push(99, 0xffffffff);
        originalRows.push(-1, -1);
      }
      padded.push(coordinates[2 * row], coordinates[2 * row + 1]);
      labels.push(groupIds[row]);
      originalRows.push(row);
    }
    padded.push(value, value, 0, 0);
    labels.push(0xffffffff, 99);
    const result = await runDelaunay(
      device,
      Float32Array.from(padded),
      Uint32Array.from(labels),
      3
    );
    expect(
      canonicalSet(result.triangles.map(triangle => triangle.map(row => originalRows[row])))
    ).toEqual(canonicalSet(reference.triangles));
    expect({...result, triangles: []}).toEqual({...reference, triangles: []});
    for (const triangle of result.triangles) {
      expect(triangle.every(row => originalRows[row] >= 0)).toBe(true);
    }
  }
}, 120000);

it('GPUDelaunayTessellation keeps group-heavy scratch on the parallel route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const coordinates = new Float32Array(200);
  coordinates.set([0, 0, 2, 0, 0, 2]);
  // 3 distinct sites and 97 duplicates in group 0 give one triangle; 3999 groups are empty.
  // 2*100 + 4000 + 7 = 4207 scratch slots exceeds the serial triangle bound 4104.
  const result = await runDelaunay(device, coordinates, new Uint32Array(100), 4000);
  expect(result.triangles).toEqual([[0, 1, 2]]);
  expect(result.duplicates).toBe(97);
  expect(result.invalid).toBe(0);
  expect(result.counts).toEqual([1, ...new Array(3999).fill(0)]);
  expect(result.offsets).toEqual([0, ...new Array(3999).fill(1)]);
  expect(result.converged).toEqual(new Array(4000).fill(1));
});
