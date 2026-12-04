// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {RunBuffer} from '../../../../website/src/gpu/runs/define-run';
import {readBreachChannels} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/terrain-breach';
import {readStreamNetworkDisplay} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/terrain-stream-network';
import type {RunRead} from '../../../../website/src/gpu/runs/run-readbacks';
import {
  BREACH_INPUTS,
  BREACH_MAXIMUM_STEPS,
  BREACH_REPLAYS,
  referenceBreachChannels,
  referenceStreamDisplay,
  STREAM_REPLAYS,
  STREAM_VERTEX_CAPACITY
} from './terrain-display-readbacks-reference';

function makeReadFixture() {
  const storage = new Map<RunBuffer['buffer'], Uint32Array>();
  const requests: {buffer: RunBuffer['buffer']; byteOffset: number; byteLength?: number}[] = [];
  const read: RunRead = async ({buffer}, byteOffset = 0, byteLength) => {
    requests.push({buffer, byteOffset, byteLength});
    const parent = storage.get(buffer)!;
    const words = new Uint8Array(parent.buffer, parent.byteOffset, parent.byteLength);
    const end = byteLength === undefined ? words.length : byteOffset + byteLength;
    const slice = words.subarray(byteOffset, end);
    // The returned byte view has its own nonzero offset, independent of the source view's offset.
    const result = new Uint8Array(slice.length + 8).fill(0xff);
    result.set(slice, 4);
    return result.subarray(4, 4 + slice.length);
  };
  const source = (id: string, prefixLength: number, values: number[]) => {
    const parent = Uint32Array.of(...Array<number>(prefixLength).fill(0xffffffff), ...values, 17);
    const buffer = {byteLength: parent.byteLength} as RunBuffer['buffer'];
    storage.set(buffer, parent);
    const output = {
      id,
      buffer,
      view: {byteOffset: prefixLength * 4, length: values.length, rowByteLength: 4}
    } as RunBuffer<'uint32'>;
    return {output, replace: (words: number[]) => parent.set(words, prefixLength)};
  };
  return {source, read, requests};
}

test('breach display reads both view ranges together and follows live lengths across replay', async () => {
  const {source, read, requests} = makeReadFixture();
  const pathCells = source('path-cells', 2, [2, 1, 0, 4, 6, 7, 5, 4]);
  const pathLengths = source('path-lengths', 1, [3, 2]);
  for (const {name, paths} of BREACH_REPLAYS) {
    requests.length = 0;
    if (name === 'redirected') pathCells.replace([2, 1, 0, 4, 6, 5, 5, 4]);
    // Keep the old path cells even when the current lengths shrink to zero.
    pathLengths.replace(paths.map(path => path.length));
    const display = readBreachChannels({
      inputs: BREACH_INPUTS,
      outputs: {pathCells: pathCells.output, pathLengths: pathLengths.output},
      values: {maximumSteps: BREACH_MAXIMUM_STEPS},
      read
    });
    expect(requests, name).toEqual([
      {buffer: pathCells.output.buffer, byteOffset: 8, byteLength: 32},
      {buffer: pathLengths.output.buffer, byteOffset: 4, byteLength: 8}
    ]);
    expect(await display, name).toEqual(referenceBreachChannels(paths));
  }
});

test('breach display handles a graph with no pit rows', async () => {
  const {source, read, requests} = makeReadFixture();
  const pathCells = source('path-cells', 1, []).output;
  const pathLengths = source('path-lengths', 2, []).output;
  const display = await readBreachChannels({
    inputs: {...BREACH_INPUTS, pitCells: new Uint32Array(0)},
    outputs: {pathCells, pathLengths},
    values: {maximumSteps: BREACH_MAXIMUM_STEPS},
    read
  });
  expect(requests.map(({byteOffset, byteLength}) => [byteOffset, byteLength])).toEqual([
    [4, 0],
    [8, 0]
  ]);
  expect(display).toEqual(referenceBreachChannels([]));
});

test('stream display reads both view ranges together and retains reach IDs without bridging reaches', async () => {
  const {source, read, requests} = makeReadFixture();
  const vertexOffsets = source('vertex-offsets', 1, [0, 3, 6, 8, 19]);
  const reachCount = source('reach-count', 3, [3]);
  for (const {name, reachVertexCounts} of STREAM_REPLAYS) {
    requests.length = 0;
    // Rewrite the live boundary on the shorter replay and leave old end offsets in the tail.
    if (name === 'shortened') vertexOffsets.replace([0, 2, 4]);
    reachCount.replace([reachVertexCounts.length]);
    const display = readStreamNetworkDisplay({
      outputs: {
        vertexOffsets: vertexOffsets.output,
        reachCount: reachCount.output,
        positions: {length: STREAM_VERTEX_CAPACITY}
      },
      read
    });
    expect(requests, name).toEqual([
      {buffer: vertexOffsets.output.buffer, byteOffset: 4, byteLength: 20},
      {buffer: reachCount.output.buffer, byteOffset: 12, byteLength: 4}
    ]);
    expect(await display, name).toEqual(referenceStreamDisplay(reachVertexCounts));
  }
});
