// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUNestedEmptySpaceSkipTraversal} from '../../../src/raster-analysis/empty-space-skip/nested-empty-space-skip/gpu-nested-empty-space-skip-traversal';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  createNestedSkipScene,
  traceNestedSkipDenseReference
} from './nested-empty-space-skip-reference';

const MISSING = 0xffffffff;
const GUARD = 0xface1234;

type Scene = ReturnType<typeof createNestedSkipScene>;
type Replay = (updates?: {bricks?: Uint32Array; brickCells?: Uint32Array}) => Promise<number[][][]>;
type Query = {id: string; maximumIterations?: number; tagOnly?: boolean};

async function withNestedSkip(
  scene: Scene,
  queries: readonly Query[],
  check: (submit: Replay) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const ownedBuffers: Buffer[] = [];
  const allocate = (create: () => Buffer): Buffer => {
    const buffer = create();
    ownedBuffers.push(buffer);
    return buffer;
  };
  const padded = (values: ArrayLike<number>) => {
    const words = new Uint32Array(values.length + 2).fill(GUARD);
    words.set(values, 1);
    return words;
  };
  const makeView = <Format extends 'uint32' | 'sint32x3' | 'uint32x2' | 'uint32x4'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset: 4});
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const {dimensions, bricks, brickCells, rays} = scene;
    const brickBuffer = allocate(() => createInputBuffer(device, padded(bricks)));
    const cellBuffer = allocate(() => createInputBuffer(device, padded(brickCells)));
    const startBuffer = allocate(() =>
      createInputBuffer(device, padded(rays.flatMap(ray => ray[0])))
    );
    const endBuffer = allocate(() =>
      createInputBuffer(device, padded(rays.flatMap(ray => ray[1])))
    );
    const brickView = makeView('bricks', brickBuffer, 'uint32x2', bricks.length / 2);
    const cellView = makeView('atlas', cellBuffer, 'uint32', brickCells.length);
    const rayStarts = makeView('starts', startBuffer, 'sint32x3', rays.length);
    const rayEnds = makeView('ends', endBuffer, 'sint32x3', rays.length);
    const outputs = queries.map(({id, maximumIterations, tagOnly}) => {
      const buffer = allocate(() => createOutputBuffer(device, 4 * rays.length + 2));
      buffer.write(new Uint32Array(4 * rays.length + 2).fill(GUARD));
      const hits = makeView(`${id}-hits`, buffer, 'uint32x4', rays.length);
      graph.add(
        new GPUNestedEmptySpaceSkipTraversal({
          id,
          input: {dimensions, bricks: brickView, brickCells: tagOnly ? undefined : cellView},
          rayStarts,
          rayEnds,
          maximumIterations,
          output: {hits}
        })
      );
      return buffer;
    });
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    await check(async (updates = {}) => {
      if (updates.bricks) brickBuffer.write(updates.bricks, 4);
      if (updates.brickCells) cellBuffer.write(updates.brickCells, 4);
      submitGraph(device, compiledGraph);
      const frames = await Promise.all(outputs.map(buffer => readUint32(buffer)));
      return frames.map(frame => {
        expect(frame[0]).toBe(GUARD);
        expect(frame.at(-1)).toBe(GUARD);
        return rays.map((_, index) => frame.slice(1 + 4 * index, 1 + 4 * (index + 1)));
      });
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of ownedBuffers) buffer.destroy();
    }
  }
}

function expectDenseReference(scene: Scene, frame: number[][], known: Uint32Array): void {
  for (const [index, ray] of scene.rays.entries()) {
    const oracle = traceNestedSkipDenseReference(scene.occupied, known, ray);
    const [cellIndex, iterationCount, complete, iterationLimitReached] = frame[index];
    expect(
      [cellIndex, complete, iterationLimitReached],
      `first-hit words for ray ${index}`
    ).toEqual([oracle[0], oracle[2], oracle[3]]);
    expect(iterationCount, `terminal intervals for ray ${index}`).toBeLessThanOrEqual(oracle[1]);
  }
}

it('matches dense DDA at brick, voxel, and segment boundaries', async () => {
  const scene = createNestedSkipScene();
  const queries = [
    {id: 'ordinary'},
    {id: 'zero-budget', maximumIterations: 0},
    {id: 'two-visits', maximumIterations: 2},
    {id: 'no-atlas', tagOnly: true}
  ];
  await withNestedSkip(scene, queries, async submit => {
    const [full, zeroBudget, twoVisits, tagOnly] = await submit();
    expectDenseReference(scene, full, scene.known);
    expect(full.map(hit => hit[1])).toEqual([5, 1, 2, 1, 2, 3, 2, 1, 0, 4, 1, 1, 2, 0, 6, 5, 3]);
    for (const [index, hit] of zeroBudget.entries()) {
      const expected = full[index][1] === 0 ? full[index] : [MISSING, 0, 0, 1];
      expect(hit, `zero budget for ray ${index}`).toEqual(expected);
    }
    expect(twoVisits[0]).toEqual([MISSING, 2, 0, 1]);
    expect(twoVisits[2]).toEqual([1256, 2, 1, 0]);
    expect(twoVisits[12]).toEqual([MISSING, 2, 1, 0]);
    expect(tagOnly[0]).toEqual([MISSING, 2, 0, 0]);
    expect(tagOnly[3]).toEqual(full[3]);

    const [partial, , partialBudget] = await submit({
      bricks: scene.partialBricks,
      brickCells: scene.partialBrickCells
    });
    expectDenseReference(scene, partial, scene.partialKnown);
    expect(partial[0]).toEqual([MISSING, 3, 0, 0]);
    expect(partial[1]).toEqual(full[1]);
    expect(partial[2]).toEqual(full[2]);
    expect(partial[5]).toEqual([MISSING, 2, 0, 0]);
    expect(partialBudget[5]).toEqual(partial[5]);
    expect(partial[16]).toEqual([MISSING, 2, 0, 0]);

    const [restored] = await submit({bricks: scene.bricks, brickCells: scene.brickCells});
    expect(restored).toEqual(full);
  });
});

it('withholds certification for malformed records without affecting untouched bricks', async () => {
  const scene = createNestedSkipScene();
  const upperHalfOfRowNine = [2688, 128, 128] as const;
  const rays: Scene['rays'] = [...scene.rays, [upperHalfOfRowNine, upperHalfOfRowNine]];
  await withNestedSkip({...scene, rays}, [{id: 'malformed'}], async submit => {
    const badRoot = scene.bricks.slice();
    badRoot[1] = 2; // An in-bounds but misaligned first child.
    const [invalidRoot] = await submit({bricks: badRoot});
    expect(invalidRoot[0]).toEqual([MISSING, 1, 0, 0]);
    expect(invalidRoot[8]).toEqual([MISSING, 0, 1, 0]);

    const badLeafRecords = scene.bricks.slice();
    badLeafRecords[2 * 9 + 1] = 9; // One available word for a four-word brick.
    badLeafRecords.set([2, 25], 2 * 25); // Branch at unit size, also a self-link.
    const [invalidLeaves] = await submit({bricks: badLeafRecords});
    expect(invalidLeaves[0]).toEqual([MISSING, 2, 0, 0]);
    expect(invalidLeaves[1]).toEqual([168, 1, 1, 0]);
    expect(invalidLeaves[2]).toEqual([1256, 2, 1, 0]);
    // Restore the other leaf so the deep ray can reach the malformed unit record.
    badLeafRecords[2 * 9 + 1] = scene.bricks[2 * 9 + 1];
    const [invalidUnit] = await submit({bricks: badLeafRecords});
    expect(invalidUnit[6]).toEqual([MISSING, 2, 0, 0]);

    const selfLink = scene.bricks.slice();
    selfLink.set([2, 9], 2 * 9);
    const [invalidLink] = await submit({bricks: selfLink});
    // Row 9 spans four cells per axis. Following the in-range self-link would route
    // this stationary ray to row 10, where atlas slot zero would certify a miss.
    expect(invalidLink.at(-1)).toEqual([MISSING, 1, 0, 0]);

    const reservedCell = scene.brickCells.slice();
    reservedCell[3] |= 3 << 10; // Reserved two-bit state in the same slot as the residency hole.
    const [invalidCell] = await submit({bricks: scene.bricks, brickCells: reservedCell});
    expect(invalidCell[0]).toEqual([MISSING, 3, 0, 0]);
    expect(invalidCell[1]).toEqual([168, 1, 1, 0]);
  });
});
