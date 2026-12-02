// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUTerrainStreamNetwork} from '../../../src/gpu-terrain/hydrology/gpu-terrain-stream-network';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createTerrainReviewFixture} from '../terrain-processing/terrain-review-fixture';

it('tree-sums a long stream before and after splitting it at a confluence (R07 F2)', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, input, output, run, submit, destroy} = createTerrainReviewFixture(device);
  const width = 16_385;
  const junctionCell = 7_801;
  const donorCell = width + junctionCell;
  const edgeLength = 0.1;
  const directions = new Uint32Array(width * 2).fill(1, 0, width - 1);
  directions[donorCell] = 64;
  const streamMask = new Uint32Array(width * 2).fill(1, 0, width);
  const streams = input('uint32', streamMask);
  const sources = output('uint32', 3);
  const targets = output('uint32', 3);
  const lengths = output('float32', 3);
  const offsets = output('uint32', 4);
  const reachCount = output('uint32', 1);
  const vertexCount = output('uint32', 1);
  const overflow = output('uint32', 1);
  const unresolvedCount = output('uint32', 1);
  const positionStorage = output('float32', 2 * (width + 3));
  graph.add(
    new GPUTerrainStreamNetwork({
      grid: {
        width,
        height: 2,
        affine: [edgeLength, 0, 0, 0, 0.25, 0],
        pixelInterpretation: 'area'
      },
      flowDirections: input('uint32', directions).view,
      streams: streams.view,
      output: {
        sourceCells: sources.view,
        targetCells: targets.view,
        lengths: lengths.view,
        vertexOffsets: offsets.view,
        positions: graph.createDataView(positionStorage.view.buffer, {
          format: 'float32x2',
          length: width + 3
        }),
        reachCount: reachCount.view,
        vertexCount: vertexCount.view,
        status: {overflow: overflow.view},
        unresolvedCount: unresolvedCount.view
      }
    })
  );

  const expectTreeLength = (actual: number, edgeCount: number) => {
    const expected = edgeCount * edgeLength;
    // Float32 edge evaluation plus at most 15 additions on each tree path.
    const tolerance = expected * 2e-6;
    let serial = 0;
    for (let edge = 0; edge < edgeCount; edge++) {
      serial = Math.fround(serial + Math.fround(edgeLength));
    }
    expect(Math.abs(serial - expected)).toBeGreaterThan(tolerance);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  };

  const compiled = run();
  try {
    expect(await reachCount.read()).toEqual([1]);
    expect(await vertexCount.read()).toEqual([width]);
    expect(await overflow.read()).toEqual([0]);
    expect(await unresolvedCount.read()).toEqual([0]);
    expect((await sources.read())[0]).toBe(0);
    expect((await targets.read())[0]).toBe(width - 1);
    expectTreeLength((await lengths.read())[0], width - 1);

    // Activate the northbound donor on the same graph. Only the incoming reaches end at the junction.
    streamMask[donorCell] = 1;
    streams.buffer.write(streamMask);
    submit(compiled);
    expect(await reachCount.read()).toEqual([3]);
    expect(await vertexCount.read()).toEqual([width + 3]);
    expect(await overflow.read()).toEqual([0]);
    expect(await unresolvedCount.read()).toEqual([0]);
    expect(await sources.read()).toEqual([0, junctionCell, donorCell]);
    expect(await targets.read()).toEqual([junctionCell, width - 1, junctionCell]);
    expect(await offsets.read()).toEqual([0, junctionCell + 1, width + 1, width + 3]);
    const [upstreamLength, downstreamLength, donorLength] = await lengths.read();
    expectTreeLength(upstreamLength, junctionCell);
    expectTreeLength(downstreamLength, width - 1 - junctionCell);
    expect(donorLength).toBe(0.25);
  } finally {
    compiled.destroy();
    destroy();
  }
});
