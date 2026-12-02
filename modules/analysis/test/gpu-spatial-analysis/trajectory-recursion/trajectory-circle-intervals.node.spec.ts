// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {expect, it} from 'vitest';
import {GPUTrajectoryRecursions} from '../../../src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function executeRecursionWords(positionsData: number[], timestampsData: number[], radius = 1) {
  const context = createKernelAuditContext('recursion-interval');
  try {
    const {graph, view} = context;
    const rowCount = timestampsData.length;
    const positions = view('float32x2', rowCount);
    const timestamps = view('float32', rowCount);
    const trackOffsets = view('uint32', 2);
    const radii = view('float32', 1);
    const revisits = view('uint32', rowCount);
    const residenceTimes = view('float32', rowCount);
    const firstPassageTimes = view('float32', rowCount);
    const firstPassageCensored = view('uint32', rowCount);
    const nodes = new GPUTrajectoryRecursions({
      positions,
      timestamps,
      trackOffsets,
      radii,
      output: {revisits, residenceTimes, firstPassageTimes, firstPassageCensored}
    }).getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    memory.write(positions, Float32Array.from(positionsData));
    memory.write(timestamps, Float32Array.from(timestampsData));
    memory.write(trackOffsets, Uint32Array.of(0, rowCount));
    memory.write(radii, Float32Array.of(radius));
    executeCommandNodesOnCPU(nodes, memory);
    return [revisits, residenceTimes, firstPassageTimes, firstPassageCensored].map(result =>
      Array.from(memory.readUint32(result))
    );
  } finally {
    context.device.destroy();
  }
}

function executeRecursions(positions: number[], timestamps: number[], radius = 1) {
  return executeRecursionWords(positions, timestamps, radius).map(words => words[0]);
}

function floatWord(value: number): number {
  return new Uint32Array(Float32Array.of(value).buffer)[0];
}

it('preserves residence words under a large common spatial translation', () => {
  const timestamps = [0, 1024, 3072];
  const executeCrossing = (origin: number) =>
    executeRecursions([0, origin, 1024, origin, -1024, origin], timestamps);
  const untranslated = executeCrossing(0);
  expect(untranslated).toEqual([1, floatWord(3), floatWord(1), 0]);
  expect(executeCrossing(2 ** 100)).toEqual(untranslated);
  expect(executeCrossing(2 ** 126)).toEqual(untranslated);
});

it('counts the full duration of two contained segments after translation', () => {
  for (const origin of [0, 2 ** 126]) {
    expect(executeRecursions([1, origin, 0, origin, 2 ** -26, origin], [0, 1, 2], 2)).toEqual([
      0,
      floatWord(2),
      floatWord(2),
      1
    ]);
  }
});

it('counts exact tangency as a visit with no residence', () => {
  // Both tracks first leave the focal circle along the same vertical ray.
  expect(executeRecursions([0, 0, 0, 1, 8192, 1, -8192, 1], [0, 1, 8193, 24577])).toEqual([
    1,
    floatWord(1),
    floatWord(1),
    0
  ]);
});

it('preserves ordinary recursion output words and stationary intervals', () => {
  const round = Math.fround;
  const firstExit = round(1 / 3);
  const reentry = round(2 / 3);
  const residence = round(round(firstExit * 2) + round(round(1 - reentry) * 3));
  expect(executeRecursions([0, 0, 3, 0, 0, 0], [0, 2, 5])).toEqual([
    1,
    floatWord(residence),
    floatWord(round(firstExit * 2)),
    0
  ]);
  expect(executeRecursions([0, 0, 0, 0], [0, 3])).toEqual([0, floatWord(3), floatWord(3), 1]);
  expect(executeRecursions([0, 0, 2, 0, 2, 0], [0, 2, 3])).toEqual([
    0,
    floatWord(1),
    floatWord(1),
    0
  ]);
});

it('matches bed78b077 on every output row of 18 ordinary recursion tracks', () => {
  const words: number[] = [];
  for (const positions of [
    [0, 0, 3, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 2, 0, 2, 0],
    [0, 0, 3, 4, -2, 1],
    [0, 0, -2, -3, 3, 2],
    [7.5, 3.5, 1.5, 2.5, 1.5, 3.75]
  ]) {
    for (const times of [
      [0, 2, 5],
      [2, 2.5, 13],
      [-3, 0.125, 14.5]
    ]) {
      words.push(...executeRecursionWords(positions, times).flat());
    }
  }
  // Digest of the four base output columns, serialized in little-endian order.
  const bytes = Buffer.alloc(words.length * 4);
  words.forEach((word, index) => bytes.writeUInt32LE(word, index * 4));
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(
    '7bedc48b6a4891e34de4ee62c23a22bf51b7834e3c8696c6070896603e5823e3'
  );
});
