// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {expect, it} from 'vitest';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {
  CLOSEST_APPROACH_HIT_VALUE_WORDS,
  CLOSEST_APPROACH_HIT_WORDS,
  createClosestApproachPairsNode,
  createClosestApproachReduceNodes,
  type ClosestApproachShape
} from '../../../src/gpu-spatial-analysis/trajectory-encounters/closest-approach-kernels';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  adjacentTangencyHeights,
  rescaledNearMissFixture,
  scaledOverlapClockFixture
} from './extreme-interval-fixtures';

const pairShape: ClosestApproachShape = {
  rowCount: 5,
  trackCount: 2,
  cellSize: 32768,
  timeCellSize: 32768,
  entryCapacity: 2,
  hitCapacity: 1,
  pairCapacity: 1,
  isWordMode: false
};

function executePair(
  positionsData: number[],
  timestampsData: number[],
  radius = 1,
  wordBase?: bigint
) {
  const context = createKernelAuditContext('closest-interval');
  try {
    const {graph, view} = context;
    const shape = {...pairShape, isWordMode: wordBase !== undefined};
    recordWGSLKernelNodes(graph);
    const positions = view('float32x2', shape.rowCount);
    const timestamps = view(shape.isWordMode ? 'uint32x2' : 'float32', shape.rowCount);
    const distance = view('float32', 1);
    const sortedEntries = view('uint32', 2);
    const entryRecords = view('uint32', 8);
    const segmentRecords = view('uint32', 40);
    const state = view('uint32', 3);
    const hits = view('uint32', CLOSEST_APPROACH_HIT_WORDS);
    createClosestApproachPairsNode(graph, {
      id: 'pair',
      shape,
      sortedEntries,
      entryRecords,
      segmentRecords,
      positions,
      timestamps,
      distance,
      state,
      hits
    });
    const record = getWGSLKernelNodeRecord(graph, 'pair')!;
    // The executor cannot run atomic compare-exchange. Only one invocation can reserve a
    // slot in this two-entry fixture. Expand the scalar-weight mix for the interpreter too.
    const pairs = createWGSLKernelNode(graph, {
      id: 'single-reservation',
      operation: record.operation,
      invocationCount: record.invocationCount,
      bindings: record.bindings,
      body: record.body,
      declarations: record
        .declarations!.replace(
          'let slot = reserveTrajectoryCount();',
          'atomicStore(&state[stateOffset], 1u); let slot = 0u;'
        )
        .replace(
          'mix(getPosition(row), getPosition(row + 1u), fraction)',
          'getPosition(row) * (1.0 - fraction) + getPosition(row + 1u) * fraction'
        )
    });
    const memory = createCPUGraphMemory();
    memory.write(positions, Float32Array.from(positionsData));
    memory.write(
      timestamps,
      wordBase === undefined
        ? Float32Array.from(timestampsData)
        : getInt64TimeWords(BigInt64Array.from(timestampsData, time => wordBase + BigInt(time)))
    );
    memory.write(distance, Float32Array.of(radius));
    memory.write(sortedEntries, Uint32Array.of(0, 1));
    // The two overlapping segment boxes have their reference corner in cell (0,0,0).
    memory.write(entryRecords, Uint32Array.of(1, 0, 0, 0, 3, 0, 0, 0));
    const records = new Uint32Array(40);
    records[3 * 8 + 6] = 1;
    memory.write(segmentRecords, records);
    memory.write(state, Uint32Array.of(0, 2, 0));
    executeCommandNodesOnCPU([pairs], memory);
    const count = memory.readUint32(state)[0];
    if (count === 0) return {count, words: []};
    const sortedLow = view('uint32', 1);
    const sortedHigh = view('uint32', 1);
    const sortedValues = view('float32', CLOSEST_APPROACH_HIT_VALUE_WORDS);
    const runStarts = view('uint32', 1);
    const runCount = view('uint32', 1);
    const minimumDistances = view('float32', 1);
    const closestTimes = view('float32', 1);
    const firstTimes = view('float32', 1);
    const durations = view('float32', 1);
    memory.write(sortedValues, memory.readUint32(hits).subarray(2));
    memory.write(runCount, Uint32Array.of(1));
    executeCommandNodesOnCPU(
      createClosestApproachReduceNodes(graph, {
        id: 'reduce',
        shape,
        state,
        sortedLow,
        sortedHigh,
        sortedValues,
        runStarts,
        runCount,
        columns: {ids: view('uint32', 1), minimumDistances, closestTimes, firstTimes, durations}
      }),
      memory
    );
    return {
      count,
      words: [firstTimes, durations, closestTimes, minimumDistances].map(
        result => memory.readUint32(result)[0]
      )
    };
  } finally {
    context.device.destroy();
  }
}

function floatWords(...values: number[]): number[] {
  return Array.from(new Uint32Array(Float32Array.from(values).buffer));
}

it.each([
  {
    name: 'Y3 1: one-unit overlap with an overflowing partner span',
    positions: [0, 0, 0, 0, 0, 0, 0.5, 0, 0.5, 0],
    times: [0, 0, 1, -(2 ** 127), 2 ** 127],
    radius: 2,
    count: 1,
    words: [0, 0x3f800000, 0, 0x3f000000]
  },
  {
    name: 'Y3 2: near miss at a shared timestamp',
    positions: [0, 0, 0, 0, 0, 0, 1, 5 / 16384, 1, 5 / 16384],
    times: [0, 0, 1, 1, 2],
    radius: 1,
    count: 0,
    words: []
  },
  {
    name: 'Y3 2: near miss over a short interval',
    positions: [0, 0, 0, 0, 0, 0, 1, 5 / 16384, 1, 5 / 16384],
    times: [0, 0, 1, 1 - 2 ** -21, 2],
    radius: 1,
    count: 0,
    words: []
  },
  {
    name: 'Y3 3: distance one at the start of a long segment',
    positions: [0, 0, 0, 0, 0, 0, 1, 0, 2 ** 80, 0],
    times: [0, 0, 2 ** 80, 0, 2 ** 80],
    radius: 1,
    count: 1,
    words: [0, 0, 0, 0x3f800000]
  },
  {
    name: 'Y3 3: closest time halfway through tiny horizontal motion',
    positions: [0, 0, -(2 ** -80), 1, 2 ** -80, 1, 0, 0, 0, 0],
    times: [0, 0, 2 ** -80, -1, 2 ** -80],
    radius: 2,
    count: 1,
    words: [0, 0x17800000, 0x17000000, 0x3f800000]
  },
  {
    name: 'Y3 Missed 1: representable closest time near an interior root',
    positions: [0, 0, 0, 0, 0, 0, -(2 ** -61), 0, 2 ** 100, 0],
    times: [0, 0, 2 ** 100, 0, 2 ** 100],
    radius: 2 ** -61,
    count: 1,
    words: [0, 0x21800000, 0x21000000, 0]
  }
])('matches bed78b077 for $name', ({positions, times, radius, count, words}) => {
  expect(executePair(positions, times, radius)).toEqual({count, words});
});

it('preserves the encounter words under a large common spatial translation', () => {
  for (const stagger of [0, 1]) {
    const timestamps = [0, 0, 2048, -stagger, 2048 + stagger];
    const separation = 1024 + stagger;
    const executeCrossing = (origin: number) =>
      executePair(
        [0, origin, 0, origin, 0, origin, separation, origin, -separation, origin],
        timestamps
      );
    const untranslated = executeCrossing(0);
    expect(untranslated).toEqual({count: 1, words: floatWords(1023, 2, 1024, 0)});
    expect(executeCrossing(2 ** 100)).toEqual(untranslated);
    expect(executeCrossing(2 ** 126)).toEqual(untranslated);
  }
});

it('keeps a fully contained encounter across a common coordinate translation', () => {
  const origin = 2 ** 45;
  for (const span of [1, 2 ** 105]) {
    const {count, words} = executePair(
      [0, origin, 0, origin, 2 ** -26, origin, 1, origin, 1, origin],
      [0, 0, span, 0, span],
      2
    );
    expect(count).toBe(1);
    const [firstTime, duration, , minimumDistance] = words;
    expect([firstTime, duration, minimumDistance]).toEqual(floatWords(0, span, 1));
  }
});

it('rejects a staggered near miss while interpolating between fixes', () => {
  expect(executePair([0, 0, 0, 0, 0, 0, 0, 0, 0, 2], [0, 1, 2, 0, 4], 0.25)).toEqual({
    count: 0,
    words: []
  });
});

it('distinguishes adjacent source ticks and publishes the actual late overlap boundary', () => {
  const positions = new Array<number>(10).fill(0);
  const clock = 2 ** 25;
  for (const wordBase of [undefined, 2n ** 60n]) {
    expect(executePair(positions, [-clock, -clock, 0, 1, 2], 1, wordBase).count).toBe(0);
    expect(executePair(positions, [-clock, -clock, 4, 0, 1], 1, wordBase)).toEqual({
      count: 1,
      words: floatWords(clock, 1, clock, 0)
    });
    expect(executePair(positions, [0, 2, clock + 36, clock + 4, clock + 12], 1, wordBase)).toEqual({
      count: 1,
      words: floatWords(clock + 4, 8, clock + 4, 0)
    });
  }
});

it('uses the source overlap boundary even when the clock is scaled below one tick per unit', () => {
  const [low, high] = scaledOverlapClockFixture.tracks;
  expect(executePair(new Array<number>(10).fill(0), [...low.times, ...high.times])).toEqual({
    count: 1,
    words: floatWords(1 + 2 ** -23, 2 ** -21, 1 + 2 ** -23, 0)
  });
});

it('uses the five-tick overlap when the track-relative offsets are six ticks apart', () => {
  const positions = new Array<number>(10).fill(0);
  const start = 2 ** 24 + 1;
  const end = start + 5;
  const epoch = 2n ** 60n;
  expect(executePair(positions, [0, 0, end, start, end], 1, epoch)).toEqual({
    count: 1,
    words: floatWords(2 ** 24, 5, 2 ** 24, 0)
  });
  expect(executePair(positions, [start, start, end, 0, end], 1, epoch)).toEqual({
    count: 1,
    words: floatWords(0, 5, 0, 0)
  });
});

it('rejects the rescaled near miss even when both interpolated heights would round to 1024', () => {
  const [low, high] = rescaledNearMissFixture.tracks;
  expect(
    executePair(
      [...low.positions[0], ...low.positions.flat(), ...high.positions.flat()],
      [0, ...low.times, ...high.times],
      rescaledNearMissFixture.radius
    )
  ).toEqual({count: 0, words: []});
});

it('resolves a rounded discriminant on either side of exact tangency', () => {
  const [inside, tangent, outside] = adjacentTangencyHeights.map(height =>
    executePair([0, 0, 0, 0, 0, 0, 16, height, -16, height], [0, 0, 32, 0, 32])
  );
  expect(inside.count).toBe(1);
  const duration = new Float32Array(Uint32Array.of(inside.words[1]).buffer)[0];
  const height = adjacentTangencyHeights[0];
  expect(duration / (2 * Math.sqrt((1 - height) * (1 + height)))).toBeCloseTo(1, 5);
  expect(tangent).toEqual({count: 1, words: floatWords(16, 0, 16, 1)});
  expect(outside).toEqual({count: 0, words: []});
});

it('keeps closed-circle tangency on axis-aligned and diagonal segments', () => {
  expect(executePair([0, 0, 0, 0, 0, 0, 8192, 1, -8192, 1], [0, 0, 16384, 0, 16384])).toEqual({
    count: 1,
    words: floatWords(8192, 0, 8192, 1)
  });
  const length = 2 ** 20;
  const span = 2 * length;
  // The segment is parallel to (3, 4) and its midpoint (-4, 3) is exactly five units away.
  expect(
    executePair(
      [0, 0, 0, 0, 0, 0, 3 * length - 4, 4 * length + 3, -3 * length - 4, -4 * length + 3],
      [0, 0, span, 0, span],
      5
    )
  ).toEqual({count: 1, words: floatWords(length, 0, length, 5)});
});

it('preserves ordinary encounter output words including the track-relative rounding of duration', () => {
  const round = Math.fround;
  // The previous shader rounded each root again when publishing it relative to track start.
  const firstTime = round(8 + round(4 / 3));
  const duration = round(8 + round(8 / 3)) - firstTime;
  expect(executePair([0, 0, 0, 0, 0, 0, 3, 0, -3, 0], [0, 8, 12, 8, 12])).toEqual({
    count: 1,
    words: floatWords(firstTime, duration, 10, 0)
  });
  expect(executePair(new Array(10).fill(0), [0, 8, 12, 8, 12])).toEqual({
    count: 1,
    words: floatWords(8, 4, 8, 0)
  });
});

it('preserves ordinary duration words when a translated segment is evaluated at its own fixes', () => {
  const radius = 1 / 256;
  for (const origin of [0, 8192]) {
    expect(
      executePair(
        [origin, 0, origin, 0, origin, 0, origin + 3 * radius, 0, origin - 3 * radius, 0],
        [0, 0, 12, 8, 12],
        radius
      )
    ).toEqual({count: 1, words: floatWords(9.333333015441895, 1.333333969116211, 10, 0)});
  }
});

it('uses the whole stationary interval at the radius and rejects one outside it', () => {
  for (const wordBase of [undefined, 2n ** 60n]) {
    const times = [0, 8, 12, 8, 12];
    expect(executePair([0, 0, 0, 0, 0, 0, 1, 0, 1, 0], times, 1, wordBase)).toEqual({
      count: 1,
      words: floatWords(8, 4, 8, 1)
    });
    expect(executePair([0, 0, 0, 0, 0, 0, 2, 0, 2, 0], times, 1, wordBase).count).toBe(0);
    const height = 2 ** -13;
    expect(executePair([0, 0, 0, 0, 0, 0, 1, height, 1, height], times, 1, wordBase)).toEqual({
      count: 0,
      words: []
    });
  }
});

it('matches bed78b077 across 72 ordinary closest-approach cases', () => {
  const words: number[] = [];
  for (const positions of [
    [0, 0, 0, 0, 0, 0, 3, 0, -3, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
    [0, 0, 7.5, 4.5, 3, 2, 2, 6, 5, 0],
    [0, 0, 0.25, 2.75, 3, 2.75, -2, 5, 5, -1],
    [0, 0, 3, 0, 5, 3, -0.5, -1.25, 3.5, 6.75],
    [0, 0, 0, 0, 0, 0, 3, 3, 3, 3]
  ]) {
    for (const times of [
      [0, 8, 12, 8, 12],
      [0, 4, 12, 2, 7],
      [0, 2.5, 6.75, 3.25, 8.5]
    ]) {
      for (const radius of [0.75, 1, 2.5, 5]) {
        const result = executePair(positions, times, radius);
        words.push(result.count, ...result.words);
      }
    }
  }
  // Digest of the base pair counts and output words, serialized in little-endian order.
  const bytes = Buffer.alloc(words.length * 4);
  words.forEach((word, index) => bytes.writeUInt32LE(word, index * 4));
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(
    '93c338e29fec13ac8e0509de152a6d1342d779963a760308eb27d45c759d0a29'
  );
});
