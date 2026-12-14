// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterOccupancyFrontiersParameterValues,
  GPURasterOccupancyFrontiers,
  type GPURasterOccupancyFrontiersOutput,
  type GPURasterOccupancyFrontiersProps
} from '../../../src/raster-analysis/connected-components/frontiers/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  scoreFrontiersOnCPU,
  type GainScene,
  type Sensor
} from './occupancy-frontier-information-gain-oracle';
import {
  createFrontierTestOutput,
  enumerateFrontiers,
  frontierGrid,
  frontierScene
} from './occupancy-frontiers-oracle';

const MISSING = 0xffffffff;
const CANARY = 0xbeefabcd;
const PREFIX_WORDS = 2;
const PREFIX_BYTES = PREFIX_WORDS * Uint32Array.BYTES_PER_ELEMENT;

type FixtureOptions = {
  capacity: number;
  connectivity?: 4 | 8;
  maximumIterations?: number;
  parameterizedNoData?: boolean;
};

function createGainFixture(
  device: Device,
  scene: GainScene,
  sensor: Sensor,
  options: FixtureOptions
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const allocatedBuffers: Buffer[] = [];
  const {capacity, connectivity = 4, maximumIterations, parameterizedNoData} = options;
  const {width, height, occupancy, validity, noDataValue, sourceIds} = scene;
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'sint32x2'>(
    format: Format,
    length: number
  ) => {
    const wordCount = length * (format === 'sint32x2' ? 2 : 1) + PREFIX_WORDS + 2;
    const buffer = createOutputBuffer(device, wordCount);
    allocatedBuffers.push(buffer);
    buffer.write(new Uint32Array(wordCount).fill(CANARY));
    const backing = importGraphBuffer(graph, `gain-view-${serial++}`, buffer, format);
    const sliced = graph.createDataView(backing.buffer, {format, length, byteOffset: PREFIX_BYTES});
    buffers.set(sliced, buffer);
    return sliced;
  };
  const write = (destination: GraphDataView, values: Uint32Array | Int32Array) =>
    buffers.get(destination)!.write(values, destination.byteOffset);
  const read = async (source: GraphDataView<'uint32'>, length = source.length) =>
    (await readUint32(buffers.get(source)!)).slice(PREFIX_WORDS, PREFIX_WORDS + length);
  const uintView = (length: number) => view('uint32', length);
  const destroyBuffers = () => {
    for (const buffer of allocatedBuffers) buffer.destroy();
  };

  async function readFrontiers(result: GPURasterOccupancyFrontiersOutput) {
    const {frontiers} = result;
    const status = Object.fromEntries(
      await Promise.all(
        Object.entries(frontiers.status).map(async ([name, scalar]) => [
          name,
          (await read(scalar))[0]
        ])
      )
    );
    const [ids, cellCount, sourceIds, labels, validity] = await Promise.all([
      read(frontiers.ids, status['count']),
      read(frontiers.cellCount, status['count']),
      read(frontiers.sourceIds, status['count']),
      read(result.labels),
      read(result.validity)
    ]);
    return {status, ids, cellCount, sourceIds, labels, validity};
  }

  try {
    const observed = validity && uintView(validity.length);
    const source = sourceIds && uintView(sourceIds.length);
    const input: GPURasterOccupancyFrontiersProps['input'] =
      occupancy instanceof Int32Array
        ? {
            id: 'gain-occupancy',
            format: 'sint32',
            storage: {kind: 'buffer', values: view('sint32', occupancy.length)},
            validity: observed,
            noDataValue
          }
        : {
            id: 'gain-occupancy',
            format: 'uint32',
            storage: {kind: 'buffer', values: uintView(occupancy.length)},
            validity: observed,
            noDataValue
          };
    const parameters = parameterizedNoData
      ? uintView(getGPURasterOccupancyFrontiersParameterValues(noDataValue).length)
      : undefined;
    const rayOffsets = view('sint32x2', sensor.rayOffsets.length);
    const output = createFrontierTestOutput(uintView, occupancy.length, capacity);
    const baseline = createFrontierTestOutput(uintView, occupancy.length, capacity);
    const informationGain = {
      visibleUnknownCellCount: uintView(capacity),
      bestRepresentative: uintView(1),
      status: {complete: uintView(1), invalidCount: uintView(1)}
    };
    const props = {
      grid: frontierGrid(width, height),
      input,
      sourceIds: source,
      parameters,
      connectivity,
      maximumIterations
    };
    graph.add(new GPURasterOccupancyFrontiers({...props, id: 'baseline', output: baseline}));
    graph.add(
      new GPURasterOccupancyFrontiers({
        ...props,
        id: 'scored',
        informationGain: {
          rayOffsets,
          maximumRayOffset: sensor.maximumRayOffset,
          sensorRule: sensor.sensorRule
        },
        output: {...output, informationGain}
      })
    );
    const compiled = graph.compile();

    return {
      async run(frame = scene, frameSensor = sensor) {
        write(input.storage.values, frame.occupancy);
        if (observed && frame.validity) write(observed, frame.validity);
        if (source && frame.sourceIds) write(source, frame.sourceIds);
        if (parameters)
          write(parameters, getGPURasterOccupancyFrontiersParameterValues(frame.noDataValue));
        write(rayOffsets, Int32Array.from(frameSensor.rayOffsets.flat()));
        submitGraph(device, compiled);
        const [frontiers, unscored, rawScores, bestRepresentative, complete, invalidCount] =
          await Promise.all([
            readFrontiers(output),
            readFrontiers(baseline),
            readUint32(buffers.get(informationGain.visibleUnknownCellCount)!),
            read(informationGain.bestRepresentative),
            read(informationGain.status.complete),
            read(informationGain.status.invalidCount)
          ]);
        expect(frontiers).toEqual(unscored);
        const scoreWords = rawScores.slice(PREFIX_WORDS, PREFIX_WORDS + capacity);
        expect(rawScores.slice(0, PREFIX_WORDS)).toEqual([CANARY, CANARY]);
        expect(rawScores.slice(PREFIX_WORDS + capacity)).toEqual([CANARY, CANARY]);
        const gain = {
          scores: scoreWords.slice(0, frontiers.status['count']),
          bestRepresentative: bestRepresentative[0],
          status: {complete: complete[0], invalidCount: invalidCount[0]}
        };
        return {frontiers, gain, scoreWords};
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

const LINE_SENSOR: Sensor = {
  maximumRayOffset: 8,
  sensorRule: 'through-unknown',
  rayOffsets: [
    [8, 0],
    [2, 0],
    [-8, 0],
    [0, 1]
  ]
};

it.each([
  'createDataView',
  'add',
  'compile'
] as const)('destroys fixture buffers after graph %s fails', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allocations = vi.spyOn(device, 'createBuffer');
  const setupError = new Error(`fixture ${method} failure`);
  const setup = vi.spyOn(GPUCommandGraph.prototype, method).mockImplementationOnce(() => {
    throw setupError;
  });
  try {
    expect(() =>
      createGainFixture(device, frontierScene(['.?']), LINE_SENSOR, {capacity: 1})
    ).toThrow(setupError);
    const allocatedBuffers = allocations.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    );
    expect(allocatedBuffers.length).toBeGreaterThan(0);
    expect(allocatedBuffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    setup.mockRestore();
    for (const allocation of allocations.mock.results) {
      if (allocation.type === 'return' && !allocation.value.destroyed) allocation.value.destroy();
    }
    allocations.mockRestore();
  }
});

it('scores overlapping rays, occupied blockers, corner ties, oblique and range-limited endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const line = frontierScene(['.??#?.??']);
  const manyRays: Sensor = {
    ...LINE_SENSOR,
    rayOffsets: [[8, 0], ...Array.from({length: 63}, () => [2, 0] as const), [-8, 0]]
  };
  const cases = [
    {scene: line, sensor: manyRays, scores: [2, 3], best: 5},
    {
      scene: line,
      sensor: {...LINE_SENSOR, sensorRule: 'first-unknown' as const},
      scores: [1, 2],
      best: 5
    },
    {
      scene: frontierScene(['.??', '???', '???']),
      sensor: {...LINE_SENSOR, rayOffsets: [[2, 2]] as const},
      scores: [2],
      best: 0
    },
    {
      scene: frontierScene(['.?#', '#??']),
      sensor: {...LINE_SENSOR, rayOffsets: [[2, 1]] as const},
      scores: [3],
      best: 0
    },
    {
      scene: frontierScene([`.${'?'.repeat(128)}.`]),
      sensor: {
        ...LINE_SENSOR,
        maximumRayOffset: 64,
        rayOffsets: [
          [64, 0],
          [-64, 0]
        ] as const
      },
      scores: [64, 64],
      best: 0
    }
  ];
  for (const {scene, sensor, scores, best} of cases) {
    const fixture = createGainFixture(device, scene, sensor, {capacity: scene.occupancy.length});
    try {
      const expectedFrontiers = enumerateFrontiers(scene, 4).frontiers.map(frontier => frontier.id);
      const result = await fixture.run();
      expect(result.frontiers.ids).toEqual(expectedFrontiers);
      expect(result.gain).toEqual(scoreFrontiersOnCPU(scene, expectedFrontiers, sensor));
      expect(result.gain.scores).toEqual(scores);
      expect(result.gain.bestRepresentative).toBe(best);
      expect(result.scoreWords.slice(scores.length).every(word => word === CANARY)).toBe(true);
    } finally {
      fixture.destroy();
    }
  }
});

it('scores past observed free cells and skips an out-of-range ray that would add unknown cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {scene: frontierScene(['..?', '?##']), maximumRayOffset: 2, score: 1, invalidCount: 0},
    {scene: frontierScene(['.??']), maximumRayOffset: 1, score: 0, invalidCount: 1}
  ];
  for (const {scene, maximumRayOffset, score, invalidCount} of cases) {
    const sensor: Sensor = {maximumRayOffset, sensorRule: 'through-unknown', rayOffsets: [[2, 0]]};
    const fixture = createGainFixture(device, scene, sensor, {capacity: 2});
    try {
      const result = await fixture.run();
      expect(result.frontiers.ids).toEqual([0]);
      expect(result.frontiers.status['complete']).toBe(1);
      expect(result.gain).toEqual(scoreFrontiersOnCPU(scene, [0], sensor));
      expect(result.gain).toEqual({
        scores: [score],
        bestRepresentative: 0,
        status: {complete: 1 - invalidCount, invalidCount}
      });
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves extraction and scores a diagonal-only frontier with eight-connectivity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['.#', '#?']);
  scene.sourceIds = Uint32Array.of(91, 92, 93, 94);
  const sensor: Sensor = {maximumRayOffset: 1, sensorRule: 'through-unknown', rayOffsets: [[1, 1]]};
  for (const connectivity of [4, 8] as const) {
    const fixture = createGainFixture(device, scene, sensor, {capacity: 2, connectivity});
    try {
      const result = await fixture.run();
      const expected = enumerateFrontiers(scene, connectivity);
      const representatives = connectivity === 8 ? [0] : [];
      expect(result.frontiers).toMatchObject({
        labels: expected.labels,
        validity: expected.validity,
        ids: representatives,
        cellCount: expected.frontiers.map(frontier => frontier.cellCount),
        sourceIds: expected.frontiers.map(frontier => frontier.sourceId),
        status: {count: representatives.length, requiredCount: representatives.length, complete: 1}
      });
      expect(result.gain).toEqual(scoreFrontiersOnCPU(scene, representatives, sensor));
      expect(result.gain).toEqual({
        scores: connectivity === 8 ? [1] : [],
        bestRepresentative: connectivity === 8 ? 0 : MISSING,
        status: {complete: 1, invalidCount: 0}
      });
    } finally {
      fixture.destroy();
    }
  }
});

it('breaks score ties by representative across reduction workgroups and preserves valid zero scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The only two maxima belong to the final two regions, past the first reduction workgroup.
  const scene = frontierScene([`${'.?#'.repeat(260)}?.?.?`]);
  scene.sourceIds = Uint32Array.from(scene.occupancy, (_, index) => scene.width - index);
  const sensor: Sensor = {
    ...LINE_SENSOR,
    rayOffsets: [
      [1, 0],
      [-1, 0]
    ]
  };
  const fixture = createGainFixture(device, scene, sensor, {capacity: scene.width});
  try {
    const representatives = enumerateFrontiers(scene, 4).frontiers.map(frontier => frontier.id);
    const first = await fixture.run();
    expect(first.frontiers.ids).toEqual(representatives);
    expect(first.gain).toEqual(scoreFrontiersOnCPU(scene, representatives, sensor));
    expect(first.gain.bestRepresentative).toBe(781);

    const zeroSensor: Sensor = {
      ...sensor,
      rayOffsets: [
        [0, 0],
        [0, -1]
      ]
    };
    const zero = await fixture.run(scene, zeroSensor);
    expect(zero.gain).toEqual(scoreFrontiersOnCPU(scene, representatives, zeroSensor));
    expect(zero.gain.bestRepresentative).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('uses signed occupancy and recomputes the winner and status after nodata and ray updates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 6,
    height: 1,
    occupancy: Uint32Array.of(0, 9, 2, 7, 0, 5),
    validity: Uint32Array.of(1, 1, 0, 1, 1, 0),
    noDataValue: 9
  };
  const sensor: Sensor = {
    ...LINE_SENSOR,
    rayOffsets: [
      ...Array.from({length: 64}, () => [6, 0] as const),
      [-6, 0],
      [-2147483648, 0],
      [0, 9]
    ]
  };
  const fixture = createGainFixture(device, scene, sensor, {
    capacity: 4,
    parameterizedNoData: true
  });
  try {
    const first = await fixture.run();
    expect(first.frontiers.ids).toEqual([0, 4]);
    expect(first.gain).toEqual(scoreFrontiersOnCPU(scene, [0, 4], sensor));
    expect(first.gain).toEqual({
      scores: [2, 1],
      bestRepresentative: 0,
      status: {complete: 0, invalidCount: 2}
    });
    const bounded: Sensor = {
      ...sensor,
      rayOffsets: [...sensor.rayOffsets.slice(0, -2), [0, 0], [0, -1]]
    };
    const replay = {...scene, noDataValue: 8};
    const second = await fixture.run(replay, bounded);
    expect(second.frontiers.ids).toEqual([4]);
    expect(second.gain).toEqual(scoreFrontiersOnCPU(replay, [4], bounded));
    expect(second.scoreWords).toEqual([1, 1, CANARY, CANARY]);

    const explored = {...replay, validity: new Uint32Array(scene.width).fill(1)};
    const empty = await fixture.run(explored, bounded);
    expect(empty.frontiers.ids).toEqual([]);
    expect(empty.gain).toEqual(scoreFrontiersOnCPU(explored, [], bounded));
    expect(empty.scoreWords).toEqual(second.scoreWords);
  } finally {
    fixture.destroy();
  }

  const signedScene = {
    width: 5,
    height: 1,
    occupancy: Int32Array.of(-3, 0, 25, 0, -4),
    validity: Uint32Array.of(1, 0, 0, 1, 1)
  };
  const signedFixture = createGainFixture(device, signedScene, LINE_SENSOR, {capacity: 3});
  try {
    const result = await signedFixture.run();
    expect(result.frontiers.ids).toEqual([0]);
    expect(result.gain).toEqual(scoreFrontiersOnCPU(signedScene, [0], LINE_SENSOR));
    expect(result.gain.scores).toEqual([2]);
  } finally {
    signedFixture.destroy();
  }
});

it('marks winners provisional on table overflow and iteration exhaustion, including zero capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['.??#?.??']);
  for (const capacity of [1, 0]) {
    const fixture = createGainFixture(device, scene, LINE_SENSOR, {capacity});
    try {
      const result = await fixture.run();
      const representatives = capacity === 1 ? [0] : [];
      expect(result.frontiers.ids).toEqual(representatives);
      expect(result.frontiers.status).toMatchObject({
        count: capacity,
        requiredCount: 2,
        overflow: 1,
        complete: 0
      });
      expect(result.gain).toEqual(scoreFrontiersOnCPU(scene, representatives, LINE_SENSOR, false));
      expect(result.gain.bestRepresentative).toBe(capacity === 1 ? 0 : MISSING);
      if (capacity === 0) {
        const explored = frontierScene(['.###.###']);
        const empty = await fixture.run(explored);
        expect(empty.gain).toEqual(scoreFrontiersOnCPU(explored, [], LINE_SENSOR));
        const invalidSensor: Sensor = {
          ...LINE_SENSOR,
          rayOffsets: [
            [9, 0],
            [2, 0],
            [-8, 0],
            [0, 1]
          ]
        };
        const invalid = await fixture.run(explored, invalidSensor);
        expect(invalid.gain).toEqual(scoreFrontiersOnCPU(explored, [], invalidSensor));
      }
    } finally {
      fixture.destroy();
    }
  }

  const unfinished = frontierScene(['??', '..']);
  const sensor: Sensor = {
    ...LINE_SENSOR,
    rayOffsets: [
      [0, -1],
      [1, -1]
    ]
  };
  const fixture = createGainFixture(device, unfinished, sensor, {
    capacity: 1,
    maximumIterations: 1
  });
  try {
    const result = await fixture.run();
    expect(result.frontiers.ids).toEqual([2]);
    expect(result.frontiers.status).toMatchObject({
      overflow: 0,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
    expect(result.gain).toEqual(scoreFrontiersOnCPU(unfinished, [2], sensor, false));
    expect(result.gain.scores).toEqual([2]);
  } finally {
    fixture.destroy();
  }
});
