// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {POISSON_STATUS_FIELDS} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample';
import {CPUPoissonDiskSampleEliminationOperation} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/cpu-poisson-disk-sample-elimination-operation';
import {
  GPUPoissonDiskSampleEliminationOperation,
  type PoissonDiskSampleEliminationOperationProps
} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/gpu-poisson-disk-sample-elimination-operation';
import {
  GPUPoissonDiskSampleElimination,
  type GPUPoissonDiskSampleEliminationProps
} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/gpu-poisson-disk-sample-elimination';
import {getGPUPoissonDiskSampleEliminationParameterValues} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/sample-elimination-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {makePoissonTestOutput} from '../poisson-disk-sample-test-utils';
import {
  getFourUnitCutoffArea,
  orderSampleEliminationOnCPU,
  PLANAR_COORDINATE_CLOUD,
  RECALCULATION_CLOUD,
  TIED_CLOUD,
  WEAK_WEIGHT_CASES,
  WEIGHT_LIMIT_CLOUD
} from './sample-elimination-oracle';

const PADDING_WORDS = 2;
const INTEGER_SENTINEL = 0xa5a5a5a5;
const POSITION_SENTINEL = -87654;

function makeFixture(
  device: Device,
  initialPositions: Float32Array,
  options: Pick<
    GPUPoissonDiskSampleEliminationProps,
    'sampleCount' | 'domainArea' | 'seed' | 'maximumIterations'
  > & {
    capacity: number;
    parameters?: Uint32Array;
  }
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  try {
    const output = makePoissonTestOutput(options.capacity, (name, format, length) => {
      const wordCount =
        length === 0 ? PADDING_WORDS : length * (format === 'uint32' ? 1 : 2) + 2 * PADDING_WORDS;
      const buffer = createOutputBuffer(device, wordCount);
      buffers.push(buffer);
      outputBuffers.set(name, buffer);
      buffer.write(
        format === 'uint32'
          ? new Uint32Array(wordCount).fill(INTEGER_SENTINEL)
          : new Float32Array(wordCount).fill(POSITION_SENTINEL)
      );
      const backing = importGraphBuffer(graph, name, buffer, format);
      return graph.createDataView(backing.buffer, {format, length, byteOffset: 4 * PADDING_WORDS});
    });
    const paddedPositions = new Float32Array(
      initialPositions.length === 0 ? PADDING_WORDS : initialPositions.length + 2 * PADDING_WORDS
    ).fill(999);
    paddedPositions.set(initialPositions, PADDING_WORDS);
    const candidateBuffer = createInputBuffer(device, paddedPositions);
    buffers.push(candidateBuffer);
    const backing = importGraphBuffer(graph, 'candidates', candidateBuffer, 'float32x2');
    const candidatePositions = graph.createDataView(backing.buffer, {
      format: 'float32x2',
      length: initialPositions.length / 2,
      byteOffset: 4 * PADDING_WORDS
    });
    const parameterBuffer = options.parameters
      ? createInputBuffer(device, options.parameters)
      : undefined;
    if (parameterBuffer) buffers.push(parameterBuffer);
    graph.add(
      new GPUPoissonDiskSampleElimination({
        sampleCount: options.sampleCount,
        domainArea: options.domainArea,
        seed: options.seed,
        maximumIterations: options.maximumIterations,
        candidatePositions,
        parameters: parameterBuffer
          ? importGraphBuffer(graph, 'parameters', parameterBuffer, 'uint32')
          : undefined,
        output
      })
    );
    const compiled = graph.compile();
    return {
      writePositions(positions: Float32Array) {
        expect(positions).toHaveLength(initialPositions.length);
        paddedPositions.set(positions, PADDING_WORDS);
        candidateBuffer.write(paddedPositions);
      },
      writeParameters(parameters: Uint32Array) {
        if (!parameterBuffer) throw new Error('Fixture needs resident parameters');
        parameterBuffer.write(parameters);
      },
      async run() {
        submitGraph(device, compiled);
        const fields = Object.fromEntries(
          await Promise.all(
            [...outputBuffers].map(async ([name, buffer]) => {
              const positions = name === 'positions';
              const sentinel = positions ? POSITION_SENTINEL : INTEGER_SENTINEL;
              const words = await (positions ? readFloat32(buffer) : readUint32(buffer));
              expect(words.slice(0, PADDING_WORDS)).toEqual([sentinel, sentinel]);
              if (words.length === PADDING_WORDS) return [name, []] as const;
              expect(words.slice(-PADDING_WORDS)).toEqual([sentinel, sentinel]);
              return [name, words.slice(PADDING_WORDS, -PADDING_WORDS)] as const;
            })
          )
        );
        const status = Object.fromEntries(
          POISSON_STATUS_FIELDS.map(field => [field, fields[field][0]] as const)
        );
        return {ids: fields['ids'], positions: fields['positions'], status};
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function expectRetained(
  result: Awaited<ReturnType<ReturnType<typeof makeFixture>['run']>>,
  source: Float32Array,
  rows: number[]
) {
  expect(result.status['count']).toBe(rows.length);
  expect(result.ids.slice(0, rows.length)).toEqual(rows);
  expect(result.positions.slice(0, 2 * rows.length)).toEqual(
    rows.flatMap(row => [source[2 * row], source[2 * row + 1]])
  );
}

it.each([
  {positions: RECALCULATION_CLOUD, sampleCount: 4},
  {positions: WEIGHT_LIMIT_CLOUD, sampleCount: 5}
])('retains the independently scored rows for a sample count of $sampleCount', async options => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, sampleCount} = options;
  const area = getFourUnitCutoffArea(sampleCount);
  const fixture = makeFixture(device, positions, {sampleCount, domainArea: area, capacity: 7});
  try {
    const result = await fixture.run();
    const oracle = orderSampleEliminationOnCPU(positions, sampleCount, area);
    expectRetained(result, positions, oracle.retainedRows);
    expect(result.ids.slice(sampleCount)).toEqual(Array(7 - sampleCount).fill(INTEGER_SENTINEL));
    expect(result.positions.slice(2 * sampleCount)).toEqual(
      Array(2 * (7 - sampleCount)).fill(POSITION_SENTINEL)
    );
    expect(result.status).toEqual({
      count: sampleCount,
      requiredCount: sampleCount,
      overflow: 0,
      complete: 1,
      unresolvedCount: 0,
      iterationCount: 6 - sampleCount,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  ...WEAK_WEIGHT_CASES.map(testCase => ({...testCase, sampleCount: 2})),
  {positions: PLANAR_COORDINATE_CLOUD, retainedRows: [0, 1, 2, 3, 5], sampleCount: 5}
])('matches the hand-derived retained rows $retainedRows', async testCase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, retainedRows, sampleCount} = testCase;
  const area = getFourUnitCutoffArea(sampleCount);
  const fixture = makeFixture(device, positions, {
    sampleCount,
    domainArea: area,
    capacity: sampleCount
  });
  try {
    expect(orderSampleEliminationOnCPU(positions, sampleCount, area).retainedRows).toEqual(
      retainedRows
    );
    expectRetained(await fixture.run(), positions, retainedRows);
  } finally {
    fixture.destroy();
  }
});

it('uses a changed resident area to score the same candidates at a fixed seed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 5;
  const largeArea = getFourUnitCutoffArea(sampleCount);
  const smallArea = largeArea / 16;
  const seed = 37;
  const fixture = makeFixture(device, WEIGHT_LIMIT_CLOUD, {
    sampleCount,
    domainArea: smallArea,
    seed,
    capacity: sampleCount,
    parameters: getGPUPoissonDiskSampleEliminationParameterValues(largeArea, seed)
  });
  try {
    expectRetained(await fixture.run(), WEIGHT_LIMIT_CLOUD, [0, 1, 2, 4, 5]);
    fixture.writeParameters(getGPUPoissonDiskSampleEliminationParameterValues(smallArea, seed));
    const oracle = orderSampleEliminationOnCPU(WEIGHT_LIMIT_CLOUD, sampleCount, smallArea, seed);
    expect([0, 1]).toContain(oracle.removedRows[0]);
    expectRetained(await fixture.run(), WEIGHT_LIMIT_CLOUD, oracle.retainedRows);
  } finally {
    fixture.destroy();
  }
});

it.each([
  0x7fc00000, 0x7f800000, 0xff800000
])('reports a shortage for a single candidate with nonfinite word %i', async coordinateBits => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = new Float32Array(Uint32Array.of(0, coordinateBits).buffer);
  const fixture = makeFixture(device, positions, {sampleCount: 1, domainArea: 4, capacity: 1});
  try {
    const result = await fixture.run();
    expectRetained(result, positions, []);
    expect(result.ids).toEqual([INTEGER_SENTINEL]);
    expect(result.status).toMatchObject({complete: 0, converged: 0, unresolvedCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('replays seeded ties, runtime shortages and invalid parameters with fresh status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 6;
  const area = getFourUnitCutoffArea(sampleCount);
  const firstSeed = 0;
  const first = orderSampleEliminationOnCPU(TIED_CLOUD, sampleCount, area, firstSeed).retainedRows;
  const second = [1, 37, 2468, 0xffffffff]
    .map(seed => ({
      seed,
      rows: orderSampleEliminationOnCPU(TIED_CLOUD, sampleCount, area, seed).retainedRows
    }))
    .find(({rows}) => rows.some((row, index) => first[index] !== row));
  expect(second).toBeDefined();
  if (!second) throw new Error('The fixed candidate and seeds must break ties differently');
  const fixture = makeFixture(device, TIED_CLOUD, {
    sampleCount,
    domainArea: area * 2,
    seed: second.seed,
    capacity: 7,
    parameters: getGPUPoissonDiskSampleEliminationParameterValues(area, firstSeed)
  });
  try {
    expectRetained(await fixture.run(), TIED_CLOUD, first);
    fixture.writeParameters(getGPUPoissonDiskSampleEliminationParameterValues(area, second.seed));
    const secondRun = await fixture.run();
    expectRetained(secondRun, TIED_CLOUD, second.rows);
    expect(secondRun.status).toMatchObject({converged: 1, iterationCount: 6, complete: 1});

    fixture.writeParameters(Uint32Array.of(second.seed, 0x7f800000));
    const invalid = await fixture.run();
    expect(invalid.status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 0,
      unresolvedCount: 6,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      approximation: 1
    });
    expect(invalid.ids).toEqual(secondRun.ids);
    expect(invalid.positions).toEqual(secondRun.positions);

    const sparse = new Float32Array(TIED_CLOUD.length).fill(NaN);
    sparse.set([11, Infinity, 12, -0, -Infinity, 5], 2);
    sparse.set([23, -4], 16);
    fixture.writePositions(sparse);
    fixture.writeParameters(getGPUPoissonDiskSampleEliminationParameterValues(area, second.seed));
    const impossible = await fixture.run();
    expectRetained(impossible, sparse, [2, 8]);
    expect(impossible.ids.slice(2)).toEqual(secondRun.ids.slice(2));
    expect(impossible.status).toMatchObject({
      requiredCount: 2,
      unresolvedCount: 4,
      overflow: 0,
      complete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });

    fixture.writePositions(TIED_CLOUD);
    const restored = await fixture.run();
    expect(restored).toEqual(secondRun);
  } finally {
    fixture.destroy();
  }
});

it('stops the indirect rounds once enough eligible candidates have been eliminated', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = Float32Array.of(NaN, 0, 0, 0, 1, 1, 5, 6, 99, 20, 8, Infinity);
  const sampleCount = 3;
  const area = getFourUnitCutoffArea(sampleCount);
  const fixture = makeFixture(device, positions, {sampleCount, domainArea: area, capacity: 4});
  try {
    const result = await fixture.run();
    expectRetained(
      result,
      positions,
      orderSampleEliminationOnCPU(positions, sampleCount, area).retainedRows
    );
    expect(result.status).toMatchObject({
      requiredCount: 3,
      iterationCount: 1,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('finds a crowding maximum near the end of a full workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = Float32Array.from({length: 256}, (_, word) => (word % 2 === 0 ? 5 * word : 0));
  positions.set([1250, 0, 1250.75, 1, 1251.5, 2], 250);
  const sampleCount = 127;
  const area = getFourUnitCutoffArea(sampleCount);
  const fixture = makeFixture(device, positions, {
    sampleCount,
    domainArea: area,
    capacity: sampleCount
  });
  try {
    const oracle = orderSampleEliminationOnCPU(positions, sampleCount, area);
    expect(oracle.removedRows).toEqual([126]);
    expectRetained(await fixture.run(), positions, oracle.retainedRows);
  } finally {
    fixture.destroy();
  }
});

it('publishes a shortage for an empty candidate view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = new Float32Array(0);
  const fixture = makeFixture(device, positions, {sampleCount: 2, domainArea: 4, capacity: 2});
  try {
    const result = await fixture.run();
    expectRetained(result, positions, []);
    expect(result.ids).toEqual([INTEGER_SENTINEL, INTEGER_SENTINEL]);
    expect(result.status).toMatchObject({
      requiredCount: 0,
      unresolvedCount: 2,
      iterationCount: 0,
      complete: 0,
      overflow: 0,
      converged: 0,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    sampleCount: 4,
    capacity: 2,
    maximumIterations: 0,
    requiredCount: 6,
    unresolvedCount: 2,
    limit: 1
  },
  {
    sampleCount: 4,
    capacity: 2,
    maximumIterations: 2,
    requiredCount: 4,
    unresolvedCount: 0,
    limit: 0
  },
  {
    sampleCount: 4,
    capacity: 0,
    maximumIterations: 2,
    requiredCount: 4,
    unresolvedCount: 0,
    limit: 0
  },
  {
    sampleCount: 0,
    capacity: 2,
    maximumIterations: 0,
    requiredCount: 0,
    unresolvedCount: 0,
    limit: 0
  }
])('publishes compact status and respects capacity $capacity with budget $maximumIterations', async options => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {sampleCount, capacity, maximumIterations, requiredCount, unresolvedCount, limit} = options;
  const area = getFourUnitCutoffArea(4);
  const fixture = makeFixture(device, RECALCULATION_CLOUD, {...options, domainArea: area});
  try {
    const result = await fixture.run();
    const oracle = orderSampleEliminationOnCPU(
      RECALCULATION_CLOUD,
      sampleCount,
      area,
      0,
      maximumIterations
    );
    expectRetained(result, RECALCULATION_CLOUD, oracle.retainedRows.slice(0, capacity));
    expect(result.status).toMatchObject({
      requiredCount,
      unresolvedCount,
      iterationCount: maximumIterations,
      iterationLimitReached: limit,
      complete: Number(sampleCount === 0),
      overflow: Number(requiredCount > capacity),
      converged: Number(requiredCount === sampleCount)
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  4, 6
])('matches the CPU graph operation on every published word for request %i', async sampleCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const status = {
    count: 'count',
    requiredCount: 'required',
    overflow: 'overflow',
    complete: 'complete',
    unresolvedCount: 'unresolved',
    iterationCount: 'iterations',
    converged: 'converged',
    iterationLimitReached: 'limited',
    approximation: 'approximate'
  };
  const props: PoissonDiskSampleEliminationOperationProps = {
    candidatePositions: 'candidates',
    parameters: 'parameters',
    sampleCount,
    domainArea: 10,
    capacity: 3,
    output: {ids: 'ids', positions: 'points', status}
  };
  const positions = RECALCULATION_CLOUD.slice();
  positions[10] = NaN;
  const area = getFourUnitCutoffArea(4);
  const options = {
    inputs: {
      candidates: {format: 'float32x2' as const, values: positions},
      parameters: {
        format: 'uint32' as const,
        values: getGPUPoissonDiskSampleEliminationParameterValues(area, 39)
      }
    },
    outputs: ['ids', 'points', ...Object.values(status)]
  };
  const gpu = await runOperationGraph(device, {
    ...options,
    operations: [new GPUPoissonDiskSampleEliminationOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    ...options,
    operations: [new CPUPoissonDiskSampleEliminationOperation(props)]
  });
  expect(gpu).toEqual(cpu);
  expect([...gpu['ids']]).toEqual(
    orderSampleEliminationOnCPU(positions, sampleCount, area, 39).retainedRows.slice(0, 3)
  );
}, 30000);
