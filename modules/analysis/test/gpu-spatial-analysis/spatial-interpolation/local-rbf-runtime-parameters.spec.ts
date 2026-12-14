// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUNeighborSearchParameterValues,
  GPUNeighborSearch
} from '../../../src/gpu-spatial-analysis/neighbor-search/index';
import {
  decodeGPULocalRBFStatus,
  GPULocalRBF,
  type GPULocalRBFProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf';
import {
  getGPULocalRBFParameterValues,
  GPU_LOCAL_RBF_PARAMETER_LENGTH,
  type GPULocalRBFSettings
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/local-rbf-parameters';
import {createVectorView, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createPaddedQueryFixture} from '../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {
  LOCAL_RBF_TEST_CSR_ROWS,
  LOCAL_RBF_TEST_POSITIONS,
  LOCAL_RBF_TEST_QUERIES,
  LOCAL_RBF_TEST_VALUES,
  predictLocalRBFReference,
  predictThinPlateSquareReference,
  THIN_PLATE_TEST_POSITIONS,
  THIN_PLATE_TEST_QUERIES,
  THIN_PLATE_TEST_VALUES
} from './local-rbf-runtime-reference';

type Route = 'packed scan' | 'chunked CSR' | 'grid';

const SAMPLE_SMOOTHING = [0.25, 0.75, 0, 0];

function createPrediction(device: Device, route: Route) {
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const positions = input(
    'positions',
    'float32x2',
    Float32Array.from(LOCAL_RBF_TEST_POSITIONS.flat())
  );
  const values = input('observations', 'float32', Float32Array.from(LOCAL_RBF_TEST_VALUES));
  const queryChunks =
    route === 'chunked CSR'
      ? [LOCAL_RBF_TEST_QUERIES.slice(0, 1), LOCAL_RBF_TEST_QUERIES.slice(1)]
      : [LOCAL_RBF_TEST_QUERIES];
  const queries = queryChunks.map((points, index) =>
    input(`queries-${index}`, 'float32x2', Float32Array.from(points.flat()))
  );
  const results = queryChunks.map((points, index) =>
    output(`results-${index}`, 'float32x4', points.length)
  );
  const statuses = queryChunks.map((points, index) =>
    output(`statuses-${index}`, 'uint32', points.length)
  );
  const csrOffsets = [0];
  for (const rows of LOCAL_RBF_TEST_CSR_ROWS) csrOffsets.push(csrOffsets.at(-1)! + rows.length);
  const neighborhoods =
    route === 'chunked CSR'
      ? input('neighbors', 'uint32', Uint32Array.from(LOCAL_RBF_TEST_CSR_ROWS.flat()))
      : undefined;
  const neighborhoodOffsets =
    route === 'chunked CSR' ? input('offsets', 'uint32', Uint32Array.from(csrOffsets)) : undefined;
  const sampleSmoothing =
    route === 'grid'
      ? input('diagonal', 'float32', Float32Array.from(SAMPLE_SMOOTHING))
      : undefined;
  return {
    graph,
    add(
      settings: GPULocalRBFSettings | {parameters: GraphDataView<'float32'>},
      overflow?: GraphDataView<'uint32'>
    ) {
      graph.add(
        new GPULocalRBF({
          ...settings,
          positions,
          values,
          kernel: 'inverse-quadratic',
          neighborCount: 2,
          sampleIndex: route === 'grid' ? 'grid' : 'brute-force',
          sampleSmoothing,
          neighborhoods,
          neighborhoodOffsets,
          neighborhoodStatus: overflow ? {overflow} : undefined,
          queries:
            route === 'chunked CSR'
              ? createVectorView('queries', 'float32x2', queries)
              : queries[0],
          output: {
            values:
              route === 'chunked CSR'
                ? createVectorView('results', 'float32x4', results)
                : results[0],
            status:
              route === 'chunked CSR'
                ? createVectorView('statuses', 'uint32', statuses)
                : statuses[0]
          }
        })
      );
    },
    read: async () => ({
      values: await fixture.readRows(results),
      status: await fixture.readRows(statuses)
    }),
    destroy: fixture.destroy
  };
}

async function runFreshFit(device: Device, route: Route, settings: GPULocalRBFSettings) {
  const fixture = createPrediction(device, route);
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    fixture.add(settings);
    compiled = fixture.graph.compile();
    submitGraph(device, compiled);
    return await fixture.read();
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
}

it.each([
  'packed scan',
  'chunked CSR',
  'grid'
] as const)('replays scale, smoothing and radius with the %s path and recovers after invalid writes', async route => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPrediction(device, route);
  const {graph} = fixture;
  // The view begins 12 bytes into its 256-byte-aligned binding on typical devices.
  const firstElement = 67;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const buffer = new GPUParameterBuffer(device, {
      id: 'fit-settings',
      format: 'float32',
      length: firstElement + GPU_LOCAL_RBF_PARAMETER_LENGTH
    });
    parameterBuffer = buffer;
    const backing = buffer.importToGraph(graph);
    const parameters = graph.createDataView(backing.buffer, {
      format: 'float32',
      length: GPU_LOCAL_RBF_PARAMETER_LENGTH,
      byteOffset: firstElement * Float32Array.BYTES_PER_ELEMENT
    });
    fixture.add({parameters});
    const replayGraph = graph.compile();
    compiled = replayGraph;
    const replay = async (words: Float32Array) => {
      buffer.write(words, firstElement);
      submitGraph(device, replayGraph);
      return fixture.read();
    };
    const compareWithFresh = async (settings: GPULocalRBFSettings) => {
      const actual = await replay(getGPULocalRBFParameterValues(settings));
      const fresh = await runFreshFit(device, route, settings);
      expect(actual.status).toEqual(fresh.status);
      for (const [row, query] of LOCAL_RBF_TEST_QUERIES.entries()) {
        const expected = predictLocalRBFReference(
          query,
          settings.epsilon,
          settings.smoothing,
          settings.searchRadius,
          route === 'grid' ? SAMPLE_SMOOTHING : undefined,
          route === 'chunked CSR' ? LOCAL_RBF_TEST_CSR_ROWS[row] : undefined
        );
        const rowOffset = row * 4;
        const words = actual.values.slice(rowOffset, rowOffset + 4);
        if (expected.neighborCount === 0) {
          expect(actual.status[row]).toBe(1);
          expect(words).toEqual([NaN, 0, 0, 0]);
          expect(fresh.values.slice(rowOffset, rowOffset + 4)).toEqual(words);
          continue;
        }
        const [prediction, pivotRatio, neighborCount, reservedWord] = words;
        expect(actual.status[row]).toBe(0);
        expect(Number.isFinite(prediction)).toBe(true);
        expect(Math.abs(prediction - expected.prediction)).toBeLessThan(2e-5);
        expect(Math.abs(prediction - fresh.values[rowOffset])).toBeLessThan(2e-5);
        expect(pivotRatio).toBeGreaterThan(0);
        expect(pivotRatio).toBeLessThanOrEqual(1);
        expect(Math.abs(pivotRatio - fresh.values[rowOffset + 1])).toBeLessThan(2e-6);
        expect(neighborCount).toBe(expected.neighborCount);
        expect(fresh.values[rowOffset + 2]).toBe(neighborCount);
        expect(reservedWord).toBe(0);
        expect(fresh.values[rowOffset + 3]).toBe(0);
      }
      return {actual, fresh};
    };

    const defaults = await compareWithFresh({});
    expect(defaults.actual).toEqual(defaults.fresh);
    if (route === 'packed scan') {
      // The two-neighbor matrix has diagonal 1 and cross value 1/5. Its pivots
      // are 1 and 1 - (1/5)^2, since all equilibration row maxima are already 1.
      expect(defaults.actual.values[1]).toBeCloseTo(24 / 25, 6);
    }
    const scaled = await compareWithFresh({epsilon: 0.5});
    expect(scaled.actual.values[4]).not.toBe(defaults.actual.values[4]);
    const smoothed = await compareWithFresh({smoothing: 1});
    if (route === 'grid') {
      expect(smoothed.actual).toEqual(defaults.actual);
    } else {
      expect(smoothed.actual.values[8]).not.toBe(defaults.actual.values[8]);
    }
    const changedSettings = {epsilon: 0.5, smoothing: 1, searchRadius: 1};
    const changed = await compareWithFresh(changedSettings);
    expect(changed.actual.status).toEqual(route === 'chunked CSR' ? [0, 1, 0, 1] : [0, 0, 0, 1]);

    for (const invalid of [
      [0, 0, 1],
      [NaN, 0, 1],
      [1, -(2 ** -149), 1],
      [1, Infinity, 1],
      [1, 0, -1],
      [1, 0, Infinity]
    ]) {
      expect(await replay(getGPULocalRBFParameterValues())).toEqual(defaults.actual);
      const result = await replay(Float32Array.from(invalid));
      expect(result.status).toEqual([1, 1, 1, 1]);
      expect(result.values).toEqual(LOCAL_RBF_TEST_QUERIES.flatMap(() => [NaN, 0, 0, 0]));
    }
    expect(await replay(getGPULocalRBFParameterValues(changedSettings))).toEqual(changed.actual);
    expect(await replay(getGPULocalRBFParameterValues())).toEqual(defaults.actual);
  } finally {
    compiled?.destroy();
    parameterBuffer?.destroy();
    fixture.destroy();
  }
});

it('publishes candidate loss over an invalid parameter result and clears it on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPrediction(device, 'chunked CSR');
  const {graph} = fixture;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  let overflowBuffer: GPUParameterBuffer<'uint32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    parameterBuffer = new GPUParameterBuffer(device, {
      id: 'fit-settings',
      format: 'float32',
      length: GPU_LOCAL_RBF_PARAMETER_LENGTH,
      values: Float32Array.of(0, 0, 1)
    });
    overflowBuffer = new GPUParameterBuffer(device, {
      id: 'candidate-overflow',
      format: 'uint32',
      length: 1,
      values: Uint32Array.of(1)
    });
    fixture.add(
      {parameters: parameterBuffer.importToGraph(graph)},
      overflowBuffer.importToGraph(graph)
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const incomplete = await fixture.read();
    expect(incomplete.status).toEqual([3, 3, 3, 3]);
    expect(incomplete.values).toEqual(LOCAL_RBF_TEST_QUERIES.flatMap(() => [NaN, NaN, NaN, NaN]));

    overflowBuffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    const invalid = await fixture.read();
    expect(invalid.status).toEqual([1, 1, 1, 1]);
    expect(invalid.values).toEqual(LOCAL_RBF_TEST_QUERIES.flatMap(() => [NaN, 0, 0, 0]));
  } finally {
    compiled?.destroy();
    overflowBuffer?.destroy();
    parameterBuffer?.destroy();
    fixture.destroy();
  }
});

it('composes resident neighbor search with spare capacity in the loss buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  let maskBuffer: GPUParameterBuffer<'uint32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const positions = input('positions', 'float32x2', Float32Array.of(0, 0, 2, 0));
    const queries = input('queries', 'float32x2', Float32Array.of(0, 0));
    const values = input('observations', 'float32', Float32Array.of(2, 8));
    const overflow = input('overflow-storage', 'uint32', Uint32Array.of(1, 77));
    const candidateOverflow = input('candidate-overflow-storage', 'uint32', Uint32Array.of(1, 88));
    const firstWord = (view: GraphDataView<'uint32'>) =>
      graph.createDataView(view.buffer, {format: 'uint32', length: 1, byteOffset: view.byteOffset});
    maskBuffer = new GPUParameterBuffer(device, {
      id: 'target-mask',
      format: 'uint32',
      length: 2,
      values: Uint32Array.of(1, 0)
    });
    const search = new GPUNeighborSearch({
      positions,
      queryPositions: queries,
      mask: maskBuffer.importToGraph(graph),
      parameters: input(
        'search-settings',
        'float32',
        getGPUNeighborSearchParameterValues({bounds: [-1, -1, 3, 1]})
      ),
      mode: 'knn',
      neighborCount: 2,
      gridSize: [2, 2],
      output: {
        offsets: output('offsets', 'uint32', 2),
        neighbors: output('neighbors', 'uint32', 1),
        weights: output('weights', 'float32', 1),
        status: {overflow: firstWord(overflow), candidateOverflow: firstWord(candidateOverflow)}
      }
    });
    graph.add(search);

    const results = [];
    for (const replay of [false, true]) {
      const fitOutput = {
        values: output(`predictions-${replay}`, 'float32x4', 1),
        status: output(`status-${replay}`, 'uint32', 1)
      };
      results.push(fitOutput);
      graph.add(
        new GPULocalRBF({
          id: `fit-${replay}`,
          positions,
          values,
          queries,
          kernel: 'inverse-quadratic',
          neighborCount: 2,
          neighborhoodWeights: replay
            ? {...search.outputWeights, status: {overflow, candidateOverflow}}
            : search.outputWeights,
          parameters: replay
            ? input('fit-settings', 'float32', getGPULocalRBFParameterValues())
            : undefined,
          output: fitOutput
        })
      );
    }
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await fixture.read(overflow)).toEqual([0, 77]);
    expect(await fixture.read(candidateOverflow)).toEqual([0, 88]);
    for (const result of results) {
      expect(await fixture.read(result.status)).toEqual([0]);
      expect(await fixture.read(result.values)).toEqual([2, 1, 1, 0]);
    }

    // Two targets now compete for one slot, so the producer sets overflow in the first word.
    maskBuffer.write(Uint32Array.of(1, 1));
    submitGraph(device, compiled);
    expect(await fixture.read(overflow)).toEqual([1, 77]);
    expect(await fixture.read(candidateOverflow)).toEqual([0, 88]);
    for (const result of results) {
      expect(await fixture.read(result.status)).toEqual([3]);
      expect(await fixture.read(result.values)).toEqual([NaN, NaN, NaN, NaN]);
    }
  } finally {
    compiled?.destroy();
    maskBuffer?.destroy();
    fixture.destroy();
  }
});

const EXTREME_SAMPLE_VALUE = 2 ** 65;
const INVERSE_MULTIQUADRIC_QUERIES = [
  [0.25, 0],
  [0.5, 0],
  [1, 0]
];
const PACKED_REPLAY_SCENES: readonly {
  name: string;
  kernel?: GPULocalRBFProps['kernel'];
  positions: number[][];
  values: number[];
  queries: number[][];
  frames: readonly {settings: GPULocalRBFSettings; predictions: number[]}[];
}[] = [
  {
    name: 'default thin-plate spline with a non-affine square',
    positions: THIN_PLATE_TEST_POSITIONS,
    values: THIN_PLATE_TEST_VALUES,
    queries: THIN_PLATE_TEST_QUERIES,
    frames: [
      {settings: {smoothing: 4}, predictions: predictThinPlateSquareReference(1, 4)},
      {settings: {}, predictions: predictThinPlateSquareReference()},
      {settings: {epsilon: 0.5, smoothing: 4}, predictions: predictThinPlateSquareReference(0.5, 4)}
    ]
  },
  {
    name: 'inverse-multiquadric across the squared-distance overflow limit',
    kernel: 'inverse-multiquadric',
    positions: [[0, 0]],
    values: [EXTREME_SAMPLE_VALUE],
    queries: INVERSE_MULTIQUADRIC_QUERIES,
    frames: [
      {
        // The fit coefficient equals the single observation. The mathematical prediction
        // at x = 1 is nearly 1. Squaring the scaled separation overflows in float32.
        settings: {epsilon: 2 ** 65},
        predictions: [EXTREME_SAMPLE_VALUE / Math.hypot(1, 2 ** 63), NaN, NaN]
      },
      {
        settings: {epsilon: 2 ** 63},
        predictions: INVERSE_MULTIQUADRIC_QUERIES.map(
          ([distance]) => EXTREME_SAMPLE_VALUE / Math.hypot(1, distance * 2 ** 63)
        )
      }
    ]
  }
];

it.each(PACKED_REPLAY_SCENES)('checks the $name against a closed-form oracle', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const props = {
      positions: input('positions', 'float32x2', Float32Array.from(scene.positions.flat())),
      values: input('observations', 'float32', Float32Array.from(scene.values)),
      queries: input('queries', 'float32x2', Float32Array.from(scene.queries.flat())),
      kernel: scene.kernel,
      neighborCount: scene.values.length
    };
    const createOutput = (name: string) => ({
      values: output(`${name}-values`, 'float32x4', scene.queries.length),
      status: output(`${name}-status`, 'uint32', scene.queries.length)
    });
    const scalarOutput = createOutput('scalar');
    const replayOutput = createOutput('replay');
    parameterBuffer = new GPUParameterBuffer(device, {
      id: 'fit-settings',
      format: 'float32',
      length: GPU_LOCAL_RBF_PARAMETER_LENGTH
    });
    graph.add(
      new GPULocalRBF({...props, id: 'scalar', ...scene.frames[0].settings, output: scalarOutput})
    );
    graph.add(
      new GPULocalRBF({
        ...props,
        id: 'replay',
        parameters: parameterBuffer.importToGraph(graph),
        output: replayOutput
      })
    );
    compiled = graph.compile();
    const check = async (destination: typeof replayOutput, predictions: number[]) => {
      const statuses = Uint32Array.from(await fixture.read(destination.status));
      const values = await fixture.read(destination.values);
      for (const [row, prediction] of predictions.entries()) {
        const offset = row * 4;
        if (Number.isNaN(prediction)) {
          expect(statuses[row]).toBe(4);
          expect(decodeGPULocalRBFStatus(statuses, row)).toMatchObject({
            radialRangeExceeded: 1,
            singular: 0
          });
          expect(values.slice(offset, offset + 4)).toEqual([NaN, 0, 0, 0]);
        } else {
          expect(statuses[row]).toBe(0);
          expect(Math.abs(values[offset] - prediction)).toBeLessThan(2e-5);
          expect(values[offset + 1]).toBeGreaterThan(0);
          expect(values[offset + 1]).toBeLessThanOrEqual(1);
          expect(values.slice(offset + 2, offset + 4)).toEqual([scene.values.length, 0]);
        }
      }
    };
    for (const [frameIndex, {settings, predictions}] of scene.frames.entries()) {
      parameterBuffer.write(getGPULocalRBFParameterValues(settings));
      submitGraph(device, compiled);
      await check(replayOutput, predictions);
      if (frameIndex === 0) await check(scalarOutput, predictions);
    }
  } finally {
    compiled?.destroy();
    parameterBuffer?.destroy();
    fixture.destroy();
  }
});
