// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUProbabilisticGeometryParameterValues,
  GPUProbabilisticGeometry,
  type GPUProbabilisticGeometryPolygon
} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  distanceProbability,
  halfPlaneProbability,
  type Multipolygon,
  normalMass,
  rectangle,
  sampledProbability,
  segmentBufferProbability
} from './probabilistic-geometry-oracle';

const SPATIAL_CONTEXT = {coordinateSpace: 'planar', metric: 'native'} as const;
const GUARD = 73;
const ANALYTIC_TOLERANCE = 1e-5;

function createHarness(device: Device, registerCleanup: (cleanup: () => void) => void) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let sequence = 0;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  registerCleanup(() => {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  });

  const source = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    values: readonly number[] | Float32Array | Uint32Array
  ) => {
    const components = format === 'float32x2' ? 2 : 1;
    const rowCount = values.length / components;
    const padded =
      format === 'uint32'
        ? new Uint32Array(values.length + components)
        : new Float32Array(values.length + components);
    padded.fill(GUARD);
    padded.set(values, components);
    const buffer = createInputBuffer(device, padded);
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, `source-${sequence++}`, buffer, format, rowCount + 1);
    const view = graph.createDataView(backing.buffer, {
      format,
      length: rowCount,
      byteOffset: components * 4
    });
    return {view, buffer};
  };

  const writable = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    rows: number
  ) => {
    const components = format === 'float32x2' ? 2 : 1;
    const elements = (rows + 1) * components;
    const buffer = createOutputBuffer(device, elements);
    buffers.push(buffer);
    buffer.write(
      format === 'uint32'
        ? new Uint32Array(elements).fill(GUARD)
        : new Float32Array(elements).fill(GUARD)
    );
    const backing = importGraphBuffer(graph, `output-${sequence++}`, buffer, format, rows + 1);
    const view = graph.createDataView(backing.buffer, {
      format,
      length: rows,
      byteOffset: components * 4
    });
    const read = async () => {
      const result = format === 'uint32' ? await readUint32(buffer) : await readFloat32(buffer);
      expect(result.slice(0, components)).toEqual(new Array(components).fill(GUARD));
      return result.slice(components);
    };
    return {view, read};
  };

  return {
    graph,
    source,
    createOutputs(pairCount: number) {
      const probability = writable('float32', pairCount + 1);
      const probabilityInterval = writable('float32x2', pairCount + 1);
      const validity = writable('uint32', pairCount + 1);
      const approximation = writable('uint32', 1);
      const unresolvedCount = writable('uint32', 1);
      return {
        output: {
          probability: probability.view,
          probabilityInterval: probabilityInterval.view,
          validity: validity.view,
          status: {approximation: approximation.view, unresolvedCount: unresolvedCount.view}
        },
        async read() {
          const probabilities = await probability.read();
          const intervals = await probabilityInterval.read();
          const validityValues = await validity.read();
          expect(probabilities.pop()).toBe(GUARD);
          expect(intervals.splice(-2)).toEqual([GUARD, GUARD]);
          expect(validityValues.pop()).toBe(GUARD);
          return {
            probabilities,
            intervals,
            validity: validityValues,
            approximation: (await approximation.read())[0],
            unresolvedCount: (await unresolvedCount.read())[0]
          };
        }
      };
    },
    compile() {
      compiled = graph.compile();
      return compiled;
    }
  };
}

function expectProbability(
  actual: number,
  expected: number,
  tolerance: number = ANALYTIC_TOLERANCE
) {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
    return;
  }
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function expectPositiveTail(actual: number, expected: number, relativeTolerance: number) {
  expect(actual).toBeGreaterThan(0);
  expectProbability(actual / expected, 1, relativeTolerance);
}

it('evaluates central and noncentral distance probabilities and republishes invalid rows', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, onTestFinished);
  const {graph, source} = harness;
  const minimumNormal = 2 ** -126;
  const origins = [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [NaN, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [minimumNormal, 0],
    [0, -0]
  ] as const;
  const others = [
    [0, 0],
    [2, 0],
    [32, 0],
    [8.125, 0],
    [3, 4],
    [3, 4],
    [2, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [1e-20, 0],
    [4096, 1],
    [4096, 1],
    [minimumNormal + 2 ** -149, 0],
    [-0, 0]
  ] as const;
  const firstSigmas = [3, 1, 1, 1, 0, 0, 1, -1, 1, 1, 0, 0, 2 ** -16, 0, 0];
  const secondSigmas = [4, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0];
  const radii = [5, 2, 32, 8, 5, 4, 0, 1, 1, Infinity, 0, 4096, 4096, 0, 0];
  const sigmaSource = source('float32', firstSigmas);
  const outputs = harness.createOutputs(origins.length);
  graph.add(
    new GPUProbabilisticGeometry({
      spatialContext: SPATIAL_CONTEXT,
      points: source('float32x2', origins.flat()).view,
      standardDeviation: sigmaSource.view,
      predicate: {
        kind: 'distance',
        otherPoints: source('float32x2', others.flat()).view,
        otherStandardDeviation: source('float32', secondSigmas).view,
        radii: source('float32', radii).view
      },
      output: outputs.output
    })
  );
  const compiled = harness.compile();
  const expected = origins.map((point, index) =>
    index >= 7 && index <= 9
      ? NaN
      : distanceProbability(
          point,
          others[index],
          firstSigmas[index],
          secondSigmas[index],
          radii[index]
        )
  );
  for (const replay of [false, true]) {
    if (replay) {
      sigmaSource.buffer.write(new Float32Array([-1]), sigmaSource.view.byteOffset);
      expected[0] = NaN;
    }
    submitGraph(device, compiled, undefined);
    const results = await outputs.read();
    expect(results.approximation).toBe(0);
    expect(results.unresolvedCount).toBe(replay ? 4 : 3);
    expect(results.validity).toEqual(expected.map(value => Number(Number.isFinite(value))));
    for (const [index, value] of expected.entries()) {
      if (index === 12) {
        // sqrt(4096^2 + 1) exceeds the radius by almost eight sigmas.
        for (const actual of [results.probabilities[index], ...results.intervals.slice(24, 26)]) {
          expectPositiveTail(actual, value, 0.002);
        }
        continue;
      }
      expectProbability(results.probabilities[index], value);
      expectProbability(results.intervals[index * 2], value);
      expectProbability(results.intervals[index * 2 + 1], value);
    }
  }
});

it('uses directed half-planes, enclosing capsule bounds and exact deterministic special cases', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, onTestFinished);
  const {graph, source} = harness;
  const points = [
    [2, 3],
    [2, 3],
    [2, 6],
    [2, 0],
    [0, 0],
    [44, 33],
    [0, -9]
  ] as const;
  const starts = [
    [0, 0],
    [2, 0],
    [2, 1],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0]
  ] as const;
  const ends = [
    [2, 0],
    [0, 0],
    [6, 4],
    [1, 0],
    [0, 0],
    [88, 66],
    [1, 0]
  ] as const;
  const deviations = [3, 3, 4, 0, 1, 0, 1];
  const halfPlanes = harness.createOutputs(points.length);
  graph.add(
    new GPUProbabilisticGeometry({
      id: 'half-planes',
      spatialContext: SPATIAL_CONTEXT,
      points: source('float32x2', points.flat()).view,
      standardDeviation: source('float32', deviations).view,
      predicate: {
        kind: 'half-plane',
        lineStarts: source('float32x2', starts.flat()).view,
        lineEnds: source('float32x2', ends.flat()).view
      },
      output: halfPlanes.output
    })
  );

  const segmentPoints = [
    [0, 0],
    [0, 0],
    [3, 0],
    [3, 1],
    [0, 0],
    [1, 0],
    [44, 33],
    [0, 10]
  ] as const;
  const segmentStarts = [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [-1, 0]
  ] as const;
  const segmentEnds = [
    [2, 0],
    [0, 0],
    [2, 0],
    [2, 0],
    [2, 0],
    [2, 0],
    [88, 66],
    [1, 0]
  ] as const;
  const segmentSigmas = [1, 1, 0, 0, 1, 1, 1e-7, 1];
  const segmentRadii = [1, 1, 1, 1, -1, 0, 1e-7, 1];
  const segments = harness.createOutputs(segmentPoints.length);
  graph.add(
    new GPUProbabilisticGeometry({
      id: 'segment-buffers',
      spatialContext: SPATIAL_CONTEXT,
      points: source('float32x2', segmentPoints.flat()).view,
      standardDeviation: source('float32', segmentSigmas).view,
      predicate: {
        kind: 'segment-buffer',
        lineStarts: source('float32x2', segmentStarts.flat()).view,
        lineEnds: source('float32x2', segmentEnds.flat()).view,
        radii: source('float32', segmentRadii).view
      },
      output: segments.output
    })
  );
  const compiled = harness.compile();
  submitGraph(device, compiled, undefined);
  const lineResults = await halfPlanes.read();
  expect(lineResults.validity).toEqual([1, 1, 1, 1, 0, 1, 1]);
  expect(lineResults.unresolvedCount).toBe(1);
  expect(lineResults.approximation).toBe(0);
  for (const [index, point] of points.entries()) {
    const expected = halfPlaneProbability(point, starts[index], ends[index], deviations[index]);
    if (index === 6) {
      for (const actual of [
        lineResults.probabilities[index],
        ...lineResults.intervals.slice(12, 14)
      ]) {
        expectPositiveTail(actual, 1.12858840595384e-19, 2e-5);
      }
      continue;
    }
    expectProbability(lineResults.probabilities[index], expected);
    expectProbability(lineResults.intervals[2 * index], expected);
    expectProbability(lineResults.intervals[2 * index + 1], expected);
  }

  const capsule = await segments.read();
  expect(capsule.validity).toEqual([1, 1, 1, 1, 0, 1, 1, 1]);
  expect(capsule.unresolvedCount).toBe(1);
  expect(capsule.approximation).toBe(1);
  for (const [index, point] of segmentPoints.entries()) {
    const expected =
      index === 4
        ? NaN
        : segmentBufferProbability(
            point,
            segmentStarts[index],
            segmentEnds[index],
            segmentSigmas[index],
            segmentRadii[index]
          );
    const lower = capsule.intervals[index * 2];
    const upper = capsule.intervals[index * 2 + 1];
    if (index === 0) {
      const inset = Math.SQRT1_2;
      const expectedLower =
        normalMass(0, 2) * normalMass(-1, 1) +
        (normalMass(-inset, 0) + normalMass(2, 2 + inset)) * normalMass(-inset, inset);
      const expectedUpper = normalMass(-1, 3) * normalMass(-1, 1);
      expectProbability(lower, expectedLower);
      expectProbability(upper, expectedUpper);
      expect(lower).toBeLessThan(expected);
      expect(upper).toBeGreaterThan(expected);
      expectProbability(capsule.probabilities[index], (expectedLower + expectedUpper) / 2);
    } else if (index === 7) {
      const transverse = normalMass(-11, -9);
      const central = 0.682689492137086 * transverse;
      const outer = 0.954499736103642 * transverse;
      expectPositiveTail(upper, outer, 2e-5);
      expect(lower).toBeGreaterThan(0);
      expect(lower / central).toBeGreaterThan(0.99998);
      expect(lower / expected).toBeLessThanOrEqual(1.00002);
      expect(upper / expected).toBeGreaterThanOrEqual(0.99998);
    } else {
      expectProbability(lower, expected);
      expectProbability(upper, expected);
      expectProbability(capsule.probabilities[index], expected);
    }
  }
});

function packPolygons(
  source: ReturnType<typeof createHarness>['source'],
  rows: readonly Multipolygon[]
): GPUProbabilisticGeometryPolygon {
  const geometryOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  const positions: number[] = [];
  for (const geometry of rows) {
    for (const polygon of geometry) {
      for (const ring of polygon) {
        for (const [x, y] of ring) positions.push(x, y);
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    geometryOffsets.push(polygonOffsets.length - 1);
  }
  return {
    geometryOffsets: source('uint32', geometryOffsets).view,
    polygonOffsets: source('uint32', polygonOffsets).view,
    ringOffsets: source('uint32', ringOffsets).view,
    positions: source('float32x2', positions).view
  };
}

it('samples containment and common-draw intersections with holes, empty geometry and invalid rows', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, onTestFinished);
  const {graph, source} = harness;
  const sampleCount = 2048;
  const scenario = 17;
  const means = [
    [0, 0],
    [0, 0],
    [1, 0],
    [-3.5, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
    [500_000, 0],
    [0, 0],
    [1, 0.25]
  ] as const;
  const sigmas = [1, 0, 0, 0, 1, 1, -1, 1, 0.001, 0.001, 0];
  const shellAndHole = [[rectangle(-2, -2, 2, 2), rectangle(-1, -1, 1, 1)]];
  const oversizedRing = Array.from({length: 257}, (_, index) => {
    const angle = (index * 2 * Math.PI) / 257;
    return [Math.cos(angle), Math.sin(angle)] as const;
  });
  const rightHalf = [[rectangle(0, -10, 10, 10)]];
  const upperHalf = [[rectangle(-10, 0, 10, 10)]];
  const outer = [[rectangle(-10, -10, 10, 10)]];
  const first: Multipolygon[] = [
    rightHalf,
    shellAndHole,
    shellAndHole,
    [[rectangle(0, 0, 1, 1)], [rectangle(-4, -1, -3, 1)]],
    [],
    [[oversizedRing]],
    rightHalf,
    upperHalf,
    [[rectangle(500_000, -1, 500_001, 1)]],
    [[rectangle(0, -1, 1, 1)]],
    [
      [
        [
          [0, 0],
          [2, 2],
          [0, 2],
          [2, 0]
        ]
      ]
    ]
  ];
  const second: Multipolygon[] = [
    [[rectangle(0.5, -10, 10, 10)]],
    outer,
    outer,
    outer,
    outer,
    outer,
    outer,
    rightHalf,
    [[rectangle(499_999, -2, 500_002, 2)]],
    outer,
    outer
  ];
  const parameterSource = source(
    'uint32',
    getGPUProbabilisticGeometryParameterValues(23, scenario)
  );
  const polygon = packPolygons(source, first);
  const intersection = packPolygons(source, second);
  const points = source('float32x2', means.flat()).view;
  const standardDeviation = source('float32', sigmas).view;
  const routes = [false, true].map(intersect => {
    const outputs = harness.createOutputs(means.length);
    graph.add(
      new GPUProbabilisticGeometry({
        id: intersect ? 'intersection' : 'containment',
        spatialContext: SPATIAL_CONTEXT,
        points,
        standardDeviation,
        predicate: {
          kind: 'polygon',
          polygon,
          sampleCount,
          parameters: parameterSource.view,
          ...(intersect ? {intersection} : {})
        },
        output: outputs.output
      })
    );
    return {intersect, outputs};
  });

  const compiled = harness.compile();
  for (const seed of [23, 550]) {
    parameterSource.buffer.write(
      getGPUProbabilisticGeometryParameterValues(seed, scenario),
      parameterSource.view.byteOffset
    );
    submitGraph(device, compiled, undefined);
    for (const {intersect, outputs} of routes) {
      const results = await outputs.read();
      expect(results.validity).toEqual([1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1]);
      expect(results.approximation).toBe(1);
      expect(results.unresolvedCount).toBe(3);
      const independentAnalytic = normalMass(intersect ? 0.5 : 0, 10) * normalMass(-10, 10);
      const stochasticHalfWidth = Math.sqrt(Math.log(40) / (2 * sampleCount));
      // The pin below provides exact parity. Use twice the Hoeffding half-width for the
      // separate distribution check so a valid sequence need not meet a single 95% interval.
      expectProbability(results.probabilities[0], independentAnalytic, 2 * stochasticHalfWidth);
      expectProbability(results.probabilities[7], intersect ? 0.25 : 0.5, 2 * stochasticHalfWidth);
      expectProbability(results.probabilities[9], 0.5, 2 * stochasticHalfWidth);
      expect(results.probabilities[10]).toBe(1);
      for (const [pair, mean] of means.entries()) {
        const expected =
          pair === 5 || pair === 6 || pair === 8
            ? NaN
            : sampledProbability({
                mean,
                sigma: sigmas[pair],
                pair,
                sampleCount,
                seed,
                scenario,
                polygon: first[pair],
                ...(intersect ? {intersection: second[pair]} : {})
              });
        const halfWidth = sigmas[pair] === 0 ? 0 : stochasticHalfWidth;
        // The test geometries are axis-aligned and safely resolve the pinned counter draws.
        expectProbability(results.probabilities[pair], expected, 0);
        expectProbability(results.intervals[2 * pair], Math.max(0, expected - halfWidth), 1e-6);
        expectProbability(results.intervals[2 * pair + 1], Math.min(1, expected + halfWidth), 1e-6);
      }
    }
  }
});

it('pins an independent two-axis draw and rejects a backwards offset on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, onTestFinished);
  const {graph, source} = harness;
  const polygon = packPolygons(source, [
    [[rectangle(0, 1, 0.05, 1.125)]],
    [[rectangle(-1, -1, 1, 1)]]
  ]);
  const offsets = source('uint32', [0, 1, 2]);
  const parameters = source('uint32', [0, 0]);
  const outputs = harness.createOutputs(2);
  graph.add(
    new GPUProbabilisticGeometry({
      spatialContext: SPATIAL_CONTEXT,
      points: source('float32x2', [0, 0, 0, 0]).view,
      standardDeviation: source('float32', [1, 0]).view,
      predicate: {
        kind: 'polygon',
        polygon: {...polygon, geometryOffsets: offsets.view},
        sampleCount: 1,
        parameters: parameters.view
      },
      output: outputs.output
    })
  );
  const compiled = harness.compile();
  // Independently generated counter-random-stream goldens for (scenario, pair, step) = (0,0,0):
  // seed 0, axes 0 and 1 give f32 bits 0x3c8bb820 (~0.017) and 0x3f892f54 (~1.072).
  // Seed 1, axis 0 gives 0x3ee00a16 (~0.438), so it misses regardless of axis 1.
  submitGraph(device, compiled, undefined);
  expect((await outputs.read()).probabilities).toEqual([1, 1]);
  parameters.buffer.write(new Uint32Array([1, 0]), parameters.view.byteOffset);
  submitGraph(device, compiled, undefined);
  expect((await outputs.read()).probabilities).toEqual([0, 1]);
  offsets.buffer.write(new Uint32Array([0, 3, 2]), offsets.view.byteOffset);
  submitGraph(device, compiled, undefined);
  const malformed = await outputs.read();
  expect(malformed.probabilities).toEqual([NaN, NaN]);
  expect(malformed.validity).toEqual([0, 0]);
  expect(malformed.unresolvedCount).toBe(2);
});

it('clears status for an empty batch without touching caller output capacity', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, onTestFinished);
  const {graph, source} = harness;
  const outputs = harness.createOutputs(0);
  const points = source('float32x2', []).view;
  graph.add(
    new GPUProbabilisticGeometry({
      spatialContext: SPATIAL_CONTEXT,
      points,
      standardDeviation: source('float32', []).view,
      predicate: {kind: 'half-plane', lineStarts: points, lineEnds: points},
      output: outputs.output
    })
  );
  const compiled = harness.compile();
  submitGraph(device, compiled, undefined);
  expect(await outputs.read()).toEqual({
    probabilities: [],
    intervals: [],
    validity: [],
    approximation: 0,
    unresolvedCount: 0
  });
});

it('registers caller-buffer cleanup before a graph compilation failure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cleanups: (() => void)[] = [];
  const harness = createHarness(device, cleanup => cleanups.push(cleanup));
  const {buffer} = harness.source('float32', [1]);
  const compile = vi.spyOn(harness.graph, 'compile').mockImplementation(() => {
    throw new Error('fixture compilation failure');
  });
  try {
    expect(() => harness.compile()).toThrow('fixture compilation failure');
    expect(cleanups).toHaveLength(1);
    cleanups.pop()?.();
    expect(buffer.destroyed).toBe(true);
  } finally {
    compile.mockRestore();
    for (const cleanup of cleanups) cleanup();
  }
});
