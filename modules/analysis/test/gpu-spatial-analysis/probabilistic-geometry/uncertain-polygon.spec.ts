// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUProbabilisticGeometry} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry';
import {getGPUProbabilisticGeometryParameterValues} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {type Multipolygon, rectangle} from './probabilistic-geometry-oracle';
import {
  COVARIANCE_ERRORS,
  INDEPENDENT_ERRORS,
  type Point,
  RECTANGLE,
  sampleUncertainPolygon,
  type VertexErrors
} from './uncertain-polygon-oracle';

const SPATIAL_CONTEXT = {coordinateSpace: 'planar', metric: 'native'} as const;
const SEED = 23;
const SCENARIO = 9;
const GUARD = 73;

function swapAxes([horizontal, vertical]: Point): Point {
  return [vertical, horizontal];
}

function covarianceNormal(seed: number, step: number): number {
  return getCounterRandomSample({seed, scenario: SCENARIO, cell: 0, step, draw: 4}).normal;
}

function createFixture(
  device: Device,
  registerCleanup: (cleanup: () => void) => void,
  geometries: readonly Multipolygon[],
  points: readonly Point[],
  pointDeviations: readonly number[]
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  let sequence = 0;
  registerCleanup(() => {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  });

  type Format = 'float32' | 'float32x2' | 'uint32' | 'uint32x3';
  const components = (format: Format) =>
    format === 'float32x2' ? 2 : format === 'uint32x3' ? 3 : 1;
  const isUint32 = (format: Format) => format === 'uint32' || format === 'uint32x3';
  const array = (format: Format, elements: number) =>
    isUint32(format) ? new Uint32Array(elements) : new Float32Array(elements);

  const viewWithPrefix = <ViewFormat extends Format>(
    buffer: Buffer,
    format: ViewFormat,
    length: number
  ) => {
    const backing = importGraphBuffer(
      graph,
      `uncertain-polygon-${sequence++}`,
      buffer,
      format,
      length + 1
    );
    return graph.createDataView(backing.buffer, {
      format,
      length,
      byteOffset: components(format) * 4
    });
  };
  const source = <ViewFormat extends Format>(format: ViewFormat, values: ArrayLike<number>) => {
    const width = components(format);
    const data = array(format, values.length + width).fill(GUARD);
    data.set(values, width);
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    const view = viewWithPrefix(buffer, format, values.length / width);
    return {
      view,
      write(valuesToWrite: Float32Array | Uint32Array) {
        buffer.write(valuesToWrite, view.byteOffset);
      }
    };
  };
  const destination = <ViewFormat extends Format>(format: ViewFormat, rows: number, tail = 0) => {
    const width = components(format);
    const elements = (1 + rows + tail) * width;
    const buffer = createOutputBuffer(device, elements);
    buffers.push(buffer);
    buffer.write(array(format, elements).fill(GUARD));
    return {
      view: viewWithPrefix(buffer, format, rows + tail),
      async read() {
        const values = isUint32(format) ? await readUint32(buffer) : await readFloat32(buffer);
        expect(values.slice(0, width)).toEqual(new Array(width).fill(GUARD));
        expect(values.slice((1 + rows) * width)).toEqual(new Array(tail * width).fill(GUARD));
        return values.slice(width, (1 + rows) * width);
      }
    };
  };

  const geometryOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  const positions: number[] = [];
  for (const geometry of geometries) {
    for (const polygon of geometry) {
      for (const ring of polygon) {
        for (const point of ring) positions.push(...point);
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    geometryOffsets.push(polygonOffsets.length - 1);
  }

  const geometryOffsetsSource = source('uint32', geometryOffsets);
  const parameters = source('uint32', getGPUProbabilisticGeometryParameterValues(SEED, SCENARIO));
  const probability = destination('float32', points.length, 1);
  const probabilityInterval = destination('float32x2', points.length, 1);
  const validity = destination('uint32', points.length, 1);
  const drawCounts = destination('uint32x3', points.length, 1);
  const approximation = destination('uint32', 1);
  const unresolvedCount = destination('uint32', 1);
  return {
    graph,
    source,
    parameters,
    geometryOffsetsSource,
    props: {
      spatialContext: SPATIAL_CONTEXT,
      points: source('float32x2', points.flat()).view,
      standardDeviation: source('float32', pointDeviations).view,
      output: {
        probability: probability.view,
        probabilityInterval: probabilityInterval.view,
        validity: validity.view,
        drawCounts: drawCounts.view,
        status: {approximation: approximation.view, unresolvedCount: unresolvedCount.view}
      }
    },
    predicate: {
      kind: 'polygon' as const,
      polygon: {
        geometryOffsets: geometryOffsetsSource.view,
        polygonOffsets: source('uint32', polygonOffsets).view,
        ringOffsets: source('uint32', ringOffsets).view,
        positions: source('float32x2', positions).view
      },
      parameters: parameters.view
    },
    compile() {
      compiled = graph.compile();
      return compiled;
    },
    async read() {
      return {
        probability: await probability.read(),
        probabilityInterval: await probabilityInterval.read(),
        validity: await validity.read(),
        drawCounts: await drawCounts.read(),
        approximation: (await approximation.read())[0],
        unresolvedCount: (await unresolvedCount.read())[0]
      };
    }
  };
}

function expectEstimate(
  result: Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>,
  row: number,
  expected: number,
  sampleCount: number
) {
  const estimate = result.probability[row];
  expect(Number.isFinite(estimate)).toBe(true);
  // Float64 geometry can differ from the rounded samples on device by at most two votes
  // on these fixtures. Check the interval separately from the observed GPU estimate.
  expect(Math.abs(estimate - expected)).toBeLessThanOrEqual(2 / sampleCount);
  const radius = Math.sqrt(Math.log(40) / (2 * sampleCount));
  expect(result.probabilityInterval[2 * row]).toBeCloseTo(Math.max(0, estimate - radius), 6);
  expect(result.probabilityInterval[2 * row + 1]).toBeCloseTo(Math.min(1, estimate + radius), 6);
}

it('samples independent endpoints and independently moving query points and republishes diagnostics on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 1024;
  const geometries = [[[RECTANGLE]], [[RECTANGLE.map(swapAxes)]], []];
  const points = [
    [0.5, 0],
    [1, 0.25],
    [1, 1]
  ] as const;
  const fixture = createFixture(device, onTestFinished, geometries, points, [0, 0.2, 0]);
  const verticalDeviations = INDEPENDENT_ERRORS.standardDeviation.map(swapAxes);
  const standardDeviation = fixture.source('float32x2', [
    ...INDEPENDENT_ERRORS.standardDeviation.flat(),
    ...verticalDeviations.flat()
  ]);
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount,
        vertexUncertainty: {kind: 'independent', standardDeviation: standardDeviation.view}
      }
    })
  );
  const compiled = fixture.compile();
  submitGraph(device, compiled, undefined);

  const expected = (pair: number, scenario: number) =>
    sampleUncertainPolygon({
      point: points[pair],
      pointDeviation: pair === 1 ? Math.fround(0.2) : 0,
      polygon: geometries[pair],
      uncertainty:
        pair === 1
          ? {kind: 'independent', standardDeviation: verticalDeviations}
          : INDEPENDENT_ERRORS,
      pair,
      vertexOffset: 4 * pair,
      sampleCount,
      seed: SEED,
      scenario
    });
  const first = await fixture.read();
  expect(first.validity).toEqual([1, 1, 1]);
  expect(first.drawCounts).toEqual(new Array(9).fill(0));
  expect(first.approximation).toBe(1);
  expect(first.unresolvedCount).toBe(0);
  // The y-only vertex errors move the horizontal edge. Point error alone puts
  // y below the fixed edge about 10.6% of the time: Phi(-0.25 / 0.2).
  expect(first.probability[1]).toBeGreaterThan(0.22);
  expectEstimate(first, 0, expected(0, SCENARIO), sampleCount);
  expectEstimate(first, 1, expected(1, SCENARIO), sampleCount);
  expect(first.probability[2]).toBe(0);
  expect(first.probabilityInterval.slice(4, 6)).toEqual([0, 0]);

  standardDeviation.write(new Float32Array([-1]));
  fixture.parameters.write(getGPUProbabilisticGeometryParameterValues(SEED, SCENARIO + 1));
  submitGraph(device, compiled, undefined);
  const replay = await fixture.read();
  expect(replay.validity).toEqual([0, 1, 1]);
  expect(replay.unresolvedCount).toBe(1);
  expect(replay.drawCounts).toEqual([sampleCount, 0, 0, 0, 0, 0, 0, 0, 0]);
  expect(replay.probability[0]).toBeNaN();
  expect(replay.probabilityInterval[0]).toBeNaN();
  expect(replay.probabilityInterval[1]).toBeNaN();
  expectEstimate(replay, 1, expected(1, SCENARIO + 1), sampleCount);
});

it('shares signed covariance factors across vertices with vertex-major loading strides', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 1024;
  const geometries = [[[RECTANGLE]], [[RECTANGLE.map(swapAxes)]]];
  const points = [
    [0.5, 2],
    [0, 0.1]
  ] as const;
  const fixture = createFixture(device, onTestFinished, geometries, points, [0, 0]);
  const rotated = COVARIANCE_ERRORS.covarianceFactor.map(loadings => loadings.map(swapAxes));
  const allLoadings = [...COVARIANCE_ERRORS.covarianceFactor, ...rotated].flat(2);
  const covarianceFactor = fixture.source('float32x2', allLoadings);

  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount: 2,
          covarianceFactor: covarianceFactor.view
        }
      }
    })
  );
  const compiled = fixture.compile();
  submitGraph(device, compiled, undefined);
  const result = await fixture.read();
  expect(result.validity).toEqual([1, 1]);
  expect(result.drawCounts).toEqual(new Array(6).fill(0));
  expect(result.unresolvedCount).toBe(0);
  // At y = 2, interpolating the edge retains -0.5 of factor zero.
  // Dropping that factor would leave P(Z > 2), about 2.3%.
  expect(result.probability[0]).toBeGreaterThan(0.1);
  expect(result.probability[1]).toBeGreaterThan(0.2);
  const uncertainties: readonly VertexErrors[] = [
    COVARIANCE_ERRORS,
    {kind: 'covariance-factor', covarianceFactor: rotated}
  ];
  for (const [row, uncertainty] of uncertainties.entries()) {
    const [horizontal, vertical] = points[row];
    const expected = sampleUncertainPolygon({
      point: [Math.fround(horizontal), Math.fround(vertical)],
      polygon: geometries[row],
      uncertainty,
      sampleCount,
      seed: SEED,
      scenario: SCENARIO
    });
    expectEstimate(result, row, expected, sampleCount);
  }

  covarianceFactor.write(new Float32Array(allLoadings.length));
  submitGraph(device, compiled, undefined);
  const fixed = await fixture.read();
  expect(fixed.probability).toEqual([0, 0]);
  expect(fixed.probabilityInterval).toEqual([0, 0, 0, 0]);
  expect(fixed.validity).toEqual([1, 1]);

  covarianceFactor.write(new Float32Array([NaN]));
  submitGraph(device, compiled, undefined);
  const invalid = await fixture.read();
  expect(invalid.validity).toEqual([0, 1]);
  expect(invalid.drawCounts).toEqual([sampleCount, 0, 0, 0, 0, 0]);
  expect(invalid.probability[0]).toBeNaN();
  expect(invalid.probability[1]).toBe(0);
});

it('distinguishes exact hits, certified and unresolved boundaries, coarse coordinates and malformed rings', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 17;
  const square = [[rectangle(0, 0, 4, 4)]];
  const triangle = [
    [
      [
        [0, 0],
        [4, 0],
        [0, 4]
      ]
    ]
  ] as const;
  const far = 2 ** 20;
  const shifted = [[rectangle(far, 0, far + 4, 4)]];
  const shortRing = [
    [
      [
        [0, 0],
        [4, 0]
      ]
    ]
  ] as const;
  const withHole = [[rectangle(0, 0, 4, 4), rectangle(1, 1, 3, 3)]];
  const union = [square[0], [rectangle(1, 1, 3, 3)]];
  const points = [
    [1, 1],
    [-1, 1],
    [0, 1],
    [2, 2],
    [far + 1, 1],
    [1, 1],
    [2, 2],
    [1, 2]
  ] as const;
  const fixture = createFixture(
    device,
    onTestFinished,
    [square, square, square, triangle, shifted, shortRing, withHole, union],
    points,
    new Array(points.length).fill(0)
  );
  const deviations = new Float32Array(2 * (3 * 4 + 3 + 4 + 2 + 8 + 8));
  deviations[2 * (3 * 4 + 3)] = 2 ** -10;
  const standardDeviation = fixture.source('float32x2', deviations);
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount,
        vertexUncertainty: {kind: 'independent', standardDeviation: standardDeviation.view}
      }
    })
  );
  const compiled = fixture.compile();
  submitGraph(device, compiled, undefined);
  const result = await fixture.read();
  expect(result.validity).toEqual([1, 1, 1, 0, 0, 0, 1, 1]);
  expect(result.drawCounts).toEqual([
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    sampleCount,
    0,
    sampleCount,
    0,
    0,
    sampleCount,
    0,
    sampleCount,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    sampleCount
  ]);
  expect(result.unresolvedCount).toBe(3);
  expect(result.probability.slice(0, 3)).toEqual([1, 0, 1]);
  expect(result.probabilityInterval.slice(0, 6)).toEqual([1, 1, 0, 0, 1, 1]);
  expect(result.probability[6]).toBe(0);
  expect(result.probabilityInterval.slice(12, 14)).toEqual([0, 0]);
  // This query lies strictly inside the larger square, on the smaller square's ring.
  expect(result.probability[7]).toBe(1);
  expect(result.probabilityInterval.slice(14, 16)).toEqual([1, 1]);
  for (const missing of [
    ...result.probability.slice(3, 6),
    ...result.probabilityInterval.slice(6, 12)
  ]) {
    expect(missing).toBeNaN();
  }

  fixture.geometryOffsetsSource.write(new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 10]));
  submitGraph(device, compiled, undefined);
  const malformed = await fixture.read();
  expect(malformed.validity).toEqual(new Array(points.length).fill(0));
  expect(malformed.unresolvedCount).toBe(points.length);
  expect(malformed.drawCounts).toEqual(points.flatMap(() => [sampleCount, 0, 0]));
});

it('clears aggregate status and leaves caller capacity untouched for an empty batch', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, onTestFinished, [], [], []);
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        vertexUncertainty: {
          kind: 'independent',
          standardDeviation: fixture.source('float32x2', []).view
        }
      }
    })
  );
  submitGraph(device, fixture.compile(), undefined);
  const result = await fixture.read();
  expect(result).toEqual({
    probability: [],
    probabilityInterval: [],
    validity: [],
    drawCounts: [],
    approximation: 0,
    unresolvedCount: 0
  });
});

function findCovarianceDraws(
  sampleCount: number,
  accept: (translations: readonly number[]) => boolean
): {seed: number; translations: number[]} {
  for (let seed = SEED; seed < SEED + 128; seed++) {
    const translations = Array.from({length: sampleCount}, (_, step) =>
      covarianceNormal(seed, step)
    );
    if (accept(translations)) return {seed, translations};
  }
  throw new Error('No seeded covariance fixture satisfies the requested draw conditions');
}

it('withholds a sampled boundary when float32 rounding erases a translation residual', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {
    seed,
    translations: [translation]
  } = findCovarianceDraws(1, ([normal]) => normal >= 1 && normal <= 1.5);
  const leftEdge = 2 ** -26;
  const exactLeftEdge = translation + leftEdge;
  expect(exactLeftEdge).toBeGreaterThan(translation);
  expect(Math.fround(exactLeftEdge)).toBe(translation);
  const fixture = createFixture(
    device,
    onTestFinished,
    [[[rectangle(leftEdge, -1, 1, 1)]]],
    [[translation, 0]],
    [0]
  );
  const covarianceFactor = fixture.source('float32x2', [1, 0, 1, 0, 1, 0, 1, 0]);
  fixture.parameters.write(getGPUProbabilisticGeometryParameterValues(seed, SCENARIO));
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount: 1,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount: 1,
          covarianceFactor: covarianceFactor.view
        }
      }
    })
  );
  submitGraph(device, fixture.compile(), undefined);
  const result = await fixture.read();
  expect(result.drawCounts).toEqual([0, 1, 0]);
  expect(result.validity).toEqual([0]);
  expect(result.unresolvedCount).toBe(1);
  expect(result.probability[0]).toBeNaN();
  expect(result.probabilityInterval).toEqual([NaN, NaN]);
});

it('counts partial component contacts and unresolved incidences from the seeded draws', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sampleCount = 64;
  // Keep every draw comfortably away from the endpoints so the expected incidence is
  // independent of the GPU's rounding in the tangential coordinates.
  const {seed, translations} = findCovarianceDraws(
    sampleCount,
    values =>
      values.every(value => Math.abs(Math.abs(value) - 1) > 1e-4) &&
      values.some(value => Math.abs(value) < 1) &&
      values.some(value => Math.abs(value) > 1)
  );
  const incidenceCount = translations.filter(value => Math.abs(value) < 1).length;
  expect(incidenceCount).toBeGreaterThan(0);
  expect(incidenceCount).toBeLessThan(sampleCount);
  const horizontal = [[rectangle(-1, 0, 1, 2)]];
  const diagonal = [
    [
      [
        [-1, -1],
        [1, 1],
        [0, -2]
      ]
    ]
  ] as const;
  const fixture = createFixture(
    device,
    onTestFinished,
    [horizontal, diagonal],
    [
      [0, 0],
      [0, 0]
    ],
    [0, 0]
  );
  const covarianceFactor = fixture.source('float32x2', [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1]);
  fixture.parameters.write(getGPUProbabilisticGeometryParameterValues(seed, SCENARIO));
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount: 1,
          covarianceFactor: covarianceFactor.view
        }
      }
    })
  );
  submitGraph(device, fixture.compile(), undefined);
  const result = await fixture.read();
  // The query is on the horizontal edge or its diagonal counterpart exactly when
  // |translation| < 1. The horizontal contact is certified and the diagonal is unresolved.
  expect(result.drawCounts).toEqual([0, 0, incidenceCount, 0, incidenceCount, 0]);
  expect(result.validity).toEqual([1, 0]);
  expect(result.unresolvedCount).toBe(1);
  expect(result.probability[0]).toBe(incidenceCount / sampleCount);
  expectEstimate(result, 0, incidenceCount / sampleCount, sampleCount);
  expect(result.probability[1]).toBeNaN();
  expect(result.probabilityInterval.slice(2)).toEqual([NaN, NaN]);
});

it('evaluates an empty geometry against a point with unbound zero-row covariance input', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, onTestFinished, [[]], [[1, 1]], [0]);
  const covarianceFactor = fixture.source('float32x2', []);
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        sampleCount: 3,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount: 16,
          covarianceFactor: covarianceFactor.view
        }
      }
    })
  );
  submitGraph(device, fixture.compile(), undefined);
  expect(await fixture.read()).toEqual({
    probability: [0],
    probabilityInterval: [0, 0],
    validity: [1],
    drawCounts: [0, 0, 0],
    approximation: 1,
    unresolvedCount: 0
  });
});
