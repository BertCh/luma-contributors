// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUProbabilisticGeometry} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry';
import {getGPUProbabilisticGeometryParameterValues} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/probabilistic-geometry-parameters';
import {getGPUSpatialBlockRangeParameterValues} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-range-parameters';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  AREA_MIXED_AXIS_LOADINGS,
  AREA_TRIANGLE,
  AREA_TRIANGLE_DEVIATIONS,
  AREA_WITH_HOLE,
  ASYMMETRIC_LOADING_TRIANGLE,
  ASYMMETRIC_LOADINGS,
  CANCELLING_AREA_TRIANGLE,
  CANCELLING_PROJECTION_LOADINGS,
  CANCELLING_PROJECTION_TRIANGLE,
  HOLE_AREA_LOADINGS,
  referenceAreaVariance,
  rotateAreaTriangle,
  TINY_AREA_TRIANGLE,
  TRANSLATED_AREA_TRIANGLE,
  TRANSLATION_LOADINGS
} from './area-variance-oracle';
import {INDEPENDENT_ERRORS, RECTANGLE, sampleUncertainPolygon} from './uncertain-polygon-oracle';

const GUARD = 73;
const SAMPLE_COUNT = 17;
const SEED = 23;
const SCENARIO = 9;
const TOLERANCE = 1e-5;
const SPATIAL_CONTEXT = {coordinateSpace: 'planar', metric: 'native'} as const;

type Format = 'float32' | 'float32x2' | 'uint32' | 'uint32x3';
const components = (format: Format) => (format === 'float32x2' ? 2 : format === 'uint32x3' ? 3 : 1);
const isUnsigned = (format: Format) => format === 'uint32' || format === 'uint32x3';

function createFixture(
  device: Device,
  onTestFinished: (cleanup: () => void) => void,
  geometry: {
    geometryOffsets: readonly number[];
    polygonOffsets: readonly number[];
    ringOffsets: readonly number[];
    positions: readonly number[];
    points: readonly number[];
  }
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  let sequence = 0;
  onTestFinished(() => {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  });

  const makeView = <ViewFormat extends Format>(
    buffer: Buffer,
    format: ViewFormat,
    length: number
  ) => {
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, `area-test-${sequence++}`, buffer, format, length + 1);
    return graph.createDataView(backing.buffer, {
      format,
      length,
      byteOffset: 4 * components(format)
    });
  };
  const source = <ViewFormat extends Format>(format: ViewFormat, values: ArrayLike<number>) => {
    const width = components(format);
    const elementCount = width + Math.max(width, values.length);
    const data = isUnsigned(format)
      ? new Uint32Array(elementCount)
      : new Float32Array(elementCount);
    data.fill(GUARD);
    data.set(values, width);
    const buffer = createInputBuffer(device, data);
    const view = makeView(buffer, format, values.length / width);
    return {
      view,
      write(replacement: Float32Array | Uint32Array, wordOffset = 0) {
        buffer.write(replacement, view.byteOffset + 4 * wordOffset);
      }
    };
  };
  const destination = <ViewFormat extends Format>(format: ViewFormat, rows: number, tail = 0) => {
    const width = components(format);
    const elementCount = width * (1 + rows + tail);
    const buffer = createOutputBuffer(device, elementCount);
    const data = isUnsigned(format)
      ? new Uint32Array(elementCount)
      : new Float32Array(elementCount);
    buffer.write(data.fill(GUARD));
    const guardWord = new Uint32Array(data.buffer)[0];
    const read = async (raw = false) => {
      const values =
        raw || isUnsigned(format) ? await readUint32(buffer) : await readFloat32(buffer);
      const guard = raw ? guardWord : GUARD;
      expect(values.slice(0, width)).toEqual(new Array(width).fill(guard));
      expect(values.slice((rows + 1) * width)).toEqual(new Array(tail * width).fill(guard));
      return values.slice(width, (rows + 1) * width);
    };
    return {view: makeView(buffer, format, rows + tail), read};
  };

  const pairCount = geometry.points.length / 2;
  const geometryOffsets = source('uint32', geometry.geometryOffsets);
  const positions = source('float32x2', geometry.positions);
  const parameters = source('uint32', getGPUProbabilisticGeometryParameterValues(SEED, SCENARIO));
  const props = {
    spatialContext: SPATIAL_CONTEXT,
    points: source('float32x2', geometry.points).view,
    standardDeviation: source('float32', Array<number>(pairCount).fill(0)).view
  };
  const predicate = {
    kind: 'polygon' as const,
    parameters: parameters.view,
    sampleCount: SAMPLE_COUNT,
    polygon: {
      geometryOffsets: geometryOffsets.view,
      polygonOffsets: source('uint32', geometry.polygonOffsets).view,
      ringOffsets: source('uint32', geometry.ringOffsets).view,
      positions: positions.view
    }
  };
  return {
    graph,
    props,
    predicate,
    source,
    destination,
    geometryOffsets,
    positions,
    parameters,
    createContainmentOutput() {
      const probability = destination('float32', pairCount, 1);
      const probabilityInterval = destination('float32x2', pairCount, 1);
      const validity = destination('uint32', pairCount, 1);
      const drawCounts = destination('uint32x3', pairCount, 1);
      const approximation = destination('uint32', 1);
      const unresolvedCount = destination('uint32', 1);
      return {
        output: {
          probability: probability.view,
          probabilityInterval: probabilityInterval.view,
          validity: validity.view,
          drawCounts: drawCounts.view,
          status: {approximation: approximation.view, unresolvedCount: unresolvedCount.view}
        },
        readWords: () =>
          Promise.all([
            probability.read(true),
            probabilityInterval.read(true),
            validity.read(),
            drawCounts.read(),
            approximation.read(),
            unresolvedCount.read()
          ])
      };
    },
    createAreaOutput() {
      const signedArea = destination('float32', pairCount, 1);
      const variance = destination('float32', pairCount, 1);
      const validity = destination('uint32', pairCount, 1);
      const approximation = destination('uint32', 1);
      const unresolvedCount = destination('uint32', 1);
      return {
        output: {
          signedArea: signedArea.view,
          variance: variance.view,
          validity: validity.view,
          status: {approximation: approximation.view, unresolvedCount: unresolvedCount.view}
        },
        async read() {
          return {
            signedArea: await signedArea.read(),
            variance: await variance.read(),
            validity: await validity.read(),
            approximation: (await approximation.read())[0],
            unresolvedCount: (await unresolvedCount.read())[0]
          };
        }
      };
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    }
  };
}

function expectMeasurement(
  result: {signedArea: number[]; variance: number[]; validity: number[]},
  pair: number,
  expected: {signedArea: number; variance: number}
) {
  expect(result.validity[pair]).toBe(1);
  for (const key of ['signedArea', 'variance'] as const) {
    expect(Number.isFinite(result[key][pair])).toBe(true);
    expect(Math.abs(result[key][pair] - expected[key])).toBeLessThanOrEqual(TOLERANCE);
  }
}

it('propagates independent axis errors and keeps all seeded containment words identical on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reversedTriangle = [0, 0, 0, 2, 4, 0];
  const reversedDeviation = [2, 3, 5, 1, 4, 7];
  const wideRing = [...Array.from({length: 33}, (_, column) => [column, 0]).flat(), 32, 2, 0, 2];
  const wideDeviation = new Array<number>(wideRing.length).fill(0);
  wideDeviation[wideDeviation.length - 1] = 1;
  const stochasticQuery = [-0.25, 0] as const;
  const stochasticPair = 5;
  const stochasticVertexOffset = 44;
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 1, 2, 2, 3, 4, 5],
    polygonOffsets: [0, 1, 2, 3, 4, 5],
    ringOffsets: [0, 3, 6, 9, stochasticVertexOffset, 48],
    positions: [
      ...AREA_TRIANGLE,
      ...reversedTriangle,
      ...AREA_TRIANGLE,
      ...wideRing,
      ...RECTANGLE.flat()
    ],
    points: [0.5, 0.5, 0.5, 0.5, 0, 0, NaN, 0, 1, 1, ...stochasticQuery]
  });
  const deviations = fixture.source('float32x2', [
    ...AREA_TRIANGLE_DEVIATIONS,
    ...reversedDeviation,
    ...AREA_TRIANGLE_DEVIATIONS,
    ...wideDeviation,
    ...INDEPENDENT_ERRORS.standardDeviation.flat()
  ]);
  const predicate = {
    ...fixture.predicate,
    vertexUncertainty: {kind: 'independent' as const, standardDeviation: deviations.view}
  };
  const legacy = fixture.createContainmentOutput();
  const enhanced = fixture.createContainmentOutput();
  const area = fixture.createAreaOutput();
  fixture.graph.add(
    new GPUProbabilisticGeometry({...fixture.props, id: 'legacy', predicate, output: legacy.output})
  );
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      id: 'with-area',
      predicate,
      output: {...enhanced.output, areaVariance: area.output}
    })
  );

  fixture.submit();
  const first = await area.read();
  expect(first.approximation).toBe(1);
  expect(first.unresolvedCount).toBe(0);
  const expectedTriangle = referenceAreaVariance(AREA_TRIANGLE, [0, 3], {
    standardDeviation: AREA_TRIANGLE_DEVIATIONS
  });
  expectMeasurement(first, 0, expectedTriangle);
  expectMeasurement(
    first,
    1,
    referenceAreaVariance(reversedTriangle, [0, 3], {
      standardDeviation: reversedDeviation
    })
  );
  expectMeasurement(first, 2, {signedArea: 0, variance: 0});
  expectMeasurement(first, 3, expectedTriangle);
  const wideExpected = referenceAreaVariance(wideRing, [0, 35], {standardDeviation: wideDeviation});
  expect(wideExpected.variance).toBe(256);
  expectMeasurement(first, 4, wideExpected);
  const initialContainment = await enhanced.readWords();
  expect(initialContainment).toEqual(await legacy.readWords());
  expect(initialContainment[0][2]).toBe(0);
  expect(initialContainment[1].slice(4, 6)).toEqual([0, 0]);
  expect(initialContainment[2][2]).toBe(1);
  expect(initialContainment[3].slice(6, 9)).toEqual([0, 0, 0]);
  expect(initialContainment[2][3]).toBe(0); // The NaN query affects only containment.
  expect(initialContainment[3].slice(9, 12)).toEqual([SAMPLE_COUNT, 0, 0]);
  const expectStochasticContainment = (words: number[][], seed: number, scenario: number) => {
    expect(words[2][stochasticPair]).toBe(1);
    expect(words[3].slice(3 * stochasticPair, 3 * stochasticPair + 3)).toEqual([0, 0, 0]);
    const probability = new Float32Array(new Uint32Array([words[0][stochasticPair]]).buffer)[0];
    expect(probability).toBeCloseTo(
      sampleUncertainPolygon({
        point: stochasticQuery,
        polygon: [[RECTANGLE]],
        uncertainty: INDEPENDENT_ERRORS,
        sampleCount: SAMPLE_COUNT,
        seed,
        scenario,
        pair: stochasticPair,
        vertexOffset: stochasticVertexOffset
      }),
      6
    );
  };
  expectStochasticContainment(initialContainment, SEED, SCENARIO);

  deviations.write(new Float32Array([-1]));
  // Finite inputs and finite area, but a projected area deviation beyond sqrt(f32 max).
  fixture.positions.write(new Float32Array([0, 0, 0, 2 ** 60, 2 ** 60, 0]), 6);
  deviations.write(new Float32Array([2 ** 60, 2 ** 60]), 6);
  fixture.parameters.write(getGPUProbabilisticGeometryParameterValues(83, 11));
  fixture.submit();
  const replay = await area.read();
  expect(replay.validity).toEqual([0, 0, 1, 1, 1, 1]);
  expect(replay.approximation).toBe(1);
  expect(replay.unresolvedCount).toBe(2);
  for (const pair of [0, 1]) {
    expect(replay.signedArea[pair]).toBeNaN();
    expect(replay.variance[pair]).toBeNaN();
  }
  expectMeasurement(replay, 4, wideExpected);
  const replayContainment = await enhanced.readWords();
  expect(replayContainment).toEqual(await legacy.readWords());
  expectStochasticContainment(replayContainment, 83, 11);
});

it('projects rectangular covariance factors across rings and polygons before squaring', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const extraTriangle = AREA_TRIANGLE.map((value, word) => value + (word % 2 === 0 ? 40 : -30));
  const factorCount = 16;
  const expandFactors = (loadings: readonly number[]) =>
    Array.from({length: loadings.length / 4}, (_, vertex) => [
      ...loadings.slice(4 * vertex, 4 * vertex + 2),
      ...new Array<number>(2 * (factorCount - 2)).fill(0),
      ...loadings.slice(4 * vertex + 2, 4 * vertex + 4)
    ]).flat();
  const translation = expandFactors(TRANSLATION_LOADINGS);
  // The extra polygon adds 1 to the first factor. Squaring by polygon would yield 32.25.
  const deformation = expandFactors([...HOLE_AREA_LOADINGS, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 1, 3, 3],
    polygonOffsets: [0, 1, 3, 4],
    ringOffsets: [0, 3, 6, 9, 12],
    positions: [...TRANSLATED_AREA_TRIANGLE, ...AREA_WITH_HOLE, ...extraTriangle],
    points: [65, -127, 1, 1, 0, 0]
  });
  const covarianceFactor = fixture.source('float32x2', [...translation, ...deformation]);
  const area = fixture.createAreaOutput();
  const containment = fixture.createContainmentOutput();
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount,
          covarianceFactor: covarianceFactor.view
        }
      },
      output: {...containment.output, areaVariance: area.output}
    })
  );
  fixture.submit();
  const first = await area.read();
  expect(first.approximation).toBe(1);
  expect(first.unresolvedCount).toBe(0);
  expectMeasurement(
    first,
    0,
    referenceAreaVariance(TRANSLATED_AREA_TRIANGLE, [0, 3], {
      factorCount,
      covarianceFactor: translation
    })
  );
  expect(first.variance[0]).toBe(0);
  const expected = referenceAreaVariance([...AREA_WITH_HOLE, ...extraTriangle], [0, 3, 6, 9], {
    factorCount,
    covarianceFactor: deformation
  });
  expect(expected.signedArea).toBe(39);
  expect(expected.variance).toBe(37.25);
  expectMeasurement(first, 1, expected);
  expectMeasurement(first, 2, {signedArea: 0, variance: 0});

  fixture.geometryOffsets.write(new Uint32Array([0, 1, 4, 3]));
  fixture.submit();
  const invalid = await area.read();
  expect(invalid.validity).toEqual([0, 0, 0]);
  expect(invalid.unresolvedCount).toBe(3);
  for (const value of [...invalid.signedArea, ...invalid.variance]) expect(value).toBeNaN();
});

it('preserves thin triangle rotations and publishes small normal areas exactly', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 1, 2, 3, 4, 5],
    polygonOffsets: [0, 1, 2, 3, 4, 5],
    ringOffsets: [0, 3, 6, 9, 12, 15],
    positions: [
      ...[0, 1, 2].flatMap(first => rotateAreaTriangle(CANCELLING_AREA_TRIANGLE, first)),
      ...TINY_AREA_TRIANGLE,
      0,
      0,
      2 ** -64,
      0,
      0,
      2 ** -64
    ],
    points: new Array<number>(10).fill(0)
  });
  const area = fixture.createAreaOutput();
  const containment = fixture.createContainmentOutput();
  const standardDeviation = fixture.source('float32x2', new Float32Array(30));
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        vertexUncertainty: {kind: 'independent', standardDeviation: standardDeviation.view}
      },
      output: {...containment.output, areaVariance: area.output}
    })
  );
  fixture.submit();
  const result = await area.read();
  expect(result.signedArea.slice(0, 4)).toEqual([-0.5, -0.5, -0.5, 2 ** -121]);
  expect(result.variance.slice(0, 4)).toEqual([0, 0, 0, 0]);
  // Withhold the nonzero subnormal area, 2^-129, consistently across devices.
  expect(result.validity).toEqual([1, 1, 1, 1, 0]);
  expect(result.signedArea[4]).toBeNaN();
  expect(result.variance[4]).toBeNaN();
  expect(result.approximation).toBe(1);
  expect(result.unresolvedCount).toBe(1);
});

it('retains a half-unit signed area residual through lane accumulation and the workgroup merge', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positive = [0, 0, 8192, 0, 0, 8192];
  const negative = [0, 0, 0, 8192, 8192, 0];
  const unit = [0, 0, 1, 0, 0, 1];
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 1, 2, 3],
    polygonOffsets: [0, 3, 6, 9],
    ringOffsets: [0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
    positions: [
      ...positive,
      ...unit,
      ...negative,
      ...positive,
      ...negative,
      ...unit,
      ...rotateAreaTriangle(positive, 1),
      ...rotateAreaTriangle(unit, 2),
      ...negative
    ],
    points: new Array<number>(6).fill(0)
  });
  const area = fixture.createAreaOutput();
  const containment = fixture.createContainmentOutput();
  const standardDeviation = fixture.source('float32x2', new Float32Array(54));
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        vertexUncertainty: {kind: 'independent', standardDeviation: standardDeviation.view}
      },
      output: {...containment.output, areaVariance: area.output}
    })
  );
  fixture.submit();
  const result = await area.read();
  expect(result.signedArea).toEqual([0.5, 0.5, 0.5]);
  expect(result.variance).toEqual([0, 0, 0]);
  expect(result.validity).toEqual([1, 1, 1]);
  expect(result.unresolvedCount).toBe(0);
});

it('retains signed covariance products across axes, magnitudes and workgroup lanes', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 1, 2, 3],
    polygonOffsets: [0, 1, 2, 3],
    ringOffsets: [0, 3, 6, 9],
    positions: [
      ...AREA_TRIANGLE,
      ...ASYMMETRIC_LOADING_TRIANGLE,
      ...CANCELLING_PROJECTION_TRIANGLE
    ],
    points: new Array<number>(6).fill(0)
  });
  const area = fixture.createAreaOutput();
  const containment = fixture.createContainmentOutput();
  const covarianceFactor = fixture.source('float32x2', [
    ...AREA_MIXED_AXIS_LOADINGS,
    ...ASYMMETRIC_LOADINGS,
    ...CANCELLING_PROJECTION_LOADINGS
  ]);
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        vertexUncertainty: {
          kind: 'covariance-factor',
          factorCount: 1,
          covarianceFactor: covarianceFactor.view
        }
      },
      output: {...containment.output, areaVariance: area.output}
    })
  );
  fixture.submit();
  const result = await area.read();
  expect(result.validity).toEqual([1, 1, 1]);
  expect(result.signedArea).toEqual([4, -16384, 3.5]);
  // Final projections are -1-2, 4096 * 2^-13, and -2^27 + 2^27 + 0.5.
  expect(result.variance).toEqual([9, 0.25, 0.25]);
  expect(result.unresolvedCount).toBe(0);
});

it('consumes live block polygons and replays a certified empty producer output in the same graph', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const capacity = 4;
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 0, 0, 0, 0],
    polygonOffsets: [0],
    ringOffsets: [0],
    positions: [],
    points: [1, 1, 11, 1, 1, 1, 11, 1]
  });
  const {source, destination} = fixture;
  const samples = Float32Array.of(0, 0, 1, 0, 2, 0, 10, 0, 11, 0, 12, 0);
  const rowCount = samples.length / 2;
  const predictions = source('float32x2', [-8, 0, -9, 0, -10, 0, 20, 0, 21, 0, 22, 0]);
  const rangeSearch = {minimumRange: 5, maximumRange: 5};
  const featureOffsets = destination('uint32', capacity + 1);
  const polygonOffsets = destination('uint32', capacity + 1);
  const ringOffsets = destination('uint32', capacity + 1);
  const positions = destination('float32x2', 5 * capacity);
  const count = destination('uint32', 1);
  const complete = destination('uint32', 1);
  fixture.graph.add(
    new GPUSpatialCrossValidation({
      positions: source('float32x2', samples).view,
      blocks: source('uint32', new Uint32Array(rowCount)).view,
      foldCount: 2,
      design: {
        mode: 'knndm',
        candidateMethod: 'continuous-range',
        predictionPositions: predictions.view,
        rangeSearch,
        parameters: source('uint32', getGPUSpatialBlockRangeParameterValues(rangeSearch, rowCount))
          .view,
        diagnostics: destination('float32', 6).view,
        polygons: {
          capacity,
          geometry: {
            kind: 'polygons',
            featureOffsets: featureOffsets.view,
            polygonOffsets: polygonOffsets.view,
            ringOffsets: ringOffsets.view,
            positions: positions.view
          },
          sourceFeatureRows: destination('uint32', capacity).view,
          foldIds: destination('uint32', capacity).view,
          status: {
            count: count.view,
            requiredCount: destination('uint32', 1).view,
            overflow: destination('uint32', 1).view,
            complete: complete.view,
            unresolvedCount: destination('uint32', 1).view
          }
        }
      },
      output: {
        folds: destination('uint32', rowCount).view,
        training: destination('uint32', 2 * rowCount).view,
        testing: destination('uint32', 2 * rowCount).view,
        counts: destination('uint32', 6).view,
        status: destination('uint32', 2).view
      }
    })
  );

  const area = fixture.createAreaOutput();
  const containment = fixture.createContainmentOutput();
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      predicate: {
        ...fixture.predicate,
        polygon: {
          storage: 'resident-capacity',
          geometryOffsets: featureOffsets.view,
          polygonOffsets: polygonOffsets.view,
          ringOffsets: ringOffsets.view,
          positions: positions.view,
          status: {complete: complete.view}
        },
        vertexUncertainty: {
          kind: 'independent',
          standardDeviation: source('float32x2', new Float32Array(10 * capacity)).view
        }
      },
      output: {...containment.output, areaVariance: area.output}
    })
  );
  fixture.submit();
  expect(await count.read()).toEqual([2]);
  expect(await complete.read()).toEqual([1]);
  expect(await featureOffsets.read()).toEqual([0, 1, 2, 2, 2]);
  expect(await polygonOffsets.read()).toEqual([0, 1, 2, 2, 2]);
  expect(await ringOffsets.read()).toEqual([0, 5, 10, 10, 10]);
  expect(await area.read()).toEqual({
    signedArea: [25, 25, 0, 0],
    variance: [0, 0, 0, 0],
    validity: [1, 1, 1, 1],
    approximation: 1,
    unresolvedCount: 0
  });
  const populatedContainment = await containment.readWords();
  expect(populatedContainment[0]).toEqual([0x3f800000, 0x3f800000, 0, 0]);
  expect(populatedContainment[2]).toEqual([1, 1, 1, 1]);
  expect(populatedContainment[3]).toEqual(new Array(12).fill(0));

  predictions.write(samples);
  fixture.submit();
  expect(await count.read()).toEqual([0]);
  expect(await complete.read()).toEqual([1]);
  expect(await area.read()).toEqual({
    signedArea: [0, 0, 0, 0],
    variance: [0, 0, 0, 0],
    validity: [1, 1, 1, 1],
    approximation: 1,
    unresolvedCount: 0
  });
  const emptyContainment = await containment.readWords();
  expect(emptyContainment[0]).toEqual([0, 0, 0, 0]);
  expect(emptyContainment[2]).toEqual([1, 1, 1, 1]);
  expect(emptyContainment[3]).toEqual(new Array(12).fill(0));
});

it('ignores unreachable resident capacity, checks live terminals and preserves compact validation', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, onTestFinished, {
    geometryOffsets: [0, 0, 1],
    polygonOffsets: [0, 1, 0xffffffff],
    ringOffsets: [0, 3, 0xffffffff],
    positions: [...AREA_TRIANGLE, NaN, NaN, NaN, NaN],
    points: [0.5, 0.5, 0.5, 0.5]
  });
  const complete = fixture.source('uint32', [1]);
  const standardDeviation = fixture.source('float32x2', [0, 0, 0, 0, 0, 0, NaN, NaN, NaN, NaN]);
  const predicate = {
    ...fixture.predicate,
    vertexUncertainty: {kind: 'independent' as const, standardDeviation: standardDeviation.view}
  };
  const residentArea = fixture.createAreaOutput();
  const compactArea = fixture.createAreaOutput();
  const residentContainment = fixture.createContainmentOutput();
  const compactContainment = fixture.createContainmentOutput();
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      id: 'resident-area',
      predicate: {
        ...predicate,
        polygon: {
          ...predicate.polygon,
          storage: 'resident-capacity',
          status: {complete: complete.view}
        }
      },
      output: {...residentContainment.output, areaVariance: residentArea.output}
    })
  );
  fixture.graph.add(
    new GPUProbabilisticGeometry({
      ...fixture.props,
      id: 'compact-area',
      predicate,
      output: {...compactContainment.output, areaVariance: compactArea.output}
    })
  );
  fixture.submit();
  expect(await residentArea.read()).toEqual({
    signedArea: [0, 4],
    variance: [0, 0],
    validity: [1, 1],
    approximation: 1,
    unresolvedCount: 0
  });
  const containment = await residentContainment.readWords();
  expect(containment[0]).toEqual([0, 0x3f800000]);
  expect(containment[2]).toEqual([1, 1]);
  expect(containment[3]).toEqual(new Array(6).fill(0));
  expect((await compactArea.read()).validity).toEqual([0, 0]);

  const expectSuppressed = async () => {
    const invalid = await residentArea.read();
    expect(invalid.validity).toEqual([0, 0]);
    expect(invalid.unresolvedCount).toBe(2);
    for (const value of [...invalid.signedArea, ...invalid.variance]) expect(value).toBeNaN();
    expect((await residentContainment.readWords())[2]).toEqual([0, 0]);
  };
  complete.write(Uint32Array.of(0));
  fixture.submit();
  await expectSuppressed();

  complete.write(Uint32Array.of(1));
  fixture.geometryOffsets.write(Uint32Array.of(2), 2);
  fixture.submit();
  // Polygon 2 is within allocation, yet its terminal ring offset is outside allocation.
  await expectSuppressed();
});

for (const pairCount of [0, 2]) {
  it(`publishes area results and status for ${pairCount} pairs with no vertices`, async ({
    onTestFinished
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = createFixture(device, onTestFinished, {
      geometryOffsets: pairCount === 0 ? [0] : [0, 0, 1],
      polygonOffsets: pairCount === 0 ? [0] : [0, 1],
      ringOffsets: pairCount === 0 ? [0] : [0, 0],
      positions: [],
      points: new Array<number>(2 * pairCount).fill(0)
    });
    const area = fixture.createAreaOutput();
    const containment = fixture.createContainmentOutput();
    fixture.graph.add(
      new GPUProbabilisticGeometry({
        ...fixture.props,
        predicate: {
          ...fixture.predicate,
          vertexUncertainty: {
            kind: 'independent',
            standardDeviation: fixture.source('float32x2', []).view
          }
        },
        output: {...containment.output, areaVariance: area.output}
      })
    );
    fixture.submit();
    const result = await area.read();
    if (pairCount === 0) {
      expect(result).toEqual({
        signedArea: [],
        variance: [],
        validity: [],
        approximation: 0,
        unresolvedCount: 0
      });
    } else {
      expectMeasurement(result, 0, {signedArea: 0, variance: 0});
      expect(result.validity).toEqual([1, 0]);
      expect(result.signedArea[1]).toBeNaN();
      expect(result.variance[1]).toBeNaN();
      expect(result.approximation).toBe(1);
      expect(result.unresolvedCount).toBe(1);
    }
  });
}
