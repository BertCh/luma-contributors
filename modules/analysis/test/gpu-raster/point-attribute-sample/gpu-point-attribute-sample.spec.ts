// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {pixelEdgeToCentre} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPointAttributeSample,
  GPUPointAttributeSampleOperation
} from '../../../src/raster-analysis/point-attribute-sample/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createAffineSampleFixture,
  createBorderFixture,
  createPointAttributeFixture,
  createRoundedDistanceFixture,
  FLOAT32_MAXIMUM,
  pointAttributePredicateFixtures,
  samplePointAttributesOnCPU,
  type PointAttributeFixture
} from './point-attribute-sample-oracle';

const SENTINEL = 12345;
const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

function expectRows(
  actual: Readonly<Record<string, ArrayLike<number>>>,
  expected: Readonly<Record<string, ArrayLike<number>>>
) {
  for (const [name, rows] of Object.entries(expected)) {
    expect(actual[name].length, name).toBe(rows.length);
    for (let index = 0; index < rows.length; index++) {
      const value = rows[index];
      const observed = actual[name][index];
      const label = `${name}[${index}]`;
      if (Number.isNaN(value)) {
        expect(Number.isNaN(observed), label).toBe(true);
      } else if (name === 'validity' || name === 'pairValidity') {
        expect(observed, label).toBe(value);
      } else {
        expect(Number.isFinite(observed), label).toBe(true);
        expect(Math.abs(observed - value), label).toBeLessThanOrEqual(
          4e-6 * Math.max(1, Math.abs(value))
        );
      }
    }
  }
}

type FixtureFormat = 'float32' | 'float32x2' | 'float32x3' | 'uint32' | 'uint32x2';

async function comparePackedGraph(
  scene: PointAttributeFixture,
  certificates: readonly number[],
  options: {
    sharedNormalDepth?: boolean;
    compareReplayWords?: boolean;
    expectFrame?: (
      actual: Record<keyof ReturnType<typeof samplePointAttributesOnCPU>, number[]>,
      certificate: number
    ) => void;
    expectComplete?: (
      actual: Record<keyof ReturnType<typeof samplePointAttributesOnCPU>, number[]>
    ) => void;
  } = {}
) {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers: Buffer[] = [];
  function bind<Format extends FixtureFormat>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) {
    buffers.push(buffer);
    const storage = importGraphBuffer(graph, id, buffer, 'uint32');
    return graph.createDataView(storage.buffer, {format, length, byteOffset: WORD_BYTES});
  }
  function input<Format extends FixtureFormat>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const ArrayType = values instanceof Float32Array ? Float32Array : Uint32Array;
    const rows = new ArrayType(values.length + 2).fill(SENTINEL);
    rows.set(values, 1);
    const buffer = createInputBuffer(device, rows);
    return {
      view: bind(id, buffer, format, values.length / getGPUVectorFormatInfo(format).components),
      buffer
    };
  }
  function output<Format extends FixtureFormat>(id: string, format: Format, length: number) {
    const wordCount = length * getGPUVectorFormatInfo(format).components;
    const buffer = createOutputBuffer(device, wordCount + 2);
    outputBuffers.push(buffer);
    const integer = format.startsWith('uint32');
    const ArrayType = integer ? Uint32Array : Float32Array;
    buffer.write(new ArrayType(wordCount + 2).fill(SENTINEL));
    return {
      view: bind(id, buffer, format, length),
      async read() {
        const words = await (integer ? readUint32(buffer) : readFloat32(buffer));
        expect(words[0], `${id} prefix`).toBe(SENTINEL);
        expect(words[words.length - 1], `${id} suffix`).toBe(SENTINEL);
        return words.slice(1, 1 + wordCount);
      }
    };
  }
  function sharedNormalDepth(pointCount: number) {
    const normalWords = 3 * pointCount;
    const buffer = createOutputBuffer(device, normalWords + pointCount + 1);
    outputBuffers.push(buffer);
    buffers.push(buffer);
    buffer.write(new Float32Array(normalWords + pointCount + 1).fill(SENTINEL));
    const storage = importGraphBuffer(graph, 'normal-depth', buffer, 'float32');
    const normals = graph.createDataView(storage.buffer, {format: 'float32x3', length: pointCount});
    const depth = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: pointCount,
      byteOffset: normalWords * WORD_BYTES
    });
    return {
      normals: {view: normals, read: () => readFloat32(buffer, normalWords)},
      depth: {
        view: depth,
        async read() {
          const words = await readFloat32(buffer);
          expect(words[words.length - 1], 'shared normal and depth suffix').toBe(SENTINEL);
          return words.slice(normalWords, normalWords + pointCount);
        }
      }
    };
  }
  const pointCount = scene.points.length / 2;
  const pairCount = scene.pairIndices.length / 2;
  try {
    const points = input('points', 'float32x2', scene.points);
    const pointMap = input('point-map', 'float32x3', scene.pointMap);
    const sourceNormals = input('source-normals', 'float32x3', scene.normals);
    const geometryValidity = input('geometry-validity', 'uint32', scene.validity);
    const complete = input('complete', 'uint32', Uint32Array.of(1));
    const indices = input('pair-indices', 'uint32x2', scene.pairIndices);
    const positions = output('positions', 'float32x3', pointCount);
    const {normals, depth} = options.sharedNormalDepth
      ? sharedNormalDepth(pointCount)
      : {
          normals: output('normals', 'float32x3', pointCount),
          depth: output('depth', 'float32', pointCount)
        };
    const range = output('range', 'float32', pointCount);
    const validity = output('validity', 'uint32', pointCount);
    const distance = output('distance', 'float32', pairCount);
    const pairValidity = output('pair-validity', 'uint32', pairCount);
    graph.add(
      new GPUPointAttributeSample({
        grid: {width: scene.width, height: scene.height},
        pixelOrigin: 'center',
        searchRadius: scene.searchRadius,
        points: points.view,
        pointMap: pointMap.view,
        normals: sourceNormals.view,
        validity: geometryValidity.view,
        inputComplete: complete.view,
        output: {
          positions: positions.view,
          depth: depth.view,
          range: range.view,
          normals: normals.view,
          validity: validity.view
        },
        pairs: {indices: indices.view, distance: distance.view, validity: pairValidity.view}
      })
    );
    const compiled = graph.compile();
    let firstCompleteWords: number[][] | undefined;
    try {
      for (const certificate of certificates) {
        complete.buffer.write(Uint32Array.of(certificate), WORD_BYTES);
        submitGraph(device, compiled);
        const actual = {
          positions: await positions.read(),
          normals: await normals.read(),
          depth: await depth.read(),
          range: await range.read(),
          validity: await validity.read(),
          distance: await distance.read(),
          pairValidity: await pairValidity.read()
        };
        expectRows(actual, samplePointAttributesOnCPU(scene, certificate));
        options.expectFrame?.(actual, certificate);
        if (certificate === 1) {
          options.expectComplete?.(actual);
          if (options.compareReplayWords) {
            const words = await Promise.all(outputBuffers.map(buffer => readUint32(buffer)));
            if (firstCompleteWords) expect(words).toEqual(firstCompleteWords);
            firstCompleteWords = words;
          }
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('samples offset MoGe rows and explicit pairs, clearing stale results on incomplete replay', async () => {
  await comparePackedGraph(createPointAttributeFixture(), [1, 0, 1], {
    expectComplete: actual => {
      expect(actual.positions.slice(6, 9)).toEqual([3, 4, 12]);
      expect(actual.depth[2]).toBe(12);
      expect(actual.range[2]).toBeCloseTo(13, 5);
      expect(actual.pairValidity[7]).toBe(1);
      expect(actual.distance[7]).toBeCloseTo(Math.sqrt(353) / 4, 5);
    }
  });
});

it.each(pointAttributePredicateFixtures)('$name on the GPU', async ({scene, expected}) => {
  await comparePackedGraph(scene, [1], {expectComplete: actual => expectRows(actual, expected)});
});

it('samples the native pointing center and distinguishes an unconverted half-pixel offset', async () => {
  await comparePackedGraph(
    {
      width: 2,
      height: 2,
      searchRadius: 0,
      pointMap: Float32Array.of(3, 0, 4, 0, 0, 20, 0, 0, 28, 0, 0, 40),
      normals: Float32Array.of(0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1),
      validity: Uint32Array.of(1, 1, 1, 1),
      // The shared conversion at the JSON boundary produces the same packed (0, 0)
      // that text pointing publishes for the top-left center. (0.5, 0.5) in native XY
      // instead spans all four pixels.
      points: Float32Array.of(pixelEdgeToCentre(0.5), pixelEdgeToCentre(0.5), 0.5, 0.5),
      pairIndices: new Uint32Array(0)
    },
    [1],
    {
      expectComplete: actual => {
        expect(actual.depth).toEqual([4, 23]);
        expect(actual.range[0]).toBeCloseTo(5, 5);
      }
    }
  );
});

it('writes axial depth 4 and separate range 5 for the off-axis point (3, 0, 4)', async () => {
  const scene = {
    width: 1,
    height: 1,
    searchRadius: 0,
    pointMap: Float32Array.of(3, 0, 4),
    normals: Float32Array.of(0, 0, -1),
    validity: Uint32Array.of(1),
    points: Float32Array.of(0, 0),
    pairIndices: Uint32Array.of(0, 0)
  };
  await comparePackedGraph(scene, [1, 0, 1], {
    sharedNormalDepth: true,
    expectComplete: actual => {
      expect(actual.normals).toEqual([0, 0, -1]);
      expect(actual.depth[0]).toBe(4);
      expect(actual.range[0]).toBeCloseTo(5, 5);
    }
  });
});

it('accepts a pair that rounds to the maximum and preserves depth when range overflows', async () => {
  await comparePackedGraph(createRoundedDistanceFixture(), [1], {
    expectComplete: actual => {
      expect(actual.pairValidity).toEqual([1, 0, 1, 1]);
      expect(actual.distance).toEqual([
        FLOAT32_MAXIMUM,
        NaN,
        FLOAT32_MAXIMUM,
        FLOAT32_MAXIMUM - 2 ** 104
      ]);
      expect(new Uint32Array(Float32Array.from(actual.distance).buffer)[2]).toBe(0x7f7fffff);
      expect(actual.validity).toEqual([1, 1, 1, 1, 1, 1]);
      expect(actual.depth[2]).toBe(1);
      expect(actual.range[0]).toBe(FLOAT32_MAXIMUM);
      expect(actual.range[2]).toBeNaN();
    }
  });
});

it('preserves large representable 3D distances and rejects an overflowing pair', async () => {
  await comparePackedGraph(
    {
      width: 4,
      height: 1,
      searchRadius: 0,
      pointMap: Float32Array.of(3e38, 0, 2, -3e38, 0, 2, 0, 0, 2, 0, 1e20, 2),
      normals: Float32Array.of(1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0),
      validity: Uint32Array.of(1, 1, 1, 1),
      points: Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0),
      pairIndices: Uint32Array.of(0, 1, 0, 2, 2, 3, 1, 1)
    },
    [1]
  );
});

it('includes a pixel at the maximum radius on a single-row image', async () => {
  const pointMap = new Float32Array(27);
  pointMap.set([1, 2, 3]);
  const normals = new Float32Array(27);
  normals[2] = 1;
  const validity = new Uint32Array(9);
  validity[0] = 1;
  await comparePackedGraph(
    {
      width: 9,
      height: 1,
      searchRadius: 8,
      pointMap,
      normals,
      validity,
      points: Float32Array.of(8, 0),
      pairIndices: Uint32Array.of(0, 0)
    },
    [1]
  );
});

it('writes invalid requested pairs when there are no sampled points', async () => {
  await comparePackedGraph({...createPointAttributeFixture(), points: new Float32Array(0)}, [1]);
});

it.each([
  {
    name: 'fallback and invalid pairs',
    scene: {...createPointAttributeFixture(), searchRadius: 0},
    expected: undefined
  },
  {name: '24 seeded affine samples', ...createAffineSampleFixture()}
])('runs the named graph operation for $name without an optional certificate', async ({
  scene,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUPointAttributeSampleOperation({
    grid: {width: scene.width, height: scene.height},
    searchRadius: scene.searchRadius,
    pointCount: scene.points.length / 2,
    points: 'points',
    pointMap: 'pointMap',
    normals: 'sourceNormals',
    validity: 'geometryValidity',
    output: {
      positions: 'positions',
      depth: 'depth',
      range: 'range',
      normals: 'normals',
      validity: 'validity'
    },
    pairs: {
      pairCount: scene.pairIndices.length / 2,
      indices: 'pairIndices',
      distance: 'distance',
      validity: 'pairValidity'
    }
  });
  const actual = await runOperationGraph(device, {
    inputs: {
      points: {format: 'float32x2', values: scene.points},
      pointMap: {format: 'float32x3', values: scene.pointMap},
      sourceNormals: {format: 'float32x3', values: scene.normals},
      geometryValidity: {format: 'uint32', values: scene.validity},
      pairIndices: {format: 'uint32x2', values: scene.pairIndices}
    },
    operations: [operation],
    outputs: ['positions', 'depth', 'range', 'normals', 'validity', 'distance', 'pairValidity']
  });
  expectRows(actual, samplePointAttributesOnCPU(scene));
  if (expected) expectRows(actual, expected);
});

it('samples converted border points and clears every attribute on a non-one certificate', async () => {
  const scene = createBorderFixture();
  scene.points[2] = pixelEdgeToCentre(0.25);
  scene.points[3] = pixelEdgeToCentre(0.5);
  await comparePackedGraph(scene, [1, 2, 1], {
    compareReplayWords: true,
    expectFrame(actual, certificate) {
      if (certificate === 2) {
        expect(actual.validity).toEqual([0, 0, 0, 0, 0, 0]);
        expect(actual.pairValidity).toEqual([0, 0]);
        for (const values of [
          actual.depth,
          actual.range,
          actual.positions,
          actual.normals,
          actual.distance
        ]) {
          expect(values.every(Number.isNaN)).toBe(true);
        }
      } else {
        expect(actual.validity).toEqual([1, 1, 1, 0, 1, 0]);
        expect(actual.depth).toEqual([4, 4, 4, NaN, 4, NaN]);
        expectRows(actual, {range: [5, 5, 5, NaN, 5, NaN]});
        expect(actual.pairValidity).toEqual([1, 0]);
        expect(actual.distance).toEqual([0, NaN]);
      }
    }
  });
});

it('samples 24 seeded affine positions using one packed contributor', async () => {
  const {scene, expected} = createAffineSampleFixture();
  // Affine positions are exact for these dyadic coordinates. 32 float32 unit
  // roundoffs cover the vector norms and normalization in expectRows for both entry points.
  await comparePackedGraph(scene, [1], {
    expectComplete: actual => expectRows(actual, expected)
  });
});
