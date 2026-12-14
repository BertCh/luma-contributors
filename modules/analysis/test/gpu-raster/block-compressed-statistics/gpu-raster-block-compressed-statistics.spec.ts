// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterBlockCodec,
  GPURasterBlockCodecOperation,
  getGPURasterBlockCodecLayout
} from '../../../src/raster-analysis/block-codec/index';
import {
  GPURasterBlockCompressedStatistics,
  GPURasterBlockCompressedStatisticsOperation,
  getGPURasterBlockCompressedStatisticsParameterValues
} from '../../../src/raster-analysis/block-compressed-statistics/index';
import {GPURasterSampling} from '../../../src/raster-analysis/raster-sampling/gpu-raster-sampling';
import {getGPURasterSamplingParameterValues} from '../../../src/raster-analysis/raster-sampling/raster-sampling-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {encodeBlockCodecOracle} from '../block-codec/block-codec-oracle';
import {
  decodeDenseRaster,
  getDenseBilinearSamples,
  getDenseFocalStatistics,
  getDenseZonalStatistics,
  getWorldPositions
} from './block-compressed-statistics-oracle';

const CANARY = 0x12345678;
const PREFIX_WORD_COUNT = 3;
const SUFFIX_WORD_COUNT = 2;
const TOLERANCE = 5e-6;

type TestFormat = 'float32' | 'uint32' | 'float32x2';
type TestPort<Format extends TestFormat = TestFormat> = {
  buffer: Buffer;
  view: GraphDataView<Format>;
};

function makeStorage(device: Device, graph: GPUCommandGraph) {
  const buffers: Buffer[] = [];
  const allocate = <Format extends TestFormat>(
    id: string,
    format: Format,
    length: number,
    values?: Uint32Array | Float32Array
  ): TestPort<Format> => {
    const count = length * (format === 'float32x2' ? 2 : 1);
    const words = new Uint32Array(PREFIX_WORD_COUNT + count + SUFFIX_WORD_COUNT).fill(CANARY);
    if (values) {
      words.set(
        new Uint32Array(values.buffer, values.byteOffset, values.length),
        PREFIX_WORD_COUNT
      );
    }
    const buffer = device.createBuffer({
      data: words,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: 4 * PREFIX_WORD_COUNT});
    return {buffer, view};
  };
  const summary = (id: string, length: number) => ({
    minimum: allocate(`${id}-minimum`, 'float32', length + 1),
    maximum: allocate(`${id}-maximum`, 'float32', length + 1),
    mean: allocate(`${id}-mean`, 'float32', length + 1),
    maximumError: allocate(`${id}-error`, 'float32', length + 1),
    validCount: allocate(`${id}-count`, 'uint32', length + 1),
    validity: allocate(`${id}-validity`, 'uint32', length + 1)
  });
  const samples = (id: string, length: number) => ({
    values: allocate(`${id}-values`, 'float32', length + 1),
    maximumError: allocate(`${id}-error`, 'float32', length + 1),
    validity: allocate(`${id}-validity`, 'uint32', length + 1)
  });
  const destroy = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  const emptyMembership = () => {
    const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: 'empty-memberships', byteLength: 4, usage: Buffer.STORAGE},
      buffer
    );
    return graph.createDataView(handle, {format: 'uint32', length: 0, byteOffset: 4});
  };
  return {allocate, summary, samples, emptyMembership, destroy};
}

function getViews<Ports extends Record<string, TestPort>>(
  ports: Ports
): {[Name in keyof Ports]: Ports[Name]['view']} {
  return Object.fromEntries(Object.entries(ports).map(([name, port]) => [name, port.view])) as {
    [Name in keyof Ports]: Ports[Name]['view'];
  };
}

function updatePort(port: TestPort, values: Float32Array | Uint32Array) {
  port.buffer.write(values, PREFIX_WORD_COUNT * 4);
}

async function readResultWords(port: TestPort, count: number): Promise<number[]> {
  const words = await readUint32(port.buffer);
  expect(words.slice(0, PREFIX_WORD_COUNT)).toEqual(Array<number>(PREFIX_WORD_COUNT).fill(CANARY));
  expect(words.slice(PREFIX_WORD_COUNT + count)).toEqual(
    Array<number>(words.length - PREFIX_WORD_COUNT - count).fill(CANARY)
  );
  return words.slice(PREFIX_WORD_COUNT, PREFIX_WORD_COUNT + count);
}

function wordsToFloat32(words: readonly number[]): number[] {
  return Array.from(new Float32Array(Uint32Array.from(words).buffer));
}

async function readResult(port: TestPort, count: number): Promise<number[]> {
  const words = await readResultWords(port, count);
  return port.view.format === 'float32' ? wordsToFloat32(words) : words;
}

async function compareResults(
  ports: Record<string, TestPort>,
  expected: readonly Record<string, number>[],
  approximate: readonly string[]
) {
  const columns = await Promise.all(
    Object.entries(ports).map(async ([name, port]) => {
      const values = await readResult(port, expected.length);
      for (const [row, value] of values.entries()) {
        const target = expected[row][name];
        if (Number.isNaN(target)) {
          expect(value, `${name}[${row}]`).toBeNaN();
        } else if (approximate.includes(name)) {
          expect(Number.isFinite(value), `${name}[${row}] finite`).toBe(true);
          expect(Math.abs(value - target), `${name}[${row}]`).toBeLessThanOrEqual(
            TOLERANCE * Math.max(1, Math.abs(target))
          );
        } else {
          expect(value, `${name}[${row}]`).toBe(target);
        }
      }
      return [name, values] as const;
    })
  );
  return expected.map((_, row) =>
    Object.fromEntries(columns.map(([name, values]) => [name, values[row]] as const))
  );
}

function expectCompressionBounds(
  actual: readonly Record<string, number>[],
  original: readonly Record<string, number>[],
  exactFields: readonly string[],
  roundedField: 'mean' | 'values'
) {
  for (const [row, result] of actual.entries()) {
    expect(result['validity']).toBe(original[row]['validity']);
    if (result['validity'] === 0) continue;
    for (const field of exactFields) {
      expect(Math.abs(result[field] - original[row][field])).toBeLessThanOrEqual(
        result['maximumError']
      );
    }
    const arithmeticAllowance =
      TOLERANCE * Math.max(1, Math.abs(original[row][roundedField]) + result['maximumError']);
    expect(Math.abs(result[roundedField] - original[row][roundedField])).toBeLessThanOrEqual(
      result['maximumError'] + arithmeticAllowance
    );
  }
}

it('matches decode-then-operate across block boundaries, a zonal hierarchy, NoData and replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 9,
    height: 5,
    affine: [2, 1, 100, 0, -2, 200],
    pixelInterpretation: 'area'
  };
  const layout = getGPURasterBlockCodecLayout(grid);
  const values = Float32Array.from({length: layout.cellCount}, (_, cell) => {
    const column = cell % grid.width;
    const row = Math.floor(cell / grid.width);
    return (column < 4 ? -30 : 25) + (column * column + 3 * row * row) / 4;
  });
  const validity = new Uint32Array(values.length).fill(1);
  validity[13] = 0;
  const cellIndices = Uint32Array.from(
    {length: 117},
    (_, index) => (index * 11 + 3) % values.length
  );
  cellIndices.set([44, 0xffffffff, 45, 13, 44], 112);
  let zoneOffsets = Uint32Array.of(1, 12, 30, 111, 115, 117, 116, 130);
  const positions = getWorldPositions(grid, [
    [3.5, 2.5],
    [3.25, 0.5],
    [3, 1],
    [4, 1],
    [8, 4],
    [8.25, 4],
    [-0.25, 1],
    [NaN, 0],
    [7.5, 3.5],
    [1.25, 0.75]
  ]);
  const zoneCount = zoneOffsets.length - 1;
  const positionCount = positions.length / 2;
  const graph = new GPUCommandGraph(device);
  const storage = makeStorage(device, graph);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const source = storage.allocate('source', 'float32', values.length, values);
    const sourceValidity = storage.allocate('source-mask', 'uint32', validity.length, validity);
    const compressed = storage.allocate('compressed', 'uint32', layout.compressedWordCount + 1);
    const maximumError = storage.allocate('block-error', 'float32', layout.blockCount + 1);
    const zoneBoundaries = storage.allocate(
      'zone-offsets',
      'uint32',
      zoneOffsets.length,
      zoneOffsets
    );
    const memberships = storage.allocate('memberships', 'uint32', cellIndices.length, cellIndices);
    const queryPositions = storage.allocate('queries', 'float32x2', positionCount, positions);
    const zonal = storage.summary('zonal', zoneCount);
    const emptyZonal = storage.summary('empty-zonal', 1);
    const focal = storage.summary('focal', values.length);
    const bilinear = storage.samples('bilinear', positionCount);
    const approximation = storage.allocate('approximation', 'uint32', 1);
    graph.add(
      new GPURasterBlockCodec({
        mode: 'encode',
        grid,
        band: {
          id: 'source',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view},
          validity: sourceValidity.view
        },
        output: {compressed: compressed.view, maximumError: maximumError.view}
      })
    );
    const common = {grid, compressed: compressed.view, maximumError: maximumError.view};
    graph.add(
      new GPURasterBlockCompressedStatistics({
        ...common,
        id: 'zonal',
        mode: 'zonal',
        zoneOffsets: zoneBoundaries.view,
        cellIndices: memberships.view,
        output: {...getViews(zonal), status: {approximation: approximation.view}}
      })
    );
    graph.add(
      new GPURasterBlockCompressedStatistics({
        ...common,
        id: 'focal',
        mode: 'focal',
        radius: 1,
        output: getViews(focal)
      })
    );
    graph.add(
      new GPURasterBlockCompressedStatistics({
        ...common,
        id: 'bilinear',
        mode: 'bilinear',
        positions: queryPositions.view,
        output: getViews(bilinear)
      })
    );
    graph.add(
      new GPURasterBlockCompressedStatistics({
        ...common,
        id: 'empty-zonal',
        mode: 'zonal',
        zoneOffsets: storage.allocate('empty-offsets', 'uint32', 2, Uint32Array.of(0, 0)).view,
        cellIndices: storage.emptyMembership(),
        output: getViews(emptyZonal)
      })
    );
    compiled = graph.compile();

    for (const frame of [0, 1]) {
      if (frame === 1) {
        validity.fill(0);
        validity[44] = 1;
        zoneOffsets = Uint32Array.of(0, 112, 112, 116, 117, 117, 116, 130);
        positions.set(getWorldPositions(grid, [[8, 4]]));
        updatePort(sourceValidity, validity);
        updatePort(zoneBoundaries, zoneOffsets);
        updatePort(queryPositions, positions);
        updatePort(approximation, Uint32Array.of(0));
      }
      submitGraph(device, compiled, undefined);
      const encodedWords = await readResult(compressed, layout.compressedWordCount);
      const errorWords = await readResultWords(maximumError, layout.blockCount);
      const expectedEncoding = encodeBlockCodecOracle({
        width: grid.width,
        height: grid.height,
        values,
        validity
      });
      expect(encodedWords).toEqual(expectedEncoding.words);
      expect(errorWords).toEqual(expectedEncoding.maximumErrors);
      const codecBounds = wordsToFloat32(errorWords);
      const decoded = decodeDenseRaster(grid, encodedWords, codecBounds);
      const original = {grid, values, validity, blockErrors: codecBounds};
      const expectedZonal = getDenseZonalStatistics(decoded, zoneOffsets, cellIndices);
      const expectedFocal = getDenseFocalStatistics(decoded, 1);
      const expectedBilinear = getDenseBilinearSamples(decoded, positions);
      const actualZonal = await compareResults(zonal, expectedZonal, ['mean']);
      await compareResults(
        emptyZonal,
        getDenseZonalStatistics(decoded, Uint32Array.of(0, 0), new Uint32Array(0)),
        []
      );
      const actualFocal = await compareResults(focal, expectedFocal, ['mean']);
      const actualBilinear = await compareResults(bilinear, expectedBilinear, ['values']);
      expect(await readResult(approximation, 1)).toEqual([1]);

      expectCompressionBounds(
        actualZonal,
        getDenseZonalStatistics(original, zoneOffsets, cellIndices),
        ['minimum', 'maximum'],
        'mean'
      );
      expectCompressionBounds(
        actualFocal,
        getDenseFocalStatistics(original, 1),
        ['minimum', 'maximum'],
        'mean'
      );
      expectCompressionBounds(
        actualBilinear,
        getDenseBilinearSamples(original, positions),
        [],
        'values'
      );
      if (frame === 0) {
        expect(codecBounds.some(value => value > 0)).toBe(true);
        expect(expectedBilinear.map(result => result.validity)).toEqual([
          1, 0, 1, 0, 1, 1, 1, 0, 1, 1
        ]);
      }
    }
  } finally {
    compiled?.destroy();
    storage.destroy();
  }
});

it('keeps a small nonzero tap, returns a subnormal singleton, and replays a point-grid affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 9,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'point'
  };
  // Cell 1 uses the positive maximum endpoint. Cell 4 is negative maximum, and cell 8
  // uses the least positive subnormal. All other cells in the first block use zero.
  const words = Uint32Array.of(0, 0x7f7fffff, 1 << 3, 0, 0xff7fffff, 0xff7fffff, 0, 0, 1, 1, 0, 0);
  const blockErrors = Float32Array.of(0, 0, 0);
  const positions = Float32Array.of(2 ** -26, 0, 3.5, 0, 8, 0, 8, 0.625, 1, 0);
  const count = positions.length / 2;
  const graph = new GPUCommandGraph(device);
  const storage = makeStorage(device, graph);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const output = storage.samples('samples', count);
    const affine = getGPURasterBlockCompressedStatisticsParameterValues(grid);
    const parameters = storage.allocate('parameters', 'float32', affine.length, affine);
    graph.add(
      new GPURasterBlockCompressedStatistics({
        mode: 'bilinear',
        grid,
        compressed: storage.allocate('words', 'uint32', words.length, words).view,
        maximumError: storage.allocate('block-errors', 'float32', blockErrors.length, blockErrors)
          .view,
        positions: storage.allocate('positions', 'float32x2', count, positions).view,
        parameters: parameters.view,
        output: getViews(output)
      })
    );
    compiled = graph.compile();
    const raster = decodeDenseRaster(grid, Array.from(words), blockErrors);
    submitGraph(device, compiled, undefined);
    await compareResults(output, getDenseBilinearSamples(raster, positions), ['values']);
    const results = await readResult(output.values, count);
    expect(results[0]).toBeGreaterThan(1e30);
    expect(results[2]).toBe(2 ** -149);
    expect(results[3]).toBeNaN();
    expect(results[4]).toBe(raster.values[1]);

    const translated: GPURasterMetadata = {...grid, affine: [1, 0, 1, 0, -1, 0]};
    updatePort(parameters, getGPURasterBlockCompressedStatisticsParameterValues(translated));
    submitGraph(device, compiled, undefined);
    await compareResults(
      output,
      getDenseBilinearSamples({...raster, grid: translated}, positions),
      ['values']
    );
    expect((await readResult(output.values, count))[0]).toBeNaN();
  } finally {
    compiled?.destroy();
    storage.destroy();
  }
});

it('matches codec decode followed by dense sampling on the closed axis-aligned footprint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 5,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const positions = Float32Array.of(
    -0.125,
    0.5,
    0,
    0.5,
    0.25,
    0.5,
    4.875,
    0.5,
    5,
    0.5,
    5.125,
    0.5,
    4,
    -0.125,
    4,
    0,
    4,
    1,
    4,
    1.125
  );
  const count = positions.length / 2;
  const graph = new GPUCommandGraph(device);
  const storage = makeStorage(device, graph);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const source = storage.allocate('border-source', 'float32', 5, Float32Array.of(7, 7, 7, 7, 13));
    const compressed = storage.allocate('border-words', 'uint32', 8);
    const maximumError = storage.allocate('border-block-errors', 'float32', 2);
    const decoded = storage.allocate('decoded', 'float32', 5);
    const decodedValidity = storage.allocate('decoded-validity', 'uint32', 5);
    const query = storage.allocate('border-queries', 'float32x2', count, positions);
    const direct = storage.samples('compressed-border', count);
    const largeAffine = storage.samples('large-affine', 2);
    const denseValues = storage.allocate('dense-border-values', 'float32', count);
    const denseValidity = storage.allocate('dense-border-validity', 'uint32', count);
    const denseParameters = getGPURasterSamplingParameterValues({}, grid);
    graph.add(
      new GPURasterBlockCodec({
        mode: 'encode',
        grid,
        band: {
          id: 'border-source',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view}
        },
        output: {compressed: compressed.view, maximumError: maximumError.view}
      })
    );
    graph.add(
      new GPURasterBlockCodec({
        mode: 'decode',
        grid,
        compressed: compressed.view,
        output: {values: decoded.view, validity: decodedValidity.view}
      })
    );
    graph.add(
      new GPURasterSampling({
        grid,
        values: decoded.view,
        mask: decodedValidity.view,
        positions: query.view,
        parameters: storage.allocate(
          'dense-parameters',
          'float32',
          denseParameters.length,
          denseParameters
        ).view,
        output: {values: denseValues.view, validity: denseValidity.view}
      })
    );
    graph.add(
      new GPURasterBlockCompressedStatistics({
        mode: 'bilinear',
        grid,
        compressed: compressed.view,
        maximumError: maximumError.view,
        positions: query.view,
        output: getViews(direct)
      })
    );
    graph.add(
      new GPURasterBlockCompressedStatistics({
        id: 'large-affine',
        mode: 'bilinear',
        grid: {...grid, affine: [1, 0, 0, 0, 2 ** 124, 0], pixelInterpretation: 'point'},
        compressed: compressed.view,
        maximumError: maximumError.view,
        positions: storage.allocate(
          'large-affine-positions',
          'float32x2',
          2,
          Float32Array.of(0, 0, 4, 0)
        ).view,
        output: getViews(largeAffine)
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const expected = [NaN, 7, 7, 13, 13, NaN, NaN, 10, 10, NaN];
    const expectedValidity = [0, 1, 1, 1, 1, 0, 0, 1, 1, 0];
    const actualDense = await readResult(denseValues, count);
    const actualDenseValidity = await readResult(denseValidity, count);
    expect(actualDense).toEqual(expected);
    expect(actualDenseValidity).toEqual(expectedValidity);
    expect(await readResult(direct.values, count)).toEqual(actualDense);
    expect(await readResult(direct.validity, count)).toEqual(actualDenseValidity);
    expect(await readResult(largeAffine.values, 2)).toEqual([7, 13]);
    expect(await readResult(largeAffine.validity, 2)).toEqual([1, 1]);
  } finally {
    compiled?.destroy();
    storage.destroy();
  }
});

it.each([
  100000,
  new Float32Array(Uint32Array.of(0x7f7fffff).buffer)[0]
])('composes named codec and statistics operations and preserves cancellation at magnitude %s', async magnitude => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const common = {grid, compressed: 'blocks', maximumError: 'block-error'};
  const summaryNames = (mode: 'focal' | 'zonal') => ({
    minimum: `${mode}-min`,
    maximum: `${mode}-max`,
    mean: `${mode}-mean`,
    validCount: `${mode}-count`,
    validity: `${mode}-validity`,
    maximumError: `${mode}-error`
  });
  const rows = await runOperationGraph(device, {
    inputs: {
      raster: {
        format: 'float32',
        values: Float32Array.of(magnitude, magnitude, -magnitude, -magnitude)
      },
      offsets: {format: 'uint32', values: Uint32Array.of(0, 4, 5)},
      memberships: {format: 'uint32', values: Uint32Array.of(0, 1, 2, 3, 2)},
      positions: {format: 'float32x2', values: Float32Array.of(0.5, 0.5, 1, 1)},
      affine: {
        format: 'float32',
        values: getGPURasterBlockCompressedStatisticsParameterValues(grid)
      }
    },
    operations: [
      new GPURasterBlockCodecOperation({
        mode: 'encode',
        grid,
        band: {id: 'source', format: 'float32', storage: {kind: 'buffer', values: 'raster'}},
        output: {compressed: 'blocks', maximumError: 'block-error'}
      }),
      new GPURasterBlockCompressedStatisticsOperation({
        id: 'named-focal',
        ...common,
        mode: 'focal',
        radius: 1,
        output: summaryNames('focal')
      }),
      new GPURasterBlockCompressedStatisticsOperation({
        id: 'named-zonal',
        ...common,
        mode: 'zonal',
        zoneCount: 2,
        zoneOffsets: 'offsets',
        cellIndices: 'memberships',
        output: {...summaryNames('zonal'), status: {approximation: 'zonal-approximation'}}
      }),
      new GPURasterBlockCompressedStatisticsOperation({
        id: 'named-sample',
        ...common,
        mode: 'bilinear',
        pointCount: 2,
        positions: 'positions',
        parameters: 'affine',
        output: {values: 'sample-values', validity: 'sample-validity', maximumError: 'sample-error'}
      })
    ],
    outputs: [
      'focal-min',
      'focal-max',
      'focal-mean',
      'focal-count',
      'focal-error',
      'zonal-min',
      'zonal-max',
      'zonal-mean',
      'zonal-count',
      'zonal-error',
      'zonal-approximation',
      'sample-values',
      'sample-validity',
      'sample-error'
    ]
  });
  expect(Array.from(rows['focal-min'])).toEqual(Array<number>(4).fill(-magnitude));
  expect(Array.from(rows['focal-max'])).toEqual(Array<number>(4).fill(magnitude));
  expect(Array.from(rows['focal-mean'], Math.abs)).toEqual([0, 0, 0, 0]);
  expect(Array.from(rows['focal-count'])).toEqual([4, 4, 4, 4]);
  expect(Array.from(rows['focal-error'])).toEqual([0, 0, 0, 0]);
  expect(Array.from(rows['zonal-min'])).toEqual([-magnitude, -magnitude]);
  expect(Array.from(rows['zonal-max'])).toEqual([magnitude, -magnitude]);
  expect(Math.abs(rows['zonal-mean'][0])).toBe(0);
  expect(rows['zonal-mean'][1]).toBe(-magnitude);
  expect(Array.from(rows['zonal-count'])).toEqual([4, 1]);
  expect(Array.from(rows['zonal-error'])).toEqual([0, 0]);
  expect(Array.from(rows['zonal-approximation'])).toEqual([1]);
  expect(rows['sample-values'][0]).toBe(magnitude);
  expect(Math.abs(rows['sample-values'][1])).toBe(0);
  expect(Array.from(rows['sample-validity'])).toEqual([1, 1]);
  expect(Array.from(rows['sample-error'])).toEqual([0, 0]);
});
