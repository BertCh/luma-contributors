// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudRasterize,
  getGPUPointCloudRasterizeParameterValues
} from '../../../src/pointcloud-analysis/rasterize/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BIN_GRID,
  BIN_POINTS,
  CANCELLATION_ORDERS,
  CANCELLATION_SETTINGS,
  RASTERIZE_REVIEW_CASES,
  RADIUS_GRID,
  RADIUS_POINTS,
  WEIGHTED_CANCELLATION_ORDERS,
  WEIGHTED_CANCELLATION_SETTINGS,
  rasterizePointCloudOnCPU,
  type RasterizeOracleResult
} from './pointcloud-rasterize-oracle';

const FLOAT_FIELDS = ['minimum', 'maximum', 'mean', 'standardDeviation', 'idw'] as const;
const INTEGER_FIELDS = ['pointCount', 'validity'] as const;
const FLOAT_TAIL = 54321;
const INTEGER_TAIL = 0x89abcdef;
const OUTPUT_BYTE_OFFSET = 4;

function makeOutputs(fixture: ReturnType<typeof makeSpatialFixture>, cellCount: number) {
  const floating = () =>
    fixture.view('float32', new Float32Array(cellCount + 2).fill(FLOAT_TAIL), OUTPUT_BYTE_OFFSET);
  const integer = () =>
    fixture.view('uint32', new Uint32Array(cellCount + 2).fill(INTEGER_TAIL), OUTPUT_BYTE_OFFSET);
  const buffers = {
    minimum: floating(),
    maximum: floating(),
    mean: floating(),
    standardDeviation: floating(),
    idw: floating(),
    pointCount: integer(),
    validity: integer(),
    complete: fixture.view('uint32', Uint32Array.of(INTEGER_TAIL), OUTPUT_BYTE_OFFSET)
  };
  const output = {
    minimum: buffers.minimum.view,
    maximum: buffers.maximum.view,
    mean: buffers.mean.view,
    standardDeviation: buffers.standardDeviation.view,
    idw: buffers.idw.view,
    pointCount: buffers.pointCount.view,
    validity: buffers.validity.view,
    status: {complete: buffers.complete.view}
  };

  const read = async (): Promise<RasterizeOracleResult> => {
    const results = {} as RasterizeOracleResult;
    for (const field of FLOAT_FIELDS) {
      const rows = await readFloats(buffers[field].buffer, OUTPUT_BYTE_OFFSET);
      expect(rows.slice(cellCount), field).toEqual([FLOAT_TAIL, FLOAT_TAIL]);
      results[field] = rows.slice(0, cellCount);
    }
    for (const field of INTEGER_FIELDS) {
      const rows = await readIntegers(buffers[field].buffer, OUTPUT_BYTE_OFFSET);
      expect(rows.slice(cellCount), field).toEqual([INTEGER_TAIL, INTEGER_TAIL]);
      results[field] = rows.slice(0, cellCount);
    }
    return results;
  };
  return {
    output,
    read,
    readComplete: () => readIntegers(buffers.complete.buffer, OUTPUT_BYTE_OFFSET)
  };
}

function expectStatistics(actual: RasterizeOracleResult, expected: RasterizeOracleResult): void {
  for (const field of INTEGER_FIELDS) expect(actual[field], field).toEqual(expected[field]);
  for (const field of FLOAT_FIELDS) {
    actual[field].forEach((value, cell) => {
      const label = `${field} cell ${cell}`;
      const reference = expected[field][cell];
      expect(Number.isFinite(value), label).toBe(true);
      if (
        field === 'minimum' ||
        field === 'maximum' ||
        expected.validity[cell] === 0 ||
        (field === 'idw' && expected.pointCount[cell] === 1)
      ) {
        expect(value, label).toBe(Math.fround(reference));
      } else {
        // Float32 distance and weighting plus rounding of the three population moments.
        expect(Math.abs(value - reference), label).toBeLessThanOrEqual(
          Math.max(2e-6, Math.abs(reference) * 3e-6)
        );
      }
    });
  }
}

it('rasterizes half-open bins in negative affine coordinates and rewrites empty cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const settings = {grid: BIN_GRID, mode: 'bin', emptyCellValue: -321} as const;
    const input = fixture.view('float32x3', BIN_POINTS, 16);
    const outputs = makeOutputs(fixture, BIN_GRID.width * BIN_GRID.height);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        ...settings,
        positions: input.view,
        output: outputs.output
      })
    );
    await fixture.run();
    const first = await outputs.read();
    expectStatistics(first, rasterizePointCloudOnCPU({...settings, positions: BIN_POINTS}));
    expect(first.idw[0]).toBe(5);
    expect(await outputs.readComplete()).toEqual([1]);

    const rejected = new Float32Array(BIN_POINTS.length).fill(NaN);
    input.buffer.write(rejected, 16);
    await fixture.run();
    expectStatistics(
      await outputs.read(),
      rasterizePointCloudOnCPU({...settings, positions: rejected})
    );
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses PDAL radius support for all bands and replays changed radius, power and no-data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = fixture.view('float32x3', RADIUS_POINTS);
    const initial = {grid: RADIUS_GRID, radius: 1.25, power: 2, emptyCellValue: -40};
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudRasterizeParameterValues(initial),
      8
    );
    const outputs = makeOutputs(fixture, RADIUS_GRID.width);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        grid: RADIUS_GRID,
        positions: input.view,
        parameters: parameters.view,
        output: outputs.output
      })
    );
    await fixture.run();
    const first = await outputs.read();
    expectStatistics(first, rasterizePointCloudOnCPU({...initial, positions: RADIUS_POINTS}));
    expect(first.idw[0]).toBe(2);
    expect(await outputs.readComplete()).toEqual([1]);

    for (const settings of [
      {...initial, power: 1},
      {...initial, radius: 0.8, emptyCellValue: -55}
    ]) {
      parameters.buffer.write(getGPUPointCloudRasterizeParameterValues(settings), 8);
      await fixture.run();
      expectStatistics(
        await outputs.read(),
        rasterizePointCloudOnCPU({...settings, positions: RADIUS_POINTS})
      );
      expect(await outputs.readComplete()).toEqual([1]);
    }

    // A borrowed buffer can be corrupted independently of the host packer.
    parameters.buffer.write(Float32Array.of(17, 2, -70), 8);
    await fixture.run();
    expectStatistics(
      await outputs.read(),
      rasterizePointCloudOnCPU({
        ...initial,
        emptyCellValue: -70,
        positions: new Float32Array()
      })
    );
    expect(await outputs.readComplete()).toEqual([0]);

    parameters.buffer.write(getGPUPointCloudRasterizeParameterValues(initial), 8);
    await fixture.run();
    expect(await outputs.read()).toEqual(first);
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('uses rotated point-pixel centres, selected values and masks for circular support', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      width: 2,
      height: 2,
      affine: [2, 1, -5, 1, -2, -2],
      pixelInterpretation: 'point'
    } as const;
    const positions = Float32Array.of(
      -5,
      -2,
      NaN, // Pixel (0, 0) centre, with finite selected value.
      -3,
      -1,
      100, // Pixel (1, 0) centre.
      -4,
      -4,
      100, // Pixel (0, 1) centre, excluded by the mask.
      -2,
      -3,
      100, // Pixel (1, 1) centre, excluded by the selected value.
      -4,
      -3,
      100, // In circular support of two cells.
      -3.75,
      -0.75,
      100 // Inside the XY bounding square of (0, 0), beyond its circle.
    );
    const values = Float32Array.of(-7, 3, -100, Infinity, 1, 2);
    const mask = Uint32Array.of(2, 1, 0, 1, 1, 1);
    const settings = {grid, radius: 1.625, power: 1.5};
    const outputs = makeOutputs(fixture, 4);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        ...settings,
        positions: fixture.view('float32x3', positions).view,
        values: fixture.view('float32', values, 8).view,
        mask: fixture.view('uint32', mask, 12).view,
        output: outputs.output
      })
    );
    await fixture.run();
    const result = await outputs.read();
    expectStatistics(result, rasterizePointCloudOnCPU({...settings, positions, values, mask}));
    expect(result.pointCount).toEqual([2, 2, 1, 0]);
    expect(result.idw[0]).toBe(-7);
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('preserves small spread on a large baseline and sums independently of point scheduling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      width: 3,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    } as const;
    const settings = {grid, radius: 0.25, power: 3};
    const baseline = 2 ** 24;
    const maximum = Math.fround(3.4028234663852886e38);
    const positions = new Float32Array(3 * 261);
    for (let index = 0; index < 256; index++) {
      positions.set([0.625, 0.5, baseline + 2 * (index % 2)], 3 * index);
    }
    const cancellationValue = 2 ** 50;
    positions.set(
      [
        1.625,
        0.5,
        -maximum,
        1.375,
        0.5,
        maximum,
        2.625,
        0.5,
        cancellationValue,
        2.625,
        0.5,
        1,
        2.625,
        0.5,
        -cancellationValue
      ],
      3 * 256
    );
    const input = fixture.view('float32x3', positions);
    const outputs = makeOutputs(fixture, grid.width);
    fixture.graph.add(
      new GPUPointCloudRasterize({...settings, positions: input.view, output: outputs.output})
    );
    await fixture.run();
    const result = await outputs.read();
    expectStatistics(result, rasterizePointCloudOnCPU({...settings, positions}));
    expect(result.standardDeviation[0]).toBeCloseTo(1, 5);
    expect(result.mean[1]).toBe(0);
    expect(result.idw[1]).toBe(0);
    expect(result.mean[2]).toBeCloseTo(1 / 3, 6);
    expect(result.idw[2]).toBeCloseTo(1 / 3, 6);

    const reversed = new Float32Array(positions.length);
    for (let index = 0; index < positions.length; index += 3) {
      reversed.set(positions.subarray(index, index + 3), positions.length - index - 3);
    }
    input.buffer.write(reversed);
    await fixture.run();
    expect(await outputs.read()).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

it('publishes all bands for a zero-length input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = new Float32Array();
    const outputs = makeOutputs(fixture, RADIUS_GRID.width);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        grid: RADIUS_GRID,
        positions: fixture.view('float32x3', positions).view,
        output: outputs.output
      })
    );
    await fixture.run();
    expectStatistics(
      await outputs.read(),
      rasterizePointCloudOnCPU({grid: RADIUS_GRID, positions})
    );
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

for (const {name, settings, positions, pointCount, cell, idw} of RASTERIZE_REVIEW_CASES) {
  it(`rasterizes ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeSpatialFixture(device);
    try {
      const outputs = makeOutputs(fixture, settings.grid.width * settings.grid.height);
      fixture.graph.add(
        new GPUPointCloudRasterize({
          ...settings,
          positions: fixture.view('float32x3', positions).view,
          output: outputs.output
        })
      );
      await fixture.run();
      const result = await outputs.read();
      expectStatistics(result, rasterizePointCloudOnCPU({...settings, positions}));
      expect(result.pointCount).toEqual(pointCount);
      expect(result.idw[cell]).toBeCloseTo(idw, 5);
      expect(await outputs.readComplete()).toEqual([1]);
    } finally {
      fixture.destroy();
    }
  });
}

it('retains 1/3 after cancellation in the mean and IDW on both input orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = fixture.view('float32x3', CANCELLATION_ORDERS[0]);
    const outputs = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        ...CANCELLATION_SETTINGS,
        positions: input.view,
        output: outputs.output
      })
    );
    const results = [];
    for (const positions of CANCELLATION_ORDERS) {
      input.buffer.write(positions);
      await fixture.run();
      const result = await outputs.read();
      expectStatistics(result, rasterizePointCloudOnCPU({...CANCELLATION_SETTINGS, positions}));
      expect(result.mean[0]).toBeCloseTo(1 / 3, 6);
      expect(result.idw[0]).toBeCloseTo(1 / 3, 6);
      expect(await outputs.readComplete()).toEqual([1]);
      results.push(result);
    }
    expect(results[0]).toEqual(results[1]);
  } finally {
    fixture.destroy();
  }
});

it('retains an IDW of 1/7 after weighted products cancel in both input orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const input = fixture.view('float32x3', WEIGHTED_CANCELLATION_ORDERS[0]);
    const outputs = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        ...WEIGHTED_CANCELLATION_SETTINGS,
        positions: input.view,
        output: outputs.output
      })
    );
    for (const positions of WEIGHTED_CANCELLATION_ORDERS) {
      input.buffer.write(positions);
      await fixture.run();
      const result = await outputs.read();
      expectStatistics(
        result,
        rasterizePointCloudOnCPU({...WEIGHTED_CANCELLATION_SETTINGS, positions})
      );
      expect(result.idw[0]).toBeCloseTo(1 / 7, 7);
      expect(await outputs.readComplete()).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('translates the origin on the same compiled graph and refuses a malformed origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      width: 2,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    } as const;
    const settings = {grid, mode: 'bin'} as const;
    const positions = Float32Array.of(0.25, 0.25, 7, 1.25, 0.25, 23);
    const input = fixture.view('float32x3', positions);
    const parameters = fixture.view('float32', getGPUPointCloudRasterizeParameterValues(settings));
    const outputs = makeOutputs(fixture, 2);
    fixture.graph.add(
      new GPUPointCloudRasterize({
        ...settings,
        positions: input.view,
        parameters: parameters.view,
        output: outputs.output
      })
    );

    await fixture.run();
    expect((await outputs.read()).idw).toEqual([7, 23]);
    expect(await outputs.readComplete()).toEqual([1]);

    const translated = {...settings, grid: {...grid, affine: [1, 0, 1, 0, 1, 0] as const}};
    parameters.buffer.write(getGPUPointCloudRasterizeParameterValues(translated));
    await fixture.run();
    const shifted = await outputs.read();
    expectStatistics(shifted, rasterizePointCloudOnCPU({...translated, positions}));
    expect(shifted.pointCount).toEqual([1, 0]);
    expect(shifted.idw).toEqual([23, -9999]);
    expect(await outputs.readComplete()).toEqual([1]);

    const translatedBetweenFloats = {
      ...settings,
      grid: {...grid, affine: [1, 0, 16777217, 0, 1, 0] as const}
    };
    input.buffer.write(Float32Array.of(16777218, 0.5, 31, NaN, 0, 0));
    parameters.buffer.write(getGPUPointCloudRasterizeParameterValues(translatedBetweenFloats));
    await fixture.run();
    expect((await outputs.read()).pointCount).toEqual([0, 1]);
    expect(await outputs.readComplete()).toEqual([1]);

    parameters.buffer.write(Float32Array.of(Infinity), 3 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect((await outputs.read()).validity).toEqual([0, 0]);
    expect(await outputs.readComplete()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
