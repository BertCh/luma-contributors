// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {GPURasterExportTiles} from '../../../src/raster-analysis/raster-export/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  RASTER_EXPORT_FIXTURE,
  referenceCategoricalBase,
  referenceContinuousBase,
  referenceRasterPyramid,
  referenceTileAffine
} from './raster-export-oracle';
import {createRasterExportInput} from './raster-export-test-utils';

const MEAN_ABSOLUTE_TOLERANCE = 0.000002;

async function expectReassembledPyramid(
  exporter: GPURasterExportTiles,
  grid: GPURasterMetadata,
  expected: ReturnType<typeof referenceRasterPyramid>,
  format: 'float32' | 'sint32' | 'uint32'
) {
  const stitched = expected.map(({values}) => ({
    values: new Float64Array(values.length).fill(Infinity),
    validity: new Uint32Array(values.length).fill(9),
    covered: new Uint8Array(values.length)
  }));
  const boundsByLevel: number[][][] = expected.map(() => []);
  let previousLevel = -1;
  let previousStart = -1;
  for await (const tile of exporter) {
    const {
      level,
      corePixelBounds: [left, top, right, bottom],
      affine,
      validity,
      values
    } = tile;
    const {width, height} = expected[level];
    expect(tile.format).toBe(format);
    if (format === 'float32') expect(values).toBeInstanceOf(Float32Array);
    if (format === 'sint32') expect(values).toBeInstanceOf(Int32Array);
    if (format === 'uint32') expect(values).toBeInstanceOf(Uint32Array);
    expect(affine).toEqual(referenceTileAffine(grid, level, left, top));
    expect(left).toBeGreaterThanOrEqual(0);
    expect(top).toBeGreaterThanOrEqual(0);
    expect(right).toBeLessThanOrEqual(width);
    expect(bottom).toBeLessThanOrEqual(height);
    expect(right).toBeGreaterThan(left);
    expect(bottom).toBeGreaterThan(top);
    const coreWidth = right - left;
    expect(values).toHaveLength(coreWidth * (bottom - top));
    expect(validity).toHaveLength(values.length);
    const start = top * width + left;
    if (level === previousLevel) {
      expect(start).toBeGreaterThan(previousStart);
    } else {
      expect(level).toBe(previousLevel + 1);
      expect(start).toBe(0);
    }
    previousLevel = level;
    previousStart = start;
    boundsByLevel[level].push([left, top, right, bottom]);
    const output = stitched[level];
    for (let row = top; row < bottom; row++) {
      for (let column = left; column < right; column++) {
        const destination = row * width + column;
        const source = (row - top) * coreWidth + column - left;
        expect(output.covered[destination]).toBe(0);
        output.covered[destination] = 1;
        output.values[destination] = values[source];
        output.validity[destination] = validity[source];
      }
    }
  }
  expect(previousLevel).toBe(expected.length - 1);
  for (const [level, reference] of expected.entries()) {
    expect(stitched[level].covered.every(covered => covered === 1)).toBe(true);
    for (const [index, value] of reference.values.entries()) {
      const actual = stitched[level].values[index];
      expect(stitched[level].validity[index]).toBe(value === null ? 0 : 1);
      if (value === null) {
        if (format === 'float32') expect(actual).toBeNaN();
        else expect(actual).toBe(0);
      } else if (format === 'float32') {
        expect(Number.isFinite(actual)).toBe(true);
        expect(Math.abs(actual - value)).toBeLessThanOrEqual(MEAN_ABSOLUTE_TOLERANCE);
      } else {
        expect(actual).toBe(value);
      }
    }
  }
  return boundsByLevel;
}

it('reassembles a calibrated odd continuous pyramid with unequal child coverage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, validity, noDataValue, scale, offset} = RASTER_EXPORT_FIXTURE.continuous;
  const fixture = createRasterExportInput(
    device,
    'float32',
    Float32Array.from(input, value => value ?? NaN),
    validity
  );
  try {
    const {props} = fixture;
    const exporter = new GPURasterExportTiles({
      ...props,
      maximumByteLength: 292,
      maximumCoreHeight: 1,
      input: {...props.input, noDataValue, scale, offset}
    });
    const expected = referenceRasterPyramid(props.grid, referenceContinuousBase(), 'average', 3);
    expect(expected.map(level => level.values)).toEqual(RASTER_EXPORT_FIXTURE.continuous.expected);
    const bounds = await expectReassembledPyramid(exporter, props.grid, expected, 'float32');
    expect(bounds[0]).toEqual([
      [0, 0, 2, 1],
      [2, 0, 4, 1],
      [4, 0, 5, 1],
      [0, 1, 2, 2],
      [2, 1, 4, 2],
      [4, 1, 5, 2],
      [0, 2, 2, 3],
      [2, 2, 4, 3],
      [4, 2, 5, 3]
    ]);
    expect(bounds[1]).toEqual([
      [0, 0, 2, 1],
      [2, 0, 3, 1],
      [0, 1, 2, 2],
      [2, 1, 3, 2]
    ]);
    expect(bounds[2]).toEqual([
      [0, 0, 1, 1],
      [1, 0, 2, 1]
    ]);
    expect(exporter.reservedByteLength).toBe(292);
  } finally {
    fixture.destroy();
  }
}, 30000);

it.each([
  'mode',
  'nearest'
] as const)('reassembles signed categorical %s tiles in point-pixel coordinates', async policy => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {
    input,
    validity,
    noDataValue,
    expected: modeExpected,
    nearest
  } = RASTER_EXPORT_FIXTURE.categorical;
  const fixture = createRasterExportInput(device, 'sint32', Int32Array.from(input), validity);
  try {
    const {props} = fixture;
    const grid = {...props.grid, pixelInterpretation: 'point' as const};
    const exporter = new GPURasterExportTiles({
      ...props,
      grid,
      policy,
      input: {...props.input, noDataValue}
    });
    const expected = referenceRasterPyramid(grid, referenceCategoricalBase(), policy, 3);
    expect(expected.map(level => level.values)).toEqual(policy === 'mode' ? modeExpected : nearest);
    await expectReassembledPyramid(exporter, grid, expected, 'sint32');
  } finally {
    fixture.destroy();
  }
}, 30000);

it('keeps neighboring wide uint32 labels distinct without a supplied mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = [4294967294, 4294967293, 4294967293, 4294967294, 4294967292];
  const fixture = createRasterExportInput(device, 'uint32', Uint32Array.from(values));
  try {
    const {props} = fixture;
    const grid = {...props.grid, height: 1};
    const exporter = new GPURasterExportTiles({...props, grid, maximumCoreWidth: 1});
    const expected = referenceRasterPyramid(grid, values, 'mode', 3);
    expect(expected[3].values).toEqual([4294967292]);
    await expectReassembledPyramid(exporter, grid, expected, 'uint32');
  } finally {
    fixture.destroy();
  }
}, 30000);

it('exports a standalone crop with locally aligned overviews and the original world affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createRasterExportInput(device, 'float32', Float32Array.of(4, 8));
  try {
    const {props} = fixture;
    const grid: GPURasterMetadata = {
      ...props.grid,
      width: 2,
      height: 1,
      affine: [1, 0, 101, 0, -1, 200],
      levelZeroOrigin: [1, 0]
    };
    const exporter = new GPURasterExportTiles({...props, grid, maximumLevels: 1});
    expect(exporter.levels.map(level => level.levelZeroOrigin)).toEqual([
      [0, 0],
      [0, 0]
    ]);
    expect(exporter.levels[1].affine).toEqual([2, 0, 101, 0, -1, 200]);
    await expectReassembledPyramid(
      exporter,
      grid,
      [
        {width: 2, height: 1, values: [4, 8]},
        {width: 1, height: 1, values: [6]}
      ],
      'float32'
    );
  } finally {
    fixture.destroy();
  }
}, 30000);

it('keeps finite neighbors of unmasked NaN and infinity in coarse means', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createRasterExportInput(device, 'float32', Float32Array.of(NaN, 6, Infinity, 10));
  try {
    const {props} = fixture;
    const grid = {...props.grid, width: 4, height: 1};
    const exporter = new GPURasterExportTiles({...props, grid, maximumLevels: 2});
    await expectReassembledPyramid(
      exporter,
      grid,
      [
        {width: 4, height: 1, values: [null, 6, null, 10]},
        {width: 2, height: 1, values: [6, 10]},
        {width: 1, height: 1, values: [8]}
      ],
      'float32'
    );
  } finally {
    fixture.destroy();
  }
}, 30000);

it.each([
  {magnitude: 3e38, refusedLevel: 1, deliveredLevels: [0, 0]},
  {magnitude: 7e37, refusedLevel: 2, deliveredLevels: [0, 0, 1]}
])('refuses an unsafe float footprint at level $refusedLevel before yielding a partial mean', async ({
  magnitude,
  refusedLevel,
  deliveredLevels
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createRasterExportInput(
    device,
    'float32',
    Float32Array.of(magnitude, magnitude, 2, 2)
  );
  try {
    const {props} = fixture;
    const grid = {...props.grid, width: 4, height: 1};
    const exporter = new GPURasterExportTiles({...props, grid, maximumLevels: 2});
    expect(exporter.levels.map(level => level.width)).toEqual([4, 2, 1]);
    const seen: number[] = [];
    await expect(
      (async () => {
        for await (const tile of exporter) {
          expect(tile.validity.every(word => word === 1)).toBe(true);
          seen.push(tile.level);
        }
      })()
    ).rejects.toThrow(
      `tileoverview-test level ${refusedLevel} tile overflow: calibrated input magnitude must be at most`
    );
    expect(seen).toEqual(deliveredLevels);
  } finally {
    fixture.destroy();
  }
}, 30000);

it('releases tile buffers before a yield and after readback rejection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, validity, noDataValue, scale, offset} = RASTER_EXPORT_FIXTURE.continuous;
  const fixture = createRasterExportInput(
    device,
    'float32',
    Float32Array.from(input, value => value ?? NaN),
    validity
  );
  const buffers: Buffer[] = [];
  const createBuffer = device.createBuffer.bind(device);
  let failReadback = false;
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
    const buffer = createBuffer(bufferProps);
    const bufferId = 'id' in bufferProps ? bufferProps.id : undefined;
    if (bufferId?.startsWith('tileoverview-test-internal-')) buffers.push(buffer);
    if (failReadback && bufferId === 'tileoverview-test-internal-readback') {
      const read = buffer.readAsync.bind(buffer);
      buffer.readAsync = async (byteOffset, byteLength) => {
        await read(byteOffset, byteLength);
        throw new Error('test readback rejection');
      };
    }
    return buffer;
  });
  try {
    const {props} = fixture;
    const exporter = new GPURasterExportTiles({
      ...props,
      input: {...props.input, noDataValue, scale, offset}
    });
    let count = 0;
    for await (const tile of exporter) {
      expect(buffers.length).toBeGreaterThan(0);
      const allocatedBytes = buffers.reduce((total, buffer) => total + buffer.byteLength, 0);
      const snapshotBytes = tile.values.byteLength + tile.validity.byteLength;
      const copiedStatusBytes = Uint32Array.BYTES_PER_ELEMENT;
      expect(allocatedBytes + snapshotBytes + copiedStatusBytes).toBe(172);
      expect(allocatedBytes + snapshotBytes + copiedStatusBytes).toBeLessThanOrEqual(
        exporter.reservedByteLength
      );
      expect(buffers.every(buffer => buffer.destroyed)).toBe(true);
      expect(props.valuesBuffer.destroyed).toBe(false);
      expect(props.validityBuffer?.destroyed).toBe(false);
      expect(Array.from(tile.values)).toEqual([0, NaN, 8, 10]);
      expect(Array.from(tile.validity)).toEqual([1, 0, 1, 1]);
      await expect(exporter[Symbol.asyncIterator]().next()).rejects.toThrow(
        'tileoverview-test permits one active iterator at a time'
      );
      count++;
      break;
    }
    expect(count).toBe(1);
    expect(buffers.filter(buffer => buffer.id.endsWith('-readback'))).toHaveLength(1);

    failReadback = true;
    await expect(exporter[Symbol.asyncIterator]().next()).rejects.toThrow(
      'test readback rejection'
    );
    expect(buffers.every(buffer => buffer.destroyed)).toBe(true);

    failReadback = false;
    const restarted = exporter[Symbol.asyncIterator]();
    try {
      const first = await restarted.next();
      expect(first.done).toBe(false);
      if (!first.done) expect(first.value.corePixelBounds).toEqual([0, 0, 2, 2]);
    } finally {
      await restarted.return();
    }
  } finally {
    allocation.mockRestore();
    fixture.destroy();
  }
}, 30000);

it('rejects a discarded submission even when staging maps and allows a valid retry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createRasterExportInput(device, 'uint32', Uint32Array.of(7));
  const usage = Buffer.STORAGE | Buffer.COPY_SRC;
  const shared = device.createBuffer({data: Uint32Array.of(99, 7, 99, 2), usage});
  const createBuffer = device.createBuffer.bind(device);
  let discardedWords: number[] | undefined;
  let staging: Buffer | undefined;
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
    const buffer = createBuffer(bufferProps);
    if ('id' in bufferProps && bufferProps.id === 'tileoverview-test-internal-readback') {
      staging = buffer;
      const read = buffer.readAsync.bind(buffer);
      buffer.readAsync = async () => {
        const bytes = await read();
        discardedWords = Array.from(new Uint32Array(bytes.buffer, bytes.byteOffset, 3));
        return bytes;
      };
    }
    return buffer;
  });
  const submission = vi.spyOn(device, 'submit').mockImplementation(commandBuffer => {
    commandBuffer?.destroy();
  });
  try {
    const {props, graph} = fixture;
    const handle = graph.importBuffer({id: 'shared', byteLength: shared.byteLength, usage}, shared);
    const grid = {...props.grid, width: 1, height: 1};
    const exporter = new GPURasterExportTiles({
      ...props,
      grid,
      maximumLevels: 0,
      input: {
        ...props.input,
        storage: {
          kind: 'buffer',
          values: graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 4})
        },
        validity: graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 12})
      },
      valuesBuffer: shared,
      validityBuffer: shared
    });
    await expect(exporter[Symbol.asyncIterator]().next()).rejects.toThrow(
      'tileoverview-test level 0 tile submission did not complete'
    );
    expect(discardedWords).toEqual([0, 0, 0]);
    expect(staging?.destroyed).toBe(true);
    submission.mockRestore();
    await expectReassembledPyramid(exporter, grid, [{width: 1, height: 1, values: [7]}], 'uint32');
    expect(shared.destroyed).toBe(false);
  } finally {
    submission.mockRestore();
    allocation.mockRestore();
    shared.destroy();
    fixture.destroy();
  }
}, 30000);
