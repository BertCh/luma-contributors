// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterBandCalibration} from '../../../src/raster-analysis/band-calibration/index';
import {GPURasterDarkObjectCorrection} from '../../../src/raster-analysis/dark-object-correction/index';
import {GPURasterNBR} from '../../../src/raster-analysis/spectral-indices/gpu-raster-nbr';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeBurnRatioOracle,
  computeDarkObjectOracle,
  DARK_PIXELS,
  FLOAT32_MAXIMUM,
  HAZE_GRID,
  NBR_EPSILON,
  NEAR_INFRARED,
  OTHER_DARK_PIXELS,
  SHORTWAVE_INFRARED,
  UNUSABLE_DARK_PIXELS
} from './dark-object-correction-oracle';

const PADDING = 4312;
const REFLECTANCE_TOLERANCE = 2e-7;
const INDEX_TOLERANCE = 3e-6;

function padded(values: readonly number[], byteOffset: number, padding = PADDING) {
  return [...Array<number>(byteOffset / 4).fill(padding), ...values, padding];
}

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let nextWordOffset = 1;
  function takeByteOffset() {
    const wordOffset = nextWordOffset++;
    // A 256-byte binding base plus a one-word prefix. Other views have distinct prefixes.
    return wordOffset === 1 ? 260 : wordOffset * 4;
  }
  function createView<Format extends 'float32' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset: number
  ) {
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, id, buffer, format);
    return {buffer, view: graph.createDataView(imported.buffer, {format, length, byteOffset})};
  }
  return {
    graph,
    input<Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      values: readonly number[]
    ) {
      const byteOffset = takeByteOffset();
      const pack = (source: readonly number[]) => {
        const words = padded(source, byteOffset, 0);
        return format === 'float32' ? Float32Array.from(words) : Uint32Array.from(words);
      };
      const buffer = createInputBuffer(device, pack(values));
      return {
        ...createView(id, buffer, format, values.length, byteOffset),
        write: (source: readonly number[]) => buffer.write(pack(source))
      };
    },
    output<Format extends 'float32' | 'uint32'>(id: string, format: Format, length: number) {
      const byteOffset = takeByteOffset();
      const wordCount = byteOffset / 4 + length + 1;
      const buffer = createOutputBuffer(device, wordCount);
      buffer.write(
        format === 'float32'
          ? new Float32Array(wordCount).fill(PADDING)
          : new Uint32Array(wordCount).fill(PADDING)
      );
      return createView(id, buffer, format, length, byteOffset);
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

async function expectFloatValues(
  output: {buffer: Buffer; view: GraphDataView<'float32'>},
  expected: readonly (number | null)[],
  tolerance = REFLECTANCE_TOLERANCE
) {
  const values = await readFloat32(output.buffer);
  const wordOffset = output.view.byteOffset / 4;
  expect(values.slice(0, wordOffset)).toEqual(Array(wordOffset).fill(PADDING));
  expect(values.slice(wordOffset + expected.length)).toEqual([PADDING]);
  for (const [index, value] of expected.entries()) {
    const actual = values[wordOffset + index];
    if (value === null) expect(actual, `cell ${index}`).toBeNaN();
    else {
      expect(Number.isFinite(actual), `cell ${index}`).toBe(true);
      expect(Math.abs(actual - value), `cell ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

async function expectUintValues(
  output: {buffer: Buffer; view: GraphDataView<'uint32'>},
  expected: readonly number[]
) {
  expect(await readUint32(output.buffer)).toEqual(padded(expected, output.view.byteOffset));
}

function addDirectCorrection(
  fixture: ReturnType<typeof createFixture>,
  grid: GPURasterMetadata,
  calibrated: readonly number[],
  selection: readonly number[],
  inputValidity?: GraphDataView<'uint32'>
) {
  const source = fixture.input('toa', 'float32', calibrated);
  const mask = fixture.input('direct-dark-mask', 'uint32', selection);
  const values = fixture.output('spectral-values', 'float32', calibrated.length);
  const validity = fixture.output('spectral-validity', 'uint32', calibrated.length);
  const path = fixture.output('path', 'float32', 1);
  fixture.graph.add(
    new GPURasterDarkObjectCorrection({
      grid,
      input: {
        id: 'toa',
        format: 'float32',
        storage: {kind: 'buffer', values: source.view},
        validity: inputValidity
      },
      mask: mask.view,
      output: {values: values.view, validity: validity.view, pathReflectance: path.view}
    })
  );
  return {source, mask, values, validity, path};
}

it('calibrates L1C DN, corrects each band and feeds NBR across dark-mask replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph} = fixture;
  const cellCount = HAZE_GRID.width * HAZE_GRID.height;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const mask = fixture.input('dark-mask', 'uint32', DARK_PIXELS);
    function addBand(name: string, band: typeof NEAR_INFRARED) {
      const source = fixture.input(`${name}-dn`, 'uint32', band.digitalNumbers);
      const validity = fixture.input(`${name}-dn-validity`, 'uint32', band.sourceValidity);
      const calibrated = fixture.output(`${name}-toa`, 'float32', cellCount);
      const calibratedValidity = fixture.output(`${name}-toa-validity`, 'uint32', cellCount);
      const nativeBand = {
        id: name,
        format: 'uint32' as const,
        storage: {kind: 'buffer' as const, values: source.view},
        validity: validity.view,
        noDataValue: 0,
        scale: 1 / band.quantification,
        offset: band.radiometricOffset / band.quantification
      };
      const bandId = nativeBand.id;
      const calibration = new GPURasterBandCalibration({
        id: `${bandId}-calibrate`,
        grid: HAZE_GRID,
        input: nativeBand,
        encoding: {kind: 'asset-scale-offset'},
        output: {values: calibrated.view, validity: calibratedValidity.view}
      });
      graph.add(calibration);
      const values = fixture.output(`${name}-corrected`, 'float32', cellCount);
      const correctedValidity = fixture.output(`${name}-corrected-validity`, 'uint32', cellCount);
      const path = fixture.output(`${name}-path`, 'float32', 1);
      const approximation = fixture.output(`${name}-approximation`, 'uint32', 1);
      const correction = new GPURasterDarkObjectCorrection({
        id: `${bandId}-correct`,
        grid: HAZE_GRID,
        input: calibration.outputBand,
        mask: mask.view,
        output: {
          values: values.view,
          validity: correctedValidity.view,
          pathReflectance: path.view,
          status: {approximation: approximation.view}
        }
      });
      graph.add(correction);
      return {correction, values, validity: correctedValidity, path, approximation};
    }

    const near = addBand('near-infrared', NEAR_INFRARED);
    const short = addBand('shortwave-infrared', SHORTWAVE_INFRARED);
    const index = fixture.output('nbr', 'float32', cellCount);
    const indexValidity = fixture.output('nbr-validity', 'uint32', cellCount);
    graph.add(
      new GPURasterNBR({
        width: HAZE_GRID.width,
        height: HAZE_GRID.height,
        nearInfrared: near.correction.outputBand,
        shortwaveInfrared2: short.correction.outputBand,
        epsilon: NBR_EPSILON,
        output: index.view,
        outputValidity: indexValidity.view
      })
    );
    compiled = graph.compile();

    for (const selection of [DARK_PIXELS, OTHER_DARK_PIXELS, UNUSABLE_DARK_PIXELS, DARK_PIXELS]) {
      mask.write(selection);
      submitGraph(device, compiled);
      const nearExpected = computeDarkObjectOracle(NEAR_INFRARED.calibrated, selection);
      const shortExpected = computeDarkObjectOracle(SHORTWAVE_INFRARED.calibrated, selection);
      for (const [result, expected] of [
        [near, nearExpected],
        [short, shortExpected]
      ] as const) {
        await expectFloatValues(result.path, [expected.pathReflectance]);
        await expectFloatValues(result.values, expected.values);
        await expectUintValues(result.validity, expected.validity);
        await expectUintValues(result.approximation, [Number(expected.pathReflectance !== null)]);
      }
      const expectedIndex = computeBurnRatioOracle(nearExpected.values, shortExpected.values);
      await expectFloatValues(index, expectedIndex, INDEX_TOLERANCE);
      await expectUintValues(
        indexValidity,
        expectedIndex.map(value => Number(value !== null))
      );
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('finds a dark pixel in a second reduction workgroup, rejects nonfinite reflectance and floors a negative path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph} = fixture;
  const grid = {...HAZE_GRID, width: 129};
  const cellCount = grid.width * grid.height;
  const calibrated = Array<number>(cellCount).fill(0.75);
  calibrated[0] = 0.0625;
  calibrated[1] = NaN;
  calibrated[2] = Infinity;
  calibrated[4] = 0.375;
  calibrated[5] = -0.25;
  calibrated[256] = 0.125;
  calibrated[257] = -Infinity;
  const selection = Array<number>(cellCount).fill(0);
  for (const index of [1, 2, 4, 256, 257]) selection[index] = 3;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const {mask, values, validity, path} = addDirectCorrection(
      fixture,
      grid,
      calibrated,
      selection
    );
    compiled = graph.compile();
    for (const [flag, expectedPath] of [
      [0, 0.125],
      [1, 0]
    ] as const) {
      selection[5] = flag;
      mask.write(selection);
      submitGraph(device, compiled);
      const expected = computeDarkObjectOracle(calibrated, selection);
      expect(expected.pathReflectance).toBe(expectedPath);
      await expectFloatValues(path, [expectedPath], 0);
      await expectFloatValues(values, expected.values, 0);
      await expectUintValues(validity, expected.validity);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('honors validity for finite inputs during selection and subtraction, including on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph} = fixture;
  const grid = {...HAZE_GRID, width: 3, height: 1};
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const inputValidity = fixture.input('toa-validity', 'uint32', [0, 7, 1]);
    const {source, mask, values, validity, path} = addDirectCorrection(
      fixture,
      grid,
      [0.01, 0.08, 0.3],
      [1, 1, 0],
      inputValidity.view
    );
    const offsets = [inputValidity, source, mask, values, validity, path].map(
      port => port.view.byteOffset
    );
    expect(offsets).toContain(260);
    expect(new Set(offsets).size).toBe(offsets.length);
    compiled = graph.compile();

    submitGraph(device, compiled);
    await expectFloatValues(path, [0.08]);
    await expectFloatValues(values, [null, 0, 0.22]);
    await expectUintValues(validity, [0, 1, 1]);

    inputValidity.buffer.write(new Uint32Array([1]), inputValidity.view.byteOffset);
    submitGraph(device, compiled);
    await expectFloatValues(path, [0.01]);
    await expectFloatValues(values, [0, 0.07, 0.29]);
    await expectUintValues(validity, [1, 1, 1]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('withholds out-of-range residuals and retains a residual exactly at the float32 limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph} = fixture;
  const grid = {...HAZE_GRID, width: 2, height: 1};
  const boundaryPath = 2 ** 127;
  const cases = [
    [FLOAT32_MAXIMUM, -FLOAT32_MAXIMUM],
    [FLOAT32_MAXIMUM, -1],
    [boundaryPath, boundaryPath - FLOAT32_MAXIMUM]
  ];
  const selection = [1, 0];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const {source, values, validity, path} = addDirectCorrection(
      fixture,
      grid,
      cases[0],
      selection
    );
    compiled = graph.compile();
    for (const calibrated of cases) {
      source.write(calibrated);
      submitGraph(device, compiled);
      const expected = computeDarkObjectOracle(calibrated, selection);
      await expectFloatValues(path, [expected.pathReflectance], 0);
      await expectFloatValues(values, expected.values, 0);
      await expectUintValues(validity, expected.validity);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
