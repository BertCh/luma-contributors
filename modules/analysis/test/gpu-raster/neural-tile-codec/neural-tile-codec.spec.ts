// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {initializeGPURasterNeuralField} from '../../../src/raster-analysis/neural-field/index';
import {
  GPURasterNeuralTileCodec,
  getGPURasterNeuralTileCodecLayout,
  getGPURasterNeuralTileCodecTimeParameterValues,
  type GPURasterNeuralTileCodecDecodeProps,
  type GPURasterNeuralTileCodecEncodeProps
} from '../../../src/raster-analysis/neural-tile-codec/index';
import {getGPURepresentationErrorReportParameterValues} from '../../../src/raster-analysis/representation-error/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  computeRepresentationErrorOracle,
  type RepresentationErrorOracleRow
} from '../representation-error/representation-error-oracle';
import {
  decodeReferenceSlice,
  fitConstantFeatureTiles,
  fitFourierReadout,
  interpolateReference,
  packReferenceModel,
  packReferenceSlice,
  unpackReferenceModel,
  type ReferenceSlice
} from './neural-tile-codec-reference';

const model = {
  bandCount: 1,
  hiddenWidths: [],
  encoding: {kind: 'fourier' as const, frequencyCount: 1}
};
const initialized = initializeGPURasterNeuralField(model);
const VIEW_OFFSET = 16;
type Fixture = ReturnType<typeof makeSpatialFixture>;

function expectNumbers(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    if (!Number.isFinite(expected[index])) expect(value).toBe(expected[index]);
    else {
      expect(Number.isFinite(value)).toBe(true);
      expect(Math.abs(value - expected[index]), `error at row ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

function expectTable(
  table: {readMetrics: number[]; readCounts: number[]; readDiagnostics: number[]},
  expected: readonly RepresentationErrorOracleRow[]
) {
  expect(table.readCounts).toEqual(expected.flatMap(row => row.counts));
  expect(table.readDiagnostics).toEqual(expected.flatMap(row => row.diagnostics));
  expectNumbers(
    table.readMetrics,
    expected.flatMap(row => row.metrics),
    0.0002
  );
}

function fixtureTable(fixture: Fixture, length: number) {
  const metrics = fixture.view('float32', new Float32Array(4 * length), VIEW_OFFSET);
  const counts = fixture.view('uint32', new Uint32Array(4 * length), VIEW_OFFSET);
  const diagnostics = fixture.view('uint32', new Uint32Array(4 * length), VIEW_OFFSET);
  return {
    views: {
      metrics: fixture.graph.createDataView(metrics.view.buffer, {
        format: 'float32x4',
        length,
        byteOffset: VIEW_OFFSET
      }),
      counts: fixture.graph.createDataView(counts.view.buffer, {
        format: 'uint32x4',
        length,
        byteOffset: VIEW_OFFSET
      }),
      diagnostics: fixture.graph.createDataView(diagnostics.view.buffer, {
        format: 'uint32x4',
        length,
        byteOffset: VIEW_OFFSET
      })
    },
    read: async () => ({
      readMetrics: await readFloats(metrics.buffer, VIEW_OFFSET),
      readCounts: await readIntegers(counts.buffer, VIEW_OFFSET),
      readDiagnostics: await readIntegers(diagnostics.buffer, VIEW_OFFSET)
    })
  };
}

function addDecodeExample(
  fixture: Fixture,
  id: string,
  grid: GPURasterMetadata,
  tileSize: number,
  slice: ReferenceSlice,
  options: {
    haloSize?: number;
    resolution?: GPURasterNeuralTileCodecDecodeProps['resolution'];
    basis?: readonly [number, number];
    time?: {upper: ReferenceSlice; lowerTime: number; upperTime: number; queryTime: number};
  } = {}
) {
  const {view} = fixture;
  const importSlice = (encoded: ReferenceSlice) => {
    const packed = packReferenceSlice(encoded);
    return {
      models: view('uint32', packed.models).view,
      validity: view('uint32', packed.validity).view
    };
  };
  const resolution = options.resolution ?? grid;
  const cellCount = resolution.width * resolution.height;
  const values = view('float32', new Float32Array(cellCount));
  const validity = view('uint32', new Uint32Array(cellCount));
  const complete = view('uint32', Uint32Array.of(9));
  const approximation = view('uint32', Uint32Array.of(9));
  const time = options.time;
  fixture.graph.add(
    new GPURasterNeuralTileCodec({
      id,
      grid,
      tileSize,
      model,
      mode: 'decode',
      resolution: options.resolution,
      haloSize: options.haloSize,
      encoded: importSlice(slice),
      denseControls: view('float32', initialized.denseControls).view,
      frequencies: view('float32', Float32Array.from(options.basis ?? [0, 0])).view,
      temporal: time && {
        upper: importSlice(time.upper),
        parameters: view(
          'float32',
          getGPURasterNeuralTileCodecTimeParameterValues(
            time.lowerTime,
            time.upperTime,
            time.queryTime
          )
        ).view,
        temporalContext: {
          encoding: 'float32-relative',
          epoch: 0n,
          unit: 'second',
          axis: {kind: 'irregular'}
        }
      },
      output: {
        values: values.view,
        validity: validity.view,
        status: {complete: complete.view, approximation: approximation.view}
      }
    })
  );
  return {
    values: () => readFloats(values.buffer),
    validity: () => readIntegers(validity.buffer),
    complete: () => readIntegers(complete.buffer)
  };
}

it('ignores out-of-range phases in NoData rows and certifies every positive-weight contribution', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 4,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const masked = addDecodeExample(
      fixture,
      'masked-phases',
      grid,
      4,
      {
        models: [[0, 0, 1]],
        validity: Uint32Array.of(0, 1, 1, 0)
      },
      {basis: [2000, 0]}
    );
    const sourceMask = new Uint32Array(31 * 31);
    sourceMask[8 * 31 + 8] = 1;
    const missing = addDecodeExample(
      fixture,
      'tiny-missing-weight',
      {...grid, width: 31, height: 31},
      16,
      {
        models: [[0, 0, 1], [0, 0, 1], [0, 0, 1], undefined],
        validity: sourceMask
      },
      {haloSize: 8, resolution: {width: 29, height: 29}}
    );
    await fixture.run();
    expect(await masked.values()).toEqual([NaN, 1, 1, NaN]);
    expect(await masked.validity()).toEqual([0, 1, 1, 0]);
    expect(await masked.complete()).toEqual([1]);
    const expected = new Array(29 * 29).fill(NaN);
    expected[7 * 29 + 7] = 1;
    expect(await missing.values()).toEqual(expected);
    expect(await missing.validity()).toEqual(expected.map(value => Number(Number.isFinite(value))));
    // Both axes of the absent tile owe 1/928, below the former weight-sum tolerance in product.
    expect(await missing.complete()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('retains a small contribution near the upper time without subtracting the upper weight from one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const validity = Uint32Array.of(1);
    const decoded = addDecodeExample(
      fixture,
      'asymmetric-times',
      grid,
      2,
      {models: [[0, 0, 86400]], validity},
      {
        time: {
          upper: {models: [[0, 0, 0]], validity},
          lowerTime: -86400,
          upperTime: 0.001,
          queryTime: 0
        }
      }
    );
    await fixture.run();
    const expected = (86400 * Math.fround(0.001)) / (86400 + Math.fround(0.001));
    expectNumbers(await decoded.values(), [expected], 0.00000001);
    expect(await decoded.validity()).toEqual([1]);
    expect(await decoded.complete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
}, 60_000);

function addEncoder(
  fixture: Fixture,
  grid: GPURasterMetadata,
  tileSize: number,
  id: string,
  source: Float32Array,
  validity: Uint32Array,
  warmStart: GPURasterNeuralTileCodecEncodeProps['warmStart'],
  options: {basis: Float32Array; initialWeights: Float32Array} = {
    basis: new Float32Array(2),
    initialWeights: new Float32Array(3)
  }
) {
  const model = {
    bandCount: 1,
    hiddenWidths: [],
    encoding: {kind: 'fourier' as const, frequencyCount: options.basis.length / 2}
  };
  const initialized = initializeGPURasterNeuralField(model);
  const layout = getGPURasterNeuralTileCodecLayout(grid, model, tileSize);
  const {view} = fixture;
  const sourceValues = view('float32', source, VIEW_OFFSET);
  const models = view(
    'uint32',
    new Uint32Array(layout.modelWordCount).fill(0xffffffff),
    VIEW_OFFSET
  );
  const packedValidity = view(
    'uint32',
    new Uint32Array(layout.validityWordCount).fill(0xffffffff),
    VIEW_OFFSET
  );
  const values = view('float32', new Float32Array(source.length), VIEW_OFFSET);
  const reconstructedValidity = view('uint32', new Uint32Array(source.length), VIEW_OFFSET);
  const tiles = fixtureTable(fixture, layout.tileCount);
  const global = fixtureTable(fixture, 1);
  const word = () => view('uint32', Uint32Array.of(9), VIEW_OFFSET);
  const reportStatus = {complete: word(), validity: word(), invalidCount: word()};
  const status = {
    complete: word(),
    approximation: word(),
    iterationCount: word(),
    converged: word(),
    invalidCount: word(),
    iterationLimitReached: word()
  };
  const readStatus = async (fields: Record<string, ReturnType<typeof word>>) =>
    Object.fromEntries(
      await Promise.all(
        Object.entries(fields).map(async ([name, field]) => [
          name,
          (await readIntegers(field.buffer, VIEW_OFFSET))[0]
        ])
      )
    );
  const codec = new GPURasterNeuralTileCodec({
    id,
    mode: 'encode',
    grid,
    tileSize,
    warmStart,
    model,
    maximumIterations: 1,
    batchSize: 32,
    denseControls: view('float32', initialized.denseControls).view,
    frequencies: view('float32', options.basis).view,
    initialWeights: view('float32', options.initialWeights).view,
    minibatchParameters: view('uint32', initialized.minibatchParameters).view,
    adamParameters: view(
      'float32',
      getGPUAdamStepParameterValues({learningRate: 1, beta1: 0, beta2: 0, epsilon: 1})
    ).view,
    errorParameters: view(
      'float32',
      getGPURepresentationErrorReportParameterValues({dataRange: 64, tolerance: 2})
    ).view,
    band: {
      id: 'native',
      format: 'float32',
      storage: {kind: 'buffer', values: sourceValues.view},
      validity: view('uint32', validity, VIEW_OFFSET).view,
      scale: 2,
      offset: 1,
      noDataValue: -99
    },
    output: {
      encoded: {models: models.view, validity: packedValidity.view},
      reconstruction: {values: values.view, validity: reconstructedValidity.view},
      error: {
        tiles: tiles.views,
        global: global.views,
        status: {
          complete: reportStatus.complete.view,
          validity: reportStatus.validity.view,
          invalidCount: reportStatus.invalidCount.view
        }
      },
      status: {
        complete: status.complete.view,
        approximation: status.approximation.view,
        iterationCount: status.iterationCount.view,
        converged: status.converged.view,
        invalidCount: status.invalidCount.view,
        iterationLimitReached: status.iterationLimitReached.view
      }
    }
  });
  fixture.graph.add(codec);
  return {
    codec,
    sourceValues,
    models,
    packedValidity,
    values,
    reconstructedValidity,
    tiles,
    global,
    readCodecStatus: () => readStatus(status),
    readReportStatus: () => readStatus(reportStatus)
  };
}

it('measures error after quantizing a spatial readout with parameters in two payload words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 4,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const basis = Float32Array.of(1, 0, 0.5, 0);
    const initialWeights = Float32Array.of(0, -0.25, -0.2, 0, 0.125);
    const valid = new Uint32Array(4).fill(1);
    // The first sine is [+1,-1,+1,-1]. The second cosine is [-1,+1,+1,-1] times sqrt(1/2).
    // Target residuals at the seed are 2 - 2 * firstSine, so the bias and first sine must move.
    const sine = [1, -1, 1, -1];
    const cosine = [-1, 1, 1, -1];
    const native = Float32Array.from(
      sine,
      (value, index) => (2.125 - 2.25 * value - 0.2 * Math.SQRT1_2 * cosine[index] - 1) / 2
    );
    const calibrated = Array.from(native, value => Math.fround(2 * value + 1));
    const reference = fitFourierReadout(calibrated, Array.from(basis), Array.from(initialWeights));
    const expectedWords = packReferenceModel(reference.fitted);
    const before = reference.decode(reference.fitted);
    const after = reference.decode(unpackReferenceModel(expectedWords, 5));
    const rmse = (prediction: readonly number[]) =>
      Math.sqrt(
        prediction.reduce((sum, value, index) => sum + (value - calibrated[index]) ** 2, 0) /
          calibrated.length
      );
    expect(Math.abs(rmse(before) - rmse(after))).toBeGreaterThan(0.0005);
    expect(expectedWords[2]).toBe(112);
    const encoder = addEncoder(fixture, grid, 4, 'spatial', native, valid, undefined, {
      basis,
      initialWeights
    });
    await fixture.run();
    const actualWords = Uint32Array.from(await readIntegers(encoder.models.buffer, VIEW_OFFSET));
    expect(actualWords.slice(1)).toEqual(expectedWords.slice(1));
    expectNumbers(
      unpackReferenceModel(actualWords, 5),
      unpackReferenceModel(expectedWords, 5),
      0.00002
    );
    expectNumbers(await readFloats(encoder.values.buffer, VIEW_OFFSET), after, 0.00005);
    const report = await encoder.tiles.read();
    expect(Math.abs(report.readMetrics[1] - rmse(after))).toBeLessThan(0.00005);
    expect(Math.abs(report.readMetrics[1] - rmse(before))).toBeGreaterThan(0.0005);
    expect(await encoder.readCodecStatus()).toMatchObject({complete: 1});
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('measures reconstruction-error flicker across three independently fitted slices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 2,
      height: 2,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const valid = new Uint32Array(4).fill(1);
    const signal = [0, 2, 4];
    const native = signal.map(value => new Float32Array(4).fill((value - 1) / 2));
    const sharedFirst = addEncoder(fixture, grid, 2, 'frame-zero', native[0], valid, undefined);
    const coldMiddle = addEncoder(fixture, grid, 2, 'cold-middle', native[1], valid, undefined);
    const coldLast = addEncoder(fixture, grid, 2, 'cold-last', native[2], valid, undefined);
    const warmMiddle = addEncoder(fixture, grid, 2, 'warm-middle', native[1], valid, {
      kind: 'previous',
      models: sharedFirst.models.view
    });
    const warmLast = addEncoder(fixture, grid, 2, 'warm-last', native[2], valid, {
      kind: 'previous',
      models: warmMiddle.models.view
    });
    await fixture.run();
    const measure = async (encoders: readonly ReturnType<typeof addEncoder>[]) => {
      const rasters = await Promise.all(
        encoders.map(encoder => readFloats(encoder.values.buffer, VIEW_OFFSET))
      );
      return rasters[0].map(
        (first, index) =>
          rasters[2][index] - signal[2] - 2 * (rasters[1][index] - signal[1]) + (first - signal[0])
      );
    };
    const cold = await measure([sharedFirst, coldMiddle, coldLast]);
    const warm = await measure([sharedFirst, warmMiddle, warmLast]);
    // Cold predictions are 0, 8/5, 16/9. Warm frame two starts at 8/5 and adds 2*(24/5)/(1+24/5).
    expectNumbers(cold, new Array(4).fill(16 / 9 - 16 / 5), 0.00005);
    expectNumbers(warm, new Array(4).fill(48 / 29 - 8 / 5), 0.00005);
    expect(Math.abs(warm[0])).toBeLessThan(Math.abs(cold[0]));
  } finally {
    fixture.destroy();
  }
}, 120_000);

it('falls back to the entire cold initializer when a predecessor has one reserved byte', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 2,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const previous = fixture.view('uint32', Uint32Array.of(0x3f800000, 0x007f007f), VIEW_OFFSET);
    const encoder = addEncoder(
      fixture,
      grid,
      2,
      'warm-replay',
      Float32Array.of(0.5, 0.5),
      Uint32Array.of(1, 1),
      {kind: 'previous', models: previous.view}
    );
    await fixture.run();
    expectNumbers(await readFloats(encoder.values.buffer, VIEW_OFFSET), [2, 2], 0.00001);
    previous.buffer.write(Uint32Array.of(0x3f800000, 0x007f807f), VIEW_OFFSET);
    await fixture.run();
    expectNumbers(await readFloats(encoder.values.buffer, VIEW_OFFSET), [1.6, 1.6], 0.00002);
    expect(await encoder.readCodecStatus()).toMatchObject({complete: 1});
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('fits clipped halos, warm starts from neighbours and the previous slice, and measures packed round-trip error', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 7,
      height: 5,
      affine: [2, 0, 13, 0, -3, 21],
      pixelInterpretation: 'area'
    };
    const tileSize = 4;
    const lower = Float32Array.from(
      {length: 35},
      (_, cell) => (cell % 7) - 2 + Math.floor(cell / 7)
    );
    lower[1] = -99;
    lower[32] = NaN;
    const upper = lower.map(value => (Number.isFinite(value) && value !== -99 ? value + 2 : value));
    const authorityMask = new Uint32Array(35).fill(1);
    authorityMask[12] = 0;
    const lowerCodec = addEncoder(fixture, grid, tileSize, 'lower', lower, authorityMask, {
      kind: 'neighbor'
    });
    const upperCodec = addEncoder(fixture, grid, tileSize, 'upper', upper, authorityMask, {
      kind: 'previous',
      models: lowerCodec.models.view
    });
    expect(lowerCodec.codec.layout.ratio).toBe(140 / 60);
    const accepted = authorityMask.map((keep, index) =>
      Number(keep !== 0 && Number.isFinite(lower[index]) && lower[index] !== -99)
    );
    const calibratedLower = lower.map(value => 2 * value + 1);
    const calibratedUpper = upper.map(value => 2 * value + 1);
    const expectedLower = fitConstantFeatureTiles(
      grid,
      tileSize,
      1,
      calibratedLower,
      accepted,
      'neighbor'
    );
    const expectedUpper = fitConstantFeatureTiles(
      grid,
      tileSize,
      1,
      calibratedUpper,
      accepted,
      expectedLower
    );
    const cold = fitConstantFeatureTiles(grid, tileSize, 1, calibratedUpper, accepted);
    expect(expectedUpper.models[1]?.[0]).not.toBeCloseTo(cold.models[1]?.[0] ?? 0, 2);
    await fixture.run();
    for (const [native, encoder, expected] of [
      [lower, lowerCodec, expectedLower],
      [upper, upperCodec, expectedUpper]
    ] as const) {
      const packed = packReferenceSlice(expected);
      const actual = await readIntegers(encoder.models.buffer, VIEW_OFFSET);
      const headers = new Float32Array(
        Uint32Array.from(actual.filter((_, index) => index % 2 === 0)).buffer
      );
      expectNumbers(
        Array.from(headers),
        expected.models.map(tile => Math.abs(tile?.[0] ?? NaN)),
        0.00002
      );
      expect(actual.filter((_, index) => index % 2 === 1)).toEqual(
        Array.from(packed.models).filter((_, index) => index % 2 === 1)
      );
      expect(await readIntegers(encoder.packedValidity.buffer, VIEW_OFFSET)).toEqual(
        Array.from(packed.validity)
      );
      const reconstruction = decodeReferenceSlice(grid, grid, tileSize, 1, expected);
      expectNumbers(await readFloats(encoder.values.buffer, VIEW_OFFSET), reconstruction, 0.00005);
      expect(await readIntegers(encoder.reconstructedValidity.buffer, VIEW_OFFSET)).toEqual(
        Array.from(accepted)
      );
      const oracle = computeRepresentationErrorOracle({
        ...grid,
        tileSize,
        reference: native,
        referenceValidity: authorityMask,
        referenceCalibration: {scale: 2, offset: 1, noDataValue: -99},
        reconstructed: Float32Array.from(reconstruction),
        reconstructedValidity: accepted,
        dataRange: 64,
        tolerance: 2
      });
      expectTable(await encoder.tiles.read(), oracle.tiles);
      expectTable(await encoder.global.read(), [oracle.global]);
      expect(await encoder.readReportStatus()).toEqual(oracle.status);
      expect(await encoder.readCodecStatus()).toEqual({
        complete: 1,
        approximation: 1,
        iterationCount: 1,
        iterationLimitReached: 1,
        converged: 0,
        invalidCount: 0
      });
    }
    upperCodec.sourceValues.buffer.write(new Float32Array(35).fill(NaN), VIEW_OFFSET);
    await fixture.run();
    expect(await readIntegers(upperCodec.packedValidity.buffer, VIEW_OFFSET)).toEqual([0, 0]);
    expect(await readIntegers(upperCodec.models.buffer, VIEW_OFFSET)).toEqual([
      0x7fc00000, 0, 0x7fc00000, 0, 0x7fc00000, 0, 0x7fc00000, 0
    ]);
    expect(await readIntegers(upperCodec.reconstructedValidity.buffer, VIEW_OFFSET)).toEqual(
      new Array(35).fill(0)
    );
    expect((await readFloats(upperCodec.values.buffer, VIEW_OFFSET)).every(Number.isNaN)).toBe(
      true
    );
    expect(await upperCodec.readCodecStatus()).toEqual({
      complete: 1,
      approximation: 1,
      iterationCount: 0,
      iterationLimitReached: 0,
      converged: 0,
      invalidCount: 0
    });

    lowerCodec.sourceValues.buffer.write(new Float32Array(35).fill(NaN), VIEW_OFFSET);
    upperCodec.sourceValues.buffer.write(upper, VIEW_OFFSET);
    await fixture.run();
    expectNumbers(
      await readFloats(upperCodec.values.buffer, VIEW_OFFSET),
      decodeReferenceSlice(grid, grid, tileSize, 1, cold),
      0.00005
    );
    expect(await upperCodec.readCodecStatus()).toMatchObject({
      complete: 1,
      iterationCount: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
}, 120_000);

it('decodes signed nonconstant weights across four halos and interpolates time with endpoint-aware NoData on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 3,
      height: 3,
      affine: [3, 0.5, 100, -0.25, -2, 500],
      pixelInterpretation: 'point'
    };
    const resolution = {width: 7, height: 5};
    const frequency = [0.375, -0.25] as const;
    const lower: ReferenceSlice = {
      models: [
        [127, -32, 16],
        [-127, 32, -64],
        [127, 32, -12],
        [-127, -127, 2]
      ],
      validity: Uint32Array.of(1, 0, 1, 1, 1, 1, 1, 1, 1)
    };
    const upper: ReferenceSlice = {
      models: [
        [-127, 10, 40],
        [127, -15, 40],
        [-127, -5, 0],
        [20, 127, -64]
      ],
      validity: Uint32Array.of(1, 1, 1, 1, 1, 0, 1, 1, 1)
    };
    const lowerPacked = packReferenceSlice(lower);
    const upperPacked = packReferenceSlice(upper);
    const {view} = fixture;
    const upperModels = view('uint32', upperPacked.models, VIEW_OFFSET);
    const wordOutput = (length: number) =>
      view('uint32', new Uint32Array(length).fill(9), VIEW_OFFSET);
    const values = view('float32', new Float32Array(35).fill(99), VIEW_OFFSET);
    const validity = wordOutput(35);
    const complete = wordOutput(1);
    const approximation = wordOutput(1);
    const time = view(
      'float32',
      getGPURasterNeuralTileCodecTimeParameterValues(10, 18, 12),
      VIEW_OFFSET
    );
    const codec = new GPURasterNeuralTileCodec({
      mode: 'decode',
      grid,
      model,
      tileSize: 2,
      resolution,
      denseControls: view('float32', initialized.denseControls).view,
      frequencies: view('float32', Float32Array.from(frequency)).view,
      encoded: {
        models: view('uint32', lowerPacked.models, VIEW_OFFSET).view,
        validity: view('uint32', lowerPacked.validity, VIEW_OFFSET).view
      },
      temporal: {
        upper: {
          models: upperModels.view,
          validity: view('uint32', upperPacked.validity, VIEW_OFFSET).view
        },
        temporalContext: {
          encoding: 'float32-relative',
          epoch: 0n,
          unit: 'second',
          axis: {kind: 'irregular'}
        },
        parameters: time.view
      },
      output: {
        values: values.view,
        validity: validity.view,
        status: {complete: complete.view, approximation: approximation.view}
      }
    });
    fixture.graph.add(codec);
    const lowerDecoded = decodeReferenceSlice(grid, resolution, 2, 1, lower, frequency);
    const upperDecoded = decodeReferenceSlice(grid, resolution, 2, 1, upper, frequency);
    const check = async (query: number, expected: readonly number[], certificate: number) => {
      time.buffer.write(Float32Array.of(10, 18, query), VIEW_OFFSET);
      await fixture.run();
      const actual = await readFloats(values.buffer, VIEW_OFFSET);
      expectNumbers(actual, expected, 0.0003);
      expect(await readIntegers(validity.buffer, VIEW_OFFSET)).toEqual(
        expected.map(value => Number(Number.isFinite(value)))
      );
      expect(await readIntegers(complete.buffer, VIEW_OFFSET)).toEqual([certificate]);
      expect(await readIntegers(approximation.buffer, VIEW_OFFSET)).toEqual([1]);
      return actual;
    };
    const first = await check(10, lowerDecoded, 1);
    const middle = await check(12, interpolateReference(lowerDecoded, upperDecoded, 0.25), 1);
    const last = await check(14, interpolateReference(lowerDecoded, upperDecoded, 0.5), 1);
    // Abrupt frame switches or nonlinear interpolation give a nonzero temporal second difference.
    const interpolationCurvature = middle.flatMap((value, index) =>
      Number.isFinite(first[index] + value + last[index])
        ? [Math.abs(last[index] - 2 * value + first[index])]
        : []
    );
    expect(interpolationCurvature.length).toBeGreaterThan(0);
    expect(Math.max(...interpolationCurvature)).toBeLessThan(0.0003);
    await check(18, upperDecoded, 1);
    await check(19, new Array(35).fill(NaN), 0);
    const corrupt = upperPacked.models.slice();
    corrupt[1] = (corrupt[1] & 0xffffff00) | 128;
    upperModels.buffer.write(corrupt, VIEW_OFFSET);
    await check(10, lowerDecoded, 1);
    time.buffer.write(Float32Array.of(10, 18, 18), VIEW_OFFSET);
    await fixture.run();
    expect(await readIntegers(complete.buffer, VIEW_OFFSET)).toEqual([0]);
    expect((await readFloats(values.buffer, VIEW_OFFSET))[0]).toBeNaN();
  } finally {
    fixture.destroy();
  }
}, 60_000);
