// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterBandCalibration} from '../../../src/raster-analysis/band-calibration/index';
import {GPURasterMosaic} from '../../../src/raster-analysis/raster-mosaic/gpu-raster-mosaic';
import {getGPURasterMosaicParameterValues} from '../../../src/raster-analysis/raster-mosaic/raster-mosaic-parameters';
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
  BAND_CALIBRATION_CASES,
  BAND_CALIBRATION_GRID,
  computeReflectanceOracle,
  type BandCalibrationCase
} from './band-calibration-oracle';

const GRID = BAND_CALIBRATION_GRID;
const CELL_COUNT = GRID.width * GRID.height;
const PADDING = 54321;
const EPSILON = 1e-6;

function makeFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  return {
    graph,
    input<Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array,
      byteOffset = 0
    ) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      const imported = importGraphBuffer(graph, name, buffer, format);
      return {
        buffer,
        view: graph.createDataView(imported.buffer, {
          format,
          byteOffset,
          length: values.length - byteOffset / 4
        })
      };
    },
    texture<Format extends 'r32float' | 'r32uint'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array
    ) {
      const usage = Texture.SAMPLE | Texture.COPY_DST;
      const texture = device.createTexture({
        width: GRID.width,
        height: GRID.height,
        format,
        usage
      });
      textures.push(texture);
      texture.writeData(values);
      return graph.createTextureView(
        graph.importTexture(
          {id: name, width: GRID.width, height: GRID.height, format, usage},
          texture
        )
      );
    },
    output<Format extends 'float32' | 'uint32'>(name: string, format: Format, count = CELL_COUNT) {
      const buffer = createOutputBuffer(device, count + 2);
      buffers.push(buffer);
      buffer.write(
        format === 'float32'
          ? new Float32Array(count + 2).fill(PADDING)
          : new Uint32Array(count + 2).fill(PADDING)
      );
      const imported = importGraphBuffer(graph, name, buffer, format);
      const view = graph.createDataView(imported.buffer, {format, byteOffset: 4, length: count});
      return {buffer, view};
    },
    destroy() {
      for (const texture of textures) texture.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function addCalibration(
  fixture: ReturnType<typeof makeFixture>,
  name: string,
  example: BandCalibrationCase,
  useTexture = false
) {
  const {samples, sourceValidity, noDataValue, scale, offset, encoding} = example;
  const mask = fixture.input(
    `${name}-mask`,
    'uint32',
    Uint32Array.from([PADDING, ...sourceValidity]),
    4
  );
  const bandMetadata = {id: 'reflectance', validity: mask.view, noDataValue, scale, offset};
  let input: GPURasterBand;
  if (example.format === 'float32') {
    input = useTexture
      ? {
          ...bandMetadata,
          format: 'float32',
          storage: {
            kind: 'texture',
            view: fixture.texture(`${name}-raw`, 'r32float', Float32Array.from(samples))
          }
        }
      : {
          ...bandMetadata,
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: fixture.input(
              `${name}-raw`,
              'float32',
              Float32Array.from([PADDING, ...samples]),
              4
            ).view
          }
        };
  } else {
    const integerBand: GPURasterBand<'uint32'> = useTexture
      ? {
          ...bandMetadata,
          format: 'uint32',
          storage: {
            kind: 'texture',
            view: fixture.texture(`${name}-raw`, 'r32uint', Uint32Array.from(samples))
          }
        }
      : {
          ...bandMetadata,
          format: 'uint32',
          storage: {
            kind: 'buffer',
            values: fixture.input(
              `${name}-raw`,
              'uint32',
              Uint32Array.from([PADDING, ...samples]),
              4
            ).view
          }
        };
    input = integerBand;
  }
  const values = fixture.output(`${name}-values`, 'float32');
  const validity = fixture.output(`${name}-validity`, 'uint32');
  const invalidCount = fixture.output(`${name}-invalid-count`, 'uint32', 1);
  const producer = new GPURasterBandCalibration({
    id: name,
    grid: GRID,
    input,
    encoding,
    output: {
      values: values.view,
      validity: validity.view,
      status: {invalidCount: invalidCount.view}
    }
  });
  fixture.graph.add(producer);
  return {producer, mask, values, validity, invalidCount};
}

async function expectValues(buffer: Buffer, expected: readonly (number | null)[]) {
  const values = await readFloat32(buffer);
  expect(values[0]).toBe(PADDING);
  expect(values[expected.length + 1]).toBe(PADDING);
  for (const [index, value] of expected.entries()) {
    if (value === null) expect(values[index + 1]).toBeNaN();
    else expect(Math.abs(values[index + 1] - value)).toBeLessThanOrEqual(EPSILON);
  }
}

async function expectCalibration(
  result: ReturnType<typeof addCalibration>,
  expected: ReturnType<typeof computeReflectanceOracle>
) {
  await expectValues(result.values.buffer, expected.values);
  expect(await readUint32(result.validity.buffer)).toEqual([
    PADDING,
    ...expected.validity,
    PADDING
  ]);
  const invalidCount = expected.validity.filter(flag => flag === 0).length;
  expect(await readUint32(result.invalidCount.buffer)).toEqual([PADDING, invalidCount, PADDING]);
}

it('feeds mixed Sentinel baselines to NBR and mosaic across mask replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const [oldBaseline, newBaseline, asset, harmonized] = BAND_CALIBRATION_CASES;
    const old = addCalibration(fixture, 'old-baseline', oldBaseline);
    const recent = addCalibration(fixture, 'new-baseline', newBaseline);
    const explicit = addCalibration(fixture, 'asset', asset, true);
    const ready = addCalibration(fixture, 'harmonized', harmonized);

    const index = fixture.output('nbr-result', 'float32');
    const indexValidity = fixture.output('nbr-validity', 'uint32');
    graph.add(
      new GPURasterNBR({
        width: GRID.width,
        height: GRID.height,
        nearInfrared: recent.producer.outputBand,
        shortwaveInfrared2: old.producer.outputBand,
        epsilon: EPSILON,
        output: index.view,
        outputValidity: indexValidity.view
      })
    );

    const mosaicValues = fixture.output('mosaic-result', 'float32');
    const mosaicValidity = fixture.output('mosaic-validity', 'uint32');
    const mosaicSource = fixture.output('mosaic-source', 'uint32');
    const mosaicParameters = fixture.input(
      'mosaic-parameters',
      'float32',
      getGPURasterMosaicParameterValues(GRID, 2)
    );
    graph.add(
      new GPURasterMosaic({
        grid: GRID,
        sources: [{bands: [recent.producer.outputBand]}, {bands: [old.producer.outputBand]}],
        rule: {kind: 'first-valid'},
        parameters: mosaicParameters.view,
        output: {
          values: [mosaicValues.view],
          validity: mosaicValidity.view,
          sourceIndex: mosaicSource.view
        }
      })
    );

    compiled = graph.compile();
    const oldReference = computeReflectanceOracle(oldBaseline);
    const recentReference = computeReflectanceOracle(newBaseline);
    submitGraph(device, compiled);
    await expectCalibration(old, oldReference);
    await expectCalibration(recent, recentReference);
    expect((await readFloat32(recent.values.buffer))[3]).toBe(0);
    await expectCalibration(explicit, computeReflectanceOracle(asset));
    await expectCalibration(ready, computeReflectanceOracle(harmonized));
    await expectConsumers(recentReference);

    const replayValidity = newBaseline.sourceValidity.map(() => 1);
    recent.mask.buffer.write(Uint32Array.from([PADDING, ...replayValidity]));
    submitGraph(device, compiled);
    const replayReference = computeReflectanceOracle({
      ...newBaseline,
      sourceValidity: replayValidity
    });
    await expectCalibration(recent, replayReference);
    await expectConsumers(replayReference);

    async function expectConsumers(recentResult: ReturnType<typeof computeReflectanceOracle>) {
      const expectedIndex = recentResult.values.map((recentValue, index) => {
        const oldValue = oldReference.values[index];
        if (recentValue === null || oldValue === null) return null;
        const sum = recentValue + oldValue;
        return Math.abs(sum) <= EPSILON ? null : (recentValue - oldValue) / sum;
      });
      await expectValues(index.buffer, expectedIndex);
      expect(await readUint32(indexValidity.buffer)).toEqual([
        PADDING,
        ...expectedIndex.map(value => Number(value !== null)),
        PADDING
      ]);
      const expectedMosaic = recentResult.values.map(
        (value, index) => value ?? oldReference.values[index]
      );
      await expectValues(mosaicValues.buffer, expectedMosaic);
      expect(await readUint32(mosaicValidity.buffer)).toEqual([
        PADDING,
        ...expectedMosaic.map(value => Number(value !== null)),
        PADDING
      ]);
      expect(await readUint32(mosaicSource.buffer)).toEqual([
        PADDING,
        ...recentResult.validity.map((flag, index) => {
          if (flag) return 0;
          return oldReference.validity[index] ? 1 : 0xffffffff;
        }),
        PADDING
      ]);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('calibrates later-baseline DN textures with exact zero reflectance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    const laterBaseline: BandCalibrationCase = {
      ...BAND_CALIBRATION_CASES[1],
      encoding: {kind: 'sentinel-2-l2a-dn', processingBaseline: '05.11'}
    };
    const recent = addCalibration(fixture, 'recent-texture', laterBaseline, true);
    compiled = fixture.graph.compile();
    submitGraph(device, compiled);
    await expectCalibration(recent, computeReflectanceOracle(laterBaseline));
    expect((await readFloat32(recent.values.buffer))[3]).toBe(0);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  'buffer',
  'texture'
] as const)('preserves native cancellation and rejects exact float nodata and nonfinite %s samples', async storage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    const [cancellation, decimalNoData, nonfinite] = BAND_CALIBRATION_CASES.slice(4, 7);
    const useTexture = storage === 'texture';
    const results = [cancellation, decimalNoData, nonfinite].map((example, index) =>
      addCalibration(fixture, `${storage}-native-${index}`, example, useTexture)
    );
    compiled = fixture.graph.compile();
    submitGraph(device, compiled);
    for (const [index, example] of [cancellation, decimalNoData, nonfinite].entries()) {
      await expectCalibration(results[index], computeReflectanceOracle(example));
    }
    expect((await readFloat32(results[0].values.buffer))[1]).toBe(1);
    expect((await readFloat32(results[1].values.buffer))[2]).toBe(0.10000000894069672);
    expect((await readUint32(results[2].values.buffer)).slice(1, 4)).toEqual([
      0x7fc00000, 0x7fc00000, 0x7fc00000
    ]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  'buffer',
  'texture'
] as const)('preserves the Sentinel affine zero and NBR validity across uint32 and float32 %s inputs', async storage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device);
  const {graph} = fixture;
  const useTexture = storage === 'texture';
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const sample: BandCalibrationCase = {
    name: 'Sentinel asset DN at and around the affine zero',
    format: 'uint32',
    encoding: {kind: 'asset-scale-offset'},
    scale: 0.0001,
    offset: -0.1,
    noDataValue: 0,
    samples: [1000, 999, 1001, 1500, 500, 0, 2000, 2500, 3000, 1000],
    sourceValidity: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    expected: [0, -0.0001, 0.0001, 0.05, -0.05, null, 0.1, 0.15, 0.2, 0]
  };
  try {
    const comparisons = (['uint32', 'float32'] as const).map(format => {
      const nearSample = {...sample, format};
      const shortwaveSample = {
        ...nearSample,
        samples: [1000, 999, 1001, 2000, 500, 0, 2000, 2500, 3000, 1000],
        expected: [0, -0.0001, 0.0001, 0.1, -0.05, null, 0.1, 0.15, 0.2, 0]
      };
      const near = addCalibration(fixture, `${format}-near`, nearSample, useTexture);
      const shortwave = addCalibration(fixture, `${format}-shortwave`, shortwaveSample, useTexture);
      const index = fixture.output(`${format}-nbr-values`, 'float32');
      const validity = fixture.output(`${format}-nbr-validity`, 'uint32');
      graph.add(
        new GPURasterNBR({
          id: `${format}-nbr`,
          width: GRID.width,
          height: GRID.height,
          nearInfrared: near.producer.outputBand,
          shortwaveInfrared2: shortwave.producer.outputBand,
          output: index.view,
          outputValidity: validity.view
        })
      );
      return {near, shortwave, nearSample, shortwaveSample, index, validity};
    });
    compiled = graph.compile();
    submitGraph(device, compiled);
    for (const {near, shortwave, nearSample, shortwaveSample, index, validity} of comparisons) {
      await expectCalibration(near, computeReflectanceOracle(nearSample));
      await expectCalibration(shortwave, computeReflectanceOracle(shortwaveSample));
      // DN 1000 is valid zero reflectance and the zero denominator invalidates NBR.
      expect((await readFloat32(near.values.buffer))[1]).toBe(0);
      expect((await readFloat32(shortwave.values.buffer))[1]).toBe(0);
      await expectValues(index.buffer, [null, 0, 0, -1 / 3, 0, null, 0, 0, 0, null]);
      expect(await readUint32(validity.buffer)).toEqual([
        PADDING,
        0,
        1,
        1,
        1,
        1,
        0,
        1,
        1,
        1,
        0,
        PADDING
      ]);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
