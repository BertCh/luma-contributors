// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterMosaic,
  type GPURasterMosaicProps,
  type GPURasterMosaicRule
} from '../../../src/raster-analysis/raster-mosaic/gpu-raster-mosaic';
import {
  getGPURasterMosaicParameterValues,
  GPU_RASTER_MOSAIC_FIT_STATUS,
  GPU_RASTER_MOSAIC_PARAMETER_LENGTH,
  type GPURasterMosaicSettings
} from '../../../src/raster-analysis/raster-mosaic/raster-mosaic-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  adjacentMedianFixture,
  cancellingFeatherFixture,
  computeMosaicOracle,
  anchoredFitFixture,
  encodedNoDataFixture,
  equalFeatherFixture,
  exactDateFixture,
  largeFitFixture,
  overflowFitFixture,
  overflowReplayFixture,
  createBalanceFixture,
  featherFixture,
  noisyFitFixture,
  selectionFixture,
  underflowFitFixture,
  type MosaicOracleBand,
  type MosaicOracleInput
} from './raster-mosaic-oracle';

const OUTPUT_TAIL = 12345;
// Fixed small scenes: shared f32 outputs and independently fitted binary64 coefficients.
const VALUE_TOLERANCE = 2e-5;
const FIT_TOLERANCE = 2e-5;

async function runMosaicFixture(
  input: MosaicOracleInput,
  followUps: readonly GPURasterMosaicSettings[] = []
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  const cellCount = input.width * input.height;
  const bandCount = input.sources[0].bands.length;
  const fitCount = input.sources.length * bandCount;
  const grid: GPURasterMetadata = {
    width: input.width,
    height: input.height,
    affine: [2, 0.5, 100, -0.25, -2, 300],
    pixelInterpretation: 'area'
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'mosaic-parameters',
    format: 'float32',
    length: GPU_RASTER_MOSAIC_PARAMETER_LENGTH,
    values: getGPURasterMosaicParameterValues(grid, input.sources.length, input.settings)
  });
  try {
    const sources = input.sources.map((source, sourceIndex) => {
      const name = `source-${sourceIndex}`;
      return {
        bands: source.bands.map((band, bandIndex) => makeBand(`${name}-band-${bandIndex}`, band)),
        mask: source.mask
          ? makeInput(`${name}-clear-mask`, Uint32Array.from(source.mask))
          : undefined,
        quality:
          input.rule === 'highest-quality' && source.quality
            ? makeBand(`${name}-quality`, source.quality)
            : undefined,
        edgeDistance: source.edgeDistance
          ? makeBand(`${name}-edge-distance`, source.edgeDistance)
          : undefined
      };
    });
    const rule: GPURasterMosaicRule =
      input.rule === 'closest-date'
        ? {
            kind: 'closest-date',
            dates: makeInput('acquisition-dates', Float32Array.from(input.dates ?? [])),
            temporalContext: {
              axis: {kind: 'irregular'},
              encoding: 'float32-relative',
              epoch: 0n,
              unit: 'second'
            }
          }
        : {kind: input.rule};
    const values = Array.from({length: bandCount}, (_, band) =>
      makeOutput(`output-values-${band}`, 'float32', cellCount + 1)
    );
    const validity = makeOutput('output-validity', 'uint32', cellCount + 1);
    const sourceIndex = makeOutput('output-source-index', 'uint32', cellCount + 1);
    const fit = !input.balance
      ? undefined
      : {
          coefficients: makeOutput('fit-coefficients', 'float32', fitCount * 2),
          status: makeOutput('fit-status', 'uint32', fitCount),
          residual: makeOutput('fit-residual', 'float32', fitCount),
          overlapCounts: makeOutput('fit-overlap-counts', 'uint32', fitCount)
        };
    for (const {buffer} of values) buffer.write(new Float32Array(cellCount + 1).fill(OUTPUT_TAIL));
    for (const {buffer} of [validity, sourceIndex])
      buffer.write(new Uint32Array(cellCount + 1).fill(OUTPUT_TAIL));
    const props: GPURasterMosaicProps = {
      grid,
      sources,
      rule,
      parameters: parameters.importToGraph(graph),
      balance: input.balance,
      output: {
        values: values.map(destination => destination.view),
        validity: validity.view,
        sourceIndex: sourceIndex.view,
        balance: fit && {
          coefficients: fit.coefficients.view,
          overlapCounts: fit.overlapCounts.view,
          residual: fit.residual.view,
          status: fit.status.view
        }
      }
    };
    graph.add(new GPURasterMosaic(props));
    const compiled = graph.compile();
    const results = [];
    try {
      for (const update of [{}, ...followUps]) {
        const settings = {...input.settings, ...update};
        parameters.write(getGPURasterMosaicParameterValues(grid, input.sources.length, settings));
        submitGraph(device, compiled, undefined);
        const [actualValues, actualValidity, actualSourceIndex] = await Promise.all([
          Promise.all(values.map(destination => readFloat32(destination.buffer))),
          readUint32(validity.buffer),
          readUint32(sourceIndex.buffer)
        ]);
        const expected = computeMosaicOracle({...input, settings});
        expect(actualValidity).toEqual([...expected.validity, OUTPUT_TAIL]);
        expect(actualSourceIndex).toEqual([...expected.sourceIndex, OUTPUT_TAIL]);
        for (const [band, actualBand] of actualValues.entries()) {
          expectNumbers(actualBand, [...expected.values[band], OUTPUT_TAIL], VALUE_TOLERANCE);
        }
        const actualFits = fit && {
          coefficients: await readFloat32(fit.coefficients.buffer),
          overlapCounts: await readUint32(fit.overlapCounts.buffer),
          status: await readUint32(fit.status.buffer),
          residual: await readFloat32(fit.residual.buffer)
        };
        if (expected.fits) {
          expect(actualFits?.overlapCounts).toEqual(expected.fits.map(record => record.count));
          expect(actualFits?.status).toEqual(expected.fits.map(record => record.status));
          expectNumbers(
            actualFits!.coefficients,
            expected.fits.flatMap(record => [record.gain, record.offset]),
            FIT_TOLERANCE
          );
          expectNumbers(
            actualFits!.residual,
            expected.fits.map(record => record.residual),
            FIT_TOLERANCE
          );
        }
        results.push({
          values: actualValues,
          validity: actualValidity,
          sourceIndex: actualSourceIndex,
          fits: actualFits
        });
      }
    } finally {
      compiled.destroy();
    }
    return results;
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
  }

  function makeInput(name: string, data: Float32Array): GraphDataView<'float32'>;
  function makeInput(name: string, data: Uint32Array): GraphDataView<'uint32'>;
  function makeInput(name: string, data: Int32Array): GraphDataView<'sint32'>;
  function makeInput(name: string, data: Float32Array | Uint32Array | Int32Array) {
    const buffer = createInputBuffer(graph.device, data);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      name,
      buffer,
      data instanceof Float32Array ? 'float32' : data instanceof Uint32Array ? 'uint32' : 'sint32',
      data.length
    );
  }

  function makeBand(name: string, band: MosaicOracleBand): GPURasterBand {
    const metadata = {
      id: name,
      validity: band.validity
        ? makeInput(`${name}-validity`, Uint32Array.from(band.validity))
        : undefined,
      scale: band.scale,
      offset: band.offset,
      noDataValue: band.noDataValue
    };
    if (band.format === 'uint32') {
      return {
        ...metadata,
        format: 'uint32',
        storage: {kind: 'buffer', values: makeInput(name, Uint32Array.from(band.values))}
      };
    }
    if (band.format === 'sint32') {
      return {
        ...metadata,
        format: 'sint32',
        storage: {kind: 'buffer', values: makeInput(name, Int32Array.from(band.values))}
      };
    }
    if (band.texture) {
      const descriptor = {
        id: name,
        format: 'r32float' as const,
        width: grid.width,
        height: grid.height,
        usage: Texture.SAMPLE | Texture.COPY_DST
      };
      const texture = graph.device.createTexture(descriptor);
      textures.push(texture);
      texture.writeData(Float32Array.from(band.values));
      return {
        ...metadata,
        format: 'float32',
        storage: {
          kind: 'texture',
          view: graph.createTextureView(graph.importTexture(descriptor, texture))
        }
      };
    }
    return {
      ...metadata,
      format: 'float32',
      storage: {kind: 'buffer', values: makeInput(name, Float32Array.from(band.values))}
    };
  }

  function makeOutput<Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(graph.device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
}

function expectNumbers(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: number
): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `word ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `word ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `word ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

it.each([
  'first-valid',
  'highest-quality',
  'closest-date',
  'median'
] as const)('%s mosaic matches masked multiband CPU composites and deterministic provenance', async rule => {
  const [first, changed] = await runMosaicFixture(
    {...selectionFixture, rule},
    rule === 'closest-date' ? [{targetDate: 19}] : []
  );
  if (rule === 'highest-quality') expect(first.sourceIndex.slice(0, 4)).toEqual([0, 2, 2, 1]);
  if (rule === 'closest-date') expect(changed.sourceIndex.slice(0, 4)).toEqual([2, 2, 2, 2]);
});

it('publishes the ties-to-even float32 median of adjacent float32 values', async () => {
  const [result] = await runMosaicFixture(adjacentMedianFixture);
  expect(result.values[0]).toEqual([16777216, OUTPUT_TAIL]);
});

it('feathers all eligible distances and respects cloud holes and seam indices', async () => {
  const [feathered, crisp] = await runMosaicFixture(featherFixture, [{featherWidth: 0}]);
  expectNumbers(feathered.values[0].slice(16, 19), [30, 25, 270 / 7], VALUE_TOLERANCE);
  expect(crisp.values[0].slice(16, 19)).toEqual([10, 10, 30]);
  expect(feathered.sourceIndex).toEqual(crisp.sourceIndex);
});

it('balances three scenes over multiple tiles, then publishes identity when the overlap threshold changes', async () => {
  const [balanced, refused, retried] = await runMosaicFixture(createBalanceFixture(), [
    {minimumOverlapCount: 120},
    {}
  ]);
  expectNumbers(
    balanced.fits!.coefficients,
    [2, 6, 4, -8, 1, 0, 1, 0, 0.5, -5, -2, 3],
    FIT_TOLERANCE
  );
  expect(refused.fits?.status).toEqual([1, 1, 0, 0, 1, 1]);
  expect(retried.fits).toEqual(balanced.fits);
});

it('publishes the fitted RMS and diagnoses a singular source band', async () => {
  const [result] = await runMosaicFixture(noisyFitFixture);
  expect(result.fits?.residual[0]).toBeCloseTo(Math.sqrt(0.7), 5);
  expect(result.fits?.status[2]).toBe(GPU_RASTER_MOSAIC_FIT_STATUS.singular);
});

it('applies native band calibration, raw nodata and quality validity before choosing a source', async () => {
  await runMosaicFixture({
    width: 3,
    height: 1,
    rule: 'highest-quality',
    sources: [
      {
        bands: [{values: [1, 99, 3], scale: 2, offset: 10, noDataValue: 99}],
        quality: {values: [3, 3, 3], validity: [1, 1, 0]}
      },
      {bands: [{values: [10, 20, 30]}], quality: {values: [1, 1, 1]}}
    ]
  });
});

it('normalizes equal feather weights where the crisp quality winner switches', async () => {
  const [result, crisp] = await runMosaicFixture(equalFeatherFixture, [{featherWidth: 0}]);
  expect(result.values[0]).toEqual([20, 20, OUTPUT_TAIL]);
  expect(result.sourceIndex).toEqual([0, 1, OUTPUT_TAIL]);
  expect(crisp.values[0]).toEqual([10, 30, OUTPUT_TAIL]);
});

it('retains the small residual of equal feather weights in both source orders', async () => {
  const [first, middle, last] = cancellingFeatherFixture.sources;
  for (const sources of [
    [first, middle, last],
    [first, last, middle]
  ]) {
    const [result] = await runMosaicFixture({...cancellingFeatherFixture, sources});
    expectNumbers(result.values[0], [1 / 3, OUTPUT_TAIL], 1e-7);
  }
});

it('preserves a true date tie and resolves distances that round to the same float32', async () => {
  const [tie, closer] = await runMosaicFixture(exactDateFixture, [{targetDate: 33554432}]);
  expect(tie.sourceIndex[0]).toBe(0);
  expect(closer.sourceIndex[0]).toBe(1);
});

it.each([
  {dates: [-1, 2 ** 26], targetDate: 2 ** 25},
  {dates: [-(2 ** 127), 2 ** 127], targetDate: 1},
  {dates: [2 ** 127, -(2 ** 127)], targetDate: -(2 ** -149)}
])('compares exact dates on opposite sides of $targetDate', async ({dates, targetDate}) => {
  const [result] = await runMosaicFixture({...exactDateFixture, dates, settings: {targetDate}});
  expect(result.sourceIndex[0]).toBe(1);
});

it('recovers an exact anchored offset and corrected values beside a large predictor baseline', async () => {
  const [result] = await runMosaicFixture(anchoredFitFixture);
  expect(result.fits?.coefficients).toEqual([1, -16777216, 1, 0]);
  expect(result.fits?.residual).toEqual([0, 0]);
  expect(result.fits?.status).toEqual([0, 0]);
  expect(result.values[0]).toEqual([0, 2, OUTPUT_TAIL]);
});

it('fits the large identity line without squaring unscaled values', async () => {
  const [result] = await runMosaicFixture(largeFitFixture);
  expect(result.fits?.coefficients).toEqual([1, 0, 1, 0]);
  expect(result.fits?.residual).toEqual([0, 0]);
  expect(result.fits?.status).toEqual([0, 0]);
  expect(result.values[0]).toEqual([-(2 ** 70), 2 ** 70, OUTPUT_TAIL]);
});

it('excludes an out-of-overlap overflow after replay and refuses unrepresentable fit coefficients', async () => {
  const [fallback, corrected] = await runMosaicFixture(overflowReplayFixture, [
    {minimumOverlapCount: 2}
  ]);
  expect(fallback.values[0]).toEqual([1, 2, 2 ** 127, OUTPUT_TAIL]);
  expect(corrected.values[0]).toEqual([2, 4, NaN, OUTPUT_TAIL]);
  expect(corrected.validity).toEqual([1, 1, 0, OUTPUT_TAIL]);
  expect(corrected.fits?.status).toEqual([0, 0]);
  expect(corrected.fits?.residual).toEqual([0, 0]);
  // The scaled correction must also retain a finite result when its intermediate product would overflow.
  const largest = 2 ** 127;
  const [cancelled] = await runMosaicFixture({
    ...anchoredFitFixture,
    sources: [{bands: [{values: [largest / 2, largest]}]}, {bands: [{values: [0, largest]}]}]
  });
  expect(cancelled.fits?.coefficients).toEqual([2, -largest, 1, 0]);
  expect(cancelled.values[0]).toEqual([0, largest, OUTPUT_TAIL]);
  const [refused] = await runMosaicFixture(overflowFitFixture);
  expect(refused.fits?.coefficients).toEqual([1, 0, 1, 0]);
  expect(refused.fits?.status).toEqual([GPU_RASTER_MOSAIC_FIT_STATUS.numericalFailure, 0]);
});

it('refuses a nonzero gain that underflows to zero and leaves the source unbalanced', async () => {
  const [result] = await runMosaicFixture(underflowFitFixture);
  expect(result.fits?.status).toEqual([GPU_RASTER_MOSAIC_FIT_STATUS.numericalFailure, 0]);
  expect(result.fits?.coefficients).toEqual([1, 0, 1, 0]);
  expect(result.fits?.overlapCounts).toEqual([2, 2]);
  expect(result.fits?.residual).toEqual([NaN, 0]);
  expect(result.values[0]).toEqual([0, 2 ** 120, OUTPUT_TAIL]);

  const [constant] = await runMosaicFixture({
    ...anchoredFitFixture,
    sources: [{bands: [{values: [0, 1]}]}, {bands: [{values: [3, 3]}]}]
  });
  expect(constant.fits?.status).toEqual([0, 0]);
  expect(constant.fits?.coefficients).toEqual([0, 3, 1, 0]);
});

it('replays reference and footprint changes on the compiled graph', async () => {
  const [initial, swapped, restored] = await runMosaicFixture(createBalanceFixture(), [
    {referenceSourceIndex: 0},
    {referenceSourceIndex: 1}
  ]);
  expectNumbers(
    swapped.fits!.coefficients,
    [1, 0, 1, 0, 0.5, -3, 0.25, 2, 0.25, -5.5, -0.5, 2.75],
    FIT_TOLERANCE
  );
  expect(swapped.fits?.overlapCounts).toEqual([122, 122, 98, 98, 81, 81]);
  expect(restored.fits).toEqual(initial.fits);

  const [full, cropped] = await runMosaicFixture(
    {...equalFeatherFixture, rule: 'first-valid', settings: {}},
    [{pixelBounds: [[1, 0, 2, 1]]}]
  );
  expect(full.values[0]).toEqual([10, 10, OUTPUT_TAIL]);
  expect(cropped.values[0]).toEqual([30, 10, OUTPUT_TAIL]);
  expect(cropped.sourceIndex).toEqual([1, 0, OUTPUT_TAIL]);
});

it('uses float32 nodata equality and falls back through integer and texture sources', async () => {
  const [result] = await runMosaicFixture(encodedNoDataFixture);
  expect(result.values[0]).toEqual([13, 1, 18, OUTPUT_TAIL]);
  expect(result.sourceIndex).toEqual([1, 0, 2, OUTPUT_TAIL]);
});
