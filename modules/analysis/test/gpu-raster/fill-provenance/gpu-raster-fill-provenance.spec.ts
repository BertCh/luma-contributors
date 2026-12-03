// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterFillProvenanceAffineParameterValues,
  getGPURasterFillProvenanceVariogramParameterValues,
  GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH,
  GPURasterFillProvenance
} from '../../../src/raster-analysis/fill-provenance/index';
import {GPURasterFillNoData} from '../../../src/raster-analysis/gpu-raster-fill-nodata';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  adjacentDonors,
  AFFINE_CANCELLATION,
  ANISOTROPIC_NEAREST,
  computeFillProvenanceReference,
  DECIMAL_NODATA,
  DIAGONAL_HOLE,
  GRADIENT,
  LARGE_ORTHOGONAL_AXES,
  makeGrid,
  makeMaximumRadiusFixture,
  MASKED_STRIP,
  NEAREST_TIE,
  OVERFLOWING_FILL,
  QUADRANT_TIE,
  RIGHT_EDGE,
  SHEARED_GRID,
  SMALL_GAUSSIAN_SEMIVARIANCE,
  type FillFixture
} from './fill-provenance-oracle';

const TAIL_SENTINEL = 0x12345678;

type FillReadback = {
  values: Float32Array;
  distances: Float32Array;
  standardDeviations: Float32Array;
  semivariances?: Float32Array;
  validity: number[];
  provenance: number[];
  sampleCounts: number[];
};

type FillRun = {
  source?: Buffer;
  parameters?: Buffer;
  affineParameters?: GPUParameterBuffer<'float32'>;
  check(frame: FillFixture, invalidModel?: boolean): Promise<FillReadback>;
};

async function withFixture(
  fixture: FillFixture,
  exercise: (run: FillRun) => Promise<void>,
  {textureBacked = false, replayAffine = false} = {}
) {
  const candidateDevice = await getWebGPUTestDevice('core');
  requireTestDevice(candidateDevice);
  const device = candidateDevice;
  const graph = new GPUCommandGraph(device);
  const {grid, values, validity, noDataValue, scale, offset, maximumDistance, method, variogram} =
    fixture;
  const count = grid.width * grid.height;
  const buffers: Buffer[] = [];
  let texture: Texture | undefined;
  let affineParameters: GPUParameterBuffer<'float32'> | undefined;

  function importInput<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, data.length)};
  }
  function output<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length = count + 1
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length).fill(TAIL_SENTINEL));
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  }

  function createInputBand(): {band: GPURasterBand<'float32'>; buffer?: Buffer} {
    const metadata = {
      id: 'source',
      format: 'float32' as const,
      scale,
      offset,
      noDataValue,
      validity: validity && importInput('source-validity', 'uint32', validity).view
    };
    if (!textureBacked) {
      const source = importInput('source', 'float32', values);
      return {
        band: {...metadata, storage: {kind: 'buffer', values: source.view}},
        buffer: source.buffer
      };
    }
    texture = device.createTexture({
      id: 'source-texture',
      format: 'r32float',
      width: grid.width,
      height: grid.height,
      usage: Texture.SAMPLE | Texture.COPY_DST
    });
    texture.writeData(values);
    const handle = graph.importTexture(
      {
        id: 'source-texture',
        format: 'r32float',
        width: grid.width,
        height: grid.height,
        usage: texture.props.usage
      },
      texture
    );
    return {band: {...metadata, storage: {kind: 'texture', view: graph.createTextureView(handle)}}};
  }

  try {
    const source = createInputBand();
    const input = source.band;
    const surface = output('filled-values', 'float32');
    const surfaceValidity = output('filled-validity', 'uint32');
    const filled = output('filled-flag', 'uint32');
    const invalidCount = output('invalid-count', 'uint32', 1);
    const provenance = output('provenance', 'uint32');
    const nearestObservedDistance = output('nearest-observed-distance', 'float32');
    const sampleCount = output('sample-count', 'uint32');
    const standardDeviation = output('standard-deviation', 'float32');
    const semivariance = variogram && output('semivariance', 'float32');
    const parameters =
      variogram &&
      importInput(
        'variogram',
        'float32',
        getGPURasterFillProvenanceVariogramParameterValues(variogram)
      );
    const baselineSurface = output('baseline-values', 'float32');
    const baselineValidity = output('baseline-validity', 'uint32');
    const baselineFilled = output('baseline-filled', 'uint32');
    if (replayAffine) {
      affineParameters = new GPUParameterBuffer(device, {
        id: 'affine-parameters',
        format: 'float32',
        length: GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH
      });
      affineParameters.write(
        getGPURasterFillProvenanceAffineParameterValues(grid, maximumDistance)
      );
    }

    graph.add(
      new GPURasterFillProvenance({
        grid,
        input,
        maximumDistance,
        method,
        affineParameters: affineParameters?.importToGraph(graph),
        variogramParameters: parameters?.view,
        output: {
          values: surface.view,
          validity: surfaceValidity.view,
          filled: filled.view,
          status: {invalidCount: invalidCount.view},
          provenance: provenance.view,
          nearestObservedDistance: nearestObservedDistance.view,
          sampleCount: sampleCount.view,
          standardDeviation: standardDeviation.view,
          semivariance: semivariance?.view
        }
      })
    );
    graph.add(
      new GPURasterFillNoData({
        id: 'standalone-fill',
        grid,
        input,
        maximumDistance,
        method,
        output: {
          values: baselineSurface.view,
          validity: baselineValidity.view,
          filled: baselineFilled.view,
          status: {}
        }
      })
    );

    const compiled = graph.compile();
    try {
      await exercise({
        source: source.buffer,
        parameters: parameters?.buffer,
        affineParameters,
        async check(frame: FillFixture, invalidModel = false) {
          submitGraph(device, compiled, undefined);
          const columns = await Promise.all(
            [
              surface,
              surfaceValidity,
              filled,
              provenance,
              nearestObservedDistance,
              sampleCount,
              standardDeviation,
              baselineSurface,
              baselineValidity,
              baselineFilled
            ].map(({buffer}) => readUint32(buffer))
          );
          const [
            valueWords,
            validityWords,
            filledWords,
            provenanceWords,
            distanceWords,
            countWords,
            deviationWords,
            baselineValueWords,
            baselineValidityWords,
            baselineFilledWords
          ] = columns;
          // Compare raw float bits, including untouched tails and the canonical invalid-cell NaN.
          expect(valueWords).toEqual(baselineValueWords);
          expect(validityWords).toEqual(baselineValidityWords);
          expect(filledWords).toEqual(baselineFilledWords);
          for (const column of columns) expect(column[count]).toBe(TAIL_SENTINEL);

          const reference = computeFillProvenanceReference(frame);
          expect(validityWords.slice(0, count)).toEqual(reference.map(cell => cell.validity));
          expect(filledWords.slice(0, count)).toEqual(reference.map(cell => cell.filled));
          expect(provenanceWords.slice(0, count)).toEqual(reference.map(cell => cell.provenance));
          expect(countWords.slice(0, count)).toEqual(reference.map(cell => cell.sampleCount));
          expect(await readUint32(invalidCount.buffer)).toEqual([
            reference.filter(cell => !cell.validity).length
          ]);
          const values = compareFloats(
            valueWords,
            reference.map(cell => cell.value)
          );
          const distances = compareFloats(
            distanceWords,
            reference.map(cell => cell.distance)
          );
          const standardDeviations = compareFloats(
            deviationWords,
            reference.map(cell => cell.standardDeviation)
          );
          let semivariances: Float32Array | undefined;
          if (semivariance) {
            const words = await readUint32(semivariance.buffer);
            expect(words[count]).toBe(TAIL_SENTINEL);
            semivariances = compareFloats(
              words,
              reference.map(cell => (invalidModel && cell.filled ? NaN : cell.semivariance))
            );
          }
          return {
            values,
            distances,
            standardDeviations,
            semivariances,
            validity: validityWords,
            provenance: provenanceWords,
            sampleCounts: countWords
          };
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
    texture?.destroy();
    affineParameters?.destroy();
  }
}

function compareFloats(words: number[], expected: number[]) {
  const actual = new Float32Array(Uint32Array.from(words).buffer);
  for (let index = 0; index < expected.length; index++) {
    const reference = expected[index];
    if (Number.isNaN(reference)) {
      if (!Number.isNaN(actual[index])) expect(actual[index], `cell ${index}`).toBeNaN();
      continue;
    }
    // Permit float32 accumulation and affine rounding. Absolute tolerance protects near zero.
    const tolerance = Math.max(2e-6, Math.abs(reference) * 2e-6);
    const error = Math.abs(actual[index] - reference);
    if (!Number.isFinite(error) || error > tolerance) {
      expect(error, `cell ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
  return actual;
}

it.each([
  ['one observed cell', {grid: makeGrid(1, 1), values: Float32Array.of(7), maximumDistance: 1}],
  ['default IDW gradient', GRADIENT],
  ['nearest row-major tie', NEAREST_TIE],
  ['diagonal affine distance', DIAGONAL_HOLE],
  ['masked, nonfinite, sentinel and unreachable holes', MASKED_STRIP],
  ['overflow of the delegated float32 numerator', OVERFLOWING_FILL],
  [
    'unequal inverse-distance weights',
    {
      grid: makeGrid(5, 1),
      values: Float32Array.of(9, NaN, NaN, 0, NaN),
      maximumDistance: 2
    }
  ],
  [
    'float32-scale values with finite spread',
    {
      grid: makeGrid(3, 1),
      values: Float32Array.of(1e30, NaN, -1e30),
      maximumDistance: 1
    }
  ]
] satisfies [
  string,
  FillFixture
][])('matches the independent reference and raw fill bits for %s', async (_name, fixture) => {
  await withFixture(fixture, async run => {
    await run.check(fixture);
  });
});

it.each([false, true])('retains a spread of 0.5 for adjacent donors, reverse=%s', async reverse => {
  const fixture = adjacentDonors(reverse);
  await withFixture(fixture, async run => {
    expect((await run.check(fixture)).standardDeviations[1]).toBe(0.5);
  });
});

it('preserves IDW population spread across the full pixel search disk', async () => {
  const {fixture, hole, standardDeviation} = makeMaximumRadiusFixture();
  await withFixture(fixture, async run => {
    const result = await run.check(fixture);
    expect(result.standardDeviations[hole]).toBeCloseTo(standardDeviation, 6);
  });
});

it('selects the correct quadrant winner in the diagnostics pass', async () => {
  await withFixture(QUADRANT_TIE, async run => {
    expect((await run.check(QUADRANT_TIE)).standardDeviations[4]).toBeCloseTo(20, 5);
  });
});

it('reports distance and model semivariance from a donor outside the fill disk', async () => {
  await withFixture(ANISOTROPIC_NEAREST, async run => {
    const result = await run.check(ANISOTROPIC_NEAREST);
    expect(result.values[0]).toBe(7);
    expect(result.sampleCounts[0]).toBe(1);
    expect(result.distances[0]).toBeCloseTo(2, 6);
    expect(result.semivariances?.[0]).toBeCloseTo(1.48, 6);
  });
});

it('finds the global donor across a partially empty rectangular BVH', async () => {
  const grid = makeGrid(9, 25, [100, 0, 0, 0, -1, 0]);
  const values = new Float32Array(grid.width * grid.height).fill(NaN);
  values[8 * grid.width + 8] = 7;
  values[6 * grid.width + 7] = 9;
  values[24 * grid.width + 8] = 50;
  const hole = 8 * grid.width + 7;
  const fixture: FillFixture = {grid, values, maximumDistance: 1, method: 'nearest'};
  await withFixture(fixture, async run => {
    const result = await run.check(fixture);
    expect(result.values[hole]).toBe(7);
    expect(result.distances[hole]).toBeCloseTo(2, 6);

    const changed = values.slice();
    changed[6 * grid.width + 7] = NaN;
    changed[11 * grid.width + 7] = 9;
    run.source!.write(changed);
    const replay = await run.check({...fixture, values: changed});
    expect(replay.values[hole]).toBe(7);
    expect(replay.distances[hole]).toBeCloseTo(3, 6);
  });
});

it('preserves a one-unit affine residual and accepts finite large orthogonal distances', async () => {
  await withFixture(AFFINE_CANCELLATION, async run => {
    expect((await run.check(AFFINE_CANCELLATION)).distances[2]).toBeCloseTo(Math.sqrt(2), 6);
  });
  await withFixture(LARGE_ORTHOGONAL_AXES, async run => {
    expect((await run.check(LARGE_ORTHOGONAL_AXES)).distances[0] / 2e38).toBeCloseTo(1, 6);
  });
});

it('cancels the high products of a shear before rounding the remaining displacement', async () => {
  await withFixture(SHEARED_GRID, async run => {
    const result = await run.check(SHEARED_GRID);
    expect(result.distances[12]).toBe(3);
  });
});

it('preserves representable positive Gaussian semivariance below the shape range', async () => {
  await withFixture(SMALL_GAUSSIAN_SEMIVARIANCE, async run => {
    const result = await run.check(SMALL_GAUSSIAN_SEMIVARIANCE);
    const actual = result.semivariances![0];
    expect(actual).toBeGreaterThan(0);
    expect(Math.abs(actual / (3 * 2 ** -34) - 1)).toBeLessThan(2e-6);
  });
});

it('fills the native-rounded decimal nodata sentinel', async () => {
  await withFixture(DECIMAL_NODATA, async run => {
    const result = await run.check(DECIMAL_NODATA);
    expect(result.provenance[0]).toBe(3);
    expect(result.validity[0]).toBe(1);
    expect(result.values[0]).toBe(7);
    expect(result.sampleCounts[0]).toBe(1);
  });
});

it('matches the right-edge duplicate weighting for a texture-backed raster', async () => {
  const fixture: FillFixture = {
    ...RIGHT_EDGE,
    values: Float32Array.of(-9999, 30, -9999, -9999, -9999, 10),
    noDataValue: -9999
  };
  await withFixture(
    fixture,
    async run => {
      await run.check(fixture);
    },
    {textureBacked: true}
  );
});

it('replays doubled pixel spacing on one compiled graph', async () => {
  const fixture: FillFixture = {
    ...GRADIENT,
    variogram: {model: 'spherical', nugget: 0.5, sill: 4, range: 7}
  };
  await withFixture(
    fixture,
    async run => {
      const first = await run.check(fixture);
      const grid = makeGrid(3, 3, [10, 4, 1e12, 6, -2, -1e12]);
      run.affineParameters!.write(
        getGPURasterFillProvenanceAffineParameterValues(grid, fixture.maximumDistance)
      );
      const replay = await run.check({...fixture, grid});
      expect(replay.distances[4]).toBe(2 * first.distances[4]);
      expect(replay.semivariances![4]).toBeGreaterThan(first.semivariances![4]);
    },
    {replayAffine: true}
  );
});

it('replays changed values and variogram parameters on the same graph', async () => {
  const fixture: FillFixture = {
    ...GRADIENT,
    variogram: {model: 'spherical', nugget: 0.5, sill: 4, range: 7}
  };
  await withFixture(fixture, async run => {
    await run.check(fixture);
    const variant = {
      ...fixture,
      variogram: {model: 'matern-5/2', nugget: 1, sill: 2, range: 0.5} as const
    };
    run.parameters!.write(getGPURasterFillProvenanceVariogramParameterValues(variant.variogram));
    await run.check(variant);
    run.parameters!.write(Float32Array.of(4, 1, 2, 0));
    await run.check(variant, true);

    const missing = new Float32Array(fixture.values.length).fill(NaN);
    run.source!.write(missing);
    await run.check({...fixture, values: missing});
    run.source!.write(fixture.values);
    run.parameters!.write(getGPURasterFillProvenanceVariogramParameterValues(fixture.variogram!));
    await run.check(fixture);
  });
});
