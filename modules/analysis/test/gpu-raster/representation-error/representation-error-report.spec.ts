// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURepresentationErrorReport,
  type GPURepresentationErrorReportTable
} from '../../../src/raster-analysis/representation-error/gpu-representation-error-report';
import {GPURepresentationErrorReportOperation} from '../../../src/raster-analysis/representation-error/gpu-representation-error-report-operation';
import {getGPURepresentationErrorReportParameterValues} from '../../../src/raster-analysis/representation-error/representation-error-parameters';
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
  computeRepresentationErrorOracle,
  createMaskedErrorFixture,
  type RepresentationErrorOracleInput,
  type RepresentationErrorOracleSamples,
  type RepresentationErrorOracleCalibration,
  type RepresentationErrorOracleRow
} from './representation-error-oracle';

type ReportWords = {
  metrics: ArrayLike<number>;
  counts: ArrayLike<number>;
  diagnostics: ArrayLike<number>;
};

function expectTable(table: ReportWords, expectedRows: readonly RepresentationErrorOracleRow[]) {
  expect(table.metrics.length).toBe(4 * expectedRows.length);
  expect(Array.from(table.counts)).toEqual(expectedRows.flatMap(row => row.counts));
  expect(Array.from(table.diagnostics)).toEqual(expectedRows.flatMap(row => row.diagnostics));
  for (const [row, expected] of expectedRows.entries()) {
    for (const [column, expectedValue] of expected.metrics.entries()) {
      const value = table.metrics[4 * row + column];
      if (!Number.isFinite(expectedValue)) {
        expect(value).toBe(expectedValue);
      } else if (column === 3) {
        expect(new Uint32Array(Float32Array.of(value).buffer)[0]).toBe(expected.meanBiasWord);
      } else {
        expect(Number.isFinite(value)).toBe(true);
        // PSNR has an absolute dB tolerance. Error magnitudes use a relative tolerance.
        const tolerance = column === 2 ? 4e-4 : Math.abs(expectedValue) * 4e-5;
        expect(Math.abs(value - expectedValue)).toBeLessThanOrEqual(tolerance);
      }
    }
  }
}

function importNativeBand(
  graph: GPUCommandGraph,
  id: string,
  buffer: Buffer,
  samples: RepresentationErrorOracleSamples,
  mask?: Buffer,
  calibration?: RepresentationErrorOracleCalibration
): GPURasterBufferBand {
  const metadata = {
    ...calibration,
    id,
    validity: mask ? importGraphBuffer(graph, `${id}-mask`, mask, 'uint32') : undefined
  };
  if (samples instanceof Uint32Array) {
    return {
      ...metadata,
      format: 'uint32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, id, buffer, 'uint32')
      }
    };
  }
  if (samples instanceof Int32Array) {
    return {
      ...metadata,
      format: 'sint32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, id, buffer, 'sint32')
      }
    };
  }
  return {
    ...metadata,
    format: 'float32',
    storage: {
      kind: 'buffer',
      values: importGraphBuffer(graph, id, buffer, 'float32')
    }
  };
}

function createGpuFixture(
  device: Device,
  input: RepresentationErrorOracleInput,
  textureReconstruction = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const referenceValues = track(createInputBuffer(device, input.reference));
  const reconstructedValues = textureReconstruction
    ? undefined
    : track(createInputBuffer(device, input.reconstructed));
  const reconstructedTexture = textureReconstruction
    ? device.createTexture({
        format: 'r32float',
        width: input.width,
        height: input.height,
        usage: Texture.SAMPLE | Texture.COPY_DST
      })
    : undefined;
  reconstructedTexture?.writeData(input.reconstructed);
  const referenceMask = input.referenceValidity
    ? track(createInputBuffer(device, input.referenceValidity))
    : undefined;
  const reconstructedMask = input.reconstructedValidity
    ? track(createInputBuffer(device, input.reconstructedValidity))
    : undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'report-parameters',
    format: 'float32',
    length: 2,
    values: getGPURepresentationErrorReportParameterValues(input)
  });
  const tileRows =
    Math.ceil(input.width / input.tileSize) * Math.ceil(input.height / input.tileSize);

  function createTable(name: string, rows: number) {
    const metrics = track(createOutputBuffer(device, rows * 4));
    const counts = track(createOutputBuffer(device, rows * 4));
    const diagnostics = track(createOutputBuffer(device, rows * 4));
    const views: GPURepresentationErrorReportTable = {
      metrics: importGraphBuffer(graph, `${name}-metrics`, metrics, 'float32x4'),
      counts: importGraphBuffer(graph, `${name}-counts`, counts, 'uint32x4'),
      diagnostics: importGraphBuffer(graph, `${name}-diagnostics`, diagnostics, 'uint32x4')
    };
    return {
      views,
      async read() {
        return {
          metrics: await readFloat32(metrics),
          counts: await readUint32(counts),
          diagnostics: await readUint32(diagnostics)
        };
      }
    };
  }

  const tiles = createTable('tiles', tileRows);
  const global = createTable('global', 1);
  const validity = track(createOutputBuffer(device, 1));
  const complete = track(createOutputBuffer(device, 1));
  const invalidCount = track(createOutputBuffer(device, 1));
  const reconstructionMetadata = {
    ...input.reconstructedCalibration,
    id: 'reconstructed',
    format: 'float32' as const,
    validity:
      reconstructedTexture && reconstructedMask
        ? importGraphBuffer(graph, 'reconstructed-mask', reconstructedMask, 'uint32')
        : undefined
  };
  const reconstructed: GPURasterBand = reconstructedTexture
    ? {
        ...reconstructionMetadata,
        storage: {
          kind: 'texture',
          view: graph.createTextureView(
            graph.importTexture(
              {
                id: 'reconstructed',
                format: 'r32float',
                width: input.width,
                height: input.height,
                usage: reconstructedTexture.props.usage
              },
              reconstructedTexture
            ),
            {mipLevelCount: 1}
          )
        }
      }
    : importNativeBand(
        graph,
        'reconstructed',
        reconstructedValues!,
        input.reconstructed,
        reconstructedMask,
        input.reconstructedCalibration
      );
  graph.add(
    new GPURepresentationErrorReport({
      grid: makeGPURasterMetadata({width: input.width, height: input.height}),
      tileSize: input.tileSize,
      reference: importNativeBand(
        graph,
        'reference',
        referenceValues,
        input.reference,
        referenceMask,
        input.referenceCalibration
      ),
      reconstructed,
      parameters: parameters.importToGraph(graph),
      output: {
        tiles: tiles.views,
        global: global.views,
        status: {
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
          invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32')
        }
      }
    })
  );
  const compiled = graph.compile();

  return {
    parameters,
    referenceValues,
    reconstructedValues,
    referenceMask,
    reconstructedMask,
    async run() {
      submitGraph(device, compiled);
      return {
        tiles: await tiles.read(),
        global: await global.read(),
        status: {
          validity: (await readUint32(validity))[0],
          complete: (await readUint32(complete))[0],
          invalidCount: (await readUint32(invalidCount))[0]
        }
      };
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
      reconstructedTexture?.destroy();
    }
  };
}

function expectReport(
  result: Awaited<ReturnType<ReturnType<typeof createGpuFixture>['run']>>,
  input: RepresentationErrorOracleInput
) {
  const expected = computeRepresentationErrorOracle(input);
  expectTable(result.tiles, expected.tiles);
  expectTable(result.global, [expected.global]);
  expect(result.status).toEqual(expected.status);
}

it('matches clipped masked tiles and refreshes tolerance, PSNR and all status words on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMaskedErrorFixture();
  const fixture = createGpuFixture(device, input);
  try {
    const first = await fixture.run();
    expectReport(first, input);
    expect(await fixture.run()).toEqual(first);

    const revised = {...input, tolerance: 1, dataRange: 40};
    fixture.parameters.write(getGPURepresentationErrorReportParameterValues(revised));
    expectReport(await fixture.run(), revised);

    fixture.parameters.write(new Float32Array([revised.tolerance, NaN]));
    expectReport(await fixture.run(), {...revised, dataRange: NaN});
    fixture.parameters.write(new Float32Array([-1, revised.dataRange]));
    expectReport(await fixture.run(), {...revised, tolerance: -1});

    const allValid = new Uint32Array(15).fill(3);
    const identical = {
      ...input,
      reconstructed: input.reference,
      referenceValidity: allValid,
      reconstructedValidity: allValid
    };
    fixture.parameters.write(getGPURepresentationErrorReportParameterValues(identical));
    fixture.reconstructedValues!.write(identical.reconstructed);
    fixture.referenceMask!.write(allValid);
    fixture.reconstructedMask!.write(allValid);
    const exact = await fixture.run();
    expectReport(exact, identical);
    expect(exact.global.metrics).toEqual([0, 0, Infinity, 0]);

    const noValid = new Uint32Array(15);
    fixture.referenceMask!.write(noValid);
    fixture.reconstructedMask!.write(noValid);
    expectReport(await fixture.run(), {
      ...identical,
      referenceValidity: noValid,
      reconstructedValidity: noValid
    });

    const maximumFloat32 = Math.fround(3.4028234663852886e38);
    const overflow = {
      ...input,
      reference: input.reference.slice(),
      reconstructed: input.reconstructed.slice()
    };
    overflow.reference[0] = -maximumFloat32;
    overflow.reconstructed[0] = maximumFloat32;
    fixture.referenceValues.write(overflow.reference);
    fixture.reconstructedValues!.write(overflow.reconstructed);
    fixture.referenceMask!.write(overflow.referenceValidity!);
    fixture.reconstructedMask!.write(overflow.reconstructedValidity!);
    expectReport(await fixture.run(), overflow);

    // Finite differences as large as float32 max still yield usable scaled statistics.
    const wide = {...overflow};
    wide.reference[0] = 0;
    wide.reference[5] = 0;
    wide.reconstructed[5] = maximumFloat32 / 2;
    fixture.referenceValues.write(wide.reference);
    fixture.reconstructedValues!.write(wide.reconstructed);
    expectReport(await fixture.run(), wide);

    // The subtraction of adjacent normal values here has a subnormal magnitude. It must
    // never look like exact agreement, including on devices that flush that error to zero.
    const subnormal = {...wide, tolerance: 0};
    subnormal.reference[0] = 2 ** -126;
    subnormal.reconstructed[0] = 2 ** -126 + 2 ** -149;
    fixture.parameters.write(getGPURepresentationErrorReportParameterValues(subnormal));
    fixture.referenceValues.write(subnormal.reference);
    fixture.reconstructedValues!.write(subnormal.reconstructed);
    expectReport(await fixture.run(), subnormal);
  } finally {
    fixture.destroy();
  }
});

it('merges multiple levels and keeps normal-scale errors whose direct squares would overflow or underflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 601;
  const height = 112;
  const reference = new Float32Array(width * height);
  const reconstructed = new Float32Array(width * height);
  // The tile count spans two hierarchy levels and the global paired count exceeds uint16.
  // Index 80 of tile (0,0) needs a second visit by its lane. The one-column eastern tiles
  // include a tiny nonzero error and a distinct edge.
  reconstructed[8 * width + 8] = -1e30;
  reconstructed[600] = 1e-30;
  reconstructed[(height - 1) * width + 600] = 7;
  reconstructed[11 * width + 12] = 3;
  reconstructed[11 * width + 13] = -2;
  const input = {
    width,
    height,
    tileSize: 9,
    tolerance: 2,
    dataRange: 10,
    reference,
    reconstructed
  };
  const fixture = createGpuFixture(device, input);
  try {
    const result = await fixture.run();
    expectReport(result, input);
    expect(await fixture.run()).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

it('compares a sampled float32 reconstruction texture to a masked buffer reference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...createMaskedErrorFixture(),
    reconstructed: new Float32Array([10, 12, 7, 10, 88, 10, 8, 10, 14, 25, 11, 11, 10, 10, 10])
  };
  const fixture = createGpuFixture(device, input, true);
  try {
    expectReport(await fixture.run(), input);
  } finally {
    fixture.destroy();
  }
});

async function runNumericalRegression(input: RepresentationErrorOracleInput) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGpuFixture(device, input);
  try {
    const result = await fixture.run();
    expectReport(result, input);
    return result;
  } finally {
    fixture.destroy();
  }
}

it('keeps the sign of near-zero PSNR for large values on either side of unity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const error = 2 ** 100;
  const input = {
    width: 1,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: error,
    reference: Float32Array.of(0),
    reconstructed: Float32Array.of(error)
  };
  const fixture = createGpuFixture(device, input);
  try {
    for (const difference of [-(2 ** -19), 2 ** -19, -(2 ** -24), 2 ** -23]) {
      const dataRange = error * (1 + difference);
      fixture.parameters.write(
        getGPURepresentationErrorReportParameterValues({...input, dataRange})
      );
      const result = await fixture.run();
      expectReport(result, {...input, dataRange});
      for (const table of [result.tiles, result.global]) {
        expect(Math.sign(table.metrics[2])).toBe(Math.sign(difference));
        expect(table.metrics[2]).toBeCloseTo(20 * Math.log10(1 + difference), 9);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps adjacent native uint32 samples distinct with identity calibration', async () => {
  const result = await runNumericalRegression({
    width: 1,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: 1,
    reference: Uint32Array.of(16777216),
    reconstructed: Uint32Array.of(16777217)
  });
  for (const table of [result.tiles, result.global]) {
    expect(table.metrics).toEqual([1, 1, 0, 1]);
    expect(table.diagnostics).toEqual([1, 0, 1, 0]);
  }
  expect(result.status).toEqual({validity: 1, complete: 1, invalidCount: 0});
});

it('preserves scaled signed native samples across a shared large calibration offset', async () => {
  const calibration = {scale: 0.5, offset: 2 ** 80};
  const result = await runNumericalRegression({
    width: 1,
    height: 1,
    tileSize: 1,
    tolerance: 0.5,
    dataRange: 1,
    reference: Int32Array.of(-16777217),
    reconstructed: Int32Array.of(-16777216),
    referenceCalibration: calibration,
    reconstructedCalibration: calibration
  });
  expect(result.global.metrics[0]).toBe(0.5);
  expect(result.global.metrics[1]).toBe(0.5);
  expect(result.global.metrics[3]).toBe(0.5);
  expect(result.global.diagnostics).toEqual([0, 0, 1, 0]);
});

it('distinguishes an error rounded down to the tolerance from exact threshold equality', async () => {
  const result = await runNumericalRegression({
    width: 2,
    height: 1,
    tileSize: 1,
    tolerance: 1,
    dataRange: 1,
    reference: Float32Array.of(-(2 ** -25), 0),
    reconstructed: Float32Array.of(1, 1)
  });
  expect(result.tiles.metrics[0]).toBe(1);
  expect(result.tiles.metrics[4]).toBe(1);
  expect(result.tiles.diagnostics).toEqual([1, 0, 1, 0, 0, 0, 1, 0]);
  expect(result.global.diagnostics).toEqual([1, 0, 1, 0]);
});

it('retains the low-order signed bias before and after a global tile merge', async () => {
  const reference = new Float32Array(4);
  const reconstructed = Float32Array.of(2 ** 80, 1, 0, -(2 ** 80));
  const input = {
    width: 2,
    height: 2,
    tileSize: 2,
    tolerance: 0,
    dataRange: 1,
    reference,
    reconstructed
  };
  const singleTile = await runNumericalRegression(input);
  expect(singleTile.tiles.metrics[3]).toBe(0.25);
  expect(singleTile.global.metrics[3]).toBe(0.25);
  const mergedTiles = await runNumericalRegression({...input, tileSize: 1});
  expect(mergedTiles.global.metrics[3]).toBe(0.25);
});

it('rounds bias above a float32 midpoint when exact calibration and subtraction retain a low bit', async () => {
  const result = await runNumericalRegression({
    width: 1,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: 2,
    reference: Float32Array.of(-(2 ** -80)),
    reconstructed: Float32Array.of(1),
    reconstructedCalibration: {offset: 2 ** -24}
  });
  expect(result.tiles.metrics[3]).toBe(1 + 2 ** -23);
  expect(result.global.metrics[3]).toBe(1 + 2 ** -23);
});

it('keeps a calibrated band valid when its exact value above float32 max rounds to float32 max', async () => {
  const maximumFloat32 = Math.fround(3.4028234663852886e38);
  const result = await runNumericalRegression({
    width: 1,
    height: 1,
    tileSize: 1,
    tolerance: 1,
    dataRange: 1,
    reference: Float32Array.of(maximumFloat32),
    referenceCalibration: {offset: 1},
    reconstructed: Float32Array.of(maximumFloat32)
  });
  for (const table of [result.tiles, result.global]) {
    expect(table.counts).toEqual([1, 0, 0, 0]);
    expect(table.metrics[3]).toBe(-1);
    expect(table.diagnostics).toEqual([0, 0, 1, 0]);
  }
  expect(result.status).toEqual({validity: 1, complete: 1, invalidCount: 0});
});

it('classifies the normal/subnormal sample boundary in either operand order', async () => {
  const smallestNormal = 2 ** -126;
  const largestSubnormal = smallestNormal - 2 ** -149;
  const result = await runNumericalRegression({
    width: 2,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: smallestNormal,
    reference: Float32Array.of(largestSubnormal, smallestNormal),
    reconstructed: Float32Array.of(smallestNormal, largestSubnormal)
  });
  expect(result.tiles.diagnostics).toEqual([1, 0, 0, 1, 1, 0, 0, 1]);
  expect(result.global.diagnostics).toEqual([2, 0, 0, 2]);
  expect(result.status).toEqual({validity: 0, complete: 0, invalidCount: 2});
});

it('publishes nonzero subnormal RMSE and bias from normal cell residuals', async () => {
  const smallestNormal = 2 ** -126;
  const result = await runNumericalRegression({
    width: 2,
    height: 2,
    tileSize: 2,
    tolerance: 0,
    dataRange: smallestNormal,
    reference: new Float32Array(4),
    reconstructed: Float32Array.of(smallestNormal, 0, 0, 0)
  });
  for (const table of [result.tiles, result.global]) {
    expect(table.metrics[0]).toBe(smallestNormal);
    expect(table.metrics[1]).toBe(2 ** -127);
    expect(table.metrics[2]).toBeCloseTo(6.020599913, 5);
    expect(table.metrics[3]).toBe(2 ** -128);
    expect(table.diagnostics).toEqual([1, 0, 1, 0]);
  }
  expect(result.status).toEqual({validity: 1, complete: 1, invalidCount: 0});
});

it('runs the buffer operation with native nodata, calibration and one optional validity mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const output = {
    tiles: {metrics: 'tile-metrics', counts: 'tile-counts', diagnostics: 'tile-diagnostics'},
    global: {metrics: 'global-metrics', counts: 'global-counts', diagnostics: 'global-diagnostics'},
    status: {validity: 'validity', complete: 'complete', invalidCount: 'invalid-count'}
  };
  const input = {
    width: 5,
    height: 1,
    tileSize: 2,
    dataRange: 20,
    tolerance: 2,
    reference: new Float32Array([5, NaN, 11, 15, 17]),
    reconstructed: new Float32Array([6, 10, 7, 16, 20]),
    reconstructedValidity: new Uint32Array([1, 1, 1, 0, 1])
  };
  const rows = await runOperationGraph(device, {
    inputs: {
      reference: {format: 'uint32', values: new Uint32Array([2, 9, 5, 7, 8])},
      reconstructed: {format: 'float32', values: input.reconstructed},
      mask: {format: 'uint32', values: input.reconstructedValidity},
      parameters: {format: 'float32', values: getGPURepresentationErrorReportParameterValues(input)}
    },
    operations: [
      new GPURepresentationErrorReportOperation({
        grid: makeGPURasterMetadata({width: input.width, height: input.height}),
        tileSize: input.tileSize,
        reference: {
          id: 'reference',
          format: 'uint32',
          storage: {kind: 'buffer', values: 'reference'},
          noDataValue: 9,
          scale: 2,
          offset: 1
        },
        reconstructed: {
          id: 'reconstructed',
          format: 'float32',
          storage: {kind: 'buffer', values: 'reconstructed'},
          validity: 'mask'
        },
        parameters: 'parameters',
        output
      })
    ],
    outputs: [
      ...Object.values(output.tiles),
      ...Object.values(output.global),
      ...Object.values(output.status)
    ]
  });
  const expected = computeRepresentationErrorOracle(input);
  expectTable(
    {
      metrics: rows[output.tiles.metrics],
      counts: rows[output.tiles.counts],
      diagnostics: rows[output.tiles.diagnostics]
    },
    expected.tiles
  );
  expectTable(
    {
      metrics: rows[output.global.metrics],
      counts: rows[output.global.counts],
      diagnostics: rows[output.global.diagnostics]
    },
    [expected.global]
  );
  expect(rows[output.status.validity][0]).toBe(expected.status.validity);
  expect(rows[output.status.complete][0]).toBe(expected.status.complete);
  expect(rows[output.status.invalidCount][0]).toBe(expected.status.invalidCount);
});
