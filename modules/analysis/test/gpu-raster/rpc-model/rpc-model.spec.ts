// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterOrthorectificationParameterValues,
  GPURasterOrthorectification
} from '../../../src/raster-analysis/orthorectification/index';
import {
  createRPC00BReference,
  getGPURPC00BParameterValues,
  GPURPC00BForward,
  GPU_RPC00B_PARAMETER_LENGTH,
  type RPC00BForwardOptions,
  type RPC00BGround,
  type RPC00BModel
} from '../../../src/raster-analysis/rpc-model/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BASIS_POINT,
  BASIS_VALUES,
  DENOMINATOR_MODEL,
  EXACT_POLE_MODEL,
  EXACT_POLE_POINT,
  LINEAR_PRECISION_IMAGE_ORIGIN,
  LINEAR_PRECISION_MODEL,
  LINEAR_PRECISION_POINTS,
  makeUnitRPCModel,
  NEAR_DENOMINATOR_ROOT,
  PINHOLE_GDAL_POINTS,
  PINHOLE_IMAGE_ORIGIN,
  PINHOLE_MODEL,
  RELATIVE_TOLERANCE_MODEL,
  RELATIVE_TOLERANCE_POINT,
  ROUNDED_POLE_CONTROL_POINT,
  ROUNDED_POLE_MODEL,
  ROUNDED_POLE_POINT
} from './rpc-model-oracle';

const SENTINEL = 123456;

type ExecuteRPC00B = (
  model: RPC00BModel,
  options: RPC00BForwardOptions,
  normalizedPositions: readonly RPC00BGround[]
) => Promise<{lineSample: number[]; validity: number[]}>;

async function withRPC00BGraph(
  rowCount: number,
  check: (execute: ExecuteRPC00B) => Promise<void>
): Promise<void> {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  function createPort<Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    components: number,
    prefixWords: number
  ) {
    const wordCount = prefixWords + length * components + 1;
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(
      format === 'uint32'
        ? new Uint32Array(wordCount).fill(SENTINEL)
        : new Float32Array(wordCount).fill(SENTINEL)
    );
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      prefixWords,
      view: graph.createDataView(handle, {format, length, byteOffset: prefixWords * 4})
    };
  }
  try {
    const positions = createPort('positions', 'float32x3', rowCount, 3, 3);
    const parameters = createPort('parameters', 'float32', GPU_RPC00B_PARAMETER_LENGTH, 1, 5);
    const lineSample = createPort('line-sample', 'float32x2', rowCount, 2, 7);
    const validity = createPort('validity', 'uint32', rowCount, 1, 9);
    graph.add(
      new GPURPC00BForward({
        positions: positions.view,
        parameters: parameters.view,
        output: {lineSample: lineSample.view, validity: validity.view}
      })
    );
    const executable = graph.compile();
    compiled = executable;
    await check(async (model, options, normalizedPositions) => {
      expect(normalizedPositions).toHaveLength(rowCount);
      positions.buffer.write(
        Float32Array.from(normalizedPositions.flat()),
        positions.view.byteOffset
      );
      parameters.buffer.write(
        getGPURPC00BParameterValues(model, options),
        parameters.view.byteOffset
      );
      submitGraph(device, executable);
      const [imageWords, validityWords] = await Promise.all([
        readFloat32(lineSample.buffer),
        readUint32(validity.buffer)
      ]);
      for (const [words, prefixWords] of [
        [imageWords, lineSample.prefixWords],
        [validityWords, validity.prefixWords]
      ] as const) {
        expect(words.slice(0, prefixWords)).toEqual(Array(prefixWords).fill(SENTINEL));
        expect(words.at(-1)).toBe(SENTINEL);
      }
      return {
        lineSample: imageWords.slice(lineSample.prefixWords, -1),
        validity: validityWords.slice(validity.prefixWords, -1)
      };
    });
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectPixelWithin(actual: number, expected: number, tolerance: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThan(tolerance);
}

it('agrees with forward GDAL points near pixel 40,000 in tile-relative point and area conventions', async () => {
  await withRPC00BGraph(3, async execute => {
    for (const pixelInterpretation of ['point', 'area'] as const) {
      const options = {imageOrigin: PINHOLE_IMAGE_ORIGIN, pixelInterpretation};
      const result = await execute(
        PINHOLE_MODEL,
        options,
        PINHOLE_GDAL_POINTS.map(point => point.normalized)
      );
      expect(result.validity).toEqual([1, 1, 1]);
      const evaluate = createRPC00BReference(PINHOLE_MODEL, options);
      PINHOLE_GDAL_POINTS.forEach(({ground, corner}, row) => {
        const reference = evaluate(ground);
        expect(reference.validity).toBe(1);
        for (const axis of [0, 1]) {
          const expected =
            corner[axis] - PINHOLE_IMAGE_ORIGIN[axis] - (pixelInterpretation === 'point' ? 0.5 : 0);
          // Float32's absolute spacing at 40,000 is 1/256 pixel. Even the first row's
          // displacement of 1/2048 pixel must survive the parameter pack and graph replay.
          expectPixelWithin(result.lineSample[2 * row + axis], expected, 5e-6);
          expectPixelWithin(result.lineSample[2 * row + axis], reference.lineSample[axis], 5e-6);
        }
      });
    }
  });
});

it('retains subpixel shifts after cancellation between different linear terms', async () => {
  await withRPC00BGraph(2, async execute => {
    const options = {imageOrigin: LINEAR_PRECISION_IMAGE_ORIGIN};
    const result = await execute(LINEAR_PRECISION_MODEL, options, LINEAR_PRECISION_POINTS);
    expect(result.validity).toEqual([1, 1]);
    // At the first point, 32768 * (3/4) + 15424 equals the line origin of 40000.
    // The remaining numerator term contributes 32768 * 2^-26 = 1/2048 pixel.
    // On the sample axis, 64 * (1/4) + 12336 likewise equals the origin of 12352.
    expect(result.lineSample).toEqual([1 / 2048, 2 ** -21, 1 / 4 + 1 / 2048, 1 / 256 + 2 ** -21]);
  });
});

it('uses every polynomial slot and publishes both axes in line/sample order', async () => {
  const lineNumerator = BASIS_VALUES.map((_, termIndex) => (termIndex + 1) / 16);
  const sampleNumerator = BASIS_VALUES.map((_, termIndex) => (termIndex - 20) / 16);
  const lineDenominator = BASIS_VALUES.map((_, termIndex) =>
    termIndex === 0 ? 1 : (termIndex + 1) / 256
  );
  const sampleDenominator = BASIS_VALUES.map((_, termIndex) =>
    termIndex === 0 ? 1 : -termIndex / 128
  );
  const model = {
    ...makeUnitRPCModel(),
    lineNumerator,
    sampleNumerator,
    lineDenominator,
    sampleDenominator
  };
  const evaluate = createRPC00BReference(model);
  await withRPC00BGraph(2, async execute => {
    const result = await execute(model, {}, [BASIS_POINT, [0, 0, 0]]);
    const dot = (coefficients: readonly number[]) =>
      BASIS_VALUES.reduce((sum, term, termIndex) => sum + term * coefficients[termIndex], 0);
    const expected = [
      dot(lineNumerator) / dot(lineDenominator),
      dot(sampleNumerator) / dot(sampleDenominator),
      1 / 16,
      -20 / 16
    ];
    expect(result.validity).toEqual([1, 1]);
    expected.forEach((value, index) => expectPixelWithin(result.lineSample[index], value, 2e-6));
    evaluate(BASIS_POINT).lineSample.forEach((value, axis) =>
      expectPixelWithin(result.lineSample[axis], value, 2e-6)
    );
  });
});

it('rewrites invalid rows and keeps a safely negative denominator valid across replay', async () => {
  const positions: readonly RPC00BGround[] = [
    [0, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [NEAR_DENOMINATOR_ROOT, 0, 0],
    [-1 - 2 ** -22, 0, 0],
    [-2, 2, 0],
    [NaN, 0, 0]
  ];
  await withRPC00BGraph(7, async execute => {
    const initiallyValid = await execute(makeUnitRPCModel(), {}, positions);
    expect(initiallyValid.validity).toEqual([1, 1, 1, 1, 1, 1, 0]);
    const result = await execute(DENOMINATOR_MODEL, {}, positions);
    expect(result.validity).toEqual([1, 0, 0, 0, 0, 1, 0]);
    expect(result.lineSample).toEqual([
      2,
      -3,
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      -2,
      3,
      NaN,
      NaN
    ]);
    const evaluate = createRPC00BReference(DENOMINATOR_MODEL);
    positions.forEach((point, row) => {
      const expected = evaluate(point);
      expect(result.validity[row]).toBe(expected.validity);
      expect(result.lineSample.slice(2 * row, 2 * row + 2)).toEqual(expected.lineSample);
    });
    const replay = await execute(DENOMINATOR_MODEL, {denominatorTolerance: 0}, positions);
    // The near roots are inside float32 roundoff even without a caller-supplied tolerance.
    expect(replay.validity).toEqual(result.validity);
    expect(replay.lineSample).toEqual(result.lineSample);
  });
});

it('rejects relative cancellation and preserves an exact pole on zero-tolerance replay', async () => {
  const positions = [RELATIVE_TOLERANCE_POINT, EXACT_POLE_POINT];
  await withRPC00BGraph(2, async execute => {
    // D = 1 - L gives 3 * 2^-21 at the first point. An absolute 1e-6 test accepts it.
    const relative = await execute(RELATIVE_TOLERANCE_MODEL, {}, positions);
    expect(relative.validity).toEqual([0, 1]);
    expect(relative.lineSample.slice(0, 2)).toEqual([NaN, NaN]);

    const roundoffOnly = await execute(
      RELATIVE_TOLERANCE_MODEL,
      {denominatorTolerance: 0},
      positions
    );
    expect(roundoffOnly.validity).toEqual([1, 1]);

    // At the second point, D = 1 - 7/4 + 6/8 = 0. With power-of-two scaling
    // each coefficient and product is exactly representable in float32.
    const zeroTolerance = await execute(EXACT_POLE_MODEL, {denominatorTolerance: 0}, positions);
    expect(zeroTolerance.validity).toEqual([1, 0]);
    expect(zeroTolerance.lineSample.slice(2, 4)).toEqual([NaN, NaN]);
  });
});

it('rejects an exact pole that coefficient rounding would move into the source image', async () => {
  await withRPC00BGraph(2, async execute => {
    const result = await execute(ROUNDED_POLE_MODEL, {denominatorTolerance: 0}, [
      ROUNDED_POLE_POINT,
      ROUNDED_POLE_CONTROL_POINT
    ]);
    // At (1, 1), the rounded denominator alone is 2^-25 and would publish [1, 1].
    expect(result.validity).toEqual([0, 1]);
    expect(result.lineSample.slice(0, 2)).toEqual([NaN, NaN]);
    expectPixelWithin(result.lineSample[2], 2 ** -23, 2 ** -42);
    expect(result.lineSample[3]).toBe(1);
  });
});

it('keeps the same pole invalid through fused DEM and image sampling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const grid = {
    width: 2,
    height: 1,
    pixelInterpretation: 'point',
    affine: [-1 / 4, 0, 1, 0, 1, 1]
  } as const;
  try {
    const image = track(createInputBuffer(device, Float32Array.of(11, 23, 37, 59)));
    const imageValidity = track(createInputBuffer(device, Uint32Array.of(1, 1, 1, 1)));
    const elevation = track(createInputBuffer(device, Float32Array.of(0, 0)));
    const elevationValidity = track(createInputBuffer(device, Uint32Array.of(1, 1)));
    const packedParameters = getGPURasterOrthorectificationParameterValues({
      model: ROUNDED_POLE_MODEL,
      elevationGrid: grid,
      destinationGrid: grid,
      denominatorTolerance: 0
    });
    const parameters = track(createInputBuffer(device, packedParameters));
    const values = track(createOutputBuffer(device, 2));
    const validity = track(createOutputBuffer(device, 2));
    graph.add(
      new GPURasterOrthorectification({
        input: {
          id: 'image',
          format: 'float32',
          storage: {kind: 'buffer', values: importGraphBuffer(graph, 'image', image, 'float32', 4)},
          validity: importGraphBuffer(graph, 'image-validity', imageValidity, 'uint32', 4)
        },
        imageWidth: 2,
        imageHeight: 2,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'elevation', elevation, 'float32', 2)
          },
          validity: importGraphBuffer(graph, 'elevation-validity', elevationValidity, 'uint32', 2)
        },
        elevationGrid: grid,
        elevationVerticalDatum: 'ellipsoidal',
        destinationGrid: grid,
        method: 'nearest',
        parameters: importGraphBuffer(
          graph,
          'parameters',
          parameters,
          'float32',
          packedParameters.length
        ),
        output: {
          values: importGraphBuffer(graph, 'values', values, 'float32', 2),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 2)
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const [samples, flags] = await Promise.all([readFloat32(values, 2), readUint32(validity, 2)]);
    // The first cell is the pole; without the roundoff check it samples image pixel [1, 1] (59).
    // The second projects near [0, 1] and confirms the DEM and image were both usable.
    expect(samples).toEqual([NaN, 23]);
    expect(flags).toEqual([0, 1]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
