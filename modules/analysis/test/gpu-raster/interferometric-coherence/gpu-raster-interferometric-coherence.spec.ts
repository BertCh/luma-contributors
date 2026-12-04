// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterInterferometricCoherence,
  getGPURasterInterferometricCoherenceParameterValues,
  type GPUInterferometricCoherenceCalibration
} from '../../../src/raster-analysis/interferometric-coherence/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  COHERENCE_FIXTURES,
  computeCoherenceReference,
  decodeCoherenceExpected,
  type CoherenceInput,
  type CoherenceResult,
  type ReferenceBand
} from './interferometric-coherence-reference';

const SENTINEL = 12345;
const PREFIX_WORDS = 1;
const TAIL_WORDS = 1;
type GPUCoherenceTestResult = Omit<CoherenceResult, 'phase'> & {phase?: number[]};

async function withCoherenceGraph(
  device: Device,
  input: CoherenceInput,
  writePhase: boolean,
  check: (
    run: () => Promise<GPUCoherenceTestResult>,
    clearReferenceMask: () => void,
    writeCalibration: (next: GPUInterferometricCoherenceCalibration) => void
  ) => Promise<void>,
  calibration?: GPUInterferometricCoherenceCalibration
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  let compiled: CompiledGPUCommandGraph | undefined;
  const buffers: Buffer[] = [];
  const masks = new Map<string, Buffer>();
  const cellCount = input.width * input.height;
  const offset = PREFIX_WORDS * Float32Array.BYTES_PER_ELEMENT;
  const makeView = <Format extends 'float32' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset: offset});
  };
  const makeBand = (id: string, band: ReferenceBand): GPURasterBufferBand<'float32'> => {
    const values = createInputBuffer(
      device,
      Float32Array.from([SENTINEL, ...band.values.map(value => value ?? NaN)])
    );
    const valueView = makeView(`${id}-values`, values, 'float32', cellCount);
    const validityBuffer =
      band.validity && createInputBuffer(device, Uint32Array.from([SENTINEL, ...band.validity]));
    if (validityBuffer) masks.set(id, validityBuffer);
    return {
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: valueView},
      validity: validityBuffer && makeView(`${id}-validity`, validityBuffer, 'uint32', cellCount),
      noDataValue: band.noDataValue,
      scale: band.scale,
      offset: band.offset
    };
  };
  const makeOutput = <Format extends 'float32' | 'uint32'>(id: string, format: Format) => {
    const length = PREFIX_WORDS + cellCount + TAIL_WORDS;
    const buffer = createOutputBuffer(device, length);
    const view = makeView(id, buffer, format, cellCount + TAIL_WORDS);
    const words = format === 'float32' ? new Float32Array(length) : new Uint32Array(length);
    buffer.write(words.fill(SENTINEL));
    return {buffer, view};
  };
  const readOutput = async (buffer: Buffer, format: 'float32' | 'uint32') => {
    const words = await (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
    expect(words.slice(0, PREFIX_WORDS)).toEqual([SENTINEL]);
    expect(words.slice(PREFIX_WORDS + cellCount)).toEqual([SENTINEL]);
    return words.slice(PREFIX_WORDS, PREFIX_WORDS + cellCount);
  };

  try {
    const magnitude = makeOutput('magnitude', 'float32');
    const validCount = makeOutput('valid-count', 'uint32');
    const validity = makeOutput('validity', 'uint32');
    const phase = writePhase ? makeOutput('phase', 'float32') : undefined;
    const parameterWords = (values: GPUInterferometricCoherenceCalibration) =>
      Float32Array.from([SENTINEL, ...getGPURasterInterferometricCoherenceParameterValues(values)]);
    const initialWords = calibration && parameterWords(calibration);
    const parameterBuffer = initialWords && createInputBuffer(device, initialWords);
    const parameters =
      initialWords &&
      parameterBuffer &&
      makeView('calibration', parameterBuffer, 'float32', initialWords.length - PREFIX_WORDS);
    graph.add(
      new GPURasterInterferometricCoherence({
        grid: makeGPURasterMetadata({width: input.width, height: input.height}),
        radius: input.radius,
        parameters,
        reference: {
          real: makeBand('reference-real', input.reference.real),
          imaginary: makeBand('reference-imaginary', input.reference.imaginary)
        },
        secondary: {
          real: makeBand('secondary-real', input.secondary.real),
          imaginary: makeBand('secondary-imaginary', input.secondary.imaginary)
        },
        output: {
          magnitude: magnitude.view,
          validCount: validCount.view,
          validity: validity.view,
          phase: phase?.view
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    await check(
      async () => {
        submitGraph(device, compiledGraph);
        const [actualMagnitude, actualValidCount, actualValidity, actualPhase] = await Promise.all([
          readOutput(magnitude.buffer, 'float32'),
          readOutput(validCount.buffer, 'uint32'),
          readOutput(validity.buffer, 'uint32'),
          phase ? readOutput(phase.buffer, 'float32') : undefined
        ]);
        return {
          magnitude: actualMagnitude,
          validCount: actualValidCount,
          validity: actualValidity,
          phase: actualPhase
        };
      },
      () => {
        const mask = masks.get('reference-imaginary');
        expect(mask).toBeDefined();
        const invalid = new Uint32Array(PREFIX_WORDS + cellCount);
        invalid[0] = SENTINEL;
        mask!.write(invalid);
      },
      next => {
        expect(parameterBuffer).toBeDefined();
        parameterBuffer!.write(parameterWords(next));
      }
    );
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectCoherence(actual: GPUCoherenceTestResult, expected: CoherenceResult): void {
  expect(actual.validCount).toEqual(expected.validCount);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.magnitude).toHaveLength(expected.magnitude.length);
  actual.magnitude.forEach((magnitude, cell) => {
    const referenceMagnitude = expected.magnitude[cell];
    if (Number.isNaN(referenceMagnitude)) {
      expect(magnitude).toBeNaN();
    } else {
      expect(Number.isFinite(magnitude)).toBe(true);
      expect(magnitude).toBeGreaterThanOrEqual(0);
      expect(magnitude).toBeLessThanOrEqual(1);
      // A relative bound distinguishes a tiny nonzero result from zero as well.
      expect(Math.abs(magnitude - referenceMagnitude)).toBeLessThanOrEqual(
        2e-5 * referenceMagnitude
      );
    }
  });
  if (actual.phase) {
    expect(actual.phase).toHaveLength(expected.phase.length);
    actual.phase.forEach((phase, cell) => {
      const referencePhase = expected.phase[cell];
      if (Number.isNaN(referencePhase)) {
        expect(phase).toBeNaN();
      } else {
        expect(Number.isFinite(phase)).toBe(true);
        expect(phase).toBeGreaterThanOrEqual(-Math.fround(Math.PI));
        expect(phase).toBeLessThanOrEqual(Math.fround(Math.PI));
        const difference = phase - referencePhase;
        const wrappedDifference = Math.atan2(Math.sin(difference), Math.cos(difference));
        expect(Math.abs(wrappedDifference)).toBeLessThanOrEqual(2e-5);
      }
    });
  }
}

it.each(COHERENCE_FIXTURES)('agrees with the complex reference for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withCoherenceGraph(device, fixture, true, async run => {
    const actual = await run();
    expect(actual.phase).toBeDefined();
    // Only the fixed metadata calibration boundary fixture permits two outcomes. Pin each
    // outcome as a whole tuple, including the count and phase, to the documented rounding model.
    const alternative = actual.validity[0] === 1 ? fixture.fusedCalibrationExpected : undefined;
    expectCoherence(actual, decodeCoherenceExpected(alternative ?? fixture.expected));
    expectCoherence(actual, computeCoherenceReference(fixture, alternative ? 'fused' : 'separate'));
  });
});

it('recomputes every result after a mask change on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = COHERENCE_FIXTURES[2];
  await withCoherenceGraph(device, input, true, async (run, clearReferenceMask) => {
    expectCoherence(await run(), computeCoherenceReference(input));
    clearReferenceMask();
    const allInvalid = {
      ...input,
      reference: {
        ...input.reference,
        imaginary: {
          ...input.reference.imaginary,
          validity: Array(input.width * input.height).fill(0)
        }
      }
    };
    expectCoherence(await run(), computeCoherenceReference(allInvalid));
  });
});

it.each([7, 8])('reaches the correct halo on a 17 × 3 raster at radius %i', async radius => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 17;
  const height = 3;
  const cellCount = width * height;
  const onlyValid = width + 16;
  const center = width + 8;
  const referenceMask = Array<number>(cellCount).fill(0);
  referenceMask[onlyValid] = 1;
  const input: CoherenceInput = {
    width,
    height,
    radius,
    reference: {
      real: {values: Array<number>(cellCount).fill(2)},
      imaginary: {values: Array<number>(cellCount).fill(0), validity: referenceMask}
    },
    secondary: {
      real: {values: Array<number>(cellCount).fill(1)},
      imaginary: {values: Array<number>(cellCount).fill(0)}
    }
  };
  await withCoherenceGraph(device, input, false, async run => {
    const actual = await run();
    expect(actual.validCount[center]).toBe(radius === 8 ? 1 : 0);
    expect(actual.validCount[onlyValid]).toBe(1);
    expectCoherence(actual, computeCoherenceReference(input));
  });
});

it('rounds calibration at the storage boundary and updates parameters on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: CoherenceInput = {
    width: 1,
    height: 1,
    radius: 0,
    reference: {real: {values: [4097]}, imaginary: {values: [0]}},
    secondary: {real: {values: [1]}, imaginary: {values: [0]}}
  };
  const calibration = {referenceReal: {scale: 4097, offset: -16785408}};
  await withCoherenceGraph(
    device,
    input,
    true,
    async (run, _clearReferenceMask, writeCalibration) => {
      // 4097² = 16785409 lies between consecutive float32 values. With storage rounding, exactly
      // one of these offsets gives zero. A fused calibration gives ±1 and both windows stay valid.
      const first = await run();
      const roundsDown = first.validity[0] === 0;
      const invalid = {magnitude: [NaN], validCount: [1], validity: [0], phase: [NaN]};
      const positive = {magnitude: [1], validCount: [1], validity: [1], phase: [0]};
      const negative = {magnitude: [1], validCount: [1], validity: [1], phase: [Math.PI]};
      expectCoherence(first, roundsDown ? invalid : positive);
      writeCalibration({referenceReal: {scale: 4097, offset: -16785410}});
      expectCoherence(await run(), roundsDown ? negative : invalid);
    },
    calibration
  );
});

it('counts finite pairs with subnormal-only power and marks their coherence undefined', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: CoherenceInput = {
    width: 1,
    height: 1,
    radius: 0,
    reference: {real: {values: [2 ** -149]}, imaginary: {values: [0]}},
    secondary: {real: {values: [1]}, imaginary: {values: [0]}}
  };
  await withCoherenceGraph(device, input, true, async run => {
    expectCoherence(await run(), {magnitude: [NaN], validCount: [1], validity: [0], phase: [NaN]});
  });
});
