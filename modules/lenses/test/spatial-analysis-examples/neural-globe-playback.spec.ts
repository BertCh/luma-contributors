// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {createNeuralGlobeSource} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-field';
import {createNeuralGlobePlaybackDecoder} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-stream';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  decodeNeuralGlobePlaybackReference,
  getNeuralGlobePlaybackSourceReference,
  makeNeuralGlobeBiasSlice
} from './neural-globe-playback-reference';

// Float32 halo normalization and time interpolation versus the independent float64 reference.
const TOLERANCE = 0.00002;

it('decodes adjacent packed models through one reusable playback graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const playback = createNeuralGlobePlaybackDecoder(device);
  const lower = {frameIndex: 0, encoded: makeNeuralGlobeBiasSlice(-1, 2, 0)};
  const upper = {frameIndex: 1, encoded: makeNeuralGlobeBiasSlice(4, -2, 1)};
  const laterLower = {frameIndex: 3, encoded: makeNeuralGlobeBiasSlice(5, 1, 1151)};
  const laterUpper = {frameIndex: 4, encoded: makeNeuralGlobeBiasSlice(-3, 3)};
  const allocations = vi.spyOn(device, 'createBuffer');

  try {
    expect(playback.getCompiledGraphs()).toEqual([]);
    const initialDecode = playback.decode(lower, upper, 0.25);
    await expect(playback.decode(lower, upper, 0.75)).rejects.toThrow(
      'neural-globe-playback decode allows at most one request in flight'
    );
    await initialDecode;
    const [graph] = playback.getCompiledGraphs();
    expect(graph.id).toBe('neural-globe-playback-decode');

    const truncatedUpper = {
      ...upper,
      encoded: {...upper.encoded, validity: upper.encoded.validity.slice(0, -1)}
    };
    const inputBuffers = allocations.mock.results.flatMap(result =>
      result.type === 'return' &&
      /^neural-globe-playback-(lower|upper)-(models|validity)$/.test(result.value.id)
        ? [result.value]
        : []
    );
    expect(inputBuffers).toHaveLength(4);
    const inputWrites = inputBuffers.map(buffer => vi.spyOn(buffer, 'write'));
    try {
      await expect(playback.decode(lower, truncatedUpper, 0.75)).rejects.toThrow(
        'neural-globe-playback upper.encoded.validity must have 36 rows'
      );
      for (const write of inputWrites) expect(write).not.toHaveBeenCalled();
    } finally {
      for (const write of inputWrites) write.mockRestore();
    }

    for (const [first, second, position] of [
      [lower, upper, 0.25],
      [lower, upper, 0],
      [lower, upper, 1],
      [lower, upper, 1 - 1e-8],
      [laterLower, laterUpper, 3.75],
      [laterLower, laterUpper, 4]
    ] as const) {
      const frame = await playback.decode(first, second, position);
      if (!frame) throw new Error('Expected a completed playback decode');
      const effectivePosition = Math.fround(position);
      expect(playback.getCompiledGraphs()[0]).toBe(graph);
      expect(frame.frameIndex).toBe(effectivePosition);
      if (effectivePosition !== position) {
        expect(frame.source).toEqual(createNeuralGlobeSource(effectivePosition));
      }
      expect(frame.encodedByteLength).toBe(372);
      expect(frame.sourceByteLength).toBe(9216);
      expect(frame.decodeMilliseconds).toBeGreaterThanOrEqual(0);
      const upperShare = effectivePosition - first.frameIndex;
      const expectedValidity = new Uint32Array(1152);
      let validCount = 0;
      let squaredError = 0;
      let maximumError = 0;
      for (let cell = 0; cell < 1152; cell++) {
        const row = Math.floor(cell / 48);
        const column = cell % 48;
        const source = getNeuralGlobePlaybackSourceReference(column, row, effectivePosition);
        const expected = decodeNeuralGlobePlaybackReference(
          first.encoded,
          second.encoded,
          upperShare,
          -164.5 + 7 * column,
          69 - 6 * row
        );
        expect(Math.abs(frame.source[cell] - source)).toBeLessThanOrEqual(TOLERANCE);
        if (Number.isNaN(expected)) {
          expect(frame.decoded[cell]).toBeNaN();
          expect(frame.absoluteError[cell]).toBeNaN();
          continue;
        }
        const error = Math.abs(expected - source);
        expectedValidity[cell] = 1;
        validCount++;
        squaredError += error ** 2;
        maximumError = Math.max(maximumError, error);
        expect(Math.abs(frame.decoded[cell] - expected)).toBeLessThanOrEqual(TOLERANCE);
        expect(Math.abs(frame.absoluteError[cell] - error)).toBeLessThanOrEqual(TOLERANCE);
      }
      expect(frame.validity).toEqual(expectedValidity);
      expect(
        Math.abs(frame.rootMeanSquareError - Math.sqrt(squaredError / validCount))
      ).toBeLessThanOrEqual(TOLERANCE);
      expect(Math.abs(frame.maximumAbsoluteError - maximumError)).toBeLessThanOrEqual(TOLERANCE);
    }
  } finally {
    playback.destroy();
    allocations.mockRestore();
  }
  expect(playback.getCompiledGraphs()).toEqual([]);
}, 60_000);
