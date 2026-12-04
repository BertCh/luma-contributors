// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {getNeuralGlobeSample} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-field';
import {
  createNeuralGlobeFrames,
  type NeuralGlobeFrame
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-stream';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {encodeNeuralGlobeReference} from './neural-globe-encode-reference';
import {decodeNeuralGlobeReference} from './neural-globe-reference';

function expectNear(actual: number | null | undefined, expected: number, tolerance: number) {
  expect(typeof actual === 'number' && Number.isFinite(actual)).toBe(true);
  expect(Math.abs(Number(actual) - expected)).toBeLessThanOrEqual(tolerance);
}

function checkFrame(frame: NeuralGlobeFrame) {
  // Two 12-byte models, 36 four-byte mask words and nine four-byte shared controls/basis values.
  expect(frame.encodedByteLength).toBe(204);
  expect(frame.sourceByteLength).toBe(4608);
  expect(frame.encoded.validity).toEqual(new Uint32Array(36).fill(0xffffffff));
  expect(frame.validity).toEqual(new Uint32Array(1152).fill(1));
  expect(Number.isFinite(frame.decodeMilliseconds)).toBe(true);
  expect(frame.decodeMilliseconds).toBeGreaterThanOrEqual(0);
  expect(frame.iterationCount).toBeGreaterThan(0);
  expect(frame.iterationCount).toBeLessThanOrEqual(16);
  expect(frame.maximumAbsoluteError).toBeGreaterThan(0);

  const tolerance = 0.00002; // Float32 phase, trigonometry, blend and error reduction versus float64.
  let squaredError = 0;
  let maximumError = 0;
  for (let row = 0; row < 24; row++) {
    for (let column = 0; column < 48; column++) {
      const longitude = -164.5 + 7 * column;
      const latitude = 69 - 6 * row;
      const index = row * 48 + column;
      const expected = decodeNeuralGlobeReference(frame.encoded, longitude, latitude);
      const error = Math.abs(expected - frame.source[index]);
      expectNear(frame.decoded[index], expected, tolerance);
      expectNear(frame.absoluteError[index], error, tolerance);
      squaredError += error ** 2;
      maximumError = Math.max(maximumError, error);
    }
  }
  expectNear(frame.rootMeanSquareError, Math.sqrt(squaredError / 1152), tolerance);
  expectNear(frame.maximumAbsoluteError, maximumError, tolerance);

  // The hover lookup must select the same decoded sample on each side of the seam, at the halo
  // ends and at asymmetric latitudes. A separate render spec reads pixels from the scene's layer.
  for (const longitude of [-24.5, -17.5, -3.5, 3.5, 17.5, 24.5]) {
    for (const latitude of [69, 3, -45]) {
      const displayed = getNeuralGlobeSample(frame, [longitude, latitude]);
      expect(displayed?.center).toEqual([longitude, latitude]);
      const expected = decodeNeuralGlobeReference(frame.encoded, longitude, latitude);
      expectNear(displayed?.decoded, expected, tolerance);
      expectNear(
        displayed?.absoluteError,
        Math.abs(expected - (displayed?.source ?? NaN)),
        tolerance
      );
    }
  }
}

it('streams complete, deterministic codec frames and decodes their display cells across the seam', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frames: NeuralGlobeFrame[] = [];
  const stream = createNeuralGlobeFrames(device, {frameCount: 3});
  const inventories: ReturnType<typeof stream.getCompiledGraphs>[] = [];
  expect(stream.getCompiledGraphs()).toEqual([]);
  for await (const frame of stream) {
    checkFrame(frame);
    frames.push(frame);
    inventories.push(stream.getCompiledGraphs());
  }
  expect(frames.map(frame => frame.frameIndex)).toEqual([0, 1, 2]);
  expect(inventories.map(graphs => graphs.map(graph => graph.id))).toEqual([
    ['neural-globe-decode', 'neural-globe-cold'],
    ['neural-globe-decode', 'neural-globe-warm'],
    ['neural-globe-decode', 'neural-globe-warm']
  ]);
  expect(inventories[0][0]).toBe(inventories[1][0]);
  expect(inventories[1][1]).toBe(inventories[2][1]);
  expect(stream.getCompiledGraphs()).toEqual([]);
  expect(frames[1].source).not.toEqual(frames[0].source);
  expect(frames[1].encoded.models).not.toEqual(frames[0].encoded.models);
  expect(frames[2].encoded.models).not.toEqual(frames[1].encoded.models);

  const repeatedIndices: number[] = [];
  for await (const repeat of createNeuralGlobeFrames(device, {frameCount: 3})) {
    repeatedIndices.push(repeat.frameIndex);
    const original = frames[repeat.frameIndex];
    expect(repeat.encoded.models).toEqual(original.encoded.models);
    expect(repeat.encoded.validity).toEqual(original.encoded.validity);
  }
  expect(repeatedIndices).toEqual([0, 1, 2]);
  const coldIndices: number[] = [];
  for await (const cold of createNeuralGlobeFrames(device, {startFrameIndex: 1, frameCount: 1})) {
    coldIndices.push(cold.frameIndex);
    // Same source and fit budget, different predecessor. A cold replay for every frame cannot pass.
    expect(cold.source).toEqual(frames[1].source);
    expect(cold.encoded.models).not.toEqual(frames[1].encoded.models);
  }
  expect(coldIndices).toEqual([1]);

  const fromPrevious = await encodeNeuralGlobeReference(
    device,
    frames[2].source,
    frames[1].encoded.models
  );
  const fromStale = await encodeNeuralGlobeReference(
    device,
    frames[2].source,
    frames[0].encoded.models
  );
  expect(fromPrevious).not.toEqual(fromStale);
  expect(frames[2].encoded.models).toEqual(fromPrevious);
}, 150_000);

it('closes a suspended frame iterator on abort without another next call', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  const allocations = vi.spyOn(device, 'createBuffer');
  const compilations = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  const frames = createNeuralGlobeFrames(device, {signal: controller.signal, frameCount: 2});
  try {
    const first = await frames.next();
    if (first.done) throw new Error('Expected a frame before abort');
    expect(first.value.frameIndex).toBe(0);
    const owned = allocations.mock.results.flatMap(result =>
      result.type === 'return' && result.value.id === 'neural-globe-source' ? [result.value] : []
    );
    expect(owned).toHaveLength(1);
    const bufferDestruction = vi.spyOn(owned[0], 'destroy');
    const compiled = await Promise.all(
      compilations.mock.results.flatMap(result => (result.type === 'return' ? [result.value] : []))
    );
    expect(compiled.map(graph => graph.id)).toEqual(['neural-globe-decode', 'neural-globe-cold']);
    const graphDestructions = compiled.map(graph => vi.spyOn(graph, 'destroy'));
    controller.abort();
    // Inspect destruction before asking for another frame, which could itself close a leaky iterator.
    await expect.poll(() => bufferDestruction.mock.calls.length).toBe(1);
    for (const destruction of graphDestructions) expect(destruction).toHaveBeenCalledOnce();
    expect(frames.getCompiledGraphs()).toEqual([]);
    expect(await frames.next()).toEqual({done: true, value: undefined});
  } finally {
    await frames.return(undefined);
    compilations.mockRestore();
    allocations.mockRestore();
  }
}, 60_000);
