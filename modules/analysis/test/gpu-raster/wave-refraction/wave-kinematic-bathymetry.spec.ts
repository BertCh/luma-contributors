// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  computeWaveKinematicBathymetryOnCPU,
  getGPUWaveKinematicBathymetryParameterValues,
  GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH,
  GPUWaveKinematicBathymetry,
  type GPUWaveKinematicBathymetrySettings
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeWaveGrid, makeWaveImagePair} from './wave-refraction-fixtures';

it('GPUWaveKinematicBathymetry matches the CPU reference over a sloping bed with no-data pixels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 250;
  const height = 131;
  const pixelSize = 10;
  const windowSize = 48;
  const windowStride = 20;
  const grid = makeWaveGrid(width, height, pixelSize);
  // Waves travel east-south-east up a bed that shoals from 17 m to 3 m along their path.
  const getDepthAt = (distance: number) => 10 - (distance / (width * pixelSize)) * 14;
  const images = makeWaveImagePair({
    width,
    height,
    pixelSize,
    period: 11,
    travel: [Math.cos(0.3), Math.sin(0.3)],
    timeLag: 1.005,
    getDepth: getDepthAt,
    noise: 0.1
  });
  // A block of land in the first image and one missing pixel in the second.
  for (let row = 20; row < 70; row++) {
    for (let column = 150; column < 190; column++) images.first[row * width + column] = Number.NaN;
  }
  images.second[100 * width + 30] = Number.NaN;
  const settings: GPUWaveKinematicBathymetrySettings = {timeLag: 1.005, windowSize};

  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  };
  const result = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return buffer;
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH,
    values: getGPUWaveKinematicBathymetryParameterValues(settings, grid)
  });
  owned.push(parameters.buffer);
  const expected = computeWaveKinematicBathymetryOnCPU({grid, ...images, windowStride, settings});
  const windowCount = expected.validity.length;
  expect([expected.grid.width, expected.grid.height]).toEqual([11, 5]);
  const readbacks = {
    depth: result(windowCount),
    wavelength: result(windowCount),
    celerity: result(windowCount),
    direction: result(windowCount * 2),
    quality: result(windowCount),
    validity: result(windowCount)
  };
  const contributor = new GPUWaveKinematicBathymetry({
    grid,
    first: importGraphBuffer(graph, 'first', input(images.first), 'float32', width * height),
    second: importGraphBuffer(graph, 'second', input(images.second), 'float32', width * height),
    windowSize,
    windowStride,
    parameters: parameters.importToGraph(graph),
    output: {
      depth: importGraphBuffer(graph, 'depth', readbacks.depth, 'float32', windowCount),
      wavelength: importGraphBuffer(
        graph,
        'wavelength',
        readbacks.wavelength,
        'float32',
        windowCount
      ),
      celerity: importGraphBuffer(graph, 'celerity', readbacks.celerity, 'float32', windowCount),
      direction: importGraphBuffer(
        graph,
        'direction',
        readbacks.direction,
        'float32x2',
        windowCount
      ),
      quality: importGraphBuffer(graph, 'quality', readbacks.quality, 'float32', windowCount),
      validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', windowCount)
    }
  });
  expect(contributor.windowGrid).toEqual(expected.grid);
  contributor.addToGraph(graph);
  const compiled = graph.compile();
  try {
    const run = async () => {
      submitGraph(device, compiled);
      const [depth, wavelength, celerity, direction, quality, validity] = await Promise.all([
        readFloat32(readbacks.depth),
        readFloat32(readbacks.wavelength),
        readFloat32(readbacks.celerity),
        readFloat32(readbacks.direction),
        readFloat32(readbacks.quality),
        readUint32(readbacks.validity)
      ]);
      return {depth, wavelength, celerity, direction, quality, validity};
    };
    const compare = (
      actual: Awaited<ReturnType<typeof run>>,
      reference: typeof expected
    ): number => {
      expect(actual.validity).toEqual(Array.from(reference.validity));
      let resolved = 0;
      for (let windowIndex = 0; windowIndex < windowCount; windowIndex++) {
        const label = `window ${windowIndex}`;
        expect(
          Math.abs(actual.quality[windowIndex] - reference.quality[windowIndex]),
          label
        ).toBeLessThan(2e-3);
        expect(Number.isNaN(actual.depth[windowIndex]), label).toBe(
          Number.isNaN(reference.depth[windowIndex])
        );
        const wavelength = reference.wavelength[windowIndex];
        expect(
          Math.abs(actual.wavelength[windowIndex] - wavelength) / Math.max(wavelength, 1),
          label
        ).toBeLessThan(2e-3);
        expect(
          Math.abs(actual.celerity[windowIndex] - reference.celerity[windowIndex]),
          label
        ).toBeLessThan(0.02);
        for (const axis of [0, 1]) {
          expect(
            Math.abs(
              actual.direction[windowIndex * 2 + axis] - reference.direction[windowIndex * 2 + axis]
            ),
            label
          ).toBeLessThan(5e-3);
        }
        if (reference.validity[windowIndex] === 0) continue;
        resolved++;
        expect(
          Math.abs(actual.depth[windowIndex] - reference.depth[windowIndex]) /
            reference.depth[windowIndex],
          label
        ).toBeLessThan(0.01);
      }
      return resolved;
    };
    const resolved = compare(await run(), expected);
    // Windows over the land block fail the valid-fraction threshold; most of the rest resolve.
    expect(resolved).toBeGreaterThan(30);
    expect(expected.quality.filter(value => value === 0).length).toBeGreaterThan(3);
    // The estimate itself follows the bed where the waves feel it.
    for (let windowIndex = 0; windowIndex < windowCount; windowIndex++) {
      if (expected.validity[windowIndex] === 0) continue;
      const column = (windowIndex % 11) * windowStride + windowSize / 2 - width / 2;
      const row = Math.floor(windowIndex / 11) * windowStride + windowSize / 2 - height / 2;
      const depth = getDepthAt((column * Math.cos(0.3) + row * Math.sin(0.3)) * pixelSize);
      if (depth < 12)
        expect(Math.abs(expected.depth[windowIndex] - depth) / depth).toBeLessThan(0.15);
    }

    // Replay with a longer lag and stricter thresholds through the same compiled graph.
    const replaySettings: GPUWaveKinematicBathymetrySettings = {
      timeLag: 1.3,
      windowSize,
      minimumQuality: 0.3,
      minimumValidFraction: 0.5,
      maximumCelerityRatio: 0.7,
      maximumWavelength: 200
    };
    parameters.write(getGPUWaveKinematicBathymetryParameterValues(replaySettings, grid));
    const replayExpected = computeWaveKinematicBathymetryOnCPU({
      grid,
      ...images,
      windowStride,
      settings: replaySettings
    });
    compare(await run(), replayExpected);
    expect(Array.from(replayExpected.validity)).not.toEqual(Array.from(expected.validity));
  } finally {
    compiled.destroy();
    for (const buffer of owned) buffer.destroy();
  }
});

it('GPUWaveKinematicBathymetry reads waves on a bright level and honours a validity mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const size = 64;
  const grid = makeWaveGrid(size, size, 1);
  // A wave of a quarter unit, eight pixels long, on a level of a million, moved one row. Summed
  // as it stands, the level uses up the float32 digits the wave needs.
  const first = new Float32Array(size * size);
  const second = new Float32Array(size * size);
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < size; column++) {
      first[row * size + column] = 1e6 + 0.25 * Math.cos((2 * Math.PI * row) / 8);
      second[row * size + column] = 1e6 + 0.25 * Math.cos((2 * Math.PI * (row - 1)) / 8);
    }
  }
  const settings: GPUWaveKinematicBathymetrySettings = {
    timeLag: 0.4,
    windowSize: size,
    minimumWavelength: 4,
    maximumWavelength: 16
  };
  const run = async (secondValidity?: Uint32Array) => {
    const graph = new GPUCommandGraph(device);
    const owned: Buffer[] = [];
    const keep = (buffer: Buffer) => {
      owned.push(buffer);
      return buffer;
    };
    const parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH,
      values: getGPUWaveKinematicBathymetryParameterValues(settings, grid)
    });
    owned.push(parameters.buffer);
    const readbacks = {
      depth: keep(createOutputBuffer(device, 1)),
      wavelength: keep(createOutputBuffer(device, 1)),
      quality: keep(createOutputBuffer(device, 1)),
      validity: keep(createOutputBuffer(device, 1))
    };
    new GPUWaveKinematicBathymetry({
      grid,
      first: importGraphBuffer(
        graph,
        'first',
        keep(createInputBuffer(device, first)),
        'float32',
        size * size
      ),
      second: importGraphBuffer(
        graph,
        'second',
        keep(createInputBuffer(device, second)),
        'float32',
        size * size
      ),
      secondValidity: secondValidity
        ? importGraphBuffer(
            graph,
            'second-validity',
            keep(createInputBuffer(device, secondValidity)),
            'uint32',
            size * size
          )
        : undefined,
      windowSize: size,
      windowStride: size,
      directionCount: 3,
      wavelengthCount: 3,
      parameters: parameters.importToGraph(graph),
      output: {
        depth: importGraphBuffer(graph, 'depth', readbacks.depth, 'float32', 1),
        wavelength: importGraphBuffer(graph, 'wavelength', readbacks.wavelength, 'float32', 1),
        quality: importGraphBuffer(graph, 'quality', readbacks.quality, 'float32', 1),
        validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', 1)
      }
    }).addToGraph(graph);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const [[depth], [wavelength], [quality], [validity]] = await Promise.all([
        readFloat32(readbacks.depth),
        readFloat32(readbacks.wavelength),
        readFloat32(readbacks.quality),
        readUint32(readbacks.validity)
      ]);
      return {depth, wavelength, quality, validity};
    } finally {
      compiled.destroy();
      for (const buffer of owned) buffer.destroy();
    }
  };
  const expected = computeWaveKinematicBathymetryOnCPU({
    grid,
    first,
    second,
    windowStride: size,
    directionCount: 3,
    wavelengthCount: 3,
    settings
  });
  expect(expected.quality[0]).toBeGreaterThan(0.95);
  const actual = await run();
  expect(actual.quality).toBeGreaterThan(0.95);
  expect(Math.abs(actual.quality - expected.quality[0])).toBeLessThan(0.02);
  expect(actual.wavelength).toBeCloseTo(8, 1);
  expect(actual.validity).toBe(expected.validity[0]);
  if (expected.validity[0] === 1) {
    expect(Math.abs(actual.depth - expected.depth[0]) / expected.depth[0]).toBeLessThan(0.05);
  }
  // Every pixel of the second image holds a finite value that its mask says is not data.
  const masked = await run(new Uint32Array(size * size));
  expect(masked.quality).toBe(0);
  expect(masked.validity).toBe(0);
  expect(masked.wavelength).toBe(0);
});
