// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  computeSurfZoneMetricsOnCPU,
  getGPUSurfZoneMetricsParameterValues,
  GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH,
  GPUSurfZoneMetrics,
  type GPUSurfZoneMetricsSettings
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeShoal, makeWaveGrid} from './wave-refraction-fixtures';

it('GPUSurfZoneMetrics matches the CPU reference over a shoal with no-data cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 96;
  const height = 64;
  const cellCount = width * height;
  const grid = makeWaveGrid(width, height, 25);
  // A shoal that rises above the water, so the grid has dry cells and a shoreline.
  const elevation = makeShoal(width, height, 25, 12, -1.5);
  const elevationValidity = new Uint32Array(cellCount).fill(1);
  for (let row = 4; row < 9; row++) {
    for (let column = 70; column < 80; column++) elevationValidity[row * width + column] = 0;
  }
  const unbrokenHeight = new Float32Array(cellCount);
  const direction = new Float32Array(cellCount * 2);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      unbrokenHeight[cell] = 1.2 + 0.6 * Math.sin(column / 9) * Math.cos(row / 7);
      const angle = 0.3 * Math.sin(row / 11) + 0.2 * Math.cos(column / 13);
      direction[cell * 2] = Math.cos(angle);
      direction[cell * 2 + 1] = Math.sin(angle);
    }
  }
  // One cell without waves and one without a direction.
  unbrokenHeight[10 * width + 10] = Number.NaN;
  direction[12 * width * 2 + 24] = 0;
  direction[12 * width * 2 + 25] = 0;
  const settings: GPUSurfZoneMetricsSettings = {period: 11, waterLevel: 0.4};

  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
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
    length: GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH,
    values: getGPUSurfZoneMetricsParameterValues(settings, grid)
  });
  owned.push(parameters.buffer);
  const readbacks = {
    saturation: result(cellCount),
    iribarren: result(cellCount),
    peelAngle: result(cellCount),
    validity: result(cellCount)
  };
  const band: GPURasterBand<'float32'> = {
    id: 'elevation',
    format: 'float32',
    validity: importGraphBuffer(
      graph,
      'elevation-validity',
      input(elevationValidity),
      'uint32',
      cellCount
    ),
    storage: {
      kind: 'buffer',
      values: importGraphBuffer(graph, 'elevation', input(elevation), 'float32', cellCount)
    }
  };
  new GPUSurfZoneMetrics({
    grid,
    elevation: band,
    unbrokenHeight: importGraphBuffer(
      graph,
      'unbroken',
      input(unbrokenHeight),
      'float32',
      cellCount
    ),
    direction: importGraphBuffer(graph, 'direction', input(direction), 'float32x2', cellCount),
    parameters: parameters.importToGraph(graph),
    output: {
      saturation: importGraphBuffer(
        graph,
        'saturation',
        readbacks.saturation,
        'float32',
        cellCount
      ),
      iribarren: importGraphBuffer(graph, 'iribarren', readbacks.iribarren, 'float32', cellCount),
      peelAngle: importGraphBuffer(graph, 'peel', readbacks.peelAngle, 'float32', cellCount),
      validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', cellCount)
    }
  }).addToGraph(graph);
  const compiled = graph.compile();
  try {
    const expected = computeSurfZoneMetricsOnCPU({
      grid,
      elevation,
      elevationValidity,
      unbrokenHeight,
      direction,
      settings
    });
    const compare = async () => {
      submitGraph(device, compiled);
      const [saturation, iribarren, peelAngle, validity] = await Promise.all([
        readFloat32(readbacks.saturation),
        readFloat32(readbacks.iribarren),
        readFloat32(readbacks.peelAngle),
        readUint32(readbacks.validity)
      ]);
      return {saturation, iribarren, peelAngle, validity};
    };
    const actual = await compare();
    expect(actual.validity).toEqual(Array.from(expected.validity));
    expect(expected.validity.includes(0)).toBe(true);
    let defined = 0;
    for (let cell = 0; cell < cellCount; cell++) {
      const scale = Math.max(Math.abs(expected.saturation[cell]), 1);
      expect(Math.abs(actual.saturation[cell] - expected.saturation[cell]) / scale).toBeLessThan(
        1e-5
      );
      const numberScale = Math.max(Math.abs(expected.iribarren[cell]), 1e-2);
      expect(
        Math.abs(actual.iribarren[cell] - expected.iribarren[cell]) / numberScale
      ).toBeLessThan(2e-3);
      expect(Number.isNaN(actual.peelAngle[cell])).toBe(Number.isNaN(expected.peelAngle[cell]));
      if (Number.isNaN(expected.peelAngle[cell])) continue;
      defined++;
      // The angle between a crest and a contour lies in a quarter turn.
      expect(actual.peelAngle[cell]).toBeGreaterThanOrEqual(0);
      expect(actual.peelAngle[cell]).toBeLessThanOrEqual(Math.PI / 2 + 1e-6);
      // acos is ill-conditioned at 0 and float32 differences of nearly equal elevations lose
      // digits where the bed is flat: compare cosines, which are well conditioned everywhere.
      expect(
        Math.abs(Math.cos(actual.peelAngle[cell]) - Math.cos(expected.peelAngle[cell]))
      ).toBeLessThan(2e-2);
      // Away from 0 the angle itself is well conditioned and is compared directly.
      if (expected.peelAngle[cell] > 0.3) {
        expect(Math.abs(actual.peelAngle[cell] - expected.peelAngle[cell])).toBeLessThan(0.07);
      }
    }
    expect(defined).toBeGreaterThan(0.8 * cellCount);
    expect(Number.isNaN(actual.peelAngle[12 * width + 12])).toBe(true);

    // Replay at another water level through the same compiled graph.
    const replaySettings = {...settings, waterLevel: -0.6, period: 16};
    parameters.write(getGPUSurfZoneMetricsParameterValues(replaySettings, grid));
    const replay = await compare();
    const replayExpected = computeSurfZoneMetricsOnCPU({
      grid,
      elevation,
      elevationValidity,
      unbrokenHeight,
      direction,
      settings: replaySettings
    });
    expect(replay.validity).toEqual(Array.from(replayExpected.validity));
    for (let cell = 0; cell < cellCount; cell += 7) {
      const scale = Math.max(Math.abs(replayExpected.saturation[cell]), 1);
      expect(
        Math.abs(replay.saturation[cell] - replayExpected.saturation[cell]) / scale
      ).toBeLessThan(1e-5);
    }
  } finally {
    compiled.destroy();
    for (const buffer of owned) buffer.destroy();
  }
});
