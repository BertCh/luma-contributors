// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainNoisePropagation,
  getGPUTerrainNoisePropagationParameterValues
} from '../../../src/gpu-terrain/noise-propagation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTerrainAreaNoise,
  makeFlatAreaNoiseInput,
  makeScreenedAreaNoiseInput,
  makeSingleElementNoiseInput,
  type TerrainAreaNoiseInput
} from './terrain-area-noise-oracle';
import {makeSpectra} from './terrain-noise-oracle';

function createFixture(device: Device, initial: TerrainAreaNoiseInput, areaMode = true) {
  const grid = makeGPURasterMetadata(initial);
  const cellCount = grid.width * grid.height;
  const sourceCount = initial.sourcePositions.length / 3;
  const graph = new GPUCommandGraph(device, {id: 'terrain-area-noise-test'});
  const buffers: Buffer[] = [];
  const createInput = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const createOutput = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  try {
    const elevation = createInput(initial.elevation);
    const allValid = new Uint32Array(cellCount).fill(1);
    const barrier = initial.barrierHeight ? createInput(initial.barrierHeight) : undefined;
    const barrierMask = barrier ? createInput(initial.barrierValidity ?? allValid) : undefined;
    const positions = createInput(initial.sourcePositions);
    const spectra = createInput(initial.sourceSoundPowerLevels);
    const parameters = createInput(getGPUTerrainNoisePropagationParameterValues(initial, grid));
    const levels = createOutput(cellCount);
    const validity = createOutput(cellCount);
    const outOfRange = createOutput(cellCount);
    const complete = createOutput(1);
    const approximation = createOutput(1);
    // The small fixtures share one buffer across the separate weight-read and count-write passes.
    const countByteOffset = 256;
    const countWordOffset = countByteOffset / Uint32Array.BYTES_PER_ELEMENT;
    const areaBuffer = areaMode ? createOutput(countWordOffset + 1) : undefined;
    const areaHandle = areaBuffer
      ? graph.importBuffer(
          {id: 'area', byteLength: areaBuffer.byteLength, usage: areaBuffer.usage},
          areaBuffer
        )
      : undefined;
    const sourceAreaWeights =
      areaHandle && graph.createDataView(areaHandle, {format: 'float32', length: sourceCount});
    const unresolvedCount =
      areaHandle &&
      graph.createDataView(areaHandle, {format: 'uint32', length: 1, byteOffset: countByteOffset});

    graph.add(
      new GPUTerrainNoisePropagation({
        grid,
        elevation: makeGPURasterBand(
          importGraphBuffer(graph, 'elevation', elevation, 'float32'),
          grid
        ),
        barrierHeight:
          barrier && barrierMask
            ? makeGPURasterBand(importGraphBuffer(graph, 'barrier', barrier, 'float32'), grid, {
                validity: importGraphBuffer(graph, 'barrier-validity', barrierMask, 'uint32')
              })
            : undefined,
        sourcePositions: importGraphBuffer(graph, 'positions', positions, 'float32x3', sourceCount),
        sourceSoundPowerLevels: importGraphBuffer(graph, 'spectra', spectra, 'float32'),
        sourceAreaWeights,
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32'),
        maximumProfileSamples: initial.maximumProfileSamples,
        output: {
          soundPressureLevel: importGraphBuffer(graph, 'levels', levels, 'float32'),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          outOfRange: importGraphBuffer(graph, 'out-of-range', outOfRange, 'uint32'),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32'),
            ...(unresolvedCount ? {unresolvedCount} : {})
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run(frame: TerrainAreaNoiseInput) {
        elevation.write(frame.elevation);
        areaBuffer?.write(frame.sourceAreaWeights);
        spectra.write(frame.sourceSoundPowerLevels);
        barrierMask?.write(frame.barrierValidity ?? allValid);
        submitGraph(device, compiled, undefined);
        return {
          levels: await readFloat32(levels),
          levelWords: await readUint32(levels),
          validity: await readUint32(validity),
          complete: await readUint32(complete),
          approximation: await readUint32(approximation),
          outOfRange: await readUint32(outOfRange),
          unresolvedCount: areaBuffer ? (await readUint32(areaBuffer))[countWordOffset] : undefined
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

async function compare(fixture: ReturnType<typeof createFixture>, frame: TerrainAreaNoiseInput) {
  const result = await fixture.run(frame);
  const expected = computeTerrainAreaNoise(frame);
  expect(result.levels).toHaveLength(expected.levels.length);
  expect(result.validity).toEqual(expected.validity);
  expect(result.complete).toEqual([Number(expected.validity.every(Boolean))]);
  expect(result.approximation).toEqual([1]);
  expect(result.unresolvedCount).toBe(expected.unresolvedCount);
  for (const [receiver, level] of expected.levels.entries()) {
    if (Number.isNaN(level)) {
      expect(result.levels[receiver], `receiver ${receiver}`).toBeNaN();
    } else if (level === -Infinity) {
      expect(result.levels[receiver], `receiver ${receiver}`).toBe(-Infinity);
    } else {
      // Absolute dB tolerance includes float32 geometry and the segmented energy sum.
      expect(Math.abs(result.levels[receiver] - level), `receiver ${receiver}`).toBeLessThan(0.003);
    }
  }
  return result;
}

it('preserves unit-area point words and integrates split and doubled equal-distance areas', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeFlatAreaNoiseInput();
  const one = {
    ...input,
    sourcePositions: input.sourcePositions.subarray(0, 3),
    sourceSoundPowerLevels: input.sourceSoundPowerLevels.subarray(0, 8),
    sourceAreaWeights: Float32Array.of(1)
  };
  const pointFixture = createFixture(device, one, false);
  try {
    const areaFixture = createFixture(device, one);
    try {
      const point = await pointFixture.run(one);
      const area = await compare(areaFixture, one);
      expect(area.levelWords).toEqual(point.levelWords);
      expect(area.validity).toEqual(point.validity);
      expect(area.complete).toEqual(point.complete);
      expect(area.approximation).toEqual(point.approximation);
      expect(area.outOfRange).toEqual(point.outOfRange);
    } finally {
      areaFixture.destroy();
    }
  } finally {
    pointFixture.destroy();
  }

  const splitFixture = createFixture(device, input);
  try {
    const split = await compare(splitFixture, input);
    expect(split.levels[1]).toBeCloseTo(72, 2);
    const doubled = await compare(splitFixture, {
      ...input,
      sourceAreaWeights: Float32Array.of(0.5, 1.5)
    });
    expect(doubled.levels[1] - split.levels[1]).toBeCloseTo(10 * Math.log10(2), 2);
  } finally {
    splitFixture.destroy();
  }
});

it('screens each element separately and rewrites invalid-path diagnostics on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeScreenedAreaNoiseInput();
  const fixture = createFixture(device, input);
  try {
    const resolved = await compare(fixture, input);
    expect(resolved.outOfRange).toEqual([1, 1, 0, 1, 1]);

    // At receiver 0 only the coincident, 1 kHz left element remains audible.
    // The now silent 2 kHz right element is 1,600 m away.
    const nearOnly = await compare(fixture, {
      ...input,
      sourceSoundPowerLevels: makeSpectra({1000: 100}, {})
    });
    expect(nearOnly.levels[0]).toBeCloseTo(92 + 10 * Math.log10(0.25), 3);
    expect(nearOnly.outOfRange[0]).toBe(0);
    expect(nearOnly.unresolvedCount).toBe(0);

    const maskedInput = {...input, barrierValidity: Uint32Array.of(1, 0, 1, 1, 1)};
    const masked = await compare(fixture, maskedInput);
    expect(masked.unresolvedCount).toBe(4);
    expect(masked.outOfRange).toEqual([0, 1, 0, 0, 0]);

    const combined = await compare(fixture, {
      ...maskedInput,
      sourceAreaWeights: Float32Array.of(0.25, NaN)
    });
    expect(combined.unresolvedCount).toBe(8);
    expect(combined.outOfRange).toEqual([0, 0, 0, 0, 0]);

    const silentInput = {...input, sourceSoundPowerLevels: makeSpectra({}, {})};
    for (const invalidWeight of [0, -1, Infinity, 2 ** -149]) {
      const invalid = await compare(fixture, {
        ...silentInput,
        sourceAreaWeights: Float32Array.of(invalidWeight, 0.75)
      });
      expect(invalid.unresolvedCount).toBe(5);
    }
    const silent = await compare(fixture, silentInput);
    expect(silent.levels).toEqual(new Array(5).fill(-Infinity));
    expect(silent.outOfRange).toEqual([0, 0, 0, 0, 0]);
    expect(await compare(fixture, input)).toEqual(resolved);
  } finally {
    fixture.destroy();
  }
});

it('preserves the point-source edge choice for area elements in both screening routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeSingleElementNoiseInput(
    Float32Array.of(0, 2, 2 + 2 ** -18, 2 + 2 ** -17, 0, 0, 0)
  );
  // Consecutive near-ties retain column 1 in the terrain-only walk. The barrier route
  // compares with the final maximum at column 3, so its greatest eligible excess is at column 2.
  const terrainOnlyExcess = Math.hypot(10, 1) + Math.hypot(50, 1) - 60;
  const secondClearance = 1 + 2 ** -18;
  const zeroBarrierExcess = Math.hypot(20, secondClearance) + Math.hypot(40, secondClearance) - 60;
  for (const {frame, excess} of [
    {frame: input, excess: terrainOnlyExcess},
    {frame: {...input, barrierHeight: new Float32Array(7)}, excess: zeroBarrierExcess}
  ]) {
    const expected = 89 - 20 * Math.log10(60) - 10 * Math.log10(3 + (20000 / 340) * excess);
    const point = createFixture(device, frame, false);
    try {
      const pointResult = await point.run(frame);
      expect(pointResult.levels[6]).toBeCloseTo(expected, 3);
      expect(pointResult.validity[6]).toBe(1);
      const area = createFixture(device, frame);
      try {
        const areaResult = await compare(area, frame);
        expect(areaResult.levelWords).toEqual(pointResult.levelWords);
        expect(areaResult.unresolvedCount).toBe(0);
      } finally {
        area.destroy();
      }
    } finally {
      point.destroy();
    }
  }
});

it('treats a grazing terrain ridge below the roundoff bound as unscreened', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeSingleElementNoiseInput(Float32Array.of(0, 1 + 2 ** -23, 0));
  const fixture = createFixture(device, input);
  try {
    const grazing = await compare(fixture, input);
    expect(grazing.levels[2]).toBeCloseTo(92 - 20 * Math.log10(20), 3);
    const clearance = 2 ** -12;
    const excess = 2 * Math.hypot(10, clearance) - 20;
    const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
    const screened = await compare(fixture, {
      ...input,
      elevation: Float32Array.of(0, 1 + clearance, 0)
    });
    expect(screened.levels[2]).toBeCloseTo(89 - 20 * Math.log10(20) - diffraction, 3);
  } finally {
    fixture.destroy();
  }
});
