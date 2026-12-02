// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainRadioCoverageParameterValues,
  GPUTerrainRadioCoverage,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
  type GPUTerrainRadioCoverageSettings
} from '../../../src/gpu-terrain/radio-coverage';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTerrainRadioCoverage,
  makeRadioGrid,
  type TerrainRadioOracleInput
} from './terrain-radio-oracle';

type RadioScene = Omit<
  TerrainRadioOracleInput,
  'elevation' | 'elevationValidity' | 'transmitterPositions' | 'transmitterSignals'
> & {
  elevation: Float32Array;
  elevationValidity?: Uint32Array;
  transmitterPositions: Float32Array;
  transmitterSignals: Float32Array;
};
type Replay = {
  settings?: GPUTerrainRadioCoverageSettings;
  signals?: Float32Array;
};
type Readback = {
  receivedPower: number[];
  lineOfSight: number[];
  bestServerIndex: number[];
  validity: number[];
  complete: number;
  approximation: number;
};

async function runRadioCoverage(
  device: Device,
  scene: RadioScene,
  replays: readonly Replay[] = []
) {
  const {grid} = scene;
  const cellCount = grid.width * grid.height;
  const transmitterCount = scene.transmitterPositions.length / 3;
  const graph = new GPUCommandGraph(device, {id: 'radio-coverage-test'});
  const owned: Buffer[] = [];
  const own = (buffer: Buffer) => {
    owned.push(buffer);
    return buffer;
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'radio-settings',
    format: 'float32',
    length: GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
    values: getGPUTerrainRadioCoverageParameterValues(scene.settings ?? {}, grid)
  });
  try {
    const elevation = own(createInputBuffer(device, scene.elevation));
    const elevationValidity = scene.elevationValidity
      ? own(createInputBuffer(device, scene.elevationValidity))
      : undefined;
    const positions = own(createInputBuffer(device, scene.transmitterPositions));
    const signals = own(createInputBuffer(device, scene.transmitterSignals));
    const receivedPower = own(createOutputBuffer(device, cellCount));
    const bestServerIndex = own(createOutputBuffer(device, cellCount));
    const lineOfSight = own(createOutputBuffer(device, cellCount));
    const validity = own(createOutputBuffer(device, cellCount));
    const complete = own(createOutputBuffer(device, 1));
    const approximation = own(createOutputBuffer(device, 1));
    graph.add(
      new GPUTerrainRadioCoverage({
        grid,
        cellSizeMode: scene.settings?.cellSizeMode,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'elevation', elevation, 'float32', cellCount)
          },
          validity: elevationValidity
            ? importGraphBuffer(graph, 'dem-validity', elevationValidity, 'uint32', cellCount)
            : undefined
        },
        transmitterPositions: importGraphBuffer(
          graph,
          'positions',
          positions,
          'float32x3',
          transmitterCount
        ),
        transmitterSignals: importGraphBuffer(
          graph,
          'signals',
          signals,
          'float32x2',
          transmitterCount
        ),
        parameters: parameters.importToGraph(graph),
        maximumProfileSamples: scene.maximumProfileSamples,
        diffractionMethod: scene.diffractionMethod,
        aggregation: scene.aggregation,
        output: {
          receivedPower: importGraphBuffer(
            graph,
            'received-power',
            receivedPower,
            'float32',
            cellCount
          ),
          bestServerIndex: importGraphBuffer(
            graph,
            'best-server',
            bestServerIndex,
            'uint32',
            cellCount
          ),
          lineOfSight: importGraphBuffer(graph, 'line-of-sight', lineOfSight, 'uint32', cellCount),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', cellCount),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const results: Readback[] = [];
      for (const replay of [{}, ...replays]) {
        if (replay.settings) {
          parameters.write(getGPUTerrainRadioCoverageParameterValues(replay.settings, grid));
        }
        if (replay.signals) signals.write(replay.signals);
        submitGraph(device, compiled, undefined);
        const [power, servers, visibility, valid, completion, approximated] = await Promise.all([
          readFloat32(receivedPower, cellCount),
          readUint32(bestServerIndex, cellCount),
          readUint32(lineOfSight, cellCount),
          readUint32(validity, cellCount),
          readUint32(complete, 1),
          readUint32(approximation, 1)
        ]);
        results.push({
          receivedPower: power,
          bestServerIndex: servers,
          lineOfSight: visibility,
          validity: valid,
          complete: completion[0],
          approximation: approximated[0]
        });
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of owned) buffer.destroy();
  }
}

function expectCoverage(result: Readback, scene: RadioScene) {
  const expected = computeTerrainRadioCoverage(scene);
  expect(result.bestServerIndex).toEqual(Array.from(expected.bestServerIndex));
  expect(result.lineOfSight).toEqual(Array.from(expected.lineOfSight));
  expect(result.validity).toEqual(Array.from(expected.validity));
  expect(result.complete).toBe(expected.complete);
  expect(result.approximation).toBe(expected.approximation);
  for (const [cell, wanted] of expected.receivedPower.entries()) {
    if (Number.isNaN(wanted)) {
      expect(result.receivedPower[cell], `cell ${cell}`).toBeNaN();
    } else {
      expect(Number.isFinite(result.receivedPower[cell]), `cell ${cell}`).toBe(true);
      expect(Math.abs(result.receivedPower[cell] - wanted), `cell ${cell}: dBm`).toBeLessThan(
        0.005
      );
    }
  }
}

it('matches the isolated wedge and both subsidiary Deygout edges under a fixed sample budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: RadioScene = {
    grid: makeRadioGrid(9, 1, [100, -100]),
    elevation: Float32Array.of(0, 0, 35, 0, 50, 0, 0, 30, 0),
    transmitterPositions: Float32Array.of(0, 0, 10),
    transmitterSignals: Float32Array.of(50, 1e9),
    settings: {effectiveEarthRadiusFactor: Infinity, receiverHeight: 10}
  };
  const [multiple] = await runRadioCoverage(device, scene);
  const singleScene: RadioScene = {...scene, diffractionMethod: 'single-knife-edge'};
  const [single] = await runRadioCoverage(device, singleScene);
  const cappedScene = {...scene, maximumProfileSamples: 1};
  const [capped] = await runRadioCoverage(device, cappedScene);
  expectCoverage(multiple, scene);
  expectCoverage(single, singleScene);
  expectCoverage(capped, cappedScene);
  expect(multiple.lineOfSight[8]).toBe(0);
  expect(multiple.receivedPower[8]).toBeLessThan(single.receivedPower[8] - 15);
  expect(capped.receivedPower[8]).toBeCloseTo(single.receivedPower[8], 3);
  expect(capped.complete).toBe(0);
});

it('replays a flat 40 km path with curvature disabled and then invalid carrier data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: RadioScene = {
    grid: makeRadioGrid(9, 1, [5000, -5000]),
    elevation: new Float32Array(9),
    transmitterPositions: Float32Array.of(0, 0, 10),
    transmitterSignals: Float32Array.of(50, 1e9),
    settings: {receiverHeight: 10}
  };
  const flat = {receiverHeight: 10, effectiveEarthRadiusFactor: Infinity};
  const invalid = Float32Array.of(50, 29e6);
  const [curved, uncappedFlat, rejected, recovered] = await runRadioCoverage(device, scene, [
    {settings: flat},
    {signals: invalid},
    {signals: scene.transmitterSignals}
  ]);
  expectCoverage(curved, scene);
  expectCoverage(uncappedFlat, {...scene, settings: flat});
  expectCoverage(rejected, {...scene, settings: flat, transmitterSignals: invalid});
  expectCoverage(recovered, {...scene, settings: flat});
  expect(curved.lineOfSight[8]).toBe(0);
  expect(uncappedFlat.lineOfSight[8]).toBe(1);
  expect(rejected.complete).toBe(0);
  expect(recovered.complete).toBe(1);
});

it('sums incoherent weak powers, breaks server ties, and omits links crossing masked samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: RadioScene = {
    grid: makeRadioGrid(6, 2, [100, -100]),
    elevation: Float32Array.of(0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    elevationValidity: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1),
    transmitterPositions: Float32Array.of(0, 0, 10, 0, 0, 10, 5, 0, 10),
    transmitterSignals: Float32Array.of(-900, 1e9, -900, 1e9, -1060, 2e9),
    settings: {effectiveEarthRadiusFactor: Infinity, receiverHeight: 10}
  };
  const sumScene: RadioScene = {...scene, aggregation: 'energetic-sum'};
  const [maximum] = await runRadioCoverage(device, scene);
  const [sum] = await runRadioCoverage(device, sumScene);
  expectCoverage(maximum, scene);
  expectCoverage(sum, sumScene);
  expect(sum.bestServerIndex[5]).toBe(0);
  expect(sum.lineOfSight[5]).toBe(0);
  expect(sum.receivedPower[5] - maximum.receivedPower[5]).toBeCloseTo(3.0103, 3);
  expect(sum.complete).toBe(0);
  expect(sum.validity[8]).toBe(0);
  expect(sum.receivedPower[8]).toBeNaN();
});

it('follows a north-increasing geographic affine at high latitude with a fractional transmitter', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: RadioScene = {
    grid: makeRadioGrid(4, 3, [0.01, 0.015], 65),
    elevation: Float32Array.of(0, 0, 0, 0, 0, 5, 12, 0, 0, 3, 0, 0),
    transmitterPositions: Float32Array.of(0.5, 0.5, 10),
    transmitterSignals: Float32Array.of(48, 915e6),
    settings: {cellSizeMode: 'geographic', receiverHeight: 12}
  };
  const [result] = await runRadioCoverage(device, scene);
  expectCoverage(result, scene);
  expect(result.complete).toBe(1);
});

function flatRadioStrip(elevation: number[], cellSize: number): RadioScene {
  return {
    grid: makeRadioGrid(elevation.length, 1, [cellSize, -cellSize]),
    elevation: Float32Array.from(elevation),
    transmitterPositions: Float32Array.of(0, 0, 10),
    transmitterSignals: Float32Array.of(50, 1e9),
    settings: {receiverHeight: 10, effectiveEarthRadiusFactor: Infinity}
  };
}

it('uses the equatorial 0.01-degree ground separation in free-space loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = flatRadioStrip([0, 0], 0.01);
  const scene: RadioScene = {
    ...base,
    grid: {
      ...makeRadioGrid(2, 1, [0.01, -0.01], 0.005),
      coordinateReferenceSystem: {authority: 'EPSG:4326'}
    },
    settings: {...base.settings, cellSizeMode: 'geographic'}
  };
  const [result] = await runRadioCoverage(device, scene);
  expectCoverage(result, scene);
  // At the equator the WGS84 radius 6,378,137 m gives 1,113.194908 m for 0.01 degrees.
  // EIRP 50 dBm minus P.525 free-space attenuation at 1 GHz gives -43.379207 dBm.
  expect(result.receivedPower[1]).toBeCloseTo(-43.379207, 3);
  expect(result.complete).toBe(1);
});

it('preserves endpoint power when swapping endpoints of a profile with tied dominant edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = flatRadioStrip([0, 35, 50, 0, 0, 0, 50, 0, 0], 1000);
  const reverseScene = {...scene, transmitterPositions: Float32Array.of(8, 0, 10)};
  const [forward] = await runRadioCoverage(device, scene);
  const [reverse] = await runRadioCoverage(device, reverseScene);
  expectCoverage(forward, scene);
  expectCoverage(reverse, reverseScene);
  expect(reverse.receivedPower[0]).toBeCloseTo(forward.receivedPower[8], 4);
  expect(forward.lineOfSight[8]).toBe(0);
  expect(reverse.lineOfSight[0]).toBe(0);
  expect(forward.complete).toBe(1);
  expect(reverse.complete).toBe(1);
});

it('keeps the exact integer ramp in line of sight and applies only the grazing primary loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = flatRadioStrip(
    Array.from({length: 42}, (_, column) => column),
    100
  );
  const scene = {
    ...base,
    transmitterPositions: Float32Array.of(0, 0, 0),
    settings: {...base.settings, receiverHeight: 0}
  };
  const [result] = await runRadioCoverage(device, scene);
  expectCoverage(result, scene);
  expect(result.lineOfSight[41]).toBe(1);
  expect(result.lineOfSight).toEqual(Array(42).fill(1));
  expect(result.receivedPower[41]).toBeCloseTo(-60.736747, 3);
});

it('uses the slant edge distances and diffraction angle over a steep direct chord', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = flatRadioStrip([0, 110, 200], 100);
  const scene: RadioScene = {
    ...base,
    diffractionMethod: 'single-knife-edge',
    transmitterPositions: Float32Array.of(0, 0, 0),
    settings: {...base.settings, receiverHeight: 0}
  };
  const [result] = await runRadioCoverage(device, scene);
  expectCoverage(result, scene);
  // P.526 Eq. 27 yields v = 2.174198 from the two leg lengths and the 0.100166 rad turn.
  expect(result.receivedPower[2]).toBeCloseTo(-51.201956, 3);
  expect(result.lineOfSight[2]).toBe(0);
});

it('charges the hand-calculated losses of grazing and slightly clear secondary edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grazingScene = flatRadioStrip([0, 0, 30, 0, 50, 0, 0, 0, 0], 1000);
  const belowScene = flatRadioStrip([0, 0, 29, 0, 50, 0, 0, 0, 0], 1000);
  const [grazing] = await runRadioCoverage(device, grazingScene);
  const [below] = await runRadioCoverage(device, belowScene);
  expectCoverage(grazing, grazingScene);
  expectCoverage(below, belowScene);
  // Main-edge-only power is -80.732568 dBm. The subpath adds 6.032852 dB or 5.330573 dB.
  expect(grazing.receivedPower[8]).toBeCloseTo(-86.765421, 3);
  expect(below.receivedPower[8]).toBeCloseTo(-86.063141, 3);
});

it('sums a link 10 dB below a stronger transmitter in the later row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: RadioScene = {
    ...flatRadioStrip([0, 0], 100),
    transmitterPositions: Float32Array.of(0, 0, 10, 0, 0, 10),
    transmitterSignals: Float32Array.of(40, 1e9, 50, 1e9)
  };
  const sumScene: RadioScene = {...scene, aggregation: 'energetic-sum'};
  const [maximum] = await runRadioCoverage(device, scene);
  const [sum] = await runRadioCoverage(device, sumScene);
  expectCoverage(maximum, scene);
  expectCoverage(sum, sumScene);
  expect(maximum.bestServerIndex[1]).toBe(1);
  expect(sum.bestServerIndex[1]).toBe(1);
  expect(sum.receivedPower[1] - maximum.receivedPower[1]).toBeCloseTo(0.413927, 4);
});
