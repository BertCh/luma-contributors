// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatRayGrid,
  GPUSplatSimulateLiDAR,
  getGPUSplatRayGridParameterValues,
  getGPUSplatLiDARRayCount,
  getGPUSplatSimulateLiDARParameterValues,
  getSplatLiDARRayOnCPU,
  type GPUSplatLiDARPatternProps,
  type GPUSplatLiDARSettings,
  type GPUSplatRayGridSettings,
  type GPUSplatSimulateLiDARProps,
  type SplatLiDARRaySettings
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  getPhiloxUnitFloat,
  PHILOX_PURPOSES
} from '../../src/analysis-core/kernels/philox-random';
import {requireTestDevice} from '../../src/testing';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {addRaycast, uploadRaycastGrid, uploadRaycastScene} from './gpu-splat-raycast-test-utils';
import oracle from './gpu-splat-simulate-lidar-oracle.json';
import {castSplatRayOnCPU} from './reference/splat-ray-reference';
import type {SplatReferenceScene} from './reference/splat-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Grid = ReturnType<typeof uploadRaycastGrid>;
const SHEET_THICKNESS = 0.02;
const SHEET_TOLERANCE = SHEET_THICKNESS / 20;
const IDENTITY_POSE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const MISSING_SOURCE_ROW = 0xffffffff;

function expectClose(value: number, expected: number, tolerance: number, label: string): void {
  const message = `${label}: expected ${expected}, got ${value}, absolute tolerance ${tolerance}`;
  expect(Number.isFinite(value), message).toBe(true);
  expect(Math.abs(value - expected), message).toBeLessThanOrEqual(tolerance);
}

function makeSheet(
  centre: readonly [number, number, number],
  shortestAxis: 0 | 1 | 2,
  opacity: number
): SplatReferenceScene {
  return {
    positions: centre,
    scales: [0, 1, 2].map(axis => (axis === shortestAxis ? SHEET_THICKNESS : 50)),
    rotations: [1, 0, 0, 0],
    opacities: [opacity]
  };
}

function makeAxialSpheres(
  ranges: readonly number[],
  opacities: readonly number[]
): SplatReferenceScene {
  return {
    positions: ranges.flatMap(range => [range, 0, 0]),
    scales: ranges.flatMap(() => [1, 1, 1]),
    rotations: ranges.flatMap(() => [1, 0, 0, 0]),
    opacities
  };
}

function addScanner(
  fixture: Fixture,
  scene: SplatReferenceScene,
  grid: Grid,
  shape: GPUSplatLiDARPatternProps,
  settings: GPUSplatLiDARSettings,
  options: Pick<GPUSplatSimulateLiDARProps, 'id' | 'noise' | 'maximumCellResponses'> = {}
) {
  return addScannerOnGrid(
    fixture,
    uploadRaycastScene(fixture, scene),
    grid.port,
    shape,
    settings,
    options
  );
}

function addRealGrid(
  fixture: Fixture,
  scene: GPUSplatSimulateLiDARProps['scene'],
  settings: GPUSplatRayGridSettings,
  dimensions: readonly [number, number, number] = [1, 1, 1]
) {
  const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff)).view;
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const grid = new GPUSplatRayGrid({
    scene,
    dimensions,
    parameters: fixture.view('float32', getGPUSplatRayGridParameterValues(settings)).view,
    output: {
      cellOffsets: fixture.view('uint32', new Uint32Array(cellCount + 1)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(cellCount * scene.positions.length)).view,
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        candidateOverflow: scalar(),
        complete: scalar()
      }
    }
  });
  fixture.graph.add(grid);
  return grid.port;
}

function addScannerOnGrid(
  fixture: Fixture,
  scene: GPUSplatSimulateLiDARProps['scene'],
  rayGrid: GPUSplatSimulateLiDARProps['rayGrid'],
  shape: GPUSplatLiDARPatternProps,
  settings: GPUSplatLiDARSettings,
  options: Pick<GPUSplatSimulateLiDARProps, 'id' | 'noise' | 'maximumCellResponses'> = {}
) {
  const beamCount = getGPUSplatLiDARRayCount(shape);
  const floatView = () => fixture.view('float32', new Float32Array(beamCount));
  const positionView = () => fixture.view('float32x3', new Float32Array(3 * beamCount));
  const integerView = () => fixture.view('uint32', new Uint32Array(beamCount));
  const scalar = () => fixture.view('uint32', Uint32Array.of(0xffffffff));
  const ranges = floatView();
  const positions = positionView();
  const intensities = floatView();
  const returnCounts = integerView();
  const validity = integerView();
  const sourceRows = integerView();
  const lastRanges = floatView();
  const lastPositions = positionView();
  const lastSourceRows = integerView();
  const firstReturnCountScalar = scalar();
  const loss = scalar();
  const parameters = fixture.view('float32', getGPUSplatSimulateLiDARParameterValues(settings));
  fixture.graph.add(
    new GPUSplatSimulateLiDAR({
      ...shape,
      ...options,
      scene,
      rayGrid,
      parameters: parameters.view,
      output: {
        ranges: ranges.view,
        positions: positions.view,
        intensities: intensities.view,
        returnCounts: returnCounts.view,
        validity: validity.view,
        sourceRows: sourceRows.view,
        lastRanges: lastRanges.view,
        lastPositions: lastPositions.view,
        lastSourceRows: lastSourceRows.view,
        status: {firstReturnCount: firstReturnCountScalar.view, candidateOverflow: loss.view}
      }
    })
  );
  return {
    status: {firstReturnCount: firstReturnCountScalar.buffer, candidateOverflow: loss.buffer},
    setFrame(next: GPUSplatLiDARSettings) {
      parameters.buffer.write(getGPUSplatSimulateLiDARParameterValues(next));
    },
    async read() {
      const [
        range,
        position,
        intensity,
        layers,
        valid,
        firstRow,
        lastRange,
        lastPosition,
        lastRow,
        firstReturnCount,
        overflow
      ] = await Promise.all([
        readFloats(ranges.buffer),
        readFloats(positions.buffer),
        readFloats(intensities.buffer),
        readIntegers(returnCounts.buffer),
        readIntegers(validity.buffer),
        readIntegers(sourceRows.buffer),
        readFloats(lastRanges.buffer),
        readFloats(lastPositions.buffer),
        readIntegers(lastSourceRows.buffer),
        readIntegers(firstReturnCountScalar.buffer),
        readIntegers(loss.buffer)
      ]);
      return {
        range,
        position,
        intensity,
        layers,
        valid,
        firstRow,
        lastRange,
        lastPosition,
        lastRow,
        firstReturnCount,
        overflow
      };
    }
  };
}

it('agrees with first-surface raycast when the rounded opacity reaches 0.5 early', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const opacities = [0.009999999776482582, 0.49494948983192444, 0.75];
    const earlyOpacity = 1 - (1 - opacities[0]) * (1 - opacities[1]);
    expect(earlyOpacity).toBeLessThan(0.5);
    expect(Math.fround(earlyOpacity)).toBe(0.5);
    const scene = uploadRaycastScene(fixture, makeAxialSpheres([1, 2, 3], opacities));
    const grid = addRealGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 12});
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0)).view;
    const ray = {origin: [0, 0, 0], direction: [1, 0, 0], tMax: 8} as const;
    const cast = addRaycast(fixture, scene, grid, [ray], {hitMode: 'first-surface'});
    const scanner = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions},
      {pattern: 'directions', sensorToSceneMatrix: IDENTITY_POSE, maximumRange: ray.tMax}
    );
    await fixture.run();

    const [lidar, raycast] = await Promise.all([scanner.read(), cast.read()]);
    expect(lidar.valid).toEqual([1]);
    expect(lidar.firstRow).toEqual([2]);
    expect(lidar.range).toEqual([3]);
    expect(lidar.overflow).toEqual([0]);
    expect(raycast.rows).toEqual(lidar.firstRow);
    expect(raycast.distances).toEqual(lidar.range);
    expect(raycast.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves the supplied 20:21 beam ratio at an inclusive point gate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(fixture, {
      positions: [21.3125, 19.75, 0],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const grid = addRealGrid(fixture, scene, {origin: [-8, -8, -8], cellSize: 40});
    const directions = fixture.view('float32x3', Float32Array.of(20, 21, 0)).view;
    const scanner = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions},
      {
        pattern: 'directions',
        sensorToSceneMatrix: IDENTITY_POSE,
        minimumRange: 29,
        maximumRange: 29
      }
    );
    await fixture.run();

    const result = await scanner.read();
    // Dotting the centre with (20,21,0)/29 gives exactly 29.
    expect(result.range).toEqual([29]);
    expect(result.firstRow).toEqual([0]);
    expect(result.firstReturnCount).toEqual([1]);
    expect(result.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves the original range word for an ordinary oblique raster beam', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(fixture, {
      positions: [3, 1, 0],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const grid = addRealGrid(fixture, scene, {origin: [-8, -8, -8], cellSize: 20});
    const raster = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'raster', width: 2, height: 1},
      {
        pattern: 'raster',
        sensorToSceneMatrix: IDENTITY_POSE,
        horizontalFieldOfViewDegrees: (2 * Math.atan(3) * 180) / Math.PI,
        verticalFieldOfViewDegrees: 90,
        maximumRange: 8
      }
    );
    await fixture.run();
    const result = await raster.read();
    expect(result.valid[0]).toBe(1);
    expect(result.overflow).toEqual([0]);
    // The left beam is (1, 1.5, 0). The historical range is 2.4961507320404053.
    const rangeWord = new Uint32Array(Float32Array.of(result.range[0]).buffer)[0];
    expect(rangeWord, `left-beam range ${result.range[0]}`).toBe(0x401fc0ef);
  } finally {
    fixture.destroy();
  }
});

it('flags an oblique raster point gate and certifies the corresponding supplied beam', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = uploadRaycastScene(fixture, {
      positions: [3.25, 4, 0],
      scales: [2, 2, 2],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    });
    const grid = addRealGrid(fixture, scene, {origin: [-8, -8, -8], cellSize: 20});
    const settings = {sensorToSceneMatrix: IDENTITY_POSE, minimumRange: 5, maximumRange: 5};
    const rasterShape = {pattern: 'raster', width: 2, height: 1} as const;
    const rasterSettings = {
      ...settings,
      pattern: 'raster',
      horizontalFieldOfViewDegrees: (2 * Math.atan(1.5) * 180) / Math.PI,
      verticalFieldOfViewDegrees: 90
    } as const;
    const raster = addScannerOnGrid(fixture, scene, grid, rasterShape, rasterSettings, {
      id: 'oblique-raster'
    });
    const directions = fixture.view('float32x3', Float32Array.of(1, 0.75, 0)).view;
    const supplied = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions},
      {...settings, pattern: 'directions'}
    );
    await fixture.run();
    expect((await raster.read()).overflow).toEqual([1]);
    const suppliedResult = await supplied.read();
    expect(suppliedResult.range).toEqual([5]);
    expect(suppliedResult.overflow).toEqual([0]);

    raster.setFrame({...rasterSettings, minimumRange: 4, maximumRange: 6});
    await fixture.run();
    const widerGate = await raster.read();
    expect(widerGate.valid).toEqual([1, 0]);
    expect(widerGate.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('restores axial sphere positions and flags a layer gap hidden by the rounded ranges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const centre = 1 - 2 ** -10;
    const scale = 2 ** -12;
    const scene = uploadRaycastScene(fixture, {
      positions: [centre, 0.5, 0.5, 1, 0.5, 0.5],
      scales: [scale, scale, scale, scale, scale, scale],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.5, 0.5]
    });
    const grid = addRealGrid(
      fixture,
      scene,
      {origin: [0, 0, 0], cellSize: 1, supportSigma: 1},
      [2, 1, 1]
    );
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0)).view;
    const shape = {pattern: 'directions', directions} as const;
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: [...IDENTITY_POSE.slice(0, 12), -32768, 0.5, 0.5, 1],
      maximumRange: 32771,
      lastReturnMinimumWeight: 0.5,
      layerGap: 2 ** -11
    } as const;
    const scan = addScannerOnGrid(fixture, scene, grid, shape, settings);
    await fixture.run();

    const expectedPosition = [centre, 0.5, 0.5];
    const distant = await scan.read();
    expect(distant.firstRow).toEqual([0]);
    expect(distant.lastRow).toEqual([0]);
    expect(distant.range).toEqual([32769]);
    expect(distant.lastRange).toEqual([32769]);
    expect(distant.position).toEqual(expectedPosition);
    expect(distant.lastPosition).toEqual(expectedPosition);
    expect(distant.layers).toEqual([1]);
    expect(distant.overflow).toEqual([1]);

    scan.setFrame({
      ...settings,
      sensorToSceneMatrix: [...IDENTITY_POSE.slice(0, 12), 0, 0.5, 0.5, 1]
    });
    await fixture.run();
    const nearby = await scan.read();
    expect(nearby.range).toEqual([centre]);
    expect(nearby.lastRange).toEqual([centre]);
    expect(nearby.position).toEqual(expectedPosition);
    expect(nearby.lastPosition).toEqual(expectedPosition);
    expect(nearby.layers).toEqual([2]);
    expect(nearby.overflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rejects weights just below the last-return and layer cutoffs in a fixed beam layout', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const firstOpacity = Math.fround(0.2);
    const secondWeight = (1 - firstOpacity) * 0.3125;
    expect(secondWeight).toBeLessThan(0.25);
    expect(Math.fround(secondWeight)).toBe(0.25);
    const scene = uploadRaycastScene(fixture, makeAxialSpheres([1, 2], [firstOpacity, 0.3125]));
    const grid = addRealGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 12});
    const directions = fixture.view('float32x3', Float32Array.of(0, 1, 0, 1, 0, 0)).view;
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      minimumRange: 0.5,
      maximumRange: 8,
      firstSurfaceOpacity: 0.1,
      lastReturnMinimumWeight: 0.25,
      layerMinimumWeight: 0.25
    } as const;
    const scanner = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions},
      settings
    );
    await fixture.run();
    const rejected = await scanner.read();
    expect(rejected.valid).toEqual([0, 1]);
    expect(rejected.firstReturnCount).toEqual([1]);
    expect(rejected.firstRow).toEqual([MISSING_SOURCE_ROW, 0]);
    expect(rejected.lastRow).toEqual([MISSING_SOURCE_ROW, MISSING_SOURCE_ROW]);
    expect(rejected.lastRange).toEqual([NaN, NaN]);
    expect(rejected.layers).toEqual([0, 0]);
    expect(rejected.overflow).toEqual([0]);

    const lowerThreshold = 0.25 - 2 ** -26;
    scanner.setFrame({
      ...settings,
      lastReturnMinimumWeight: lowerThreshold,
      layerMinimumWeight: lowerThreshold
    });
    await fixture.run();
    const accepted = await scanner.read();
    expect(accepted.lastRow).toEqual([MISSING_SOURCE_ROW, 1]);
    expect(accepted.lastRange).toEqual([NaN, 2]);
    expect(accepted.layers).toEqual([0, 1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], axis: 'z'},
  {rotation: [1, 7, 5, 5], axis: 'x'}
] as const)('returns a thin Gaussian with an exact zero $axis diagonal', async ({
  rotation,
  axis
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -20;
    const scene = uploadRaycastScene(fixture, {
      positions: axis === 'z' ? [thin, 0, 1] : [1, 0, thin],
      scales: axis === 'z' ? [1, 1, thin] : [thin, 1, 1],
      rotations: rotation,
      opacities: [0.75]
    });
    const grid = addRealGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 8});
    const directions = fixture.view(
      'float32x3',
      Float32Array.of(axis === 'x' ? 1 : 0, 0, axis === 'z' ? 1 : 0)
    ).view;
    const scanner = addScannerOnGrid(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions},
      {pattern: 'directions', sensorToSceneMatrix: IDENTITY_POSE, minimumRange: 1, maximumRange: 1}
    );
    await fixture.run();

    const result = await scanner.read();
    expect(result.range).toEqual([1]);
    expect(result.firstRow).toEqual([0]);
    expect(result.firstReturnCount).toEqual([1]);
    expect(result.overflow).toEqual([0]);
    expect(result.intensity).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('propagates each grid loss word on replay, including with zero beams', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Only the sphere at range 5 is valid. The zero-scale row increments invalidCount.
    const scene = {...makeAxialSpheres([5, 6], [0.75, 1]), scales: [1, 1, 1, 0, 1, 1]};
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-4, -4, -4], cellSize: 16}, [1, 1, 1]);
    const unresolvedCount = fixture.view('uint32', Uint32Array.of(0));
    const withUnresolvedCount = {
      ...grid,
      port: {...grid.port, status: {...grid.port.status, unresolvedCount: unresolvedCount.view}}
    };
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 8
    } as const;
    const scans = [Float32Array.of(1, 0, 0), new Float32Array(0)].map((directions, index) =>
      addScanner(
        fixture,
        scene,
        withUnresolvedCount,
        {pattern: 'directions', directions: fixture.view('float32x3', directions).view},
        settings,
        {id: `grid-loss-scan-${index}`}
      )
    );
    const check = async (label: string, expectedLoss: number) => {
      await fixture.run();
      for (const [index, scan] of scans.entries()) {
        const [loss, returnCount] = await Promise.all([
          readIntegers(scan.status.candidateOverflow),
          readIntegers(scan.status.firstReturnCount)
        ]);
        expect(loss, `${label}, scan ${index} loss`).toEqual([expectedLoss]);
        expect(returnCount, `${label}, scan ${index} count`).toEqual([index === 0 ? 1 : 0]);
      }
    };
    await check('invalidCount is diagnostic', 0);
    for (const [name, flag, setValue, clearValue] of [
      ['overflow', grid.overflow, 1, 0],
      ['candidateOverflow', grid.candidateOverflow, 1, 0],
      ['unresolvedCount', unresolvedCount, 2, 0],
      ['complete', grid.complete, 0, 1]
    ] as const) {
      flag.buffer.write(Uint32Array.of(setValue));
      await check(name, 1);
      flag.buffer.write(Uint32Array.of(clearValue));
      await check(`cleared ${name}`, 0);
    }
  } finally {
    fixture.destroy();
  }
});

it('scans a horizontal sheet at h/sin(depression) and misses horizontal and upward beams', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const height = 2;
    const scene = makeSheet([0, 0, 0], 2, 1);
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-32, -32, -4], cellSize: 64},
      [1, 1, 1]
    );
    const settings = {
      pattern: 'spinning',
      sensorToSceneMatrix: [...IDENTITY_POSE.slice(0, 14), height, 1],
      channelCount: 7,
      azimuthStepCount: 12,
      minimumElevationDegrees: -50,
      maximumElevationDegrees: 10,
      azimuthStartDegrees: 15,
      azimuthEndDegrees: 375,
      maximumRange: 20
    } as const;
    const scanner = addScanner(fixture, scene, grid, settings, settings);
    await fixture.run();
    const result = await scanner.read();
    expect(result.firstReturnCount).toEqual([60]);
    expect(result.overflow).toEqual([0]);
    for (let index = 0; index < result.range.length; index++) {
      const channel = index % settings.channelCount;
      const depression = ((50 - 10 * channel) * Math.PI) / 180;
      const label = `ground ray ${index}, channel ${channel}`;
      if (depression <= 0) {
        expect(result.valid[index], label).toBe(0);
        expect(result.range[index], label).toBeNaN();
        expect(result.layers[index], label).toBe(0);
      } else {
        // Returning centre distance or sensor-height z instead of along-beam t* fails this.
        expect(result.valid[index], label).toBe(1);
        expect(result.layers[index], label).toBe(1);
        expectClose(result.range[index], height / Math.sin(depression), SHEET_TOLERANCE, label);
        expectClose(result.position[index * 3 + 2], 0, SHEET_TOLERANCE, `${label} z`);
        expectClose(result.intensity[index], Math.sin(depression), 2e-6, `${label} cosine`);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('selects different canopy and ground returns and rewrites gates, counts and grid loss on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Ground deliberately precedes canopy in the cell list; sorting by row would hit ground first.
    const scene = {
      positions: [0, 0, 0, 0, 0, 3],
      scales: [50, 50, SHEET_THICKNESS, 50, 50, SHEET_THICKNESS],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.9, 0.4]
    };
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-16, -16, -2], cellSize: 32},
      [1, 1, 1]
    );
    const directions = fixture.view('float32x3', Float32Array.of(0, 0, -2, 0, 0, 0, NaN, 1, 0));
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: [...IDENTITY_POSE.slice(0, 14), 5, 1],
      maximumRange: 8,
      firstSurfaceOpacity: 0.3,
      rangeFalloff: true,
      referenceRange: 1
    } as const;
    const scanner = addScanner(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions: directions.view},
      settings
    );
    await fixture.run();
    let result = await scanner.read();
    expect(result.valid).toEqual([1, 0, 0]);
    expect(result.firstReturnCount).toEqual([1]);
    expect(result.layers).toEqual([2, 0, 0]);
    expect(result.overflow).toEqual([0]);
    expect(result.firstRow).toEqual([1, MISSING_SOURCE_ROW, MISSING_SOURCE_ROW]);
    expect(result.lastRow).toEqual([0, MISSING_SOURCE_ROW, MISSING_SOURCE_ROW]);
    expectClose(result.range[0], 2, SHEET_TOLERANCE, 'canopy first');
    expectClose(result.lastRange[0], 5, SHEET_TOLERANCE, 'ground last');
    expectClose(result.position[2], 3, SHEET_TOLERANCE, 'canopy z');
    expectClose(result.lastPosition[2], 0, SHEET_TOLERANCE, 'ground z');
    expectClose(result.intensity[0], 0.4 / 4, 2e-6, 'canopy intensity with falloff');
    expect(result.range[1]).toBeNaN();
    expect(result.lastRange[2]).toBeNaN();

    scanner.setFrame({
      ...settings,
      firstSurfaceOpacity: undefined,
      layerGap: 4,
      lastReturnMinimumWeight: 0.5
    });
    grid.overflow.buffer.write(Uint32Array.of(1));
    await fixture.run();
    result = await scanner.read();
    expect(result.firstReturnCount).toEqual([1]);
    expect(result.overflow).toEqual([1]);
    expect(result.layers).toEqual([1, 0, 0]);
    expect(result.firstRow).toEqual([0, MISSING_SOURCE_ROW, MISSING_SOURCE_ROW]);
    expect(result.lastRow).toEqual([0, MISSING_SOURCE_ROW, MISSING_SOURCE_ROW]);
    expectClose(result.range[0], 5, SHEET_TOLERANCE, 'ground first at the higher threshold');
    expectClose(result.intensity[0], 0.9 / 25, 2e-6, 'ground intensity uses input opacity');
    expectClose(
      result.lastRange[0],
      5,
      SHEET_TOLERANCE,
      'ground weight 0.54 passes the stricter threshold'
    );

    scanner.setFrame({...settings, minimumRange: 3, maximumRange: 6});
    grid.overflow.buffer.write(Uint32Array.of(0));
    await fixture.run();
    result = await scanner.read();
    expect(result.overflow).toEqual([0]);
    expect(result.layers).toEqual([1, 0, 0]);
    expectClose(result.range[0], 5, SHEET_TOLERANCE, 'near gate excludes the canopy');

    scanner.setFrame({...settings, maximumRange: 1});
    await fixture.run();
    result = await scanner.read();
    expect(result.valid).toEqual([0, 0, 0]);
    expect(result.firstReturnCount).toEqual([0]);
    expect(result.layers).toEqual([0, 0, 0]);
    expect(result.firstRow).toEqual(new Array(3).fill(MISSING_SOURCE_ROW));
    expect(result.lastRow).toEqual(new Array(3).fill(MISSING_SOURCE_ROW));
    for (const [column, values] of Object.entries({
      ranges: result.range,
      lastRanges: result.lastRange,
      positions: result.position,
      lastPositions: result.lastPosition,
      intensities: result.intensity
    })) {
      for (const [index, value] of values.entries()) expect(value, `${column}[${index}]`).toBeNaN();
    }
  } finally {
    fixture.destroy();
  }
});

it('distinguishes an opacity just below the threshold and accepts equality at the response cap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0));
    const shape = {pattern: 'directions', directions: directions.view} as const;
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 8
    } as const;
    const gridSettings = {origin: [-1, -1, -1], cellSize: 10} as const;
    const below = makeAxialSpheres([2, 5], [0.5 - 2 ** -25, 0.75]);
    const belowScanner = addScanner(
      fixture,
      below,
      uploadRaycastGrid(fixture, below, gridSettings, [1, 1, 1]),
      shape,
      settings,
      {id: 'below-threshold'}
    );
    const axialRange = 3 + 2 ** -12;
    const capped = makeAxialSpheres([axialRange], [1]);
    const cappedScanner = addScanner(
      fixture,
      capped,
      uploadRaycastGrid(fixture, capped, gridSettings, [1, 1, 1]),
      shape,
      {...settings, firstSurfaceOpacity: 0.99},
      {id: 'equal-threshold'}
    );
    await fixture.run();

    const belowResult = await belowScanner.read();
    expect(belowResult.valid).toEqual([1]);
    expect(belowResult.firstReturnCount).toEqual([1]);
    expect(belowResult.firstRow).toEqual([1]);
    expectClose(
      belowResult.range[0],
      5,
      4 * 2 ** -21,
      'the near alpha is one float32 step below 0.5'
    );

    const cappedResult = await cappedScanner.read();
    expect(cappedResult.valid).toEqual([1]);
    expect(cappedResult.firstReturnCount).toEqual([1]);
    expect(cappedResult.firstRow).toEqual([0]);
    // Along the axis, the sphere's exact peak is its float32 centre. Four ULPs at
    // [2, 4) allow float32 evaluation and reject rounding to 0.0005 scene units.
    expectClose(cappedResult.range[0], axialRange, 4 * 2 ** -22, 'axial range at the 0.99 cap');
  } finally {
    fixture.destroy();
  }
});

it('keeps quarter-turn azimuth and both elevation poles on the grid face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cardinal = {
      pattern: 'spinning',
      sensorToSceneMatrix: IDENTITY_POSE,
      channelCount: 1,
      azimuthStepCount: 1,
      minimumElevationDegrees: 0,
      maximumElevationDegrees: 0,
      azimuthStartDegrees: 90,
      azimuthEndDegrees: 180,
      maximumRange: 8
    } as const;
    const horizontalScene = {
      positions: [0, 5, 0],
      scales: [0.1, 0.1, 0.1],
      rotations: [1, 0, 0, 0],
      opacities: [1]
    };
    const horizontalGrid = uploadRaycastGrid(
      fixture,
      horizontalScene,
      {origin: [0, -1, -1], cellSize: 8},
      [1, 1, 1]
    );
    const horizontal = addScanner(fixture, horizontalScene, horizontalGrid, cardinal, cardinal, {
      id: 'quarter-turn'
    });
    const poles = {
      ...cardinal,
      channelCount: 2,
      minimumElevationDegrees: -90,
      maximumElevationDegrees: 90,
      azimuthStartDegrees: 0,
      azimuthEndDegrees: 90
    };
    const poleScene = {
      positions: [0, 0, -5, 0, 0, 5],
      scales: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 1]
    };
    const poleGrid = uploadRaycastGrid(
      fixture,
      poleScene,
      {origin: [0, -1, -8], cellSize: 16},
      [1, 1, 1]
    );
    const vertical = addScanner(fixture, poleScene, poleGrid, poles, poles, {
      id: 'elevation-poles'
    });
    await fixture.run();

    const horizontalResult = await horizontal.read();
    expect(horizontalResult.valid).toEqual([1]);
    expect(horizontalResult.firstReturnCount).toEqual([1]);
    expect(horizontalResult.position[0] === 0, `face x = ${horizontalResult.position[0]}`).toBe(
      true
    );
    expectClose(horizontalResult.range[0], 5, 4 * 2 ** -21, 'quarter-turn range along x=0');

    const verticalResult = await vertical.read();
    expect(verticalResult.valid).toEqual([1, 1]);
    expect(verticalResult.firstReturnCount).toEqual([2]);
    expect(verticalResult.firstRow).toEqual([0, 1]);
    for (const beam of [0, 1]) {
      const faceCoordinate = verticalResult.position[beam * 3];
      expect(faceCoordinate === 0, `pole ${beam} has x = ${faceCoordinate}`).toBe(true);
      expectClose(verticalResult.range[beam], 5, 4 * 2 ** -21, `pole ${beam} range`);
    }
  } finally {
    fixture.destroy();
  }
});

it('includes a zero response at inclusive thresholds without creating a first return from it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeAxialSpheres([5, 6], [0.75, 0]);
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-1, -1, -1], cellSize: 10}, [1, 1, 1]);
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0));
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 8,
      minimumAlpha: 0,
      layerMinimumWeight: 0,
      lastReturnMinimumWeight: 0
    } as const;
    const scanner = addScanner(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions: directions.view},
      settings
    );
    await fixture.run();
    const withZero = await scanner.read();
    expect(withZero.firstReturnCount).toEqual([1]);
    expect(withZero.layers).toEqual([2]);
    expect(withZero.lastRow).toEqual([1]);
    expectClose(withZero.range[0], 5, 4 * 2 ** -21, 'first positive response');
    expectClose(withZero.lastRange[0], 6, 4 * 2 ** -21, 'zero response at the inclusive minimum');

    scanner.setFrame({...settings, minimumRange: 5.5, firstSurfaceOpacity: 0});
    await fixture.run();
    const transparent = await scanner.read();
    expect(transparent.firstReturnCount).toEqual([0]);
    expect(transparent.firstRow).toEqual([MISSING_SOURCE_ROW]);
    expect(transparent.lastRow).toEqual([1]);
    expect(transparent.layers).toEqual([1]);
    expect(transparent.range[0]).toBeNaN();
  } finally {
    fixture.destroy();
  }
});

it('filters last returns and layers by blending weight and includes equality on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeAxialSpheres([2, 5], [0.75, 0.5]);
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-1, -1, -1], cellSize: 10}, [1, 1, 1]);
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0));
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 8,
      layerMinimumWeight: 0.25,
      lastReturnMinimumWeight: 0.25
    } as const;
    const scanner = addScanner(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions: directions.view},
      settings
    );
    await fixture.run();
    const filtered = await scanner.read();
    expect(filtered.layers).toEqual([1]);
    expectClose(
      filtered.lastRange[0],
      2,
      4 * 2 ** -22,
      'the last alpha is 0.5 but its weight is 0.125'
    );

    scanner.setFrame({...settings, lastReturnMinimumWeight: 0.125, layerMinimumWeight: 0.125});
    await fixture.run();
    const inclusive = await scanner.read();
    expect(inclusive.layers).toEqual([2]);
    expectClose(
      inclusive.lastRange[0],
      5,
      4 * 2 ** -21,
      'the last weight equals the lowered minimum'
    );
  } finally {
    fixture.destroy();
  }
});

it('uses the rotated shortest axis and the frame reference range for intensity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = {
      positions: [0, 4, 0],
      scales: [0.02, 1, 1],
      rotations: [Math.SQRT1_2, 0, 0, Math.SQRT1_2],
      opacities: [0.75]
    };
    const grid = uploadRaycastGrid(fixture, scene, {origin: [-1, -1, -1], cellSize: 10}, [1, 1, 1]);
    const directions = fixture.view('float32x3', Float32Array.of(0, 1, 0));
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 8,
      rangeFalloff: true,
      referenceRange: 2
    } as const;
    const scanner = addScanner(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions: directions.view},
      settings
    );
    await fixture.run();
    const falloff = await scanner.read();
    expect(falloff.valid).toEqual([1]);
    // An unrotated +x normal gives zero. A hard-coded unit reference gives 0.046875.
    expectClose(
      falloff.intensity[0],
      0.1875,
      2e-6,
      'shortest axis rotates to +y, at half reference ratio'
    );

    scanner.setFrame({...settings, referenceRange: 4});
    await fixture.run();
    const normalized = await scanner.read();
    expect(normalized.valid).toEqual([1]);
    expectClose(normalized.intensity[0], 0.75, 2e-6, 'unit falloff at the new reference range');
  } finally {
    fixture.destroy();
  }
});

it('matches 50 float64 ray directions for each pattern under a rotated and translated pose', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pose = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1, 2, -1, 1];
    const scene = makeSheet([1, 8, -1], 1, 1);
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-16, -4, -16], cellSize: 32},
      [1, 1, 1]
    );
    const hostDirections = Float32Array.from({length: 150}, (_, index) => {
      const beam = Math.floor(index / 3);
      return index % 3 === 0
        ? 1 + beam / 50
        : index % 3 === 1
          ? 0.4 * Math.sin(beam)
          : 0.25 * Math.cos(beam);
    });
    const rays = [
      {
        pattern: 'spinning',
        sensorToSceneMatrix: pose,
        channelCount: 5,
        azimuthStepCount: 10,
        minimumElevationDegrees: -18,
        maximumElevationDegrees: 20,
        azimuthStartDegrees: -23,
        azimuthEndDegrees: 27
      },
      {
        pattern: 'raster',
        sensorToSceneMatrix: pose,
        width: 10,
        height: 5,
        horizontalFieldOfViewDegrees: 38,
        verticalFieldOfViewDegrees: 26
      },
      {pattern: 'directions', sensorToSceneMatrix: pose, directions: hostDirections}
    ] as const satisfies readonly SplatLiDARRaySettings[];
    const scanners = rays.map(settings =>
      addScanner(
        fixture,
        scene,
        grid,
        settings.pattern === 'directions'
          ? {pattern: 'directions', directions: fixture.view('float32x3', settings.directions).view}
          : settings,
        settings,
        {id: settings.pattern}
      )
    );
    await fixture.run();

    for (const [patternIndex, settings] of rays.entries()) {
      const result = await scanners[patternIndex].read();
      expect(result.firstReturnCount, settings.pattern).toEqual([50]);
      expect(result.overflow, settings.pattern).toEqual([0]);
      for (let beam = 0; beam < 50; beam++) {
        const ray = getSplatLiDARRayOnCPU(settings, beam)!;
        const distance = (8 - ray.origin[1]) / ray.direction[1];
        for (const [axis, direction] of ray.direction.entries()) {
          const label = `${settings.pattern} beam ${beam} axis ${axis}`;
          expectClose(
            result.position[beam * 3 + axis],
            ray.origin[axis] + distance * direction,
            SHEET_TOLERANCE,
            label
          );
        }
      }
    }
    const beamZero = getSplatLiDARRayOnCPU(rays[0], 0)!;
    // The 90-degree pose rotation adds to azimuth. Half-step sampling or column-major transposition fails.
    expectClose(
      (Math.atan2(beamZero.direction[1], beamZero.direction[0]) * 180) / Math.PI,
      67,
      1e-10,
      'beam zero azimuth'
    );
    expectClose(
      (Math.asin(beamZero.direction[2]) * 180) / Math.PI,
      -18,
      1e-10,
      'beam zero elevation'
    );
  } finally {
    fixture.destroy();
  }
});

it('matches the float64 ray reference and the independent SciPy fixture on a seeded scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = uploadRaycastGrid(
      fixture,
      oracle.scene,
      {origin: [-8, -16, -16], cellSize: 32},
      [1, 1, 1]
    );
    const directions = Float32Array.from(oracle.directions);
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      minimumRange: oracle.minimumRange,
      maximumRange: oracle.maximumRange,
      firstSurfaceOpacity: oracle.firstSurfaceOpacity
    } as const;
    const scanner = addScanner(
      fixture,
      oracle.scene,
      grid,
      {
        pattern: 'directions',
        directions: fixture.view('float32x3', directions).view
      },
      settings
    );
    await fixture.run();
    const result = await scanner.read();
    expect(result.overflow).toEqual([0]);
    expect(result.firstReturnCount).toEqual([oracle.ranges.filter(range => range !== null).length]);
    for (const [beam, expected] of oracle.ranges.entries()) {
      const ray = getSplatLiDARRayOnCPU({...settings, directions}, beam)!;
      const reference = castSplatRayOnCPU(oracle.scene, ray).responses.find(
        ({transmittanceBefore, alpha}) =>
          1 - transmittanceBefore * (1 - alpha) >= oracle.firstSurfaceOpacity
      );
      const label = `seed ${oracle.seed} beam ${beam}, direction ${ray.direction}`;
      if (expected === null) {
        expect(reference, label).toBeUndefined();
        expect(result.valid[beam], label).toBe(0);
        expect(result.range[beam], label).toBeNaN();
      } else {
        expectClose(reference?.t ?? NaN, expected, 2e-8, `${label} float64 agreement`);
        expect(result.valid[beam], label).toBe(1);
        // For the oblique hits, ||b||/||a|| < 9.01 in the whitened quotient (a · b)/(a · a).
        // A relative perturbation budget e = 8e-6 in each vector contributes at most
        // 9.01 * (4e + 2e²)/(1-e)² < 2.89e-4, leaving room for the final rounding.
        // The separate axial fixture checks the well-conditioned case to four float32 ULPs.
        expectClose(result.range[beam], expected, 3e-4, `${label} GPU range`);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('saturates the layer column and distinguishes candidate loss from a missed first return', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const layers = Array.from({length: 256}, (_, index) => index + 0.5);
    const scene = {
      positions: layers.flatMap(range => [range, 0, 0]),
      scales: layers.flatMap(() => [0.05, 1, 1]),
      rotations: layers.flatMap(() => [1, 0, 0, 0]),
      opacities: layers.map(() => 0.01)
    };
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [0, -16, -16], cellSize: 32},
      [8, 1, 1]
    );
    const directions = fixture.view('float32x3', Float32Array.of(1, 0, 0));
    const shape = {pattern: 'directions', directions: directions.view} as const;
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 256,
      layerMinimumWeight: 0,
      lastReturnMinimumWeight: 0
    } as const;
    const full = addScanner(fixture, scene, grid, shape, settings, {id: 'full'});
    const limited = addScanner(fixture, scene, grid, shape, settings, {
      id: 'limited',
      maximumCellResponses: 1
    });
    await fixture.run();
    const complete = await full.read();
    expect(complete.firstReturnCount).toEqual([1]);
    expect(complete.layers).toEqual([255]);
    expect(complete.overflow).toEqual([0]);
    expectClose(complete.lastRange[0], 255.5, 3e-4, 'last of 256 separated layers');
    const partial = await limited.read();
    expect(partial.firstReturnCount).toEqual([0]);
    expect(partial.layers).toEqual([8]);
    expect(partial.overflow).toEqual([1]);
    expect(partial.range[0]).toBeNaN();
    expectClose(partial.lastRange[0], 224.5, 3e-4, 'last retained layer across eight cells');
  } finally {
    fixture.destroy();
  }
});

it('applies deterministic Philox range jitter and dropout at the requested rates over 4096 beams', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSheet([5, 0, 0], 0, 1);
    const grid = uploadRaycastGrid(
      fixture,
      scene,
      {origin: [-8, -16, -16], cellSize: 32},
      [1, 1, 1]
    );
    const directions = fixture.view(
      'float32x3',
      Float32Array.from({length: 3 * 4096}, (_, index) => Number(index % 3 === 0))
    );
    const settings = {
      pattern: 'directions',
      sensorToSceneMatrix: IDENTITY_POSE,
      maximumRange: 10,
      rangeNoiseStandardDeviation: 0.12,
      dropoutProbability: 0.23,
      seed: 0xfedcba98
    } as const;
    const scanner = addScanner(
      fixture,
      scene,
      grid,
      {pattern: 'directions', directions: directions.view},
      settings,
      {noise: true}
    );
    await fixture.run();
    const first = await scanner.read();
    await fixture.run();
    expect(await scanner.read(), 'same seed and frame reproduce all columns').toEqual(first);
    expect(first.overflow).toEqual([0]);
    const spread = Math.fround(settings.rangeNoiseStandardDeviation);
    const probability = Math.fround(settings.dropoutProbability);
    const purpose = PHILOX_PURPOSES.splatSimulateLiDAR.id;
    // A wrong stream can pass the distribution checks below. Compare specific beam indices
    // against the registered CPU stream, allowing float32 trigonometry and range rounding.
    for (let beam = 0; beam < 32; beam++) {
      const [radialWord, angularWord, dropoutWord] = getPhilox4x32(
        [beam, 0, 0, 0],
        [settings.seed, purpose]
      );
      const retained = getPhiloxUnitFloat(dropoutWord) >= probability;
      expect(first.valid[beam], `Philox beam ${beam} dropout`).toBe(Number(retained));
      if (retained) {
        const radius = spread * Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(radialWord)));
        const angle = 2 * Math.PI * getPhiloxOpenUnitFloat(angularWord);
        expectClose(first.range[beam], 5 + radius * Math.cos(angle), 3e-5, `beam ${beam} first`);
        expectClose(first.lastRange[beam], 5 + radius * Math.sin(angle), 3e-5, `beam ${beam} last`);
      }
    }
    const errors = first.range.flatMap((range, index) => {
      if (first.valid[index] === 0) {
        expect(range, `dropout ray ${index}`).toBeNaN();
        expect(first.lastRange[index], `last dropout ray ${index}`).toBeNaN();
        expect(first.firstRow[index], `first source row for dropped ray ${index}`).toBe(
          MISSING_SOURCE_ROW
        );
        expect(first.lastRow[index], `last source row for dropped ray ${index}`).toBe(
          MISSING_SOURCE_ROW
        );
        return [];
      }
      expect(first.valid[index], `validity ray ${index}`).toBe(1);
      expect(Number.isFinite(range), `range ray ${index}: ${range}`).toBe(true);
      return [range - 5];
    });
    expect(first.firstReturnCount).toEqual([errors.length]);
    const mean = errors.reduce((sum, value) => sum + value, 0) / errors.length;
    const deviation = Math.sqrt(
      errors.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (errors.length - 1)
    );
    // Six standard errors of the Gaussian mean and sample spread and of the Bernoulli fraction.
    expectClose(mean, 0, (6 * spread) / Math.sqrt(errors.length), 'range error mean');
    expectClose(
      deviation,
      spread,
      (6 * spread) / Math.sqrt(2 * (errors.length - 1)),
      'range error spread'
    );
    expectClose(
      1 - errors.length / 4096,
      probability,
      6 * Math.sqrt((probability * (1 - probability)) / 4096),
      'dropout fraction'
    );

    scanner.setFrame({...settings, seed: 0x01dcba98});
    await fixture.run();
    const reseeded = await scanner.read();
    expect(reseeded.range).not.toEqual(first.range);

    scanner.setFrame({...settings, dropoutProbability: 1});
    await fixture.run();
    const dropped = await scanner.read();
    expect(dropped.firstReturnCount).toEqual([0]);
    expect(dropped.valid).toEqual(new Array(4096).fill(0));
  } finally {
    fixture.destroy();
  }
});
