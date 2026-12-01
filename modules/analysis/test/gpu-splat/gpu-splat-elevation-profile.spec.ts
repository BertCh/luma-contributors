// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatElevationProfileGridBounds,
  getGPUSplatElevationProfileParameterValues,
  getSplatNadirCamera,
  getSplatProfileStations,
  getSplatRotationMatrixValues,
  getSplatTileLayout,
  GPUSplatElevationProfile,
  GPUSplatFrame,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthVariance,
  GPUSplatOrthomosaic,
  GPUSplatToDSM,
  GPU_SPLAT_ELEVATION_PROFILE_STATUS,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatElevationProfileProps,
  type GPUSplatElevationProfileSettings,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import {
  getGPURasterProfileParameterValues,
  GPURasterProfile
} from '@luma-contributors/analysis/raster-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {addBridgePlane, PLANE_GRID} from './gpu-splat-bridges-elevation-fixture';
import tilted from './gpu-splat-elevation-profile-oracle.json';
import {
  compositeSplatPositionOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  getSplatTestTerrainElevation,
  packSplatTestScene,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_TERRAIN_BOX,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type ProfileOptions = Pick<
  GPUSplatElevationProfileProps,
  'surface' | 'splatDepth' | 'maximumTileSplats' | 'gridBounds' | 'stationCount' | 'stationStatus'
>;
type HostFrameOptions = {
  id: string;
  topElevation: number;
  bottomElevation: number;
  pairCapacity?: number;
  lowPassVariance?: number;
};

function addFrame(
  fixture: Fixture,
  source: SplatReferenceScene,
  grid: GPUSplatRasterGrid,
  options: HostFrameOptions
) {
  const {id, topElevation, bottomElevation, lowPassVariance = 0} = options;
  const packed = packSplatTestScene(source);
  const rowCount = packed.opacities.length;
  const rotationWords = fixture.view(
    'float32',
    rowCount > 0 ? packed.rotations : new Float32Array(4)
  );
  const opacities = fixture.view('float32', packed.opacities);
  const scales = fixture.view('float32x3', packed.scales);
  const scene = {
    positions: fixture.view('float32x3', packed.positions).view,
    scales: scales.view,
    rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: opacities.view,
    mask: packed.mask ? fixture.view('uint32', packed.mask).view : undefined
  };
  const camera = getSplatNadirCamera(grid, {topElevation, bottomElevation});
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera), 4);
  const tileSize = 8;
  const {tileCount} = getSplatTileLayout(grid.width, grid.height, tileSize);
  const pairCapacity = options.pairCapacity ?? rowCount * tileCount;
  const pairStorage = fixture.view('uint32', new Uint32Array(Math.max(1, pairCapacity)));
  const sceneRows =
    pairCapacity > 0
      ? pairStorage.view
      : fixture.graph.createDataView(pairStorage.view.buffer, {
          format: 'uint32',
          length: 0,
          byteOffset: 4
        });
  const frame = new GPUSplatFrame({
    id,
    scene,
    cameraKind: 'orthographic',
    width: grid.width,
    height: grid.height,
    cameraParameters: cameraParameters.view,
    tileSize,
    lowPassVariance,
    output: {
      records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
        .view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: fixture.view('uint32', new Uint32Array(1)).view
      }
    }
  });
  fixture.graph.add(frame);
  return {
    frame,
    scene,
    packed,
    grid,
    camera,
    cameraParameters,
    tileSize,
    lowPassVariance,
    opacities,
    scales
  };
}

function addProfile(
  fixture: Fixture,
  source: Pick<ReturnType<typeof addFrame>, 'frame' | 'scene'>,
  id: string,
  coordinates: ArrayLike<number>,
  options: ProfileOptions = {},
  settings: GPUSplatElevationProfileSettings = {},
  useLiteralSettings = false,
  suppliedStations?: GPUSplatElevationProfileProps['stations']
) {
  const stationCount = suppliedStations?.length ?? coordinates.length / 2;
  const stationWords = fixture.view(
    'float32',
    stationCount > 0 ? Float32Array.from(coordinates) : new Float32Array(2),
    8
  );
  const stations =
    suppliedStations ??
    fixture.graph.createDataView(stationWords.view.buffer, {
      format: 'float32x2',
      length: stationCount,
      byteOffset: 8
    });
  const parameters = fixture.view(
    'float32',
    getGPUSplatElevationProfileParameterValues(settings),
    4
  );
  const floatOutput = () => fixture.view('float32', new Float32Array(stationCount).fill(NaN), 12);
  const elevations = floatOutput();
  const opacity = floatOutput();
  const dispersion = floatOutput();
  const rowStatus = fixture.view('uint32', new Uint32Array(stationCount).fill(0xffffffff), 8);
  const validCount = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const stationOverflow =
    options.stationStatus && fixture.view('uint32', Uint32Array.of(0xffffffff));
  fixture.graph.add(
    new GPUSplatElevationProfile({
      id,
      frame: source.frame.port,
      stations,
      ...settings,
      parameters: useLiteralSettings ? undefined : parameters.view,
      ...options,
      ...(options.splatDepth === 'center'
        ? {splatDepth: 'center'}
        : {splatDepth: 'ray-maximum', scene: source.scene}),
      output: {
        elevations: elevations.view,
        opacity: opacity.view,
        dispersion: dispersion.view,
        rowStatus: rowStatus.view,
        status: {
          validCount: validCount.view,
          candidateOverflow: candidateOverflow.view,
          stationOverflow: stationOverflow?.view
        }
      }
    })
  );
  return {
    stationWords,
    parameters,
    elevations,
    opacity,
    dispersion,
    rowStatus,
    validCount,
    stationOverflow,
    candidateOverflow
  };
}

async function readProfile(profile: ReturnType<typeof addProfile>) {
  return {
    elevations: await readFloats(profile.elevations.buffer, 12),
    opacity: await readFloats(profile.opacity.buffer, 12),
    dispersion: await readFloats(profile.dispersion.buffer, 12),
    rowStatus: await readIntegers(profile.rowStatus.buffer, 8),
    validCount: await readIntegers(profile.validCount.buffer, 4),
    candidateOverflow: await readIntegers(profile.candidateOverflow.buffer, 4)
  };
}

function expectFiniteNear(actual: number, expected: number, tolerance: number, label: string) {
  expect(Number.isFinite(actual), `${label}: received ${actual}, expected finite ${expected}`).toBe(
    true
  );
  expect(
    Math.abs(actual - expected),
    `${label}: received ${actual}, expected ${expected}, tolerance ${tolerance}`
  ).toBeLessThanOrEqual(tolerance);
}

function getReferenceElevation(
  scene: SplatReferenceScene,
  row: number,
  station: readonly [number, number],
  top: number
): number {
  const center = Array.from({length: 3}, (_, axis) => scene.positions[row * 3 + axis]);
  const scales = Array.from({length: 3}, (_, axis) => scene.scales[row * 3 + axis]);
  const quaternion = Array.from({length: 4}, (_, axis) => scene.rotations[row * 4 + axis]) as [
    number,
    number,
    number,
    number
  ];
  const rotation = getSplatRotationMatrixValues(quaternion);
  const offset = [center[0] - station[0], center[1] - station[1], center[2] - top];
  let numerator = 0;
  let denominator = 0;
  for (let axis = 0; axis < 3; axis++) {
    const rayLocal = -rotation[6 + axis] / scales[axis];
    const offsetLocal =
      (rotation[axis] * offset[0] +
        rotation[3 + axis] * offset[1] +
        rotation[6 + axis] * offset[2]) /
      scales[axis];
    numerator += rayLocal * offsetLocal;
    denominator += rayLocal * rayLocal;
  }
  return top - numerator / denominator;
}

function expectReference(
  source: ReturnType<typeof addFrame>,
  coordinates: ArrayLike<number>,
  options: ProfileOptions,
  settings: GPUSplatElevationProfileSettings,
  actual: Awaited<ReturnType<typeof readProfile>>,
  label: string
) {
  const {packed, grid, camera, tileSize, lowPassVariance} = source;
  const frame = computeSplatFrameOnCPU(packed, camera, {...grid, tileSize, lowPassVariance});
  const [minimumAlpha, minimumOpacity, firstSurfaceOpacity] =
    getGPUSplatElevationProfileParameterValues(settings);
  const expectedCodes: number[] = [];
  for (let index = 0; index < coordinates.length / 2; index++) {
    const station = [
      Math.fround(coordinates[2 * index]),
      Math.fround(coordinates[2 * index + 1])
    ] as const;
    const pixel = [
      (station[0] - grid.westEdge) / grid.cellSize,
      (grid.northEdge - station[1]) / grid.cellSize
    ] as const;
    let code: number = GPU_SPLAT_ELEVATION_PROFILE_STATUS.NO_SURFACE;
    let elevation = 0;
    let opacity = 0;
    let dispersion = 0;
    if (!station.every(Number.isFinite)) {
      code = GPU_SPLAT_ELEVATION_PROFILE_STATUS.INVALID_STATION;
    } else if (pixel[0] < 0 || pixel[0] >= grid.width || pixel[1] < 0 || pixel[1] >= grid.height) {
      code = GPU_SPLAT_ELEVATION_PROFILE_STATUS.OUTSIDE;
    } else {
      const composite = compositeSplatPositionOnCPU(frame, pixel, {minimumAlpha});
      opacity = composite.opacity;
      const weighted = composite.contributions
        .filter(item => item.weight > 0)
        .map(item => ({
          ...item,
          elevation:
            options.splatDepth === 'center'
              ? camera.viewMatrix[14] - item.depth
              : getReferenceElevation(packed, item.row, station, camera.viewMatrix[14])
        }));
      const weightSum = weighted.reduce((sum, item) => sum + item.weight, 0);
      if (opacity >= minimumOpacity && weightSum > 0) {
        const mean =
          weighted.reduce((sum, item) => sum + item.weight * item.elevation, 0) / weightSum;
        const threshold = options.surface === 'median' ? 0.5 : firstSurfaceOpacity;
        const selected =
          options.surface === 'expected'
            ? mean
            : weighted.find(item => 1 - item.transmittanceBefore * (1 - item.alpha) >= threshold)
                ?.elevation;
        if (selected !== undefined) {
          code = GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID;
          elevation = selected;
          dispersion = Math.sqrt(
            weighted.reduce((sum, item) => sum + item.weight * (item.elevation - mean) ** 2, 0) /
              weightSum
          );
        }
      }
    }
    expectedCodes.push(code);
    // Small fixtures, float32 scene/records versus float64 reference, absolute tolerances.
    const context = `${label} station ${index} at ${station}`;
    expectFiniteNear(actual.elevations[index], elevation, 3e-5, `${context} elevation`);
    expectFiniteNear(actual.opacity[index], opacity, 2e-5, `${context} opacity`);
    expectFiniteNear(actual.dispersion[index], dispersion, 3e-5, `${context} dispersion`);
  }
  expect(actual.rowStatus, `${label} station codes; opacity ${actual.opacity}`).toEqual(
    expectedCodes
  );
  expect(actual.validCount, `${label} valid count`).toEqual([
    expectedCodes.filter(code => code === 0).length
  ]);
  expect(actual.candidateOverflow, `${label} candidate overflow`).toEqual([0]);
}

it('recovers a tilted plane at exact stations while centre depths form a staircase', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: -3, northEdge: 2, cellSize: 0.25, width: 24, height: 16};
    const source = addFrame(fixture, {...tilted, opacities: [0.9, 0.9]}, grid, {
      id: 'tilted-frame',
      topElevation: tilted.topElevation,
      bottomElevation: -1
    });
    const rays = addProfile(fixture, source, 'tilted-ray-profile', tilted.stations);
    const centers = addProfile(fixture, source, 'tilted-center-profile', tilted.stations, {
      splatDepth: 'center'
    });
    await fixture.run();
    const rayResult = await readProfile(rays);
    const centerResult = await readProfile(centers);
    expectReference(source, tilted.stations, {}, {}, rayResult, 'tilted ray maximum');
    expectReference(
      source,
      tilted.stations,
      {splatDepth: 'center'},
      {},
      centerResult,
      'tilted centre'
    );
    expect(centerResult.elevations, 'using splat centres produces two horizontal steps').toEqual([
      1.5, 1.5, 2.5, 2.5
    ]);
    for (let index = 0; index < rayResult.elevations.length; index++) {
      // A centre-only walk gives the staircase above. The thin plane is exactly z = 2 + x/2
      // in the zero-thickness limit. The separate NumPy oracle includes finite thickness.
      const east = tilted.stations[2 * index];
      expectFiniteNear(rayResult.elevations[index], 2 + east / 2, 3e-5, `plane at x=${east}`);
      expectFiniteNear(
        rayResult.elevations[index],
        tilted.rayMaximumElevations[index],
        3e-5,
        `NumPy ray maximum at x=${east}`
      );
      expect(
        Math.abs(rayResult.elevations[index] - centerResult.elevations[index]),
        `centre bias at x=${east}`
      ).toBeGreaterThan(0.17);
    }
  } finally {
    fixture.destroy();
  }
});

it('resolves the shared terrain box edge inside one cell width', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = SPLAT_TEST_TERRAIN_GRID;
    const source = addFrame(fixture, SPLAT_TEST_TERRAIN_SCENE, grid, {
      id: 'box-frame',
      topElevation: 8,
      bottomElevation: 0
    });
    // The projected box's outer centres are x=2.5. The 0.45 alpha cutoff makes the front
    // edge of its opaque footprint near the cell boundary x=2: at x=1.9 its alpha is
    // 0.98 exp(-0.6² / (2*0.4²)) < 0.45, at x=2.1 it is > 0.5.
    // Sampling a one-unit DSM would interpolate or quantize the intervening positions.
    const westEdge = SPLAT_TEST_TERRAIN_BOX.minimum[0] - 0.5 * grid.cellSize;
    const positions = getSplatProfileStations([westEdge - 0.1, 3.5, westEdge + 0.1, 3.5], {
      stationCount: 2
    }).positions;
    const settings = {minimumAlpha: 0.45};
    const profile = addProfile(fixture, source, 'box-profile', positions, {}, settings);
    await fixture.run();
    const result = await readProfile(profile);
    expectReference(source, positions, {}, settings, result, 'box edge');
    const ground = getSplatTestTerrainElevation(1.5, 3.5);
    const roof = SPLAT_TEST_TERRAIN_BOX.maximum[2];
    expectFiniteNear(result.elevations[0], ground, 2e-6, 'ground just outside the box');
    expectFiniteNear(result.elevations[1], roof, 2e-6, 'roof just inside the box');
    expectFiniteNear(
      result.elevations[1] - result.elevations[0],
      roof - ground,
      2e-6,
      'box height above sampled terrain'
    );
  } finally {
    fixture.destroy();
  }
});

const CANOPY_SCENE = {
  positions: [3.5, 4.5, 2, 3.5, 4.5, 5],
  scales: [0.4, 0.4, 0.02, 0.4, 0.4, 0.02],
  rotations: [1, 0, 0, 0, 1, 0, 0, 0],
  opacities: [0.9, 0.4]
};

it('selects canopy or ground with live thresholds, then rewrites rows after stations and camera move', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = SPLAT_TEST_TERRAIN_GRID;
    const source = addFrame(fixture, CANOPY_SCENE, grid, {
      id: 'canopy-frame',
      topElevation: 12,
      bottomElevation: 0
    });
    const positions = [3.5, 4.5, -0.1, 4.5, NaN, 4.5, 7.5, 0.5];
    const first = addProfile(fixture, source, 'canopy-first', positions);
    const median = addProfile(fixture, source, 'canopy-median', positions, {
      surface: 'median',
      splatDepth: 'center'
    });
    const expected = addProfile(fixture, source, 'canopy-expected', positions, {
      surface: 'expected'
    });
    const literal = addProfile(
      fixture,
      source,
      'canopy-literal',
      positions,
      {},
      {firstSurfaceOpacity: 0.4},
      true
    );
    await fixture.run();
    const firstResult = await readProfile(first);
    const medianResult = await readProfile(median);
    const expectedResult = await readProfile(expected);
    expectReference(source, positions, {}, {}, firstResult, 'first surface at 0.5');
    expectReference(
      source,
      positions,
      {surface: 'median', splatDepth: 'center'},
      {},
      medianResult,
      'median'
    );
    expectReference(source, positions, {surface: 'expected'}, {}, expectedResult, 'expected');
    expect(firstResult.rowStatus, 'valid, west of grid, invalid coordinate, empty ray').toEqual([
      0, 2, 3, 1
    ]);
    // The canopy contributes 0.4 (< 0.5), then the ground contributes 0.6 * 0.9 = 0.54.
    // Returning the first contributing splat or weighting by raw alphas both fail this case.
    expect(firstResult.elevations[0], 'first surface crosses 0.5 at ground').toBe(2);
    expect(
      (await readProfile(literal)).elevations[0],
      'literal threshold equal to canopy alpha selects canopy'
    ).toBe(5);
    expect(medianResult.elevations[0], 'absolute median crosses 0.5 at ground').toBe(2);
    const mean = (0.4 * 5 + 0.54 * 2) / 0.94;
    expectFiniteNear(expectedResult.elevations[0], mean, 2e-6, 'expected canopy/ground elevation');
    expectFiniteNear(
      firstResult.dispersion[0],
      Math.sqrt((0.4 * (5 - mean) ** 2 + 0.54 * (2 - mean) ** 2) / 0.94),
      2e-6,
      'dispersion weights both layers'
    );

    const highMinimum = {minimumOpacity: 0.95};
    first.parameters.buffer.write(getGPUSplatElevationProfileParameterValues(highMinimum), 4);
    await fixture.run();
    const belowMinimum = await readProfile(first);
    expectReference(source, positions, {}, highMinimum, belowMinimum, 'opacity below the minimum');
    expect(belowMinimum.rowStatus[0], 'threshold failure clears an earlier valid station').toBe(1);
    expectFiniteNear(
      belowMinimum.opacity[0],
      0.94,
      2e-6,
      'opacity remains available below the minimum'
    );

    first.parameters.buffer.write(
      getGPUSplatElevationProfileParameterValues({firstSurfaceOpacity: 0.4}),
      4
    );
    await fixture.run();
    const tie = await readProfile(first);
    expect(tie.rowStatus[0], 'exactly equal live canopy threshold remains valid').toBe(0);
    expect(tie.elevations[0], 'subtracting from one twice would select ground at this tie').toBe(5);

    const settings = {firstSurfaceOpacity: 0.3};
    const moved = [-0.1, 4.5, 3.5, 4.5, 7.5, 0.5, Infinity, 4.5];
    const camera = getSplatNadirCamera(grid, {topElevation: 21, bottomElevation: 0});
    source.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(camera), 4);
    first.stationWords.buffer.write(Float32Array.from(moved), 8);
    first.parameters.buffer.write(getGPUSplatElevationProfileParameterValues(settings), 4);
    await fixture.run();
    const replay = await readProfile(first);
    expectReference(
      {...source, camera},
      moved,
      {},
      settings,
      replay,
      'moved stations and threshold at 0.3'
    );
    expect(
      replay.elevations,
      'live top elevation reconstructs the same canopy elevation and clears earlier rows'
    ).toEqual([0, 5, 0, 0]);
    expect(replay.rowStatus, 'rewritten station codes after replay').toEqual([2, 0, 1, 3]);
  } finally {
    fixture.destroy();
  }
});

it('propagates and clears independent frame and queried tile loss, and writes empty-scene rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = SPLAT_TEST_TERRAIN_GRID;
    const cameraRange = {topElevation: 12, bottomElevation: 0};
    const tileLimited = addFrame(fixture, CANOPY_SCENE, grid, {
      id: 'tile-limited-frame',
      ...cameraRange
    });
    const frameLimited = addFrame(fixture, CANOPY_SCENE, grid, {
      id: 'frame-limited-frame',
      ...cameraRange,
      pairCapacity: 1
    });
    const empty = addFrame(fixture, SPLAT_TEST_EMPTY_SCENE, grid, {
      id: 'empty-profile-frame',
      ...cameraRange
    });
    const positions = [3.5, 4.5, 8, 4.5];
    const tileProduct = addProfile(fixture, tileLimited, 'tile-limited-profile', positions, {
      maximumTileSplats: 1
    });
    const frameProduct = addProfile(fixture, frameLimited, 'frame-limited-profile', positions);
    const emptyProduct = addProfile(fixture, empty, 'empty-scene-profile', positions);
    const emptyBatch = addProfile(fixture, tileLimited, 'empty-station-batch', [], {
      maximumTileSplats: 1
    });
    await fixture.run();
    const tileResult = await readProfile(tileProduct);
    expect(tileResult.rowStatus, 'only in-frame queried tile is truncated').toEqual([4, 2]);
    expect(tileResult.validCount, 'truncated station does not count as valid').toEqual([0]);
    expect(tileResult.candidateOverflow, 'queried tile exceeds walk cap').toEqual([1]);
    expect(tileResult.elevations, 'truncation clears elevation').toEqual([0, 0]);
    expect(tileResult.dispersion, 'truncation clears dispersion').toEqual([0, 0]);
    expectFiniteNear(tileResult.opacity[0], 0.4, 2e-6, 'truncated prefix opacity');
    expect(tileResult.opacity[1], 'out-of-frame opacity').toBe(0);
    const frameResult = await readProfile(frameProduct);
    expect(
      frameResult.candidateOverflow,
      'frame dropped a pair below the queried tile cap'
    ).toEqual([1]);
    expect(frameResult.rowStatus, 'the retained frame prefix has a usable ground return').toEqual([
      0, 2
    ]);
    expectReference(empty, positions, {}, {}, await readProfile(emptyProduct), 'empty scene');
    expect(await readIntegers(emptyBatch.validCount.buffer, 4), 'empty batch count').toEqual([0]);
    expect(
      await readIntegers(emptyBatch.candidateOverflow.buffer, 4),
      'overflowing frame tile with no station query'
    ).toEqual([1]);

    const lowerCamera = getSplatNadirCamera(grid, {topElevation: 4, bottomElevation: 0});
    const lowerParameters = getGPUSplatCameraParameterValues(lowerCamera);
    // Culling the canopy leaves one pair, which fits both independent caps.
    tileLimited.cameraParameters.buffer.write(lowerParameters, 4);
    frameLimited.cameraParameters.buffer.write(lowerParameters, 4);
    await fixture.run();
    expect(
      await readIntegers(emptyBatch.candidateOverflow.buffer, 4),
      'cleared overflow in an empty station batch'
    ).toEqual([0]);
    expectReference(
      {...tileLimited, camera: lowerCamera},
      positions,
      {},
      {},
      await readProfile(tileProduct),
      'cleared tile cap'
    );
    expectReference(
      {...frameLimited, camera: lowerCamera},
      positions,
      {},
      {},
      await readProfile(frameProduct),
      'cleared frame pair loss'
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps cardinal, very thin and north-sloping ray depths at their closed forms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: 0, northEdge: 1, width: 1, height: 1, cellSize: 1};
    const cases = [
      {
        name: 'vertical-quarter-turn',
        scales: [100, 1, 0.001],
        rotations: [1, 0, 1, 0],
        coordinates: [0.5 - 1 / 2048, 0.5, 0.5 + 1 / 2048, 0.5],
        elevations: [5, 5]
      },
      {
        name: 'thin-oblique',
        scales: [1, 1, 2 ** -65],
        rotations: [2, 0, -1, 0],
        coordinates: [0.625, 0.5],
        elevations: [5 + 1 / 6]
      },
      {
        name: 'north-slope',
        scales: [1, 2, 1],
        rotations: [2, 1, 0, 0],
        coordinates: [0.5, 0.75],
        elevations: [5 + 9 / 52]
      }
    ];
    const profiles = cases.map(entry => {
      const source = addFrame(
        fixture,
        {
          positions: [0.5, 0.5, 5],
          scales: entry.scales,
          rotations: entry.rotations,
          opacities: [0.9]
        },
        grid,
        {id: `${entry.name}-frame`, topElevation: 12, bottomElevation: 0}
      );
      const profile = addProfile(fixture, source, `${entry.name}-profile`, entry.coordinates);
      return {...entry, source, profile};
    });
    await fixture.run();
    for (const {name, coordinates, elevations, source, profile} of profiles) {
      const result = await readProfile(profile);
      expectReference(source, coordinates, {}, {}, result, name);
      for (const [index, elevation] of elevations.entries()) {
        // The exact quarter turn gives Pzx = 0. The thin plane has slope +4/3.
        // The north-sloping splat has Pzy/Pzz = -9/13; a reversed row sign gives 5 - 9/52.
        // 6e-6 allows the normalized float32 division and the final depth subtraction at z=5.
        expectFiniteNear(
          result.elevations[index],
          elevation,
          6e-6,
          `${name} row ${index} closed form`
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('classifies half-open edges before rounding the tile lookup position', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const wideCell = {westEdge: 0, northEdge: 41, width: 1, height: 1, cellSize: 41};
    const empty = addFrame(fixture, SPLAT_TEST_EMPTY_SCENE, wideCell, {
      id: 'rounded-edge-frame',
      topElevation: 12,
      bottomElevation: 0
    });
    const edgeStations = [41, 20, 40, 20, 0, 41, 0, 0];
    const edges = addProfile(fixture, empty, 'rounded-edge-profile', edgeStations);
    const fineGrid = {westEdge: -1, northEdge: 1, width: 2, height: 1, cellSize: 1};
    const interiorEast = 1 - 2 ** -24;
    const splat = (east: number) => ({
      positions: [east, 0.5, 5],
      scales: [1, 1, 1],
      rotations: [1, 0, 0, 0],
      opacities: [0.9]
    });
    const nearEdge = addFrame(fixture, splat(interiorEast), fineGrid, {
      id: 'last-pixel-frame',
      topElevation: 12,
      bottomElevation: 0
    });
    const nearStations = [interiorEast, 0.5, 1, 0.5];
    const lastPixel = addProfile(fixture, nearEdge, 'last-pixel-profile', nearStations);

    const authoredGrid = {westEdge: 0, northEdge: 1, width: 1, height: 1, cellSize: 3.9};
    const justBelowAuthoredEast = 3.8999998569488525;
    const authoredFrame = addFrame(fixture, splat(justBelowAuthoredEast), authoredGrid, {
      id: 'authored-edge-frame',
      topElevation: 12,
      bottomElevation: 0
    });
    const gridBounds = fixture.view(
      'float32',
      getGPUSplatElevationProfileGridBounds(authoredGrid),
      4
    );
    const authoredStations = [justBelowAuthoredEast, 0.5, Math.fround(3.9), 0.5];
    const authoritative = addProfile(
      fixture,
      authoredFrame,
      'authored-edge-profile',
      authoredStations,
      {gridBounds: gridBounds.view}
    );

    await fixture.run();
    const edgeResult = await readProfile(edges);
    expectReference(empty, edgeStations, {}, {}, edgeResult, 'rounded edges of the 41-unit cell');
    expect(edgeResult.rowStatus, 'east and south excluded, north and west included').toEqual([
      2, 1, 1, 2
    ]);
    const lastResult = await readProfile(lastPixel);
    expectReference(
      nearEdge,
      nearStations,
      {},
      {},
      lastResult,
      'one representable step inside the east edge'
    );
    expect(
      lastResult.rowStatus,
      'rounded x=2 is kept in the last tile only for the interior station'
    ).toEqual([0, 2]);
    expectFiniteNear(lastResult.elevations[0], 5, 2e-6, 'last tile elevation');
    const authoredResult = await readProfile(authoritative);
    expectReference(
      authoredFrame,
      authoredStations,
      {},
      {},
      authoredResult,
      'directionally packed authored extent'
    );
    expect(authoredResult.rowStatus, 'authored 3.9 east edge lies between these stations').toEqual([
      0, 2
    ]);

    const replayGrid = {...wideCell, northEdge: 43, cellSize: 43};
    const replayCamera = getSplatNadirCamera(replayGrid, {topElevation: 12, bottomElevation: 0});
    empty.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(replayCamera), 4);
    await fixture.run();
    const replay = await readProfile(edges);
    expectReference(
      {...empty, camera: replayCamera, grid: replayGrid},
      edgeStations,
      {},
      {},
      replay,
      'nominal bounds after live camera update'
    );
    expect(replay.rowStatus, 'east 41 is inside after changing cell size to 43').toEqual([
      1, 1, 1, 2
    ]);
  } finally {
    fixture.destroy();
  }
});

const SINGLE_CELL = {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1};
const CELL_CENTER = [0.5, 0.5];
const CAMERA_RANGE = {topElevation: 10, bottomElevation: 0};

function centeredSheets(elevations: number[], opacities: number[]): SplatReferenceScene {
  return {
    positions: elevations.flatMap(elevation => [...CELL_CENTER, elevation]),
    scales: elevations.flatMap(() => [1, 1, 1]),
    rotations: elevations.flatMap(() => [1, 0, 0, 0]),
    opacities
  };
}

function addCellDSM(
  fixture: Fixture,
  source: ReturnType<typeof addFrame>,
  settings: GPUSplatElevationProfileSettings = {},
  surface: 'first-surface' | 'median' = 'first-surface'
) {
  const elevation = fixture.view('float32', Float32Array.of(NaN));
  const validity = fixture.view('uint32', Uint32Array.of(7));
  const status = {
    validCount: fixture.view('uint32', Uint32Array.of(7)).view,
    candidateOverflow: fixture.view('uint32', Uint32Array.of(7)).view
  };
  fixture.graph.add(
    new GPUSplatToDSM({
      id: `${source.frame.id}-dsm-${surface}`,
      frame: source.frame.port,
      scene: source.scene,
      surface,
      ...settings,
      output: {elevations: elevation.view, validity: validity.view, status}
    })
  );
  return {elevation, validity};
}

function addCellDepth(
  fixture: Fixture,
  source: ReturnType<typeof addFrame>,
  settings: GPUSplatElevationProfileSettings = {}
) {
  const destination = () => ({
    depth: fixture.view('float32', Float32Array.of(NaN)),
    validity: fixture.view('uint32', Uint32Array.of(7))
  });
  const first = destination();
  const median = destination();
  fixture.graph.add(
    new GPUSplatDepth({
      frame: source.frame.port,
      ...settings,
      output: {
        firstSurface: {depth: first.depth.view, validity: first.validity.view},
        median: {depth: median.depth.view, validity: median.validity.view},
        status: {candidateOverflow: fixture.view('uint32', Uint32Array.of(7)).view}
      }
    })
  );
  return {first, median};
}

it.each([
  {alphas: [0.75, 0.75 - 2 ** -24], threshold: 0.9375, equalAlpha: 0.75},
  {alphas: [Math.fround(0.6), Math.fround(0.6)], threshold: 0.8400000333786011, equalAlpha: 0.75}
])('agrees with Coverage, DSM and Orthomosaic before opacity rounds to $threshold', async ({
  alphas,
  threshold,
  equalAlpha
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(fixture, centeredSheets([8, 5], alphas), SINGLE_CELL, {
      id: 'cutoff-frame',
      ...CAMERA_RANGE
    });
    const settings = {minimumOpacity: threshold};
    const profile = addProfile(fixture, source, 'cutoff-profile', CELL_CENTER, {}, settings);
    const dsm = addCellDSM(fixture, source, settings);
    const float = () => fixture.view('float32', Float32Array.of(NaN));
    const integer = () => fixture.view('uint32', Uint32Array.of(7));
    const coverageOpacity = float();
    const coverageValidity = integer();
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.frame.port,
        ...settings,
        output: {
          opacity: coverageOpacity.view,
          validity: coverageValidity.view,
          status: {candidateOverflow: integer().view}
        }
      })
    );
    const rgba = fixture.view('float32', Float32Array.of(1, 0, 0, 1, 0, 1, 0, 1));
    const colorOutput = fixture.view('float32', new Float32Array(4));
    const mosaicValidity = integer();
    fixture.graph.add(
      new GPUSplatOrthomosaic({
        frame: source.frame.port,
        scene: {
          colors: fixture.graph.createDataView(rgba.view.buffer, {format: 'float32x4', length: 2})
        },
        ...settings,
        output: {
          colors: fixture.graph.createDataView(colorOutput.view.buffer, {
            format: 'float32x4',
            length: 1
          }),
          validity: mosaicValidity.view,
          status: {candidateOverflow: integer().view}
        }
      })
    );
    const exactOpacity = 1 - (1 - alphas[0]) * (1 - alphas[1]);
    expect(exactOpacity).toBeLessThan(threshold);
    expect(Math.fround(exactOpacity)).toBe(threshold);
    async function expectCutoff(valid: number, opacity: number) {
      const result = await readProfile(profile);
      expect(result).toMatchObject({
        elevations: [valid ? 8 : 0],
        opacity: [opacity],
        rowStatus: [valid ? 0 : 1],
        validCount: [valid],
        candidateOverflow: [0]
      });
      expect(await readFloats(coverageOpacity.buffer)).toEqual([opacity]);
      for (const output of [coverageValidity, dsm.validity, mosaicValidity]) {
        expect(await readIntegers(output.buffer)).toEqual([valid]);
      }
    }
    await fixture.run();
    await expectCutoff(0, threshold);
    source.opacities.buffer.write(Float32Array.of(equalAlpha, equalAlpha));
    await fixture.run();
    await expectCutoff(1, 0.9375);
  } finally {
    fixture.destroy();
  }
});

it.each([
  [0.25, 0.3333333134651184],
  [0.03125, 0.4838709533214569]
])('selects the third sheet when the two-word prefix for %s, %s stays below one half', async (front, middle) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(fixture, centeredSheets([9, 6, 2], [front, middle, 0.5]), SINGLE_CELL, {
      id: 'crossing-frame',
      ...CAMERA_RANGE
    });
    const depth = addCellDepth(fixture, source);
    const prefix = front + (1 - front) * middle;
    expect(prefix).toBeLessThan(0.5);
    expect(Math.fround(prefix)).toBe(0.5);
    const surfaces = (['first-surface', 'median'] as const).map(surface => ({
      profile: addProfile(fixture, source, `crossing-${surface}`, CELL_CENTER, {surface}),
      dsm: addCellDSM(fixture, source, {}, surface),
      depth: surface === 'median' ? depth.median : depth.first
    }));
    await fixture.run();
    for (const {profile, dsm, depth: product} of surfaces) {
      expect(await readProfile(profile)).toMatchObject({elevations: [2], rowStatus: [0]});
      expect(await readFloats(dsm.elevation.buffer)).toEqual([2]);
      expect(await readFloats(product.depth.buffer)).toEqual([8]);
      expect(await readIntegers(product.validity.buffer)).toEqual([1]);
      expect(await readIntegers(dsm.validity.buffer)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('matches Depth and DSM with a zero-weight front row and after a zero-only replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(fixture, centeredSheets([8, 5], [0, 0.75]), SINGLE_CELL, {
      id: 'zero-alpha-frame',
      ...CAMERA_RANGE
    });
    const settings = {minimumAlpha: 0, firstSurfaceOpacity: 0, minimumOpacity: 0};
    const profile = addProfile(
      fixture,
      source,
      'zero-alpha-profile',
      CELL_CENTER,
      {splatDepth: 'center'},
      settings
    );
    const depth = addCellDepth(fixture, source, settings);
    const dsm = addCellDSM(fixture, source, settings);
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({elevations: [5], rowStatus: [0]});
    expect(await readFloats(depth.first.depth.buffer)).toEqual([5]);
    expect(await readFloats(dsm.elevation.buffer)).toEqual([5]);

    const shallow = getSplatNadirCamera(SINGLE_CELL, {...CAMERA_RANGE, bottomElevation: 7});
    source.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(shallow), 4);
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({
      elevations: [0],
      opacity: [0],
      dispersion: [0],
      rowStatus: [1],
      validCount: [0]
    });
    expect(await readIntegers(depth.first.validity.buffer)).toEqual([0]);
    expect(await readIntegers(dsm.validity.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  [9, 2, 0.2, 0.8],
  [8, 5, 0.4, 0.9]
])('shares the default first-surface result for heights %s and %s', async (front, rear, frontAlpha, rearAlpha) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      centeredSheets([front, rear], [frontAlpha, rearAlpha]),
      SINGLE_CELL,
      {
        id: 'default-frame',
        ...CAMERA_RANGE
      }
    );
    const profile = addProfile(fixture, source, 'default-profile', CELL_CENTER, {}, {}, true);
    const dsm = addCellDSM(fixture, source);
    const depth = addCellDepth(fixture, source);
    const lowAlpha = addFrame(fixture, centeredSheets([9], [0.25]), SINGLE_CELL, {
      id: 'low-alpha-frame',
      ...CAMERA_RANGE
    });
    const expected = addProfile(
      fixture,
      lowAlpha,
      'default-expected',
      CELL_CENTER,
      {surface: 'expected'},
      {},
      true
    );
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({elevations: [rear], rowStatus: [0]});
    expect(await readFloats(dsm.elevation.buffer)).toEqual([rear]);
    expect(await readFloats(depth.first.depth.buffer)).toEqual([10 - rear]);
    expect(await readProfile(expected)).toMatchObject({
      elevations: [9],
      rowStatus: [0],
      opacity: [0.25]
    });
  } finally {
    fixture.destroy();
  }
});

it('keeps a representable exponent-scaled slope at the same cell centre as DSM', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const spacing = 2 ** -70;
    const grid = {...SINGLE_CELL, cellSize: spacing, northEdge: spacing};
    const source = addFrame(
      fixture,
      {
        positions: [0, spacing / 2, 5],
        scales: [spacing, 2 * spacing, 1],
        rotations: [1, 0, spacing, 0],
        opacities: [0.9]
      },
      grid,
      {id: 'extreme-slope-frame', ...CAMERA_RANGE}
    );
    const dsm = addCellDSM(fixture, source);
    const profile = addProfile(fixture, source, 'extreme-slope-profile', [
      spacing / 2,
      spacing / 2
    ]);
    await fixture.run();
    const result = await readProfile(profile);
    expect(result).toMatchObject({rowStatus: [0], candidateOverflow: [0]});
    expect(await readIntegers(dsm.validity.buffer)).toEqual([1]);
    // The limiting conditional slope is 2 / (5 * spacing) over a half-cell.
    expectFiniteNear(result.elevations[0], 5.2, 6e-6, 'scaled profile elevation');
    expectFiniteNear(
      (await readFloats(dsm.elevation.buffer))[0],
      5.2,
      6e-6,
      'scaled DSM elevation'
    );
  } finally {
    fixture.destroy();
  }
});

it('pairs station dispersion with the variance raster that used the same ray samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      {
        positions: [-0.5, 0.5, 5, -0.5, 0.5, 5],
        scales: [2, 1, 1, 2, 1, 1],
        rotations: [-1, 1].flatMap(sign => [
          Math.cos(Math.PI / 8),
          0,
          sign * Math.sin(Math.PI / 8),
          0
        ]),
        opacities: [0.5, 0.5]
      },
      SINGLE_CELL,
      {id: 'dispersion-frame', ...CAMERA_RANGE}
    );
    const integer = () => fixture.view('uint32', Uint32Array.of(7));
    const comparisons = (['center', 'ray-maximum'] as const).map(splatDepth => {
      const varianceRaster = fixture.view('float32', Float32Array.of(NaN));
      const standardDeviation = fixture.view('float32', Float32Array.of(NaN));
      const validity = integer();
      const variance = new GPUSplatDepthVariance({
        id: `variance-${splatDepth}`,
        frame: source.frame.port,
        ...(splatDepth === 'center' ? {splatDepth} : {splatDepth, scene: source.scene}),
        output: {
          variance: varianceRaster.view,
          standardDeviation: standardDeviation.view,
          validity: validity.view,
          status: {ambiguousCount: integer().view, candidateOverflow: integer().view}
        }
      });
      expect(variance.port).toMatchObject({splatDepth, depthKind: 'z'});
      expect(variance.port.variance).toBe(varianceRaster.view);
      fixture.graph.add(variance);
      const profile = addProfile(fixture, source, `dispersion-${splatDepth}`, CELL_CENTER, {
        surface: 'expected',
        splatDepth
      });
      const alpha = 0.5 * Math.exp(-0.2);
      // Both projected variances are 2.5. Ray maxima are 1.2 apart with weights in ratio 1:(1-alpha).
      const expected = splatDepth === 'center' ? 0 : (1.2 * Math.sqrt(1 - alpha)) / (2 - alpha);
      const expectedElevation = splatDepth === 'center' ? 5 : 5 + (0.6 * alpha) / (2 - alpha);
      return {standardDeviation, validity, profile, expected, expectedElevation};
    });
    await fixture.run();
    for (const {profile, standardDeviation, validity, expected, expectedElevation} of comparisons) {
      const result = await readProfile(profile);
      expect(result.rowStatus).toEqual([0]);
      expect(await readIntegers(validity.buffer)).toEqual([1]);
      expectFiniteNear(result.elevations[0], expectedElevation, 2e-5, 'station elevation');
      expectFiniteNear(result.dispersion[0], expected, 1e-5, 'station dispersion');
      expectFiniteNear(
        (await readFloats(standardDeviation.buffer))[0],
        expected,
        1e-5,
        'raster dispersion'
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('matches DSM when a subnormal axis is perpendicular to the nadir ray', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      {positions: [0, 0.5, 5], scales: [1, 1, 0.5], rotations: [2, 0, 1, 0], opacities: [0.9]},
      SINGLE_CELL,
      {id: 'perpendicular-axis-frame', lowPassVariance: 0.3, ...CAMERA_RANGE}
    );
    const dsm = addCellDSM(fixture, source);
    const profile = addProfile(fixture, source, 'perpendicular-axis-profile', CELL_CENTER);
    async function expectElevation() {
      const result = await readProfile(profile);
      expect(result).toMatchObject({
        rowStatus: [0],
        validCount: [1],
        dispersion: [0],
        candidateOverflow: [0]
      });
      expect(await readIntegers(dsm.validity.buffer)).toEqual([1]);
      // P_zx/P_zz = 1.44/2.08, and the station is half a cell east of the centre.
      expectFiniteNear(result.elevations[0], 5 - 9 / 26, 6e-6, 'profile elevation');
      expectFiniteNear(
        (await readFloats(dsm.elevation.buffer))[0],
        5 - 9 / 26,
        6e-6,
        'DSM elevation'
      );
      // X variance is .6² + (.8 * .5)² + .3, independent of the Y scale.
      expectFiniteNear(result.opacity[0], 0.9 * Math.exp(-0.25 / (2 * 0.82)), 6e-6, 'ray opacity');
      return result.elevations[0];
    }
    await fixture.run();
    const ordinaryElevation = await expectElevation();
    source.scales.buffer.write(Float32Array.of(1, 2 ** -140, 0.5));
    await fixture.run();
    expect(await expectElevation()).toBe(ordinaryElevation);
  } finally {
    fixture.destroy();
  }
});

it('reports numerical failure when a subnormal axis only rounds to perpendicular', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      {
        positions: [0, 0.5, 5],
        scales: [2 ** -140, 1, 2 ** -60],
        rotations: [2 ** 100, 0, 2 ** -60, 0],
        opacities: [0.9]
      },
      SINGLE_CELL,
      {id: 'rounded-perpendicular-frame', lowPassVariance: 0.3, ...CAMERA_RANGE}
    );
    const profile = addProfile(fixture, source, 'rounded-perpendicular-profile', CELL_CENTER);
    await fixture.run();
    const result = await readProfile(profile);
    // R_zx is about -2^-159. Its contribution to P_zx/P_zz is about -2, despite
    // rounding away in the rotation. Reporting a valid centre elevation would be wrong.
    expect(result).toMatchObject({
      elevations: [0],
      dispersion: [0],
      rowStatus: [GPU_SPLAT_ELEVATION_PROFILE_STATUS.NUMERICAL_FAILURE],
      validCount: [0],
      candidateOverflow: [0]
    });
    // Only the 0.3 low pass affects the projected X variance at float32 precision.
    expectFiniteNear(result.opacity[0], 0.9 * Math.exp(-0.25 / 0.6), 6e-6, 'retained ray opacity');
  } finally {
    fixture.destroy();
  }
});

it('keeps exactly zero thin-axis corrections for the shared quaternion regressions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rotations = [
      {quaternion: [1, 5, 5, 7], scale: [1, 1, 2 ** -14]},
      {quaternion: [1, 7, 5, 5], scale: [2 ** -14, 1, 1]}
    ];
    const profiles = rotations.map(({quaternion, scale}, index) => {
      const source = addFrame(
        fixture,
        {
          positions: [0.375, 0.5, 8],
          scales: scale,
          rotations: quaternion,
          opacities: [0.9]
        },
        SINGLE_CELL,
        {id: `thin-axis-frame-${index}`, lowPassVariance: 0.3, ...CAMERA_RANGE}
      );
      return addProfile(fixture, source, `thin-axis-profile-${index}`, CELL_CENTER);
    });
    await fixture.run();
    for (const profile of profiles) {
      const result = await readProfile(profile);
      expect(result).toMatchObject({rowStatus: [0], candidateOverflow: [0]});
      // Rzz or Rxx is exactly zero and the other two scales are equal.
      expectFiniteNear(result.elevations[0], 8, 6e-6, 'no vertical shear from the thin axis');
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves raster station loss and clears the inactive suffix on a shorter replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const plane = addBridgePlane(fixture);
    const east = 0.125;
    const north = 4.5;
    const line = fixture.view('float32', Float32Array.of(east, north, east, 2.5));
    const positions = fixture.graph.createDataView(line.view.buffer, {
      format: 'float32x2',
      length: 2
    });
    const stationCapacity = 4;
    const stationWords = fixture.view('float32', new Float32Array(2 * stationCapacity));
    const stations = fixture.graph.createDataView(stationWords.view.buffer, {
      format: 'float32x2',
      length: stationCapacity
    });
    const integer = () => fixture.view('uint32', Uint32Array.of(7));
    const rasterCount = integer();
    const rasterRequired = integer();
    const rasterOverflow = integer();
    const rasterStatus = {
      count: rasterCount.view,
      requiredCount: rasterRequired.view,
      overflow: rasterOverflow.view
    };
    fixture.graph.add(
      new GPURasterProfile({
        grid: plane.grid,
        values: plane.band,
        positions,
        lineOffsets: fixture.view('uint32', Uint32Array.of(0, 2)).view,
        parameters: fixture.view(
          'float32',
          getGPURasterProfileParameterValues(
            {spacing: 0.5, method: 'bilinear', noDataPolicy: 'propagate'},
            plane.grid
          )
        ).view,
        output: {samplePositions: stations, status: rasterStatus}
      })
    );
    const profile = addProfile(
      fixture,
      plane,
      'raster-station-profile',
      [],
      {
        stationCount: rasterStatus.count,
        stationStatus: rasterStatus,
        gridBounds: fixture.view('float32', getGPUSplatElevationProfileGridBounds(PLANE_GRID)).view
      },
      {},
      false,
      stations
    );
    // Adapt the real raster producer's loss flag to a completeness-only status on the GPU.
    const complete = fixture.view('uint32', Uint32Array.of(7), 4);
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'raster-station-completeness',
        operation: 'Raster station completeness fixture',
        invocationCount: 1,
        bindings: [
          {name: 'overflow', view: rasterStatus.overflow, type: 'u32', access: 'read'},
          {name: 'complete', view: complete.view, type: 'u32', access: 'read_write'}
        ],
        body: 'complete[completeOffset] = select(0u, 1u, overflow[overflowOffset] == 0u);'
      })
    );
    const certifiedProfile = addProfile(
      fixture,
      plane,
      'certified-raster-station-profile',
      [],
      {stationCount: rasterStatus.count, stationStatus: {complete: complete.view}},
      {},
      false,
      stations
    );
    async function expectStationStatus(count: number, required: number, overflow: number) {
      expect(await readIntegers(rasterCount.buffer)).toEqual([count]);
      expect(await readIntegers(rasterRequired.buffer)).toEqual([required]);
      expect(await readIntegers(rasterOverflow.buffer)).toEqual([overflow]);
      expect(await readIntegers(complete.buffer, 4)).toEqual([1 - overflow]);
      expect(await readIntegers(profile.stationOverflow!.buffer)).toEqual([overflow]);
      const result = await readProfile(profile);
      expect(result.validCount).toEqual([count]);
      expect(result.candidateOverflow).toEqual([overflow]);
      expect(await readProfile(certifiedProfile)).toEqual(result);
      expect(await readIntegers(certifiedProfile.stationOverflow!.buffer)).toEqual([overflow]);
      return result;
    }
    await fixture.run();
    const first = await expectStationStatus(4, 5, 1);
    expect(first.rowStatus).toEqual([0, 0, 0, 0]);
    expect(await readFloats(stationWords.buffer)).toEqual([
      east,
      north,
      east,
      4,
      east,
      3.5,
      east,
      3
    ]);

    line.buffer.write(Float32Array.of(east, north, east, 4));
    await fixture.run();
    const replay = await expectStationStatus(2, 2, 0);
    expect(replay.rowStatus).toEqual([0, 0, 5, 5]);
    expect(replay.elevations.slice(2)).toEqual([0, 0]);
    expect(replay.opacity.slice(2)).toEqual([0, 0]);
    expect(replay.dispersion.slice(2)).toEqual([0, 0]);
    expect((await readFloats(stationWords.buffer)).slice(4).every(Number.isNaN)).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('publishes the frame loss flag from an end-of-buffer zero-pair view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(fixture, centeredSheets([5], [0.9]), SINGLE_CELL, {
      id: 'zero-pair-frame',
      pairCapacity: 0,
      ...CAMERA_RANGE
    });
    const profile = addProfile(fixture, source, 'zero-pair-profile', CELL_CENTER);
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({
      elevations: [0],
      opacity: [0],
      rowStatus: [1],
      validCount: [0],
      candidateOverflow: [1]
    });
  } finally {
    fixture.destroy();
  }
});

it('flags an unrepresentable moment separately from the supplied scene validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const topElevation = 2 ** 80;
    const source = addFrame(fixture, centeredSheets([topElevation, 0], [0.5, 0.5]), SINGLE_CELL, {
      id: 'moment-overflow-frame',
      topElevation,
      bottomElevation: 0
    });
    const profile = addProfile(fixture, source, 'moment-overflow-profile', CELL_CENTER, {
      splatDepth: 'center'
    });
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({
      elevations: [0],
      opacity: [0.75],
      dispersion: [0],
      rowStatus: [6],
      validCount: [0],
      candidateOverflow: [0]
    });
    source.opacities.buffer.write(Float32Array.of(0.5, 0));
    await fixture.run();
    expect(await readProfile(profile)).toMatchObject({
      elevations: [topElevation],
      opacity: [0.5],
      dispersion: [0],
      rowStatus: [0],
      validCount: [1],
      candidateOverflow: [0]
    });
  } finally {
    fixture.destroy();
  }
});
