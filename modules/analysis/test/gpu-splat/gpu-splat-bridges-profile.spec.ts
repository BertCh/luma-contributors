// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPURasterProfileParameterValues,
  GPURasterProfile
} from '@luma-contributors/analysis/raster-analysis';
import {
  getGPUSplatElevationProfileGridBounds,
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  GPU_SPLAT_ELEVATION_PROFILE_STATUS,
  GPUSplatElevationProfile,
  GPUSplatToDSM
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addBridgePlane,
  getPlaneElevation,
  PLANE_ELEVATION_TOLERANCE,
  PLANE_GRID
} from './gpu-splat-bridges-elevation-fixture';
import {
  addBridgeFrame,
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it.each([6, 4])('shares GPU-generated stations at raster capacity %i', async stationCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const plane = addBridgePlane(fixture);
    const east = 0.125;
    const startNorth = 4.5;
    const spacing = 0.5;
    const requiredStations = 5;
    const positionWords = fixture.view('float32', Float32Array.of(east, startNorth, east, 2.5));
    const positions = fixture.graph.createDataView(positionWords.view.buffer, {
      format: 'float32x2',
      length: 2
    });
    const stationWords = bridgeFloat(fixture, 2 * stationCount);
    const stations = fixture.graph.createDataView(stationWords.view.buffer, {
      format: 'float32x2',
      length: stationCount
    });
    const rasterElevation = bridgeFloat(fixture, stationCount);
    const distances = bridgeFloat(fixture, stationCount);
    const rasterOverflow = bridgeUint(fixture);
    const rasterCount = bridgeUint(fixture);
    const rasterStatus = {count: rasterCount.view, overflow: rasterOverflow.view};
    const requiredCount = bridgeUint(fixture);
    fixture.graph.add(
      new GPURasterProfile({
        grid: plane.grid,
        values: plane.band,
        positions,
        lineOffsets: fixture.view('uint32', Uint32Array.of(0, 2)).view,
        parameters: fixture.view(
          'float32',
          getGPURasterProfileParameterValues(
            {spacing, method: 'bilinear', noDataPolicy: 'propagate'},
            plane.grid
          )
        ).view,
        output: {
          samplePositions: stations,
          sampleDistances: distances.view,
          sampleValues: rasterElevation.view,
          status: {...rasterStatus, requiredCount: requiredCount.view}
        }
      })
    );
    const splatElevation = bridgeFloat(fixture, stationCount);
    const rowStatus = bridgeUint(fixture, stationCount);
    const splatCount = bridgeUint(fixture);
    const candidateOverflow = bridgeUint(fixture);
    const stationOverflow = bridgeUint(fixture);
    const liveStations = Math.min(stationCount, requiredStations);
    const stationLoss = Number(stationCount < requiredStations);
    fixture.graph.add(
      new GPUSplatElevationProfile({
        frame: plane.frame.port,
        scene: plane.scene,
        stations,
        stationCount: rasterCount.view,
        stationStatus: rasterStatus,
        splatDepth: 'ray-maximum',
        gridBounds: fixture.view('float32', getGPUSplatElevationProfileGridBounds(PLANE_GRID)).view,
        output: {
          elevations: splatElevation.view,
          opacity: bridgeFloat(fixture, stationCount).view,
          dispersion: bridgeFloat(fixture, stationCount).view,
          rowStatus: rowStatus.view,
          status: {
            validCount: splatCount.view,
            candidateOverflow: candidateOverflow.view,
            stationOverflow: stationOverflow.view
          }
        }
      })
    );
    await fixture.run();
    const [raster, direct, along, flags, rasterSize, rasterLoss, directSize, directLoss] =
      await Promise.all([
        readFloats(rasterElevation.buffer),
        readFloats(splatElevation.buffer),
        readFloats(distances.buffer),
        readIntegers(rowStatus.buffer),
        readIntegers(rasterCount.buffer),
        readIntegers(rasterOverflow.buffer),
        readIntegers(splatCount.buffer),
        readIntegers(candidateOverflow.buffer)
      ]);
    expect(
      [rasterSize, rasterLoss, directSize, directLoss],
      'raster and splat counts and overflow'
    ).toEqual([[liveStations], [stationLoss], [liveStations], [stationLoss]]);
    expect(await readIntegers(stationOverflow.buffer), 'station-side loss').toEqual([stationLoss]);
    expect(
      await readIntegers(requiredCount.buffer),
      'station demand includes the endpoint'
    ).toEqual([requiredStations]);
    const stationCoordinates = await readFloats(stationWords.buffer);
    expect(stationCoordinates, 'raster prefix and inactive station tail').toEqual([
      ...Array.from({length: liveStations}, (_, index) => [
        east,
        startNorth - index * spacing
      ]).flat(),
      ...Array(2 * (stationCount - liveStations)).fill(NaN)
    ]);
    const inactiveRows = Array(stationCount - liveStations).fill(
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.INACTIVE
    );
    expect(flags, 'direct row codes').toEqual([
      ...Array(liveStations).fill(GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID),
      ...inactiveRows
    ]);
    expect(direct.slice(liveStations), 'inactive rows have no elevation').toEqual(
      Array(stationCount - liveStations).fill(0)
    );
    for (let index = 0; index < liveStations; index++) {
      const north = startNorth - index * spacing;
      const expected = getPlaneElevation(east, north);
      // The line misses all cell centres. Nearest-neighbour interpolation or a flipped row
      // axis cannot recover this affine plane at the exact stations.
      expectBridgeNear(along[index], index * spacing, 0, `station ${index} distance`);
      expectBridgeNear(
        raster[index],
        expected,
        PLANE_ELEVATION_TOLERANCE,
        `station ${index} raster`
      );
      expectBridgeNear(
        direct[index],
        expected,
        PLANE_ELEVATION_TOLERANCE,
        `station ${index} splat`
      );
      expectBridgeNear(
        raster[index],
        direct[index],
        2 * PLANE_ELEVATION_TOLERANCE,
        `station ${index} agreement`
      );
    }
    plane.mask.buffer.write(Uint32Array.of(0, 0));
    await fixture.run();
    const maskedRaster = await readFloats(rasterElevation.buffer);
    expect(maskedRaster.every(Number.isNaN), `masked raster profile: ${maskedRaster}`).toBe(true);
    expect(await readIntegers(rasterCount.buffer), 'sampling geometry survives replay').toEqual([
      liveStations
    ]);
    expect(await readIntegers(splatCount.buffer), 'valid direct stations on replay').toEqual([0]);
    expect(
      await readFloats(splatElevation.buffer),
      'direct profile clears invalid elevations'
    ).toEqual(Array(stationCount).fill(0));
    expect(
      await readIntegers(candidateOverflow.buffer),
      'station overflow survives a DSM replay'
    ).toEqual([stationLoss]);
    expect(await readIntegers(rowStatus.buffer), 'direct row codes on replay').toEqual([
      ...Array(liveStations).fill(GPU_SPLAT_ELEVATION_PROFILE_STATUS.NO_SURFACE),
      ...inactiveRows
    ]);

    plane.mask.buffer.write(Uint32Array.of(1, 1));
    positionWords.buffer.write(Float32Array.of(east, startNorth, east, startNorth - spacing));
    await fixture.run();
    expect(await readIntegers(rasterCount.buffer), 'shortened line emits two stations').toEqual([
      2
    ]);
    expect(await readIntegers(splatCount.buffer), 'direct profile counts the live prefix').toEqual([
      2
    ]);
    expect(
      await readIntegers(rowStatus.buffer),
      'shortened line clears the old station suffix'
    ).toEqual([
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID,
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID,
      ...Array(stationCount - 2).fill(GPU_SPLAT_ELEVATION_PROFILE_STATUS.INACTIVE)
    ]);
    expect((await readFloats(splatElevation.buffer)).slice(2), 'inactive elevations clear').toEqual(
      Array(stationCount - 2).fill(0)
    );
    for (const loss of [rasterOverflow, candidateOverflow, stationOverflow]) {
      expect(await readIntegers(loss.buffer), 'shortened line clears loss').toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    cellSize: 3.9,
    endEast: 3.8999998569488525,
    expectedStatus: GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID
  },
  {cellSize: 1, endEast: 1, expectedStatus: GPU_SPLAT_ELEVATION_PROFILE_STATUS.OUTSIDE}
])('handles station $endEast at the edge of a $cellSize m cell', async ({
  cellSize,
  endEast,
  expectedStatus
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const splatGrid = {width: 1, height: 1, cellSize, westEdge: 0, northEdge: 1};
    const grid = getRasterGridAffineFromSplatGrid(splatGrid);
    const {scene} = makeBridgeScene(fixture, {
      positions: [2, -0.95, 5],
      scales: [10, 10, 0.01],
      rotations: [1, 0, 0, 0],
      opacities: [0.9]
    });
    const camera = getSplatNadirCamera(splatGrid, {topElevation: 10, bottomElevation: 0});
    const {frame} = addBridgeFrame(fixture, scene, camera, 1, 1);
    const elevation = bridgeFloat(fixture, 1);
    const validity = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatToDSM({
        frame: frame.port,
        scene,
        output: {
          elevations: elevation.view,
          validity: validity.view,
          status: {
            validCount: bridgeUint(fixture).view,
            candidateOverflow: bridgeUint(fixture).view
          }
        }
      })
    );
    const words = fixture.view('float32', Float32Array.of(0.5, 0.5, endEast, 0.5));
    const stationWords = bridgeFloat(fixture, 4);
    const stations = fixture.graph.createDataView(stationWords.view.buffer, {
      format: 'float32x2',
      length: 2
    });
    const raster = bridgeFloat(fixture, 2);
    const direct = bridgeFloat(fixture, 2);
    const rowStatus = bridgeUint(fixture, 2);
    const rasterOverflow = bridgeUint(fixture);
    const rasterCount = bridgeUint(fixture);
    const rasterStatus = {count: rasterCount.view, overflow: rasterOverflow.view};
    fixture.graph.add(
      new GPURasterProfile({
        grid,
        values: {
          id: 'edge-dsm',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view},
          validity: validity.view
        },
        positions: fixture.graph.createDataView(words.view.buffer, {
          format: 'float32x2',
          length: 2
        }),
        lineOffsets: fixture.view('uint32', Uint32Array.of(0, 2)).view,
        parameters: fixture.view(
          'float32',
          getGPURasterProfileParameterValues({spacing: 8, method: 'nearest'}, grid)
        ).view,
        output: {
          samplePositions: stations,
          sampleValues: raster.view,
          status: rasterStatus
        }
      })
    );
    const directCount = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatElevationProfile({
        frame: frame.port,
        scene,
        stations,
        stationCount: rasterCount.view,
        stationStatus: rasterStatus,
        gridBounds: fixture.view('float32', getGPUSplatElevationProfileGridBounds(splatGrid)).view,
        output: {
          elevations: direct.view,
          opacity: bridgeFloat(fixture, 2).view,
          dispersion: bridgeFloat(fixture, 2).view,
          rowStatus: rowStatus.view,
          status: {validCount: directCount.view, candidateOverflow: bridgeUint(fixture).view}
        }
      })
    );
    await fixture.run();
    expect(await readFloats(stationWords.buffer), 'exact GPU endpoint').toEqual([
      0.5,
      0.5,
      endEast,
      0.5
    ]);
    expect(await readIntegers(rasterOverflow.buffer), 'both stations fit').toEqual([0]);
    expect(await readFloats(raster.buffer), 'the raster clamps stations at its outer edge').toEqual(
      [5, 5]
    );
    expect(await readIntegers(rowStatus.buffer), 'splat half-open extent codes').toEqual([
      GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID,
      expectedStatus
    ]);
    const inside = expectedStatus === GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID;
    expect(
      await readFloats(direct.buffer),
      'authored extent preserves the interior float32 endpoint'
    ).toEqual([5, inside ? 5 : 0]);
    expect(await readIntegers(directCount.buffer), 'valid direct stations').toEqual([
      inside ? 2 : 1
    ]);
  } finally {
    fixture.destroy();
  }
});
