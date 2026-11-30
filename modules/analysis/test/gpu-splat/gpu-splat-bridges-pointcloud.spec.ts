// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getRasterMetadataFromPointCloudGrid,
  GPUPointCloudSurfaces,
  GPU_POINT_CLOUD_COVERAGE_ANY_POINT,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  type PointCloudRasterGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getSplatNadirCamera,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPU_SPLAT_VIEWSHED_STATUS_INVALID,
  GPU_SPLAT_VIEWSHED_STATUS_VISIBLE,
  GPUSplatViewshed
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

it('unprojects nadir splat depth into a point-cloud surface on the DSM grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const plane = addBridgePlane(fixture);
    const {width, height, cellSize, westEdge, northEdge} = PLANE_GRID;
    const pixels = width * height;
    const depth = bridgeFloat(fixture, pixels);
    const depthValidity = bridgeUint(fixture, pixels);
    const depthOverflow = bridgeUint(fixture);
    const depthProducer = new GPUSplatDepth({
      frame: plane.frame.port,
      scene: plane.scene,
      splatDepth: 'ray-maximum',
      output: {
        firstSurface: {depth: depth.view, validity: depthValidity.view},
        status: {candidateOverflow: depthOverflow.view}
      }
    });
    fixture.graph.add(depthProducer);
    const depthRaster = depthProducer.port.firstSurface!;
    expect(depthRaster.statistic, 'typed raster identifies its depth statistic').toBe(
      'firstSurface'
    );
    const positions = fixture.view('float32x3', new Float32Array(3 * pixels).fill(NaN));
    const pointValidity = bridgeUint(fixture, pixels);
    const pointInvalid = bridgeUint(fixture);
    const pointOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        depthRaster,
        output: {
          positions: positions.view,
          validity: pointValidity.view,
          status: {invalidDepthCount: pointInvalid.view, candidateOverflow: pointOverflow.view}
        }
      })
    );
    const pointGrid = {
      origin: [westEdge, northEdge - height * cellSize],
      cellSize,
      width,
      height,
      rowDirection: 'south'
    } satisfies PointCloudRasterGrid;
    expect(
      getRasterMetadataFromPointCloudGrid(pointGrid),
      'point and DSM grids cover identical cells'
    ).toEqual(plane.grid);
    const pointSurface = bridgeFloat(fixture, pixels);
    const coverage = bridgeUint(fixture, pixels);
    const groundClass = 2;
    fixture.graph.add(
      new GPUPointCloudSurfaces({
        positions: positions.view,
        classifications: fixture.view('uint32', new Uint32Array(pixels).fill(groundClass)).view,
        groundClass,
        grid: pointGrid,
        output: {
          terrain: bridgeFloat(fixture, pixels).view,
          surface: pointSurface.view,
          canopy: bridgeFloat(fixture, pixels).view,
          coverage: coverage.view
        }
      })
    );
    await fixture.run();
    const [points, surface, dsm, cellCoverage, pointFlags, invalid, loss] = await Promise.all([
      readFloats(positions.buffer),
      readFloats(pointSurface.buffer),
      readFloats(plane.elevations.buffer),
      readIntegers(coverage.buffer),
      readIntegers(pointValidity.buffer),
      readIntegers(pointInvalid.buffer),
      readIntegers(pointOverflow.buffer)
    ]);
    expect([invalid, loss], 'unprojection invalid rows and candidate loss').toEqual([[0], [0]]);
    expect(pointFlags, 'one valid position per nadir cell').toEqual(Array(pixels).fill(1));
    expect(cellCoverage, 'point and classified-ground coverage').toEqual(
      Array(pixels).fill(GPU_POINT_CLOUD_COVERAGE_ANY_POINT | GPU_POINT_CLOUD_COVERAGE_GROUND)
    );
    for (let index = 0; index < pixels; index++) {
      const east = westEdge + ((index % width) + 0.5) * cellSize;
      const north = northEdge - (Math.floor(index / width) + 0.5) * cellSize;
      const elevation = getPlaneElevation(east, north);
      // Mapping the north edge to the lower-left point-cloud origin moves the points off
      // the grid. An unprojection that assigns camera depth to world z fails the plane.
      expectBridgeNear(points[3 * index], east, 1e-6, `point ${index} east`);
      expectBridgeNear(points[3 * index + 1], north, 1e-6, `point ${index} north`);
      expectBridgeNear(
        points[3 * index + 2],
        elevation,
        PLANE_ELEVATION_TOLERANCE,
        `point ${index} z`
      );
      expectBridgeNear(
        surface[index],
        elevation,
        PLANE_ELEVATION_TOLERANCE,
        `cell ${index} surface`
      );
      expectBridgeNear(
        surface[index],
        dsm[index],
        2 * PLANE_ELEVATION_TOLERANCE,
        `cell ${index} DSM agreement`
      );
    }
    plane.mask.buffer.write(Uint32Array.of(0, 0));
    await fixture.run();
    expect(await readIntegers(pointValidity.buffer), 'all unprojected rows are holes').toEqual(
      Array(pixels).fill(0)
    );
    expect(await readFloats(positions.buffer), 'all unprojected XYZ words are cleared').toEqual(
      Array(3 * pixels).fill(NaN)
    );
    expect(await readIntegers(coverage.buffer), 'point surface coverage after replay').toEqual(
      Array(pixels).fill(0)
    );
    expect(await readFloats(pointSurface.buffer), 'uncovered surface after replay').toEqual(
      Array(pixels).fill(0)
    );
  } finally {
    fixture.destroy();
  }
});

it('distinguishes a depth hole from a valid ground point at the local origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, cellSize: 1, westEdge: -0.5, northEdge: 0.5},
      {topElevation: 5, bottomElevation: -1}
    );
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [0, 0, 0],
      scales: [0.25, 0.25, 0.01],
      rotations: [1, 0, 0, 0],
      opacities: [0.8],
      mask: [0]
    });
    const {frame} = addBridgeFrame(fixture, scene, camera, 1, 1);
    const depthProducer = new GPUSplatDepth({
      frame: frame.port,
      output: {
        firstSurface: {depth: bridgeFloat(fixture, 1).view, validity: bridgeUint(fixture).view},
        status: {candidateOverflow: bridgeUint(fixture).view}
      }
    });
    fixture.graph.add(depthProducer);
    const positions = fixture.view('float32x3', new Float32Array(3).fill(123));
    const pointValidity = bridgeUint(fixture);
    const pointsStatus = {
      invalidDepthCount: bridgeUint(fixture).view,
      candidateOverflow: bridgeUint(fixture).view
    };
    fixture.graph.add(
      new GPUSplatDepthToPointCloud({
        depthRaster: depthProducer.port.firstSurface!,
        output: {positions: positions.view, validity: pointValidity.view, status: pointsStatus}
      })
    );
    const coverage = bridgeUint(fixture);
    const groundClass = 2;
    fixture.graph.add(
      new GPUPointCloudSurfaces({
        positions: positions.view,
        classifications: fixture.view('uint32', Uint32Array.of(groundClass)).view,
        groundClass,
        grid: {width: 1, height: 1, cellSize: 1, origin: [-0.5, -0.5], rowDirection: 'south'},
        output: {
          terrain: bridgeFloat(fixture, 1).view,
          surface: bridgeFloat(fixture, 1).view,
          canopy: bridgeFloat(fixture, 1).view,
          coverage: coverage.view
        }
      })
    );
    // The target point is on the surface, so its source splat is outside the open sight segment.
    const targetCode = bridgeUint(fixture);
    const visibleCount = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatViewshed({
        frame: frame.port,
        targets: positions.view,
        targetValidity: pointValidity.view,
        targetStatus: pointsStatus,
        output: {
          transmittance: bridgeFloat(fixture, 1).view,
          targetStatus: targetCode.view,
          status: {visibleCount: visibleCount.view, candidateOverflow: bridgeUint(fixture).view}
        }
      })
    );

    async function check(hasSurface: boolean) {
      await fixture.run();
      expect(await readFloats(positions.buffer), 'producer XYZ').toEqual(
        hasSurface ? [0, 0, 0] : [NaN, NaN, NaN]
      );
      expect(await readIntegers(pointValidity.buffer), 'depth point validity').toEqual([
        Number(hasSurface)
      ]);
      expect(await readIntegers(coverage.buffer), 'point and classified-ground coverage').toEqual([
        hasSurface ? GPU_POINT_CLOUD_COVERAGE_ANY_POINT | GPU_POINT_CLOUD_COVERAGE_GROUND : 0
      ]);
      expect(await readIntegers(targetCode.buffer), 'viewshed target code').toEqual([
        hasSurface ? GPU_SPLAT_VIEWSHED_STATUS_VISIBLE : GPU_SPLAT_VIEWSHED_STATUS_INVALID
      ]);
      expect(await readIntegers(visibleCount.buffer), 'viewshed visible targets').toEqual([
        Number(hasSurface)
      ]);
    }

    await check(false);
    mask.buffer.write(Uint32Array.of(1));
    await check(true);
    mask.buffer.write(Uint32Array.of(0));
    await check(false);
  } finally {
    fixture.destroy();
  }
});
