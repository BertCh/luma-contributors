// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUIsolinesParameterValues,
  GPUIsolines,
  GPU_RASTER_ZONAL_STATISTICS_NO_ZONE,
  GPURasterZonalStatistics
} from '@luma-contributors/analysis/raster-analysis';
import {
  getSplatSliceCamera,
  GPUSplatCrossSection
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addBridgeFrame,
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it('contours a slice Gaussian and aggregates its density in a five-cell zone', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 25;
    const height = 25;
    const cells = width * height;
    const cellSize = 0.125;
    const centerEast = 2;
    const centerNorth = 3.25;
    const west = centerEast - (width * cellSize) / 2;
    const south = 3 - (height * cellSize) / 2;
    const opacity = 0.8;
    const sigma = 0.95;
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [centerEast, centerNorth, 0],
      scales: [sigma, sigma, sigma],
      rotations: [1, 0, 0, 0],
      opacities: [opacity]
    });
    // GPUIsolines requires rows increasing north. Centre samples are half a cell
    // inside the outer extent of this horizontal slice on z = 0.
    const camera = getSplatSliceCamera({
      origin: [west, south, 0],
      columnDirection: [1, 0, 0],
      rowDirection: [0, 1, 0],
      pixelSize: cellSize
    });
    const grid = {
      width,
      height,
      affine: [cellSize, 0, west, 0, cellSize, south],
      pixelInterpretation: 'area'
    } as const;
    const {frame} = addBridgeFrame(fixture, scene, camera, width, height);
    const density = bridgeFloat(fixture, cells);
    const validity = bridgeUint(fixture, cells);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatCrossSection({
        frame: frame.port,
        output: {
          fieldDensity: density.view,
          occupancy: bridgeFloat(fixture, cells).view,
          validity: validity.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    const band = {
      id: 'slice-density',
      format: 'float32',
      storage: {kind: 'buffer', values: density.view},
      validity: validity.view
    } as const;
    const segmentCapacity = 128;
    const segmentWords = bridgeFloat(fixture, 4 * segmentCapacity);
    const segments = fixture.graph.createDataView(segmentWords.view.buffer, {
      format: 'float32x4',
      length: segmentCapacity
    });
    const levelIds = bridgeUint(fixture, segmentCapacity);
    const contourCount = bridgeUint(fixture);
    const contourOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUIsolines({
        grid,
        values: band,
        levels: fixture.view('float32', Float32Array.of(opacity * Math.exp(-0.5))).view,
        parameters: fixture.view(
          'float32',
          getGPUIsolinesParameterValues(
            {
              levelCount: 1,
              extent: [west, south, west + width * cellSize, south + height * cellSize]
            },
            grid
          )
        ).view,
        output: {
          segments,
          segmentLevels: levelIds.view,
          status: {count: contourCount.view, overflow: contourOverflow.view}
        }
      })
    );
    const zoneIds = new Uint32Array(cells).fill(GPU_RASTER_ZONAL_STATISTICS_NO_ZONE);
    const centerCell =
      Math.floor((centerNorth - south) / cellSize) * width +
      Math.floor((centerEast - west) / cellSize);
    for (const offset of [0, -1, 1, -width, width]) zoneIds[centerCell + offset] = 0;
    const means = bridgeFloat(fixture, 1);
    const valueCounts = bridgeUint(fixture);
    const incomplete = bridgeUint(fixture);
    fixture.graph.add(
      new GPURasterZonalStatistics({
        grid,
        values: band,
        zones: fixture.view('uint32', zoneIds).view,
        zoneCapacity: 1,
        producerOverflow: candidateOverflow.view,
        output: {
          means: means.view,
          valueCounts: valueCounts.view,
          status: {incomplete: incomplete.view}
        }
      })
    );
    await fixture.run();
    // A radius of 7.6 cells crosses each of the fifteen horizontal and fifteen vertical
    // sample lines twice. No corner is on the contour, so 60 edge crossings give 60 segments.
    const expectedSegments = 60;
    expect(await readIntegers(contourCount.buffer), 'closed contour segment count').toEqual([
      expectedSegments
    ]);
    expect(await readIntegers(contourOverflow.buffer), 'contour capacity').toEqual([0]);
    expect(
      (await readIntegers(levelIds.buffer)).slice(0, expectedSegments),
      'contour level IDs'
    ).toEqual(Array(expectedSegments).fill(0));
    const endpoints = await readFloats(segmentWords.buffer);
    // Along an edge |f''| <= opacity / sigma². Linear interpolation error is <= h²|f''|/8.
    // Inverting the radial Gaussian around one sigma turns that into <0.0035 m; allow 0.004 m.
    // Treating the supplied extent as sample centres would shift the contour by half a cell.
    for (let index = 0; index < 4 * expectedSegments; index += 2) {
      const [east, north] = [endpoints[index], endpoints[index + 1]];
      expectBridgeNear(
        Math.hypot(east - centerEast, north - centerNorth),
        sigma,
        0.004,
        `contour vertex ${index / 2} at (${east}, ${north})`
      );
    }
    // Endpoints on a shared raster edge have canonical coordinates. Walk each segment once.
    const nextVertex = new Map<string, string>();
    for (let index = 0; index < 4 * expectedSegments; index += 4) {
      const start = endpoints.slice(index, index + 2).join(',');
      const end = endpoints.slice(index + 2, index + 4).join(',');
      expect(nextVertex.has(start), `unique outgoing segment at ${start}`).toBe(false);
      nextVertex.set(start, end);
    }
    const first = endpoints.slice(0, 2).join(',');
    const visited = new Set<string>();
    let current: string | undefined = first;
    while (current !== undefined && !visited.has(current)) {
      visited.add(current);
      current = nextVertex.get(current);
    }
    expect([visited.size, current], 'all 60 directed segments form a single closed ring').toEqual([
      expectedSegments,
      first
    ]);
    expect(await readIntegers(valueCounts.buffer), 'zone valid support').toEqual([5]);
    expect(await readIntegers(incomplete.buffer), 'zone completeness').toEqual([0]);
    expectBridgeNear(
      (await readFloats(means.buffer))[0],
      (opacity * (1 + 4 * Math.exp(-0.5 * (cellSize / sigma) ** 2))) / 5,
      2e-6,
      'five-cell Gaussian mean'
    );
    mask.buffer.write(Uint32Array.of(0));
    await fixture.run();
    expect(await readIntegers(contourCount.buffer), 'empty slice produces no contour').toEqual([0]);
    expect(await readIntegers(contourOverflow.buffer), 'empty contour capacity').toEqual([0]);
    expect(
      await readIntegers(valueCounts.buffer),
      'empty slice has zero valid zone samples'
    ).toEqual([0]);
    expect(await readFloats(means.buffer), 'no data differs from zero density').toEqual([NaN]);
    expect(await readIntegers(incomplete.buffer), 'an empty zone is still complete').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('suppresses incomplete zonal means after a slice walk loses a candidate, then recovers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    } as const;
    const camera = getSplatSliceCamera({
      origin: [0, 0, 0],
      columnDirection: [1, 0, 0],
      rowDirection: [0, 1, 0],
      pixelSize: 1
    });
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [0.5, 0.5, 0, 0.5, 0.5, 0],
      scales: [1, 1, 1, 1, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.8, 0.8]
    });
    const {frame, overflow: frameOverflow} = addBridgeFrame(fixture, scene, camera, 1, 1);
    const density = bridgeFloat(fixture, 1);
    const validity = bridgeUint(fixture);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatCrossSection({
        frame: frame.port,
        maximumTileSplats: 1,
        output: {
          fieldDensity: density.view,
          occupancy: bridgeFloat(fixture, 1).view,
          validity: validity.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    const means = bridgeFloat(fixture, 1);
    const valueCounts = bridgeUint(fixture);
    const incomplete = bridgeUint(fixture);
    fixture.graph.add(
      new GPURasterZonalStatistics({
        grid,
        zoneCapacity: 1,
        values: {
          id: 'bounded-density',
          format: 'float32',
          storage: {kind: 'buffer', values: density.view},
          validity: validity.view
        },
        zones: fixture.view('uint32', Uint32Array.of(0)).view,
        producerOverflow: candidateOverflow.view,
        output: {
          means: means.view,
          valueCounts: valueCounts.view,
          status: {incomplete: incomplete.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(frameOverflow.buffer), 'pair capacity is sufficient').toEqual([0]);
    expect(
      await readIntegers(candidateOverflow.buffer),
      'section walk dropped one listed candidate'
    ).toEqual([1]);
    expect(await readIntegers(incomplete.buffer), 'zonal statistics receives source loss').toEqual([
      1
    ]);
    expect(await readIntegers(valueCounts.buffer), 'incomplete zone counts are suppressed').toEqual(
      [0xffffffff]
    );
    expect(await readFloats(means.buffer), 'the partial mean must not be published').toEqual([NaN]);

    mask.buffer.write(Uint32Array.of(1, 0));
    await fixture.run();
    expect(await readIntegers(candidateOverflow.buffer), 'sole candidate fits on replay').toEqual([
      0
    ]);
    expect(await readIntegers(incomplete.buffer), 'complete on replay').toEqual([0]);
    expect(await readIntegers(valueCounts.buffer), 'one usable density sample').toEqual([1]);
    expectBridgeNear(
      (await readFloats(means.buffer))[0],
      0.8,
      2e-6,
      'complete centre density mean'
    );
  } finally {
    fixture.destroy();
  }
});
