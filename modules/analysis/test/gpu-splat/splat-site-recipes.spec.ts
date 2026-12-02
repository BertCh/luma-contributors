// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUPointCloudCoverageValidity,
  GPUPointCloudSMRF,
  GPUPointCloudSurfaces,
  type PointCloudRasterGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPUSplatChangeDetectionParameterValues,
  GPUSplatChangeDetection,
  GPU_SPLAT_CHANGE_CLASS_APPEARED,
  GPU_SPLAT_CHANGE_CLASS_GAIN,
  GPU_SPLAT_CHANGE_CLASS_LOSS,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {bridgeFloat, bridgeUint, makeBridgeScene} from './gpu-splat-bridges-fixture';

it('classifies a decoded splat plane and integrates signed DTM cut and fill on supported cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      origin: [0, 0],
      width: 3,
      height: 2,
      cellSize: 2,
      rowDirection: 'south'
    } satisfies PointCloudRasterGrid;
    const {width, height, cellSize} = grid;
    const cellCount = width * height;
    // North-up cells centred at east = 1, 3, 5 and north = 3, 1.
    // Terrain z = 8 + east + north/2. The last cell has no decoded point.
    const plane = [10.5, 12.5, 14.5, 9.5, 11.5];
    const {scene} = makeBridgeScene(fixture, {
      positions: plane.flatMap((elevation, cell) => [
        ((cell % width) + 0.5) * cellSize,
        (height - Math.floor(cell / width) - 0.5) * cellSize,
        elevation
      ]),
      scales: new Array<number>(3 * plane.length).fill(1),
      rotations: plane.flatMap(() => [1, 0, 0, 0]),
      opacities: new Array<number>(plane.length).fill(1)
    });
    const floatCells = () => bridgeFloat(fixture, cellCount);
    const cellFlags = () => bridgeUint(fixture, cellCount);
    const groundClass = 2;
    const classified = bridgeUint(fixture, plane.length);
    fixture.graph.add(
      new GPUPointCloudSMRF({
        positions: scene.positions,
        classifications: fixture.view('uint32', new Uint32Array(plane.length).fill(1)).view,
        grid,
        window: cellSize,
        slope: 1,
        threshold: 6,
        groundClass,
        output: {
          groundSurface: floatCells().view,
          groundMask: bridgeUint(fixture, plane.length).view,
          outputClassifications: classified.view,
          status: bridgeUint(fixture, plane.length).view
        }
      })
    );
    const terrain = floatCells();
    const coverage = cellFlags();
    fixture.graph.add(
      new GPUPointCloudSurfaces({
        positions: scene.positions,
        classifications: classified.view,
        groundClass,
        grid,
        output: {
          terrain: terrain.view,
          surface: floatCells().view,
          canopy: floatCells().view,
          coverage: coverage.view
        }
      })
    );
    const terrainValidity = cellFlags();
    fixture.graph.add(
      new GPUPointCloudCoverageValidity({
        coverage: coverage.view,
        output: {
          terrainValidity: terrainValidity.view,
          surfaceValidity: cellFlags().view,
          canopyValidity: cellFlags().view
        }
      })
    );

    // The co-registered design z = 11 + north/2 crosses at east = 3.
    const design = fixture.view('float32', Float32Array.of(12.5, 12.5, 12.5, 11.5, 11.5, 11.5));
    const difference = floatCells();
    const validity = cellFlags();
    const changeClass = cellFlags();
    const fillVolume = bridgeFloat(fixture, 1);
    const cutVolume = bridgeFloat(fixture, 1);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width,
        height,
        surfaceKind: 'elevation',
        before: {surface: terrain.view, validity: terrainValidity.view},
        after: {
          surface: design.view,
          validity: fixture.view('uint32', new Uint32Array(cellCount).fill(1)).view
        },
        parameters: fixture.view(
          'float32',
          getGPUSplatChangeDetectionParameterValues({cellArea: cellSize ** 2})
        ).view,
        output: {
          difference: difference.view,
          levelOfDetection: floatCells().view,
          significance: floatCells().view,
          changeClass: changeClass.view,
          validity: validity.view,
          status: {
            changedCount: bridgeUint(fixture).view,
            nonfinitePixelCount: bridgeUint(fixture).view,
            gainCount: bridgeUint(fixture).view,
            lossCount: bridgeUint(fixture).view,
            candidateOverflow: candidateOverflow.view,
            gainVolume: fillVolume.view,
            lossVolume: cutVolume.view
          }
        }
      })
    );
    await fixture.run();

    expect(await readIntegers(classified.buffer)).toEqual(plane.map(() => groundClass));
    expect(await readIntegers(terrainValidity.buffer)).toEqual([1, 1, 1, 1, 1, 0]);
    expect((await readFloats(terrain.buffer)).slice(0, plane.length)).toEqual(plane);
    expect(await readIntegers(validity.buffer)).toEqual([1, 1, 1, 1, 1, 0]);
    expect((await readFloats(difference.buffer)).slice(0, plane.length)).toEqual([2, 0, -2, 2, 0]);
    expect(await readIntegers(changeClass.buffer)).toEqual([
      GPU_SPLAT_CHANGE_CLASS_GAIN,
      GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
      GPU_SPLAT_CHANGE_CLASS_LOSS,
      GPU_SPLAT_CHANGE_CLASS_GAIN,
      GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
      GPU_SPLAT_CHANGE_CLASS_APPEARED
    ]);
    // Two supported fill cells and one supported cut cell, each with 4 square metres.
    expect(await readFloats(fillVolume.buffer)).toEqual([16]);
    expect(await readFloats(cutVolume.buffer)).toEqual([-8]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
