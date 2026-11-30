// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUTerrainDerivativesParameterValues,
  GPUTerrainDerivatives
} from '@luma-contributors/analysis/gpu-terrain';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addBridgePlane,
  getPlaneElevation,
  PLANE_ASPECT,
  PLANE_ELEVATION_TOLERANCE,
  PLANE_GRID,
  PLANE_SLOPE
} from './gpu-splat-bridges-elevation-fixture';
import {bridgeFloat, bridgeUint, expectBridgeNear} from './gpu-splat-bridges-fixture';

it('keeps the splat DSM on the GPU for north-up slope, aspect and hillshade', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const plane = addBridgePlane(fixture);
    const {width, height, cellSize, westEdge, northEdge} = PLANE_GRID;
    const pixels = width * height;
    const slope = bridgeFloat(fixture, pixels);
    const aspect = bridgeFloat(fixture, pixels);
    const hillshade = bridgeFloat(fixture, pixels);
    const validity = bridgeUint(fixture, pixels);
    const altitude = 30;
    fixture.graph.add(
      new GPUTerrainDerivatives({
        grid: plane.grid,
        elevation: plane.band,
        borderMode: 'clamp',
        parameters: fixture.view(
          'float32',
          getGPUTerrainDerivativesParameterValues(
            {azimuthDegrees: PLANE_ASPECT, altitudeDegrees: altitude},
            plane.grid
          )
        ).view,
        output: {
          slope: slope.view,
          aspect: aspect.view,
          hillshade: hillshade.view,
          outputValidity: validity.view
        }
      })
    );
    await fixture.run();
    const [elevations, slopes, aspects, shades, flags, count, frameOverflow, candidateOverflow] =
      await Promise.all([
        readFloats(plane.elevations.buffer),
        readFloats(slope.buffer),
        readFloats(aspect.buffer),
        readFloats(hillshade.buffer),
        readIntegers(validity.buffer),
        readIntegers(plane.validCount.buffer),
        readIntegers(plane.frameOverflow.buffer),
        readIntegers(plane.candidateOverflow.buffer)
      ]);
    expect([count, frameOverflow, candidateOverflow], 'DSM count, frame and tile overflow').toEqual(
      [[pixels], [0], [0]]
    );
    expect(flags, 'terrain validity').toEqual(Array(pixels).fill(1));
    // Horn differentiates the plane exactly. Each component amplifies pixel error by
    // at most 1/cellSize; the gradient vector error is at most sqrt(2)*0.0001/0.5.
    // That gives <0.017° in slope and <0.045° in aspect at tan(20°), plus f32 roundoff.
    // Swapping the east and north gradients gives 206.565° instead of 243.435°.
    for (let row = 1; row < height - 1; row++) {
      for (let column = 1; column < width - 1; column++) {
        const index = row * width + column;
        const cell = `cell (${column}, ${row})`;
        expectBridgeNear(
          elevations[index],
          getPlaneElevation(
            westEdge + (column + 0.5) * cellSize,
            northEdge - (row + 0.5) * cellSize
          ),
          PLANE_ELEVATION_TOLERANCE,
          `${cell} DSM`
        );
        expectBridgeNear(slopes[index], PLANE_SLOPE, 0.02, `${cell} slope in degrees`);
        expectBridgeNear(aspects[index], PLANE_ASPECT, 0.05, `${cell} aspect in degrees`);
        expectBridgeNear(
          shades[index],
          Math.sin(((altitude + PLANE_SLOPE) * Math.PI) / 180),
          4e-4,
          `${cell} hillshade`
        );
      }
    }
    plane.mask.buffer.write(Uint32Array.of(0, 0));
    await fixture.run();
    expect(await readIntegers(plane.validCount.buffer), 'DSM count on masked replay').toEqual([0]);
    expect(
      await readIntegers(plane.candidateOverflow.buffer),
      'DSM overflow on masked replay'
    ).toEqual([0]);
    expect(await readIntegers(validity.buffer), 'terrain validity on masked replay').toEqual(
      Array(pixels).fill(0)
    );
    for (const [name, buffer] of [
      ['slope', slope.buffer],
      ['aspect', aspect.buffer],
      ['hillshade', hillshade.buffer]
    ] as const) {
      const values = await readFloats(buffer);
      expect(values.every(Number.isNaN), `masked replay ${name}: ${values}`).toBe(true);
    }
  } finally {
    fixture.destroy();
  }
});
