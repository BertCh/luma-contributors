// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  GPUSplatToDSM,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import {
  addBridgeFrame,
  bridgeFloat,
  bridgeUint,
  makeBridgeScene,
  type BridgeFixture
} from './gpu-splat-bridges-fixture';

export const PLANE_GRID = {
  width: 8,
  height: 6,
  cellSize: 0.5,
  westEdge: -2,
  northEdge: 5
} satisfies GPUSplatRasterGrid;
export const PLANE_SLOPE = 20;
export const PLANE_ASPECT = 180 + (Math.atan(2) * 180) / Math.PI;
const PLANE_ANGLE = (PLANE_SLOPE * Math.PI) / 180;
const PLANE_GRADIENT = Math.tan(PLANE_ANGLE) / Math.sqrt(5);
const AXIS_SINE = Math.sin(PLANE_ANGLE / 2) / Math.sqrt(5);
export const PLANE_ELEVATION_TOLERANCE = 1e-4;

export function getPlaneElevation(east: number, north: number) {
  return 10 + PLANE_GRADIENT * (2 * east + north);
}

export function addBridgePlane(fixture: BridgeFixture) {
  const {width, height} = PLANE_GRID;
  const grid = getRasterGridAffineFromSplatGrid(PLANE_GRID);
  const camera = getSplatNadirCamera(PLANE_GRID, {topElevation: 24, bottomElevation: 0});
  const {scene, mask} = makeBridgeScene(fixture, {
    positions: [-1, 3.5, getPlaneElevation(-1, 3.5), 1, 3.5, getPlaneElevation(1, 3.5)],
    scales: [4, 4, 0.01, 4, 4, 0.01],
    rotations: Array.from({length: 2}, () => [
      Math.cos(PLANE_ANGLE / 2),
      AXIS_SINE,
      -2 * AXIS_SINE,
      0
    ]).flat(),
    opacities: [0.9, 0.9]
  });
  const {frame, overflow: frameOverflow} = addBridgeFrame(fixture, scene, camera, width, height);
  const elevations = bridgeFloat(fixture, width * height);
  const validity = bridgeUint(fixture, width * height);
  const validCount = bridgeUint(fixture);
  const candidateOverflow = bridgeUint(fixture);
  fixture.graph.add(
    new GPUSplatToDSM({
      frame: frame.port,
      scene,
      splatDepth: 'ray-maximum',
      output: {
        elevations: elevations.view,
        validity: validity.view,
        status: {validCount: validCount.view, candidateOverflow: candidateOverflow.view}
      }
    })
  );
  // The maximum-density ray's horizontal gradient differs from the tangent plane by
  // tan(20°) * r * (1 + tan²(20°)) / (1 + r*tan²(20°)), r = (0.01/4)².
  // At <3.2 m from either centre this contributes <9e-6 m. The remaining tolerance
  // covers float32 quaternion normalization, depth evaluation and subtraction.
  const band = makeGPURasterBand(elevations.view, grid, {
    id: 'splat-elevation',
    validity: validity.view
  });
  return {
    frame,
    scene,
    mask,
    grid,
    elevations,
    validity,
    band,
    validCount,
    frameOverflow,
    candidateOverflow
  };
}
