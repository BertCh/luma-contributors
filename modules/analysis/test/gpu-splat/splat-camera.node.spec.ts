// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getGPUSplatCameraParameterValues,
  getRasterGridAffineFromSplatGrid,
  getSplatLookAtCamera,
  getSplatNadirCamera,
  getSplatSliceCamera,
  getSplatVerticalSectionCamera,
  validateSplatImageSize
} from '../../src/splat-analysis/operations/splat-camera';
import {getSplatRotationMatrixValues} from '../../src/splat-analysis/operations/splat-covariance-wgsl';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from '../../src/splat-analysis/operations/splat-limits';

function transformPoint(matrix: readonly number[], point: readonly [number, number, number]) {
  return [0, 1, 2].map(
    row =>
      (matrix[row] as number) * point[0] +
      (matrix[4 + row] as number) * point[1] +
      (matrix[8 + row] as number) * point[2] +
      (matrix[12 + row] as number)
  );
}

it('look-at camera puts a point north of the eye on the optical axis and east to the right', () => {
  const camera = getSplatLookAtCamera({
    eye: [10, 20, 5],
    target: [10, 30, 5],
    verticalFieldOfViewDegrees: 90,
    width: 200,
    height: 100,
    near: 0.1,
    far: 100
  });
  expect(camera.focalLength[1]).toBeCloseTo(50, 10);
  expect(camera.principalPoint).toEqual([100, 50]);
  const ahead = transformPoint(camera.viewMatrix, [10, 24, 5]);
  expect(ahead[0]).toBeCloseTo(0, 12);
  expect(ahead[1]).toBeCloseTo(0, 12);
  expect(ahead[2]).toBeCloseTo(4, 12);
  const eastAndUp = transformPoint(camera.viewMatrix, [11, 24, 7]);
  expect(eastAndUp[0]).toBeCloseTo(1, 12);
  expect(eastAndUp[1]).toBeCloseTo(-2, 12);
});

it('nadir camera maps a scene point to its grid cell and depth below the top elevation', () => {
  const camera = getSplatNadirCamera(
    {westEdge: 100, northEdge: 500, cellSize: 2, width: 8, height: 4},
    {topElevation: 50, bottomElevation: 10}
  );
  const point = transformPoint(camera.viewMatrix, [105, 497, 30]);
  expect(point[0] / camera.pixelSize[0] + camera.principalPoint[0]).toBeCloseTo(2.5, 12);
  expect(point[1] / camera.pixelSize[1] + camera.principalPoint[1]).toBeCloseTo(1.5, 12);
  expect(point[2]).toBeCloseTo(20, 12);
  expect(camera.far).toBe(40);
  const values = getGPUSplatCameraParameterValues(camera);
  expect(values).toHaveLength(GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  expect(Array.from(values.subarray(16, 22))).toEqual([0.5, 0.5, 0, 0, 0, 40]);
});

it('preserves the first and last grid cell centres in a packed nadir camera', () => {
  const grid = {
    westEdge: 437_250.3,
    northEdge: 5_207_815.7,
    cellSize: 0.25,
    width: 4096,
    height: 1
  };
  const camera = getSplatNadirCamera(grid, {topElevation: 50, bottomElevation: 10});
  const packed = getGPUSplatCameraParameterValues(camera);
  // Invert the packed camera in float64 to isolate camera encoding from scene position rounding.
  const north = grid.northEdge - grid.cellSize / 2;
  const packedNorth = packed[13] - (0.5 - packed[19]) / packed[17];
  expect(north).toBe(5_207_815.575);
  expect(Math.abs(packedNorth - north)).toBeLessThan(1e-8);
  const expectedEastings = [437_250.425, 438_274.175];
  for (const [index, column] of [0, grid.width - 1].entries()) {
    const east = grid.westEdge + (column + 0.5) * grid.cellSize;
    const packedEast = (column + 0.5 - packed[18]) / packed[16] - packed[12];
    expect(east).toBe(expectedEastings[index]);
    // One ulp of float64 northing here is 2^-30 m. Allow 1e-8 m for both packed residuals.
    expect(Math.abs(packedEast - east)).toBeLessThan(1e-8);
  }
});

it('vertical section camera runs columns along the line and rows downward', () => {
  const section = getSplatVerticalSectionCamera({
    start: [0, 0],
    end: [30, 40],
    topElevation: 20,
    bottomElevation: 0,
    pixelSize: 0.5
  });
  expect([section.width, section.height]).toEqual([100, 40]);
  const point = transformPoint(section.camera.viewMatrix, [3, 4, 15]);
  expect(point[0]).toBeCloseTo(5, 12);
  expect(point[1]).toBeCloseTo(5, 12);
  expect(point[2]).toBeCloseTo(0, 12);
  const offPlane = transformPoint(section.camera.viewMatrix, [3 - 4, 4 + 3, 15]);
  expect(Math.abs(offPlane[2] as number)).toBeCloseTo(5, 12);
});

it('a quarter turn about z maps the local x axis to scene y', () => {
  const half = Math.SQRT1_2;
  const matrix = getSplatRotationMatrixValues([half, 0, 0, half]);
  expect(matrix[0]).toBeCloseTo(0, 12);
  expect(matrix[3]).toBeCloseTo(1, 12);
  expect(matrix[1]).toBeCloseTo(-1, 12);
  expect(matrix[8]).toBeCloseTo(1, 12);
});

it('rejects a view matrix that is not rigid', () => {
  expect(() =>
    getGPUSplatCameraParameterValues({
      kind: 'orthographic',
      viewMatrix: [2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0],
      near: 0,
      far: 1
    })
  ).toThrow(/gpu-splat-camera.*camera\.viewMatrix must be a rigid transform/);
});

it('packs a rigid basis for a near-rigid camera that would unproject outside the image', () => {
  const camera = {
    kind: 'orthographic',
    viewMatrix: [Math.fround(1.00004), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    principalPoint: [-8191, 0.5],
    pixelSize: [1, 1],
    near: 0,
    far: 4
  } as const;
  const packed = getGPUSplatCameraParameterValues(camera);
  const horizontal = Math.fround((0.5 - packed[18]) / packed[16]);
  const sceneX = Math.fround(packed[0] * horizontal);
  const pixelX = Math.fround(Math.fround(packed[0] * sceneX) * packed[16] + packed[18]);
  expect(sceneX).toBe(8191.5);
  expect(pixelX).toBe(0.5);
});

it('keeps the float32 encoding of a rigid oblique view matrix', () => {
  const camera = getSplatLookAtCamera({
    eye: [100, 35, 16],
    target: [5, 6, 2],
    width: 2,
    height: 2,
    verticalFieldOfViewDegrees: 60,
    near: 1,
    far: 200
  });
  expect(getGPUSplatCameraParameterValues(camera).slice(0, 16)).toEqual(
    Float32Array.from(camera.viewMatrix)
  );
});

it('encodes the matrix, reciprocal scales, principal point and reserved words for a slice', () => {
  const slice = getSplatSliceCamera({
    origin: [10, 20, 30],
    columnDirection: [1, 0, 0],
    rowDirection: [0, 0, -1],
    pixelSize: 4
  });
  const parameters = getGPUSplatCameraParameterValues(slice);
  expect(parameters).toHaveLength(GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
  expect(Array.from(parameters.slice(12))).toEqual([-10, 30, -20, 1, 0.25, 0.25, 0, 0, 0, 0, 0, 0]);
  const roundedMatrix = [...slice.viewMatrix];
  roundedMatrix[3] = 2 ** -151;
  roundedMatrix[15] = 1 + 2 ** -25;
  expect(getGPUSplatCameraParameterValues({...slice, viewMatrix: roundedMatrix})).toEqual(
    parameters
  );
});

it('makes a rigid slice basis from near-perpendicular directions', () => {
  const slice = getSplatSliceCamera({
    origin: [0, 0, 0],
    columnDirection: [1, 0, 0],
    rowDirection: [1e-5, 0, -1],
    pixelSize: 1
  });
  const cameraCoordinates = transformPoint(slice.viewMatrix, [2, 0, -3]);
  // Absolute tolerance 1e-12. Leaving 1e-5 of skew would shift the row coordinate.
  expect(cameraCoordinates[1]).toBeCloseTo(3, 12);
});

it('rejects a reflection, a collapsed float32 depth range and an out-of-range image axis', () => {
  const camera = getSplatNadirCamera(
    {westEdge: 0, northEdge: 4, cellSize: 1, width: 4, height: 4},
    {topElevation: 5, bottomElevation: 0}
  );
  const reflected = [...camera.viewMatrix];
  reflected[0] = -1;
  expect(() => getGPUSplatCameraParameterValues({...camera, viewMatrix: reflected})).toThrow(
    /^gpu-splat-camera.*camera.viewMatrix must be a rigid transform/
  );
  expect(() => getGPUSplatCameraParameterValues({...camera, near: 1, far: 1 + 2 ** -25})).toThrow(
    /^gpu-splat-camera.*camera.near must be less than camera.far/
  );
  expect(() => getGPUSplatCameraParameterValues({...camera, pixelSize: [1e-40, 1]})).toThrow(
    /^gpu-splat-camera.*camera.pixelSize\[0\] must be positive with a finite nonzero/
  );
  expect(() => validateSplatImageSize('probe', GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1, 1)).toThrow(
    /^probe width must be an integer in \[1, 8192\]/
  );
});

it('hands the exact north-up area affine to raster consumers', () => {
  expect(
    getRasterGridAffineFromSplatGrid({
      westEdge: 100,
      northEdge: 500,
      cellSize: 2,
      width: 8,
      height: 4
    })
  ).toEqual({width: 8, height: 4, affine: [2, 0, 100, 0, -2, 500], pixelInterpretation: 'area'});
});

it('keeps the encoded nadir bottom elevation and excludes the previous float32 elevation', () => {
  const camera = getSplatNadirCamera(
    {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
    {topElevation: 1000.2, bottomElevation: 999}
  );
  const packed = getGPUSplatCameraParameterValues(camera);
  const bottomDepth = Math.fround(packed[14] - 999);
  const belowBottomDepth = Math.fround(packed[14] - (999 - 2 ** -14));
  expect(packed[14]).toBe(Math.fround(1000.2));
  expect(packed[21]).toBe(bottomDepth);
  expect(belowBottomDepth).toBeGreaterThan(packed[21]);
});

it('rounds a vertical section to 125 columns at an exact endpoint and 126 beyond it', () => {
  const props = {
    start: [0, 0] as const,
    end: [120, 35] as const,
    pixelSize: 1,
    topElevation: 1,
    bottomElevation: 0
  };
  const exact = getSplatVerticalSectionCamera(props);
  expect([exact.width, exact.height]).toEqual([125, 1]);
  // The next float64 above 35 lengthens the section, though both squared distances round to 125².
  const longer = getSplatVerticalSectionCamera({...props, end: [120, 35 + 2 ** -47]});
  expect([longer.width, longer.height]).toEqual([126, 1]);
  expect(getSplatVerticalSectionCamera({...props, end: [120, 35 - 2 ** -47]}).width).toBe(125);
});

it.each([
  [0, 3, 0.3, 11],
  [-25 - 2 ** -48, 100, 1, 126]
])('uses the same exact endpoint convention for width and height from %s to %s', (start, end, pixelSize, count) => {
  const section = getSplatVerticalSectionCamera({
    start: [start, 0],
    end: [end, 0],
    bottomElevation: start,
    topElevation: end,
    pixelSize
  });
  expect([section.width, section.height]).toEqual([count, count]);
});

it('packs a distinct nadir scene cutoff when adjacent elevations share one packed depth', () => {
  const grid = {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1};
  const camera = getSplatNadirCamera(grid, {topElevation: 1000, bottomElevation: 100});
  const parameters = getGPUSplatCameraParameterValues(camera);
  const belowBottom = 100 - 2 ** -17;
  expect(Math.fround(parameters[14] - 100)).toBe(900);
  expect(Math.fround(parameters[14] - belowBottom)).toBe(900);
  expect([...parameters.slice(20, 24)]).toEqual([0, 900, 1, 100]);
  expect(belowBottom).toBeLessThan(parameters[23]);
});

it('packs asymmetric scales, principal point, clipping and nadir cutoff in raw word order', () => {
  const parameters = getGPUSplatCameraParameterValues({
    kind: 'orthographic',
    viewMatrix: [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 3, 4, 20, 1],
    pixelSize: [0.125, 0.25],
    principalPoint: [2.5, 6.5],
    near: 0,
    far: 27,
    nadirBottomElevation: -7
  });
  expect([...parameters.slice(16)]).toEqual([8, 4, 2.5, 6.5, 0, 27, 1, -7]);
});
