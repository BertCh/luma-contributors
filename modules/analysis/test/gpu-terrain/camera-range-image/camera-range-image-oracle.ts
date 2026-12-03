// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../../src/analysis-core/contracts/earth';
import type {GPUTerrainCameraRangeImageSettings} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';

export type CameraRangeImageScene = {
  grid: GPURasterMetadata;
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
  imageWidth: number;
  imageHeight: number;
  stride?: number;
  settings: GPUTerrainCameraRangeImageSettings;
};

type Vector3 = readonly [number, number, number];

function getDirection(settings: GPUTerrainCameraRangeImageSettings, column: number, row: number) {
  const [focalX, skew, principalX, , focalY, principalY] = settings.intrinsics;
  const down = (row + 0.5 - principalY) / focalY;
  const right = (column + 0.5 - principalX - skew * down) / focalX;
  const rotation = settings.cameraToEnu;
  const east = rotation[0] * right + rotation[1] * down + rotation[2];
  const north = rotation[3] * right + rotation[4] * down + rotation[5];
  const up = rotation[6] * right + rotation[7] * down + rotation[8];
  const magnitude = Math.hypot(east, north, up);
  return [east / magnitude, north / magnitude, up / magnitude] as const;
}

function intersectAxis(origin: number, velocity: number, cell: number) {
  if (velocity === 0) {
    return origin >= cell && origin <= cell + 1 ? [-Infinity, Infinity] : [Infinity, -Infinity];
  }
  const start = (cell - origin) / velocity;
  const end = (cell + 1 - origin) / velocity;
  return [Math.min(start, end), Math.max(start, end)];
}

// Difference from the GPU: exhaust every cell in row order, with no pyramid or traversal budget.
// Fit a quadratic to three evaluations and bisect its decreasing portion in float64.
function contactInInterval(clearance: (distance: number) => number, entry: number, exit: number) {
  const start = clearance(entry);
  if (start <= 0) return entry;
  if (entry === exit) return Infinity;

  const middle = clearance((entry + exit) / 2);
  const end = clearance(exit);
  const quadratic = 2 * (end - middle - (middle - start));
  const linear = end - start - quadratic;
  let lower = entry;
  let upper = exit;
  if (quadratic > 0 && linear < 0 && -linear < 2 * quadratic) {
    upper = entry + (exit - entry) * (-linear / (2 * quadratic));
  }
  // Allow the float64 arithmetic at an actual double root to round either side of zero.
  const minimum = clearance(upper);
  const tolerance =
    16 * Number.EPSILON * Math.max(Math.abs(start), Math.abs(middle), Math.abs(end));
  if (minimum > tolerance) return Infinity;
  if (minimum > 0) return upper;

  for (let iteration = 0; iteration < 64; iteration++) {
    const halfway = (lower + upper) / 2;
    if (clearance(halfway) > 0) lower = halfway;
    else upper = halfway;
  }
  return upper;
}

function getCalibratedElevations(scene: CameraRangeImageScene) {
  const {values, validity, noDataValue, scale = 1, offset = 0} = scene;
  const encodedNoDataValue = noDataValue === undefined ? undefined : Math.fround(noDataValue);
  return Float64Array.from(values, (value, index) =>
    (!validity || validity[index] !== 0) && value !== encodedNoDataValue && Number.isFinite(value)
      ? value * scale + offset
      : NaN
  );
}

function getPixelCoordinates(scene: CameraRangeImageScene, direction: Vector3) {
  const {grid, settings} = scene;
  const [columnEast, rowEast, originEast, columnNorth, rowNorth, originNorth] = grid.affine;
  const determinant = columnEast * rowNorth - rowEast * columnNorth;
  const toPixel = (east: number, north: number) => [
    (rowNorth * east - rowEast * north) / determinant,
    (columnEast * north - columnNorth * east) / determinant
  ];
  const origin = toPixel(settings.eye[0] - originEast, settings.eye[1] - originNorth);
  const centerOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const velocity = toPixel(direction[0], direction[1]);
  return {
    column: origin[0] - centerOffset,
    row: origin[1] - centerOffset,
    columnVelocity: velocity[0],
    rowVelocity: velocity[1]
  };
}

function nearestContact(
  scene: CameraRangeImageScene,
  elevations: Float64Array,
  direction: Vector3,
  rayHeight: (distance: number) => number
) {
  const {grid, settings} = scene;
  const ray = getPixelCoordinates(scene, direction);
  const groundSpeed = Math.hypot(direction[0], direction[1]);
  const rayLimit =
    groundSpeed === 0 ? Infinity : (settings.maximumDistance ?? 150_000) / groundSpeed;
  let bestDistance = Infinity;
  for (let row = 0; row < grid.height - 1; row++) {
    const [rowEntry, rowExit] = intersectAxis(ray.row, ray.rowVelocity, row);
    for (let column = 0; column < grid.width - 1; column++) {
      const [columnEntry, columnExit] = intersectAxis(ray.column, ray.columnVelocity, column);
      const entry = Math.max(0, rowEntry, columnEntry);
      const exit = Math.min(rayLimit, rowExit, columnExit, bestDistance);
      if (entry > exit) continue;
      const sample = row * grid.width + column;
      const southWest = elevations[sample];
      const southEast = elevations[sample + 1];
      const northWest = elevations[sample + grid.width];
      const northEast = elevations[sample + grid.width + 1];
      if (![southWest, southEast, northWest, northEast].every(Number.isFinite)) continue;
      const clearance = (distance: number) => {
        const across = ray.column + ray.columnVelocity * distance - column;
        const along = ray.row + ray.rowVelocity * distance - row;
        const elevation =
          (1 - across) * ((1 - along) * southWest + along * northWest) +
          across * ((1 - along) * southEast + along * northEast);
        return rayHeight(distance) - (elevation - settings.eye[2]);
      };
      if (groundSpeed === 0) {
        // A vertical ray has no horizontal cutoff. Solve against the fixed sample elevation.
        const start = clearance(0);
        if (start <= 0) return 0;
        if (direction[2] < 0) bestDistance = Math.min(bestDistance, -start / direction[2]);
        continue;
      }
      bestDistance = Math.min(bestDistance, contactInInterval(clearance, entry, exit));
    }
  }
  return bestDistance;
}

/** Float64 oracle adapted from the Rigi CPU ray caster and scene-make's optical-axis projection. */
export function computeTerrainCameraRangeImageOnCPU(scene: CameraRangeImageScene) {
  const {settings, stride = 1} = scene;
  const width = Math.floor(scene.imageWidth / stride);
  const height = Math.floor(scene.imageHeight / stride);
  const pixelCount = width * height;
  const range = new Float64Array(pixelCount).fill(Infinity);
  const zDepth = new Float64Array(pixelCount).fill(NaN);
  const hitEast = new Float64Array(pixelCount).fill(NaN);
  const hitNorth = new Float64Array(pixelCount).fill(NaN);
  const hitUp = new Float64Array(pixelCount).fill(NaN);
  const sky = new Uint32Array(pixelCount).fill(1);
  const elevations = getCalibratedElevations(scene);
  const curved = settings.earthCurvature ?? true;
  const radius = GPU_EARTH_MEAN_RADIUS_METERS;
  const curvature = curved ? (1 - (settings.refractionCoefficient ?? 0.13)) / (2 * radius) : 0;
  const offsetInBlock = Math.floor(stride / 2);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const direction = getDirection(
        settings,
        column * stride + offsetInBlock,
        row * stride + offsetInBlock
      );
      const [eastDirection, northDirection, upDirection] = direction;
      const groundSpeed = Math.hypot(eastDirection, northDirection);
      const rayHeight = (distance: number) => {
        const groundDistance = groundSpeed * distance;
        return upDirection * distance + curvature * groundDistance ** 2;
      };
      const contact = nearestContact(scene, elevations, direction, rayHeight);
      if (!Number.isFinite(contact)) continue;

      let east = eastDirection * contact;
      let north = northDirection * contact;
      let up = upDirection * contact;
      if (curved && groundSpeed > 0) {
        const angle = (groundSpeed * contact) / radius;
        const heightAboveEye = rayHeight(contact);
        const eyeRadius = radius + settings.eye[2];
        const horizontal = (eyeRadius + heightAboveEye) * Math.sin(angle);
        east = (horizontal * eastDirection) / groundSpeed;
        north = (horizontal * northDirection) / groundSpeed;
        up = heightAboveEye * Math.cos(angle) - 2 * eyeRadius * Math.sin(angle / 2) ** 2;
      }
      const index = row * width + column;
      range[index] = Math.hypot(east, north, up);
      zDepth[index] =
        east * settings.cameraToEnu[2] +
        north * settings.cameraToEnu[5] +
        up * settings.cameraToEnu[8];
      hitEast[index] = east;
      hitNorth[index] = north;
      hitUp[index] = up;
      sky[index] = 0;
    }
  }
  return {width, height, range, zDepth, hitEast, hitNorth, hitUp, sky};
}
