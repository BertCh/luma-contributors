// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {getCameraBasis, type Point} from './object-boxes-3d-reference';

export const BOX_CENTER: Point = [7, -2, 12];
export const BOX_SIZE: Point = [6, 2, 3];
export const BOX_YAW = Math.PI / 7;
export const CAMERA_UP: Point = [0, -1, 0];
export const TILTED_UP: Point = [0, -0.8, -0.6];
export const TRIM_SETTINGS = {lowerPercentile: 0.1, upperPercentile: 0.9};
export const FULL_PERCENTILE_RANGE = {lowerPercentile: 0, upperPercentile: 1};

/** Places small fixed inputs inside the image, so status concerns only geometry and validity. */
export function makeInteriorScene(points: readonly Point[], validCount = points.length) {
  const grid = {width: 32, height: 8};
  const pixelCount = grid.width * grid.height;
  const labels = new Uint32Array(pixelCount).fill(0xffffffff);
  const pointMap = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  for (const [index, point] of points.entries()) {
    const pixel = (1 + Math.floor(index / 30)) * grid.width + 1 + (index % 30);
    labels[pixel] = 0;
    validity[pixel] = Number(index < validCount);
    pointMap.set(point, pixel * 3);
  }
  return {grid, labels, pointMap, validity, objectCount: 1};
}

export function getBoxCorners(center: Point, size: Point, yaw: number, direction: Point): Point[] {
  const {up, reference, across} = getCameraBasis(direction);
  const corners: Point[] = [];
  for (const firstSign of [-1, 1]) {
    for (const heightSign of [-1, 1]) {
      for (const secondSign of [-1, 1]) {
        const along = (size[0] * firstSign) / 2;
        const width = (size[2] * secondSign) / 2;
        const height = (size[1] * heightSign) / 2;
        const first = Math.cos(yaw) * along - Math.sin(yaw) * width;
        const second = Math.sin(yaw) * along + Math.cos(yaw) * width;
        const coordinate = (axis: number) =>
          center[axis] + first * reference[axis] + second * across[axis] + height * up[axis];
        corners.push([coordinate(0), coordinate(1), coordinate(2)]);
      }
    }
  }
  return corners;
}

export function makeScene(up: Point = CAMERA_UP) {
  const grid = {width: 32, height: 16};
  const pixelCount = grid.width * grid.height;
  const labels = new Uint32Array(pixelCount).fill(0xffffffff);
  const pointMap = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  const interior = Array.from({length: pixelCount}, (_, pixel) => pixel).filter(pixel => {
    const column = pixel % grid.width;
    return (
      pixel >= grid.width &&
      pixel < pixelCount - grid.width &&
      column > 0 &&
      column < grid.width - 1
    );
  });
  let nextInterior = 0;
  function put(object: number, position: Point, valid = 1, pixel = interior[nextInterior++]) {
    labels[pixel] = object;
    pointMap.set(position, pixel * 3);
    validity[pixel] = valid;
  }
  const corners = getBoxCorners(BOX_CENTER, BOX_SIZE, BOX_YAW, up);
  // The 165 valid pixels span two hull tiles. The repeated true support survives percentile
  // trimming, whereas even one wrong point would shift both the center and the fitted extents.
  for (let repeat = 0; repeat < 18; repeat++) {
    corners.forEach(corner => put(0, corner));
  }
  // Unequal interior density along a footprint diagonal biases a covariance-based heading.
  for (let repeat = 0; repeat < 20; repeat++) {
    const fraction = repeat < 13 ? 0.1 : 0.9;
    const coordinate = (axis: number) =>
      corners[0][axis] + fraction * (corners[7][axis] - corners[0][axis]);
    put(0, [coordinate(0), coordinate(1), coordinate(2)]);
  }
  put(0, [180, -140, 150]);
  corners.forEach((corner, pixel) => put(1, corner, 1, pixel));
  // Slot 2 stays empty, exercising repeated scan starts and distinct tile ownership.
  corners.slice(0, 3).forEach(corner => put(3, corner));
  getBoxCorners(BOX_CENTER, [6, 0, 3], BOX_YAW, up).forEach(corner => put(4, corner));
  corners.forEach(corner => put(5, corner));
  for (let missing = 0; missing < 4; missing++) put(5, BOX_CENTER, 0);
  put(5, [Number.NaN, 0, 0], 1);
  return {grid, labels, pointMap, validity, objectCount: 6};
}

export function makeOverflowScene() {
  const grid = {width: 32, height: 16};
  const pixelCount = grid.width * grid.height;
  const labels = new Uint32Array(pixelCount).fill(0xffffffff);
  const pointMap = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  // A smooth arc gives 160 strict hull vertices to one monotone chain, above the
  // capacity of 128. Alternating heights preserve a nonzero 3D extent.
  for (let column = 0; column < 160; column++) {
    const horizontal = (column - 80) / 32;
    const pixel = 32 + column + 2 * Math.floor(column / 30) + 1;
    labels[pixel] = 0;
    validity[pixel] = 1;
    pointMap.set([horizontal, column % 2, 16 + horizontal ** 2], pixel * 3);
  }
  return {grid, labels, pointMap, validity, objectCount: 1};
}

export function makeSeededAxisBoxes() {
  const random = createSeededRandom(0xb733ed51);
  const quantized = (scale: number) => Math.floor(scale * random()) / 8;
  const objectCount = 24;
  const grid = {width: 10, height: objectCount + 2};
  const labels = new Uint32Array(grid.width * grid.height).fill(0xffffffff);
  const pointMap = new Float32Array(labels.length * 3).fill(NaN);
  const validity = new Uint32Array(labels.length).fill(1);
  const expected = Array.from({length: objectCount}, (_, object) => {
    const center: Point = [quantized(64) - 4, quantized(48) - 3, quantized(64) + 8];
    const size: Point = [5 + quantized(16), 0.5 + quantized(12), 1 + quantized(16)];
    getBoxCorners(center, size, 0, CAMERA_UP).forEach((corner, index) => {
      const pixel = (object + 1) * grid.width + index + 1;
      labels[pixel] = object;
      pointMap.set(corner, pixel * 3);
    });
    return {center, size};
  });
  return {grid, labels, pointMap, validity, objectCount, expected};
}
