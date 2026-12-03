// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSplatPerspectiveCamera} from '../../../src/splat-analysis/operations/splat-camera';

type HeightReference = {
  heights: number[];
  validity: number[];
  complete: number;
  approximation: number;
};

export function computeNadirReference(
  raw: ArrayLike<number>,
  validity: ArrayLike<number>,
  scale: number,
  offset: number,
  noDataValue: number,
  complete = 1
): HeightReference {
  const sentinel = Math.fround(noDataValue);
  const certificate = Number(complete === 1);
  const heights = Array.from(raw, (value, cell) => {
    if (!certificate || !validity[cell] || value === sentinel || !Number.isFinite(value)) {
      return NaN;
    }
    const height = Math.fround(value * scale + offset);
    return Number.isFinite(height) ? Math.max(0, height) : NaN;
  });
  return {
    heights,
    validity: heights.map(height => Number(Number.isFinite(height))),
    complete: certificate,
    approximation: 0
  };
}

type Vector = readonly [number, number, number];

export const HEIGHT_SURFACE_TEST_GRID: GPURasterMetadata = {
  width: 5,
  height: 2,
  affine: [0, 4, 4_000_000, 2, 0, 5_000_000],
  pixelInterpretation: 'area'
};

export const HEIGHT_SURFACE_TEST_IMAGE = {width: 4, height: 2};

// Hand-specified pose: a 3-4-5 tilt towards world +X and the camera-right axis along world +Y.
const EYE: Vector = [4_000_001.28, 5_000_004.4, 20];
const RIGHT: Vector = [0, 1, 0];
const DOWN: Vector = [0.8, 0, 0.6];
const FORWARD: Vector = [0.6, 0, -0.8];
const FOCAL_LENGTH = [2, 2] as const;
const PRINCIPAL_POINT = [2, 1] as const;
const NEAR = 1;
const FAR = 14;

function dot(first: Vector, second: Vector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

export const HEIGHT_SURFACE_TEST_CAMERA: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  viewMatrix: [
    RIGHT[0],
    DOWN[0],
    FORWARD[0],
    0,
    RIGHT[1],
    DOWN[1],
    FORWARD[1],
    0,
    RIGHT[2],
    DOWN[2],
    FORWARD[2],
    0,
    -dot(EYE, RIGHT),
    -dot(EYE, DOWN),
    -dot(EYE, FORWARD),
    1
  ],
  focalLength: FOCAL_LENGTH,
  principalPoint: PRINCIPAL_POINT,
  near: NEAR,
  far: FAR
};

export const HEIGHT_SURFACE_TEST_DEPTH = Float32Array.of(2, 8, 3, 12, 4, 2.984375, 6, 4);
export const HEIGHT_SURFACE_TEST_INVERSE = HEIGHT_SURFACE_TEST_DEPTH.map(value => 4 / value - 0.25);
export const HEIGHT_SURFACE_TEST_TERRAIN = Float32Array.of(0, 12.4, 15, 0, 0, 17.4, 12.4, 0, 18, 0);
export const HEIGHT_SURFACE_TEST_TERRAIN_VALIDITY = Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1, 1, 1);
export const HEIGHT_SURFACE_TEST_IMAGE_VALIDITY = Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1);
// The final three pairs have a wrong DEM cell, a masked pixel, and an out-of-range image index.
export const HEIGHT_SURFACE_TEST_ANCHORS = Uint32Array.of(1, 6, 4, 5, 5, 5, 6, 7, 0xffffffff, 1);

type ObliqueScene = {
  grid: GPURasterMetadata;
  imageGrid: {width: number; height: number};
  camera: GPUSplatPerspectiveCamera;
  eye: Vector;
  terrain: Float32Array;
  terrainValidity: Uint32Array;
  imageValidity: Uint32Array;
};

const DEFAULT_SCENE: ObliqueScene = {
  grid: HEIGHT_SURFACE_TEST_GRID,
  imageGrid: HEIGHT_SURFACE_TEST_IMAGE,
  camera: HEIGHT_SURFACE_TEST_CAMERA,
  eye: EYE,
  terrain: HEIGHT_SURFACE_TEST_TERRAIN,
  terrainValidity: HEIGHT_SURFACE_TEST_TERRAIN_VALIDITY,
  imageValidity: HEIGHT_SURFACE_TEST_IMAGE_VALIDITY
};

const UPHILL_HORIZONTAL = Math.sqrt(0.75);
export const UPHILL_HEIGHT_SURFACE_SCENE: ObliqueScene = {
  grid: {width: 5, height: 2, affine: [5, 0, -12.5, 0, 10, 0], pixelInterpretation: 'area'},
  imageGrid: {width: 4, height: 1},
  camera: {
    kind: 'perspective',
    viewMatrix: [
      1,
      0,
      0,
      0,
      0,
      0.5,
      UPHILL_HORIZONTAL,
      0,
      0,
      -UPHILL_HORIZONTAL,
      0.5,
      0,
      0,
      100 * UPHILL_HORIZONTAL,
      -50,
      1
    ],
    principalPoint: [1.5, 0.5],
    focalLength: [2, 2],
    near: 1,
    far: 30
  },
  eye: [0, 0, 100],
  terrain: Float32Array.of(0, 0, 105, 104, 103, 110, 0, 0, 0, 0),
  terrainValidity: new Uint32Array(10).fill(1),
  imageValidity: new Uint32Array(4).fill(1)
};

/** All rays have z increment 0.5, so these DEM cells imply camera depths 20, 10, and 8. */
export const UPHILL_HEIGHT_SURFACE_ANCHORS = Uint32Array.of(0, 5, 1, 2, 2, 3);
export const UPHILL_HEIGHT_SURFACE_PREDICTIONS = Float32Array.of(-1, 0, 1, 0);

function getRay(pixel: number, scene: ObliqueScene): Vector {
  const {width} = scene.imageGrid;
  const {viewMatrix, principalPoint, focalLength} = scene.camera;
  const column = ((pixel % width) + 0.5 - principalPoint[0]) / focalLength[0];
  const row = (Math.floor(pixel / width) + 0.5 - principalPoint[1]) / focalLength[1];
  return [
    viewMatrix[2] + column * viewMatrix[0] + row * viewMatrix[1],
    viewMatrix[6] + column * viewMatrix[4] + row * viewMatrix[5],
    viewMatrix[10] + column * viewMatrix[8] + row * viewMatrix[9]
  ];
}

function getCell(grid: GPURasterMetadata, eye: Vector, ray: Vector, distance: number): number {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const worldX = eye[0] + distance * ray[0] - originX;
  const worldY = eye[1] + distance * ray[1] - originY;
  const determinant = columnX * rowY - columnY * rowX;
  const centerShift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
  const column = Math.floor((worldX * rowY - worldY * rowX) / determinant + centerShift);
  const row = Math.floor((columnX * worldY - columnY * worldX) / determinant + centerShift);
  return column >= 0 && column < grid.width && row >= 0 && row < grid.height
    ? row * grid.width + column
    : -1;
}

/** Independent double-precision oracle using world positions and pairwise least squares. */
export function computeObliqueReference({
  scene = DEFAULT_SCENE,
  predictions,
  anchors,
  complete = 1,
  near = scene.camera.near
}: {
  scene?: ObliqueScene;
  predictions: ArrayLike<number>;
  anchors?: ArrayLike<number>;
  complete?: number;
  near?: number;
}): HeightReference {
  const {grid, eye, terrain, terrainValidity, imageValidity} = scene;
  const heights = new Array<number>(grid.width * grid.height).fill(NaN);
  const inDepthRange = (distance: number) =>
    Number.isFinite(distance) && distance >= near && distance <= scene.camera.far;
  let certified = complete === 1;
  let slope = 0;
  let meanReciprocal = 0;
  let meanPrediction = 0;
  if (anchors && certified) {
    const pairs: [number, number][] = [];
    for (let word = 0; word < anchors.length; word += 2) {
      const pixel = anchors[word];
      const cell = anchors[word + 1];
      if (
        pixel >= predictions.length ||
        cell >= terrain.length ||
        !imageValidity[pixel] ||
        !terrainValidity[cell] ||
        !Number.isFinite(terrain[cell])
      )
        continue;
      const prediction = predictions[pixel];
      if (!Number.isFinite(prediction)) continue;
      const ray = getRay(pixel, scene);
      const cameraDepth = (terrain[cell] - eye[2]) / ray[2];
      if (
        Number.isFinite(ray[2]) &&
        ray[2] !== 0 &&
        inDepthRange(cameraDepth) &&
        getCell(grid, eye, ray, cameraDepth) === cell
      ) {
        pairs.push([prediction, 1 / cameraDepth]);
      }
    }
    let numerator = 0;
    let denominator = 0;
    for (const [firstIndex, [firstPrediction, firstReciprocal]] of pairs.entries()) {
      for (const [secondPrediction, secondReciprocal] of pairs.slice(firstIndex + 1)) {
        numerator += (firstPrediction - secondPrediction) * (firstReciprocal - secondReciprocal);
        denominator += (firstPrediction - secondPrediction) ** 2;
      }
    }
    slope = numerator / denominator;
    const scores = pairs.map(([prediction]) => prediction);
    const span = Math.fround(Math.max(...scores) - Math.min(...scores));
    certified = Number.isFinite(span) && span >= 2 ** -126 && Number.isFinite(slope) && slope > 0;
    if (certified) {
      meanPrediction = scores.reduce((sum, prediction) => sum + prediction, 0) / pairs.length;
      meanReciprocal = pairs.reduce((sum, [, reciprocal]) => sum + reciprocal, 0) / pairs.length;
    }
  }
  if (certified) {
    Array.from(predictions).forEach((prediction, pixel) => {
      if (!imageValidity[pixel] || !Number.isFinite(prediction)) return;
      const distance = anchors
        ? 1 / (meanReciprocal + slope * (prediction - meanPrediction))
        : prediction;
      if (!inDepthRange(distance)) return;
      const ray = getRay(pixel, scene);
      const cell = getCell(grid, eye, ray, distance);
      if (!terrainValidity[cell] || !Number.isFinite(terrain[cell])) return;
      const height = Math.max(0, eye[2] + distance * ray[2] - terrain[cell]);
      const previous = heights[cell];
      heights[cell] = Number.isNaN(previous) ? height : Math.max(previous, height);
    });
  }
  return {
    heights,
    validity: heights.map(height => Number(Number.isFinite(height))),
    complete: Number(certified),
    approximation: Number(certified)
  };
}
