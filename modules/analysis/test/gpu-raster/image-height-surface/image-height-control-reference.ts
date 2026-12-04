// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSplatPerspectiveCamera} from '../../../src/splat-analysis/operations/splat-camera';
import {computeObliqueReference} from './image-height-surface-reference';

export const MISSING_HEIGHT_CONTROL = 0xffffffff;

const grid: GPURasterMetadata = {
  width: 9,
  height: 3,
  affine: [4, 0, -18, 0, 6, -1],
  pixelInterpretation: 'area'
};
const eye = [0, 0, 12] as const;
const camera: GPUSplatPerspectiveCamera = {
  kind: 'perspective',
  // Right is +X, down is (0, -4/5, -3/5), and forward is (0, 3/5, -4/5).
  viewMatrix: [1, 0, 0, 0, 0, -0.8, 0.6, 0, 0, -0.6, -0.8, 0, 0, 7.2, 9.6, 1],
  focalLength: [4, 2],
  principalPoint: [7.5, 0.5],
  near: 7.5,
  far: 24
};
const slopeWithRidge = [4, 7, 4.5, 3, 2, 1, 0, -1, -1];
const terrain = Float32Array.of(...slopeWithRidge, ...slopeWithRidge, ...slopeWithRidge);
const depth = Float32Array.of(
  6.25,
  10,
  NaN,
  9.375,
  9.375,
  11.25,
  11.25,
  12.5,
  13.75,
  9,
  20,
  16.25,
  NaN,
  NaN,
  NaN
);
const predictions = depth.map(cameraDepth => 4 / cameraDepth - 0.25);
const mask = Uint32Array.of(0, 1, 0, 1, 7, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1);
const confidence = Float32Array.of(
  0.99,
  1,
  0.99,
  0.9,
  0.9,
  0.8,
  0.9,
  0.9,
  0.4,
  0.99,
  0.95,
  1,
  1,
  NaN,
  Infinity
);
const imageValidity = new Uint32Array(depth.length).fill(1);
imageValidity[11] = 0;

export const HEIGHT_CONTROL_SCENE = {
  grid,
  camera,
  eye,
  imageGrid: {width: depth.length, height: 1},
  terrain,
  terrainValidity: new Uint32Array(terrain.length).fill(1),
  imageValidity
};
export const HEIGHT_CONTROL_INPUTS = {predictions, mask, confidence};
export const HEIGHT_CONTROL_TILES = {tileColumns: 9, tileRows: 3};

export type GroundControl = {
  tile: number;
  pixel: number;
  cell: number;
  cameraDepth: number;
  prediction: number;
};

export type PackedHeightControlScene = {
  grid: GPURasterMetadata;
  imageGrid: {width: number; height: number};
  cameraWords: ArrayLike<number>;
  terrain: Float32Array;
  terrainValidity: Uint32Array;
  imageValidity: Uint32Array;
};

type GroundControlInputs = {predictions: Float32Array; mask: Uint32Array; confidence: Float32Array};
type GroundControlTiles = {tileColumns: number; tileRows: number};

const slopeScene: PackedHeightControlScene = {
  ...HEIGHT_CONTROL_SCENE,
  // Derived independently of the production packer in cell-edge coordinates.
  cameraWords: [4.5, 1 / 6, 12, 0, 0.1, -0.8, 1 / 16, 0, 0, 0, -1 / 15, -0.3, 7.5, 0.5, 7.5, 24]
};

/** Exhaustive float64 intersection of each cell prism, including the owner at the far plane. */
export function getPackedGroundControlIntersection(
  scene: PackedHeightControlScene,
  pixel: number,
  maximumSteps: number
) {
  const {grid: lattice, terrain: elevations, terrainValidity, cameraWords} = scene;
  const imageWidth = scene.imageGrid.width;
  const pixelColumn = (pixel % imageWidth) + 0.5 - cameraWords[12];
  const pixelRow = Math.floor(pixel / imageWidth) + 0.5 - cameraWords[13];
  const columnDirection = cameraWords[3] + pixelColumn * cameraWords[6] + pixelRow * cameraWords[9];
  const rowDirection = cameraWords[4] + pixelColumn * cameraWords[7] + pixelRow * cameraWords[10];
  const elevationDirection =
    cameraWords[5] + pixelColumn * cameraWords[8] + pixelRow * cameraWords[11];
  if (elevationDirection >= 0) return {kind: 'miss'} as const;
  const near = cameraWords[14];
  const far = cameraWords[15];
  const owner = (cameraDepth: number) => {
    const column = Math.floor(cameraWords[0] + columnDirection * cameraDepth);
    const row = Math.floor(cameraWords[1] + rowDirection * cameraDepth);
    return column >= 0 && column < lattice.width && row >= 0 && row < lattice.height
      ? row * lattice.width + column
      : -1;
  };
  const interval = (cell: number, origin: number, direction: number): [number, number] => {
    if (direction > 0) return [(cell - origin) / direction, (cell + 1 - origin) / direction];
    if (direction < 0) return [(cell + 1 - origin) / direction, (cell - origin) / direction];
    return cell <= origin && origin < cell + 1 ? [-Infinity, Infinity] : [Infinity, -Infinity];
  };
  const intervals = Array.from(elevations, (ground, cell) => {
    const column = cell % lattice.width;
    const row = Math.floor(cell / lattice.width);
    const [enterColumn, exitColumn] = interval(column, cameraWords[0], columnDirection);
    const [enterRow, exitRow] = interval(row, cameraWords[1], rowDirection);
    return {
      cell,
      enter: Math.max(0, enterColumn, enterRow),
      exit: Math.min(far, exitColumn, exitRow),
      top: (ground - cameraWords[2]) / elevationDirection
    };
  })
    .filter(({enter, exit}) => enter < exit)
    .sort((left, right) => left.enter - right.enter);

  let steps = 0;
  for (const {cell, enter, exit, top} of intervals) {
    if (steps === maximumSteps) return {kind: 'unresolved'} as const;
    steps++;
    if (!terrainValidity[cell] || !Number.isFinite(top)) return {kind: 'unresolved'} as const;
    if (top < enter) return {kind: 'blocked', cell} as const;
    if (top <= exit && owner(top) === cell) {
      return {kind: top < near ? 'clipped' : 'ground', cell, cameraDepth: top} as const;
    }
  }
  const farOwner = owner(far);
  if (farOwner >= 0) {
    if (!terrainValidity[farOwner] || !Number.isFinite(elevations[farOwner])) {
      return {kind: 'unresolved'} as const;
    }
    if ((elevations[farOwner] - cameraWords[2]) / elevationDirection === far) {
      return {kind: 'ground', cell: farOwner, cameraDepth: far} as const;
    }
  }
  return {kind: 'miss'} as const;
}

export function getGroundControlIntersection(
  pixel: number,
  maximumSteps: number,
  terrainValidity = HEIGHT_CONTROL_SCENE.terrainValidity
) {
  return getPackedGroundControlIntersection({...slopeScene, terrainValidity}, pixel, maximumSteps);
}

export function getHeightControlTile(
  lattice: GPURasterMetadata,
  {tileColumns, tileRows}: GroundControlTiles,
  cell: number
): number {
  const column = cell % lattice.width;
  const row = Math.trunc(cell / lattice.width);
  return (
    Math.trunc((row * tileRows) / lattice.height) * tileColumns +
    Math.trunc((column * tileColumns) / lattice.width)
  );
}

/** Uses the pairwise covariance identity in float64 and returns the unnormalized affine fit. */
export function fitReferenceControls(controls: GroundControl[]) {
  let covariance = 0;
  let variance = 0;
  for (const [index, first] of controls.entries()) {
    for (const second of controls.slice(index + 1)) {
      const difference = second.prediction - first.prediction;
      covariance += difference * (1 / second.cameraDepth - 1 / first.cameraDepth);
      variance += difference * difference;
    }
  }
  const slope = covariance / variance;
  const intercept =
    controls.reduce(
      (sum, control) => sum + 1 / control.cameraDepth - slope * control.prediction,
      0
    ) / controls.length;
  return {slope, intercept};
}

export function selectReferenceControls(tiles: readonly GroundControl[][], tolerance: number) {
  const candidates = [...tiles.map(tile => tile[0]), ...tiles.map(tile => tile[1])];
  const primaries = tiles.flatMap(tile => tile.slice(0, 1));
  const residual = (slope: number, intercept: number, control: GroundControl) =>
    Math.abs((slope * control.prediction + intercept) * control.cameraDepth - 1);
  let retained: GroundControl[] = [];
  let winningQuality = -1;
  const score = (slope: number, intercept: number) => {
    if (!(slope > 0 && Number.isFinite(slope))) return;
    const inliers = tiles.flatMap(tile => {
      const best = tile.find(control => residual(slope, intercept, control) <= tolerance);
      return best ? [best] : [];
    });
    if (inliers.length < 3) return;
    const error =
      inliers.reduce(
        (sum, control) => sum + (residual(slope, intercept, control) / tolerance) ** 2,
        0
      ) / inliers.length;
    const quality = Math.floor(65535 * Math.max(0, 1 - error));
    // Equal support and score bins keep the first hypothesis in the documented order.
    if (
      inliers.length > retained.length ||
      (inliers.length === retained.length && quality > winningQuality)
    ) {
      retained = inliers;
      winningQuality = quality;
    }
  };
  const pooled = fitReferenceControls(primaries);
  score(pooled.slope, pooled.intercept);
  for (const [index, second] of candidates.entries()) {
    if (!second) continue;
    for (const first of candidates.slice(0, index)) {
      if (!first || first.tile === second.tile) continue;
      const slope =
        (1 / second.cameraDepth - 1 / first.cameraDepth) / (second.prediction - first.prediction);
      score(slope, 1 / first.cameraDepth - slope * first.prediction);
    }
  }
  const requiredCount = Math.max(3, Math.floor(primaries.length / 2) + 1);
  while (retained.length >= requiredCount) {
    const {slope, intercept} = fitReferenceControls(retained);
    if (!(slope > 0 && Number.isFinite(slope))) break;
    const inliers = retained.filter(control => residual(slope, intercept, control) <= tolerance);
    if (inliers.length === retained.length) return retained;
    retained = inliers;
  }
  return [];
}

export function computePackedHeightControls(
  scene: PackedHeightControlScene,
  inputs: GroundControlInputs,
  tileShape: GroundControlTiles,
  {
    maximumSteps = 512,
    minimumConfidence = 0.5,
    relativeDepthTolerance = 0.02,
    inputComplete = 1
  } = {}
) {
  const tileCount = tileShape.tileColumns * tileShape.tileRows;
  const tiles: GroundControl[][] = Array.from({length: tileCount}, () => []);
  const anchors = new Uint32Array(2 * tileCount).fill(MISSING_HEIGHT_CONTROL);
  let unresolvedCount = 0;
  const threshold = Math.fround(minimumConfidence);
  const tolerance = Math.fround(relativeDepthTolerance);
  if (
    inputComplete === 1 &&
    threshold >= 0 &&
    threshold <= 1 &&
    tolerance >= 2 ** -16 &&
    tolerance <= 0.5
  ) {
    inputs.predictions.forEach((prediction, pixel) => {
      const confidenceValue = inputs.confidence[pixel];
      if (
        !inputs.mask[pixel] ||
        !scene.imageValidity[pixel] ||
        !Number.isFinite(prediction) ||
        !Number.isFinite(confidenceValue) ||
        confidenceValue < threshold ||
        confidenceValue > 1
      )
        return;
      const hit = getPackedGroundControlIntersection(scene, pixel, maximumSteps);
      if (hit.kind === 'unresolved') unresolvedCount++;
      if (hit.kind !== 'ground') return;
      const tile = getHeightControlTile(scene.grid, tileShape, hit.cell);
      tiles[tile].push({tile, pixel, cell: hit.cell, cameraDepth: hit.cameraDepth, prediction});
    });
  }
  const rankedTiles = tiles.map(tile =>
    tile
      .sort(
        (first, second) =>
          inputs.confidence[second.pixel] - inputs.confidence[first.pixel] ||
          first.pixel - second.pixel
      )
      .slice(0, 2)
  );
  for (const {tile, pixel, cell} of selectReferenceControls(rankedTiles, tolerance)) {
    anchors.set([pixel, cell], 2 * tile);
  }
  return {anchors, unresolvedCount, candidates: rankedTiles.flatMap(tile => tile.slice(0, 1))};
}

export function computeHeightControlReference({
  maximumSteps = 512,
  minimumConfidence = 0.5,
  relativeDepthTolerance = 0.02,
  inputComplete = 1,
  terrainValidity = HEIGHT_CONTROL_SCENE.terrainValidity
} = {}) {
  const discovery = computePackedHeightControls(
    {...slopeScene, terrainValidity},
    HEIGHT_CONTROL_INPUTS,
    HEIGHT_CONTROL_TILES,
    {maximumSteps, minimumConfidence, relativeDepthTolerance, inputComplete}
  );
  const result = computeObliqueReference({
    scene: {...HEIGHT_CONTROL_SCENE, terrainValidity},
    predictions,
    anchors: discovery.anchors
  });
  return {
    ...discovery,
    ...result,
    complete: discovery.unresolvedCount === 0 ? result.complete : 0
  };
}

/** Ground pixels reach [row 1, column 2/3/4] at z-depths 9.375, 11.25 and 12.5. */
export const EXPECTED_HEIGHT_CONTROL_PAIRS = Uint32Array.of(3, 11, 6, 12, 7, 13);
