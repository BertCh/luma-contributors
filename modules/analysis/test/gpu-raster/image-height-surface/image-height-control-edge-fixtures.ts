// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PackedHeightControlScene} from './image-height-control-reference';

export function makePackedControlScene(
  width: number,
  height: number,
  imageGrid: PackedHeightControlScene['imageGrid'],
  cameraWords: readonly number[],
  terrain: ArrayLike<number>
) {
  return {
    grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    imageGrid,
    cameraWords: Float32Array.from(cameraWords),
    terrain: Float32Array.from(terrain),
    terrainValidity: new Uint32Array(width * height).fill(1),
    imageValidity: new Uint32Array(imageGrid.width * imageGrid.height).fill(1)
  } satisfies PackedHeightControlScene;
}

function makeInputs(
  imageSize: number,
  observations: readonly (readonly [number, number, number])[]
) {
  const predictions = new Float32Array(imageSize).fill(NaN);
  const confidence = new Float32Array(imageSize);
  const mask = new Uint32Array(imageSize);
  for (const [pixel, prediction, confidenceValue] of observations) {
    predictions[pixel] = prediction;
    confidence[pixel] = confidenceValue;
    mask[pixel] = 1;
  }
  return {predictions, confidence, mask};
}

export function makeCornerControlCase(hole: boolean) {
  const scene = makePackedControlScene(
    3,
    3,
    {width: 1, height: 1},
    [0.25 + 2 ** -25, 0.25, 10, 1, 1, -1, 1, 0, 0, 0, 1, 0, 0.5, 0.5, 0.25, 2],
    [0, hole ? 0 : 10, 0, 0, 8.5, 0, 0, 0, 0]
  );
  if (hole) scene.terrainValidity[1] = 0;
  return {
    scene,
    inputs: makeInputs(1, [[0, 1, 1]]),
    tileShape: {tileColumns: 3, tileRows: 1}
  };
}

export const POOLED_CONTROL_CASE = {
  scene: makePackedControlScene(
    3,
    1,
    {width: 3, height: 1},
    [0.5, 0.5, 0, 0, 0, -1, 0.125, 0, 0, 0, 1, 0, 0.5, 0.5, 0.25, 12],
    [-10, -1 / 0.113, -1 / 0.12]
  ),
  inputs: makeInputs(3, [
    [0, 0, 1],
    [1, 1, 1],
    [2, 2, 1]
  ]),
  tileShape: {tileColumns: 3, tileRows: 1}
};

export const BACKUP_CONTROL_CASE = {
  scene: makePackedControlScene(
    3,
    1,
    {width: 15, height: 1},
    [0.1, 0.5, 0, 0, 0, -1, 0.05, 0, 0, 0, 1, 0, 0.5, 0.5, 0.25, 12],
    [-10, -5, -10 / 3]
  ),
  inputs: makeInputs(15, [
    [0, 1, 0.98],
    [1, 4, 0.99],
    [6, 2, 0.98],
    [14, 3, 0.98]
  ]),
  tileShape: {tileColumns: 3, tileRows: 1}
};

export const FAR_PLANE_CONTROL_CASE = {
  scene: makePackedControlScene(
    2,
    13,
    {width: 1, height: 4},
    [0.5, 0.5, 2, 0.5, 0, -1, 1, 0, 0, 0, 4, 0, 0.5, 0.5, 0.125, 1],
    [1, 1, 1.75, 1.75, 1.75, 1.75, ...new Array<number>(20).fill(1)]
  ),
  // Two controls at each depth make both the fitted inverse depth and its mean exact in float32.
  inputs: makeInputs(4, [
    [0, 1, 1],
    [1, 4, 1],
    [2, 4, 1],
    [3, 1, 1]
  ]),
  tileShape: {tileColumns: 1, tileRows: 13}
};

const unevenTerrain = new Float32Array(15).fill(-20);
unevenTerrain[0] = -2;
unevenTerrain[3] = -1.5;
unevenTerrain[13] = -1.625;
unevenTerrain[14] = -1.375;
export const UNEVEN_TILE_CONTROL_CASE = {
  scene: makePackedControlScene(
    5,
    3,
    {width: 4, height: 2},
    [0.5, 0.5, 0, 0, 0, -1, 1, 0, 0, 0, 1.25, 0, 0.5, 0.5, 0.25, 4],
    unevenTerrain
  ),
  inputs: makeInputs(8, [
    [0, 0.5, 1],
    [2, 2 / 3, 1],
    [6, 1 / 1.625, 0.8],
    [7, 1 / 1.375, 0.99]
  ]),
  tileShape: {tileColumns: 2, tileRows: 2}
};
