// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createCloudScene,
  normalizeCloudBandOnCPU,
  SCENE_HEIGHT,
  SCENE_WIDTH,
  softmaxOnCPU,
  TILE_WIDTH
} from '../cloud-mask/cloud-mask-oracle';

export const CLOUD_SEAM_COLUMN = 16;
export const CLOUD_TEST_TILE_ORIGINS = [0, CLOUD_SEAM_COLUMN] as const;
export const CLOUD_NODATA_PIXEL = 5 * SCENE_WIDTH + 17;
export const CLOUD_MASKED_PIXEL = 9 * SCENE_WIDTH + 40;
export const CLOUD_RED_ZERO_PIXEL = 10 * SCENE_WIDTH + 21;
export const CLOUD_PERTURBED_ROW = 6;
export const CLOUD_PERTURBED_PIXEL = CLOUD_PERTURBED_ROW * SCENE_WIDTH + CLOUD_SEAM_COLUMN;

type CloudTilingScene = ReturnType<typeof createCloudScene> & {
  greenValidity?: Uint32Array;
  nearInfraredValidity?: Uint32Array;
};

export function createCloudTilingScene() {
  const scene = createCloudScene();
  const greenValidity = new Uint32Array(scene.green.length).fill(1);
  const nearInfraredValidity = new Uint32Array(scene.nearInfrared.length).fill(1);
  scene.redValidity[CLOUD_NODATA_PIXEL] = 0;
  scene.green[CLOUD_NODATA_PIXEL] = NaN;
  scene.nearInfrared[CLOUD_NODATA_PIXEL] = 0;
  scene.redValidity[CLOUD_MASKED_PIXEL] = 0;
  greenValidity[CLOUD_MASKED_PIXEL] = 0;
  nearInfraredValidity[CLOUD_MASKED_PIXEL] = 0;
  scene.red[CLOUD_RED_ZERO_PIXEL] = 0;
  // This even row and column are read by the stride-two stem. The same column at
  // row zero retains red 17, so incorrectly broadcasting row zero is observable.
  scene.red[CLOUD_PERTURBED_PIXEL] = 18;
  return {...scene, greenValidity, nearInfraredValidity};
}

function isPresentCloudSample(value: number, mask = 1): boolean {
  return Number.isFinite(value) && value !== 0 && mask !== 0;
}

// The live RegNet path in the existing sparse fixture is the stride-two stem and the
// last two skip decoder blocks. The cloud-only test head reads just the red ReLU.
function cloudTileActivations(scene: ReturnType<typeof createCloudScene>, left: number) {
  const red = [];
  for (let row = 0; row < SCENE_HEIGHT; row++) {
    for (let column = 0; column < TILE_WIDTH; column++) {
      const address = row * SCENE_WIDTH + left + column;
      const value = scene.red[address];
      red.push(isPresentCloudSample(value, scene.redValidity[address]) ? value : NaN);
    }
  }
  return normalizeCloudBandOnCPU(red);
}

export function getCloudTestHeadWeight(scene: ReturnType<typeof createCloudScene>): number {
  // Bias 12 and a response of -13 at the first overlap pixel give one cloud logit of -1.
  return Math.fround(-13 / cloudTileActivations(scene, 0)[CLOUD_SEAM_COLUMN]);
}

export function evaluateCloudTileOnCPU(
  scene: CloudTilingScene,
  left: number,
  headWeight: number
): Float64Array {
  const activation = cloudTileActivations(scene, left);
  const cloudLogit = new Float64Array(TILE_WIDTH * SCENE_HEIGHT);
  for (let row = 0; row < SCENE_HEIGHT; row++) {
    for (let column = 0; column < TILE_WIDTH; column++) {
      const address = row * SCENE_WIDTH + left + column;
      const hasRed = isPresentCloudSample(scene.red[address], scene.redValidity[address]);
      const hasGreen = isPresentCloudSample(scene.green[address], scene.greenValidity?.[address]);
      const hasNearInfrared = isPresentCloudSample(
        scene.nearInfrared[address],
        scene.nearInfraredValidity?.[address]
      );
      const stemRow = 2 * Math.floor(row / 2);
      const stemColumn = 2 * Math.floor(column / 2);
      cloudLogit[row * TILE_WIDTH + column] =
        hasRed || hasGreen || hasNearInfrared
          ? 12 + headWeight * Math.max(0, activation[stemRow * TILE_WIDTH + stemColumn])
          : NaN;
    }
  }
  return cloudLogit;
}

export function assembleCloudTilesOnCPU(tiles: readonly Float64Array[]) {
  const cellCount = SCENE_WIDTH * SCENE_HEIGHT;
  const probabilities = new Float64Array(4 * cellCount).fill(NaN);
  const weightSum = new Float64Array(cellCount);
  const validity = new Uint32Array(cellCount);
  const labels = new Uint32Array(cellCount).fill(0xffffffff);
  for (let row = 0; row < SCENE_HEIGHT; row++) {
    for (let column = 0; column < SCENE_WIDTH; column++) {
      const address = row * SCENE_WIDTH + column;
      const left = column < 32 ? tiles[0][row * TILE_WIDTH + column] : NaN;
      const right = column >= 16 ? tiles[1][row * TILE_WIDTH + column - 16] : NaN;
      // On this 48-column scene the left tile ends at column 31 and the right starts at 16.
      // The 8-cell taper starts with 1/9 at the inner edge. The exterior edges keep unit weight.
      const leftWeight = Number.isFinite(left) ? Math.min(1, (32 - column) / 9) : 0;
      const rightWeight = Number.isFinite(right) ? Math.min(1, (column - 15) / 9) : 0;
      const total = leftWeight + rightWeight;
      if (total === 0) continue;
      const logit =
        ((leftWeight ? leftWeight * left : 0) + (rightWeight ? rightWeight * right : 0)) / total;
      const values = softmaxOnCPU([0, logit, 0, 0]);
      for (const [channel, probability] of values.entries()) {
        probabilities[channel * cellCount + address] = probability;
      }
      weightSum[address] = total;
      labels[address] = logit > 0 ? 1 : 0;
      validity[address] = 1;
    }
  }
  return {probabilities, weightSum, validity, labels};
}
