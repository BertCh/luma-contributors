// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {expect, it} from 'vitest';
import {
  MISSING_PIXEL,
  PARTIALLY_MISSING_PIXEL,
  SCENE_HEIGHT,
  SCENE_WIDTH,
  softmaxOnCPU,
  TILE_WIDTH
} from '../cloud-mask/cloud-mask-oracle';
import {
  assembleCloudTilesOnCPU,
  CLOUD_MASKED_PIXEL,
  CLOUD_NODATA_PIXEL,
  CLOUD_PERTURBED_PIXEL,
  CLOUD_PERTURBED_ROW,
  CLOUD_RED_ZERO_PIXEL,
  CLOUD_SEAM_COLUMN,
  CLOUD_TEST_TILE_ORIGINS,
  createCloudTilingScene,
  evaluateCloudTileOnCPU,
  getCloudTestHeadWeight
} from './cloud-mask-tiling-oracle';

it('distinguishes the logit mosaic from single-tile argmax and probability averaging', () => {
  const scene = createCloudTilingScene();
  const headWeight = getCloudTestHeadWeight(scene);
  const [left, right] = CLOUD_TEST_TILE_ORIGINS.map(origin =>
    evaluateCloudTileOnCPU(scene, origin, headWeight)
  );
  expect(left[CLOUD_SEAM_COLUMN]).toBeCloseTo(-1, 5);
  expect(right[0]).toBe(12);

  const result = assembleCloudTilesOnCPU([left, right]);
  const cellCount = SCENE_WIDTH * SCENE_HEIGHT;
  const cloudProbability = result.probabilities[cellCount + CLOUD_SEAM_COLUMN];
  const clearProbability = result.probabilities[CLOUD_SEAM_COLUMN];
  expect(result.weightSum[CLOUD_SEAM_COLUMN]).toBeCloseTo(10 / 9, 10);
  // (-1 + 12/9) / (1 + 1/9) = 0.3.
  expect(cloudProbability / clearProbability).toBeCloseTo(Math.exp(0.3), 5);
  expect(result.labels[CLOUD_SEAM_COLUMN]).toBe(1);
  const probabilitiesAverage = softmaxOnCPU([0, -1, 0, 0]).map(
    (probability, channel) => (9 * probability + softmaxOnCPU([0, 12, 0, 0])[channel]) / 10
  );
  expect(probabilitiesAverage[0]).toBeGreaterThan(probabilitiesAverage[1]);
  expect(result.validity[MISSING_PIXEL]).toBe(0);
  expect(result.labels[MISSING_PIXEL]).toBe(0xffffffff);
  expect(result.weightSum[MISSING_PIXEL]).toBe(0);
  expect(result.validity[PARTIALLY_MISSING_PIXEL]).toBe(1);
  expect(result.weightSum[SCENE_WIDTH - 1]).toBe(1);
});

it('excludes masked, zero and non-finite samples and distinguishes rows in the decoder', () => {
  const scene = createCloudTilingScene();
  const headWeight = getCloudTestHeadWeight(scene);
  // Left tile starts with 32 repeats of red 1–32. Remove masked 3, 5, 18 and raw
  // zero replacing 22, then replace one 17 by 18. The remaining moments are exact.
  const sampleCount = 1020;
  const mean = 16849 / sampleCount;
  const deviation = Math.sqrt(365273 / sampleCount - mean ** 2);
  expect(headWeight).toBe(Math.fround((-13 * deviation) / (17 - mean)));
  const [left, right] = CLOUD_TEST_TILE_ORIGINS.map(origin =>
    evaluateCloudTileOnCPU(scene, origin, headWeight)
  );
  expect(left[CLOUD_SEAM_COLUMN]).toBeCloseTo(-1, 5);
  const perturbedLogit = left[CLOUD_PERTURBED_ROW * TILE_WIDTH + CLOUD_SEAM_COLUMN];
  expect(perturbedLogit).toBeCloseTo(12 - (13 * (18 - mean)) / (17 - mean), 4);
  expect(perturbedLogit).toBeLessThan(-20);
  const result = assembleCloudTilesOnCPU([left, right]);
  expect(result.labels[CLOUD_SEAM_COLUMN]).toBe(1);
  expect(result.labels[CLOUD_PERTURBED_PIXEL]).toBe(0);
  expect(result.validity[CLOUD_PERTURBED_PIXEL]).toBe(1);
  expect(result.validity[CLOUD_NODATA_PIXEL]).toBe(0);
  expect(result.labels[CLOUD_NODATA_PIXEL]).toBe(0xffffffff);
  expect(result.weightSum[CLOUD_NODATA_PIXEL]).toBe(0);
  expect(result.validity[CLOUD_MASKED_PIXEL]).toBe(0);
  expect(result.labels[CLOUD_MASKED_PIXEL]).toBe(0xffffffff);
  expect(result.validity[CLOUD_RED_ZERO_PIXEL]).toBe(1);
});
