// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {XFEAT_DESCRIPTOR_DIMENSIONS} from '@luma-contributors/analysis/raster-analysis';
import type {
  ImageRegistrationProps,
  PixelPoint,
  RegistrationControlPoint,
  RegistrationFeatures
} from './registration-inputs';

const IMAGE_SIZE = 96;
const FIRST_FEATURES: readonly PixelPoint[] = [
  [16, 24],
  [12, 64],
  [20, 52],
  [56, 56],
  [64, 32],
  [28, 36],
  [40, 16],
  [52, 70],
  [72, 68]
];
const SECOND_FEATURE_ORDER = [6, 5, 3, 0, 1, 4, 2, 7];

function transform([column, row]: PixelPoint): PixelPoint {
  return [column + row / 4 + 5, row - column / 8 + 7];
}

function renderScene(column: number, row: number) {
  if (column < 0 || row < 0 || column >= IMAGE_SIZE || row >= IMAGE_SIZE) return 0.055;
  const fieldColumn = Math.floor((column + row * 0.14) / 12);
  const fieldRow = Math.floor((row - column * 0.08) / 9);
  const texture = 0.025 * Math.sin(column * 2.1 + row * 1.2);
  let value = 0.25 + 0.17 * Math.sin(fieldColumn * 2.2 + fieldRow * 3.1) + texture;
  const river = Math.abs(row - (47 + 10 * Math.sin(column / 14)));
  if (river < 3) value = 0.09 + texture;
  if (Math.abs(column - (34 + row * 0.28)) < 0.8) value = 0.64;
  for (const [landmarkColumn, landmarkRow] of FIRST_FEATURES) {
    const distance = Math.abs(column - landmarkColumn) + Math.abs(row - landmarkRow);
    if (distance < 2.6) value = 0.84 - distance * 0.12;
  }
  return value;
}

function createFeatures(
  points: readonly PixelPoint[],
  descriptorRows: readonly number[],
  maskedRow = -1
): RegistrationFeatures {
  const descriptors = new Float32Array(points.length * XFEAT_DESCRIPTOR_DIMENSIONS);
  const validity = new Uint32Array(points.length).fill(1);
  descriptorRows.forEach((descriptor, row) => {
    if (descriptor >= 0) descriptors[row * XFEAT_DESCRIPTOR_DIMENSIONS + descriptor] = 1;
  });
  if (maskedRow >= 0) validity[maskedRow] = 0;
  return {coordinates: Float32Array.from(points.flatMap(point => point)), descriptors, validity};
}

/** Render the same continuous scene in two pixel frames and attach synthetic descriptors. */
export function createSyntheticImageRegistration() {
  const first = new Float32Array(IMAGE_SIZE ** 2);
  const second = new Float32Array(first.length);
  for (let row = 0; row < IMAGE_SIZE; row++) {
    for (let column = 0; column < IMAGE_SIZE; column++) {
      const index = row * IMAGE_SIZE + column;
      first[index] = renderScene(column, row);
      // A = [[1, 1/4], [-1/8, 1]], det(A) = 33/32. Undo translation before applying A⁻¹.
      const shiftedColumn = column - 5;
      const shiftedRow = row - 7;
      second[index] = renderScene(
        ((shiftedColumn - shiftedRow / 4) * 32) / 33,
        ((shiftedColumn / 8 + shiftedRow) * 32) / 33
      );
    }
  }

  const secondPoints = SECOND_FEATURE_ORDER.map(row => transform(FIRST_FEATURES[row]));
  secondPoints[1] = [63, 65]; // Matching descriptor at the wrong location.
  secondPoints.push([82, 75], [96, 75]); // A zero descriptor and an out-of-frame feature.
  // Mask row 1 so compacted slots diverge from the first-image row numbers.
  const firstFeatures = createFeatures(FIRST_FEATURES, [0, 1, 2, 3, -1, 5, 6, 0, 8], 1);
  const secondDescriptors = [6, 5, 3, 0, 1, -1, 2, 8, -1, 0];
  const secondFeatures = createFeatures(secondPoints, secondDescriptors);
  // Row 4 → 5 has cosine 0.8, even though the inner product is 8.
  firstFeatures.descriptors.set([3, 4], 4 * XFEAT_DESCRIPTOR_DIMENSIONS + 10);
  secondFeatures.descriptors[5 * XFEAT_DESCRIPTOR_DIMENSIONS + 11] = 2;
  // Row 7 has a one-way match. Row 8 → 7 has cosine 0.6, below the cutoff, and inner product 3.
  firstFeatures.descriptors.set([3, 4], 8 * XFEAT_DESCRIPTOR_DIMENSIONS + 8);
  const controls: PixelPoint[] = [
    [12, 12],
    [54, 24],
    [52, 68],
    [24, 60]
  ];
  return {
    first: {width: IMAGE_SIZE, height: IMAGE_SIZE, values: first},
    second: {width: IMAGE_SIZE, height: IMAGE_SIZE, values: second},
    input: {
      kind: 'features',
      first: firstFeatures,
      second: secondFeatures
    },
    maximumIterations: 64,
    parameters: {cosineThreshold: 0.75, inlierRadius: 0.75, seed: 0x6fedc},
    controlPoints: controls.map(point => ({first: point, second: transform(point)}))
  } satisfies ImageRegistrationProps & {controlPoints: RegistrationControlPoint[]};
}
