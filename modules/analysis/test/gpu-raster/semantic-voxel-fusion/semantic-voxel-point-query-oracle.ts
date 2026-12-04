// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MISSING_ATTRIBUTE_WORD = 0x7fc00000;

export const POINT_QUERY_LATTICE = {
  origin: [-0.75, -0.5, 0.25],
  voxelSize: 0.5,
  dimensions: [3, 4, 3],
  featureCount: 5
} as const;

export const POINT_QUERY_POSITIONS = Float32Array.of(
  -0.75,
  -0.5,
  0.25, // 0, including all three minimum planes
  -0.25,
  -0.25,
  0.25, // 1, exactly on an internal X plane
  -0.25 - 2 ** -25,
  -0.25,
  0.25, // 0, one float32 step left of that plane
  -0.75,
  0,
  0.75, // 15, exactly on internal Y and Z planes
  0.25,
  1.25,
  1.25, // 35, in the second occupancy word
  0.75,
  1.25,
  1.25, // X maximum
  0.25,
  1.5,
  1.25, // Y maximum
  0.25,
  1.25,
  1.75, // Z maximum
  -0.75,
  -0.5,
  0.25 - 2 ** -26, // One float32 step below the Z minimum
  -0.75,
  -0.5 - 2 ** -24,
  0.25, // One float32 step below the Y minimum
  -0.75 - 2 ** -24,
  -0.5,
  0.25, // One float32 step below the X minimum
  0.25,
  -0.25,
  0.25, // 2, occupied but unobserved
  -0.25,
  1.25,
  1.25, // 34, support changes with the second occupancy word
  NaN,
  -0.5,
  0.25,
  -0.75,
  Infinity,
  0.25,
  0.75 - 2 ** -24,
  1.5 - 2 ** -23,
  1.75 - 2 ** -23 // 35, immediately inside the upper corner
);
export const POINT_QUERY_SOURCE_IDS = Uint32Array.of(
  19,
  19,
  100,
  7,
  0xffffffff,
  99,
  1,
  99,
  3,
  5,
  16,
  6,
  14,
  11,
  20,
  27
);
export const POINT_QUERY_INITIAL_CELLS = [
  [0, [-0, 2 ** -149, -4, 8, -2]],
  [1, [1, 3, 5, -1, 0.125]],
  [15, [-7, 2, 0.5, 6, -8]],
  [35, [9, -3, 0.25, 12, 4]]
] as const;

export function createPointQueryDenseLattice(
  cells: readonly (readonly [number, readonly number[]])[]
) {
  const {
    dimensions: [width, height, depth],
    featureCount
  } = POINT_QUERY_LATTICE;
  const validity = new Uint32Array(width * height * depth);
  const meanWords = new Uint32Array(validity.length * featureCount).fill(MISSING_ATTRIBUTE_WORD);
  for (const [voxel, values] of cells) {
    validity[voxel] = 1;
    meanWords.set(new Uint32Array(Float32Array.from(values).buffer), voxel * featureCount);
  }
  return {validity, meanWords};
}

/**
 * Small independent lattice oracle. Enumerate cell boxes in x-fastest order and test membership
 * against their float64 boundaries. The dyadic fixture makes every box boundary exact.
 */
export function samplePointQueryLattice(
  positions: Float32Array,
  sourceIds: Uint32Array,
  lattice: ReturnType<typeof createPointQueryDenseLattice>,
  occupancy?: Uint32Array,
  frameReady = true
) {
  const {
    dimensions: [width, height, depth],
    origin,
    voxelSize,
    featureCount
  } = POINT_QUERY_LATTICE;
  const boxes: number[][] = [];
  for (let layer = 0; layer < depth; layer++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        boxes.push([column, row, layer].map((cell, axis) => origin[axis] + cell * voxelSize));
      }
    }
  }
  const attributes = new Uint32Array(sourceIds.length * featureCount).fill(MISSING_ATTRIBUTE_WORD);
  const validity = new Uint32Array(sourceIds.length);
  if (frameReady) {
    for (let pointRow = 0; pointRow < sourceIds.length; pointRow++) {
      const point = positions.subarray(pointRow * 3, (pointRow + 1) * 3);
      const voxel = boxes.findIndex(lowerCorner =>
        lowerCorner.every((lower, axis) => lower <= point[axis] && point[axis] < lower + voxelSize)
      );
      if (voxel < 0 || lattice.validity[voxel] === 0) continue;
      if (occupancy && ((occupancy[Math.floor(voxel / 32)] >>> (voxel % 32)) & 1) === 0) continue;
      validity[pointRow] = 1;
      attributes.set(
        lattice.meanWords.subarray(voxel * featureCount, (voxel + 1) * featureCount),
        pointRow * featureCount
      );
    }
  }
  return {
    attributes: Array.from(attributes),
    sourceIds: Array.from(sourceIds),
    validity: Array.from(validity)
  };
}
