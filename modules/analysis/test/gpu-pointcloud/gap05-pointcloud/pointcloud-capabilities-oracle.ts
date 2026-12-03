// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const FLOAT32_WORD = new DataView(new ArrayBuffer(4));

/** Finite float32, expressed as a signed integer number of 2^-149 units. */
function getFloat32Units(value: number): bigint {
  FLOAT32_WORD.setFloat32(0, value);
  const word = FLOAT32_WORD.getUint32(0);
  const exponent = (word >>> 23) & 0xff;
  const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return word >>> 31 ? -magnitude : magnitude;
}

/** Round a nonnegative squared norm in 2^-298 units directly to float32. */
function roundSquaredNorm(value: bigint): number {
  if (value === 0n) return 0;
  const shift = BigInt(Math.max(149, value.toString(2).length - 24));
  const truncated = value >> shift;
  const remainder = value - (truncated << shift);
  const half = 1n << (shift - 1n);
  const roundUp = remainder > half || (remainder === half && (truncated & 1n) !== 0n);
  return Math.fround(Number(truncated + (roundUp ? 1n : 0n)) * 2 ** (Number(shift) - 298));
}

/** Direct row-wise float64 sums, independent of the GPU sort and centroid tree. */
export function referenceVoxelCentroids(
  positions: Float32Array,
  gridSize: readonly [number, number, number],
  parameters: Float32Array,
  mask?: Uint32Array
) {
  const voxelCount = gridSize[0] * gridSize[1] * gridSize[2];
  const counts = new Uint32Array(voxelCount);
  const sums = new Float64Array(voxelCount * 3);
  const representatives = new Uint32Array(voxelCount).fill(0xffffffff);
  const maximumVoxelSize = 2 ** (127 - Math.ceil(Math.log2(Math.max(...gridSize))));
  const complete = Number(
    parameters.every(Number.isFinite) &&
      parameters[3] >= 2 ** -126 &&
      parameters[3] <= maximumVoxelSize
  );
  if (complete) {
    const origin = Array.from(parameters.subarray(0, 3), getFloat32Units);
    const voxelSize = getFloat32Units(parameters[3]);
    for (let row = 0; row < positions.length / 3; row++) {
      if (mask?.[row] === 0) continue;
      const point = positions.subarray(row * 3, row * 3 + 3);
      if (!point.every(Number.isFinite)) continue;
      const cell = Array.from(point, (value, axis) => {
        const offset = getFloat32Units(value) - origin[axis];
        return offset < 0n ? -1 : Number(offset / voxelSize);
      });
      if (!cell.every((value, axis) => value >= 0 && value < gridSize[axis])) continue;
      const voxel = cell[0] + gridSize[0] * (cell[1] + gridSize[1] * cell[2]);
      counts[voxel]++;
      representatives[voxel] = Math.min(representatives[voxel], row);
      for (let axis = 0; axis < 3; axis++) sums[voxel * 3 + axis] += point[axis];
    }
  }
  return {
    counts: Array.from(counts),
    centroids: Array.from(
      Float32Array.from(sums, (value, word) => value / Math.max(1, counts[Math.floor(word / 3)]))
    ),
    representatives: Array.from(representatives),
    complete
  };
}

export const VOXEL_FIXTURE_GRID_SIZE = [3, 2, 2] as const;
export const VOXEL_FIXTURE_PARAMETERS = Float32Array.of(-2, -1, -4, 2);
export const VOXEL_FIXTURE_POSITIONS = Float32Array.of(
  0,
  -1,
  -4,
  -2,
  -1,
  -4,
  3.5,
  2.5,
  -0.5,
  1,
  -0.5,
  -3,
  2,
  0,
  -3.5,
  0.5,
  0,
  -2.5,
  1.5,
  0.5,
  -2.25,
  0.25,
  0,
  -3.25,
  4,
  0,
  -3,
  NaN,
  0,
  -3,
  -0.5,
  1,
  -4,
  -1,
  -1,
  -2,
  -2.25,
  0,
  -3,
  2,
  -1,
  -2,
  0,
  Infinity,
  -3
);
export const VOXEL_FIXTURE_MASK = Uint32Array.from({length: 15}, (_, row) => (row === 4 ? 0 : 7));

export type NeighborhoodBounds = {
  minimum: readonly [number, number, number];
  maximum: readonly [number, number, number];
};

/** Exhaustive exact dyadic norms, independent of indexing and lane merges. */
export function referenceNeighborhoods(
  positions: Float32Array,
  queryRows: Uint32Array,
  radius: number,
  capacity: number,
  supportBounds?: NeighborhoodBounds,
  gridBounds?: NeighborhoodBounds
) {
  const pointCount = positions.length / 3;
  const indices: number[] = [];
  const squaredDistances: number[] = [];
  const counts: number[] = [];
  const status: number[] = [];
  const maximumDistance = 3.4028234663852886e38;
  const radiusUnits = getFloat32Units(radius);
  const squaredRadius = radiusUnits * radiusUnits;
  const getPoint = (row: number) => positions.subarray(3 * row, 3 * row + 3);
  const eligible = (point: Float32Array) =>
    point.every(
      (value, axis) =>
        Number.isFinite(value) &&
        (!gridBounds || (value >= gridBounds.minimum[axis] && value < gridBounds.maximum[axis]))
    );
  for (const queryRow of queryRows) {
    const query = getPoint(queryRow);
    const valid = queryRow < pointCount && eligible(query);
    const candidates: {row: number; squaredDistance: bigint}[] = [];
    if (valid) {
      const queryUnits = Array.from(query, getFloat32Units);
      for (let row = 0; row < pointCount; row++) {
        const point = getPoint(row);
        if (row === queryRow || !eligible(point)) continue;
        let squaredDistance = 0n;
        for (let axis = 0; axis < 3; axis++) {
          const difference = getFloat32Units(point[axis]) - queryUnits[axis];
          squaredDistance += difference * difference;
        }
        if (squaredDistance <= squaredRadius) candidates.push({row, squaredDistance});
      }
    }
    candidates.sort((first, second) =>
      first.squaredDistance === second.squaredDistance
        ? first.row - second.row
        : first.squaredDistance < second.squaredDistance
          ? -1
          : 1
    );
    const supported =
      !supportBounds ||
      query.every((value, axis) => {
        if (!Number.isFinite(value)) return false;
        const positionUnits = getFloat32Units(value);
        return (
          positionUnits - radiusUnits >= getFloat32Units(supportBounds.minimum[axis]) &&
          positionUnits + radiusUnits <= getFloat32Units(supportBounds.maximum[axis])
        );
      });
    counts.push(candidates.length);
    status.push(
      queryRow >= pointCount
        ? 1
        : (valid ? 0 : 1) | (candidates.length > capacity ? 2 : 0) | (supported ? 0 : 4)
    );
    for (let slot = 0; slot < capacity; slot++) {
      const candidate = candidates[slot];
      indices.push(candidate?.row ?? 0xffffffff);
      squaredDistances.push(
        candidate ? roundSquaredNorm(candidate.squaredDistance) : maximumDistance
      );
    }
  }
  return {indices, squaredDistances, counts, status};
}
