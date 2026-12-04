// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Bounds = readonly [number, number, number, number];

/** Uneven chunks split two coincident points; an empty chunk separates their row ranges. */
export const EXACT_DENSITY_CHUNK_LENGTHS = [1, 0, 4, 2, 2] as const;
export const DENSITY_FRAME_ORIGIN = 2 ** 20;
export const EXACT_DENSITY_BOUNDS = [
  DENSITY_FRAME_ORIGIN,
  DENSITY_FRAME_ORIGIN,
  DENSITY_FRAME_ORIGIN + 4,
  DENSITY_FRAME_ORIGIN + 2
] as const;
export const EXACT_DENSITY_POSITIONS = Float32Array.of(
  0.5,
  1.5,
  0.5,
  1.5,
  1,
  1.5,
  1.5,
  0.5,
  3.5,
  0.5,
  3.5,
  1.5,
  5,
  0.5,
  NaN,
  0.5,
  2.5,
  0.5
).map(value => DENSITY_FRAME_ORIGIN + value);
export const EXACT_DENSITY_WEIGHTS = Float32Array.of(2, 3, 4, 1, 100, 0, 9, 9, -1);
export const EXACT_DENSITY_MASK = Uint32Array.of(1, 7, 1, 1, 0, 1, 1, 1, 1);

/** An exhaustive monolithic Epanechnikov oracle for this north-up, unit-bandwidth scene. */
export function computeExactDensityReference(mask: Uint32Array) {
  const [minimumX, minimumY, maximumX, maximumY] = EXACT_DENSITY_BOUNDS;
  const included = Array.from(mask, (entry, row) => {
    const horizontal = EXACT_DENSITY_POSITIONS[2 * row];
    const vertical = EXACT_DENSITY_POSITIONS[2 * row + 1];
    return Number(
      entry !== 0 &&
        EXACT_DENSITY_WEIGHTS[row] >= 0 &&
        horizontal >= minimumX &&
        horizontal <= maximumX &&
        vertical >= minimumY &&
        vertical <= maximumY
    );
  });
  const invalidCount = included.filter(entry => entry === 0).length;
  const weightSum = included.reduce(
    (sum, entry, row) => sum + entry * EXACT_DENSITY_WEIGHTS[row],
    0
  );
  const values = Array.from({length: 8}, (_, cell) => {
    if (weightSum === 0) return NaN;
    const centerX = minimumX + (cell % 4) + 0.5;
    const centerY = maximumY - Math.floor(cell / 4) - 0.5;
    let numerator = 0;
    for (const [row, eligible] of included.entries()) {
      if (!eligible) continue;
      const distanceSquared =
        (EXACT_DENSITY_POSITIONS[2 * row] - centerX) ** 2 +
        (EXACT_DENSITY_POSITIONS[2 * row + 1] - centerY) ** 2;
      numerator += EXACT_DENSITY_WEIGHTS[row] * Math.max(0, 1 - distanceSquared);
    }
    return (2 * numerator) / (Math.PI * weightSum);
  });
  return {included, invalidCount, weightSum, values};
}

export const RECTANGULAR_WIDE_GRID_SIZE = [4, 2] as const;
export const RECTANGULAR_WIDE_BOUNDS = [-(2 ** 126), 0, 2 ** 126, 2] as const;
export const RECTANGULAR_ORDINARY_BOUNDS = [-2, 0, 2, 2] as const;
const positiveEdge = new Float32Array(Uint32Array.of(0x7dffffff, 0x7e000000, 0x7e000001).buffer);
export const RECTANGULAR_WIDE_POSITIONS = Float32Array.of(
  RECTANGULAR_WIDE_BOUNDS[0],
  0,
  -1,
  0.5,
  0,
  0.5,
  1,
  0.5,
  positiveEdge[0],
  1.5,
  positiveEdge[1],
  1.5,
  positiveEdge[2],
  1.5,
  RECTANGULAR_WIDE_BOUNDS[2],
  2,
  0,
  3,
  NaN,
  1.5
);
export const RECTANGULAR_WIDE_WEIGHTS = Float32Array.of(1, 2, 4, 8, 16, 32, -64, 128, 256, 512);

/** Decode an encoded float32 as a signed integer in units of the smallest subnormal. */
function getFloat32Integer(value: number): bigint {
  const [bits] = new Uint32Array(Float32Array.of(value).buffer);
  const exponent = (bits >>> 23) & 0xff;
  const fraction = (bits & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(fraction) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 ? -magnitude : magnitude;
}

/** A wide-grid key histogram. BigInt division exactly floors the nonnegative cell coordinate. */
export function computeRectangularDensityReference(bounds: Bounds) {
  const [columnCount, rowCount] = RECTANGULAR_WIDE_GRID_SIZE;
  const [minimumX, minimumY, maximumX, maximumY] = bounds;
  const counts = new Array<number>(columnCount * rowCount).fill(0);
  const sums = new Array<number>(columnCount * rowCount).fill(0);
  const getAxisCell = (value: number, minimum: number, maximum: number, count: number) => {
    if (minimum === maximum) return 0;
    if (value === maximum) return count - 1;
    const lower = getFloat32Integer(minimum);
    return Number(
      ((getFloat32Integer(value) - lower) * BigInt(count)) / (getFloat32Integer(maximum) - lower)
    );
  };
  const keys = Array.from(RECTANGULAR_WIDE_WEIGHTS, (weight, row) => {
    const horizontal = RECTANGULAR_WIDE_POSITIONS[2 * row];
    const vertical = RECTANGULAR_WIDE_POSITIONS[2 * row + 1];
    if (
      !(
        horizontal >= minimumX &&
        horizontal <= maximumX &&
        vertical >= minimumY &&
        vertical <= maximumY
      )
    )
      return 0xffffffff;
    const cell =
      getAxisCell(vertical, minimumY, maximumY, rowCount) * columnCount +
      getAxisCell(horizontal, minimumX, maximumX, columnCount);
    counts[cell]++;
    sums[cell] += weight;
    return cell;
  });
  return {keys, counts, sums};
}
