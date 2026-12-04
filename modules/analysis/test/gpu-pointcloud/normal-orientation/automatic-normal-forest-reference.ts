// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getInputDotSign} from './normal-orientation-reference';

type AutomaticForestInput = {
  positions: Float32Array;
  normals: Float32Array;
  radius?: number;
  mask?: Uint32Array;
  featureStatus?: Uint32Array;
};

/** Signed coordinate in units of the least positive float32, 2^-149. */
function getCoordinateInteger(word: number): bigint {
  const exponent = (word >>> 23) & 0xff;
  const significand = (word & 0x007fffff) + (exponent === 0 ? 0 : 0x00800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(1, exponent) - 1);
  return word >>> 31 ? -magnitude : magnitude;
}

/** Round a squared distance in units of 2^-298 to the nearest-even float32 value. */
function roundSquaredDistance(squaredDistance: bigint): number {
  // Retain 24 significant bits for normals, with a minimum step of 2^-149 for subnormals.
  const shift = Math.max(149, squaredDistance.toString(2).length - 24);
  const step = 1n << BigInt(shift);
  const lower = squaredDistance / step;
  const twiceRemainder = 2n * (squaredDistance % step);
  const roundUp = twiceRemainder > step || (twiceRemainder === step && lower % 2n === 1n);
  return (Number(lower) + Number(roundUp)) * 2 ** (shift - 298);
}

/** Exact radius admission, float32 edge ordering and Kruskal with an explicit tree walk. */
export function orientAutomaticNormalsOnCPU({
  positions,
  normals,
  radius = Infinity,
  mask,
  featureStatus
}: AutomaticForestInput) {
  const pointCount = positions.length / 3;
  const readRow = (values: Float32Array, row: number) => values.subarray(3 * row, 3 * row + 3);
  const radiusValid =
    radius === 0 || radius === Infinity || (radius >= 2 ** -62 && radius <= 2 ** 63);
  const positionWords = new Uint32Array(positions.buffer, positions.byteOffset, positions.length);
  const normalWords = new Uint32Array(normals.buffer, normals.byteOffset, normals.length);
  const squaredRadius =
    radiusValid && radius !== Infinity
      ? getCoordinateInteger(new Uint32Array(Float32Array.of(radius).buffer)[0]) ** 2n
      : null;
  let inputIncomplete = Number(!radiusValid);
  let candidateOverflow = 0;
  const rows = Array.from({length: pointCount}, (_, row) => {
    if (mask?.[row] === 0) return null;
    const featureFlags = featureStatus?.[row] ?? 0;
    if ((featureFlags & 2) !== 0) candidateOverflow = 1;
    if ((featureFlags & 12) !== 0) inputIncomplete = 1;
    const position = readRow(positions, row);
    const normal = readRow(normals, row);
    if (!position.every(value => Math.abs(value) <= 2 ** 61) || !normal.every(Number.isFinite)) {
      inputIncomplete = 1;
      return null;
    }
    if ((featureFlags & 5) !== 0 || !normal.some(value => Math.abs(value) >= 2 ** -126)) {
      return null;
    }
    return Array.from(positionWords.subarray(3 * row, 3 * row + 3), getCoordinateInteger);
  });

  const candidates: {first: number; second: number; distanceKey: number; sign: number}[] = [];
  for (const [first, firstRow] of rows.entries()) {
    if (!radiusValid || !firstRow) continue;
    for (let second = first + 1; second < pointCount; second++) {
      const secondRow = rows[second];
      if (!secondRow) continue;
      const squaredDistance = firstRow.reduce(
        (sum, coordinate, axis) => sum + (coordinate - secondRow[axis]) ** 2n,
        0n
      );
      if (squaredRadius !== null && squaredDistance > squaredRadius) continue;
      candidates.push({
        first,
        second,
        distanceKey: roundSquaredDistance(squaredDistance),
        sign: getInputDotSign(normalWords, first, second)
      });
    }
  }
  candidates.sort(
    (first, second) =>
      first.distanceKey - second.distanceKey ||
      first.first - second.first ||
      first.second - second.second
  );

  const representative = rows.map((_, index) => index);
  const findRoot = (row: number) => {
    while (row !== representative[row]) row = representative[row];
    return row;
  };
  const tree = rows.map((): {row: number; sign: number}[] => []);
  const selectedEdges: [number, number][] = [];
  for (const {first, second, sign} of candidates) {
    const firstRoot = findRoot(first);
    const secondRoot = findRoot(second);
    if (firstRoot === secondRoot) continue;
    representative[secondRoot] = firstRoot;
    selectedEdges.push([first, second]);
    tree[first].push({row: second, sign});
    tree[second].push({row: first, sign});
  }

  const validity = new Uint32Array(pointCount);
  const componentRows = new Uint32Array(pointCount).fill(0xffffffff);
  const resultNormals = new Float32Array(normals.length);
  for (const [anchor, anchorRow] of rows.entries()) {
    if (!anchorRow || validity[anchor]) continue;
    const stack = [{row: anchor, sign: 1}];
    while (stack.length > 0) {
      const {row, sign} = stack.pop()!;
      if (validity[row]) continue;
      validity[row] = 1;
      componentRows[row] = anchor;
      for (let axis = 0; axis < 3; axis++) {
        resultNormals[row * 3 + axis] = sign * normals[row * 3 + axis];
      }
      for (const link of tree[row]) stack.push({row: link.row, sign: sign * link.sign});
    }
  }
  return {
    selectedEdges,
    normals: resultNormals,
    validity,
    componentRows,
    inputIncomplete,
    candidateOverflow
  };
}

export function makeEndpointOrderInput() {
  return {
    positions: Float32Array.of(0, 0, 0, 0, 1, 0, 3, 1, 0, 3, 0, 0),
    normals: Float32Array.of(1, 0, 0, 1, 2, 0, 1, -2, 0, 1, 0, 0),
    radius: 3
  };
}

export function makeRoundedDistanceTieInput() {
  return {
    positions: Float32Array.of(0, 0, 0, 1, 2 ** -13, 0, 1, 0, 0),
    normals: Float32Array.of(1, 0, 0, 1, 2, 0, -1, 2, 0),
    radius: Infinity
  };
}

export function makeAutomaticForestInput() {
  return {
    positions: Float32Array.of(
      0,
      0,
      0,
      0,
      0,
      2,
      0,
      0,
      3,
      6,
      0,
      0,
      7,
      1,
      0,
      7,
      0,
      1,
      3,
      0,
      0,
      20,
      0,
      0
    ),
    normals: Float32Array.of(
      1,
      -0,
      0,
      1,
      2,
      -0,
      1,
      -2,
      0,
      1,
      -0,
      0,
      1,
      2,
      0,
      1,
      -2,
      -0,
      1,
      0,
      0,
      -1,
      -0,
      0
    ),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 5),
    radius: 3
  };
}
