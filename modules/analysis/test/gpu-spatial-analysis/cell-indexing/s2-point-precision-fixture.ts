// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {s2PointToCell, s2TokenToCell, splitKey} from './cell-indexing-oracle';

export const S2_POINT_PRECISION_LEVELS = [26, 27, 28, 29, 30] as const;

/** Fixed-size face and neighbour boundary probes, expressed as float32 degree inputs. */
export function getS2PointPrecisionFixture(level: number) {
  const size = 2 ** level;
  const degreesPerRadian = 180 / Math.PI;
  const latitude = (2 * degreesPerRadian) / size;
  const longitudeForCellOffset = (offset: number) => ((4 / 3) * offset * degreesPerRadian) / size;
  const faceEdgeStep = 2 ** -18;
  // This offset survives float32 rounding on either side of a complete longitude turn.
  const canonicalLongitude = 45 + 2 ** -14;
  const positions = Float32Array.of(
    longitudeForCellOffset(-1.25),
    latitude,
    longitudeForCellOffset(-0.75),
    latitude,
    longitudeForCellOffset(0.75),
    latitude,
    longitudeForCellOffset(1.25),
    latitude,
    45 - faceEdgeStep,
    latitude,
    45 + faceEdgeStep,
    latitude,
    45,
    latitude, // Exactly between faces 0 and 1.
    0,
    latitude, // Exactly on the central column edge.
    degreesPerRadian * 2 ** -40,
    latitude, // Inside the guard, off the edge.
    longitudeForCellOffset(0.75),
    0, // Exactly on the central row edge.
    0,
    100, // Clamps to a pole, where both projected axes touch edges.
    45,
    latitude, // The same face tie, excluded by the mask.
    NaN,
    latitude,
    45,
    Infinity,
    canonicalLongitude,
    latitude,
    canonicalLongitude + 360,
    latitude
  );
  const mask = new Uint32Array(positions.length / 2).fill(3);
  mask[11] = 0;
  const keys = Array.from(mask, (_, row) => {
    if (row >= 6 && row < 14) return 0n;
    const longitude = row === 15 ? canonicalLongitude : positions[2 * row];
    return s2PointToCell(longitude, positions[2 * row + 1], level);
  });
  const cells = Uint32Array.from(keys.flatMap(splitKey));
  const validity = Uint32Array.from(keys, key => Number(key !== 0n));
  return {positions, mask, keys, cells, validity, unresolvedCount: 5};
}

export function getS2PointPrecisionCutoffFixture() {
  const degreesPerRadian = 180 / Math.PI;
  const latitude = degreesPerRadian * 2 ** -29;
  const cutoffLongitude = degreesPerRadian * (4 / 3) * 2 ** -38;
  const inside = cutoffLongitude * (1 - 2 ** -18);
  const outside = cutoffLongitude * (1 + 2 ** -18);
  // The latitude gives j = 2^29 + 1. The outside rows have i = 2^29 and i = 2^29 - 1.
  // Use literal Hilbert keys so clipping or a changed cutoff cannot agree with its own oracle.
  return {
    positions: Float32Array.of(
      inside,
      latitude,
      outside,
      latitude,
      -inside,
      latitude,
      -outside,
      latitude
    ),
    cells: Uint32Array.from(
      [0n, 0x1000_0000_0000_0003n, 0n, 0x0fff_ffff_ffff_fffdn].flatMap(splitKey)
    ),
    validity: Uint32Array.of(0, 1, 0, 1),
    unresolvedCount: 2
  };
}

export function getS2PointPrecisionFaceFixture() {
  const poleStep = 2 ** -17;
  const latitude = (180 / Math.PI) * 2 ** -25;
  // At level 26 these faces have local IJ offsets (-6,-4), (-2,-14), (1,-7), and (3,5)
  // from (2^25, 2^25). The last valid row has offsets (5,3) on face 2. The literal tokens
  // follow the published kIJtoPos and kPosToOrientation traversals and the level-26 marker.
  // https://github.com/google/s2geometry/blob/master/src/s2/s2coords_internal.h
  const rows = [
    [30, 90 - poleStep, '4555555555556d'],
    [180 - 2 ** -16, latitude, '655555555555f1'],
    [-90 - poleStep, -latitude, '9aaaaaaaaaaad1'],
    [30, -90 + poleStep, 'b0000000000069'],
    [-150, 90 - poleStep, '50000000000069'],
    // Without clamping, the preceding row is the same spherical point as this one.
    [30, 90 + poleStep, 'X']
  ] as const;
  const keys = rows.map(([, , token]) => s2TokenToCell(token));
  return {
    positions: Float32Array.from(
      rows.flatMap(([longitude, latitudeDegrees]) => [longitude, latitudeDegrees])
    ),
    cells: Uint32Array.from(keys.flatMap(splitKey)),
    validity: Uint32Array.from(keys, key => Number(key !== 0n)),
    unresolvedCount: 1
  };
}
