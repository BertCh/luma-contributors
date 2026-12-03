// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Last globally uniform resolution in A5 0.8; its resolution 30 falls back to 29 in 18 quintants. */
export const A5_MAXIMUM_RESOLUTION = 29;

/** Exact marker position, constrained suffix width and header bound for the A5 0.8 layout. */
export function getA5KeyLayout(resolution: number): {
  markerBit: number;
  suffixBitCount: number;
  headerLimit: number;
} {
  const markerBit = resolution < 2 ? 57 - resolution : 59 - 2 * resolution;
  return {
    markerBit,
    // Resolution 1 has no curve digits, and bit 57 above the marker is reserved as zero.
    suffixBitCount: resolution === 1 ? 58 : markerBit + 1,
    headerLimit: resolution === 0 ? 12 : 60
  };
}

/** Tests both the face or quintant header and the resolution marker with its zero suffix. */
export function isA5CellAtResolution(cell: unknown, resolution: number): cell is bigint {
  if (typeof cell !== 'bigint' || cell <= 0n) return false;
  const {markerBit, suffixBitCount, headerLimit} = getA5KeyLayout(resolution);
  const marker = 1n << BigInt(markerBit);
  const suffixMask = (1n << BigInt(suffixBitCount)) - 1n;
  return cell >> 58n < BigInt(headerLimit) && (cell & suffixMask) === marker;
}
