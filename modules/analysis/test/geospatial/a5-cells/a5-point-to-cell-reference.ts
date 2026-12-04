// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {cellToBoundary} from 'a5-js';
import {computeA5PointToCellOnCPU} from '../../../src/geospatial-analysis/a5-cells/cpu-a5-point-to-cell-operation';
import {NORTH_FACE, packA5Keys} from './a5-reference';

export const MISSING_A5_KEY = 0xffffffffffffffffn;

// At resolution 2 this projects near (0.8, 0.3) in the local lattice of northern
// quintant 4. The triangular split i+j=1 suggests raw digit 1, but the point lies
// inside the raw digit 0 pentagon. This quintant reverses the digit, storing 3.
export const A5_PENTAGON_REFINEMENT_POINT = [-147.2, 72.1] as const;
export const A5_PENTAGON_REFINEMENT_KEY = 0x0380000000000000n;

// At r29 these two exactly representable latitudes lie along the northern quintant
// 4 bisector, near (32.848, 32.848) and (65.695, 65.695) in the triangular lattice.
// In their respective pentagons' canonical frames they lie near (0.152, 0.152)
// and (0.305, 0.305). Both clear the closest edge by more than 0.03 plane units.
// After the inverse digit permutation and curve reversal their keys are 2^58 minus
// 0x4006 and 0x10016 respectively. The Node test checks independent binary64 lookups
// at the inputs and at nearby points on both sides in longitude and latitude.
export const A5_FINE_INTERIORS = [
  {longitude: -165, latitude: 90 - 2 ** -17, key: 0x03ff_ffff_ffff_bffan},
  {longitude: -165, latitude: 90 - 2 ** -16, key: 0x03ff_ffff_fffe_ffean}
] as const;

// At the same latitude, longitude −57° plus A5's 93° offset gives an azimuth of
// 36°, on the ray shared by northern quintants 0 and 1.
export const A5_FINE_BOUNDARY_POINT = [-57, A5_FINE_INTERIORS[0].latitude] as const;

// Resolution 3 centers chosen by face and relative quintant to cover every
// orientation. The swapped uw case encodes raw digits (0, 3) as (1, 0).
export const A5_ORIENTATION_INTERIORS = [
  {orientation: 'uv', key: (6n << 58n) | (1n << 53n)},
  {orientation: 'vu', key: (15n << 54n) | (1n << 53n)},
  {orientation: 'uw', key: (1n << 58n) | (4n << 54n) | (1n << 53n)},
  {orientation: 'wu', key: (10n << 58n) | (15n << 54n) | (1n << 53n)},
  {orientation: 'vw', key: (2n << 58n) | (15n << 54n) | (1n << 53n)},
  {orientation: 'wv', key: (7n << 58n) | (1n << 53n)}
] as const;

/** Find the edge midpoint toward face 1 using A5's independent inverse projection. */
export function makeA5FaceBoundaryFixture(): Float32Array {
  const seam = cellToBoundary(NORTH_FACE, {closedRing: false, segments: 2}).find(
    ([longitude, latitude]) => Math.abs(longitude + 93) < 1e-8 && latitude > 0
  );
  if (!seam) throw new Error('The pinned A5 north face no longer has its expected edge midpoint');
  const [longitude, latitude] = seam;
  return new Float32Array([
    longitude,
    latitude + 0.2,
    longitude,
    latitude - 0.2,
    longitude,
    latitude,
    71,
    90,
    -129,
    -90,
    -180,
    10,
    180,
    10,
    181,
    0,
    0,
    -91,
    NaN,
    0,
    0,
    Infinity,
    12,
    55
  ]);
}

/** The installed binary64 lookup is authoritative for keys; each unresolved test row is explicit. */
export function referenceA5Lookup(
  positions: Float32Array,
  resolution: number,
  mask: Uint32Array | undefined,
  unresolved: readonly number[]
) {
  const reference = computeA5PointToCellOnCPU(positions, {resolution, mask});
  const keyWords = new DataView(reference.cells.buffer);
  const flags: number[] = [];
  const cells: bigint[] = [];
  for (let row = 0; row < reference.validity.length; row++) {
    let flag = 0;
    if (mask?.[row] === 0) flag = 1;
    else if (reference.validity[row] === 0) flag = 2;
    else if (unresolved.includes(row)) flag = 4;
    flags.push(flag);
    cells.push(flag === 0 ? keyWords.getBigUint64(8 * row, true) : MISSING_A5_KEY);
  }
  return {
    cells: packA5Keys(cells),
    validity: Uint32Array.from(flags, flag => Number(flag === 0)),
    flags: Uint32Array.from(flags),
    invalidCount: flags.filter(flag => flag === 2).length,
    unresolvedCount: flags.filter(flag => flag === 4).length
  };
}
