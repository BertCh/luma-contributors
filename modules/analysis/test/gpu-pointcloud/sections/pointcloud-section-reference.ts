// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type SectionSample = {
  sourceRow: number;
  chainage: number;
  signedOffset: number;
  elevation: number;
};

/** Projects eligible rows in float64 using the unnormalized segment determinant. */
export function projectSectionOnHost(
  positions: Float32Array,
  alignment: Float32Array,
  halfWidth: number,
  mask?: Uint32Array,
  sourceRows = Array.from({length: positions.length / 3}, (_, row) => row)
): SectionSample[] {
  const samples: SectionSample[] = [];
  for (const sourceRow of sourceRows) {
    const [horizontalX, horizontalY, elevation] = positions.subarray(
      3 * sourceRow,
      3 * sourceRow + 3
    );
    if (mask?.[sourceRow] === 0 || ![horizontalX, horizontalY, elevation].every(Number.isFinite)) {
      continue;
    }
    let prefix = 0;
    let smallestDistance = Infinity;
    let chainage = 0;
    let signedOffset = 0;
    for (let vertex = 0; vertex < alignment.length - 2; vertex += 2) {
      const deltaX = alignment[vertex + 2] - alignment[vertex];
      const deltaY = alignment[vertex + 3] - alignment[vertex + 1];
      const length = Math.hypot(deltaX, deltaY);
      const relativeX = horizontalX - alignment[vertex];
      const relativeY = horizontalY - alignment[vertex + 1];
      const lengthSquared = deltaX ** 2 + deltaY ** 2;
      const projection = relativeX * deltaX + relativeY * deltaY;
      const determinant = deltaX * relativeY - deltaY * relativeX;
      const fraction =
        lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, projection / lengthSquared));
      let distance = Math.hypot(relativeX, relativeY);
      if (fraction === 1) {
        distance = Math.hypot(
          horizontalX - alignment[vertex + 2],
          horizontalY - alignment[vertex + 3]
        );
      } else if (fraction > 0) {
        distance = Math.abs(determinant) / length;
      }
      if (distance < smallestDistance) {
        smallestDistance = distance;
        chainage = prefix + fraction * length;
        signedOffset = Math.sign(determinant) * distance || 0;
      }
      prefix += length;
    }
    if (smallestDistance <= halfWidth) samples.push({sourceRow, chainage, signedOffset, elevation});
  }
  return samples;
}

/** Original left-turn fixture. Point rows intentionally differ from chainage order. */
export function getBentSectionFixture() {
  return {
    alignment: Float32Array.of(0, 0, 0, 0, 4, 0, 4, 0, 4, 4),
    positions: Float32Array.of(
      4.5,
      3,
      90, // 0: east of the northbound segment, with chainage 7.
      3.25,
      0.75,
      -3, // 1: equidistant from eastbound and northbound interiors.
      2,
      -1,
      42, // 2: exactly one unit from the eastbound segment.
      2,
      -1.125,
      99, // 3: beyond the slab.
      -0.5,
      0.25,
      4, // 4: repeated start ties the eastbound segment in the start cap.
      4,
      4.5,
      5, // 5: final cap, a collinear extension.
      4.375,
      -0.5,
      60, // 6: in the rounded outer bend, with foot at the corner.
      4.75,
      -0.75,
      61, // 7: inside the bend bounding square but outside the circle.
      4,
      0,
      3, // 8: on the repeated interior vertex.
      2,
      0,
      1000, // 9: masked.
      1,
      0,
      NaN, // 10: unavailable elevation.
      NaN,
      0,
      4, // 11: unavailable horizontal coordinate.
      4,
      2,
      104, // 12: on the northbound segment.
      -1,
      0,
      106 // 13: on the round cap boundary and outside both rectangles.
    ),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 7, 1)
  };
}

/**
 * Host equivalent of the union of PDAL filters.crop regions for the fixture above. At width 1
 * the segment-interior bands are closed 2D crop bounds [0,4]×[-1,1] and [3,5]×[0,4]. Set
 * point+distance crops at POINT(0 0), POINT(4 0), POINT(4 4), all with distance 1. Deduplicate
 * the union by original row. PDAL's circular crop uses a strict distance test, so row 13 is
 * excluded here and checked separately against the section's inclusive cap policy.
 */
export function cropBentSectionFixture(positions: Float32Array): number[] {
  const sourceRows: number[] = [];
  for (let sourceRow = 0; sourceRow < positions.length / 3; sourceRow++) {
    const horizontalX = positions[3 * sourceRow];
    const horizontalY = positions[3 * sourceRow + 1];
    const elevation = positions[3 * sourceRow + 2];
    if (![horizontalX, horizontalY, elevation].every(Number.isFinite)) continue;
    const insideEastbound = 0 <= horizontalX && horizontalX <= 4 && Math.abs(horizontalY) <= 1;
    const insideNorthbound = 0 <= horizontalY && horizontalY <= 4 && Math.abs(horizontalX - 4) <= 1;
    const insideCap = [
      [0, 0],
      [4, 0],
      [4, 4]
    ].some(([centerX, centerY]) => (horizontalX - centerX) ** 2 + (horizontalY - centerY) ** 2 < 1);
    if (insideEastbound || insideNorthbound || insideCap) sourceRows.push(sourceRow);
  }
  return sourceRows;
}

/** Hand-derived PDAL expectation for the finite input and pipeline in the stream registry. */
export const EXPECTED_PDAL_CROP_ROWS = [0, 1, 2, 4, 5, 6, 8, 9, 12];
