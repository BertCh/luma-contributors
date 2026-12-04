// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ISLAND_ATTACHMENT_NONE, type IslandAttachmentScene} from './island-attachment-test-utils';

type UnitVector = readonly [number, number, number];

function getUnitVector(longitude: number, latitude: number): UnitVector | undefined {
  if (
    !Number.isFinite(longitude) ||
    !Number.isFinite(latitude) ||
    Math.abs(longitude) > 180 ||
    Math.abs(latitude) > 90
  ) {
    return undefined;
  }
  if (Math.abs(latitude) === 90) return [0, 0, Math.sign(latitude)];
  const latitudeRadians = (latitude * Math.PI) / 180;
  const longitudeRadians = (longitude * Math.PI) / 180;
  const horizontal = Math.cos(latitudeRadians);
  return [
    horizontal * Math.cos(longitudeRadians),
    Math.abs(longitude) === 180 ? 0 : horizontal * Math.sin(longitudeRadians),
    Math.sin(latitudeRadians)
  ];
}

/** Independent float64 reference: central angle from the 3D cross-product norm and dot product. */
function getCentralAngle(first: UnitVector, second: UnitVector): number {
  const crossLength = Math.hypot(
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  );
  const dotProduct = first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
  return Math.atan2(crossLength, dotProduct);
}

export function getGeographicIslandAttachments(scene: IslandAttachmentScene): number[] {
  const vectors = Array.from({length: scene.positions.length / 2}, (_, row) =>
    getUnitVector(scene.positions[2 * row], scene.positions[2 * row + 1])
  );
  return vectors.map((origin, row) => {
    let nearest = ISLAND_ATTACHMENT_NONE;
    if (origin && scene.offsets[row] === scene.offsets[row + 1]) {
      let minimum = Infinity;
      for (let other = 0; other < vectors.length; other++) {
        const candidate = vectors[other];
        if (other === row || !candidate) continue;
        const angle = getCentralAngle(origin, candidate);
        // Ascending row order retains the first equal angle.
        if (angle < minimum) {
          minimum = angle;
          nearest = other;
        }
      }
    }
    return nearest;
  });
}

/** One island, with two candidate rows that already carry a reciprocal edge. */
export function createThreeRepresentativeScene(
  positions: readonly number[]
): IslandAttachmentScene & {weights: Float32Array} {
  return {
    positions: Float32Array.from(positions),
    offsets: Uint32Array.of(0, 0, 1, 2),
    neighbors: Uint32Array.of(2, 1),
    weights: Float32Array.of(0.5, 0.5)
  };
}

/** A fixed all-island scene with one allocated but unused source edge slot. */
export function createEmptyIslandScene(
  positions: Float32Array
): IslandAttachmentScene & {weights: Float32Array} {
  return {
    positions,
    offsets: new Uint32Array(positions.length / 2 + 1),
    neighbors: new Uint32Array(1),
    weights: new Float32Array(1)
  };
}

export function createGeographicIslandScene(): IslandAttachmentScene & {weights: Float32Array} {
  const positions = new Float32Array([
    179.75,
    0,
    -179.75,
    0,
    177,
    0,
    -177,
    0, // 0 and 1 are closer across the seam.
    0,
    89,
    30,
    89,
    0,
    87.5, // 4 is closer to 5 along the high latitude than to 6.
    0,
    -30,
    -10,
    -30,
    10,
    -30, // 8 and 9 tie. In a four-column grid, 9 is in 7's own cell.
    NaN,
    0,
    179.75,
    90.5,
    180.125,
    0,
    0,
    Infinity, // 10–12 unusable, 13 has an original edge.
    0,
    -90,
    110,
    -65,
    -110,
    -65,
    120,
    -75,
    -120,
    -75,
    140,
    -80
  ]);
  const rowCount = positions.length / 2;
  const islands = new Set([0, 1, 4, 7, 10, 11, 12]);
  const offsets = new Uint32Array(rowCount + 1);
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (let row = 0; row < rowCount; row++) {
    if (!islands.has(row)) {
      neighbors.push((row + 1) % rowCount);
      weights.push(row === 9 ? 0 : (row + 1) / 16);
    }
    offsets[row + 1] = neighbors.length;
  }
  return {
    positions,
    offsets,
    neighbors: Uint32Array.from(neighbors),
    weights: Float32Array.from(weights)
  };
}
