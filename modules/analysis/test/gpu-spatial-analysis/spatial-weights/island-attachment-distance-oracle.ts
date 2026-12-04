// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGeographicIslandAttachments} from './geographic-island-attachment-oracle';
import {
  getIslandAttachmentCSRReference,
  type IslandAttachmentScene
} from './island-attachment-test-utils';

export function createIslandDistanceScene(): IslandAttachmentScene & {weights: Float32Array} {
  return {
    positions: Float32Array.of(179, 0, -179, 0, 0, 60, 3, 64, -6, 60, 60, 0, NaN, 5, -178, 6),
    offsets: Uint32Array.of(0, 0, 0, 2, 2, 2, 3, 3, 3),
    neighbors: Uint32Array.of(3, 5, 2),
    weights: Float32Array.of(0.25, 3, 0.75)
  };
}

/** Binary64 haversine evaluated from the input endpoints, independently of GPU ranking. */
export function getIslandCentralAngle(
  positions: Float32Array,
  sourceRow: number,
  destinationRow: number
): number {
  const radiansPerDegree = Math.PI / 180;
  const longitudeDifference = Math.abs(positions[2 * destinationRow] - positions[2 * sourceRow]);
  const longitude = Math.min(longitudeDifference, 360 - longitudeDifference) * radiansPerDegree;
  const sourceLatitude = positions[2 * sourceRow + 1];
  const destinationLatitude = positions[2 * destinationRow + 1];
  const sourceCosine =
    Math.abs(sourceLatitude) === 90 ? 0 : Math.cos(sourceLatitude * radiansPerDegree);
  const destinationCosine =
    Math.abs(destinationLatitude) === 90 ? 0 : Math.cos(destinationLatitude * radiansPerDegree);
  const haversine =
    Math.sin(((destinationLatitude - sourceLatitude) * radiansPerDegree) / 2) ** 2 +
    sourceCosine * destinationCosine * Math.sin(longitude / 2) ** 2;
  return 2 * Math.asin(Math.sqrt(Math.min(1, haversine)));
}

export function getIslandDistanceReference(
  scene: IslandAttachmentScene,
  reciprocal: boolean,
  capacity: number,
  radius: number
) {
  const attachment = getGeographicIslandAttachments(scene);
  const csr = getIslandAttachmentCSRReference(scene, attachment, reciprocal, capacity);
  const distances = csr.neighbors.map(() => NaN);
  for (let sourceRow = 0; sourceRow < attachment.length; sourceRow++) {
    for (let slot = csr.offsets[sourceRow]; slot < csr.offsets[sourceRow + 1]; slot++) {
      if (csr.added[slot]) {
        distances[slot] =
          radius * getIslandCentralAngle(scene.positions, sourceRow, csr.neighbors[slot]);
      }
    }
  }
  return {...csr, attachment, distances};
}
