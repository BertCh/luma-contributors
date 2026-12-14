// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-sampling';
import {
  appendTetrahedralPrism,
  createLinearTetrahedralMesh,
  type TetrahedralMesh,
  validateMeshDivisions
} from './tetrahedral-mesh';

/** Sweeps a normal-thickened meridian around +z to mesh a bell, gong, or other shell. */
export function createRevolvedShellTetrahedralMesh(options: {
  /** Mid-surface [radius, height] coordinates in metres, from crown to lip. */
  profile: ReadonlyArray<readonly [number, number]>;
  /** Thickness in metres, or a function of normalized arc length from crown (0) to lip (1). */
  thickness: number | ((profileParameter: number) => number);
  angularDivisions: number;
  /** When supplied, resamples the mid-surface into this many equal arc-length spans. */
  profileDivisions?: number;
  /** Number of layers through the thickness, default 2. */
  thicknessDivisions?: number;
  /** Closes at the axis, adding a flat centre if needed. Defaults to true for a zero-radius crown.
   * An explicitly open zero-radius profile starts at the first positive-radius sample. */
  closeCrown?: boolean;
}): TetrahedralMesh {
  const {
    profile,
    thickness,
    angularDivisions,
    profileDivisions,
    thicknessDivisions = 2,
    closeCrown = profile[0]?.[0] === 0
  } = options;
  validateMeshDivisions(angularDivisions, 'angularDivisions', 3);
  validateMeshDivisions(thicknessDivisions, 'thicknessDivisions');
  if (profileDivisions !== undefined) validateMeshDivisions(profileDivisions, 'profileDivisions');

  const {lengths, tangents} = computeProfileGeometry(profile);
  const length = lengths[lengths.length - 1];
  const sampleCount = profileDivisions === undefined ? profile.length : profileDivisions + 1;
  const firstSample = !closeCrown && profile[0][0] === 0 ? 1 : 0;
  const addCentre = closeCrown && profile[0][0] > 0;
  const stationCount = sampleCount - firstSample + Number(addCentre);
  if (stationCount < 2) {
    throw new RangeError('An open shell requires at least two positive-radius profile samples.');
  }

  const layerSize = thicknessDivisions + 1;
  const meridian = new Float64Array(2 * layerSize * stationCount);
  let segment = 0;
  for (let station = 0; station < stationCount; station++) {
    const sample = station + firstSample - Number(addCentre);
    const distance =
      sample < 0
        ? 0
        : profileDivisions === undefined
          ? lengths[sample]
          : length * (sample / profileDivisions);
    while (segment < lengths.length - 2 && lengths[segment + 1] < distance) {
      segment++;
    }
    const fraction = (distance - lengths[segment]) / (lengths[segment + 1] - lengths[segment]);
    const [startRadius, startHeight] = profile[segment];
    const [endRadius, endHeight] = profile[segment + 1];
    const radius = sample < 0 ? 0 : startRadius + fraction * (endRadius - startRadius);
    const height = startHeight + fraction * (endHeight - startHeight);
    const tangentRadius =
      tangents[2 * segment] * (1 - fraction) + tangents[2 * segment + 2] * fraction;
    const tangentHeight =
      tangents[2 * segment + 1] * (1 - fraction) + tangents[2 * segment + 3] * fraction;
    const tangentLength = Math.hypot(tangentRadius, tangentHeight);
    validatePositiveParameter(tangentLength, 'profile tangent length');
    const axis = station === 0 && closeCrown;
    const normalRadius = axis ? 0 : -tangentHeight / tangentLength;
    const normalHeight = axis ? 1 : tangentRadius / tangentLength;
    const localThickness = typeof thickness === 'number' ? thickness : thickness(distance / length);
    validatePositiveParameter(localThickness, 'shell thickness');
    for (let layer = 0; layer < layerSize; layer++) {
      const offset = localThickness * (layer / thicknessDivisions - 0.5);
      const node = 2 * (station * layerSize + layer);
      meridian[node] = radius + offset * normalRadius;
      meridian[node + 1] = height + offset * normalHeight;
      if (meridian[node] <= 0 && !axis) {
        throw new RangeError('Thickened shell crosses the axis away from the closed crown.');
      }
    }
  }

  const baseCount = meridian.length / 2;
  const nodeIndices = new Uint32Array(angularDivisions * baseCount);
  const positions: number[] = [];
  for (let angle = 0; angle < angularDivisions; angle++) {
    const radians = (2 * Math.PI * angle) / angularDivisions;
    const cosine = Math.cos(radians);
    const sine = Math.sin(radians);
    for (let base = 0; base < baseCount; base++) {
      const radius = meridian[2 * base];
      if (radius === 0 && angle > 0) {
        nodeIndices[angle * baseCount + base] = nodeIndices[base];
      } else {
        nodeIndices[angle * baseCount + base] = positions.length / 3;
        positions.push(radius * cosine, radius * sine, meridian[2 * base + 1]);
      }
    }
  }

  const elements: number[] = [];
  for (let station = 0; station < stationCount - 1; station++) {
    for (let layer = 0; layer < thicknessDivisions; layer++) {
      const first = station * layerSize + layer;
      const second = first + 1;
      const third = first + layerSize;
      const fourth = third + 1;
      if (
        computeTriangleOrientation(meridian, first, third, fourth) <= 0 ||
        computeTriangleOrientation(meridian, first, fourth, second) <= 0
      ) {
        throw new RangeError(
          'Thickening folds a shell cell. Reduce thickness or smooth the profile.'
        );
      }
      for (let angle = 0; angle < angularDivisions; angle++) {
        const start = angle * baseCount;
        const end = ((angle + 1) % angularDivisions) * baseCount;
        appendTetrahedralPrism(
          positions,
          elements,
          nodeIndices[start + first],
          nodeIndices[start + second],
          nodeIndices[start + fourth],
          nodeIndices[end + first],
          nodeIndices[end + second],
          nodeIndices[end + fourth]
        );
        appendTetrahedralPrism(
          positions,
          elements,
          nodeIndices[start + first],
          nodeIndices[start + third],
          nodeIndices[start + fourth],
          nodeIndices[end + first],
          nodeIndices[end + third],
          nodeIndices[end + fourth]
        );
      }
    }
  }
  return createLinearTetrahedralMesh(Float64Array.from(positions), elements);
}

function computeProfileGeometry(profile: ReadonlyArray<readonly [number, number]>) {
  if (profile.length < 2) {
    throw new RangeError('A shell profile requires at least two points.');
  }
  const lengths = new Float64Array(profile.length);
  const tangents = new Float64Array(2 * profile.length);
  for (let index = 0; index < profile.length; index++) {
    const [radius, height] = profile[index];
    if (!Number.isFinite(radius) || radius < 0 || !Number.isFinite(height)) {
      throw new RangeError('Profile needs nonnegative finite radii and finite heights.');
    }
    if (index > 0) {
      const [previousRadius, previousHeight] = profile[index - 1];
      const radiusChange = radius - previousRadius;
      const heightChange = height - previousHeight;
      const length = Math.hypot(radiusChange, heightChange);
      validatePositiveParameter(length, 'profile segment length');
      lengths[index] = lengths[index - 1] + length;
      tangents[2 * index - 2] += radiusChange / length;
      tangents[2 * index - 1] += heightChange / length;
      tangents[2 * index] = radiusChange / length;
      tangents[2 * index + 1] = heightChange / length;
    }
  }
  for (let index = 0; index < tangents.length; index += 2) {
    const length = Math.hypot(tangents[index], tangents[index + 1]);
    validatePositiveParameter(length, 'profile tangent length');
    tangents[index] /= length;
    tangents[index + 1] /= length;
  }
  return {lengths, tangents};
}

function computeTriangleOrientation(
  meridian: Float64Array,
  first: number,
  second: number,
  third: number
): number {
  const radius = meridian[2 * first];
  const height = meridian[2 * first + 1];
  return (
    (meridian[2 * second] - radius) * (meridian[2 * third + 1] - height) -
    (meridian[2 * second + 1] - height) * (meridian[2 * third] - radius)
  );
}
