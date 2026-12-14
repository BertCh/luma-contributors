// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-sampling';

/** A quadratic meridian mesh in metres. Each element has nine nodes, with profile direction fastest. */
export interface AxisymmetricSectionMesh {
  /** Packed (radius, z) node pairs, in metres. */
  readonly nodePositions: Float64Array;
  /** Nine node indices per element, at reference coordinates 0, 1/2, 1 on each axis. */
  readonly elements: Uint32Array;
  /** Oriented start, midpoint and end node indices for each physical boundary edge. */
  readonly boundaryEdges: Uint32Array;
  /** Mid-surface samples in profile order, packed as (element index, local profile coordinate, local thickness coordinate). */
  readonly meridianSamples: Float64Array;
}

/** Mid-surface geometry in metres, from the crown (or axis) to the lip. */
export interface AxisymmetricSectionOptions {
  /** (Radius, z) positions interpolated by a cubic Hermite curve. */
  profile: ReadonlyArray<readonly [number, number]>;
  /** Full thickness in metres, either constant or a function of normalized profile distance. */
  thickness: number | ((profileParameter: number) => number);
  profileDivisions: number;
  /** Count across the thickness. Defaults to 2. */
  thicknessDivisions?: number;
}

/** Rectangular section dimensions in metres. An inner radius of zero produces a solid disc or cylinder. */
export interface AxisymmetricRectangleSectionOptions {
  innerRadius: number;
  outerRadius: number;
  thickness: number;
  /** Axial centre in metres. Defaults to zero. */
  centerHeight?: number;
  radialDivisions: number;
  /** Count across the thickness. Defaults to 2. */
  thicknessDivisions?: number;
}

/**
 * Creates a Q9 mesh by offsetting the mid-surface along its in-plane normal.
 * Profile parameter 0 is the crown and 1 is the lip, measured along the input polyline.
 * An endpoint on the axis gets a radial tangent so every through-thickness node remains on the axis.
 */
export function createAxisymmetricSectionMesh(
  options: AxisymmetricSectionOptions
): AxisymmetricSectionMesh {
  const {profile, thickness, profileDivisions, thicknessDivisions = 2} = options;
  validatePositiveInteger(profileDivisions, 'profileDivisions');
  validatePositiveInteger(thicknessDivisions, 'thicknessDivisions');
  if (profile.length < 2) {
    throw new RangeError('profile must contain at least two points.');
  }

  const distances = new Float64Array(profile.length);
  const tangents = new Float64Array(2 * profile.length);
  for (let pointIndex = 0; pointIndex < profile.length; pointIndex++) {
    const [radius, height] = profile[pointIndex];
    if (!Number.isFinite(radius) || radius < 0 || !Number.isFinite(height)) {
      throw new RangeError('profile must have finite coordinates and non-negative radii.');
    }
    if (pointIndex > 0) {
      const [previousRadius, previousHeight] = profile[pointIndex - 1];
      const distance = Math.hypot(radius - previousRadius, height - previousHeight);
      validatePositiveParameter(distance, 'profile segment length');
      distances[pointIndex] = distances[pointIndex - 1] + distance;
    }
  }
  const lastPoint = profile.length - 1;
  for (let pointIndex = 0; pointIndex <= lastPoint; pointIndex++) {
    const startIndex = Math.max(0, pointIndex - 1);
    const endIndex = Math.min(lastPoint, pointIndex + 1);
    const distance = distances[endIndex] - distances[startIndex];
    const deltaRadius = profile[endIndex][0] - profile[startIndex][0];
    const deltaHeight = profile[endIndex][1] - profile[startIndex][1];
    const axisEndpoint =
      profile[pointIndex][0] === 0 && (pointIndex === 0 || pointIndex === lastPoint);
    tangents[2 * pointIndex] = axisEndpoint ? (pointIndex === 0 ? 1 : -1) : deltaRadius / distance;
    tangents[2 * pointIndex + 1] = axisEndpoint ? 0 : deltaHeight / distance;
  }

  const profileNodeCount = 2 * profileDivisions + 1;
  const thicknessNodeCount = 2 * thicknessDivisions + 1;
  const nodePositions = new Float64Array(2 * profileNodeCount * thicknessNodeCount);
  const totalDistance = distances[lastPoint];
  let segmentIndex = 0;
  for (let profileIndex = 0; profileIndex < profileNodeCount; profileIndex++) {
    const profileParameter = profileIndex / (profileNodeCount - 1);
    const distance = profileParameter * totalDistance;
    while (segmentIndex < lastPoint - 1 && distance > distances[segmentIndex + 1]) {
      segmentIndex++;
    }
    const segmentLength = distances[segmentIndex + 1] - distances[segmentIndex];
    const coordinate = (distance - distances[segmentIndex]) / segmentLength;
    const tangentWeight = coordinate * (1 - coordinate);
    const endWeight = coordinate ** 2 * (3 - 2 * coordinate);
    const endDerivative = 6 * tangentWeight;
    const startTangentDerivative = 1 - 4 * coordinate + 3 * coordinate ** 2;
    const endTangentDerivative = coordinate * (3 * coordinate - 2);
    const [startRadius, startHeight] = profile[segmentIndex];
    const [endRadius, endHeight] = profile[segmentIndex + 1];
    const radialTangentStart = segmentLength * tangents[2 * segmentIndex];
    const axialTangentStart = segmentLength * tangents[2 * segmentIndex + 1];
    const radialTangentEnd = segmentLength * tangents[2 * segmentIndex + 2];
    const axialTangentEnd = segmentLength * tangents[2 * segmentIndex + 3];
    const radius =
      startRadius +
      endWeight * (endRadius - startRadius) +
      tangentWeight * ((1 - coordinate) * radialTangentStart - coordinate * radialTangentEnd);
    const height =
      startHeight +
      endWeight * (endHeight - startHeight) +
      tangentWeight * ((1 - coordinate) * axialTangentStart - coordinate * axialTangentEnd);
    const radialTangent =
      endDerivative * (endRadius - startRadius) +
      startTangentDerivative * radialTangentStart +
      endTangentDerivative * radialTangentEnd;
    const axialTangent =
      endDerivative * (endHeight - startHeight) +
      startTangentDerivative * axialTangentStart +
      endTangentDerivative * axialTangentEnd;
    const tangentLength = Math.hypot(radialTangent, axialTangent);
    validatePositiveParameter(tangentLength, 'profile tangent length');
    const localThickness = typeof thickness === 'number' ? thickness : thickness(profileParameter);
    validatePositiveParameter(localThickness, 'thickness');
    for (let thicknessIndex = 0; thicknessIndex < thicknessNodeCount; thicknessIndex++) {
      const offset = (thicknessIndex / (thicknessNodeCount - 1) - 0.5) * localThickness;
      const nodeOffset = 2 * (profileIndex * thicknessNodeCount + thicknessIndex);
      const nodeRadius = radius - (offset * axialTangent) / tangentLength;
      if (nodeRadius < 0) {
        throw new RangeError('The thickened profile extends past the axis of revolution.');
      }
      nodePositions[nodeOffset] = nodeRadius;
      nodePositions[nodeOffset + 1] = height + (offset * radialTangent) / tangentLength;
    }
  }

  const elements = new Uint32Array(9 * profileDivisions * thicknessDivisions);
  const boundaryEdges: number[] = [];
  function appendBoundaryEdge(start: number, middle: number, end: number): void {
    if (nodePositions[2 * start] || nodePositions[2 * middle] || nodePositions[2 * end]) {
      boundaryEdges.push(start, middle, end);
    }
  }
  for (let profileIndex = 0; profileIndex < profileDivisions; profileIndex++) {
    const start = 2 * profileIndex * thicknessNodeCount;
    const middle = start + thicknessNodeCount;
    const end = middle + thicknessNodeCount;
    for (let thicknessIndex = 0; thicknessIndex < thicknessDivisions; thicknessIndex++) {
      const elementOffset = 9 * (profileIndex * thicknessDivisions + thicknessIndex);
      for (let localThicknessIndex = 0; localThicknessIndex < 3; localThicknessIndex++) {
        const offset = 2 * thicknessIndex + localThicknessIndex;
        const rowOffset = elementOffset + 3 * localThicknessIndex;
        elements[rowOffset] = start + offset;
        elements[rowOffset + 1] = middle + offset;
        elements[rowOffset + 2] = end + offset;
      }
    }
    appendBoundaryEdge(start, middle, end);
    appendBoundaryEdge(
      end + thicknessNodeCount - 1,
      middle + thicknessNodeCount - 1,
      start + thicknessNodeCount - 1
    );
  }
  const endStart = (profileNodeCount - 1) * thicknessNodeCount;
  for (let thicknessIndex = 0; thicknessIndex < thicknessDivisions; thicknessIndex++) {
    const start = 2 * thicknessIndex;
    appendBoundaryEdge(start + 2, start + 1, start);
    appendBoundaryEdge(endStart + start, endStart + start + 1, endStart + start + 2);
  }

  // Sample each quadratic element at quarter intervals to resolve mid-surface sign changes.
  const meridianSamples = new Float64Array(3 * (4 * profileDivisions + 1));
  const middleThicknessIndex = Math.floor(thicknessDivisions / 2);
  for (let sampleIndex = 0; sampleIndex <= 4 * profileDivisions; sampleIndex++) {
    const profileIndex = Math.min(profileDivisions - 1, Math.floor(sampleIndex / 4));
    meridianSamples[3 * sampleIndex] = profileIndex * thicknessDivisions + middleThicknessIndex;
    meridianSamples[3 * sampleIndex + 1] = sampleIndex / 4 - profileIndex;
    meridianSamples[3 * sampleIndex + 2] = thicknessDivisions / 2 - middleThicknessIndex;
  }
  return {nodePositions, elements, boundaryEdges: Uint32Array.from(boundaryEdges), meridianSamples};
}

/** Creates a Q9 mesh of a rectangular meridian section, with radial end faces and flat axial faces. */
export function createAxisymmetricRectangleSectionMesh(
  options: AxisymmetricRectangleSectionOptions
): AxisymmetricSectionMesh {
  const {
    innerRadius,
    outerRadius,
    centerHeight = 0,
    thickness,
    radialDivisions,
    thicknessDivisions
  } = options;
  validatePositiveParameter(outerRadius - innerRadius, 'outerRadius minus innerRadius');
  return createAxisymmetricSectionMesh({
    profile: [
      [innerRadius, centerHeight],
      [outerRadius, centerHeight]
    ],
    thickness,
    profileDivisions: radialDivisions,
    thicknessDivisions
  });
}

/** Checks a dimensionless positive count. @internal */
export function validatePositiveInteger(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new RangeError(`${name} must be a positive integer.`);
  }
}
