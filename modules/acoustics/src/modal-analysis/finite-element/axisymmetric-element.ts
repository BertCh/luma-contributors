// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';

/** Reusable Q9 shape values, reference derivatives and meridian Jacobian in metres. @internal */
export interface AxisymmetricElementSample {
  shape: Float64Array;
  profileDerivative: Float64Array;
  thicknessDerivative: Float64Array;
  basis: Float64Array;
  radius: number;
  height: number;
  radiusProfile: number;
  radiusThickness: number;
  heightProfile: number;
  heightThickness: number;
}

/** Allocates scratch for Q9 shape functions and meridian coordinates in metres. @internal */
export function createAxisymmetricElementSample(): AxisymmetricElementSample {
  return {
    shape: new Float64Array(9),
    profileDerivative: new Float64Array(9),
    thicknessDerivative: new Float64Array(9),
    basis: new Float64Array(12),
    radius: 0,
    height: 0,
    radiusProfile: 0,
    radiusThickness: 0,
    heightProfile: 0,
    heightThickness: 0
  };
}

/** Evaluates the three quadratic Lagrange functions and derivatives on [0, 1]. @internal */
export function evaluateQuadraticBasis(coordinate: number, basis: Float64Array, offset = 0): void {
  const middle = 4 * coordinate * (1 - coordinate);
  const end = coordinate * (2 * coordinate - 1);
  basis[offset] = 1 - middle - end;
  basis[offset + 1] = middle;
  basis[offset + 2] = end;
  basis[offset + 3] = 4 * coordinate - 3;
  basis[offset + 4] = 4 - 8 * coordinate;
  basis[offset + 5] = 4 * coordinate - 1;
}

/** Evaluates Q9 geometry in metres and returns the signed Jacobian determinant in m². @internal */
export function evaluateAxisymmetricElement(
  section: AxisymmetricSectionMesh,
  elementOffset: number,
  profileCoordinate: number,
  thicknessCoordinate: number,
  sample: AxisymmetricElementSample
): number {
  const {nodePositions, elements} = section;
  const {shape, profileDerivative, thicknessDerivative, basis} = sample;
  evaluateQuadraticBasis(profileCoordinate, basis);
  evaluateQuadraticBasis(thicknessCoordinate, basis, 6);
  const origin = 2 * elements[elementOffset];
  const originRadius = nodePositions[origin];
  const originHeight = nodePositions[origin + 1];
  let radius = originRadius;
  let height = originHeight;
  let radiusProfile = 0;
  let radiusThickness = 0;
  let heightProfile = 0;
  let heightThickness = 0;
  for (let thicknessIndex = 0; thicknessIndex < 3; thicknessIndex++) {
    for (let profileIndex = 0; profileIndex < 3; profileIndex++) {
      const localNode = 3 * thicknessIndex + profileIndex;
      const nodeOffset = 2 * elements[elementOffset + localNode];
      const radialOffset = nodePositions[nodeOffset] - originRadius;
      const axialOffset = nodePositions[nodeOffset + 1] - originHeight;
      const value = basis[profileIndex] * basis[6 + thicknessIndex];
      const derivativeProfile = basis[3 + profileIndex] * basis[6 + thicknessIndex];
      const derivativeThickness = basis[profileIndex] * basis[9 + thicknessIndex];
      shape[localNode] = value;
      profileDerivative[localNode] = derivativeProfile;
      thicknessDerivative[localNode] = derivativeThickness;
      radius += value * radialOffset;
      height += value * axialOffset;
      radiusProfile += derivativeProfile * radialOffset;
      radiusThickness += derivativeThickness * radialOffset;
      heightProfile += derivativeProfile * axialOffset;
      heightThickness += derivativeThickness * axialOffset;
    }
  }
  sample.radius = radius;
  sample.height = height;
  sample.radiusProfile = radiusProfile;
  sample.radiusThickness = radiusThickness;
  sample.heightProfile = heightProfile;
  sample.heightThickness = heightThickness;
  return radiusProfile * heightThickness - radiusThickness * heightProfile;
}
