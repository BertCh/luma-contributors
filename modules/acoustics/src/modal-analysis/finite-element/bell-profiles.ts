// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialProperties} from '../materials';
import {validatePositiveParameter} from '../modal-sampling';
import {
  createAxisymmetricOrderSystem,
  validateAxisymmetricInputs
} from './axisymmetric-modal-model';
import {countAxisymmetricNodalCircles, solveAxisymmetricOrder} from './axisymmetric-order';
import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';

/**
 * Returns a minor-third-style English church bell mid-surface in metres, from axis to lip.
 * The smooth profile's thickness and sound-bow parameters were tuned so the axisymmetric
 * finite-element solve gives hum/prime/tierce/quint/nominal ≈ 0.5/1/1.2/1.5/2.
 * This is a tune-to-target inverse design, not a measured or published casting.
 * Thickness is returned in metres and uses the normalized polyline distance consumed by
 * createAxisymmetricSectionMesh.
 */
export function createChurchBellProfile(options: {lipDiameter: number}): {
  profile: Array<[number, number]>;
  thickness: (parameter: number) => number;
} {
  const {lipDiameter} = options;
  validatePositiveParameter(lipDiameter, 'lipDiameter');
  // All shape coordinates and thicknesses below are fractions of the lip diameter.
  const lipThickness = 1 / 13;
  const lipAngle = (61 * Math.PI) / 180;
  const lipRadius = 0.5 - (lipThickness * Math.sin(lipAngle)) / 2;
  const lipHeight = (lipThickness * Math.cos(lipAngle)) / 2;
  const lipSegment = 0.059;
  const waistThickness = 0.023;
  const crownThickness = 0.061;
  const coordinates: Array<[number, number]> = [
    [0, 0.77],
    [0.11, 0.768],
    [0.21, 0.75],
    [0.25, 0.718],
    [0.263, 0.66],
    [0.259, 0.56],
    [0.273, 0.43],
    [0.309, 0.3],
    [0.352, 0.194],
    [lipRadius - lipSegment * Math.cos(lipAngle), lipHeight + lipSegment * Math.sin(lipAngle)],
    [lipRadius, lipHeight]
  ];
  return {
    profile: coordinates.map(([radius, height]) => [radius * lipDiameter, height * lipDiameter]),
    thickness: parameter => {
      const position = Math.max(0, Math.min(1, parameter));
      const crownTransition = 0.06;
      // Flatten the thickness slope at the axis and blend the waist into a short sound bow.
      const crownPosition =
        position < crownTransition
          ? (position ** 2 * (2 * crownTransition - position)) / crownTransition ** 2
          : position;
      const shoulder = Math.max(0, 1 - crownPosition / 0.55);
      const bow = Math.max(0, Math.min(1, (position - 0.913) / 0.079));
      const thickness =
        waistThickness +
        (crownThickness - waistThickness) * shoulder ** 2 +
        (lipThickness - waistThickness) * bow ** 2 * (3 - 2 * bow);
      return lipDiameter * thickness;
    }
  };
}

/**
 * Returns the dimensionless uniform scale for a free bell of fixed material and shape.
 * Multiply all profile coordinates and thicknesses in metres by the returned value.
 * The target is in Hz. The prime is the lowest m = 2 mode with one meridian sign change,
 * and the nominal is the corresponding m = 4 mode. The default target partial is the prime.
 */
export function solveBellScaleForFrequency(options: {
  section: AxisymmetricSectionMesh;
  material: MaterialProperties;
  frequency: number;
  partial?: 'prime' | 'nominal';
}): number {
  const {section, material, frequency, partial = 'prime'} = options;
  validatePositiveParameter(frequency, 'frequency');
  const {lengthScale} = validateAxisymmetricInputs(section, material);
  const order = partial === 'prime' ? 2 : 4;
  const {operators, statistics} = createAxisymmetricOrderSystem(section, material, order);
  for (let requested = Math.min(4, statistics.degreeCount); requested > 0; ) {
    const modes = solveAxisymmetricOrder(operators, material, lengthScale, requested, statistics);
    for (const mode of modes) {
      if (countAxisymmetricNodalCircles(section, mode.displacements) === 1) {
        return mode.frequency / frequency;
      }
    }
    if (requested === statistics.degreeCount) {
      break;
    }
    requested = Math.min(2 * requested, statistics.degreeCount);
  }
  throw new RangeError(`The section has no identifiable ${partial} mode.`);
}
