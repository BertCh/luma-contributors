// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeSolidModesForMesh,
  createAxisymmetricModalModel,
  createAxisymmetricSectionMesh,
  createChurchBellProfile,
  createRevolvedShellTetrahedralMesh,
  MATERIALS
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test} from 'vitest';

const MATERIAL = MATERIALS['bronze-bell'];
const PARTIALS = [
  {name: 'hum', order: 2, branch: 0, circles: 0},
  {name: 'prime', order: 2, branch: 1, circles: 1},
  {name: 'tierce', order: 3, branch: 0, circles: 1},
  {name: 'quint', order: 3, branch: 1, circles: 1},
  {name: 'nominal', order: 4, branch: 0, circles: 1}
] as const;

function solveTetrahedralPartials(
  profile: ReturnType<typeof createChurchBellProfile>,
  divisions: number
): number[] {
  const thicknessDivisions = 1;
  const {nodePositions: meridian} = createAxisymmetricSectionMesh({
    ...profile,
    profileDivisions: divisions,
    thicknessDivisions
  });
  const meridianRowWidth = 2 * thicknessDivisions + 1;
  // Use a unit disc as a meridian/azimuth grid, then map its corners onto the
  // same Hermite meridian used by the axisymmetric model. The instrument
  // mesher's polyline gives a different geometry even in the fine-mesh limit.
  const mesh = createRevolvedShellTetrahedralMesh({
    profile: [
      [0, 0],
      [1, 0]
    ],
    thickness: 1,
    angularDivisions: divisions,
    profileDivisions: divisions,
    thicknessDivisions
  });
  const lip: {offset: number; angle: number}[] = [];
  for (let offset = 0; offset < mesh.nodePositions.length; offset += 3) {
    const [x, y, z] = mesh.nodePositions.subarray(offset, offset + 3);
    const station = Math.round(Math.hypot(x, y) * divisions);
    const layer = Math.round((z + 0.5) * thicknessDivisions);
    const angle = Math.atan2(y, x);
    // Q9 has one additional node between corners in each meridian direction.
    const meridianOffset = 2 * (2 * station * meridianRowWidth + 2 * layer);
    const radius = meridian[meridianOffset];
    mesh.nodePositions.set(
      [radius * Math.cos(angle), radius * Math.sin(angle), meridian[meridianOffset + 1]],
      offset
    );
    if (station === divisions && layer === thicknessDivisions) {
      lip.push({offset, angle});
    }
  }
  expect(lip).toHaveLength(divisions);

  const {frequencies, eigenvectors, statistics} = computeSolidModesForMesh({
    mesh,
    material: MATERIAL,
    elementOrder: 'quadratic',
    modeCount: 12
  });
  const orders = frequencies.map((_, modeIndex) => {
    const modeOffset = statistics.degreeCount * modeIndex;
    const amplitudes = Array.from({length: divisions / 2 + 1}, (_, order) => {
      let cosine = 0;
      let sine = 0;
      for (const {offset, angle} of lip) {
        const radial =
          eigenvectors[modeOffset + offset] * Math.cos(angle) +
          eigenvectors[modeOffset + offset + 1] * Math.sin(angle);
        cosine += radial * Math.cos(order * angle);
        sine += radial * Math.sin(order * angle);
      }
      return Math.hypot(cosine, sine);
    });
    return amplitudes.indexOf(Math.max(...amplitudes));
  });

  // Match the azimuthal order and use the branch's ordinal within that order.
  // Frequency proximity to the reference plays no role in the pairing.
  return PARTIALS.map(({name, order, branch}) => {
    const partners = frequencies.filter((_, index) => orders[index] === order);
    const first = partners[2 * branch];
    const second = partners[2 * branch + 1];
    expect(first, name).toBeGreaterThan(0);
    expect(second, name).toBeGreaterThan(0);
    return (first + second) / 2;
  });
}

test('matches axisymmetric bell frequencies against extrapolated 3D T10 elasticity', () => {
  const profile = createChurchBellProfile({lipDiameter: 0.5});
  const reference = createAxisymmetricModalModel({
    section: createAxisymmetricSectionMesh({
      ...profile,
      profileDivisions: 80,
      thicknessDivisions: 3
    }),
    material: MATERIAL,
    modeCount: 12,
    maximumCircumferentialOrder: 4,
    includeDegenerateModes: false
  });
  const coarseDivisions = 20;
  const fineDivisions = 32;
  const coarseFrequencies = solveTetrahedralPartials(profile, coarseDivisions);
  const fineFrequencies = solveTetrahedralPartials(profile, fineDivisions);
  const comparisons = PARTIALS.map(({name, order, branch, circles}, index) => {
    const mode = reference.modes.filter(candidate => candidate.circumferentialOrder === order)[
      branch
    ];
    expect(mode?.nodalCircleCount, name).toBe(circles);
    const coarse = coarseFrequencies[index];
    const fine = fineFrequencies[index];
    // Straight-sided facets give a leading O(h²) geometry error. Refine the
    // angular and meridional spacings by the same ratio at fixed thickness count.
    const extrapolated = fine + (fine - coarse) / ((fineDivisions / coarseDivisions) ** 2 - 1);
    return {
      name,
      axisymmetric: mode.frequency,
      coarse,
      fine,
      extrapolated,
      deviationPercent: 100 * (extrapolated / mode.frequency - 1)
    };
  });
  console.table(comparisons);
  for (const {name, axisymmetric, extrapolated} of comparisons) {
    // The independent T10 solve agrees within about 0.64%. Allow about 3×
    // that discrepancy while still rejecting the raw fine-mesh quint (~2.32%).
    expect(Math.abs(extrapolated / axisymmetric - 1), name).toBeLessThan(0.02);
  }
}, 90000);
