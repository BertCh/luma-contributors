// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  computeSolidModesForMesh,
  createBoxTetrahedralMesh,
  MATERIALS
} from '../../src/modal-analysis/index';
import {
  computeMarimbaBarWidth,
  createMarimbaBar
} from '../../src/physical-synthesis/percussion-instruments';

interface BarGeometry {
  length: number;
  width: number;
  thickness: number;
  undercut?: {length: number; depth: number};
}

// With 55 mm stock, the measured T10 pitch errors were −1.87, −4.33 and −12.28
// cents. The third ratio was 0.36%, 1.04% and 3.82% low. Shorter bars and deeper cuts make
// cross-section warping more consequential, and a single shear coefficient
// approximates the three-dimensional shear field. Allow about 1.5× each
// measured gap and require improvement in pitch and both ratios at every key.
test.each([
  {note: 48, maximumErrors: [2.8, 0.0021, 0.0054]},
  {note: 60, maximumErrors: [6.5, 0.003, 0.016]},
  {note: 72, maximumErrors: [18.5, 0.0032, 0.058]}
])('marimba MIDI $note improves on Euler–Bernoulli against T10', ({note, maximumErrors}) => {
  const target = 440 * 2 ** ((note - 69) / 12);
  const timoshenkoBar = createMarimbaBar(note);
  const eulerBernoulliBar = createMarimbaBar(note, 'wood-rosewood', {
    beamTheory: 'euler-bernoulli'
  });
  expect(timoshenkoBar.barGeometry).toMatchObject({
    width: computeMarimbaBarWidth(note),
    thickness: 0.02
  });
  expect(timoshenkoBar.barGeometry.undercut?.profile).toBe('polynomial');
  expect(eulerBernoulliBar.barGeometry.undercut?.profile).toBe('polynomial');

  const geometry = timoshenkoBar.barGeometry;
  const coarse = solveSolidBending(geometry, [48, 3, 3]);
  const medium = solveSolidBending(geometry, [72, 3, 3]);
  const fine = solveSolidBending(geometry, [96, 3, 3]);
  const candidateFrequencies = extrapolateAxially(medium, fine, 96 / 72);
  const baselineFrequencies = extrapolateAxially(
    solveSolidBending(eulerBernoulliBar.barGeometry, [72, 3, 3]),
    solveSolidBending(eulerBernoulliBar.barGeometry, [96, 3, 3]),
    96 / 72
  );
  const timoshenko = measureTuning(candidateFrequencies, target);
  const eulerBernoulli = measureTuning(baselineFrequencies, target);
  console.log({note, timoshenko, eulerBernoulli});

  const coarserExtrapolation = extrapolateAxially(coarse, medium, 72 / 48);
  expect(maximumFrequencyChangeInCents(candidateFrequencies, coarserExtrapolation)).toBeLessThan(
    0.25
  );
  if (note === 72) {
    // At the shortest key, increasing the transverse resolution from 3 to 4
    // divisions shifts individual partials by up to 1.70 cents.
    const transverse = solveSolidBending(geometry, [72, 4, 4]);
    expect(maximumFrequencyChangeInCents(transverse, medium)).toBeLessThan(2);
  }

  for (const [index, error] of timoshenko.errors.entries()) {
    expect(error).toBeLessThan(maximumErrors[index]);
    expect(error).toBeLessThan(eulerBernoulli.errors[index]);
  }
}, 60000);

function extrapolateAxially(coarse: number[], fine: number[], refinement: number): number[] {
  // Straight-sided T10 cells approximate the cut with piecewise planar faces.
  // Use second-order Richardson extrapolation for the axial geometry error.
  return fine.map(
    (frequency, mode) => frequency + (frequency - coarse[mode]) / (refinement ** 2 - 1)
  );
}

function maximumFrequencyChangeInCents(frequencies: number[], reference: number[]): number {
  return Math.max(
    ...frequencies.map((frequency, mode) => Math.abs(1200 * Math.log2(frequency / reference[mode])))
  );
}

function measureTuning([first, second, third]: number[], target: number) {
  const cents = 1200 * Math.log2(first / target);
  const secondRatio = second / first;
  const thirdRatio = third / first;
  return {
    cents,
    secondRatio,
    thirdRatio,
    errors: [Math.abs(cents), Math.abs(secondRatio / 4 - 1), Math.abs(thirdRatio / 10 - 1)]
  };
}

function solveSolidBending(geometry: BarGeometry, divisions: [number, number, number]): number[] {
  const {length, width, thickness, undercut} = geometry;
  const mesh = createBoxTetrahedralMesh({size: [length, width, thickness], divisions});
  if (undercut) {
    for (let offset = 0; offset < mesh.nodePositions.length; offset += 3) {
      // Align both cut shoulders with tetrahedral faces, including on the coarse mesh.
      const signedPosition = (2 * mesh.nodePositions[offset]) / length - 1;
      const stationFraction = Math.abs(signedPosition);
      const cutFraction = undercut.length / length;
      const axialFractionFromCenter =
        stationFraction <= 0.5
          ? 2 * stationFraction * cutFraction
          : cutFraction + (2 * stationFraction - 1) * (1 - cutFraction);
      mesh.nodePositions[offset] =
        (length / 2) * (1 + Math.sign(signedPosition) * axialFractionFromCenter);
      const axialFraction = axialFractionFromCenter / cutFraction;
      const cut = undercut.depth * Math.max(0, 1 - axialFraction ** 4);
      mesh.nodePositions[offset + 2] += cut * (1 - mesh.nodePositions[offset + 2] / thickness);
    }
  }
  const result = computeSolidModesForMesh({
    mesh,
    material: MATERIALS['wood-rosewood'],
    modeCount: 14,
    eigenOptions: {tolerance: 1e-6}
  });
  const workingMesh = result.mesh;
  const bending: number[] = [];
  for (let mode = 0; mode < result.frequencies.length && bending.length < 3; mode++) {
    const lengthDivisions = divisions[0];
    const stationCount = 2 * lengthDivisions + 1;
    const verticalByStation = new Float64Array(stationCount);
    const nodesByStation = new Uint32Array(stationCount);
    let verticalEnergy = 0;
    let totalEnergy = 0;
    let torsion = 0;
    let torsionBound = 0;
    for (let node = 0; node < workingMesh.nodeCount; node++) {
      const offset = 3 * node;
      const signedPosition = (2 * workingMesh.nodePositions[offset]) / length - 1;
      const cutFraction = (undercut?.length ?? length * 0.5) / length;
      const axialFractionFromCenter = Math.abs(signedPosition);
      const stationFraction =
        axialFractionFromCenter <= cutFraction
          ? (0.5 * axialFractionFromCenter) / cutFraction
          : 0.5 + (0.5 * (axialFractionFromCenter - cutFraction)) / (1 - cutFraction);
      const axialStation = Math.round(
        (1 + Math.sign(signedPosition) * stationFraction) * lengthDivisions
      );
      const transverse = workingMesh.nodePositions[offset + 1] - width / 2;
      const [axial, lateral, vertical] = result.eigenvectors.subarray(
        3 * mode * workingMesh.nodeCount + offset,
        3 * mode * workingMesh.nodeCount + offset + 3
      );
      verticalByStation[axialStation] += vertical;
      nodesByStation[axialStation]++;
      verticalEnergy += vertical ** 2;
      totalEnergy += axial ** 2 + lateral ** 2 + vertical ** 2;
      torsion += transverse * vertical;
      torsionBound += Math.abs(transverse * vertical);
    }
    if (verticalEnergy < 0.6 * totalEnergy || Math.abs(torsion) > 0.3 * torsionBound) continue;
    const profile = verticalByStation.map((value, station) => value / nodesByStation[station]);
    const coherentEnergy = profile.reduce(
      (sum, value, station) => sum + value ** 2 * nodesByStation[station],
      0
    );
    if (coherentEnergy < 0.6 * verticalEnergy) continue;
    const threshold = 0.02 * Math.max(...profile.map(Math.abs));
    let signChanges = 0;
    let previousSign = 0;
    for (const value of profile) {
      if (Math.abs(value) < threshold) continue;
      const sign = Math.sign(value);
      if (previousSign && sign !== previousSign) signChanges++;
      previousSign = sign;
    }
    if (signChanges === bending.length + 2) bending.push(result.frequencies[mode]);
  }
  expect(bending).toHaveLength(3);
  return bending;
}
