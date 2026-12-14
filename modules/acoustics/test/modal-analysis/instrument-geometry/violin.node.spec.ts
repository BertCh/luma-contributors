// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {computeSolidModesForMesh} from '../../../src/modal-analysis/finite-element/solid-modal-model';
import {computeBoundaryTriangleArea} from '../../../src/modal-analysis/instrument-geometry/boundary-selection';
import {buildInstrumentModalSystem} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import {createViolinGeometry} from '../../../src/modal-analysis/instrument-geometry/violin-geometry';
import {computeTetrahedralMeshVolume} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';

test('preserves two separate, balanced f-hole exits at the nominal mesh area', () => {
  // Geometry regression for the two straight-slot approximations.
  const {
    fluids: [cavity]
  } = createViolinGeometry({kind: 'violin-body'});
  const area = cavity.boundaryConditions.map(opening =>
    computeBoundaryTriangleArea(cavity.mesh, opening.boundaryTriangles)
  );
  expect(area).toHaveLength(2);
  expect(area[0]).toBeCloseTo(area[1], 5);
  expect(area[0] + area[1]).toBeGreaterThan(0.0011);
  expect(area[0] + area[1]).toBeLessThan(0.0012);
});

test.each([
  1, 2
])('resolves A0 and the first three corpus modes at %i subdivisions per outline interval', subdivisions => {
  const result = buildInstrumentModalSystem({
    kind: 'violin-body',
    longitudinalSubdivisions: subdivisions,
    transverseSubdivisions: subdivisions
  });
  const [fluid] = result.fluids;
  const {dominantUncoupledModes, frequencies, structuralEnergyFractions, structuralModeCount} =
    result.system;
  const firstCavityMode = frequencies.findIndex(
    (_, mode) =>
      structuralEnergyFractions[mode] < 0.5 && dominantUncoupledModes[mode] === structuralModeCount
  );
  const frequency = frequencies[firstCavityMode];
  const volume = computeTetrahedralMeshVolume(fluid.mesh);
  // Independent lumped rigid-wall reference. A baffled circular piston has
  // low-frequency added length 8r/(3π) on each side (Rayleigh integral).
  // Sum the two slot conductances in parallel, each with its own area.
  const conductance = fluid.openings.reduce((sum, {area}) => {
    const radius = Math.sqrt(area / Math.PI);
    const effectiveLength = 0.0028 + (16 * radius) / (3 * Math.PI);
    return sum + area / effectiveLength;
  }, 0);
  const helmholtz = (343 / (2 * Math.PI)) * Math.sqrt(conductance / volume);
  const corpus = Array.from(frequencies, (value, mode) => ({
    frequency: value,
    participation: structuralEnergyFractions[mode],
    dominantMode: dominantUncoupledModes[mode]
  }))
    .filter(({participation}) => participation > 0.5)
    .slice(0, 3);
  console.log({
    frequency,
    cavityRigidWall: fluid.frequencies[0],
    helmholtz,
    volume,
    corpus,
    dryCorpus: [...result.parts[0].modal.frequencies.slice(0, 3)],
    degrees: result.degreeCounts,
    structuralEigenSeconds: result.parts[0].statistics.eigenSolveSeconds,
    acousticEigenSeconds: fluid.statistics.eigenSolveSeconds,
    totalSeconds: result.timings.totalSeconds
  });
  // The 8% rigid-cavity model agreement allows circular-equivalent slot
  // shape and nonuniform pressure, and rejects a one-sided end correction.
  expect(Math.abs(fluid.frequencies[0] / helmholtz - 1)).toBeLessThan(0.08);
  // Nia et al., Proc. R. Soc. A (2015), doi:10.1098/rspa.2014.0905,
  // place violin A0 near 280 Hz. The existing band allows wall compliance
  // and excludes both a sealed-cavity zero mode and the next air mode (A1).
  expect(frequency).toBeGreaterThan(230);
  expect(frequency).toBeLessThan(330);
  // Bissinger, JASA (2012), Parametric plate-bridge dynamic filter model:
  // CBR/B1−/B1+ around 400/470/540 Hz. A generous corpus plausibility band
  // excludes the old rigid-rim solution at 1.7–2.7 kHz.
  expect(
    corpus.map(({dominantMode}) => dominantMode).sort((first, second) => first - second)
  ).toEqual([0, 1, 2]);
  for (const mode of corpus) {
    expect(mode.frequency).toBeGreaterThan(350);
    expect(mode.frequency).toBeLessThan(650);
  }
}, 60000);

test.each([
  1, 2
])('free graduated plates give plausible tap tones at %i subdivisions per outline interval', subdivisions => {
  const result = createViolinGeometry({
    kind: 'violin-body',
    assembly: 'free-plates',
    longitudinalSubdivisions: subdivisions,
    transverseSubdivisions: subdivisions
  });
  const modes = result.solids.map(solid => computeSolidModesForMesh({...solid, modeCount: 5}));
  const measured = modes.map(({frequencies, statistics}) => ({
    mode2: frequencies[1],
    mode5: frequencies[4],
    degrees: statistics.degreeCount,
    seconds: statistics.eigenSolveSeconds
  }));
  console.log({freePlates: measured});
  // Curtin, VSA Papers 1(2) (2006), Table 1: 139–172 Hz (M2) and 324–384 Hz
  // (M5) for old Italian tops with bass bars. Hutchins, Sci. Am. 245(4)
  // (1981), describes matching the back M2 and M5, with M5 near 370 Hz.
  // These plausibility bands allow a generic arch and wood stock while
  // excluding the octave-higher modes of the old rigid-rim approximation.
  const [top, back] = measured;
  expect(top.mode2).toBeGreaterThan(135);
  expect(top.mode2).toBeLessThan(190);
  expect(top.mode5).toBeGreaterThan(305);
  expect(top.mode5).toBeLessThan(395);
  expect(back.mode2).toBeGreaterThan(130);
  expect(back.mode2).toBeLessThan(215);
  expect(back.mode5).toBeGreaterThan(310);
  expect(back.mode5).toBeLessThan(410);
}, 25000);
