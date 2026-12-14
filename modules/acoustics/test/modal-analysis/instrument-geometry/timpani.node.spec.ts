// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {buildInstrumentModalSystem} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import {computeBoundaryTriangleArea} from '../../../src/modal-analysis/instrument-geometry/boundary-selection';
import {createTimpaniGeometry} from '../../../src/modal-analysis/instrument-geometry/timpani-geometry';
import {computeTetrahedralMeshVolume} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';
import {computeBesselJZeros} from '../../../src/modal-analysis/special-functions';
import {createCoupledModalSystem} from '../../../src/modal-analysis/structural-acoustic/coupled-modal-system';

test('meshes the optional vent as a single polygon where the bowl meets the floor', () => {
  const ventRadius = 0.004;
  const angularDivisions = 21;
  const {
    fluids: [kettle]
  } = createTimpaniGeometry({kind: 'timpani', ventRadius, airAngularDivisions: angularDivisions});
  const [vent] = kettle.boundaryConditions;
  const area = computeBoundaryTriangleArea(kettle.mesh, vent.boundaryTriangles);
  const polygonArea =
    (angularDivisions * ventRadius ** 2 * Math.sin((2 * Math.PI) / angularDivisions)) / 2;
  expect(vent.kind).toBe('open-end');
  expect(vent.boundaryTriangles.length).toBe(angularDivisions);
  expect(area / polygonArea).toBeCloseTo(1, 12);
});

test('air-loads the diametral families and stiffens the first circular mode', () => {
  const result = buildInstrumentModalSystem({kind: 'timpani'});
  const capIndex = 1;
  const capOnly = createCoupledModalSystem({
    parts: result.parts,
    fluids: [result.fluids[capIndex]],
    interfaces: result.interfaces
      .filter(entry => entry.fluidIndex === capIndex)
      .map(entry => ({...entry, fluidIndex: 0})),
    enclosedFluidIndices: []
  });
  // Bessel roots in ascending order start (0,1), (1,1) twice, (2,1) twice,
  // (0,2), (3,1) twice, (1,2) twice, (4,1) twice.
  function computeFamily(system: typeof result.system, structuralModes: number[]): number {
    const frequencies = structuralModes.map(structuralMode => {
      let best = -1;
      let largest = 0;
      for (let mode = 0; mode < system.modeCount; mode++) {
        const offset = 2 * mode * system.stateSize + structuralMode;
        const overlap = Math.hypot(
          system.modeStateVectors[offset],
          system.modeStateVectors[offset + system.stateSize]
        );
        if (overlap > largest) {
          best = mode;
          largest = overlap;
        }
      }
      return system.frequencies[best];
    });
    return frequencies.reduce((sum, frequency) => sum + frequency, 0) / frequencies.length;
  }

  const families = [[1, 2], [3, 4], [6, 7], [10, 11], [0]];
  const frequencies = families.map(family => computeFamily(result.system, family));
  const capFrequencies = families.map(family => computeFamily(capOnly, family));
  const ratios = frequencies.map(frequency => frequency / frequencies[0]);
  const firstRoot = computeBesselJZeros(1, 1)[0];
  const ideal = [1, 2, 3, 4, 0].map(order => computeBesselJZeros(order, 1)[0] / firstRoot);
  // The brief's 1:1.594:2.136:2.653 normalizes orders 0–3 by the (0,1) root.
  // For these measured families the denominator is the (1,1) root instead.
  const idealOrdersZeroToThree = [0, 1, 2, 3].map(
    order => computeBesselJZeros(order, 1)[0] / computeBesselJZeros(0, 1)[0]
  );
  const measured = [1, 1.5, 1.98, 2.44];
  const cavityVolume = computeTetrahedralMeshVolume(result.fluids[0].mesh);
  console.log({
    frequencies,
    capFrequencies,
    ratios,
    ideal,
    idealOrdersZeroToThree,
    measured,
    cavityVolume,
    ...result.degreeCounts,
    ...result.timings
  });
  expect(cavityVolume).toBeCloseTo(0.14, 2);
  expect(frequencies[0]).toBeLessThan(result.parts[0].modal.frequencies[1]);
  expect(frequencies[4]).toBeGreaterThan(capFrequencies[4]);
  for (let family = 1; family < measured.length; family++) {
    expect(Math.abs(ratios[family] - measured[family])).toBeLessThan(
      Math.abs(ideal[family] - measured[family])
    );
  }
  expect(result.timings.totalSeconds).toBeLessThan(10);
}, 25000);
