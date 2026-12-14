// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {buildInstrumentModalSystem} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import {computeTetrahedralMeshVolume} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';

test('solves a tapered soundbox against its parallel-aperture Helmholtz estimate', () => {
  const result = buildInstrumentModalSystem({kind: 'harp-soundbox'});
  const [fluid] = result.fluids;
  const volume = computeTetrahedralMeshVolume(fluid.mesh);
  const area = fluid.openings.reduce((sum, opening) => sum + opening.area, 0);
  const conductance = fluid.openings.reduce(
    (sum, opening) => sum + opening.area / (0.006 + 2 * opening.endCorrection),
    0
  );
  const helmholtz = (fluid.fluid.soundSpeed / (2 * Math.PI)) * Math.sqrt(conductance / volume);
  const frequency = fluid.frequencies[0];
  const coupled = result.system.frequencies[0];
  console.log({
    frequency,
    coupled,
    helmholtz,
    volume,
    area,
    soundboard: [...result.parts[0].modal.frequencies.slice(0, 4)],
    ...result.degreeCounts,
    ...result.timings
  });
  expect(fluid.openings).toHaveLength(4);
  expect(volume).toBeGreaterThan(0.025);
  expect(volume).toBeLessThan(0.033);
  // The box length is not negligible relative to the wavelength and openings
  // interact inside the taper, so lumped, independent aperture inertances are approximate.
  expect(Math.abs(frequency / helmholtz - 1)).toBeLessThan(0.25);
  expect(coupled).toBeLessThan(frequency);
  expect(result.system.structuralEnergyFractions[0]).toBeLessThan(0.5);
  expect(result.timings.totalSeconds).toBeLessThan(8);
}, 25000);
