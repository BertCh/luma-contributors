// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {buildInstrumentModalSystem} from '../../../src/modal-analysis/instrument-geometry/build-instrument-modal-system';
import {MATERIALS} from '../../../src/modal-analysis/materials';

test('resolves both polarizations of the first two free-free brass tube bending modes', () => {
  const radius = 0.02;
  const innerRadius = 0.017;
  const length = 1;
  const result = buildInstrumentModalSystem(
    {kind: 'tubular-bell', radius, innerRadius, length},
    {structuralModeCount: 4}
  );
  const material = MATERIALS.brass;
  const theory = [4.730040745, 7.853204624].map(
    root =>
      (root ** 2 / (2 * Math.PI * length ** 2)) *
      Math.sqrt(
        ((material.youngsModulus / material.density) * (radius ** 2 + innerRadius ** 2)) / 4
      )
  );
  const frequencies = result.system.frequencies;
  console.log({frequencies: [...frequencies], theory, ...result.degreeCounts, ...result.timings});
  expect(frequencies).toHaveLength(4);
  frequencies.forEach((frequency, index) =>
    expect(Math.abs(frequency / theory[Math.floor(index / 2)] - 1)).toBeLessThan(0.03)
  );
  expect(result.timings.totalSeconds).toBeLessThan(8);
}, 25000);
