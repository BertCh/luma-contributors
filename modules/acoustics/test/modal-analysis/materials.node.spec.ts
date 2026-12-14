// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MATERIALS} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test} from 'vitest';

test('provides immutable material presets with positive physical parameters', () => {
  expect(MATERIALS.steel.density).toBe(7850);
  expect(Object.isFrozen(MATERIALS)).toBe(true);
  for (const material of Object.values(MATERIALS)) {
    expect(Object.isFrozen(material)).toBe(true);
    expect(material.density).toBeGreaterThan(0);
    expect(material.youngsModulus).toBeGreaterThan(0);
    expect(material.poissonRatio).toBeGreaterThan(0);
    expect(material.lossFactor).toBeGreaterThan(0);
  }
});
