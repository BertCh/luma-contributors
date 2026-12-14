// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WAVE_COURANT_LIMIT_2D} from '@luma-contributors/acoustics/wave-simulation';
import {expect, test} from 'vitest';

test('defines the square-grid Courant limit', () => {
  expect(WAVE_COURANT_LIMIT_2D).toBeCloseTo(0.7071, 4);
});
