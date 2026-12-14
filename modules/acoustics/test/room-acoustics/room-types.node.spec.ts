// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  OCTAVE_BAND_CENTER_FREQUENCIES,
  SPEED_OF_SOUND
} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';

test('defines six octave bands and a default sound speed', () => {
  expect(OCTAVE_BAND_CENTER_FREQUENCIES).toEqual([125, 250, 500, 1000, 2000, 4000]);
  expect(SPEED_OF_SOUND).toBe(343);
});
