// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {A4_FREQUENCY, A4_MIDI_NOTE} from '@luma-contributors/acoustics/performance';
import {expect, test} from 'vitest';

test('defines the frequency and MIDI note for concert A', () => {
  expect(A4_FREQUENCY).toBe(440);
  expect(A4_MIDI_NOTE).toBe(69);
});
