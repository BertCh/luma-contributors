// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  AUDIO_RENDER_QUANTUM_FRAMES,
  DEFAULT_SAMPLE_RATE
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test} from 'vitest';

test('defines the standard audio sample rate and render quantum', () => {
  expect(DEFAULT_SAMPLE_RATE).toBe(48000);
  expect(AUDIO_RENDER_QUANTUM_FRAMES).toBe(128);
});
