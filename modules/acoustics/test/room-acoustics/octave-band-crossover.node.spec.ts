// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  filterOctaveBand,
  OCTAVE_BAND_CENTER_FREQUENCIES,
  splitOctaveBands
} from '@luma-contributors/acoustics';
import * as roomAcoustics from '@luma-contributors/acoustics/room-acoustics';
import * as signalProcessing from '@luma-contributors/acoustics/signal-processing';
import {expect, test} from 'vitest';

test('shares octave-band exports across room acoustics, signal processing, and the package root', () => {
  expect(roomAcoustics.filterOctaveBand).toBe(signalProcessing.filterOctaveBand);
  expect(roomAcoustics.splitOctaveBands).toBe(signalProcessing.splitOctaveBands);
  expect(roomAcoustics.OCTAVE_BAND_CENTER_FREQUENCIES).toBe(
    signalProcessing.OCTAVE_BAND_CENTER_FREQUENCIES
  );
  expect(filterOctaveBand).toBe(signalProcessing.filterOctaveBand);
  expect(splitOctaveBands).toBe(signalProcessing.splitOctaveBands);
  expect(OCTAVE_BAND_CENTER_FREQUENCIES).toBe(signalProcessing.OCTAVE_BAND_CENTER_FREQUENCIES);
});
