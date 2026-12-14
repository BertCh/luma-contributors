// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Test-only helpers for selecting render windows, checking sample health, and fitting the
// RMS decay of synthesized notes.

/** Returns a sub-range of a signal, given in seconds. */
export function sliceSeconds(
  signal: Float32Array,
  sampleRate: number,
  startSeconds: number,
  durationSeconds: number
): Float32Array {
  const start = Math.max(0, Math.round(startSeconds * sampleRate));
  const end = Math.min(signal.length, start + Math.round(durationSeconds * sampleRate));
  return signal.subarray(start, end);
}

/**
 * Measures the T60 decay time of a signal's RMS envelope by a least-squares line through the
 * envelope in decibels between `upperDecibels` and `lowerDecibels` below its peak.
 */
export function measureDecayTime(
  signal: Float32Array,
  sampleRate: number,
  windowSeconds = 0.01,
  upperDecibels = -5,
  lowerDecibels = -35
): number {
  const windowLength = Math.max(1, Math.round(windowSeconds * sampleRate));
  const windowCount = Math.floor(signal.length / windowLength);
  const levels = new Float64Array(windowCount);
  let peakLevel = -Infinity;
  let peakIndex = 0;
  for (let window = 0; window < windowCount; window++) {
    let energy = 0;
    for (let index = 0; index < windowLength; index++) {
      const value = signal[window * windowLength + index];
      energy += value * value;
    }
    levels[window] = 10 * Math.log10(energy / windowLength + 1e-300);
    if (levels[window] > peakLevel) {
      peakLevel = levels[window];
      peakIndex = window;
    }
  }
  let count = 0;
  let sumTime = 0;
  let sumLevel = 0;
  let sumTimeTime = 0;
  let sumTimeLevel = 0;
  for (let window = peakIndex; window < windowCount; window++) {
    const relative = levels[window] - peakLevel;
    if (relative > upperDecibels) {
      continue;
    }
    if (relative < lowerDecibels) {
      break;
    }
    const time = ((window + 0.5) * windowLength) / sampleRate;
    count++;
    sumTime += time;
    sumLevel += levels[window];
    sumTimeTime += time * time;
    sumTimeLevel += time * levels[window];
  }
  const slope =
    (count * sumTimeLevel - sumTime * sumLevel) / (count * sumTimeTime - sumTime * sumTime);
  return -60 / slope;
}

/** Returns true if every sample is finite and no non-zero sample is subnormal-small (|x| < 1e-30). */
export function isNumericallyHealthy(signal: Float32Array): boolean {
  for (let index = 0; index < signal.length; index++) {
    const value = signal[index];
    if (!Number.isFinite(value) || (value !== 0 && Math.abs(value) < 1e-30)) {
      return false;
    }
  }
  return true;
}
