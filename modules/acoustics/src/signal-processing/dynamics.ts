// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Returns the greatest absolute linear PCM amplitude across all channels and sample frames. */
export function computePeakAmplitude(channels: readonly Float32Array[]): number {
  let peak = 0;
  for (const channel of channels) {
    for (let sampleIndex = 0; sampleIndex < channel.length; sampleIndex++) {
      peak = Math.max(peak, Math.abs(channel[sampleIndex]));
    }
  }
  return peak;
}

/** Scales all samples in place to a linear peak amplitude and returns the dimensionless gain. */
export function normalizePeak(channels: Float32Array[], targetPeak = 0.99): number {
  if (!Number.isFinite(targetPeak) || targetPeak < 0) {
    throw new RangeError('Normalization target peak must be finite and nonnegative.');
  }
  const peak = computePeakAmplitude(channels);
  if (peak === 0) {
    return 1;
  }
  const gain = targetPeak / peak;
  for (const channel of channels) {
    for (let sampleIndex = 0; sampleIndex < channel.length; sampleIndex++) {
      channel[sampleIndex] *= gain;
    }
  }
  return gain;
}

/** Linked peak-limiter settings in Hz, linear PCM amplitude, and seconds. */
export interface PeakLimiterOptions {
  /** Sample rate in Hz. */
  sampleRate: number;
  /** Maximum absolute linear amplitude, default 0.98. */
  threshold?: number;
  /** Attack lookahead in seconds, default 0.005. */
  lookaheadSeconds?: number;
  /** Exponential recovery time constant in seconds, default 0.1. */
  releaseSeconds?: number;
}

/** Limits equal-length planar channels in place with shared gain and no sample displacement. */
export function applyPeakLimiter(channels: Float32Array[], options: PeakLimiterOptions): void {
  const {sampleRate, threshold = 0.98, lookaheadSeconds = 0.005, releaseSeconds = 0.1} = options;
  if (
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0 ||
    !Number.isFinite(threshold) ||
    threshold < 0 ||
    !Number.isFinite(lookaheadSeconds) ||
    lookaheadSeconds < 0 ||
    !Number.isFinite(releaseSeconds) ||
    releaseSeconds < 0
  ) {
    throw new RangeError(
      'Limiter needs a finite positive sample rate and nonnegative finite settings.'
    );
  }
  const sampleCount = channels[0]?.length ?? 0;
  for (const channel of channels) {
    if (channel.length !== sampleCount) {
      throw new RangeError('Limiter channels must have the same sample count.');
    }
  }
  if (sampleCount === 0) {
    return;
  }
  const lookahead = Math.min(sampleCount - 1, Math.round(lookaheadSeconds * sampleRate));
  const windowSize = lookahead + 1;
  const releaseStep = releaseSeconds === 0 ? 1 : -Math.expm1(-1 / (releaseSeconds * sampleRate));
  // Rounded Float32 output must also honor thresholds that exceed the usual PCM range.
  const ceiling =
    Math.fround(threshold) > threshold + 1e-6 ? threshold * (1 - 2 ** -24) : threshold;
  const peakIndices = new Uint32Array(windowSize);
  const peakValues = new Float64Array(windowSize);
  const linkedPeaks = new Float64Array(windowSize);
  const gainHistory = new Float64Array(windowSize);
  let front = 0;
  let end = 0;
  let nextSampleIndex = 0;
  let gainSum = 0;
  let gain = 1;

  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    if (front < end && peakIndices[front % windowSize] < sampleIndex) {
      front++;
    }
    const futureEnd = Math.min(sampleCount - 1, sampleIndex + lookahead);
    // A monotonic deque gives the linked peak over the current and upcoming samples.
    for (; nextSampleIndex <= futureEnd; nextSampleIndex++) {
      let peak = 0;
      for (let channelIndex = 0; channelIndex < channels.length; channelIndex++) {
        peak = Math.max(peak, Math.abs(channels[channelIndex][nextSampleIndex]));
      }
      linkedPeaks[nextSampleIndex % windowSize] = peak;
      while (end > front && peakValues[(end - 1) % windowSize] <= peak) {
        end--;
      }
      peakIndices[end % windowSize] = nextSampleIndex;
      peakValues[end % windowSize] = peak;
      end++;
    }
    const futurePeak = peakValues[front % windowSize];
    const requiredGain = futurePeak > ceiling ? ceiling / futurePeak : 1;
    if (sampleIndex === 0) {
      gainHistory.fill(requiredGain);
      gainSum = requiredGain * windowSize;
    }
    const historyIndex = sampleIndex % windowSize;
    gainSum += requiredGain - gainHistory[historyIndex];
    gainHistory[historyIndex] = requiredGain;
    // Each averaged lookahead window contains the current sample, so every gain in the
    // average is safe for that sample. An isolated peak therefore gets a linear attack.
    const currentPeak = linkedPeaks[historyIndex];
    const safeGain = currentPeak > ceiling ? ceiling / currentPeak : 1;
    const attackGain = Math.max(0, Math.min(safeGain, gainSum / windowSize));
    gain = Math.min(attackGain, gain + (1 - gain) * releaseStep);
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex++) {
      channels[channelIndex][sampleIndex] *= gain;
    }
  }
}
