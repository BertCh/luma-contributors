// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {WindowName} from '../spectrum';

const WINDOW_WEIGHT_WGSL: Record<WindowName, string> = {
  rectangular: '1.0',
  hann: '0.5 - 0.5 * cos(angle)',
  'blackman-harris':
    '0.35875 - 0.48829 * cos(angle) + 0.14128 * cos(2.0 * angle) - 0.01168 * cos(3.0 * angle)'
};

/** Generates the body for one windowed complex sample with a zero imaginary component. @internal */
export function getSpectrogramGatherWGSL(
  window: WindowName,
  frameSize: number,
  hopSize: number,
  signalLength: number
): string {
  return /* wgsl */ `
  let frameIndex = index / ${frameSize}u;
  let sampleIndex = index % ${frameSize}u;
  let startSample = u32(settings[settingsOffset + 3u]);
  var value = 0.0;
  if (startSample < ${signalLength}u) {
    let available = ${signalLength}u - startSample;
    // Check before multiplying so even a hop of 2^32 - 1 cannot wrap into the input.
    if (frameIndex <= (available - 1u) / ${hopSize}u) {
      let frameStart = frameIndex * ${hopSize}u;
      if (sampleIndex < available - frameStart) {
        ${window === 'rectangular' ? '' : `let angle = 6.283185307179586 * f32(sampleIndex) / ${frameSize}.0;`}
        let weight = ${WINDOW_WEIGHT_WGSL[window]};
        value = signal[signalOffset + startSample + frameStart + sampleIndex] * weight;
      }
    }
  }
  let complexIndex = windowedOffset + index * 2u;
  windowed[complexIndex] = value;
  windowed[complexIndex + 1u] = 0.0;
`;
}

/** Generates the body for one linear amplitude or amplitude-decibel bin. @internal */
export function getSpectrogramMagnitudeWGSL(frameSize: number, binCount: number): string {
  return /* wgsl */ `
  let frameIndex = index / ${binCount}u;
  let binIndex = index % ${binCount}u;
  let complexIndex = transformedOffset + (frameIndex * ${frameSize}u + binIndex) * 2u;
  let components = vec2<f32>(transformed[complexIndex], transformed[complexIndex + 1u]);
  let gain = settings[settingsOffset + 2u];
  let decibels = settings[settingsOffset] == 1.0;
  let floorDecibels = settings[settingsOffset + 1u];
  // Scale before squaring. The log path also avoids forming a tiny or overflowing product.
  let scale = max(abs(components.x), abs(components.y));
  var value = 0.0;
  if (scale > 0.0 && gain > 0.0) {
    let scaledMagnitude = length(components / scale);
    if (decibels) {
      value = max(floorDecibels, 6.020599913279624 * (log2(scale) + log2(gain) + log2(scaledMagnitude)));
    } else {
      value = (scale * gain) * scaledMagnitude;
    }
  } else if (decibels) {
    value = floorDecibels;
  }
  magnitudes[magnitudesOffset + index] = value;
`;
}
