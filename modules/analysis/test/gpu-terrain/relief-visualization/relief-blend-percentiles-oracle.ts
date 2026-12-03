// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUReliefBlendLayerSettings,
  GPUReliefBlendPercentileStretch
} from '../../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {computeBlendRVT} from './relief-visualization-oracle';

type ReferenceStretch = Extract<GPUReliefBlendPercentileStretch, {lowerPercentile: number}>;

/**
 * Sorts the finite population and interpolates adjacent observations for the exact route. For
 * ordinary histogram fixtures the lower rank's observation identifies its equal-width bin.
 * Rounding each output bound to float32 before resolving the pair matches the stored layout.
 */
export function getReferencePercentileBounds(
  values: Float32Array,
  stretch: ReferenceStretch
): [number, number] | undefined {
  const sorted = Array.from(values)
    .filter(Number.isFinite)
    .sort((left, right) => left - right);
  if (sorted.length === 0) return undefined;
  const minimum = sorted[0];
  const maximum = sorted[sorted.length - 1];
  const width = (maximum - minimum) / 256;
  const selectBound = (probability: number): number => {
    const roundedProbability = Math.fround(probability);
    const height = Math.fround((sorted.length - 1) * roundedProbability);
    const rank = Math.floor(height);
    const observation = sorted[rank];
    if (stretch.method !== 'histogram') {
      const fraction = height - rank;
      const next = sorted[Math.min(rank + 1, sorted.length - 1)];
      return (1 - fraction) * observation + fraction * next;
    }
    if (roundedProbability === 0 || roundedProbability === 1) {
      return observation;
    }
    if (width === 0) return minimum;
    const bin = Math.min(255, Math.floor((observation - minimum) / width));
    return minimum + (bin + 0.5) * width;
  };
  const lower = Math.fround(selectBound(stretch.lowerPercentile));
  const upper = Math.fround(selectBound(stretch.upperPercentile));
  if (lower === upper && stretch.method !== 'histogram' && maximum > minimum) {
    return [minimum, maximum];
  }
  return upper > lower ? [lower, upper] : undefined;
}

/** Reference bounds feed the existing independent RVT blend equations for the finite pixels. */
export function computeReferencePercentileBlend(
  images: readonly Float32Array[],
  settings: readonly GPUReliefBlendLayerSettings[],
  options: readonly (ReferenceStretch | undefined)[]
): {blend: number[]; approximation: number} {
  let approximation = 0;
  const layers = images.map((image, layer) => {
    const stretch = options[layer];
    const bounds = stretch && getReferencePercentileBounds(image, stretch);
    if (
      bounds &&
      stretch?.method === 'histogram' &&
      (stretch.lowerPercentile > 0 || stretch.upperPercentile < 1)
    ) {
      approximation = 1;
    }
    const {minimum, maximum, blendMode = 'normal', invert = false, opacity = 1} = settings[layer];
    return {
      image,
      minimum: bounds?.[0] ?? minimum,
      maximum: bounds?.[1] ?? maximum,
      blendMode: blendMode === 'soft-light' ? ('soft_light' as const) : blendMode,
      invert,
      opacity
    };
  });
  const blend = computeBlendRVT(layers.reverse()).map((value, pixel) =>
    images.every(image => Number.isFinite(image[pixel])) ? value : NaN
  );
  return {blend, approximation};
}
