// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterReprojectionMethod} from '../gpu-raster-reprojection';

// The new sampling routes rely on exact float32 representation of in-grid integer coordinates.
export const MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH = 2 ** 24;

// Allow the complete filter halo outside the grid and keep floor + tap offsets safely in i32.
export const RASTER_REPROJECTION_SAFE_COORDINATE = 2 * MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH;

// At most 36 products of weights of magnitude at most one can contribute to a sum.
const MAXIMUM_SIGNED_RESAMPLING_SAMPLE_MAGNITUDE = 2 ** 122;

export function getRasterResamplingFilter(method: GPURasterReprojectionMethod) {
  if (method === 'cubic') {
    return {
      firstOffset: -1,
      lastOffset: 2,
      // Keys with a = -0.5, factored in the two phases to preserve small endpoint weights.
      source: /* wgsl */ `
fn reprojectionWeight(tapOffset: i32, fraction: f32, complement: f32) -> f32 {
  let earlierTap = tapOffset <= 0;
  let phase = select(complement, fraction, earlierTap);
  let reversePhase = select(fraction, complement, earlierTap);
  if (tapOffset == 0 || tapOffset == 1) {
    return reversePhase * (1.0 + phase - 1.5 * phase * phase);
  }
  return -0.5 * phase * reversePhase * reversePhase;
}`
    };
  }
  if (method === 'lanczos-3') {
    return {
      firstOffset: -2,
      lastOffset: 3,
      // Reduce both sine arguments away from the integer zeros before evaluating them.
      source: /* wgsl */ `
const REPROJECTION_PI: f32 = 3.141592653589793;

fn reprojectionSine(angle: f32) -> f32 {
  // Below 2^-11 radians the linear approximation is within float32 relative precision.
  if (angle < 0.00048828125) { return angle; }
  return sin(angle);
}

fn reprojectionWeight(tapOffset: i32, fraction: f32, complement: f32) -> f32 {
  if (fraction == 0.0) { return select(0.0, 1.0, tapOffset == 0); }
  let laterTap = tapOffset > 0;
  let distance = select(f32(-tapOffset) + fraction, f32(tapOffset - 1) + complement, laterTap);
  let radiusGap = select(f32(2 + tapOffset) + complement, f32(3 - tapOffset) + fraction, laterTap);
  let sineMagnitude = reprojectionSine(REPROJECTION_PI * min(fraction, complement));
  let positiveSine = laterTap == ((tapOffset & 1) != 0);
  let sinc = select(-sineMagnitude, sineMagnitude, positiveSine) / (REPROJECTION_PI * distance);
  let windowSine = reprojectionSine((REPROJECTION_PI / 3.0) * min(distance, radiusGap));
  return sinc * (windowSine / ((REPROJECTION_PI / 3.0) * distance));
}`
    };
  }
  return undefined;
}

export function getSignedRasterSamplingBody(
  resamplingFilter: NonNullable<ReturnType<typeof getRasterResamplingFilter>>,
  noDataPolicy: 'propagate' | 'renormalize' | undefined,
  isOutside: (column: string, row: string) => string,
  getIndex: (column: string, row: string) => string
): string {
  const {firstOffset, lastOffset} = resamplingFilter;
  return /* wgsl */ `
var absoluteWeightSum = 0.0;
if (valid && abs(column) <= ${RASTER_REPROJECTION_SAFE_COORDINATE}.0 && abs(row) <= ${RASTER_REPROJECTION_SAFE_COORDINATE}.0) {
  let samplePosition = vec2f(column, row);
  let base = floor(samplePosition);
  let fraction = samplePosition - base;
  // A coordinate just below zero can have a fraction rounded to one. Compute its small
  // distance to the next integer directly instead of subtracting the rounded fraction.
  let complement = select(ceil(samplePosition) - samplePosition, vec2f(1.0), fraction == vec2f(0.0));
  for (var rowOffset = ${firstOffset}; rowOffset <= ${lastOffset}; rowOffset++) {
    let rowWeight = reprojectionWeight(rowOffset, fraction.y, complement.y);
    for (var columnOffset = ${firstOffset}; columnOffset <= ${lastOffset}; columnOffset++) {
      let weight = rowWeight * reprojectionWeight(columnOffset, fraction.x, complement.x);
      if (weight == 0.0) { continue; }
      let sampleColumn = i32(base.x) + columnOffset;
      let sampleRow = i32(base.y) + rowOffset;
      var sampleValid = !(${isOutside('sampleColumn', 'sampleRow')});
      if (sampleValid) {
        let sampleIndex = ${getIndex('sampleColumn', 'sampleRow')};
        sampleValid = sourceValidity[sourceValidityOffset + sampleIndex] != 0u;
        if (sampleValid) {
          let sampleValue = source[sourceOffset + sampleIndex];
          if (abs(sampleValue) > ${MAXIMUM_SIGNED_RESAMPLING_SAMPLE_MAGNITUDE}) {
            valid = false;
          } else {
            total += weight * sampleValue;
            weightSum += weight;
            absoluteWeightSum += abs(weight);
          }
        }
      }
      ${noDataPolicy === 'renormalize' ? '' : 'valid = valid && sampleValid;'}
    }
  }
}
// A signed subset can have zero (or numerically cancelled) DC response. A lone negative
// tap is usable: its negative numerator and denominator cancel in the normalization.
let usableWeight = absoluteWeightSum > 0.0 && abs(weightSum) > 1e-6 * absoluteWeightSum;`;
}
