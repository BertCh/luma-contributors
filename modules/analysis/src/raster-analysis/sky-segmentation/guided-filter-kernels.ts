// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const PACKED_PLANAR_GUIDE = /* wgsl */ `
fn guideColour(pixel: u32, pixelCount: u32) -> vec3f {
  return vec3f(
    guide[guideOffset + pixel],
    guide[guideOffset + pixelCount + pixel],
    guide[guideOffset + 2u * pixelCount + pixel]
  );
}
`;

export const GUIDE_STACK_DIMENSIONS = /* wgsl */ `
override PIXEL_COUNT: u32;
`;

export const PACK_GUIDE_MOMENTS = /* wgsl */ `
let plane = index / PIXEL_COUNT;
let pixel = index % PIXEL_COUNT;
var value = getNaN();
if (guide[guideOffset + 3u * PIXEL_COUNT + pixel] != 0.0 && sourceIsValid(pixel)) {
  // Working around the guide midpoint bounds every colour product to a quarter.
  let colour = guideColour(pixel, PIXEL_COUNT) - vec3f(0.5);
  let signal = source[sourceOffset + pixel];
  if (isFiniteValue(signal)) {
    let scaledSignal = scaleSignal(signal);
    switch plane {
      case 0u: { value = colour.r; }
      case 1u: { value = colour.g; }
      case 2u: { value = colour.b; }
      case 3u: { value = scaledSignal; }
      case 4u: { value = colour.r * scaledSignal; }
      case 5u: { value = colour.g * scaledSignal; }
      case 6u: { value = colour.b * scaledSignal; }
      case 7u: { value = colour.r * colour.r; }
      case 8u: { value = colour.g * colour.g; }
      case 9u: { value = colour.b * colour.b; }
      case 10u: { value = colour.r * colour.g; }
      case 11u: { value = colour.r * colour.b; }
      default: { value = colour.g * colour.b; }
    }
  }
}
moments[momentsOffset + index] = value;
`;

export const SOLVE_GUIDE_DECLARATIONS =
  GUIDE_STACK_DIMENSIONS +
  IS_FINITE_VALUE_WGSL +
  GET_NAN_WGSL +
  getDenseCholeskyWGSL(3) +
  /* wgsl */ `
fn moment(plane: u32, pixel: u32) -> f32 {
  return moments[momentsOffset + plane * PIXEL_COUNT + pixel];
}
`;

export const SOLVE_GUIDE = /* wgsl */ `
var slope = vec3f(getNaN());
var intercept = getNaN();
let meanSignal = moment(3u, index);
let epsilon = parameters[parametersOffset];
if (isFiniteValue(meanSignal) && epsilon >= 1e-6 && epsilon <= 1e6) {
  let meanColour = vec3f(moment(0u, index), moment(1u, index), moment(2u, index));
  let meanProducts = vec3f(moment(4u, index), moment(5u, index), moment(6u, index));
  let squares = vec3f(moment(7u, index), moment(8u, index), moment(9u, index));
  // Products can round before window accumulation. A constant guide channel has
  // exactly zero covariance with the signal and all the other guide channels.
  let covariance = fma(-meanColour, vec3f(meanSignal), meanProducts);
  let variance = max(fma(-meanColour, meanColour, squares), vec3f(0.0)) + vec3f(epsilon);
  let redGreen = select(0.0, fma(-meanColour.r, meanColour.g, moment(10u, index)), redVaries && greenVaries);
  let redBlue = select(0.0, fma(-meanColour.r, meanColour.b, moment(11u, index)), redVaries && blueVaries);
  let greenBlue = select(0.0, fma(-meanColour.g, meanColour.b, moment(12u, index)), greenVaries && blueVaries);
  var matrix = array<f32, 9>(
    variance.r, redGreen, redBlue,
    redGreen, variance.g, greenBlue,
    redBlue, greenBlue, variance.b
  );
  var vector = array<f32, 3>(
    select(0.0, covariance.r, redVaries),
    select(0.0, covariance.g, greenVaries),
    select(0.0, covariance.b, blueVaries)
  );
  var factorization = factorDenseCholesky_3(&matrix, 3u, false, 0.0);
  if (solveDenseCholesky_3(&matrix, &factorization, &vector)) {
    let candidate = vec3f(vector[0], vector[1], vector[2]);
    let constantTerm = meanSignal - dot(candidate, meanColour);
    if (isFiniteValue(constantTerm)) {
      slope = candidate;
      intercept = constantTerm;
    }
  }
}
coefficients[coefficientsOffset + index] = slope.r;
coefficients[coefficientsOffset + PIXEL_COUNT + index] = slope.g;
coefficients[coefficientsOffset + 2u * PIXEL_COUNT + index] = slope.b;
coefficients[coefficientsOffset + 3u * PIXEL_COUNT + index] = intercept;
`;

export const GUIDE_PREDICTION = /* wgsl */ `
fn predict(pixel: u32, pixelCount: u32) -> f32 {
  let slope = vec3f(
    coefficients[coefficientsOffset + pixel],
    coefficients[coefficientsOffset + pixelCount + pixel],
    coefficients[coefficientsOffset + 2u * pixelCount + pixel]
  );
  let intercept = coefficients[coefficientsOffset + 3u * pixelCount + pixel];
  return dot(slope, guideColour(pixel, pixelCount) - vec3f(0.5)) + intercept;
}
`;
