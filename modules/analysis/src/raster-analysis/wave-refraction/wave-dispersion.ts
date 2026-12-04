// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Linear (Airy) surface gravity wave relations shared by the wave contributors and their CPU
 * references. Units are SI: metres, seconds, radians. Depth is positive below the water surface.
 */

/** Standard gravity in metres per second squared. */
export const WAVE_GRAVITY = 9.80665;

/**
 * Shallowest depth, in metres, the dispersion solver evaluates. Shallower water is treated as this
 * deep so the wavenumber stays finite on the float32 kernel.
 */
export const WAVE_MINIMUM_DISPERSION_DEPTH = 0.05;

/** Newton refinements after the Eckart start. Four reach float32 precision from shallow to deep water. */
const WAVE_NUMBER_NEWTON_ITERATIONS = 8;

/**
 * Returns the wavenumber in radians per metre that satisfies
 * `angularFrequency^2 = g k tanh(k depth)`.
 *
 * Starts from the Eckart (1952) approximation and refines with Newton iterations.
 */
export function getWaveNumber(angularFrequency: number, depth: number): number {
  const boundedDepth = Math.max(depth, WAVE_MINIMUM_DISPERSION_DEPTH);
  const deepWaveNumber = (angularFrequency * angularFrequency) / WAVE_GRAVITY;
  let waveNumber = deepWaveNumber / Math.sqrt(Math.tanh(deepWaveNumber * boundedDepth));
  for (let iteration = 0; iteration < WAVE_NUMBER_NEWTON_ITERATIONS; iteration++) {
    const relativeDepth = waveNumber * boundedDepth;
    const hyperbolicTangent = Math.tanh(relativeDepth);
    const residual = WAVE_GRAVITY * waveNumber * hyperbolicTangent - angularFrequency ** 2;
    const slope = WAVE_GRAVITY * (hyperbolicTangent + relativeDepth * (1 - hyperbolicTangent ** 2));
    const step = residual / slope;
    waveNumber -= step;
    if (Math.abs(step) <= 1e-14 * waveNumber) break;
  }
  return waveNumber;
}

/** Returns the phase speed `angularFrequency / k` in metres per second. */
export function getWavePhaseSpeed(angularFrequency: number, depth: number): number {
  return angularFrequency / getWaveNumber(angularFrequency, depth);
}

/** Returns the ratio of group speed to phase speed: 1/2 in deep water, 1 in shallow water. */
export function getWaveGroupSpeedRatio(waveNumber: number, depth: number): number {
  const doubledRelativeDepth = 2 * waveNumber * Math.max(depth, WAVE_MINIMUM_DISPERSION_DEPTH);
  // x / sinh(x) underflows to zero long before sinh overflows.
  const ratio =
    doubledRelativeDepth > 700 ? 0 : doubledRelativeDepth / Math.sinh(doubledRelativeDepth);
  return 0.5 * (1 + ratio);
}

/** Returns the group speed, the speed of wave energy, in metres per second. */
export function getWaveGroupSpeed(angularFrequency: number, depth: number): number {
  const waveNumber = getWaveNumber(angularFrequency, depth);
  return (angularFrequency / waveNumber) * getWaveGroupSpeedRatio(waveNumber, depth);
}

/** Returns the deep-water group speed `g / (2 angularFrequency)`. */
export function getDeepWaterWaveGroupSpeed(angularFrequency: number): number {
  return WAVE_GRAVITY / (2 * angularFrequency);
}

/** Returns the deep-water phase speed `g / angularFrequency`. */
export function getDeepWaterWavePhaseSpeed(angularFrequency: number): number {
  return WAVE_GRAVITY / angularFrequency;
}

/** Returns the deep-water wavelength `g period^2 / (2 pi)` in metres. */
export function getDeepWaterWavelength(period: number): number {
  return (WAVE_GRAVITY * period * period) / (2 * Math.PI);
}

/**
 * WGSL for the same relations in float32. `getWaveSpeeds` returns phase speed in `x` and group
 * speed in `y`. Arguments of `tanh` and `sinh` are bounded because some backends evaluate them
 * through `exp` and overflow.
 *
 * @internal
 */
export const WAVE_DISPERSION_WGSL = /* wgsl */ `
const WAVE_GRAVITY: f32 = ${WAVE_GRAVITY};
const WAVE_MINIMUM_DISPERSION_DEPTH: f32 = ${WAVE_MINIMUM_DISPERSION_DEPTH};

fn getBoundedHyperbolicTangent(value: f32) -> f32 {
  return tanh(min(value, 20.0));
}

fn getWaveSpeeds(angularFrequency: f32, depth: f32) -> vec2<f32> {
  let boundedDepth = max(depth, WAVE_MINIMUM_DISPERSION_DEPTH);
  let deepWaveNumber = angularFrequency * angularFrequency / WAVE_GRAVITY;
  var waveNumber = deepWaveNumber / sqrt(getBoundedHyperbolicTangent(deepWaveNumber * boundedDepth));
  // A fixed, small refinement count: this is not a data-sized loop.
  for (var iteration = 0; iteration < 5; iteration++) {
    let relativeDepth = waveNumber * boundedDepth;
    let hyperbolicTangent = getBoundedHyperbolicTangent(relativeDepth);
    let residual = WAVE_GRAVITY * waveNumber * hyperbolicTangent - angularFrequency * angularFrequency;
    let slope = WAVE_GRAVITY *
      (hyperbolicTangent + relativeDepth * (1.0 - hyperbolicTangent * hyperbolicTangent));
    waveNumber -= residual / slope;
  }
  let phaseSpeed = angularFrequency / waveNumber;
  let doubledRelativeDepth = 2.0 * waveNumber * boundedDepth;
  var ratio = 0.0;
  if (doubledRelativeDepth < 40.0) {
    ratio = doubledRelativeDepth / sinh(doubledRelativeDepth);
  }
  return vec2<f32>(phaseSpeed, phaseSpeed * 0.5 * (1.0 + ratio));
}
`;
