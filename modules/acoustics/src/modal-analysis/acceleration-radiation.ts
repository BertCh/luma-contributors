// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Converts pressure per unit modal velocity (Pa·s/m per unit-mass coordinate, evaluated at each
 * mode's own frequency) to pressure per unit modal acceleration, in Pa·s²/m: w_a = w / (2π f).
 *
 * For an acoustically compact source whose far field is set by its volume acceleration (a monopole,
 * or the Rayleigh integral of a baffled surface at ka ≪ 1), p(t) = Σ w_a,i · q̈_i(t) is exact at
 * every drive frequency, whereas p(t) = Σ w_i · q̇_i(t) is exact only at f = f_i and overstates a
 * forced response at f < f_i by f_i / f. For a compact dipole the true pressure grows as f² per unit
 * velocity, so neither form is exact off resonance; the acceleration form halves the log error.
 * Zero-frequency modes get zero weight.
 */
export function computeAccelerationRadiationWeights(
  frequencies: Float64Array,
  velocityWeights: Float64Array
): Float64Array {
  if (frequencies.length !== velocityWeights.length) {
    throw new RangeError('Acceleration radiation weights need one frequency per weight');
  }
  return velocityWeights.map((weight, mode) =>
    frequencies[mode] > 0 ? weight / (2 * Math.PI * frequencies[mode]) : 0
  );
}

/**
 * Far-field pressure in Pa at time samples from modal motion, in either formulation.
 * `modalVelocities` and `modalAccelerations` are sample-major (sample * modeCount + mode).
 */
export function computeModalRadiatedPressure(input: {
  frequencies: Float64Array;
  velocityWeights: Float64Array;
  modalVelocities: Float64Array;
  modalAccelerations: Float64Array;
  formulation: 'velocity' | 'acceleration';
}): Float64Array {
  const {frequencies, velocityWeights, modalVelocities, modalAccelerations, formulation} = input;
  const modeCount = frequencies.length;
  const sampleCount = modalVelocities.length / Math.max(1, modeCount);
  if (
    velocityWeights.length !== modeCount ||
    modalVelocities.length !== modalAccelerations.length ||
    !Number.isInteger(sampleCount)
  ) {
    throw new RangeError('Modal radiated pressure arrays must match the mode count');
  }
  const accelerationWeights = computeAccelerationRadiationWeights(frequencies, velocityWeights);
  const pressure = new Float64Array(sampleCount);
  for (let sample = 0; sample < sampleCount; sample++) {
    let value = 0;
    for (let mode = 0; mode < modeCount; mode++) {
      const index = sample * modeCount + mode;
      value +=
        formulation === 'velocity'
          ? velocityWeights[mode] * modalVelocities[index]
          : accelerationWeights[mode] * modalAccelerations[index];
    }
    pressure[sample] = value;
  }
  return pressure;
}
