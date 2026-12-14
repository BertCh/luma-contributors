// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';

/** @internal Maximum number of held-force intervals in one Hertz contact sample. */
export const MODAL_CONTACT_MAXIMUM_SUBSTEPS = 256;
/** @internal Four rows of four transition deltas and one held-force coefficient. */
export const COUPLED_TUBE_STEP_LENGTH = 20;
// Room-temperature air. The wall attenuation uses kinematic viscosity in m²/s.
const AIR_KINEMATIC_VISCOSITY = 1.5e-5;
const AIR_HEAT_CAPACITY_RATIO = 1.4;
const AIR_PRANDTL_NUMBER = 0.71;

/** @internal One upper-half-plane pole (rates in s⁻¹) and its structural energy fraction. */
export type CoupledTubePole = {
  angularFrequency: number;
  decayRate: number;
  barEnergyShare: number;
};

/**
 * @internal A passive one-mode acoustic projection with a structural displacement q and
 * velocity v, scaled mouth pressure P = p/√C and scaled acoustic volume flow W.
 * C = ρc²ψ²/V, V = area × corrected length / 2. K = effective area × axial bar shape.
 *
 *   q' = v
 *   m v' = F − mωb²q − 2mγb v − K√C P
 *   P' = K√C v − ωt W
 *   W' = ωt P − 2γt W
 *
 * Pressure times injected volume flow is the exchanged power. Eliminating W gives
 * p'' + 2γt p' + ωt²p = C K (q'' + 2γt q'), with the extra 2γt term due to
 * resistance on the flow. Driving p'' by C K q' alone has incompatible units and
 * fails the lossless energy balance. The positive energy is
 * (m(v² + ωb²q²) + P² + W²)/2. Differentiation cancels the coupling exactly.
 */
export class CoupledModalTube {
  readonly mass: number;
  readonly barAngularFrequency: number;
  readonly targetAngularFrequency: number;
  readonly barDecayRate: number;
  readonly tubeAngularFrequency: number;
  readonly radiationDecayRate: number;
  readonly wallDecayRate: number;
  readonly couplingRate: number;
  readonly pitchPullCents: number;
  readonly poles: readonly [bar: CoupledTubePole, tube: CoupledTubePole];
  readonly pressureScale: number;
  readonly velocityRadiationGain: number;
  readonly accelerationPressureGain: number;
  readonly accelerationFlowGain: number;
  readonly sampleStep: Float64Array;
  readonly halfSteps: Float64Array;
  pressure = 0;
  flow = 0;

  constructor({
    length,
    effectiveLength,
    radius,
    effectiveBarArea,
    barFrequency,
    dampingRatio,
    mass,
    sampleRate,
    compensatePitch,
    qualityFactor,
    contactSubsteps
  }: {
    length: number;
    effectiveLength: number;
    radius: number;
    effectiveBarArea: number;
    barFrequency: number;
    dampingRatio: number;
    mass: number;
    sampleRate: number;
    compensatePitch: boolean;
    qualityFactor?: number;
    contactSubsteps: boolean;
  }) {
    const speed = SPEED_OF_SOUND_IN_AIR;
    const area = Math.PI * radius ** 2;
    const volume = (area * effectiveLength) / 2;
    const angularFrequency = (Math.PI * speed) / (2 * effectiveLength);
    const endPhase = (angularFrequency * (effectiveLength - length)) / speed;
    const pressureScale = speed * Math.sin(endPhase) * Math.sqrt(AIR_DENSITY / volume);
    this.mass = mass;
    this.pressureScale = pressureScale;
    this.tubeAngularFrequency = angularFrequency;
    this.targetAngularFrequency = 2 * Math.PI * barFrequency;
    this.barDecayRate = dampingRatio * this.targetAngularFrequency;
    this.couplingRate = (effectiveBarArea * pressureScale) / Math.sqrt(mass);

    // At the open end, U = area × cos(kΔL) × W / √(ρV). The unflanged radiation
    // resistance is (ρc/area)(ka)²/4, so R U² = 2γrad W². Kirchhoff attenuation α
    // is an amplitude loss per metre. Over one round trip it gives exp(−2Lα),
    // γwall = cα, and Qwall = ωt/(2cα) = π/(4Lα).
    const mouthFlowScale = (area * Math.cos(endPhase)) / Math.sqrt(AIR_DENSITY * volume);
    const radiationResistance =
      (((AIR_DENSITY * speed) / area) * ((angularFrequency * radius) / speed) ** 2) / 4;
    const radiationRate = (radiationResistance * mouthFlowScale ** 2) / 2;
    const wallRate =
      (Math.sqrt((angularFrequency * AIR_KINEMATIC_VISCOSITY) / 2) / radius) *
      (1 + (AIR_HEAT_CAPACITY_RATIO - 1) / Math.sqrt(AIR_PRANDTL_NUMBER));
    // An explicit Q sets the total loss, retaining the predicted split between the mechanisms.
    const lossScale =
      qualityFactor === undefined
        ? 1
        : angularFrequency / (2 * qualityFactor * (radiationRate + wallRate));
    this.radiationDecayRate = radiationRate * lossScale;
    this.wallDecayRate = wallRate * lossScale;
    const tubeDecayRate = this.radiationDecayRate + this.wallDecayRate;

    const target = this.targetAngularFrequency;
    const getPoles = (stiffnessRatio: number) =>
      solvePoles(
        stiffnessRatio,
        angularFrequency / target,
        this.barDecayRate / target,
        tubeDecayRate / target,
        this.couplingRate / target,
        target
      );
    const original = getPoles(1);
    this.pitchPullCents = 1200 * Math.log2(original[0].angularFrequency / target);
    let stiffnessRatio = 1;
    // Solve for stiffness while holding the material decay coefficient fixed. Using the
    // selected eigenvector on each evaluation tracks the structural pole even for a
    // detuned tube. Keep the best iterate if an unresolved pole crosses a branch.
    if (compensatePitch && this.couplingRate !== 0 && original[0].angularFrequency > 0) {
      let bestError = Math.abs(original[0].angularFrequency / target - 1);
      let previousRatio = 1;
      let previousError = original[0].angularFrequency / target - 1;
      let ratio = Math.max(0.01, 1 - 2 * previousError);
      for (let iteration = 0; iteration < 24; iteration++) {
        const error = getPoles(ratio)[0].angularFrequency / target - 1;
        if (Math.abs(error) < bestError) {
          stiffnessRatio = ratio;
          bestError = Math.abs(error);
        }
        if (bestError < 1e-12 || error === previousError) break;
        const next = ratio - (error * (ratio - previousRatio)) / (error - previousError);
        if (!Number.isFinite(next) || next <= 0) break;
        previousRatio = ratio;
        previousError = error;
        ratio = next;
      }
    }
    this.poles = stiffnessRatio === 1 ? original : getPoles(stiffnessRatio);
    this.barAngularFrequency = target * Math.sqrt(stiffnessRatio);

    // At one metre the monopole is ρ/(4π) × dU/dt. The velocity convention
    // instead uses ω_target × U, just as the direct bar law uses velocity.
    const monopole = (AIR_DENSITY * mouthFlowScale) / (4 * Math.PI);
    this.velocityRadiationGain = monopole * target;
    this.accelerationPressureGain = monopole * angularFrequency;
    this.accelerationFlowGain = -2 * monopole * tubeDecayRate;

    // Use energy-scaled bar coordinates for the exponential, so the generator
    // has entries of order ω independent of modal mass. Convert back before packing.
    const barAngularFrequency = this.barAngularFrequency;
    const rootMass = Math.sqrt(mass);
    const generator = [
      0,
      barAngularFrequency,
      0,
      0,
      -barAngularFrequency,
      -2 * this.barDecayRate,
      -this.couplingRate,
      0,
      0,
      this.couplingRate,
      0,
      -angularFrequency,
      0,
      0,
      angularFrequency,
      -2 * tubeDecayRate
    ];
    const stateScales = [barAngularFrequency * rootMass, rootMass, 1, 1, 1];
    this.sampleStep = computeStep(generator, stateScales, 1 / sampleRate);
    this.halfSteps = new Float64Array(
      contactSubsteps ? MODAL_CONTACT_MAXIMUM_SUBSTEPS * COUPLED_TUBE_STEP_LENGTH : 0
    );
    for (let offset = 0; offset < this.halfSteps.length; offset += COUPLED_TUBE_STEP_LENGTH) {
      const substeps = offset / COUPLED_TUBE_STEP_LENGTH + 1;
      this.halfSteps.set(
        computeStep(generator, stateScales, 1 / (2 * sampleRate * substeps)),
        offset
      );
    }
  }

  /** @internal Bar and acoustic energy in joules, and positive loss rates in watts. */
  getEnergy(coordinate: number, velocity: number) {
    return {
      kinetic: (this.mass * velocity ** 2) / 2 + this.flow ** 2 / 2,
      potential:
        (this.mass * (this.barAngularFrequency * coordinate) ** 2) / 2 + this.pressure ** 2 / 2,
      barLossPower: 2 * this.mass * this.barDecayRate * velocity ** 2,
      radiatedPower: 2 * this.radiationDecayRate * this.flow ** 2,
      wallLossPower: 2 * this.wallDecayRate * this.flow ** 2
    };
  }

  /** @internal Radiated pressure at one metre in pascals. */
  getRadiation(acceleration: boolean): number {
    return acceleration
      ? this.accelerationPressureGain * this.pressure + this.accelerationFlowGain * this.flow
      : this.velocityRadiationGain * this.flow;
  }
}

/** @internal Applies one transition row to the native bar and scaled tube coordinates. */
export function advanceCoupledTubeRow(
  coefficients: Float64Array,
  offset: number,
  value: number,
  coordinate: number,
  speed: number,
  pressure: number,
  flow: number,
  force: number
): number {
  return (
    value +
    (coefficients[offset] * coordinate +
      coefficients[offset + 1] * speed +
      coefficients[offset + 2] * pressure +
      coefficients[offset + 3] * flow +
      coefficients[offset + 4] * force)
  );
}

function computeStep(generator: number[], stateScales: number[], step: number): Float64Array {
  // The upper-left block of exp([A B; 0 0] Δt) is exp(A Δt), the last column
  // is ∫exp(Aτ)B dτ. Scale and square the Taylor series in float64, accumulating
  // the delta from identity separately to retain small diagonal increments.
  const size = 5;
  const matrix = new Float64Array(size * size);
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++)
      matrix[row * size + column] = generator[row * 4 + column] * step;
  }
  matrix[size + 4] = step / stateScales[1];
  const norm = Math.max(
    ...Array.from({length: size}, (_, row) =>
      matrix.subarray(row * size, (row + 1) * size).reduce((sum, value) => sum + Math.abs(value), 0)
    )
  );
  if (!Number.isFinite(norm))
    throw new RangeError('ModalResonatorBank tubeResonator requires finite two-way rates');
  const squarings = Math.max(0, Math.ceil(Math.log2(norm) + 1));
  const scale = 2 ** -squarings;
  for (let index = 0; index < matrix.length; index++) matrix[index] *= scale;
  const delta = matrix.slice();
  let term = matrix;
  const product = new Float64Array(matrix.length);
  for (let order = 2; order <= 16; order++) {
    multiplyMatrices(term, matrix, product, size);
    term = product.map(value => value / order);
    for (let index = 0; index < delta.length; index++) delta[index] += term[index];
  }
  for (let square = 0; square < squarings; square++) {
    multiplyMatrices(delta, delta, product, size);
    for (let index = 0; index < delta.length; index++)
      delta[index] = 2 * delta[index] + product[index];
  }
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < size; column++) {
      delta[row * size + column] *= stateScales[column] / stateScales[row];
    }
  }
  return delta.slice(0, COUPLED_TUBE_STEP_LENGTH);
}

function multiplyMatrices(
  left: Float64Array,
  right: Float64Array,
  target: Float64Array,
  size: number
): void {
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < size; column++) {
      let value = 0;
      for (let index = 0; index < size; index++)
        value += left[row * size + index] * right[index * size + column];
      target[row * size + column] = value;
    }
  }
}

function solvePoles(
  barStiffness: number,
  tubeAngular: number,
  barDecay: number,
  tubeDecay: number,
  coupling: number,
  scale: number
): [CoupledTubePole, CoupledTubePole] {
  if (coupling === 0) {
    return [
      {
        angularFrequency: scale * Math.sqrt(Math.max(0, barStiffness - barDecay ** 2)),
        decayRate: scale * barDecay,
        barEnergyShare: 1
      },
      {
        angularFrequency: scale * Math.sqrt(Math.max(0, tubeAngular ** 2 - tubeDecay ** 2)),
        decayRate: scale * tubeDecay,
        barEnergyShare: 0
      }
    ];
  }
  // Characteristic polynomial (s²+2γb s+ωb²)(s²+2γt s+ωt²) + g²s(s+2γt).
  // Shift s = x − mean(γb, γt) and factor the depressed quartic into two quadratics
  // x² ± √y x + constant. The largest nonnegative root of the resolvent gives real factors.
  const center = (barDecay + tubeDecay) / 2;
  const difference = barDecay - tubeDecay;
  const barConstant = barStiffness + center * (center - 2 * barDecay);
  const tubeConstant = tubeAngular ** 2 + center * (center - 2 * tubeDecay);
  const couplingSquared = coupling ** 2;
  const quadratic = barConstant + tubeConstant - difference ** 2 + couplingSquared;
  const linear = difference * (tubeConstant - barConstant - couplingSquared);
  // This form avoids cancellation when both oscillators are nearly tuned.
  const discriminant =
    (barConstant - tubeConstant) ** 2 +
    (couplingSquared - difference ** 2) *
      (2 * (barConstant + tubeConstant) + couplingSquared - difference ** 2) -
    4 * couplingSquared * center * (center - 2 * tubeDecay);
  let lower = Math.max(
    0,
    (-2 * quadratic + Math.sqrt(Math.max(0, 4 * quadratic ** 2 - 3 * discriminant))) / 3
  );
  let upper = Math.max(1, lower * 2, Math.abs(quadratic) * 2, Math.abs(linear));
  const resolvent = (value: number) =>
    value * (value * (value + 2 * quadratic) + discriminant) - linear ** 2;
  while (resolvent(upper) < 0) upper *= 2;
  for (let iteration = 0; iteration < 80; iteration++) {
    const middle = (lower + upper) / 2;
    if (resolvent(middle) > 0) upper = middle;
    else lower = middle;
  }
  const separation = Math.sqrt((lower + upper) / 2);
  const factorSplit =
    separation < 1e-8
      ? (linear < 0 ? -1 : 1) * Math.sqrt(Math.max(0, discriminant))
      : linear / separation;
  const first = getPole(separation, (quadratic + separation ** 2 - factorSplit) / 2);
  const second = getPole(-separation, (quadratic + separation ** 2 + factorSplit) / 2);
  return first.barEnergyShare >= second.barEnergyShare ? [first, second] : [second, first];

  function getPole(linearFactor: number, constantFactor: number): CoupledTubePole {
    const decay = center + linearFactor / 2;
    const frequency = Math.sqrt(Math.max(0, constantFactor - linearFactor ** 2 / 4));
    const poleMagnitude = decay ** 2 + frequency ** 2;
    // From the first two rows, set √m q = 1 and recover √m v, P and W.
    const pressureSquared =
      ((barStiffness + decay ** 2 - frequency ** 2 - 2 * barDecay * decay) ** 2 +
        (2 * frequency * (barDecay - decay)) ** 2) /
      couplingSquared;
    const flowSquared =
      (pressureSquared * tubeAngular ** 2) / ((2 * tubeDecay - decay) ** 2 + frequency ** 2);
    const barEnergy = barStiffness + poleMagnitude;
    return {
      angularFrequency: scale * frequency,
      decayRate: scale * decay,
      barEnergyShare: barEnergy / (barEnergy + pressureSquared + flowSquared)
    };
  }
}
