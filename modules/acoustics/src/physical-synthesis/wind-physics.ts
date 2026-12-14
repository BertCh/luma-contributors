// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';
import {
  computeLoopDelayCompensation,
  DelayLine,
  designFractionalDelay,
  OnePoleLossFilter,
  type PhaseDelayFilter,
  ThiranAllpass
} from './waveguide-components';

/** Unflanged circular opening end correction, expressed in bore radii (Levine–Schwinger, 1948). */
export const OPEN_END_CORRECTION = 0.6133;

/** A 15 mm flute embouchure end correction for a lip plate and chimney. */
export const FLUTE_EMBOUCHURE_END_CORRECTION = 0.015;

/** Convection speed of a jet disturbance as a fraction of the jet's exit speed. */
export const JET_CONVECTION_FRACTION = 0.5;

const STATE_FLOOR = 1e-20;
const WALL_ATTENUATION_COEFFICIENT = 3e-5;
const LOW_FLUTE_EFFECTIVE_LENGTH = 0.6555;

/** Shared rendering options for cylindrical bore voices. */
export interface WindVoiceOptions {
  /** Samples per second. Defaults to 48000. */
  sampleRate?: number;
  /** Bore radius in metres. Defaults to the instrument's typical radius. */
  radius?: number;
  /** Number of equally spaced interior bore pressure taps. Defaults to 32. */
  profilePointCount?: number;
  /** Dimensionless gain applied to the estimated pressure at one metre. Defaults to 0.25 for the clarinet and 1 for the flute, giving comparable peak levels. */
  outputGain?: number;
  /** Breath attack time constant in seconds. Defaults to 0.020. */
  attackTime?: number;
  /** Breath release time constant in seconds. Defaults to 0.060. */
  releaseTime?: number;
}

/** One-pole mouth-pressure envelope in pascals with a sample-counted hold and exponential release. */
export class BreathEnvelope {
  private readonly attackCoefficient: number;
  private readonly releaseCoefficient: number;
  private pressure = 0;
  private target = 0;
  private remainingSamples = 0;

  /** Configures the sample rate in Hz and attack/release time constants in seconds. */
  constructor(
    private readonly sampleRate: number,
    attackTime = 0.02,
    releaseTime = 0.06
  ) {
    if (
      !Number.isFinite(sampleRate) ||
      sampleRate <= 0 ||
      !Number.isFinite(attackTime) ||
      attackTime <= 0 ||
      !Number.isFinite(releaseTime) ||
      releaseTime <= 0
    ) {
      throw new RangeError(
        'BreathEnvelope requires positive finite sampleRate, attackTime and releaseTime'
      );
    }
    this.attackCoefficient = -Math.expm1(-1 / (sampleRate * attackTime));
    this.releaseCoefficient = -Math.expm1(-1 / (sampleRate * releaseTime));
  }

  /** Mouth pressure in pascals used when a breath event omits `pressure`. Voices set a playable default. */
  defaultPressure = 0;

  /**
   * Applies a breath in pascals for duration seconds, or holds indefinitely when duration is
   * omitted. Omitted pressure uses `defaultPressure`. Zero pressure starts release immediately.
   * Other excitation kinds are ignored.
   */
  excite(event: Pick<ExcitationEvent, 'kind' | 'pressure' | 'duration'>): void {
    if (event.kind !== 'breath') {
      return;
    }
    const pressure = event.pressure ?? this.defaultPressure;
    const duration = event.duration ?? Infinity;
    if (!Number.isFinite(pressure) || pressure < 0 || !(duration >= 0)) {
      return;
    }
    this.remainingSamples = pressure === 0 ? 0 : Math.round(duration * this.sampleRate);
    this.target = pressure;
  }

  /** Advances one sample and returns the current mouth pressure in pascals. */
  process(): number {
    const target = this.remainingSamples > 0 ? this.target : 0;
    if (this.remainingSamples > 0) {
      this.remainingSamples--;
    }
    const coefficient = target > 0 ? this.attackCoefficient : this.releaseCoefficient;
    const pressure = this.pressure + coefficient * (target - this.pressure);
    this.pressure = pressure < STATE_FLOOR ? 0 : pressure;
    return this.pressure;
  }

  /** Resets smoothing and clears the pending breath in pascals. */
  reset(): void {
    this.pressure = 0;
    this.target = 0;
    this.remainingSamples = 0;
  }
}

/** Returns a cylinder's characteristic pressure/volume-flow impedance in Pa·s/m³, for radius in metres. */
export function computeBoreImpedance(radius: number): number {
  return (AIR_DENSITY * SPEED_OF_SOUND_IN_AIR) / (Math.PI * radius ** 2);
}

/** Inverts the clarinet's closed–open bore resonance to obtain the physical length in metres. */
export function solveClarinetBoreLength(frequency: number, radius: number): number {
  return solveBoreLength(frequency, radius, 0, 0.5);
}

/**
 * Inverts the flute's open–open bore resonance to obtain the physical length in metres.
 * Defaults to matching unflanged mouth and foot openings. The optional correction in metres
 * represents the effective inertance of a different embouchure geometry.
 */
export function solveFluteBoreLength(
  frequency: number,
  radius: number,
  embouchureEndCorrection = OPEN_END_CORRECTION * radius
): number {
  return solveBoreLength(frequency, radius, embouchureEndCorrection, 1);
}

function solveBoreLength(
  frequency: number,
  radius: number,
  mouthEndCorrection: number,
  loopPhaseCycles: number
): number {
  if (!(mouthEndCorrection >= 0) || !Number.isFinite(mouthEndCorrection)) {
    throw new RangeError('Wind bore requires a nonnegative finite mouth end correction');
  }
  const waveNumber = (2 * Math.PI * frequency) / SPEED_OF_SOUND_IN_AIR;
  const boundaryPhase =
    Math.atan(waveNumber * OPEN_END_CORRECTION * radius) +
    Math.atan(waveNumber * mouthEndCorrection);
  return validateBoreLength((Math.PI * loopPhaseCycles - boundaryPhase) / waveNumber, radius);
}

/** Estimates the passive resonance for filter design and jet setup. Geometry is in metres. */
export function computeBoreResonance(
  boreLength: number,
  radius: number,
  mouthEndCorrection: number,
  loopPhaseCycles: number
): number {
  const targetPhase = Math.PI * loopPhaseCycles;
  const footEndCorrection = OPEN_END_CORRECTION * radius;
  let lower = 0;
  let upper = targetPhase / boreLength;
  for (let iteration = 0; iteration < 48; iteration++) {
    const waveNumber = (lower + upper) / 2;
    const phase =
      waveNumber * boreLength +
      Math.atan(waveNumber * footEndCorrection) +
      Math.atan(waveNumber * mouthEndCorrection);
    if (phase < targetPhase) {
      lower = waveNumber;
    } else {
      upper = waveNumber;
    }
  }
  return ((lower + upper) * SPEED_OF_SOUND_IN_AIR) / (4 * Math.PI);
}

/**
 * Solves the flute's lip-to-labium length in metres and nominal mouth pressure in pascals.
 * The input frequency is in Hz and mean convection time is in seconds. Supplying one
 * parameter solves for the other. Supplying both allows a different blowing regime.
 */
export function solveFluteEmbouchure(
  frequency: number,
  convectionTime: number,
  nominalPressure?: number,
  jetLength?: number
): {jetLength: number; nominalPressure: number} {
  if (
    !(frequency > 0) ||
    !Number.isFinite(frequency) ||
    !(convectionTime > 0) ||
    !Number.isFinite(convectionTime)
  ) {
    throw new RangeError('Flute embouchure requires positive finite frequency and convectionTime');
  }
  // Fletcher (1975) describes increasing the pressure and shortening the jet with register.
  // A cube-root length profile spans 8 mm at the 0.6555 m low flute bore (including end
  // corrections) to 4 mm three octaves higher. Bernoulli then gives the required pressure.
  const referenceFrequency = SPEED_OF_SOUND_IN_AIR / (2 * LOW_FLUTE_EFFECTIVE_LENGTH);
  const referenceJetLength = 0.008 * Math.cbrt(referenceFrequency / frequency);
  const convectionDistancePerSpeed = JET_CONVECTION_FRACTION * convectionTime;
  const pressure =
    nominalPressure ??
    0.5 * AIR_DENSITY * ((jetLength ?? referenceJetLength) / convectionDistancePerSpeed) ** 2;
  const length = jetLength ?? convectionDistancePerSpeed * Math.sqrt((2 * pressure) / AIR_DENSITY);
  if (!(pressure > 0) || !Number.isFinite(pressure) || !(length > 0) || !Number.isFinite(length)) {
    throw new RangeError('Flute embouchure requires positive finite nominalPressure and jetLength');
  }
  return {jetLength: length, nominalPressure: pressure};
}

function validateBoreLength(length: number, radius: number): number {
  if (!(length > 0) || !Number.isFinite(length) || !(radius > 0) || !Number.isFinite(radius)) {
    throw new RangeError(
      'Wind bore requires a frequency and radius that give a positive finite length'
    );
  }
  return length;
}

/**
 * Inverting pressure reflection with an acoustic inertance and a digital loss filter.
 * The low-frequency Levine–Schwinger end inertance has normalized impedance j k Δ and
 * reflection −(1 − j k Δ)/(1 + j k Δ). The allpass implements this reflection phase.
 * Radiation magnitude is approximated by exp(−(ka)²/2). Wall attenuation uses
 * α ≈ 3e−5 sqrt(f)/radius per metre, with the low loss frozen below the first resonance.
 */
export class OpenEndReflection implements PhaseDelayFilter {
  /** Dimensionless magnitude of the reflection at zero frequency. */
  readonly gain: number;
  private readonly inertance?: ThiranAllpass;
  private readonly pole: OnePoleLossFilter;
  private readonly zeroWeight: number;
  private previousSample = 0;

  /** Fits DC and ka = 1 loss. The end correction is an inertance length in metres. */
  constructor(
    frequency: number,
    sampleRate: number,
    radius: number,
    wallTravelLength: number,
    endCorrection = OPEN_END_CORRECTION * radius
  ) {
    if (
      !(frequency > 0 && frequency < sampleRate / 2) ||
      !Number.isFinite(sampleRate) ||
      !(radius > 0) ||
      !Number.isFinite(radius) ||
      !(wallTravelLength >= 0) ||
      !Number.isFinite(wallTravelLength) ||
      !(endCorrection >= 0) ||
      !Number.isFinite(endCorrection)
    ) {
      throw new RangeError(
        'OpenEndReflection requires a frequency below Nyquist, a positive radius and nonnegative wallTravelLength and endCorrection'
      );
    }
    if (endCorrection > 0) {
      // Bilinear transform of the Robin reflection, prewarped at the passive resonance.
      const delay =
        (2 * Math.PI * frequency * endCorrection) /
        SPEED_OF_SOUND_IN_AIR /
        Math.tan((Math.PI * frequency) / sampleRate);
      this.inertance = new ThiranAllpass(Float64Array.of(1, (1 - delay) / (1 + delay)));
    }
    const radiationFrequency = SPEED_OF_SOUND_IN_AIR / (2 * Math.PI * radius);
    const upperFrequency = Math.min(radiationFrequency, 0.49 * sampleRate);
    const waveNumberRadius = upperFrequency / radiationFrequency;
    const wallScale = (WALL_ATTENUATION_COEFFICIENT * wallTravelLength) / radius;
    const lowLoss = wallScale * Math.sqrt(frequency);
    const addedLoss =
      0.5 * waveNumberRadius ** 2 +
      wallScale * (Math.sqrt(Math.max(upperFrequency, frequency)) - Math.sqrt(frequency));
    const sineSquared = Math.sin((Math.PI * upperFrequency) / sampleRate) ** 2;
    // Share attenuation with a two-tap numerator (as close to a symmetric average as the
    // target allows). The remaining one-pole roll-off needs less phase curvature, so the
    // higher bore resonances stay closer to harmonic after fundamental compensation.
    const zeroShape = Math.min(1, -Math.expm1(-2 * addedLoss) / sineSquared);
    this.zeroWeight = 0.5 * (1 - Math.sqrt(1 - zeroShape));
    const poleShape = Math.max(
      0,
      Math.expm1(2 * addedLoss) / sineSquared - Math.exp(2 * addedLoss) * zeroShape
    );
    const pole = 1 - 2 / (Math.sqrt(1 + poleShape) + 1);
    this.gain = Math.exp(-lowLoss);
    this.pole = new OnePoleLossFilter(-pole, this.gain);
  }

  /** Reflects one incident pressure sample in pascals, including the phase inversion. */
  process(sample: number): number {
    const averaged = sample + this.zeroWeight * (this.previousSample - sample);
    this.previousSample = Math.abs(sample) < STATE_FLOOR ? 0 : sample;
    const attenuated = this.pole.process(averaged);
    return -(this.inertance ? this.inertance.process(attenuated) : attenuated);
  }

  /** Evaluates the dimensionless reflection magnitude at frequency and sampleRate in Hz. */
  computeMagnitude(frequency: number, sampleRate: number): number {
    const sineSquared = Math.sin((Math.PI * frequency) / sampleRate) ** 2;
    const pole = -this.pole.coefficient;
    const poleShape = (4 * pole) / (1 - pole) ** 2;
    const zeroShape = 4 * this.zeroWeight * (1 - this.zeroWeight);
    return this.gain * Math.sqrt((1 - zeroShape * sineSquared) / (1 + poleShape * sineSquared));
  }

  /** Returns phase delay in samples at a frequency in Hz, excluding the inversion. */
  computePhaseDelay(frequency: number, sampleRate: number): number {
    return (
      this.computeLossPhaseDelay(frequency, sampleRate) +
      (this.inertance?.computePhaseDelay(frequency, sampleRate) ?? 0)
    );
  }

  /** Returns the phase delay of the digital magnitude fit, excluding physical inertance. */
  computeLossPhaseDelay(frequency: number, sampleRate: number): number {
    const angularFrequency = (2 * Math.PI * frequency) / sampleRate;
    const zeroPhaseDelay =
      angularFrequency === 0
        ? this.zeroWeight
        : Math.atan2(
            this.zeroWeight * Math.sin(angularFrequency),
            1 - this.zeroWeight + this.zeroWeight * Math.cos(angularFrequency)
          ) / angularFrequency;
    return zeroPhaseDelay + this.pole.computePhaseDelay(frequency, sampleRate);
  }

  /** Clears the inertance, loss pole and one-sample numerator histories. */
  clear(): void {
    this.pole.clear();
    this.inertance?.clear();
    this.previousSample = 0;
  }
}

/** Two pressure-wave rails with a compensated round trip and an inverting far-end reflection. */
export class WindBore {
  private readonly forward: DelayLine;
  private readonly backward: DelayLine;
  private readonly forwardTap: number;
  private readonly backwardTap: number;
  private readonly tuner: ThiranAllpass;
  private readonly radiationScale: number;
  private readonly inverseImpedance: number;
  private previousRadiation = 0;

  /**
   * Sets the bore frequency/sample rate in Hz. Mouth phase delay is in samples. The loop
   * closes after half a period for a closed mouth and a full period for an open mouth.
   * Supply physicalLength in metres to use geometric transport and retain the reflections'
   * radiation inertance. In this mode mouthPhaseDelay contains only digital loss-filter delay.
   */
  constructor(
    frequency: number,
    sampleRate: number,
    radius: number,
    private readonly footReflection: OpenEndReflection,
    mouthPhaseDelay: number,
    loopPhaseCycles: number,
    outputGain: number,
    profilePointCount: number,
    physicalLength?: number
  ) {
    if (
      !Number.isFinite(outputGain) ||
      !Number.isSafeInteger(profilePointCount) ||
      profilePointCount < 1
    ) {
      throw new RangeError(
        'Wind bore requires finite outputGain and positive integer profilePointCount'
      );
    }
    const tuning =
      physicalLength === undefined
        ? computeLoopDelayCompensation(
            frequency,
            sampleRate,
            footReflection.computePhaseDelay(frequency, sampleRate) + mouthPhaseDelay,
            3,
            loopPhaseCycles
          )
        : designFractionalDelay(
            (2 * physicalLength * sampleRate) / SPEED_OF_SOUND_IN_AIR -
              footReflection.computeLossPhaseDelay(frequency, sampleRate) -
              mouthPhaseDelay,
            frequency,
            sampleRate,
            3
          );
    if (tuning.integerDelay < 2) {
      throw new RangeError('Wind bore round trip must leave at least two integer delay samples');
    }
    const forwardSamples = Math.ceil(tuning.integerDelay / 2);
    const backwardSamples = tuning.integerDelay - forwardSamples;
    this.forwardTap = forwardSamples - 1;
    this.backwardTap = backwardSamples - 1;
    this.forward = new DelayLine(forwardSamples + 1);
    this.backward = new DelayLine(backwardSamples + 1);
    this.tuner = tuning.tuner;
    this.inverseImpedance = 1 / computeBoreImpedance(radius);
    // Compact monopole approximation at one metre: p_rad = ρ/(4πr) dU/dt, with
    // outward volume flow U = (p⁺ − p⁻)/Z_c. The lumped wall loss also affects this proxy.
    this.radiationScale =
      (outputGain * AIR_DENSITY * sampleRate) / (4 * Math.PI * computeBoreImpedance(radius));
  }

  /** Reads the incident pressure at the source boundary in pascals, before either rail advances. */
  readMouthIncident(): number {
    return this.backward.read(this.backwardTap);
  }

  /** Advances the rails using outgoing mouth pressure in pascals and returns radiated pressure in pascals. */
  process(mouthOutgoing: number): number {
    const incident = this.forward.read(this.forwardTap);
    const reflected = this.footReflection.process(incident);
    // The boundary pressure is p⁺ + p⁻. For radiated sound, use the outward flow proxy:
    // incident pressure minus the signed reflection, followed by a first difference.
    const radiation = incident - reflected;
    const output = this.radiationScale * (radiation - this.previousRadiation);
    this.previousRadiation = radiation;
    this.forward.write(mouthOutgoing);
    this.backward.write(this.tuner.process(reflected));
    return Math.abs(output) < STATE_FLOOR ? 0 : output;
  }

  /** Samples p⁺ + p⁻ in pascals at count equally spaced interior points on the delay grids. */
  getPressureProfile(target: Float32Array, count: number): void {
    for (let index = 0; index < count; index++) {
      const position = (index + 1) / (count + 1);
      target[index] =
        this.forward.readInterpolated(position * (this.forwardTap + 1)) +
        this.backward.readInterpolated((1 - position) * (this.backwardTap + 1));
    }
  }

  /**
   * Writes pressure (Pa) and axial volume velocity (m³/s) at fractions from the mouth (0)
   * to the foot (1), with positive flow toward the foot. The two offsets refer to separate
   * caller-owned sections and the positions can be nonuniform.
   */
  writePressureAndFlowProfile(
    target: Float32Array,
    pressureOffset: number,
    volumeVelocityOffset: number,
    positions: Float32Array
  ): void {
    const {forward, backward, inverseImpedance} = this;
    const forwardDelay = this.forwardTap + 1;
    const backwardDelay = this.backwardTap + 1;
    for (let point = 0; point < positions.length; point++) {
      const position = positions[point];
      // The newest outgoing wave is paired with the incident wave consumed by the
      // solver in that same sample, one tap older after the write advances the rail.
      const forwardPressure = forward.readInterpolated(position * forwardDelay);
      // At the foot use the boundary reflection before the lumped loop tuner. The
      // radiation history already stores the pressure difference across these waves.
      const backwardPressure =
        position === 1
          ? forwardPressure - this.previousRadiation
          : backward.readInterpolated((1 - position) * backwardDelay);
      target[pressureOffset + point] = forwardPressure + backwardPressure;
      target[volumeVelocityOffset + point] =
        (forwardPressure - backwardPressure) * inverseImpedance;
    }
  }

  /** Zeros both pressure rails and the reflection, tuner and radiation histories. */
  reset(): void {
    this.forward.clear();
    this.backward.clear();
    this.footReflection.clear();
    this.tuner.clear();
    this.previousRadiation = 0;
  }
}

/**
 * Variable-width trailing average for the jet's distribution of convection times. The
 * integral is rebased every delay-ring revolution to keep its state bounded indefinitely.
 */
export class JetConvectionAverage {
  private readonly integral: DelayLine;
  private cursor = -1;
  private currentIntegral = 0;
  private previousIntegral = 0;
  private previousSample = 0;

  /** Allocates a history for windows up to maximumWidth samples long. */
  constructor(maximumWidth: number) {
    this.integral = new DelayLine(Math.ceil(maximumWidth) + 2);
  }

  /** Averages pressure in pascals over a window of at least one sample, with fractional endpoints. */
  process(sample: number, width: number): number {
    const {integral} = this;
    this.cursor++;
    if (this.cursor === integral.capacity) {
      this.previousIntegral = this.currentIntegral;
      this.currentIntegral = 0;
      this.cursor = 0;
    }
    // Trapezoidal integration centres the window at half its width, including fractional
    // endpoints. Cascading two averages yields a triangular spread centred at the jet delay.
    this.currentIntegral += (sample + this.previousSample) * 0.5;
    this.previousSample = sample;
    integral.write(this.currentIntegral);
    const tap = Math.floor(width);
    const fraction = width - tap;
    const first = integral.read(tap) - (tap > this.cursor ? this.previousIntegral : 0);
    const second = integral.read(tap + 1) - (tap >= this.cursor ? this.previousIntegral : 0);
    const average = (this.currentIntegral - first - fraction * (second - first)) / width;
    return Math.abs(average) < STATE_FLOOR ? 0 : average;
  }

  /** Clears the pressure integral, the delay ring and the trapezoid history. */
  clear(): void {
    this.integral.clear();
    this.cursor = -1;
    this.currentIntegral = 0;
    this.previousIntegral = 0;
    this.previousSample = 0;
  }
}
