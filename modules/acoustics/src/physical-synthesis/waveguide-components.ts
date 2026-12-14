// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeStringPartialFrequency} from './string-physics';

const WAVE_STATE_FLOOR = 1e-20;
const MAXIMUM_DELAY_CAPACITY = 2 ** 30;

/** A filter whose unwrapped phase delay is available in samples at a frequency and sample rate in Hz. */
export interface PhaseDelayFilter {
  computePhaseDelay(frequency: number, sampleRate: number): number;
}

/** Power-of-two circular delay with double-precision storage and allocation-free taps. */
export class DelayLine {
  /** Ring capacity in samples, including tap zero. */
  readonly capacity: number;
  private readonly samples: Float64Array;
  private readonly mask: number;
  private newest = 0;

  /** Allocates enough space for at least minimumCapacity samples. */
  constructor(minimumCapacity: number) {
    if (
      !Number.isInteger(minimumCapacity) ||
      minimumCapacity < 1 ||
      minimumCapacity > MAXIMUM_DELAY_CAPACITY
    ) {
      throw new RangeError(
        'DelayLine minimumCapacity must be an integer between 1 and 2³⁰ samples'
      );
    }
    this.capacity = 2 ** Math.ceil(Math.log2(minimumCapacity));
    this.samples = new Float64Array(this.capacity);
    this.mask = this.capacity - 1;
  }

  /** Pushes the newest sample, flushing values below the waveguide state floor. */
  write(sample: number): void {
    this.newest = (this.newest + 1) & this.mask;
    this.samples[this.newest] = Math.abs(sample) < WAVE_STATE_FLOOR ? 0 : sample;
  }

  /** Reads an integer delay in samples in [0, capacity), measured from the most recent write. */
  read(delaySamples: number): number {
    return this.samples[(this.newest - delaySamples) & this.mask];
  }

  /** Reads a linearly interpolated delay in [0, capacity − 1] samples. */
  readInterpolated(delaySamples: number): number {
    const integerDelay = Math.floor(delaySamples);
    const fraction = delaySamples - integerDelay;
    const sample = this.read(integerDelay);
    return sample + fraction * (this.read(integerDelay + 1) - sample);
  }

  /** Reads a profile tap by its integer index in samples, starting with the newest sample. */
  getSample(index: number): number {
    return this.read(index);
  }

  /** Adds displacement or another excitation value at an existing integer tap. */
  addSample(delaySamples: number, sample: number): void {
    const index = (this.newest - delaySamples) & this.mask;
    const sum = this.samples[index] + sample;
    this.samples[index] = Math.abs(sum) < WAVE_STATE_FLOOR ? 0 : sum;
  }

  /** Zeros the delay history and resets its write position. */
  clear(): void {
    this.samples.fill(0);
    this.newest = 0;
  }
}

/**
 * Designs the denominator [1, a₁, …, aₙ] of a Thiran allpass of order 1–4.
 * The nominal delay D is in samples in [order − 0.5, order + 0.5). The numerator reverses
 * the denominator. The closed-form Thiran coefficients make group delay maximally flat at DC.
 */
export function designThiranAllpass(fractionalDelay: number, order = 1): Float64Array {
  validateThiranOrder(order);
  if (!(fractionalDelay >= order - 0.5 && fractionalDelay < order + 0.5)) {
    throw new RangeError('ThiranAllpass delay must be in [order − 0.5, order + 0.5) samples');
  }
  return computeThiranCoefficients(fractionalDelay, order);
}

function validateThiranOrder(order: number): void {
  if (!Number.isInteger(order) || order < 1 || order > 4) {
    throw new RangeError('ThiranAllpass order must be an integer between 1 and 4');
  }
}

function computeThiranCoefficients(delay: number, order: number): Float64Array {
  const coefficients = new Float64Array(order + 1);
  coefficients[0] = 1;
  // The ratio of successive product-form coefficients avoids the removable singularity at D=N.
  for (let index = 1; index <= order; index++) {
    coefficients[index] =
      (-coefficients[index - 1] * (order - index + 1) * (delay - order + index - 1)) /
      (index * (delay + index));
  }
  return coefficients;
}

/** Direct-form transposed Thiran fractional-delay allpass, with Float64 filter state. */
export class ThiranAllpass implements PhaseDelayFilter {
  private readonly coefficients: Float64Array;
  private readonly state: Float64Array;

  /** Uses a nominal Thiran delay in samples, or denominator coefficients from a Thiran design. */
  constructor(fractionalDelay: number | Float64Array, order = 1) {
    this.coefficients =
      typeof fractionalDelay === 'number'
        ? designThiranAllpass(fractionalDelay, order)
        : fractionalDelay.slice();
    validateThiranOrder(this.coefficients.length - 1);
    if (this.coefficients[0] !== 1) {
      throw new RangeError('ThiranAllpass denominator coefficients must start with one');
    }
    this.state = new Float64Array(this.coefficients.length - 1);
  }

  /** Filters one sample. */
  process(sample: number): number {
    const {coefficients, state} = this;
    const order = state.length;
    const output = coefficients[order] * sample + state[0];
    for (let index = 0; index < order - 1; index++) {
      const value =
        state[index + 1] +
        coefficients[order - 1 - index] * sample -
        coefficients[index + 1] * output;
      state[index] = Math.abs(value) < WAVE_STATE_FLOOR ? 0 : value;
    }
    const tail = sample - coefficients[order] * output;
    state[order - 1] = Math.abs(tail) < WAVE_STATE_FLOOR ? 0 : tail;
    return Math.abs(output) < WAVE_STATE_FLOOR ? 0 : output;
  }

  /** Returns unwrapped phase delay in samples for frequency and sampleRate in Hz. */
  computePhaseDelay(frequency: number, sampleRate: number): number {
    return computeThiranPhaseDelay(this.coefficients, (2 * Math.PI * frequency) / sampleRate);
  }

  /** Zeros the recursive history. */
  clear(): void {
    this.state.fill(0);
  }
}

function computeThiranPhaseDelay(coefficients: Float64Array, angularFrequency: number): number {
  const order = coefficients.length - 1;
  if (order === 1) {
    return computeFirstOrderAllpassDelay(coefficients[1], angularFrequency);
  }
  let real = 1;
  let imaginary = 0;
  for (let index = 1; index <= order; index++) {
    real += coefficients[index] * Math.cos(index * angularFrequency);
    imaginary -=
      coefficients[index] * (angularFrequency === 0 ? index : Math.sin(index * angularFrequency));
  }
  // A(z) is minimum phase. In the near-integer Thiran range its real part stays positive,
  // so using the denominator phase keeps the delay unwrapped even above half a phase turn.
  return (
    order +
    2 * (angularFrequency === 0 ? imaginary / real : Math.atan2(imaginary, real) / angularFrequency)
  );
}

function computeFirstOrderAllpassDelay(coefficient: number, angularFrequency: number): number {
  if (angularFrequency === 0) {
    return (1 - coefficient) / (1 + coefficient);
  }
  const halfAngle = angularFrequency / 2;
  return (
    (2 *
      Math.atan2(
        (1 - coefficient) * Math.sin(halfAngle),
        (1 + coefficient) * Math.cos(halfAngle)
      )) /
    angularFrequency
  );
}

/** One-pole lowpass H(z) = g(1 + a)/(1 + a z⁻¹), with unity normalization before DC gain g. */
export class OnePoleLossFilter implements PhaseDelayFilter {
  private readonly feedforward: number;
  private previousOutput = 0;

  /** Uses denominator coefficient a in (−1, 0] and dimensionless DC gain g in [0, 1]. */
  constructor(
    readonly coefficient: number,
    readonly gain = 1
  ) {
    if (!(coefficient > -1 && coefficient <= 0 && gain >= 0 && gain <= 1)) {
      throw new RangeError(
        'OnePoleLossFilter requires a coefficient in (−1, 0] and gain in [0, 1]'
      );
    }
    this.feedforward = gain * (1 + coefficient);
  }

  /** Filters one sample. */
  process(sample: number): number {
    const output = this.feedforward * sample - this.coefficient * this.previousOutput;
    this.previousOutput = Math.abs(output) < WAVE_STATE_FLOOR ? 0 : output;
    return this.previousOutput;
  }

  /** Returns phase delay in samples for frequency and sampleRate in Hz. */
  computePhaseDelay(frequency: number, sampleRate: number): number {
    const angularFrequency = (2 * Math.PI * frequency) / sampleRate;
    return angularFrequency === 0
      ? -this.coefficient / (1 + this.coefficient)
      : Math.atan2(
          -this.coefficient * Math.sin(angularFrequency),
          1 + this.coefficient * Math.cos(angularFrequency)
        ) / angularFrequency;
  }

  /** Zeros the recursive history. */
  clear(): void {
    this.previousOutput = 0;
  }
}

/**
 * Fits per-round-trip gain exp(−σ/f₀) at the fundamental and an upper frequency (Hz), with
 * decay rates σ in 1/s. In the Välimäki two-point design, put p = −a and q = 4p/(1−p)².
 * Then |H(ω)|² = g²/(1 + q sin²(ω/2)). The ratio of the two target powers gives q, after
 * which the fundamental fixes g. For targets outside the passive one-pole family, preserve
 * the fundamental gain and use the closest attainable upper-frequency gain.
 */
export function designLossFilter(
  fundamental: number,
  sampleRate: number,
  decayRateAtFundamental: number,
  decayRateAtHighFrequency: number,
  highFrequency: number
): OnePoleLossFilter {
  if (
    !(fundamental > 0 && fundamental < highFrequency && highFrequency <= sampleRate / 2) ||
    !Number.isFinite(sampleRate) ||
    !(decayRateAtFundamental >= 0) ||
    !Number.isFinite(decayRateAtFundamental) ||
    !(decayRateAtHighFrequency >= 0) ||
    !Number.isFinite(decayRateAtHighFrequency)
  ) {
    throw new RangeError(
      'Loss design requires finite non-negative decay rates and 0 < fundamental < highFrequency ≤ Nyquist'
    );
  }
  const fundamentalSineSquared = Math.sin((Math.PI * fundamental) / sampleRate) ** 2;
  const upperSineSquared = Math.sin((Math.PI * highFrequency) / sampleRate) ** 2;
  const ratioMinusOne = Math.expm1(
    (2 * (decayRateAtHighFrequency - decayRateAtFundamental)) / fundamental
  );
  const difference = upperSineSquared - fundamentalSineSquared * (1 + ratioMinusOne);
  const targetShape = difference > 0 ? Math.max(0, ratioMinusOne / difference) : Infinity;
  const passiveShape =
    Math.expm1((2 * decayRateAtFundamental) / fundamental) / fundamentalSineSquared;
  // The finite pole bound keeps the state well conditioned even for extreme input decay rates.
  const shape = Math.min(targetShape, passiveShape, 1e12);
  const pole = shape / (Math.sqrt(1 + shape) + 1) ** 2;
  const gain = Math.min(
    1,
    Math.exp(
      0.5 * Math.log1p(shape * fundamentalSineSquared) - decayRateAtFundamental / fundamental
    )
  );
  return new OnePoleLossFilter(-pole, gain);
}

/** The compensated integer part, nominal Thiran delay (both in samples), and its ready-to-use tuner. */
export interface LoopDelayCompensation {
  integerDelay: number;
  fractionalDelay: number;
  tuner: ThiranAllpass;
}

/**
 * Tunes an integer delay plus a Thiran filter to the first phase closure. Frequencies and sample
 * rates are in Hz, and otherPhaseDelays gives the filters' phase delays at the target in samples.
 * Use one phase cycle for a positive-feedback loop or half a cycle for an inverting loop.
 */
export function computeLoopDelayCompensation(
  fundamental: number,
  sampleRate: number,
  otherPhaseDelays: number | readonly number[],
  order = 1,
  loopPhaseCycles = 1
): LoopDelayCompensation {
  validateThiranOrder(order);
  if (
    !(fundamental > 0 && fundamental < sampleRate / 2 && loopPhaseCycles > 0) ||
    !Number.isFinite(sampleRate) ||
    !Number.isFinite(loopPhaseCycles)
  ) {
    throw new RangeError('Loop tuning requires a positive phase closure below Nyquist');
  }
  const filterDelay =
    typeof otherPhaseDelays === 'number'
      ? otherPhaseDelays
      : otherPhaseDelays.reduce((sum, delay) => sum + delay, 0);
  return designFractionalDelay(
    (loopPhaseCycles * sampleRate) / fundamental - filterDelay,
    fundamental,
    sampleRate,
    order
  );
}

/** Realizes a transport delay in samples, correcting the Thiran phase at the supplied frequency. */
export function designFractionalDelay(
  remainingDelay: number,
  fundamental: number,
  sampleRate: number,
  order: number
): LoopDelayCompensation {
  const integerDelay = Math.max(0, Math.round(remainingDelay) - order);
  const targetDelay = remainingDelay - integerDelay;
  const angularFrequency = (2 * Math.PI * fundamental) / sampleRate;
  const lowDelay = order - 0.5;
  const highDelay = order + 0.5;
  if (
    order > 1 &&
    targetDelay >=
      computeThiranPhaseDelay(computeThiranCoefficients(lowDelay, order), angularFrequency) &&
    targetDelay <
      computeThiranPhaseDelay(computeThiranCoefficients(highDelay, order), angularFrequency)
  ) {
    let low = lowDelay;
    let high = highDelay;
    for (let iteration = 0; iteration < 42; iteration++) {
      const midpoint = (low + high) / 2;
      const phaseDelay = computeThiranPhaseDelay(
        computeThiranCoefficients(midpoint, order),
        angularFrequency
      );
      if (phaseDelay < targetDelay) {
        low = midpoint;
      } else {
        high = midpoint;
      }
    }
    const fractionalDelay = (low + high) / 2;
    return {
      integerDelay,
      fractionalDelay,
      tuner: new ThiranAllpass(computeThiranCoefficients(fractionalDelay, order))
    };
  }
  // A first-order allpass is stable for every positive nominal delay. Its analytic inverse
  // closes the small gap between adjacent integer delays at the edges of the nominal range.
  // For a higher-order request, absorb its extra integer samples in the integer delay instead.
  const firstOrderInteger = Math.max(0, Math.round(remainingDelay) - 1);
  const firstOrderTarget = remainingDelay - firstOrderInteger;
  if (!(firstOrderTarget > 0 && firstOrderTarget * angularFrequency < Math.PI)) {
    throw new RangeError(
      'Loop tuning leaves no causal Thiran delay for the requested phase closure'
    );
  }
  const fractionalDelay =
    Math.tan((firstOrderTarget * angularFrequency) / 2) / Math.tan(angularFrequency / 2);
  return {
    integerDelay: firstOrderInteger,
    fractionalDelay,
    tuner: new ThiranAllpass(computeThiranCoefficients(fractionalDelay, 1))
  };
}

/** A cascade of identical first-order allpasses with a shared dimensionless coefficient. */
export class DispersionAllpassCascade implements PhaseDelayFilter {
  private readonly state: Float64Array;

  /** Allocates sectionCount sections with coefficient in (−1, 0]; zero sections bypass the filter. */
  constructor(
    readonly coefficient: number,
    readonly sectionCount: number
  ) {
    if (
      !(coefficient > -1 && coefficient <= 0) ||
      !Number.isInteger(sectionCount) ||
      sectionCount < 0
    ) {
      throw new RangeError(
        'DispersionAllpassCascade requires a coefficient in (−1, 0] and a non-negative section count'
      );
    }
    this.state = new Float64Array(sectionCount);
  }

  /** Cascades the allpass sections for a single input sample. */
  process(sample: number): number {
    for (let section = 0; section < this.state.length; section++) {
      const output = this.coefficient * sample + this.state[section];
      const value = sample - this.coefficient * output;
      this.state[section] = Math.abs(value) < WAVE_STATE_FLOOR ? 0 : value;
      sample = output;
    }
    return Math.abs(sample) < WAVE_STATE_FLOOR ? 0 : sample;
  }

  /** Returns unwrapped phase delay in samples for frequency and sampleRate in Hz. */
  computePhaseDelay(frequency: number, sampleRate: number): number {
    return (
      this.sectionCount *
      computeFirstOrderAllpassDelay(this.coefficient, (2 * Math.PI * frequency) / sampleRate)
    );
  }

  /** Zeros the recursive histories of all sections. */
  clear(): void {
    this.state.fill(0);
  }
}

/**
 * Fits the first partialCount stiff-string partials below Nyquist. fundamental is the flexible
 * string frequency (Hz), inharmonicity is dimensionless B, and sampleRate is in samples/s.
 * Following the waveguide approach of Van Duyne & Smith and Rauhala & Välimäki, frequency-dependent
 * phase makes the effective loop shorter at higher partials. Here a numerical search minimizes
 * RMS cents error with identical first-order sections. Every candidate retunes the integer delay
 * and Thiran filter at the first stiff partial and then solves each partial's loop phase closure.
 */
export function designDispersionFilter(
  fundamental: number,
  inharmonicity: number,
  sampleRate: number,
  sectionCount: number,
  partialCount: number,
  loopFilters: readonly PhaseDelayFilter[] = [],
  tunerOrder = 1,
  weightAt?: (frequency: number) => number
): DispersionAllpassCascade {
  if (
    !(fundamental > 0 && fundamental < sampleRate / 2) ||
    !Number.isFinite(sampleRate) ||
    !(inharmonicity >= 0) ||
    !Number.isFinite(inharmonicity) ||
    !Number.isInteger(partialCount) ||
    partialCount < 1 ||
    !Number.isInteger(sectionCount) ||
    sectionCount < 0
  ) {
    throw new RangeError(
      'Dispersion design requires a fundamental below Nyquist, non-negative finite stiffness and section count and a positive partial count'
    );
  }
  if (inharmonicity === 0 || sectionCount === 0) {
    return new DispersionAllpassCascade(0, 0);
  }
  const nyquist = sampleRate / 2;
  const first = computeStringPartialFrequency(fundamental, inharmonicity, 1);
  const targets: number[] = [];
  for (let partial = 1; partial <= partialCount; partial++) {
    const target = computeStringPartialFrequency(fundamental, inharmonicity, partial);
    if (!(target < nyquist)) {
      break;
    }
    targets.push(target);
  }
  const weights = targets.map(frequency => weightAt?.(frequency) ?? 1);
  const phaseAt = (frequency: number) =>
    loopFilters.reduce((sum, filter) => sum + filter.computePhaseDelay(frequency, sampleRate), 0);
  const filterDelayAtFirst = phaseAt(first);
  const loopDelay = sampleRate / first;
  // Bound the search so there are still two real transport delays and a stable first-order tuner.
  const availableDispersionDelay = loopDelay - filterDelayAtFirst - 3.5;
  if (targets.length < 2 || availableDispersionDelay <= sectionCount) {
    return new DispersionAllpassCascade(0, 0);
  }
  const fitError = (coefficient: number) => {
    const dispersion = new DispersionAllpassCascade(coefficient, sectionCount);
    const tuning = computeLoopDelayCompensation(
      first,
      sampleRate,
      filterDelayAtFirst + dispersion.computePhaseDelay(first, sampleRate),
      tunerOrder
    );
    const computePhaseCycles = (frequency: number) =>
      (frequency *
        (tuning.integerDelay +
          tuning.tuner.computePhaseDelay(frequency, sampleRate) +
          dispersion.computePhaseDelay(frequency, sampleRate) +
          phaseAt(frequency))) /
      sampleRate;
    let squaredError = 0;
    for (let index = 1; index < targets.length; index++) {
      let lowerFrequency = first;
      let upperFrequency = nyquist;
      for (let iteration = 0; iteration < 31; iteration++) {
        const midpoint = (lowerFrequency + upperFrequency) / 2;
        if (computePhaseCycles(midpoint) < index + 1) {
          lowerFrequency = midpoint;
        } else {
          upperFrequency = midpoint;
        }
      }
      const measured = (lowerFrequency + upperFrequency) / 2;
      const error = 1200 * Math.log2(measured / targets[index]);
      squaredError += weights[index] * error ** 2;
    }
    return squaredError / targets.length;
  };
  // First locate the feasible coefficient interval at the target first partial.
  let lower = -0.999;
  let upper = 0;
  for (let iteration = 0; iteration < 40; iteration++) {
    const midpoint = (lower + upper) / 2;
    if (
      sectionCount * computeFirstOrderAllpassDelay(midpoint, (2 * Math.PI * first) / sampleRate) >
      availableDispersionDelay
    ) {
      lower = midpoint;
    } else {
      upper = midpoint;
    }
  }
  // Coarsely bracket the best fit first, because a change in integer delay may introduce a
  // small jump in upper-partial error when the tuner moves to the next fractional interval.
  const lowestFeasible = upper;
  const gridSteps = 40;
  const gridSpacing = -lowestFeasible / gridSteps;
  let bestIndex = 0;
  let bestError = Infinity;
  for (let index = 0; index <= gridSteps; index++) {
    const error = fitError(Math.min(0, lowestFeasible + index * gridSpacing));
    if (error < bestError) {
      bestIndex = index;
      bestError = error;
    }
  }
  lower = lowestFeasible + Math.max(0, bestIndex - 1) * gridSpacing;
  upper = Math.min(0, lowestFeasible + (bestIndex + 1) * gridSpacing);
  // Golden-section refinement of the mean square (same minimizer as RMS).
  const ratio = (Math.sqrt(5) - 1) / 2;
  let left = upper - ratio * (upper - lower);
  let right = lower + ratio * (upper - lower);
  let leftError = fitError(left);
  let rightError = fitError(right);
  for (let iteration = 0; iteration < 37; iteration++) {
    if (leftError < rightError) {
      upper = right;
      right = left;
      rightError = leftError;
      left = upper - ratio * (upper - lower);
      leftError = fitError(left);
    } else {
      lower = left;
      left = right;
      leftError = rightError;
      right = lower + ratio * (upper - lower);
      rightError = fitError(right);
    }
  }
  const refinedCoefficient = (lower + upper) / 2;
  const coefficient =
    fitError(refinedCoefficient) < bestError
      ? refinedCoefficient
      : Math.min(0, lowestFeasible + bestIndex * gridSpacing);
  return new DispersionAllpassCascade(coefficient, sectionCount);
}

export type DispersionFilter = PhaseDelayFilter & {
  readonly sectionCount: number;
  process(sample: number): number;
  clear(): void;
};

/** Stable allpass cascade with real poles and quadratic sections for the wideband fit. */
class WidebandDispersion implements DispersionFilter {
  private readonly real: DispersionAllpassCascade;
  private readonly quadratic: ThiranAllpass[];

  constructor(
    readonly sectionCount: number,
    realDelay: number,
    private readonly linear: number,
    private readonly quadraticTerm: number
  ) {
    const quadraticCount = Math.floor(sectionCount / 3);
    this.real = new DispersionAllpassCascade(
      (1 - realDelay) / (1 + realDelay),
      sectionCount - 2 * quadraticCount
    );
    // Bilinear transform of A(-s)/A(s), A(s) = 1 + linear·s + quadraticTerm·s².
    // Both coefficients are positive during the fit, so all analogue poles are stable.
    const normalization = 1 + linear + quadraticTerm;
    const denominator = Float64Array.of(
      1,
      (2 - 2 * quadraticTerm) / normalization,
      (1 - linear + quadraticTerm) / normalization
    );
    this.quadratic = Array.from({length: quadraticCount}, () => new ThiranAllpass(denominator));
  }

  process(sample: number): number {
    let output = this.real.process(sample);
    for (let index = 0; index < this.quadratic.length; index++) {
      output = this.quadratic[index].process(output);
    }
    return output;
  }

  computePhaseDelay(frequency: number, sampleRate: number): number {
    const angular = (2 * Math.PI * frequency) / sampleRate;
    const tangent = Math.tan(angular / 2);
    const quadraticDelay =
      angular === 0
        ? this.linear
        : (2 * Math.atan2(this.linear * tangent, 1 - this.quadraticTerm * tangent ** 2)) / angular;
    return (
      this.real.computePhaseDelay(frequency, sampleRate) + this.quadratic.length * quadraticDelay
    );
  }

  clear(): void {
    this.real.clear();
    for (const section of this.quadratic) {
      section.clear();
    }
  }
}

/** Fits the audible partials of a tension-dominated string waveguide. */
export function designWidebandDispersion(
  fundamental: number,
  inharmonicity: number,
  sampleRate: number,
  sectionCount: number,
  loss: OnePoleLossFilter,
  tunerOrder: number
): DispersionFilter {
  if (!Number.isInteger(sectionCount) || sectionCount < 0) {
    throw new RangeError('WaveguideString requires a nonnegative integer dispersion section count');
  }
  if (sectionCount === 0 || inharmonicity === 0) {
    return new DispersionAllpassCascade(0, 0);
  }
  // Below this wavenumber, bending contributes at most one fifth of the restoring force.
  // Beyond it a short allpass cascade can trade large low-order errors for a better match
  // to the bending-dominated spectrum, especially on long bass strings.
  const tensionBand = (fundamental * Math.sqrt(1.25)) / (2 * Math.sqrt(inharmonicity));
  const band = Math.min(5000, 0.45 * sampleRate, tensionBand);
  const frequencies: number[] = [];
  for (let partial = 1; ; partial++) {
    const frequency = computeStringPartialFrequency(fundamental, inharmonicity, partial);
    if (frequency >= band) {
      break;
    }
    frequencies.push(frequency);
  }
  // IEC A-weighting approximates frequency sensitivity. Include the string's
  // round-trip loss power, so rapidly damped partials have less influence.
  const weightAt = (frequency: number): number => {
    const squared = frequency ** 2;
    const aWeight =
      (12194 ** 2 * squared ** 2) /
      ((squared + 20.6 ** 2) *
        Math.sqrt((squared + 107.7 ** 2) * (squared + 737.9 ** 2)) *
        (squared + 12194 ** 2));
    const atZero = (1 + loss.coefficient) ** 2;
    const lossPower =
      atZero / (atZero - 4 * loss.coefficient * Math.sin((Math.PI * frequency) / sampleRate) ** 2);
    return aWeight ** 2 * lossPower;
  };
  const fallback = () =>
    designDispersionFilter(
      fundamental,
      inharmonicity,
      sampleRate,
      sectionCount,
      Math.max(1, frequencies.length),
      [loss],
      tunerOrder,
      weightAt
    );
  if (sectionCount < 3 || frequencies.length < 4) {
    return fallback();
  }

  const angularFrequencies = frequencies.map(frequency => (2 * Math.PI * frequency) / sampleRate);
  const tangents = angularFrequencies.map(angular => Math.tan(angular / 2));
  const lossDelays = frequencies.map(frequency => loss.computePhaseDelay(frequency, sampleRate));
  const weights = frequencies.map(weightAt);
  const loopDelay = sampleRate / frequencies[0];
  const quadraticCount = Math.floor(sectionCount / 3);
  const realCount = sectionCount - 2 * quadraticCount;
  const availableDelay = loopDelay - lossDelays[0] - 3.5;
  if (availableDelay <= sectionCount) {
    return fallback();
  }

  const lossRelativeDelay = lossDelays.map(delay => delay - lossDelays[0]);
  const score = ([realDelay, linear, quadratic]: number[]): number => {
    if (realDelay < 1 || linear <= 0 || quadratic <= 0) {
      return Infinity;
    }
    const dispersionPhase = (tangent: number) =>
      2 *
      (realCount * Math.atan(realDelay * tangent) +
        quadraticCount * Math.atan2(linear * tangent, 1 - quadratic * tangent ** 2));
    const firstDelay = dispersionPhase(tangents[0]) / angularFrequencies[0];
    if (firstDelay > availableDelay) {
      return Infinity;
    }
    let error = 0;
    for (let index = 1; index < angularFrequencies.length; index++) {
      const angular = angularFrequencies[index];
      const tangent = tangents[index];
      const tangentSquared = tangent ** 2;
      const propagation = loopDelay - firstDelay + lossRelativeDelay[index];
      const phase = angular * propagation + dispersionPhase(tangent);
      const groupDelay =
        propagation +
        (1 + tangentSquared) *
          ((realCount * realDelay) / (1 + (realDelay * tangent) ** 2) +
            (quadraticCount * linear * (1 + quadratic * tangentSquared)) /
              ((1 - quadratic * tangentSquared) ** 2 + (linear * tangent) ** 2));
      // One Newton step from the target estimates the fractional frequency error.
      // A higher norm keeps a few strongly detuned partials from hiding in the average.
      const pitchResidual = (phase - 2 * Math.PI * (index + 1)) / (angular * groupDelay);
      error += weights[index] * pitchResidual ** 8;
    }
    return error;
  };

  // Seed with the all-real delay that matches the quadratic phase-delay term at DC.
  // The independent quadratic coefficient lets the fit control higher phase curvature.
  const seedDelay = Math.min(
    availableDelay / sectionCount,
    Math.max(
      1,
      Math.cbrt((6 * loopDelay * inharmonicity) / (sectionCount * angularFrequencies[0] ** 2))
    )
  );
  let best = [seedDelay, 2 * seedDelay, seedDelay ** 2];
  let bestError = score(best);
  for (const linearScale of [0.8, 1.2, 2]) {
    for (const quadraticScale of [0.25, 0.45, 0.7, 1.25]) {
      let parameters = [seedDelay, linearScale * seedDelay, quadraticScale * seedDelay ** 2];
      let error = score(parameters);
      for (const step of [0.5, 0.2, 0.08, 0.03, 0.01, 0.004, 0.001]) {
        for (let sweep = 0; sweep < 24; sweep++) {
          const before = error;
          for (let parameter = 0; parameter < parameters.length; parameter++) {
            for (const direction of [-1, 1]) {
              const candidate = parameters.slice();
              candidate[parameter] *= Math.exp(step * direction);
              const candidateError = score(candidate);
              if (candidateError < error) {
                parameters = candidate;
                error = candidateError;
              }
            }
          }
          if (error === before) {
            break;
          }
        }
      }
      if (error < bestError) {
        best = parameters;
        bestError = error;
      }
    }
  }
  return Number.isFinite(bestError)
    ? new WidebandDispersion(sectionCount, best[0], best[1], best[2])
    : fallback();
}
