// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from './excitation';
import type {InstrumentVoice} from './instrument-voice';
import type {ModalModel} from '../modal-analysis/modal-model';
import {
  createInteractionStateLayout,
  createProfilePositions,
  INTERACTION_EXCITER_FIELD_COUNT,
  INTERACTION_EXCITER_KINDS,
  INTERACTION_FIELD as FIELD,
  type InteractionStateLayout,
  type InteractionStateOptions,
  type InteractionStateVoice
} from './interaction-state';
import {ModalBodyCoupling, type ModalBodyCouplingOptions} from './modal-body';
import {
  computePartialDecayRate,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  computeWaveImpedance,
  type StringPhysicalProperties
} from './string-physics';
import {
  computeLoopDelayCompensation,
  DelayLine,
  type DispersionFilter,
  designWidebandDispersion,
  designLossFilter,
  type OnePoleLossFilter,
  type ThiranAllpass
} from './waveguide-components';

const DEFAULT_SAMPLE_RATE = 48000;
const DEFAULT_PROFILE_POINT_COUNT = 32;
const OUTPUT_FLOOR = 1e-20;

/** Configuration for the fixed-end string waveguide. */
export interface WaveguideStringOptions {
  /** Samples per second. Defaults to 48000. */
  sampleRate?: number;
  /** Bridge-force finite-difference tap from the nut (0) to the bridge (1). Defaults to 0.95. */
  pickupPosition?: number;
  /** Number of equally spaced interior displacement taps. Defaults to 32. */
  profilePointCount?: number;
  /** Allpass dispersion order. Defaults to zero, four or eight as stiffness increases. */
  dispersionSectionCount?: number;
  /** Thiran tuner order, from one to three. Defaults to one. */
  tunerOrder?: number;
  /** Width of the pluck contact as a fraction of the string length. Defaults to 0.02. */
  pluckWidth?: number;
  /** Audio output units per newton of estimated bridge force. Defaults to 0.05, so a 5 N bridge force peaks near 0.25. */
  outputGain?: number;
  /** Replaces the rigid bridge with a two-way modal load. */
  bodyModel?: ModalBodyCouplingOptions;
}

/**
 * A two-rail displacement waveguide with sign-inverting reflections at the fixed nut and the
 * default rigid bridge.
 * The bridge also carries the loop loss, dispersion and exact first-partial phase compensation.
 * The rigid-bridge output is scaled bridge force (N). A coupled bridge defaults to
 * scaled body volume velocity (m³/s), with optional mixing of the original pickup.
 */
export class WaveguideString implements InteractionStateVoice {
  readonly sampleRate: number;
  readonly modeCount: number;
  /** Ideal flexible-string fundamental in Hz, computed from the physical tension and linear density. */
  readonly fundamental: number;
  /** Target frequency in Hz of the first stiff-string partial. */
  readonly firstPartialFrequency: number;
  /** Dimensionless stiffness coefficient of the physical string. */
  readonly inharmonicity: number;
  /** Coupled body mesh and modes, in the order used by InteractionState. */
  readonly bodyModel?: ModalModel;
  private readonly length: number;
  private readonly tension: number;
  private readonly linearDensity: number;
  private readonly rightRail: DelayLine;
  private readonly leftRail: DelayLine;
  private readonly railDelay: number;
  private readonly profileDelay: number;
  private readonly lastProfileTap: number;
  private readonly extraBridgeDelay: boolean;
  private readonly loss: OnePoleLossFilter;
  private readonly dispersion: DispersionFilter;
  private readonly tuner: ThiranAllpass;
  private readonly pluckWidth: number;
  private readonly pickupPosition: number;
  private readonly pickupRightDelay: number;
  private readonly pickupLeftDelay: number;
  private readonly bridgeScale: number;
  private readonly bridgeForceScale: number;
  private readonly bodyCoupling?: ModalBodyCoupling;
  private readonly impedance: number;
  private bridgeHistory = 0;
  private filteredBridgeDisplacement = 0;
  private interactionLayout?: InteractionStateLayout;
  private profileCells = new Uint32Array(0);
  private profileFractions = new Float64Array(0);
  private profileTapers = new Float64Array(0);
  private contactPosition = 0;
  private releaseDisplacement = 0;
  private interactionBridgeForce = 0;

  constructor(properties: StringPhysicalProperties, options: WaveguideStringOptions = {}) {
    this.sampleRate = options.sampleRate ?? DEFAULT_SAMPLE_RATE;
    this.modeCount = options.profilePointCount ?? DEFAULT_PROFILE_POINT_COUNT;
    this.pickupPosition = options.pickupPosition ?? 0.95;
    this.pluckWidth = options.pluckWidth ?? 0.02;
    const outputGain = options.outputGain ?? 0.05;
    const tunerOrder = options.tunerOrder ?? 1;
    if (
      !(this.pickupPosition >= 0 && this.pickupPosition <= 1) ||
      !(this.pluckWidth >= 0 && this.pluckWidth <= 1) ||
      !Number.isFinite(outputGain) ||
      !Number.isInteger(tunerOrder) ||
      tunerOrder < 1 ||
      tunerOrder > 3
    ) {
      throw new RangeError(
        'WaveguideString requires a normalized pickup and pluck width, finite gain and tuner order from one to three'
      );
    }
    validateStringVoice(properties, this.sampleRate, this.modeCount);
    this.length = properties.length;
    this.tension = properties.tension;
    this.linearDensity = properties.linearDensity;
    this.impedance = computeWaveImpedance(this.tension, this.linearDensity);
    this.bodyModel = options.bodyModel?.model;
    if (options.bodyModel) {
      this.bodyCoupling = new ModalBodyCoupling({
        ...options.bodyModel,
        sampleRate: this.sampleRate
      });
    }
    this.fundamental = computeStringFundamental(this.length, this.tension, this.linearDensity);
    this.inharmonicity = computeStiffStringInharmonicity(properties);
    this.firstPartialFrequency = computeStringPartialFrequency(
      this.fundamental,
      this.inharmonicity,
      1
    );
    this.loss = designStringLoss(properties, this.firstPartialFrequency, this.sampleRate);
    // The upper-band stiffness also depends on how many partials a given note has in band.
    const nominalBand = Math.min(5000, 0.45 * this.sampleRate);
    const upperBandStiffness = this.inharmonicity * (nominalBand / this.fundamental) ** 2;
    const defaultSectionCount = this.inharmonicity === 0 ? 0 : upperBandStiffness < 0.1 ? 4 : 8;
    const dispersionSections = options.dispersionSectionCount ?? defaultSectionCount;
    this.dispersion = designWidebandDispersion(
      this.fundamental,
      this.inharmonicity,
      this.sampleRate,
      dispersionSections,
      this.loss,
      tunerOrder
    );
    const tuning = computeLoopDelayCompensation(
      this.firstPartialFrequency,
      this.sampleRate,
      [
        this.loss.computePhaseDelay(this.firstPartialFrequency, this.sampleRate),
        this.dispersion.computePhaseDelay(this.firstPartialFrequency, this.sampleRate)
      ],
      tunerOrder
    );
    if (tuning.integerDelay < 2) {
      throw new RangeError(
        'WaveguideString loop must leave at least one integer sample for each rail'
      );
    }
    this.tuner = tuning.tuner;
    // Keep the two spatial grids identical. If the compensated integer count is odd, the
    // extra sample stays with the lumped bridge phase rather than shifting one rail's grid.
    this.railDelay = Math.floor(tuning.integerDelay / 2);
    this.extraBridgeDelay = tuning.integerDelay % 2 === 1;
    this.rightRail = new DelayLine(this.railDelay + 1);
    this.leftRail = new DelayLine(this.railDelay + 1);
    // On a nearly flexible string, bridge phase represents a short virtual extension of the
    // rail. Include it in the spatial scale so a pluck at a node stays at the correct wave
    // phase. The unrepresented strip is interpolated to the bridge. A dispersive
    // string has no common delay for all its partials, so use its actual rail grid.
    this.profileDelay =
      this.dispersion.sectionCount === 0
        ? this.sampleRate / (2 * this.firstPartialFrequency)
        : this.railDelay;
    // Interpolate the last half-cell to the endpoint. A rigid-bridge pickup in this cell
    // uses the resolved interior sample, since the extrapolated slope is constant there.
    this.lastProfileTap = Math.min(this.railDelay, this.profileDelay - 0.5);
    this.pickupRightDelay = Math.min(this.pickupPosition * this.profileDelay, this.lastProfileTap);
    this.pickupLeftDelay = this.railDelay - this.pickupRightDelay;
    // F = T ∂y/∂x. For an interior pickup, use the slope from the pickup's displacement to
    // zero at the bridge. At the bridge, incident and reflected waves contribute equal slopes,
    // so estimate the slope from the difference of consecutive incident samples.
    const distanceToBridge =
      this.pickupPosition === 1
        ? (2 * this.length * this.fundamental) / this.sampleRate
        : this.length * (1 - this.pickupRightDelay / this.profileDelay);
    this.bridgeScale =
      ((-outputGain * this.tension) / distanceToBridge) * (this.pickupPosition === 1 ? 2 : 1);
    this.bridgeForceScale =
      (-this.tension / distanceToBridge) * (this.pickupPosition === 1 ? 2 : 1);
  }

  /**
   * Applies a pluck or a velocity strike at position 0 < p < 1 from the nut. Pluck force is
   * in newtons. A pluck's duration in seconds overrides pluckWidth via contact width = c·duration/L.
   * Strikes specify peak local velocity in m/s, or force and contact duration to estimate momentum
   * transfer into the struck segment. The excitation is superposed on any existing waves.
   */
  excite(event: ExcitationEvent): void {
    const position = event.position;
    if (typeof position !== 'number' || !(position > 0 && position < 1)) {
      return;
    }
    if (event.kind === 'pluck') {
      this.excitePluck(position, event.force ?? 1, event.duration);
    } else if (event.kind === 'strike') {
      this.exciteStrike(
        position,
        event.velocity,
        event.force ?? 1,
        event.duration ?? 1 / this.sampleRate
      );
    }
  }

  private excitePluck(position: number, force: number, duration: number | undefined): void {
    if (!Number.isFinite(force) || (duration !== undefined && !Number.isFinite(duration))) {
      return;
    }
    const width = duration === undefined ? this.pluckWidth : duration * 2 * this.fundamental;
    const halfWidth = Math.min(position, 1 - position, Math.max(0, width / 2));
    // Static deflection under a transverse point force: y(p) = F·L·p(1−p)/T. With
    // zero initial velocity, the two counter-propagating waves each carry half of y.
    const peakDisplacement = (force * this.length * position * (1 - position)) / this.tension;
    const halfAmplitude =
      (0.5 * peakDisplacement) / computePluckShape(position, position, halfWidth);
    for (let tap = 0; tap <= this.railDelay; tap++) {
      const displacement =
        halfAmplitude * computePluckShape(tap / this.profileDelay, position, halfWidth);
      this.rightRail.addSample(tap, displacement);
      this.leftRail.addSample(this.railDelay - tap, displacement);
    }
    this.recordRelease(position, this.getDisplacement(position));
  }

  private exciteStrike(
    position: number,
    velocity: number | undefined,
    force: number,
    duration: number
  ): void {
    const waveSpeed = 2 * this.length * this.fundamental;
    const halfWidth = Math.min(
      position,
      1 - position,
      Math.max(0.02, (2 * this.fundamental) / this.sampleRate)
    );
    const peakVelocity =
      velocity ?? (force * duration) / (this.linearDensity * this.length * halfWidth);
    if (!Number.isFinite(peakVelocity)) {
      return;
    }
    // A raised-cosine velocity footprint has effective mass μ·L·halfWidth. The displacement
    // rails start with opposite integrals of that velocity: −∫v dx/(2c) on the right and
    // +∫v dx/(2c) on the left, from the traveling-wave form of the wave equation. Integrate
    // from the bridge so the displacement there agrees with the existing filter state.
    const scale = (peakVelocity * this.length) / (2 * waveSpeed);
    for (let tap = 0; tap <= this.railDelay; tap++) {
      const offset = tap / this.profileDelay - position;
      const displacement = scale * (halfWidth - integrateStrikeShape(offset, halfWidth));
      this.rightRail.addSample(tap, displacement);
      this.leftRail.addSample(this.railDelay - tap, -displacement);
    }
    this.recordRelease(position, 0);
  }

  /** Adds scaled bridge force (N) or body volume velocity (m³/s) in place. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const {
      rightRail,
      leftRail,
      railDelay,
      loss,
      dispersion,
      tuner,
      extraBridgeDelay,
      bodyCoupling
    } = this;
    const terminationTap = railDelay - 1;
    const bridgePickup = this.pickupPosition === 1;
    const renderPickup = !bodyCoupling || bodyCoupling.includeStringOutput;
    let slopeSample = 0;
    for (let frame = frameOffset, end = frameOffset + frameCount; frame < end; frame++) {
      const incidentBridge = rightRail.read(terminationTap);
      const incidentNut = leftRail.read(terminationTap);
      if (renderPickup) {
        slopeSample = bridgePickup
          ? incidentBridge - rightRail.read(railDelay)
          : rightRail.readInterpolated(this.pickupRightDelay) +
            leftRail.readInterpolated(this.pickupLeftDelay);
      }
      rightRail.write(-incidentNut);
      const filteredBridge = tuner.process(dispersion.process(loss.process(incidentBridge)));
      let sample = slopeSample * this.bridgeScale;
      if (bodyCoupling) {
        // Difference the filtered displacement to get interval velocity. For the odd
        // loop delay, keep the extra sample on the incident side of the scattering port.
        const incidentDisplacement = extraBridgeDelay ? -this.bridgeHistory : filteredBridge;
        bodyCoupling.scatter(
          (incidentDisplacement - this.filteredBridgeDisplacement) * this.sampleRate,
          this.impedance
        );
        this.filteredBridgeDisplacement = incidentDisplacement;
        // The exact ZOH bridge displacement integrates the scattered velocity without drift.
        leftRail.write(bodyCoupling.getBridgeDisplacement() - incidentDisplacement);
        sample += bodyCoupling.outputGain * bodyCoupling.radiatedVolumeVelocity;
      } else {
        leftRail.write(extraBridgeDelay ? this.bridgeHistory : -filteredBridge);
      }
      this.bridgeHistory = -filteredBridge;
      if (Math.abs(sample) >= OUTPUT_FLOOR) {
        output[frame] += sample;
      }
    }
    if (this.interactionLayout && frameCount > 0) {
      this.interactionBridgeForce = bodyCoupling
        ? bodyCoupling.bridgeForce
        : slopeSample * this.bridgeForceScale;
    }
  }

  /** Enables displacement (m) and velocity (m/s) capture from bridge to nut. */
  enableInteractionState(options: InteractionStateOptions = {}): InteractionStateLayout {
    const positions = createProfilePositions(options.profilePointCount ?? 33);
    this.profileCells = new Uint32Array(positions.length);
    this.profileFractions = new Float64Array(positions.length);
    this.profileTapers = new Float64Array(positions.length);
    for (let point = 1; point < positions.length - 1; point++) {
      const tap = (1 - positions[point]) * this.profileDelay;
      const resolvedTap = Math.min(tap, this.lastProfileTap);
      const cell = Math.min(Math.floor(resolvedTap), this.railDelay - 1);
      this.profileCells[point] = cell;
      this.profileFractions[point] = resolvedTap - cell;
      this.profileTapers[point] = (this.profileDelay - tap) / (this.profileDelay - resolvedTap);
    }
    this.interactionLayout = createInteractionStateLayout({
      exciterKind: 'pluck',
      displacementKind: 'string-profile',
      displacementCount: positions.length,
      profilePositions: positions,
      elementLength: this.length,
      bodyModeCount: this.bodyCoupling?.modeCount
    });
    return this.interactionLayout;
  }

  /** Writes the released pluck or strike, raw bridge force (N) and string motion in place. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    target.fill(0, offset, offset + INTERACTION_EXCITER_FIELD_COUNT);
    target[offset + FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf('pluck');
    target[offset + FIELD.CONTACT_POSITION] = this.contactPosition;
    target[offset + FIELD.CONTACT_POINT_X] = this.contactPosition * this.length;
    target[offset + FIELD.EXCITER_POSITION] = this.releaseDisplacement;
    target[offset + FIELD.BRIDGE_FORCE] = this.interactionBridgeForce;
    const contact = 1 - this.contactPosition;
    target[offset + FIELD.ELEMENT_DISPLACEMENT] = this.getDisplacement(contact);
    target[offset + FIELD.ELEMENT_VELOCITY] = this.computeTransverseVelocity(contact);
    const {
      rightRail,
      leftRail,
      railDelay,
      profileCells,
      profileFractions,
      profileTapers,
      bodyCoupling
    } = this;
    const displacementOffset = offset + layout.displacementOffset;
    const velocityOffset = offset + layout.velocityOffset;
    const lastPoint = layout.displacementCount - 1;
    const velocityScale = 2 * this.fundamental * this.profileDelay;
    const bridgeDisplacement = bodyCoupling?.getBridgeDisplacement() ?? 0;
    const bridgeVelocity = bodyCoupling?.getBridgeVelocity() ?? 0;
    target[displacementOffset] = bridgeDisplacement;
    target[displacementOffset + lastPoint] = 0;
    target[velocityOffset] = bridgeVelocity;
    target[velocityOffset + lastPoint] = 0;
    for (let point = 1; point < lastPoint; point++) {
      const right = profileCells[point];
      const left = railDelay - right;
      const rightStart = rightRail.read(right);
      const leftStart = leftRail.read(left);
      const rightSlope = rightRail.read(right + 1) - rightStart;
      const leftSlope = leftRail.read(left - 1) - leftStart;
      const taper = profileTapers[point];
      target[displacementOffset + point] =
        (rightStart + leftStart + profileFractions[point] * (rightSlope + leftSlope)) * taper +
        (1 - taper) * bridgeDisplacement;
      target[velocityOffset + point] =
        (leftSlope - rightSlope) * velocityScale * taper + (1 - taper) * bridgeVelocity;
    }
    if (bodyCoupling) {
      bodyCoupling.getModalDisplacements(target, offset + layout.bodyDisplacementOffset);
      bodyCoupling.getModalVelocities(target, offset + layout.bodyVelocityOffset);
    }
  }

  private recordRelease(position: number, displacement: number): void {
    // Both events are instantaneous transfers. The static force determines the initial
    // pluck shape, but there are no held-contact samples. Strikes share the pluck layout.
    this.contactPosition = 1 - position;
    this.releaseDisplacement = displacement;
    if (this.interactionLayout) {
      if (this.bodyCoupling) {
        this.interactionBridgeForce = this.bodyCoupling.bridgeForce;
        return;
      }
      const slopeSample =
        this.pickupPosition === 1
          ? this.rightRail.read(this.railDelay - 1) - this.rightRail.read(this.railDelay)
          : this.rightRail.readInterpolated(this.pickupRightDelay) +
            this.leftRail.readInterpolated(this.pickupLeftDelay);
      this.interactionBridgeForce = slopeSample * this.bridgeForceScale;
    }
  }

  private computeTransverseVelocity(position: number): number {
    if (position === 1 && this.bodyCoupling) {
      return this.bodyCoupling.getBridgeVelocity();
    }
    if (!(position > 0 && position < 1)) {
      return 0;
    }
    const tap = position * this.profileDelay;
    const resolvedTap = Math.min(tap, this.lastProfileTap);
    const right = Math.min(Math.floor(resolvedTap), this.railDelay - 1);
    const left = this.railDelay - right;
    // v = c(∂y_left/∂x − ∂y_right/∂x), with x increasing toward the bridge.
    // Each interpolated rail is linear in this cell. The unrepresented bridge strip
    // uses the same linear taper to zero as the displacement profile.
    const leftSlope = this.leftRail.read(left - 1) - this.leftRail.read(left);
    const rightSlope = this.rightRail.read(right + 1) - this.rightRail.read(right);
    const velocity =
      ((leftSlope - rightSlope) *
        (2 * this.fundamental * this.profileDelay) *
        (this.profileDelay - tap)) /
      (this.profileDelay - resolvedTap);
    return this.bodyCoupling && tap > resolvedTap
      ? velocity +
          ((tap - resolvedTap) / (this.profileDelay - resolvedTap)) *
            this.bodyCoupling.getBridgeVelocity()
      : velocity;
  }

  /** Returns the current displacement (m) at a normalized point measured from the nut. */
  getDisplacement(position: number): number {
    if (position === 1 && this.bodyCoupling) {
      return this.bodyCoupling.getBridgeDisplacement();
    }
    if (!(position > 0 && position < 1)) {
      return 0;
    }
    const tap = position * this.profileDelay;
    const resolvedTap = Math.min(tap, this.lastProfileTap);
    const displacement =
      this.rightRail.readInterpolated(resolvedTap) +
      this.leftRail.readInterpolated(this.railDelay - resolvedTap);
    const result = (displacement * (this.profileDelay - tap)) / (this.profileDelay - resolvedTap);
    return this.bodyCoupling && tap > resolvedTap
      ? result +
          ((tap - resolvedTap) / (this.profileDelay - resolvedTap)) *
            this.bodyCoupling.getBridgeDisplacement()
      : result;
  }

  /**
   * Writes the sum of both displacement rails at modeCount equally spaced interior points in
   * metres. For waveguide animation this sampled displacement profile is the analogue of modal
   * coordinates. The endpoints are omitted from the array.
   */
  getModalAmplitudes(target: Float32Array): void {
    for (let index = 0; index < this.modeCount; index++) {
      target[index] = this.getDisplacement((index + 1) / (this.modeCount + 1));
    }
  }

  /** Clears both rails and every bridge filter history. */
  reset(): void {
    this.rightRail.clear();
    this.leftRail.clear();
    this.loss.clear();
    this.dispersion.clear();
    this.tuner.clear();
    this.bodyCoupling?.reset();
    this.bridgeHistory = 0;
    this.filteredBridgeDisplacement = 0;
    this.contactPosition = 0;
    this.releaseDisplacement = 0;
    this.interactionBridgeForce = 0;
  }
}

function computePluckShape(point: number, position: number, halfWidth: number): number {
  const offset = point - position;
  if (offset <= -halfWidth) {
    return point / position;
  }
  if (offset >= halfWidth) {
    return (1 - point) / (1 - position);
  }
  // Convolve the triangular apex with a unit-area raised cosine. Integrating its positive
  // ramp analytically preserves both linear slopes and smoothly joins the rounded apex.
  const roundedRamp =
    (offset + halfWidth) ** 2 / (4 * halfWidth) -
    (halfWidth * (1 + Math.cos((Math.PI * offset) / halfWidth))) / (2 * Math.PI ** 2);
  return point / position - roundedRamp / (position * (1 - position));
}

function integrateStrikeShape(offset: number, halfWidth: number): number {
  if (offset <= -halfWidth) {
    return 0;
  }
  if (offset >= halfWidth) {
    return halfWidth;
  }
  return (
    0.5 * (offset + halfWidth + (halfWidth * Math.sin((Math.PI * offset) / halfWidth)) / Math.PI)
  );
}

/** Configuration for the extended Karplus–Strong plucked-string voice. */
export interface ExtendedKarplusStrongOptions {
  /** Samples per second. Defaults to 48000. */
  sampleRate?: number;
  /** Number of delay-line taps exposed for visualization. Defaults to 32. */
  profilePointCount?: number;
  /** Dimensionless pole of the pick-direction lowpass in [0, 1). Defaults to 0.75. */
  pickDirection?: number;
  /** Enables a force-dependent excitation lowpass. Defaults to true. */
  dynamicLevel?: boolean;
  /** Integer seed of the nonzero xorshift32 PRNG. Defaults to 1. */
  seed?: number;
  /** Output gain on the loop signal. Defaults to 1. */
  outputGain?: number;
}

/**
 * Jaffe & Smith's extended Karplus–Strong model. A seeded noise burst enters a compensated
 * single-delay string loop after pick-direction and optional dynamic-level lowpasses and a
 * pick-position comb. The loop loss uses the string's physical damping parameters.
 */
export class ExtendedKarplusStrong implements InstrumentVoice {
  readonly sampleRate: number;
  readonly modeCount: number;
  /** Target physical first-partial frequency in Hz. */
  readonly firstPartialFrequency: number;
  private readonly delay: DelayLine;
  private readonly delaySamples: number;
  private readonly period: number;
  private readonly burst: Float64Array;
  private readonly loss: OnePoleLossFilter;
  private readonly tuner: ThiranAllpass;
  private readonly pickDirection: number;
  private readonly dynamicLevel: boolean;
  private readonly seed: number;
  private readonly outputGain: number;
  private randomState: number;

  constructor(properties: StringPhysicalProperties, options: ExtendedKarplusStrongOptions = {}) {
    this.sampleRate = options.sampleRate ?? DEFAULT_SAMPLE_RATE;
    this.modeCount = options.profilePointCount ?? DEFAULT_PROFILE_POINT_COUNT;
    this.pickDirection = options.pickDirection ?? 0.75;
    this.dynamicLevel = options.dynamicLevel ?? true;
    const seed = options.seed ?? 1;
    this.seed = seed | 0;
    this.randomState = this.seed;
    this.outputGain = options.outputGain ?? 1;
    if (
      !(this.pickDirection >= 0 && this.pickDirection < 1) ||
      !Number.isInteger(seed) ||
      this.seed === 0 ||
      !Number.isFinite(this.outputGain)
    ) {
      throw new RangeError(
        'ExtendedKarplusStrong requires a pick-direction pole in [0, 1), a nonzero seed and finite gain'
      );
    }
    validateStringVoice(properties, this.sampleRate, this.modeCount);
    this.firstPartialFrequency = computeStringPartialFrequency(
      computeStringFundamental(properties.length, properties.tension, properties.linearDensity),
      computeStiffStringInharmonicity(properties),
      1
    );
    this.period = this.sampleRate / this.firstPartialFrequency;
    this.loss = designStringLoss(properties, this.firstPartialFrequency, this.sampleRate);
    const tuning = computeLoopDelayCompensation(
      this.firstPartialFrequency,
      this.sampleRate,
      this.loss.computePhaseDelay(this.firstPartialFrequency, this.sampleRate)
    );
    if (tuning.integerDelay < 1) {
      throw new RangeError(
        'ExtendedKarplusStrong loop must leave at least one integer delay sample'
      );
    }
    this.tuner = tuning.tuner;
    this.delaySamples = tuning.integerDelay;
    this.delay = new DelayLine(this.delaySamples);
    this.burst = new Float64Array(this.delaySamples);
  }

  /**
   * Adds a deterministic noise burst for a pluck at a normalized position from the nut.
   * Force in newtons scales excitation amplitude and, when enabled, opens the dynamic lowpass.
   */
  excite(event: ExcitationEvent): void {
    if (
      event.kind !== 'pluck' ||
      typeof event.position !== 'number' ||
      !(event.position > 0 && event.position < 1)
    ) {
      return;
    }
    const force = event.force ?? 1;
    if (!Number.isFinite(force) || force === 0) {
      return;
    }
    const dynamicPole = this.dynamicLevel ? 0.9 / (1 + Math.abs(force)) : 0;
    let pickSample = 0;
    let dynamicSample = 0;
    for (let index = 0; index < this.burst.length; index++) {
      let random = this.randomState;
      random ^= random << 13;
      random ^= random >>> 17;
      random ^= random << 5;
      this.randomState = random;
      const noise = (random >>> 0) / 2147483648 - 1;
      pickSample = (1 - this.pickDirection) * noise + this.pickDirection * pickSample;
      dynamicSample = (1 - dynamicPole) * pickSample + dynamicPole * dynamicSample;
      this.burst[index] = dynamicSample;
    }

    // The subtraction comb is 1 − z^(−pN), with N the pitch period. Wrap the burst when
    // loading it into the loop so the end of the delayed burst is included in the excitation.
    const pickDelay = (event.position * this.period) % this.burst.length;
    const integerDelay = Math.floor(pickDelay);
    const fractionalDelay = pickDelay - integerDelay;
    for (let index = 0; index < this.burst.length; index++) {
      const delayedIndex = (index - integerDelay + this.burst.length) % this.burst.length;
      const previousIndex = (delayedIndex + this.burst.length - 1) % this.burst.length;
      const delayed =
        this.burst[delayedIndex] +
        fractionalDelay * (this.burst[previousIndex] - this.burst[delayedIndex]);
      this.delay.addSample(this.burst.length - 1 - index, force * (this.burst[index] - delayed));
    }
  }

  /** Adds the delay-loop signal to the output, with no allocation at audio rate. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const {delay, loss, tuner, outputGain} = this;
    const tap = this.delaySamples - 1;
    for (let frame = frameOffset, end = frameOffset + frameCount; frame < end; frame++) {
      const sample = delay.read(tap);
      const scaled = outputGain * sample;
      if (Math.abs(scaled) >= OUTPUT_FLOOR) {
        output[frame] += scaled;
      }
      delay.write(tuner.process(loss.process(sample)));
    }
  }

  /** Writes an approximate displacement profile by sampling the single delay loop in audio units. */
  getModalAmplitudes(target: Float32Array): void {
    for (let index = 0; index < this.modeCount; index++) {
      target[index] = this.delay.readInterpolated(
        ((index + 1) * (this.delaySamples - 1)) / (this.modeCount + 1)
      );
    }
  }

  /** Clears the delay and filter histories and rewinds the noise generator to its original seed. */
  reset(): void {
    this.delay.clear();
    this.burst.fill(0);
    this.loss.clear();
    this.tuner.clear();
    this.randomState = this.seed;
  }
}

function validateStringVoice(
  properties: StringPhysicalProperties,
  sampleRate: number,
  profilePointCount: number
): void {
  const {length, tension, linearDensity, diameter, youngsModulus} = properties;
  if (
    ![length, tension, linearDensity, diameter, sampleRate].every(
      value => value > 0 && Number.isFinite(value)
    ) ||
    !(youngsModulus >= 0) ||
    !Number.isFinite(youngsModulus) ||
    !Number.isInteger(profilePointCount) ||
    profilePointCount < 1
  ) {
    throw new RangeError(
      'String voice requires positive finite dimensions, tension, density and sample rate, non-negative stiffness and a positive profile count'
    );
  }
}

function designStringLoss(
  properties: StringPhysicalProperties,
  firstPartial: number,
  sampleRate: number
): OnePoleLossFilter {
  const highFrequency = Math.min(
    sampleRate * 0.49,
    Math.max(Math.min(4000, sampleRate / 4), firstPartial * 1.25)
  );
  return designLossFilter(
    firstPartial,
    sampleRate,
    computePartialDecayRate(properties, firstPartial),
    computePartialDecayRate(properties, highFrequency),
    highFrequency
  );
}
