// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ModalModel} from '../modal-analysis/modal-model';
import type {ExcitationEvent} from './excitation';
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
  type DispersionAllpassCascade,
  designDispersionFilter,
  designLossFilter,
  type OnePoleLossFilter,
  type ThiranAllpass
} from './waveguide-components';

const DEFAULT_BOW_POSITION = 0.1;
const DEFAULT_BOW_VELOCITY = 0.2;
const MINIMUM_BOW_POSITION = 0.04;
const MAXIMUM_BOW_POSITION = 0.25;
const STATE_FLOOR = 1e-20;
const OUTPUT_FLOOR = 1e-30;

// An isothermal, velocity-weakening approximation to rosined contact. Smith & Woodhouse
// (2000), The tribology of rosin, describes the underlying temperature-dependent friction.
const STATIC_FRICTION = 0.8;
const DYNAMIC_FRICTION = 0.3;
const FRICTION_CONTRAST = STATIC_FRICTION - DYNAMIC_FRICTION;
const FRICTION_SPEED = 0.2;

/** Construction options for a bowed string, with bow position measured from the bridge. */
export interface BowedStringOptions {
  /** Render sample rate in Hz. Defaults to 48000. */
  sampleRate?: number;
  /** Number of equally spaced interior displacement samples. Defaults to 32. */
  profilePointCount?: number;
  /** Bow position as a fraction of speaking length in [0.04, 0.25]. Defaults to 0.1. */
  bowPosition?: number;
  /** Signed default bow velocity in m/s. Defaults to 0.2. */
  bowVelocity?: number;
  /** Default normal force in newtons. Defaults to the geometric mean of the Schelleng limits. */
  bowForce?: number;
  /** Number of dispersion allpass sections. Defaults to 0 for the flexible bowed-string model. */
  dispersionSectionCount?: number;
  /** Adds a radiating body response. Directly constructed strings default to raw bridge force. */
  body?: 'violin' | 'cello' | false;
  /** Independent two-way modal load. Its volume velocity is the default coupled output. */
  bodyModel?: ModalBodyCouplingOptions;
}

/**
 * Estimates the Schelleng normal-force limits in N for normalized bridge distance beta and signed
 * bow velocity in m/s. Approximate the lossy bridge by a real resistance R at the flexible
 * fundamental f₀. With r = exp(−σ(f₀)/f₀), its velocity reflection is −r = (Z−R)/(Z+R),
 * yielding R = Z(1+r)/(1−r). This lumps string losses into the bridge and ignores reactive loading,
 * so the limits are estimates of the steady Helmholtz regime (Schelleng, JASA 53, 1973).
 */
export function computeSchellengForceLimits(
  properties: StringPhysicalProperties,
  beta: number,
  bowVelocity: number
): {minimumForce: number; maximumForce: number} {
  if (
    !(beta >= MINIMUM_BOW_POSITION && beta <= MAXIMUM_BOW_POSITION) ||
    !Number.isFinite(bowVelocity)
  ) {
    throw new RangeError(
      'BowedString requires bow position in [0.04, 0.25] and finite bow velocity'
    );
  }
  const impedance = computeWaveImpedance(properties.tension, properties.linearDensity);
  const fundamental = computeStringFundamental(
    properties.length,
    properties.tension,
    properties.linearDensity
  );
  const logRetention = -computePartialDecayRate(properties, fundamental) / fundamental;
  const reciprocalResistance =
    -Math.expm1(logRetention) / (impedance * (1 + Math.exp(logRetention)));
  const speed = Math.abs(bowVelocity);
  return {
    minimumForce:
      (impedance ** 2 * speed * reciprocalResistance) / (2 * beta ** 2 * FRICTION_CONTRAST),
    maximumForce: (2 * impedance * speed) / (beta * FRICTION_CONTRAST)
  };
}

class VelocityRail extends DelayLine {
  readonly displacement: DelayLine;
  private integral = 0;

  constructor(
    capacity: number,
    private readonly timestep: number,
    private readonly leak: number
  ) {
    super(capacity);
    this.displacement = new DelayLine(capacity);
  }

  override write(velocity: number): void {
    super.write(velocity);
    const integral = this.integral * this.leak + velocity * this.timestep;
    this.integral = Math.abs(integral) < STATE_FLOOR ? 0 : integral;
    this.displacement.write(this.integral);
  }

  override clear(): void {
    super.clear();
    this.displacement.clear();
    this.integral = 0;
  }

  addInitialState(tap: number, velocity: number, displacement: number): void {
    this.addSample(tap, velocity);
    this.displacement.addSample(tap, displacement);
    if (tap === 0) {
      this.integral = this.displacement.read(0);
    }
  }
}

/**
 * A bowed velocity-wave string with the scattering junction of McIntyre, Schumacher & Woodhouse
 * (JASA 74, 1983) and Smith (ICMC 1986). Wave velocities are in m/s and raw output is bridge force
 * in N. The nut and rigid bridge invert velocity; lumped bridge loss, stiffness and tuning close
 * the period. A modal bridge radiates scaled volume velocity (m³/s), optionally mixed with the
 * legacy output selected by body.
 */
export class BowedString implements InteractionStateVoice {
  /** Render sample rate in Hz. */
  readonly sampleRate: number;
  /** Number of interior displacement taps. */
  readonly modeCount: number;
  /** Flexible fundamental calculated from the physical properties, in Hz. */
  readonly fundamental: number;
  /** Target loop frequency in Hz, including stiffness when enabled. */
  readonly firstPartialFrequency: number;
  /** Default bow force in newtons for the initial position and velocity. */
  readonly defaultBowForce: number;
  /** Coupled body mesh and modes, in the order used by InteractionState. */
  readonly bodyModel?: ModalModel;

  private readonly properties: StringPhysicalProperties;
  private readonly impedance: number;
  private readonly period: number;
  private readonly initialPosition: number;
  private readonly defaultBowVelocity: number;
  private readonly explicitBowForce?: number;
  private readonly forceAttack: number;
  private readonly velocityAttack: number;
  private readonly release: number;
  private readonly towardBridge: VelocityRail;
  private readonly fromBridge: VelocityRail;
  private readonly towardNut: VelocityRail;
  private readonly fromNut: VelocityRail;
  private readonly loss: OnePoleLossFilter;
  private readonly dispersion: DispersionAllpassCascade;
  private readonly bridgePhaseDelay: number;
  private readonly body: BodyResonators | null;
  private readonly bodyCoupling?: ModalBodyCoupling;
  private tuner: ThiranAllpass;
  private bowPosition = 0;
  private towardBridgeDelay = 0;
  private fromBridgeDelay = 0;
  private nutDelay = 0;
  private targetVelocity = 0;
  private targetForce = 0;
  private velocity = 0;
  private force = 0;
  private strokeFrames = 0;
  private junctionVelocity = 0;
  private slipVelocity = 0;
  private sticking = false;
  private interactionLayout?: InteractionStateLayout;
  private bowTravel = 0;
  private interactionPluckPosition = 0;
  private releaseDisplacement = 0;
  private interactionBridgeForce = 0;
  private tangentialForce = 0;
  private peakNormalForce = 0;
  private interactionFrames = 0;
  private interactionContactFrames = 0;

  /** Creates a voice from length and core diameter (m), tension (N) and linear density (kg/m). */
  constructor(properties: StringPhysicalProperties, options: BowedStringOptions = {}) {
    this.properties = {...properties};
    this.sampleRate = options.sampleRate ?? 48000;
    this.modeCount = options.profilePointCount ?? 32;
    this.initialPosition = options.bowPosition ?? DEFAULT_BOW_POSITION;
    this.defaultBowVelocity = options.bowVelocity ?? DEFAULT_BOW_VELOCITY;
    this.explicitBowForce = options.bowForce;
    if (
      ![
        properties.length,
        properties.tension,
        properties.linearDensity,
        properties.diameter,
        this.sampleRate
      ].every(value => value > 0 && Number.isFinite(value)) ||
      ![
        properties.youngsModulus,
        properties.frequencyIndependentDecayRate,
        properties.frequencyDependentDecayCoefficient
      ].every(value => value >= 0 && Number.isFinite(value)) ||
      !Number.isSafeInteger(this.modeCount) ||
      this.modeCount < 1 ||
      (this.explicitBowForce !== undefined &&
        !(this.explicitBowForce >= 0 && Number.isFinite(this.explicitBowForce)))
    ) {
      throw new RangeError(
        'BowedString requires positive physical dimensions and sample rate, non-negative stiffness, losses and bow force, and a positive profile point count'
      );
    }

    this.impedance = computeWaveImpedance(properties.tension, properties.linearDensity);
    this.fundamental = computeStringFundamental(
      properties.length,
      properties.tension,
      properties.linearDensity
    );
    const sectionCount = options.dispersionSectionCount ?? 0;
    const inharmonicity = sectionCount ? computeStiffStringInharmonicity(properties) : 0;
    this.firstPartialFrequency = computeStringPartialFrequency(this.fundamental, inharmonicity, 1);
    this.period = this.sampleRate / this.firstPartialFrequency;
    this.defaultBowForce = this.resolveBowForce(this.initialPosition, this.defaultBowVelocity);
    const highFrequency = Math.min(
      this.sampleRate * 0.49,
      Math.max(Math.min(4000, this.sampleRate / 4), this.firstPartialFrequency * 1.25)
    );
    this.loss = designLossFilter(
      this.firstPartialFrequency,
      this.sampleRate,
      computePartialDecayRate(properties, this.firstPartialFrequency),
      computePartialDecayRate(properties, highFrequency),
      highFrequency
    );
    this.dispersion = designDispersionFilter(
      this.fundamental,
      inharmonicity,
      this.sampleRate,
      sectionCount,
      8,
      [this.loss]
    );
    this.bridgePhaseDelay =
      this.loss.computePhaseDelay(this.firstPartialFrequency, this.sampleRate) +
      this.dispersion.computePhaseDelay(this.firstPartialFrequency, this.sampleRate);
    this.tuner = this.configureBowPosition(this.initialPosition);

    // 10–90% times are 44 ms for force and 31 ms for velocity. The bow begins moving
    // while the normal force is still building. Both controls release over about 66 ms.
    this.forceAttack = -Math.expm1(-1 / (0.02 * this.sampleRate));
    this.velocityAttack = -Math.expm1(-1 / (0.014 * this.sampleRate));
    this.release = -Math.expm1(-1 / (0.03 * this.sampleRate));
    const timestep = 1 / this.sampleRate;
    const leak = Math.exp((-2 * Math.PI * 5) / this.sampleRate);
    const bridgeCapacity = Math.ceil((this.period * MAXIMUM_BOW_POSITION) / 2) + 2;
    const nutCapacity = Math.ceil((this.period * (1 - MINIMUM_BOW_POSITION)) / 2) + 2;
    this.towardBridge = new VelocityRail(bridgeCapacity, timestep, leak);
    this.fromBridge = new VelocityRail(bridgeCapacity, timestep, leak);
    this.towardNut = new VelocityRail(nutCapacity, timestep, leak);
    this.fromNut = new VelocityRail(nutCapacity, timestep, leak);
    this.body = options.body ? new BodyResonators(this.sampleRate, options.body) : null;
    this.bodyModel = options.bodyModel?.model;
    if (options.bodyModel) {
      this.bodyCoupling = new ModalBodyCoupling({
        ...options.bodyModel,
        sampleRate: this.sampleRate
      });
    }
  }

  /** Most recent transverse string velocity at the bow, in m/s. */
  get bowPointVelocity(): number {
    return this.junctionVelocity;
  }

  /** Whether the junction was sticking to the bow on the most recent audio sample. */
  get isBowSticking(): boolean {
    return this.sticking;
  }

  /**
   * Starts a stroke or updates a continuing stroke, without clearing the string. Position is
   * measured from the bridge, velocity in m/s, pressure in N, duration in seconds (omitted
   * sustains until another bow event). Zero duration or pressure releases the bow. A pluck lifts
   * the bow and adds the initial triangular displacement from a force in N applied at a
   * fractional position measured from the nut, as in WaveguideString.
   */
  excite(event: ExcitationEvent): void {
    if (typeof event.position !== 'number') {
      return;
    }
    if (event.kind === 'pluck') {
      this.pluckString(1 - event.position, event.force ?? 1);
      return;
    }
    if (event.kind !== 'bow') {
      return;
    }
    const position = event.position;
    const velocity = event.velocity ?? this.defaultBowVelocity;
    const duration = event.duration ?? Infinity;
    if (
      !(position >= MINIMUM_BOW_POSITION && position <= MAXIMUM_BOW_POSITION) ||
      !Number.isFinite(velocity) ||
      !(duration >= 0)
    ) {
      return;
    }
    const force = event.pressure ?? this.resolveBowForce(position, velocity);
    if (!(force >= 0 && Number.isFinite(force))) {
      return;
    }
    if (position !== this.bowPosition) {
      this.tuner = this.configureBowPosition(position);
    }
    if (this.targetForce === 0 && force > 0 && duration > 0) {
      this.bowTravel = 0;
    }
    this.interactionPluckPosition = 0;
    this.targetVelocity = velocity;
    this.targetForce = force;
    this.strokeFrames = Math.round(duration * this.sampleRate);
    if (force === 0 || this.strokeFrames === 0) {
      this.endStroke();
    }
  }

  /** Adds the bridge pickup (N), legacy body filter or modal volume velocity (m³/s) in place. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const {
      towardBridge,
      fromBridge,
      towardNut,
      fromNut,
      loss,
      dispersion,
      tuner,
      body,
      bodyCoupling
    } = this;
    const renderPickup = !bodyCoupling || bodyCoupling.includeStringOutput;
    const bridgeTap = this.towardBridgeDelay - 1;
    const returnTap = this.fromBridgeDelay - 1;
    const nutTap = this.nutDelay - 1;
    const forceToVelocity = 0.5 / this.impedance;
    const capture = this.interactionLayout !== undefined;
    const trackBow = capture && this.interactionPluckPosition === 0;
    let bridgeForce = 0;
    let addedVelocity = 0;
    let travel = this.bowTravel;
    let peakForce = this.peakNormalForce;
    let contactFrames = 0;
    for (let frame = frameOffset, end = frameOffset + frameCount; frame < end; frame++) {
      const incidentBridge = towardBridge.read(bridgeTap);
      const incidentNut = towardNut.readInterpolated(nutTap);
      const incomingBridge = fromBridge.read(returnTap);
      const incomingNut = fromNut.readInterpolated(nutTap);
      const freeVelocity = incomingBridge + incomingNut;
      const engaged = this.targetForce > 0;
      const velocity =
        this.velocity +
        (engaged ? this.velocityAttack : this.release) * (this.targetVelocity - this.velocity);
      const force =
        this.force + (engaged ? this.forceAttack : this.release) * (this.targetForce - this.force);
      this.velocity = Math.abs(velocity) < STATE_FLOOR ? 0 : velocity;
      this.force = force < STATE_FLOOR ? 0 : force;

      addedVelocity = this.scatterBow(this.velocity - freeVelocity, this.force * forceToVelocity);
      this.junctionVelocity = freeVelocity + addedVelocity;
      towardBridge.write(incomingNut + addedVelocity);
      towardNut.write(incomingBridge + addedVelocity);
      fromNut.write(-incidentNut);
      const filteredBridge = tuner.process(dispersion.process(loss.process(incidentBridge)));
      const reflectedBridge = bodyCoupling
        ? bodyCoupling.scatter(filteredBridge, this.impedance)
        : -filteredBridge;
      fromBridge.write(reflectedBridge);
      // With positive x from the nut toward the bridge, T·dy/dx is −Z times the sum
      // of the two slope-oriented velocity waves (incident, −reflected). The velocity
      // waves themselves add to the transverse bridge velocity and cancel at a rigid end.
      bridgeForce = -this.impedance * (incidentBridge - reflectedBridge);
      let sample = renderPickup ? (body ? body.process(bridgeForce) : bridgeForce) : 0;
      if (bodyCoupling) {
        sample += bodyCoupling.outputGain * bodyCoupling.radiatedVolumeVelocity;
      }
      if (Math.abs(sample) >= OUTPUT_FLOOR) {
        output[frame] += sample;
      }
      if (trackBow) {
        travel += this.velocity;
        peakForce = Math.max(peakForce, this.force);
        contactFrames += Number(this.force > 0);
      }

      if (this.strokeFrames > 0 && --this.strokeFrames === 0) {
        this.endStroke();
      }
    }
    if (capture && frameCount > 0) {
      this.bowTravel = travel;
      this.peakNormalForce = peakForce;
      this.interactionContactFrames += contactFrames;
      this.interactionFrames += frameCount;
      this.interactionBridgeForce = bodyCoupling ? bodyCoupling.bridgeForce : bridgeForce;
      // The friction force launches equal increments into the two outgoing
      // velocity waves. Each propagating string segment presents impedance Z.
      this.tangentialForce = 2 * this.impedance * addedVelocity;
    }
  }

  /** Enables bridge-to-nut displacement (m), velocity (m/s) and bow-force (N) capture. */
  enableInteractionState(options: InteractionStateOptions = {}): InteractionStateLayout {
    const positions = createProfilePositions(options.profilePointCount ?? 33);
    this.interactionLayout = createInteractionStateLayout({
      exciterKind: 'bow',
      displacementKind: 'string-profile',
      displacementCount: positions.length,
      profilePositions: positions,
      elementLength: this.properties.length,
      bodyModeCount: this.bodyCoupling?.modeCount
    });
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
    return this.interactionLayout;
  }

  /** Writes the friction solve or most recent pluck release, raw bridge force (N) and string motion. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    target.fill(0, offset, offset + INTERACTION_EXCITER_FIELD_COUNT);
    target[offset + FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf('bow');
    const plucked = this.interactionPluckPosition > 0;
    const position = plucked ? this.interactionPluckPosition : this.bowPosition;
    target[offset + FIELD.CONTACT_POSITION] = position;
    target[offset + FIELD.CONTACT_POINT_X] = position * this.properties.length;
    target[offset + FIELD.BRIDGE_FORCE] = this.interactionBridgeForce;
    // The independent leaky integrals can retain different boundary offsets after
    // bridge filtering. Remove the affine drift against the physical endpoints.
    // The interior velocity profile reads the actual velocity waves.
    const {bodyCoupling} = this;
    const bridgeDisplacement = bodyCoupling?.getBridgeDisplacement() ?? 0;
    const bridge = this.sampleRailPair(0, true);
    const nut = this.sampleRailPair(1, true);
    const elementVelocity = plucked ? this.sampleRailPair(position, false) : this.junctionVelocity;
    target[offset + FIELD.ELEMENT_DISPLACEMENT] =
      this.sampleRailPair(position, true) -
      (bridge + (nut - bridge) * position) +
      bridgeDisplacement * (1 - position);
    target[offset + FIELD.ELEMENT_VELOCITY] = elementVelocity;
    if (this.interactionFrames > 0) {
      target[offset + FIELD.CONTACT_FRACTION] =
        this.interactionContactFrames / this.interactionFrames;
    }
    target[offset + FIELD.PEAK_NORMAL_FORCE] = this.peakNormalForce;
    if (plucked) {
      // A finger release retains the fixed bow layout and contributes no held samples.
      target[offset + FIELD.EXCITER_POSITION] = this.releaseDisplacement;
    } else {
      target[offset + FIELD.CONTACT] = Number(this.force > 0);
      target[offset + FIELD.EXCITER_POSITION] = this.bowTravel / this.sampleRate;
      target[offset + FIELD.EXCITER_VELOCITY] = this.velocity;
      target[offset + FIELD.NORMAL_FORCE] = this.force;
      target[offset + FIELD.TANGENTIAL_FORCE] = this.tangentialForce;
      target[offset + FIELD.RELATIVE_VELOCITY] = this.velocity - elementVelocity;
      target[offset + FIELD.STICKING] = Number(this.sticking);
    }
    const displacementOffset = offset + layout.displacementOffset;
    const velocityOffset = offset + layout.velocityOffset;
    const lastPoint = layout.displacementCount - 1;
    target[displacementOffset] = bridgeDisplacement;
    target[displacementOffset + lastPoint] = 0;
    target[velocityOffset] = bodyCoupling?.getBridgeVelocity() ?? 0;
    target[velocityOffset + lastPoint] = 0;
    for (let point = 1; point < lastPoint; point++) {
      const fraction = layout.profilePositions[point];
      target[displacementOffset + point] =
        this.sampleRailPair(fraction, true) -
        (bridge + (nut - bridge) * fraction) +
        bridgeDisplacement * (1 - fraction);
      target[velocityOffset + point] = this.sampleRailPair(fraction, false);
    }
    if (bodyCoupling) {
      bodyCoupling.getModalDisplacements(target, offset + layout.bodyDisplacementOffset);
      bodyCoupling.getModalVelocities(target, offset + layout.bodyVelocityOffset);
    }
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }

  /**
   * Writes interior transverse displacement samples in metres, ordered from bridge to nut.
   * Each stored rail has a leaky temporal antiderivative (5 Hz pole) of its velocity wave.
   * Summing the two displaced taps recovers the profile while suppressing DC drift. Subtract
   * the affine drift against the fixed nut and the physical bridge displacement.
   */
  getModalAmplitudes(target: Float32Array): void {
    const bridge =
      this.towardBridge.displacement.read(this.towardBridgeDelay) +
      this.fromBridge.displacement.read(0);
    const nut =
      this.towardNut.displacement.readInterpolated(this.nutDelay) +
      this.fromNut.displacement.read(0);
    const bridgeDisplacement = this.bodyCoupling?.getBridgeDisplacement() ?? 0;
    for (let index = 0; index < this.modeCount; index++) {
      const position = (index + 1) / (this.modeCount + 1);
      const displacement = this.sampleRailPair(position, true);
      const result =
        displacement - (bridge + (nut - bridge) * position) + bridgeDisplacement * (1 - position);
      target[index] = Math.abs(result) < OUTPUT_FLOOR ? 0 : result;
    }
  }

  private sampleRailPair(position: number, displacement: boolean): number {
    if (position < this.bowPosition) {
      const proportion = position / this.bowPosition;
      const outgoing = displacement ? this.towardBridge.displacement : this.towardBridge;
      const incoming = displacement ? this.fromBridge.displacement : this.fromBridge;
      return (
        outgoing.readInterpolated((1 - proportion) * this.towardBridgeDelay) +
        incoming.readInterpolated(proportion * this.fromBridgeDelay)
      );
    }
    const proportion = (position - this.bowPosition) / (1 - this.bowPosition);
    const outgoing = displacement ? this.towardNut.displacement : this.towardNut;
    const incoming = displacement ? this.fromNut.displacement : this.fromNut;
    return (
      outgoing.readInterpolated(proportion * this.nutDelay) +
      incoming.readInterpolated((1 - proportion) * this.nutDelay)
    );
  }

  /** Clears all traveling waves, contact controls, displacement and body histories. */
  reset(): void {
    this.towardBridge.clear();
    this.fromBridge.clear();
    this.towardNut.clear();
    this.fromNut.clear();
    this.loss.clear();
    this.dispersion.clear();
    if (this.bowPosition !== this.initialPosition) {
      this.tuner = this.configureBowPosition(this.initialPosition);
    }
    this.tuner.clear();
    this.body?.clear();
    this.bodyCoupling?.reset();
    this.endStroke();
    this.velocity = 0;
    this.force = 0;
    this.junctionVelocity = 0;
    this.slipVelocity = 0;
    this.sticking = false;
    this.bowTravel = 0;
    this.interactionPluckPosition = 0;
    this.releaseDisplacement = 0;
    this.interactionBridgeForce = 0;
    this.tangentialForce = 0;
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }

  private resolveBowForce(position: number, velocity: number): number {
    const {minimumForce, maximumForce} = computeSchellengForceLimits(
      this.properties,
      position,
      velocity
    );
    return this.explicitBowForce ?? Math.sqrt(minimumForce * maximumForce);
  }

  private endStroke(): void {
    this.strokeFrames = 0;
    this.targetVelocity = 0;
    this.targetForce = 0;
  }

  private pluckString(position: number, force: number): void {
    if (!(position > 0 && position < 1) || !Number.isFinite(force) || force === 0) {
      return;
    }
    this.endStroke();
    const {length, tension} = this.properties;
    const halfHeight = (force * length * position * (1 - position)) / (2 * tension);
    const bow = this.bowPosition;
    this.loadPluck(this.towardBridge, this.towardBridgeDelay, bow, 0, position, halfHeight);
    this.loadPluck(this.fromBridge, this.fromBridgeDelay, 0, bow, position, halfHeight);
    this.loadPluck(this.towardNut, this.nutDelay, bow, 1, position, halfHeight);
    this.loadPluck(this.fromNut, this.nutDelay, 1, bow, position, halfHeight);
    this.interactionPluckPosition = position;
    if (this.interactionLayout) {
      const bridge = this.sampleRailPair(0, true);
      const nut = this.sampleRailPair(1, true);
      this.releaseDisplacement =
        this.sampleRailPair(position, true) -
        (bridge + (nut - bridge) * position) +
        (this.bodyCoupling?.getBridgeDisplacement() ?? 0) * (1 - position);
    }
  }

  private loadPluck(
    rail: VelocityRail,
    delay: number,
    launch: number,
    arrival: number,
    position: number,
    halfHeight: number
  ): void {
    const step = (arrival - launch) / delay;
    for (let tap = 0; tap <= Math.ceil(delay); tap++) {
      const point = launch + tap * step;
      const displacement = halfHeight * computePluckShape(point, position);
      // Each direction receives half of the static triangle. A tap at a fixed point sees
      // successively younger samples; its centred time derivative gives the traveling
      // velocity, with opposing velocities cancelling in the initial string.
      const velocity =
        halfHeight *
        this.sampleRate *
        (computePluckShape(point - step / 2, position) -
          computePluckShape(point + step / 2, position));
      rail.addInitialState(tap, velocity, displacement);
    }
  }

  private configureBowPosition(position: number): ThiranAllpass {
    // Reserve one sample per bridge rail and room for the Thiran tuner when the short
    // segment is close to the sampling limit. Otherwise the nut round trip is (1−β)P.
    const nutDelay = Math.min(
      ((1 - position) * this.period) / 2,
      (this.period - this.bridgePhaseDelay - 3) / 2
    );
    if (nutDelay < 1) {
      throw new RangeError(
        'BowedString loop must leave at least one sample for each traveling wave'
      );
    }
    const integer = Math.floor(nutDelay);
    const fraction = nutDelay - integer;
    const angle = (2 * Math.PI) / this.period;
    const nutPhaseDelay =
      integer +
      Math.atan2(fraction * Math.sin(angle), 1 - fraction + fraction * Math.cos(angle)) / angle;
    const otherDelay = this.bridgePhaseDelay + 2 * nutPhaseDelay;
    // Prefer a flatter bridge group delay when order three still leaves two integer samples.
    const order = this.period - otherDelay >= 4.5 ? 3 : 1;
    const tuning = computeLoopDelayCompensation(
      this.firstPartialFrequency,
      this.sampleRate,
      otherDelay,
      order
    );
    if (tuning.integerDelay < 2) {
      throw new RangeError('BowedString loop must leave at least one sample for each bridge rail');
    }
    this.towardBridgeDelay = Math.floor(tuning.integerDelay / 2);
    this.fromBridgeDelay = tuning.integerDelay - this.towardBridgeDelay;
    this.nutDelay = nutDelay;
    this.bowPosition = position;
    return tuning.tuner;
  }

  private scatterBow(freeSlip: number, forceToVelocity: number): number {
    if (forceToVelocity === 0) {
      this.sticking = false;
      this.slipVelocity = 0;
      return 0;
    }
    const speed = Math.abs(freeSlip);
    const staticLimit = STATIC_FRICTION * forceToVelocity;
    const canStick = speed <= staticLimit;
    if (canStick && this.slipVelocity * freeSlip <= 0) {
      this.sticking = true;
      this.slipVelocity = 0;
      return freeSlip;
    }
    // For s = |v_bow−v|, (s + v₀)(s + F μ_d/(2Z) − |v_bow−v_h|)
    // + F (μ_s−μ_d) v₀/(2Z) = 0. The larger root is the stable sliding branch.
    // Following it while it exists with the same slip direction gives hysteresis when
    // sticking and sliding coexist. Its smaller companion has negative slope in the
    // load-line map |v_bow−v_h|(s) and is unstable.
    const linear = FRICTION_SPEED + DYNAMIC_FRICTION * forceToVelocity - speed;
    const constant = FRICTION_SPEED * (staticLimit - speed);
    const discriminant = linear * linear - 4 * constant;
    if (canStick && (linear >= 0 || discriminant < 0)) {
      this.sticking = true;
      this.slipVelocity = 0;
      return freeSlip;
    }
    this.sticking = false;
    const sign = Math.sign(freeSlip);
    const root = Math.sqrt(discriminant);
    const slip = linear > 0 ? (-2 * constant) / (root + linear) : (root - linear) / 2;
    this.slipVelocity = sign * slip;
    return (
      sign *
      forceToVelocity *
      (DYNAMIC_FRICTION + (FRICTION_CONTRAST * FRICTION_SPEED) / (FRICTION_SPEED + slip))
    );
  }
}

function computePluckShape(point: number, position: number): number {
  return Math.min(point / position, (1 - point) / (1 - position));
}

// Nominal violin signature modes (A0, CBR, B1−, B1+) and a broad bridge hill, based on
// Woodhouse, Euphonics §5.3, and Bissinger (JASA 2008). Fitted here as damped modes with
// illustrative radiation weights and bandwidths. The cello moves the air and corpus
// modes down and has two bridge hills. The bank models radiation after the bridge pickup.
const VIOLIN_BODY = [
  [275, 24, 0.75],
  [400, 30, 0.16],
  [460, 36, 0.8],
  [540, 45, 0.9],
  [2400, 1100, 0.45]
];
const CELLO_BODY = [
  [105, 15, 0.8],
  [175, 22, 0.16],
  [220, 30, 0.75],
  [290, 38, 0.9],
  [1000, 650, 0.35],
  [2100, 850, 0.35]
];

class BodyResonators {
  private readonly feedback: Float64Array;
  private readonly radiusSquared: Float64Array;
  private readonly gains: Float64Array;
  private readonly previous: Float64Array;
  private readonly older: Float64Array;
  private previousForce = 0;

  constructor(sampleRate: number, body: 'violin' | 'cello') {
    const modes = (body === 'cello' ? CELLO_BODY : VIOLIN_BODY).filter(
      ([frequency]) => frequency < 0.45 * sampleRate
    );
    this.feedback = new Float64Array(modes.length);
    this.radiusSquared = new Float64Array(modes.length);
    this.gains = new Float64Array(modes.length);
    this.previous = new Float64Array(modes.length);
    this.older = new Float64Array(modes.length);
    for (let mode = 0; mode < modes.length; mode++) {
      const [frequency, bandwidth, weight] = modes[mode];
      const radius = Math.exp((-Math.PI * bandwidth) / sampleRate);
      this.feedback[mode] = 2 * radius * Math.cos((2 * Math.PI * frequency) / sampleRate);
      this.radiusSquared[mode] = radius ** 2;
      this.gains[mode] = weight * (1 - radius);
    }
  }

  process(force: number): number {
    // A first difference on the input gives a DC zero and approximates velocity radiation
    // from each damped displacement mode. Keep a small direct high-frequency contribution.
    const input = force - this.previousForce;
    this.previousForce = force;
    let output = 0.05 * input;
    for (let mode = 0; mode < this.gains.length; mode++) {
      const sample =
        this.gains[mode] * input +
        this.feedback[mode] * this.previous[mode] -
        this.radiusSquared[mode] * this.older[mode];
      this.older[mode] = this.previous[mode];
      this.previous[mode] = Math.abs(sample) < STATE_FLOOR ? 0 : sample;
      output += this.previous[mode];
    }
    return output;
  }

  clear(): void {
    this.previous.fill(0);
    this.older.fill(0);
    this.previousForce = 0;
  }
}
