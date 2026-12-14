// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
import {AIR_DENSITY} from './tuning';
import {
  BreathEnvelope,
  computeBoreImpedance,
  computeBoreResonance,
  OpenEndReflection,
  WindBore,
  type WindVoiceOptions
} from './wind-physics';

/** Typical clarinet bore radius in metres. */
export const CLARINET_BORE_RADIUS = 0.0075;

/** Clarinet bore rendering and quasi-static reed parameters. */
export interface ClarinetVoiceOptions extends WindVoiceOptions {
  /** Effective vibrating reed width in metres. Defaults to 0.012. */
  reedWidth?: number;
  /** Reed opening at rest in metres. Defaults to 0.0004. */
  reedOpening?: number;
  /** Reed stiffness per unit area in pascals per metre. Defaults to 1.4e7. */
  reedStiffness?: number;
}

/**
 * Quasi-static reed and cylindrical closed–open bore, following Wilson & Beavers (1974) and
 * Guillemain et al. (2005). A virtual bore length represents each note. Tone holes and
 * reed inertia are omitted, and the model has no register hole for the clarion register.
 */
export class ClarinetVoice implements InteractionStateVoice {
  /** Render sample rate in samples per second. */
  readonly sampleRate: number;
  /** Number of pressure taps available for bore visualization. */
  readonly modeCount: number;
  /** Fundamental of the virtual bore in Hz. */
  readonly targetFrequency: number;
  private readonly bore: WindBore;
  private readonly breath: BreathEnvelope;
  private readonly closingPressure: number;
  private readonly reedCoupling: number;
  private readonly thresholdPressure: number;
  private readonly reedRestOpening: number;
  private readonly inverseImpedance: number;
  private interactionLayout?: InteractionStateLayout;
  private interactionMouthPressure = 0;
  private interactionPressureDrop = 0;
  private interactionFlowPressure = 0;
  private interactionFrames = 0;
  private interactionContactFrames = 0;

  /** Builds a voice from the physical bore length in metres, excluding the bell end correction. */
  constructor(
    readonly boreLength: number,
    options: ClarinetVoiceOptions = {}
  ) {
    const radius = options.radius ?? CLARINET_BORE_RADIUS;
    const reedWidth = options.reedWidth ?? 0.012;
    const reedOpening = options.reedOpening ?? 0.0004;
    const reedStiffness = options.reedStiffness ?? 1.4e7;
    if (
      ![boreLength, radius, reedWidth, reedOpening, reedStiffness].every(
        value => value > 0 && Number.isFinite(value)
      )
    ) {
      throw new RangeError(
        'ClarinetVoice requires positive finite bore and reed dimensions and reedStiffness'
      );
    }
    this.sampleRate = options.sampleRate ?? 48000;
    this.modeCount = options.profilePointCount ?? 32;
    this.breath = new BreathEnvelope(this.sampleRate, options.attackTime, options.releaseTime);
    this.targetFrequency = computeBoreResonance(boreLength, radius, 0, 0.5);
    this.closingPressure = reedStiffness * reedOpening;
    this.reedRestOpening = reedOpening;
    this.inverseImpedance = 1 / computeBoreImpedance(radius);
    // Normalizing pressure by p_closing gives Z_c u/p_closing = ζ max(0, 1−Δp/p_closing)
    // times the signed square root of Δp/p_closing. This combines Bernoulli's velocity
    // with the pressure-dependent reed opening. p_closing is 5.6 kPa for the default reed.
    this.reedCoupling =
      computeBoreImpedance(radius) *
      reedWidth *
      reedOpening *
      Math.sqrt(2 / (AIR_DENSITY * this.closingPressure));
    if (!(this.reedCoupling > 0 && this.reedCoupling < 1)) {
      throw new RangeError(
        'ClarinetVoice requires reed coupling in (0, 1) for a unique quasi-static solution'
      );
    }
    const reflection = new OpenEndReflection(
      this.targetFrequency,
      this.sampleRate,
      radius,
      2 * boreLength
    );
    this.bore = new WindBore(
      this.targetFrequency,
      this.sampleRate,
      radius,
      reflection,
      0,
      0.5,
      options.outputGain ?? 0.25,
      this.modeCount,
      boreLength
    );

    // The reed reflection is (1−s)/(1+s), with s = Z_c du/dΔp. It reaches 1/|R|
    // when s = −(1−|R|)/(1+|R|). Solve the resulting quadratic in sqrt(Δp/p_closing),
    // then add the stationary bore pressure caused by the DC flow.
    const reflectionMagnitude = reflection.computeMagnitude(this.targetFrequency, this.sampleRate);
    const lossSlope = (1 - reflectionMagnitude) / (1 + reflectionMagnitude);
    const pressureRoot =
      (lossSlope + Math.hypot(lossSlope, Math.sqrt(3) * this.reedCoupling)) /
      (3 * this.reedCoupling);
    const normalizedPressure = pressureRoot ** 2;
    const stationaryLoad = (1 - reflection.gain) / (1 + reflection.gain);
    this.thresholdPressure =
      normalizedPressure < 1
        ? this.closingPressure *
          (normalizedPressure +
            stationaryLoad * this.reedCoupling * (1 - normalizedPressure) * pressureRoot)
        : Infinity;
    // Keep the default in the moderate-pressure regime. Blowing harder strengthens the
    // upper partials and pulls the pitch, especially on short bores. When there is no
    // finite threshold estimate, use half the closing pressure.
    this.breath.defaultPressure = Number.isFinite(this.thresholdPressure)
      ? Math.min(1.4 * this.thresholdPressure, 0.9 * this.closingPressure)
      : 0.5 * this.closingPressure;
  }

  /**
   * Estimates the fundamental's linear oscillation threshold in pascals. The lossless
   * Raman limit is p_closing/3, where the Bernoulli flow slope changes sign. Bore loss
   * raises the threshold. Infinity means the reed closes before reaching the required gain.
   */
  computeThresholdPressure(): number {
    return this.thresholdPressure;
  }

  /** Applies breath pressure in pascals and duration in seconds. Other event kinds are ignored. */
  excite(event: ExcitationEvent): void {
    this.breath.excite(event);
  }

  /** Adds radiated pressure from the bell to the caller's output without allocating. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const {bore, breath, closingPressure, reedCoupling} = this;
    const capture = this.interactionLayout !== undefined;
    let mouthPressure = 0;
    let pressureDrop = 0;
    let flowPressure = 0;
    let contactFrames = 0;
    for (let frame = frameOffset, end = frameOffset + frameCount; frame < end; frame++) {
      mouthPressure = breath.process();
      const incoming = bore.readMouthIncident();
      const pressureDrive = (mouthPressure - 2 * incoming) / closingPressure;
      const signedPressureRoot = solveReedPressureRoot(pressureDrive, reedCoupling);
      pressureDrop = signedPressureRoot * Math.abs(signedPressureRoot);
      flowPressure =
        closingPressure * reedCoupling * Math.max(0, 1 - pressureDrop) * signedPressureRoot;
      output[frame] += bore.process(incoming + flowPressure);
      if (capture && pressureDrop >= 1) {
        contactFrames++;
      }
    }
    if (capture && frameCount > 0) {
      this.interactionMouthPressure = mouthPressure;
      this.interactionPressureDrop = pressureDrop;
      this.interactionFlowPressure = flowPressure;
      this.interactionFrames += frameCount;
      this.interactionContactFrames += contactFrames;
    }
  }

  /** Enables reed opening (m), bore pressure (Pa) and axial volume velocity (m³/s) capture. */
  enableInteractionState(options: InteractionStateOptions = {}): InteractionStateLayout {
    const positions = createProfilePositions(options.profilePointCount ?? 33);
    this.interactionLayout = createInteractionStateLayout({
      exciterKind: 'reed',
      displacementKind: 'bore-pressure',
      displacementCount: positions.length,
      profilePositions: positions,
      elementLength: this.boreLength
    });
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
    return this.interactionLayout;
  }

  /** Writes the quasi-static reed solution and bore waves in SI units without allocating. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    target.fill(0, offset, offset + INTERACTION_EXCITER_FIELD_COUNT);
    target[offset + FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf('reed');
    target[offset + FIELD.CONTACT] = Number(this.interactionPressureDrop >= 1);
    if (this.interactionFrames > 0) {
      target[offset + FIELD.CONTACT_FRACTION] =
        this.interactionContactFrames / this.interactionFrames;
    }
    // The default rest opening is 0.4 mm. Forward pressure closes the spring; a
    // reversed pressure drop can lift it farther than its unloaded opening.
    target[offset + FIELD.EXCITER_POSITION] =
      this.reedRestOpening * Math.max(0, 1 - this.interactionPressureDrop);
    target[offset + FIELD.MOUTH_PRESSURE] = this.interactionMouthPressure;
    // The solver's flow pressure is Z_c U, where Z_c = ρc / bore area.
    target[offset + FIELD.VOLUME_FLOW] = this.interactionFlowPressure * this.inverseImpedance;
    this.bore.writePressureAndFlowProfile(
      target,
      offset + layout.displacementOffset,
      offset + layout.velocityOffset,
      layout.profilePositions
    );
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }

  /** Writes the interior bore pressure profile in pascals, the waveguide analogue of modal amplitudes. */
  getModalAmplitudes(target: Float32Array): void {
    this.bore.getPressureProfile(target, this.modeCount);
  }

  /** Clears breath, traveling pressure waves and filter state. */
  reset(): void {
    this.breath.reset();
    this.bore.reset();
    this.interactionMouthPressure = 0;
    this.interactionPressureDrop = 0;
    this.interactionFlowPressure = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }
}

function solveReedPressureRoot(drive: number, coupling: number): number {
  if (drive >= 1) {
    // The reed beats shut. Any positive root past closure gives zero flow.
    return 1;
  }
  const magnitude = Math.abs(drive);
  let low = 0;
  let high = Math.sqrt(magnitude);
  // Solve the quadratic obtained with the reed held at its rest opening to seed Newton.
  // Using the signed square-root coordinate removes Bernoulli's singular slope at zero.
  let root = (2 * magnitude) / (coupling + Math.sqrt(coupling ** 2 + 4 * magnitude));
  const signedCoupling = drive < 0 ? -coupling : coupling;
  for (let iteration = 0; iteration < 8; iteration++) {
    const squared = root * root;
    const residual = squared + (coupling - signedCoupling * squared) * root - magnitude;
    if (Math.abs(residual) <= 1e-13 * magnitude) {
      break;
    }
    if (residual > 0) {
      high = root;
    } else {
      low = root;
    }
    const slope = 2 * root + coupling - 3 * signedCoupling * squared;
    const candidate = root - residual / slope;
    root = candidate > low && candidate < high ? candidate : (low + high) / 2;
  }
  return drive < 0 ? -root : root;
}
