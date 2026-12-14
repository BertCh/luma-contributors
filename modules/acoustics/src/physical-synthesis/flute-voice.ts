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
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';
import {
  BreathEnvelope,
  computeBoreImpedance,
  computeBoreResonance,
  OpenEndReflection,
  JET_CONVECTION_FRACTION,
  JetConvectionAverage,
  OPEN_END_CORRECTION,
  solveFluteEmbouchure,
  WindBore,
  type WindVoiceOptions
} from './wind-physics';

/** Typical concert flute bore radius in metres. */
export const FLUTE_BORE_RADIUS = 0.0095;

// Approximately 10 Pa. Suppress the coherent jet and turbulence of an unformed air jet.
const MINIMUM_JET_SPEED = 4;
const LABIUM_OFFSET = 0.55;
const LABIUM_REST_SPLIT = Math.tanh(LABIUM_OFFSET);
const LABIUM_SMALL_SIGNAL_GAIN = 1 - LABIUM_REST_SPLIT ** 2;
const TURBULENCE_FRACTION = 2e-5;

/** Flute bore rendering and jet parameters. */
export interface FluteVoiceOptions extends WindVoiceOptions {
  /** Effective embouchure inertance length in metres. Defaults to an unflanged bore opening. */
  embouchureEndCorrection?: number;
  /** Nominal mouth pressure in pascals. Defaults to a register-dependent embouchure setting. */
  nominalPressure?: number;
  /** Lip-to-labium distance in metres. Defaults to the distance solved at nominal pressure. */
  jetLength?: number;
  /** Nonzero integer xorshift32 seed for breath turbulence. Defaults to 1. */
  seed?: number;
}

/**
 * A virtual open–open cylindrical bore excited by a deflected air jet. The two open reflections
 * invert traveling pressure. Foot radiation and wall attenuation share the far-end filter.
 * Tone holes are represented by changing the effective bore length.
 */
export class FluteVoice implements InteractionStateVoice {
  /** Render sample rate in samples per second. */
  readonly sampleRate: number;
  /** Number of pressure taps available for bore visualization. */
  readonly modeCount: number;
  /** Fundamental of the virtual bore in Hz. */
  readonly targetFrequency: number;
  /** Nominal mouth pressure in pascals. */
  readonly nominalPressure: number;
  /** Lip-to-labium distance in metres. */
  readonly jetLength: number;
  private readonly breath: BreathEnvelope;
  private readonly bore: WindBore;
  private readonly mouthReflection: OpenEndReflection;
  private readonly jetInlet: JetConvectionAverage;
  private readonly jetOutlet: JetConvectionAverage;
  private readonly convectionSamples: number;
  private readonly deflectionPerPascal: number;
  private readonly sourcePerVelocity: number;
  private readonly seed: number;
  private readonly jetHalfWidth: number;
  private readonly inverseImpedance: number;
  private interactionLayout?: InteractionStateLayout;
  private interactionMouthPressure = 0;
  private interactionJetVelocity = 0;
  private interactionJetDeflection = 0;
  private interactionSourceFlow = 0;
  private randomState: number;
  private previousSplit = 0;

  /** Builds the voice from the physical bore length in metres, excluding both end corrections. */
  constructor(
    readonly boreLength: number,
    options: FluteVoiceOptions = {}
  ) {
    const radius = options.radius ?? FLUTE_BORE_RADIUS;
    this.sampleRate = options.sampleRate ?? 48000;
    this.modeCount = options.profilePointCount ?? 32;
    const seed = options.seed ?? 1;
    this.seed = seed | 0;
    this.randomState = this.seed;
    if (
      ![boreLength, radius].every(value => value > 0 && Number.isFinite(value)) ||
      !Number.isInteger(seed) ||
      seed < -(2 ** 31) ||
      seed > 2 ** 32 - 1 ||
      this.seed === 0
    ) {
      throw new RangeError(
        'FluteVoice requires positive finite bore dimensions and a nonzero 32-bit seed'
      );
    }
    this.breath = new BreathEnvelope(this.sampleRate, options.attackTime, options.releaseTime);
    const embouchureCorrection = options.embouchureEndCorrection ?? OPEN_END_CORRECTION * radius;
    this.targetFrequency = computeBoreResonance(boreLength, radius, embouchureCorrection, 1);
    // The optional embouchure inertance accounts for the chimney and lip plate.
    this.mouthReflection = new OpenEndReflection(
      this.targetFrequency,
      this.sampleRate,
      0.5 * radius,
      0,
      embouchureCorrection
    );
    const mouthPhase = this.mouthReflection.computePhaseDelay(
      this.targetFrequency,
      this.sampleRate
    );
    const footReflection = new OpenEndReflection(
      this.targetFrequency,
      this.sampleRate,
      radius,
      2 * boreLength
    );
    this.bore = new WindBore(
      this.targetFrequency,
      this.sampleRate,
      radius,
      footReflection,
      this.mouthReflection.computeLossPhaseDelay(this.targetFrequency, this.sampleRate),
      1,
      options.outputGain ?? 1,
      this.modeCount,
      boreLength
    );

    // The dipole's backward difference advances phase by π/2 minus half a sample.
    // The jet delay cancels that advance and matches the passive embouchure reflection's
    // phase at the bore fundamental. Once aligned, both paths share the round-trip tuning.
    const nominalDelay = this.sampleRate / (4 * this.targetFrequency) + mouthPhase - 0.5;
    const {nominalPressure, jetLength} = solveFluteEmbouchure(
      this.targetFrequency,
      nominalDelay / this.sampleRate,
      options.nominalPressure,
      options.jetLength
    );
    this.nominalPressure = nominalPressure;
    // A breath without an explicit pressure plays at the embouchure's nominal pressure.
    this.breath.defaultPressure = nominalPressure;
    const nominalSpeed = Math.sqrt((2 * this.nominalPressure) / AIR_DENSITY);
    this.jetLength = jetLength;
    // Auvray et al. (2014, doi:10.1121/1.4875716) use Bickley half-width b = 2h/5.
    // This reduced model has no separate slit height h; assume a jet aspect ratio W/h = 5
    // in the jet-drive regime. The tanh argument is in units of b, rather than metres.
    this.jetHalfWidth = (2 * jetLength) / 25;
    this.inverseImpedance = 1 / computeBoreImpedance(radius);
    if (!(nominalSpeed > MINIMUM_JET_SPEED) || !Number.isFinite(nominalSpeed)) {
      throw new RangeError(
        'FluteVoice requires nominalPressure sufficient for a finite jet speed above 4 m/s'
      );
    }
    this.convectionSamples = (this.jetLength * this.sampleRate) / JET_CONVECTION_FRACTION;
    const maximumJetDelay = Math.max(1, this.convectionSamples / MINIMUM_JET_SPEED);
    this.jetInlet = new JetConvectionAverage(maximumJetDelay);
    this.jetOutlet = new JetConvectionAverage(maximumJetDelay);

    // A returning pressure wave is an acoustic velocity proxy at the open embouchure:
    // v ≈ 2 p⁻ / (ρ c). Normalize velocity to the nominal jet speed, with a dimensionless
    // amplification for shear-layer growth from the lips to the edge.
    this.deflectionPerPascal = 80 / (AIR_DENSITY * SPEED_OF_SOUND_IN_AIR * nominalSpeed);
    const footMagnitude = footReflection.computeMagnitude(this.targetFrequency, this.sampleRate);
    const mouthMagnitude = this.mouthReflection.computeMagnitude(
      this.targetFrequency,
      this.sampleRate
    );
    const differenceMagnitude = 2 * Math.sin((Math.PI * this.targetFrequency) / this.sampleRate);
    const halfJetPhase = (Math.PI * nominalDelay * this.targetFrequency) / this.sampleRate;
    // Two convection averages give a triangular response, with magnitude sinc²(ωτ/2).
    const jetMagnitude = (Math.sin(halfJetPhase) / halfJetPhase) ** 2;
    // Lump the lip geometry and dipole coupling into one source scale. At nominal breath
    // the small-signal jet supplies twice the pressure gain required to offset bore loss.
    this.sourcePerVelocity =
      (2 * (1 / footMagnitude - mouthMagnitude)) /
      (nominalSpeed *
        this.deflectionPerPascal *
        differenceMagnitude *
        jetMagnitude *
        LABIUM_SMALL_SIGNAL_GAIN);
  }

  /** Applies breath pressure in pascals and duration in seconds. Other event kinds are ignored. */
  excite(event: ExcitationEvent): void {
    this.breath.excite(event);
  }

  /** Adds radiated flute pressure to the caller's output without allocation. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const {
      breath,
      bore,
      mouthReflection,
      jetInlet,
      jetOutlet,
      convectionSamples,
      deflectionPerPascal,
      sourcePerVelocity
    } = this;
    let previousSplit = this.previousSplit;
    let random = this.randomState;
    let mouthPressure = 0;
    let velocity = 0;
    let average = 0;
    let source = 0;
    for (let frame = frameOffset, end = frameOffset + frameCount; frame < end; frame++) {
      mouthPressure = breath.process();
      const incoming = bore.readMouthIncident();
      const reflected = mouthReflection.process(incoming);
      velocity = Math.sqrt((2 * mouthPressure) / AIR_DENSITY);
      const jetDelay = Math.max(1, convectionSamples / Math.max(velocity, MINIMUM_JET_SPEED));
      average = jetOutlet.process(jetInlet.process(incoming, jetDelay), jetDelay);
      source = 0;
      if (velocity > MINIMUM_JET_SPEED) {
        const deflection = deflectionPerPascal * average;
        const split = Math.tanh(LABIUM_OFFSET + deflection) - LABIUM_REST_SPLIT;
        random ^= random << 13;
        random ^= random >>> 17;
        random ^= random << 5;
        const turbulence = TURBULENCE_FRACTION * ((random >>> 0) / 2147483648 - 1);
        // The Bickley jet flow split yields a pressure dipole proportional to its time
        // derivative (Auvray et al., 2014, Eq. 5). The negative sign matches the velocity
        // direction of the returning pressure wave. Both jet drive and noise scale with U.
        source = -sourcePerVelocity * velocity * (split - previousSplit + turbulence);
        previousSplit = split;
      } else {
        previousSplit = 0;
      }
      output[frame] += bore.process(reflected + source);
    }
    this.previousSplit = previousSplit;
    this.randomState = random;
    if (this.interactionLayout && frameCount > 0) {
      this.interactionMouthPressure = mouthPressure;
      this.interactionJetVelocity = velocity;
      this.interactionJetDeflection =
        velocity > MINIMUM_JET_SPEED ? deflectionPerPascal * average * this.jetHalfWidth : 0;
      // Report the equivalent downstream acoustic source flow from the dipole. The
      // reduced model lumps the slit span and geometry into its pressure source gain.
      this.interactionSourceFlow = source * this.inverseImpedance;
    }
  }

  /** Enables jet deflection (m), jet velocity (m/s), bore pressure (Pa) and flow (m³/s) capture. */
  enableInteractionState(options: InteractionStateOptions = {}): InteractionStateLayout {
    const positions = createProfilePositions(options.profilePointCount ?? 33);
    this.interactionLayout = createInteractionStateLayout({
      exciterKind: 'jet',
      displacementKind: 'bore-pressure',
      displacementCount: positions.length,
      profilePositions: positions,
      elementLength: this.boreLength
    });
    return this.interactionLayout;
  }

  /** Writes the labium state and bore waves in SI units without allocating. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    target.fill(0, offset, offset + INTERACTION_EXCITER_FIELD_COUNT);
    target[offset + FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf('jet');
    target[offset + FIELD.EXCITER_POSITION] = this.interactionJetDeflection;
    target[offset + FIELD.EXCITER_VELOCITY] = this.interactionJetVelocity;
    target[offset + FIELD.MOUTH_PRESSURE] = this.interactionMouthPressure;
    target[offset + FIELD.VOLUME_FLOW] = this.interactionSourceFlow;
    this.bore.writePressureAndFlowProfile(
      target,
      offset + layout.displacementOffset,
      offset + layout.velocityOffset,
      layout.profilePositions
    );
  }

  /** Writes the interior bore pressure profile in pascals, the waveguide analogue of modal amplitudes. */
  getModalAmplitudes(target: Float32Array): void {
    this.bore.getPressureProfile(target, this.modeCount);
  }

  /** Clears breath, traveling waves and jet histories, and rewinds the turbulence seed. */
  reset(): void {
    this.breath.reset();
    this.bore.reset();
    this.mouthReflection.clear();
    this.jetInlet.clear();
    this.jetOutlet.clear();
    this.previousSplit = 0;
    this.randomState = this.seed;
    this.interactionMouthPressure = 0;
    this.interactionJetVelocity = 0;
    this.interactionJetDeflection = 0;
    this.interactionSourceFlow = 0;
  }
}
