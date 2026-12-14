// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-analysis/modal-sampling';
import {
  computeCoupledListenerCoefficients,
  type CoupledModalSystem
} from '../modal-analysis/structural-acoustic/coupled-modal-system';
import type {
  AcousticFluid,
  RadiationListener,
  StructuralModalPart
} from '../modal-analysis/structural-acoustic/structural-acoustic-types';
import type {ExcitationEvent} from './excitation';
import {computeHertzianContact, MALLETS, type MalletProperties} from './hertzian-contact';
import {
  createInteractionStateLayout,
  INTERACTION_FIELD,
  type InteractionStateLayout,
  type InteractionStateVoice
} from './interaction-state';

const ANGULAR_SCALE = 2 * Math.PI;
const MAXIMUM_ACTIVE_STRIKES = 4;
const STATE_CHECK_FRAMES = 128;
const SILENCE_ENERGY = 1e-30;

/** Listener and normal impact settings for a coupled structural–acoustic voice in SI units. */
export interface CoupledModalVoiceOptions {
  /** Audio samples per second. Modes at or above 0.45 times this rate are silent. */
  sampleRate: number;
  /** Listener in metres. Defaults to one metre along +z from the radiation centroid. */
  listener?: RadiationListener;
  /** Surrounding fluid for the listener readout. Defaults to air at 20 °C. */
  fluid?: AcousticFluid;
  /** Spherical mallet. Defaults to the timpani felt preset. */
  mallet?: MalletProperties;
  /** Hertz-duration half-sine force using the mallet and the struck vertex's effective mass. */
  contactModel?: 'half-sine';
  /** Dimensionless multiplier on the listener pressure in pascals. Defaults to 1. */
  outputGain?: number;
  /** Default part for strikes using a local vertexIndex. Defaults to part 0. */
  partIndex?: number;
}

/** A strike with an optional part-local index override. Position-only strikes scan all parts. */
export interface CoupledModalExcitationEvent extends ExcitationEvent {
  /** Zero-based part index used with vertexIndex. */
  partIndex?: number;
}

/** Plays a reduced structural–acoustic system and exposes that same state for deformation. */
export class CoupledModalVoice implements InteractionStateVoice {
  /** Audio samples per second. */
  readonly sampleRate: number;
  /** Number of coupled pairs, including silent pairs above the audio cutoff. */
  readonly modeCount: number;

  private readonly activeModeCount: number;
  private readonly pressureCoefficients: Float64Array;
  private readonly poles: Float64Array;
  private readonly integrals: Float64Array;
  private readonly states: Float64Array;
  private readonly inverseStructuralFrequencies: Float64Array;
  private readonly unitContactDurations: Float64Array;
  private readonly unitPeakForces: Float64Array;
  private readonly inverseMalletMass: number;
  private readonly defaultPartIndex: number;

  private readonly pulseDurations = new Float64Array(MAXIMUM_ACTIVE_STRIKES);
  private readonly pulseAges = new Float64Array(MAXIMUM_ACTIVE_STRIKES);
  private readonly pulseOrder = new Float64Array(MAXIMUM_ACTIVE_STRIKES);
  private nextPulseOrder = 0;
  private readonly pulsePeakForces = new Float64Array(MAXIMUM_ACTIVE_STRIKES);
  private readonly pulseInputs: Float64Array;
  private readonly forceInputs: Float64Array;
  private activePulseCount = 0;
  private silent = true;

  private interactionLayout?: InteractionStateLayout;
  private latestPulse = -1;
  private latestPart = -1;
  private latestVertex = -1;
  private interactionFrames = 0;
  private contactFrames = 0;
  private peakNormalForce = 0;

  /** Binds the reduced modes to the structural parts in system.partModeOffsets order. */
  constructor(
    readonly system: CoupledModalSystem,
    readonly parts: readonly StructuralModalPart[],
    options: CoupledModalVoiceOptions
  ) {
    const {sampleRate, mallet = MALLETS['felt-timpani'], outputGain = 1, partIndex = 0} = options;
    validatePositiveParameter(sampleRate, 'CoupledModalVoice sampleRate');
    this.sampleRate = sampleRate;
    if (!Number.isFinite(outputGain)) {
      throw new RangeError('CoupledModalVoice outputGain must be finite');
    }
    if (options.contactModel !== undefined && options.contactModel !== 'half-sine') {
      throw new RangeError('CoupledModalVoice contactModel must be half-sine');
    }
    if (
      parts.length + 1 !== system.partModeOffsets.length ||
      parts.some(
        ({modal}, index) =>
          modal.modeCount !== system.partModeOffsets[index + 1] - system.partModeOffsets[index]
      )
    ) {
      throw new RangeError('CoupledModalVoice parts must match the system part layout');
    }
    if (!Number.isInteger(partIndex) || partIndex < 0 || partIndex >= Math.max(1, parts.length)) {
      throw new RangeError('CoupledModalVoice default partIndex is outside the system');
    }
    this.defaultPartIndex = partIndex;
    validatePositiveParameter(mallet.mass, 'CoupledModalVoice mallet mass');
    this.inverseMalletMass = 1 / mallet.mass;
    validatePositiveParameter(mallet.radius, 'CoupledModalVoice mallet radius');
    validatePositiveParameter(mallet.youngsModulus, 'CoupledModalVoice mallet Young’s modulus');
    if (!(mallet.poissonRatio > -1 && mallet.poissonRatio <= 0.5)) {
      throw new RangeError('CoupledModalVoice mallet Poisson ratio must be in (-1, 0.5]');
    }

    const [centerX, centerY, centerZ] = system.radiation.centroid;
    const {listener = {position: [centerX, centerY, centerZ + 1]}} = options;
    this.pressureCoefficients = computeCoupledListenerCoefficients(system, listener, options.fluid);
    const cutoff = system.frequencies.findIndex(frequency => frequency >= 0.45 * sampleRate);
    this.modeCount = system.modeCount;
    this.activeModeCount = cutoff < 0 ? this.modeCount : cutoff;
    const phaseCount = 2 * this.modeCount;
    this.states = new Float64Array(phaseCount);
    this.poles = new Float64Array(2 * this.activeModeCount);
    this.integrals = new Float64Array(this.poles.length);
    this.pulseInputs = new Float64Array(MAXIMUM_ACTIVE_STRIKES * this.poles.length);
    this.forceInputs = new Float64Array(this.poles.length);
    for (let mode = 0; mode < this.activeModeCount; mode++) {
      const phase = 2 * mode;
      const angularFrequency = ANGULAR_SCALE * system.frequencies[mode];
      // Retain the phase-averaged decay of each pair (light damping), omitting anisotropy
      // within a pair and damping between pairs. Ae = ωf gives multiplication by exp(+iωT).
      const exponentReal = (-system.dampingRatios[mode] * angularFrequency) / sampleRate;
      const exponentImaginary = angularFrequency / sampleRate;
      const attenuation = Math.exp(exponentReal);
      const cosine = Math.cos(exponentImaginary);
      const sine = Math.sin(exponentImaginary);
      this.poles[phase] = attenuation * cosine;
      this.poles[phase + 1] = attenuation * sine;
      // Exact ZOH integral β = T (exp(exponent) − 1) / exponent. Stable near zero.
      const realDifference =
        Math.expm1(exponentReal) * cosine - 2 * Math.sin(exponentImaginary / 2) ** 2;
      const imaginaryDifference = this.poles[phase + 1];
      const denominator = (exponentReal ** 2 + exponentImaginary ** 2) * sampleRate;
      this.integrals[phase] =
        (realDifference * exponentReal + imaginaryDifference * exponentImaginary) / denominator;
      this.integrals[phase + 1] =
        (imaginaryDifference * exponentReal - realDifference * exponentImaginary) / denominator;
      this.pressureCoefficients[phase] *= outputGain;
      this.pressureCoefficients[phase + 1] *= outputGain;
    }

    this.inverseStructuralFrequencies = system.structuralFrequencies.map(frequency =>
      frequency > 0 ? 1 / (ANGULAR_SCALE * frequency) : 0
    );
    this.unitContactDurations = new Float64Array(parts.length);
    this.unitPeakForces = new Float64Array(parts.length);
    const unitMassMallet = {...mallet, mass: 1};
    for (let index = 0; index < parts.length; index++) {
      const material = parts[index].material ?? parts[index].modal.material;
      // A locally flat elastic half-space with known material constants, or a rigid
      // counterface if the part has no bulk material. In that case tip compliance supplies
      // the local contact law and structural motion is represented by the modal point mass.
      const contact = computeHertzianContact({
        mallet: unitMassMallet,
        surfaceYoungsModulus: material?.youngsModulus ?? Infinity,
        surfacePoissonRatio: material?.poissonRatio ?? 0,
        impactVelocity: 1
      });
      this.unitContactDurations[index] = contact.contactDuration;
      this.unitPeakForces[index] = contact.peakForce;
    }
  }

  /**
   * Starts a strike at the next audio sample. A position in metres picks the nearest
   * display vertex across all parts. A vertexIndex is local to event.partIndex or the voice
   * default. A numeric position without vertexIndex uses vertex 0 of the default part.
   * Positive force acts along the vertex normal/displacement direction used by its scalar
   * mode shapes. Force (N) and duration (s) override the Hertz peak and duration
   * derived from velocity (m/s, default 1). A fifth simultaneous strike replaces the oldest.
   */
  excite(event: CoupledModalExcitationEvent): void {
    if (event.kind !== 'strike' || this.activeModeCount === 0 || this.parts.length === 0) {
      return;
    }
    let partIndex = event.partIndex ?? this.defaultPartIndex;
    let vertex = event.vertexIndex ?? 0;
    const position = event.position;
    if (event.vertexIndex === undefined && typeof position !== 'number') {
      let minimumDistance = Infinity;
      partIndex = -1;
      for (let index = 0; index < this.parts.length; index++) {
        const {vertexPositions, vertexCount} = this.parts[index].modal;
        for (let candidate = 0; candidate < vertexCount; candidate++) {
          const offset = 3 * candidate;
          const distance =
            (position[0] - vertexPositions[offset]) ** 2 +
            (position[1] - vertexPositions[offset + 1]) ** 2 +
            (position[2] - vertexPositions[offset + 2]) ** 2;
          if (distance < minimumDistance) {
            minimumDistance = distance;
            vertex = candidate;
            partIndex = index;
          }
        }
      }
    }
    const part = this.parts[partIndex];
    if (!part || !Number.isInteger(vertex) || vertex < 0 || vertex >= part.modal.vertexCount) {
      throw new RangeError(
        'CoupledModalVoice strike part or vertex index is outside the display mesh'
      );
    }

    const {modeCount, modeShapes} = part.modal;
    const shapeOffset = vertex * modeCount;
    let peak = event.force ?? 0;
    let durationSeconds = event.duration ?? 0;
    if (event.force === undefined || event.duration === undefined) {
      const speed = event.velocity ?? 1;
      if (!(speed > 0 && Number.isFinite(speed))) {
        return;
      }
      let inversePointMass = 0;
      for (let mode = 0; mode < modeCount; mode++) {
        inversePointMass += modeShapes[shapeOffset + mode] ** 2;
      }
      if (inversePointMass === 0) {
        return;
      }
      // The retained, mass-normalized structural modes give 1/m_point = Σφ_n².
      // Treat the mallet and this point mass as two free masses during local contact.
      // Hertz compression scales as (m_reduced v²)^(2/5) and peak force as compression^(3/2).
      const reducedMass = 1 / (this.inverseMalletMass + inversePointMass);
      const compressionScale = (reducedMass * speed ** 2) ** 0.4;
      peak = event.force ?? this.unitPeakForces[partIndex] * compressionScale ** 1.5;
      durationSeconds =
        event.duration ?? (this.unitContactDurations[partIndex] * compressionScale) / speed;
    }
    const duration = durationSeconds * this.sampleRate;
    if (
      !(peak > 0 && Number.isFinite(peak) && duration > 0 && duration <= Number.MAX_SAFE_INTEGER)
    ) {
      return;
    }

    let slot = 0;
    for (let pulse = 0; pulse < MAXIMUM_ACTIVE_STRIKES; pulse++) {
      if (this.pulseDurations[pulse] === 0) {
        slot = pulse;
        this.activePulseCount++;
        break;
      }
      if (this.pulseOrder[pulse] < this.pulseOrder[slot]) {
        slot = pulse;
      }
    }
    this.pulseDurations[slot] = duration;
    this.pulseAges[slot] = 0;
    this.pulseOrder[slot] = this.nextPulseOrder++;
    this.pulsePeakForces[slot] = peak;
    this.latestPulse = slot;
    this.latestPart = partIndex;
    this.latestVertex = vertex;

    const {stateSize, modeStateVectors, partModeOffsets} = this.system;
    const firstRow = partModeOffsets[partIndex];
    const pulseOffset = slot * this.integrals.length;
    for (let phase = 0; phase < this.integrals.length; phase += 2) {
      const first = phase * stateSize + firstRow;
      const second = first + stateSize;
      let projectionReal = 0;
      let projectionImaginary = 0;
      for (let mode = 0; mode < modeCount; mode++) {
        const shape = modeShapes[shapeOffset + mode];
        projectionReal += shape * modeStateVectors[first + mode];
        projectionImaginary += shape * modeStateVectors[second + mode];
      }
      const real = this.integrals[phase];
      const imaginary = this.integrals[phase + 1];
      this.pulseInputs[pulseOffset + phase] =
        real * projectionReal - imaginary * projectionImaginary;
      this.pulseInputs[pulseOffset + phase + 1] =
        imaginary * projectionReal + real * projectionImaginary;
    }
    this.silent = false;
  }

  /**
   * Adds listener pressure in pascals at each sample's end. The compact-source readout uses
   * the conservative free-motion pressure coefficients, with no direct contact-force term.
   */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const end = frameOffset + frameCount;
    const {states, poles, forceInputs, pressureCoefficients} = this;
    if (this.interactionLayout) {
      this.interactionFrames += frameCount;
    }
    let frame = frameOffset;
    while (frame < end && !this.silent) {
      const checkEnd = Math.min(end, frame + STATE_CHECK_FRAMES);
      for (; frame < checkEnd; frame++) {
        const forced = this.activePulseCount > 0;
        if (forced) {
          this.accumulatePulseInputs();
        }
        let pressure = 0;
        for (let phase = 0; phase < poles.length; phase += 2) {
          const previousReal = states[phase];
          const previousImaginary = states[phase + 1];
          const poleReal = poles[phase];
          const poleImaginary = poles[phase + 1];
          let real = poleReal * previousReal - poleImaginary * previousImaginary;
          let imaginary = poleImaginary * previousReal + poleReal * previousImaginary;
          if (forced) {
            real += forceInputs[phase];
            imaginary += forceInputs[phase + 1];
          }
          states[phase] = real;
          states[phase + 1] = imaginary;
          pressure +=
            pressureCoefficients[phase] * real + pressureCoefficients[phase + 1] * imaginary;
        }
        output[frame] += pressure;
      }
      if (this.activePulseCount === 0 && this.computeTotalEnergy() < SILENCE_ENERGY) {
        states.fill(0);
        this.silent = true;
      }
    }
  }

  /** Writes the first state amplitude of each coupled pair, in J¹ᐟ². */
  getModalAmplitudes(target: Float32Array): void {
    for (let mode = 0; mode < this.modeCount; mode++) {
      target[mode] = this.states[2 * mode];
    }
  }

  /** Writes interleaved a, b rotating amplitudes, in J¹ᐟ². */
  getCoupledModeStates(target: Float64Array | Float32Array): void {
    target.set(this.states);
  }

  /** Writes all structural modal displacements in kg¹ᐟ² m, ordered by part.
   * A zero-frequency structural row carries no position information and returns zero. */
  getStructuralModalCoordinates(target: Float64Array | Float32Array): void {
    const {structuralModeCount, fluidModeCount} = this.system;
    const firstPosition = structuralModeCount + fluidModeCount;
    for (let mode = 0; mode < structuralModeCount; mode++) {
      target[mode] =
        this.readStateRow(firstPosition + mode) * this.inverseStructuralFrequencies[mode];
    }
  }

  /** Returns the current reduced energy in joules, ½Σ(a²+b²) in the orthonormal basis. */
  computeTotalEnergy(): number {
    let squaredNorm = 0;
    for (let phase = 0; phase < this.poles.length; phase++) {
      squaredNorm += this.states[phase] ** 2;
    }
    return squaredNorm / 2;
  }

  /** Enables mallet telemetry and a modal section for all structural parts in SI units. */
  enableInteractionState(): InteractionStateLayout {
    this.interactionLayout ??= createInteractionStateLayout({
      exciterKind: 'mallet',
      displacementKind: 'modal',
      displacementCount: this.system.structuralModeCount
    });
    return this.interactionLayout;
  }

  /** Writes structural q (kg¹ᐟ² m), q̇ (kg¹ᐟ² m/s), and the latest strike's point and force
   * (m, N). The prescribed force pulse has no independently simulated mallet kinematics. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    const field = INTERACTION_FIELD;
    target.fill(0, offset, offset + layout.displacementOffset);
    target[offset + field.EXCITER_KIND] = 1;
    const {structuralModeCount, fluidModeCount, partModeOffsets} = this.system;
    const part = this.parts[this.latestPart];
    const partStart = partModeOffsets[this.latestPart];
    const partEnd = partModeOffsets[this.latestPart + 1];
    let displacement = 0;
    let velocity = 0;
    for (let mode = 0; mode < structuralModeCount; mode++) {
      const coordinate =
        this.readStateRow(structuralModeCount + fluidModeCount + mode) *
        this.inverseStructuralFrequencies[mode];
      const rate = this.readStateRow(mode);
      target[offset + layout.displacementOffset + mode] = coordinate;
      target[offset + layout.velocityOffset + mode] = rate;
      if (part && mode >= partStart && mode < partEnd) {
        const shape =
          part.modal.modeShapes[this.latestVertex * part.modal.modeCount + mode - partStart];
        displacement += shape * coordinate;
        velocity += shape * rate;
      }
    }
    if (part) {
      const point = this.latestVertex * 3;
      target[offset + field.CONTACT_POINT_X] = part.modal.vertexPositions[point];
      target[offset + field.CONTACT_POINT_Y] = part.modal.vertexPositions[point + 1];
      target[offset + field.CONTACT_POINT_Z] = part.modal.vertexPositions[point + 2];
      const duration = this.pulseDurations[this.latestPulse];
      const inContact = duration > 0;
      target[offset + field.CONTACT] = Number(inContact);
      if (inContact) {
        target[offset + field.NORMAL_FORCE] =
          this.pulsePeakForces[this.latestPulse] *
          Math.sin((Math.PI * this.pulseAges[this.latestPulse]) / duration);
      }
      target[offset + field.ELEMENT_DISPLACEMENT] = displacement;
      target[offset + field.ELEMENT_VELOCITY] = velocity;
    }
    target[offset + field.CONTACT_FRACTION] =
      this.interactionFrames > 0 ? this.contactFrames / this.interactionFrames : 0;
    target[offset + field.PEAK_NORMAL_FORCE] = this.peakNormalForce;
    this.interactionFrames = 0;
    this.contactFrames = 0;
    this.peakNormalForce = 0;
  }

  /** Clears all modal amplitudes, contact forces and interaction accumulators. */
  reset(): void {
    this.states.fill(0);
    this.pulseDurations.fill(0);
    this.nextPulseOrder = 0;
    this.activePulseCount = 0;
    this.latestPulse = -1;
    this.latestPart = -1;
    this.latestVertex = -1;
    this.interactionFrames = 0;
    this.contactFrames = 0;
    this.peakNormalForce = 0;
    this.silent = true;
  }

  private readStateRow(row: number): number {
    const {stateSize, modeStateVectors} = this.system;
    let result = 0;
    for (let phase = 0; phase < this.poles.length; phase++) {
      result += this.states[phase] * modeStateVectors[phase * stateSize + row];
    }
    return result;
  }

  private accumulatePulseInputs(): void {
    const {forceInputs, pulseInputs, pulseDurations, pulseAges, pulsePeakForces} = this;
    forceInputs.fill(0);
    for (let pulse = 0; pulse < MAXIMUM_ACTIVE_STRIKES; pulse++) {
      const duration = pulseDurations[pulse];
      if (duration === 0) {
        continue;
      }
      const age = pulseAges[pulse];
      const width = Math.min(1, duration - age);
      const peak = pulsePeakForces[pulse];
      // Hold the cell-average of the continuous half-sine. Integrating its area
      // over the covered fraction preserves the impulse even for sub-sample contact.
      const halfAngle = (Math.PI * (width / duration)) / 2;
      const average =
        peak *
        width *
        Math.sin(Math.PI * ((age + width / 2) / duration)) *
        (halfAngle > 0 ? Math.sin(halfAngle) / halfAngle : 1);
      const offset = pulse * forceInputs.length;
      for (let phase = 0; phase < forceInputs.length; phase++) {
        forceInputs[phase] += average * pulseInputs[offset + phase];
      }
      if (this.interactionLayout && pulse === this.latestPulse) {
        this.contactFrames += width;
        const peakTime = Math.max(age, Math.min(age + width, duration / 2));
        this.peakNormalForce = Math.max(
          this.peakNormalForce,
          peak * Math.sin(Math.PI * (peakTime / duration))
        );
      }
      pulseAges[pulse] = age + 1;
      if (age + 1 >= duration) {
        pulseDurations[pulse] = 0;
        this.activePulseCount--;
      }
    }
  }
}
