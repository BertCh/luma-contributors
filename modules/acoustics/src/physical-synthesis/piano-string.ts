// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MATERIALS, type ModalModel} from '../modal-analysis/index';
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
import {computeRadiationVelocityCoefficients} from './modal-resonator-bank';
import {
  computePartialDecayRate,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  computeWaveImpedance,
  type StringPhysicalProperties
} from './string-physics';

const DEFAULT_HAMMER_VELOCITY = 3;
const SILENCE_FLOOR = 1e-20;
const STATE_CHECK_FRAMES = 128;
// Askenfelt & Jansson, "From touch to string vibration": typical grand blow is 45–47 mm.
const DEFAULT_HAMMER_BLOW_DISTANCE = 0.045;
const DAMPER_FALL_TIME = 0.03;

/** Effective felt hammer parameters, with force F = stiffness × compressionᵉˣᵖᵒⁿᵉⁿᵗ. */
export interface PianoHammerProperties {
  /** Moving mass in kilograms. */
  mass: number;
  /** Contact stiffness per string in newtons per metre raised to exponent. */
  stiffness: number;
  /** Dimensionless power-law exponent. */
  exponent: number;
}

/** Unnormalized plate modes for a point force at the bridge and pressure radiation. */
export interface SoundboardModel
  extends Pick<
    ModalModel,
    | 'modeCount'
    | 'frequencies'
    | 'dampingRatios'
    | 'radiationWeights'
    | 'radiationWeightUnits'
    | 'relativeRadiationOutputGain'
  > {
  /** Dimensionless sine-mode amplitudes at the bridge point. */
  driveWeights: Float64Array;
  /** Modal masses in kilograms, one per mode. */
  modalMasses: Float64Array;
}

/** Geometry and modal parameters of an equivalent simply supported spruce soundboard. */
export interface SoundboardOptions {
  /** Plate lengths along x and y in metres. Default to 1.2 m and 0.8 m. */
  lengthX?: number;
  lengthY?: number;
  /** Plate thickness in metres. Defaults to 0.009 m. */
  thickness?: number;
  /** Number of lowest-frequency modes to keep. Defaults to 32. */
  modeCount?: number;
  /** Bridge coordinate on each side, as a fraction of its length. Defaults to [0.37, 0.41]. */
  bridgePosition?: readonly [number, number];
  /** Dimensionless modal damping ratio. Defaults to 0.015. */
  dampingRatio?: number;
}

/**
 * Builds a point-driven Kirchhoff plate with ascending frequencies in Hz. The along-grain
 * spruce modulus is used isotropically as an equivalent plate. Actual ribs stiffen the weaker
 * cross-grain direction and the linear soundboard has direction-dependent resonances.
 * Relative pressure weights use the compact monopole of each integrated sine mode,
 * multiplied by its frequency and normalized to the fundamental. Playback retains
 * the original fundamental level through relativeRadiationOutputGain.
 */
export function createSoundboardModel(options: SoundboardOptions = {}): SoundboardModel {
  const {
    lengthX = 1.2,
    lengthY = 0.8,
    thickness = 0.009,
    modeCount = 32,
    bridgePosition = [0.37, 0.41],
    dampingRatio = 0.015
  } = options;
  const [bridgeX, bridgeY] = bridgePosition;
  if (
    !(
      [lengthX, lengthY, thickness].every(value => Number.isFinite(value) && value > 0) &&
      Number.isSafeInteger(modeCount) &&
      modeCount >= 0 &&
      bridgeX > 0 &&
      bridgeX < 1 &&
      bridgeY > 0 &&
      bridgeY < 1 &&
      dampingRatio >= 0 &&
      Number.isFinite(dampingRatio)
    )
  ) {
    throw new RangeError(
      'createSoundboardModel requires positive dimensions and valid modal settings'
    );
  }
  const {density, youngsModulus, poissonRatio} = MATERIALS.spruce;
  const rigidity = (youngsModulus * thickness ** 3) / (12 * (1 - poissonRatio ** 2));
  const surfaceDensity = density * thickness;
  const frequencyScale = (Math.PI / 2) * Math.sqrt(rigidity / surfaceDensity);
  const area = lengthX * lengthY;
  // Each squared sine averages one half along its axis with this shape normalization.
  const modalMass = (surfaceDensity * area) / 4;
  const modes: {orderX: number; orderY: number; frequency: number}[] = [];
  // The ceiling encloses at least modeCount candidates: a square of orders, or a line on
  // either axis for very elongated plates. Sort the enclosed modes to get the true lowest set.
  const squareOrder = Math.ceil(Math.sqrt(modeCount));
  const ceiling = Math.min(
    (squareOrder / lengthX) ** 2 + (squareOrder / lengthY) ** 2,
    (modeCount / lengthX) ** 2 + (1 / lengthY) ** 2,
    (1 / lengthX) ** 2 + (modeCount / lengthY) ** 2
  );
  for (let orderX = 1; orderX <= modeCount && (orderX / lengthX) ** 2 < ceiling; orderX++) {
    for (let orderY = 1; orderY <= modeCount; orderY++) {
      const spatialFrequency = (orderX / lengthX) ** 2 + (orderY / lengthY) ** 2;
      if (spatialFrequency > ceiling) {
        break;
      }
      modes.push({orderX, orderY, frequency: frequencyScale * spatialFrequency});
    }
  }
  modes.sort((first, second) => first.frequency - second.frequency);
  const selectedModes = modes.slice(0, modeCount);
  if (
    selectedModes.length !== modeCount ||
    selectedModes.some(({frequency}) => !(frequency > 0 && Number.isFinite(frequency))) ||
    !(Number.isFinite(modalMass) && modalMass > 0)
  ) {
    throw new RangeError('createSoundboardModel dimensions exceed the finite synthesis range');
  }
  const referenceFrequency = selectedModes[0]?.frequency ?? 1;
  return {
    modeCount,
    frequencies: Float64Array.from(selectedModes, mode => mode.frequency),
    dampingRatios: new Float64Array(modeCount).fill(dampingRatio),
    driveWeights: Float64Array.from(
      selectedModes,
      ({orderX, orderY}) =>
        Math.sin(Math.PI * orderX * bridgeX) * Math.sin(Math.PI * orderY * bridgeY)
    ),
    radiationWeights: Float64Array.from(selectedModes, ({orderX, orderY, frequency}) =>
      orderX % 2 === 1 && orderY % 2 === 1 ? frequency / (referenceFrequency * orderX * orderY) : 0
    ),
    radiationWeightUnits: 'relative-pascal-per-modal-velocity',
    relativeRadiationOutputGain: (4 * area) / Math.PI ** 2,
    modalMasses: new Float64Array(modeCount).fill(modalMass)
  };
}

/** Physical and render settings for a set of piano strings sharing one hammer and bridge. */
export interface PianoStringOptions {
  /** Render rate in samples per second. */
  sampleRate: number;
  /** Felt hammer properties in SI units. */
  hammer: PianoHammerProperties;
  /** Fixed strike position as a fraction of speaking length. Defaults to 0.118. */
  strikeFraction?: number;
  /** Per-string tuning offsets in cents, in string order. Defaults to zero. */
  detuneCents?: readonly number[];
  /** Keep partials strictly below this frequency in Hz and 0.45 × sampleRate. Defaults to 10000 Hz. */
  maxPartialFrequency?: number;
  /** Maximum partial order of each string. Defaults to 120. */
  maxPartialCount?: number;
  /** Resistive transverse bridge conductance in m/(N·s). Defaults to 0.0015. */
  bridgeConductance?: number;
  /** Soundboard modal data. Defaults to the spruce plate. Pass false to disable the body filter. */
  soundboard?: SoundboardModel | false;
  /** Direct velocity pickup gain, in output signal units per m/s. Defaults to 0.004. */
  directStringGain?: number;
  /** Linear gain applied to soundboard and direct output together. Defaults to 10, giving peaks near 0.25 at a 3 m/s hammer. */
  outputGain?: number;
  /**
   * Hammer rest distance in metres from the string for rebound capture. The nominal
   * 45 mm grand-piano action travel is used when omitted. Excitation starts at contact.
   */
  hammerBlowDistance?: number;
  /**
   * Fully engaged dashpot resistance in N·s/m. The 0.5 default gives amplitude
   * e-folding times of 10–20 ms at a damper antinode for strings weighing 5–10 g.
   */
  damperResistance?: number;
  /** Damper position as a fraction from the bridge. Defaults to the strike point. */
  damperPosition?: number;
}

/** Number and order of displacement modes in the output for a piano voice. */
export interface PianoStringModeLayout {
  /** Number of physical strings, including any whose partials all exceed the frequency limit. */
  readonly stringCount: number;
  /** Number of active partials per string, in string order. */
  readonly partialsPerString: readonly number[];
  /** Number of active plate modes after the string modes. */
  readonly soundboardModeCount: number;
}

type ResonatorCoefficients = readonly [first: number, second: number, input: number];

type StringMode = {
  first: number;
  second: number;
  hammerInput: number;
  strikeWeight: number;
  bridgeFeedback: number;
  bridgeForceWeight: number;
  directWeight: number;
  frequency: number;
  decayRate: number;
  mass: number;
  bridgeFeedbackScale: number;
};

/**
 * Pinned stiff-string modal synthesis, following Fletcher (1964, doi:10.1121/1.1918933). Each mode has shape
 * sin(nπx/L) and mass μL/2. Its undamped frequency follows the stiffness law exactly;
 * WaveguideString's dispersion allpass approximates the same law. The coordinates here
 * can drive mesh deformation directly. A power-law felt hammer excites the unison. The
 * bridge's resistive load couples the strings, and its net transverse force drives a
 * one-way soundboard filter. The plate response does not feed back into the strings.
 */
export class PianoString implements InteractionStateVoice {
  /** Render rate in samples per second. */
  readonly sampleRate: number;
  /** Total number of string and soundboard displacement modes. */
  readonly modeCount: number;

  private readonly layout: PianoStringModeLayout;
  private readonly stringOffsets: Uint32Array;
  private readonly stringModeCount: number;
  private readonly firstCoefficients: Float64Array;
  private readonly secondCoefficients: Float64Array;
  private readonly hammerInputs: Float64Array;
  private readonly strikeWeights: Float64Array;
  private readonly bridgeFeedback: Float64Array;
  private readonly bridgeForceWeights: Float64Array;
  private readonly directWeights: Float64Array;
  private readonly soundboardInputs: Float64Array;
  private readonly soundboardRadiationDifferences: Float64Array;
  private readonly soundboardRadiationDisplacements: Float64Array;
  private readonly displacements: Float64Array;
  private readonly previousDisplacements: Float64Array;
  private readonly summedDisplacementDifferences: Float64Array;
  private readonly hammerForces: Float64Array;
  private readonly hammer: PianoHammerProperties;
  private readonly outputGain: number;
  private readonly samplePeriod: number;
  private readonly coupled: boolean;
  private readonly firstStringLength: number;
  private readonly strikeFraction: number;
  private readonly hammerBlowDistance: number;
  private readonly damperFallFrames: number;
  private readonly damperResistance: number;
  private readonly damperRates: Float64Array;
  private readonly modalFrequencies: Float64Array;
  private readonly modalDecayRates: Float64Array;
  private readonly modalMasses: Float64Array;
  private readonly bridgeFeedbackScales: Float64Array;
  private readonly dampedFirst: Float64Array;
  private readonly dampedSecond: Float64Array;
  private readonly dampedHammerInputs: Float64Array;
  private readonly dampedBridgeFeedback: Float64Array;
  private readonly dampingCoefficients = new Float64Array(3);

  private hammerPosition = 0;
  private hammerVelocity = 0;
  private hammerActive = false;
  private contactFrames = 0;
  private lastContactFrames = 0;
  private previousBridgeForce = 0;
  private framesUntilStateCheck = STATE_CHECK_FRAMES;
  private silent = true;
  private damperDelay = -1;
  private damperFallFrame = 0;
  private interactionLayout?: InteractionStateLayout;
  private profileShapes = new Float64Array(0);
  private interactionVelocities = new Float64Array(0);
  private reboundPosition = 0;
  private reboundVelocity = 0;
  private interactionCompression = 0;
  private interactionNormalForce = 0;
  private peakNormalForce = 0;
  private interactionFrames = 0;
  private interactionContactFrames = 0;

  /** Creates a voice from per-string lengths (m), tensions (N), gauges (m), and linear densities (kg/m). */
  constructor(strings: readonly StringPhysicalProperties[], options: PianoStringOptions) {
    const {
      sampleRate,
      hammer,
      strikeFraction = 0.118,
      detuneCents,
      maxPartialFrequency = 10000,
      maxPartialCount = 120,
      bridgeConductance = 0.0015,
      soundboard = createSoundboardModel(),
      directStringGain = 0.004,
      outputGain = 10,
      hammerBlowDistance = DEFAULT_HAMMER_BLOW_DISTANCE,
      damperResistance = 0.5,
      damperPosition = 1 - strikeFraction
    } = options;
    const stringCount = strings.length;
    if (
      !(
        stringCount > 0 &&
        [sampleRate, hammer.mass, hammer.stiffness, maxPartialFrequency].every(
          value => Number.isFinite(value) && value > 0
        ) &&
        Number.isFinite(hammer.exponent) &&
        hammer.exponent > 1 &&
        strikeFraction > 0 &&
        strikeFraction < 1 &&
        (!detuneCents ||
          (detuneCents.length === stringCount && detuneCents.every(Number.isFinite))) &&
        Number.isSafeInteger(maxPartialCount) &&
        maxPartialCount > 0 &&
        Number.isFinite(bridgeConductance) &&
        bridgeConductance >= 0 &&
        [directStringGain, outputGain, hammerBlowDistance, damperResistance].every(
          Number.isFinite
        ) &&
        hammerBlowDistance >= 0 &&
        damperResistance >= 0 &&
        damperPosition >= 0 &&
        damperPosition <= 1
      )
    ) {
      throw new RangeError(
        'PianoString requires positive sample and partial limits and valid physical options'
      );
    }
    this.sampleRate = sampleRate;
    this.samplePeriod = 1 / sampleRate;
    this.hammer = {...hammer};
    this.outputGain = outputGain;
    this.coupled = bridgeConductance > 0 && stringCount > 1;
    this.firstStringLength = strings[0].length;
    this.strikeFraction = strikeFraction;
    this.hammerBlowDistance = hammerBlowDistance;
    this.reboundPosition = hammerBlowDistance;
    // A 30 ms fall models the short mechanical return of a lightly sprung key damper.
    // The linear engagement approximates the growth of the felt contact area.
    this.damperFallFrames = Math.max(1, Math.round(DAMPER_FALL_TIME * sampleRate));
    this.damperResistance = damperResistance;

    const frequencyLimit = Math.min(0.45 * sampleRate, maxPartialFrequency);
    const stringModes = strings.map((string, stringIndex) =>
      createStringModes(
        string,
        sampleRate,
        frequencyLimit,
        maxPartialCount,
        strikeFraction,
        detuneCents?.[stringIndex] ?? 0,
        bridgeConductance,
        directStringGain
      )
    );
    const partialsPerString = Object.freeze(stringModes.map(modes => modes.length));
    const maxActivePartials = Math.max(...partialsPerString);
    validateBridgeStability(stringModes, maxActivePartials);
    const soundboardModes = selectSoundboardModes(soundboard, sampleRate);
    this.layout = Object.freeze({
      stringCount,
      partialsPerString,
      soundboardModeCount: soundboardModes.length
    });
    this.stringOffsets = new Uint32Array(stringCount + 1);
    for (let stringIndex = 0; stringIndex < stringCount; stringIndex++) {
      this.stringOffsets[stringIndex + 1] =
        this.stringOffsets[stringIndex] + partialsPerString[stringIndex];
    }
    this.stringModeCount = this.stringOffsets[stringCount];
    this.modeCount = this.stringModeCount + soundboardModes.length;
    this.firstCoefficients = new Float64Array(this.modeCount);
    this.secondCoefficients = new Float64Array(this.modeCount);
    this.hammerInputs = new Float64Array(this.stringModeCount);
    this.strikeWeights = new Float64Array(this.stringModeCount);
    this.bridgeFeedback = new Float64Array(this.stringModeCount);
    this.bridgeForceWeights = new Float64Array(this.stringModeCount);
    this.directWeights = new Float64Array(this.stringModeCount);
    this.soundboardInputs = new Float64Array(soundboardModes.length);
    this.soundboardRadiationDifferences = new Float64Array(soundboardModes.length);
    this.soundboardRadiationDisplacements = new Float64Array(soundboardModes.length);
    this.displacements = new Float64Array(this.modeCount);
    this.previousDisplacements = new Float64Array(this.modeCount);
    this.summedDisplacementDifferences = new Float64Array(maxActivePartials);
    this.hammerForces = new Float64Array(stringCount);
    this.damperRates = new Float64Array(this.stringModeCount);
    this.modalFrequencies = new Float64Array(this.stringModeCount);
    this.modalDecayRates = new Float64Array(this.stringModeCount);
    this.modalMasses = new Float64Array(this.stringModeCount);
    this.bridgeFeedbackScales = new Float64Array(this.stringModeCount);
    this.dampedFirst = new Float64Array(this.stringModeCount);
    this.dampedSecond = new Float64Array(this.stringModeCount);
    this.dampedHammerInputs = new Float64Array(this.stringModeCount);
    this.dampedBridgeFeedback = new Float64Array(this.stringModeCount);

    for (let stringIndex = 0; stringIndex < stringCount; stringIndex++) {
      const modes = stringModes[stringIndex];
      const offset = this.stringOffsets[stringIndex];
      for (let partialIndex = 0; partialIndex < modes.length; partialIndex++) {
        const mode = modes[partialIndex];
        const modeIndex = offset + partialIndex;
        this.firstCoefficients[modeIndex] = mode.first;
        this.secondCoefficients[modeIndex] = mode.second;
        this.hammerInputs[modeIndex] = mode.hammerInput;
        this.strikeWeights[modeIndex] = mode.strikeWeight;
        this.bridgeFeedback[modeIndex] = mode.bridgeFeedback;
        this.bridgeForceWeights[modeIndex] = mode.bridgeForceWeight;
        this.directWeights[modeIndex] = mode.directWeight;
        this.modalFrequencies[modeIndex] = mode.frequency;
        this.modalDecayRates[modeIndex] = mode.decayRate;
        this.modalMasses[modeIndex] = mode.mass;
        this.bridgeFeedbackScales[modeIndex] = mode.bridgeFeedbackScale;
        const damperWeight =
          damperPosition === 0 || damperPosition === 1
            ? 0
            : Math.sin((partialIndex + 1) * Math.PI * damperPosition);
        // A point dashpot at x_d contributes −R φ_n(x_d)² q̇_n after projecting
        // onto partial n and dropping cross-partial terms. The amplitude decay
        // is R φ_n²/(2 M_n) = R sin²(nπx_d/L)/(μL), with M_n = μL/2.
        this.damperRates[modeIndex] = (damperResistance / (2 * mode.mass)) * damperWeight ** 2;
        if (!Number.isFinite(mode.decayRate + this.damperRates[modeIndex])) {
          throw new RangeError('PianoString damperResistance exceeds the finite modal range');
        }
        if (!this.coupled) {
          // For one string, fold its own resistive bridge load into the two recurrence coefficients.
          this.firstCoefficients[modeIndex] -= mode.bridgeFeedback;
          this.secondCoefficients[modeIndex] += mode.bridgeFeedback;
        }
      }
    }
    if (soundboard) {
      const pressureScale =
        soundboard.radiationWeightUnits === 'relative-pascal-per-modal-velocity'
          ? (soundboard.relativeRadiationOutputGain ?? 1)
          : 1;
      for (let boardIndex = 0; boardIndex < soundboardModes.length; boardIndex++) {
        const sourceIndex = soundboardModes[boardIndex];
        const frequency = soundboard.frequencies[sourceIndex];
        const decayRate = 2 * Math.PI * frequency * soundboard.dampingRatios[sourceIndex];
        const [first, second, input] = computeCoefficients(
          frequency,
          decayRate,
          sampleRate,
          soundboard.modalMasses[sourceIndex]
        );
        const modeIndex = this.stringModeCount + boardIndex;
        this.firstCoefficients[modeIndex] = first;
        this.secondCoefficients[modeIndex] = second;
        this.soundboardInputs[boardIndex] = input * soundboard.driveWeights[sourceIndex];
        const weight = pressureScale * soundboard.radiationWeights[sourceIndex];
        if (weight !== 0) {
          const [difference, displacement] = computeRadiationVelocityCoefficients(
            first,
            second,
            input * sampleRate * soundboard.modalMasses[sourceIndex],
            decayRate,
            sampleRate
          );
          this.soundboardRadiationDifferences[boardIndex] = weight * difference;
          this.soundboardRadiationDisplacements[boardIndex] = weight * displacement;
        }
      }
    }
  }

  /** Duration in seconds of the most recent completed hammer contact. */
  get lastContactDuration(): number {
    return this.lastContactFrames * this.samplePeriod;
  }

  /** Starts a hammer or strike at the voice's fixed strike fraction, with velocity in m/s. */
  excite(event: ExcitationEvent): void {
    if (event.kind !== 'hammer' && event.kind !== 'strike') {
      return;
    }
    const velocity = event.velocity ?? DEFAULT_HAMMER_VELOCITY;
    if (!(velocity > 0 && Number.isFinite(velocity)) || this.stringModeCount === 0) {
      return;
    }
    // A new hammer stroke begins at the first string it would touch, also on a sounding note.
    let firstContactPosition = Infinity;
    for (let stringIndex = 0; stringIndex < this.layout.stringCount; stringIndex++) {
      firstContactPosition = Math.min(
        firstContactPosition,
        this.computeStrikeDisplacement(stringIndex)
      );
    }
    this.hammerPosition = firstContactPosition;
    this.hammerVelocity = velocity;
    this.hammerActive = true;
    this.contactFrames = 0;
    this.silent = false;
    this.damperFallFrame = 0;
    const duration = event.duration;
    this.damperDelay =
      event.kind === 'hammer' && duration !== undefined && duration > 0 && Number.isFinite(duration)
        ? Math.round(duration * this.sampleRate)
        : -1;
    if (this.interactionLayout) {
      this.reboundPosition = -this.hammerPosition;
      this.reboundVelocity = 0;
      this.interactionCompression = 0;
      this.interactionNormalForce = 0;
    }
  }

  /** Adds mono output to the given frames. An idle voice leaves the output untouched. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const blockEnd = frameOffset + frameCount;
    let start = frameOffset;
    while (start < blockEnd && !this.silent) {
      let end = Math.min(start + this.framesUntilStateCheck, blockEnd);
      const damping = this.damperDelay === 0;
      if (this.damperDelay > 0) {
        end = Math.min(end, start + this.damperDelay);
        this.damperDelay -= end - start;
      }
      this.renderActiveBlock(output, start, end, damping);
      this.framesUntilStateCheck -= end - start;
      if (this.framesUntilStateCheck === 0) {
        this.flushSilentState();
        this.framesUntilStateCheck = STATE_CHECK_FRAMES;
      }
      start = end;
    }
    if (this.interactionLayout) {
      this.interactionFrames += frameCount;
      if (start < blockEnd && this.reboundVelocity > 0) {
        this.advanceRebound(blockEnd - start);
      }
    }
    if (start < blockEnd && this.damperDelay >= 0) {
      // A key can release after the string is already silent. Only its position
      // needs advancing in that case; a later strike lifts it before audio resumes.
      const elapsed = blockEnd - start;
      const fallingFrames = Math.max(0, elapsed - this.damperDelay);
      this.damperDelay = Math.max(0, this.damperDelay - elapsed);
      this.damperFallFrame = Math.min(this.damperFallFrames, this.damperFallFrame + fallingFrames);
    }
  }

  /** Enables hammer and damper capture, first-string motion and the soundboard modal section. */
  enableInteractionState(options: InteractionStateOptions = {}): InteractionStateLayout {
    const positions = createProfilePositions(options.profilePointCount ?? 33);
    const partialCount = this.stringOffsets[1];
    this.profileShapes = new Float64Array(positions.length * partialCount);
    this.interactionVelocities = new Float64Array(partialCount);
    for (let point = 1; point < positions.length - 1; point++) {
      for (let partial = 1; partial <= partialCount; partial++) {
        // Stored modal shapes are measured toward the bridge. Reversing the
        // coordinate changes the sign of the even partials.
        const sign = partial % 2 === 0 ? -1 : 1;
        this.profileShapes[point * partialCount + partial - 1] =
          sign * Math.sin(partial * Math.PI * positions[point]);
      }
    }
    this.interactionLayout = createInteractionStateLayout({
      exciterKind: 'hammer',
      displacementKind: 'string-profile',
      displacementCount: positions.length,
      profilePositions: positions,
      elementLength: this.firstStringLength,
      bodyModeCount: this.layout.soundboardModeCount
    });
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
    return this.interactionLayout;
  }

  /** Writes hammer motion (m, m/s), forces (N), damper engagement and string and board motion. */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    const {displacements, previousDisplacements, sampleRate, profileShapes, interactionVelocities} =
      this;
    target.fill(0, offset, offset + INTERACTION_EXCITER_FIELD_COUNT);
    target[offset + FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf('hammer');
    target[offset + FIELD.CONTACT_POSITION] = 1 - this.strikeFraction;
    target[offset + FIELD.CONTACT_POINT_X] = (1 - this.strikeFraction) * this.firstStringLength;
    target[offset + FIELD.CONTACT] = Number(this.interactionNormalForce > 0);
    if (this.interactionFrames > 0) {
      target[offset + FIELD.CONTACT_FRACTION] =
        this.interactionContactFrames / this.interactionFrames;
    }
    // Internal coordinates increase into the string. Report hammer height and
    // velocity along the outward normal. Force/compression are the solve for
    // the sample just advanced; displacement and velocity are its end state.
    const hammerVelocity = this.hammerActive ? -this.hammerVelocity : this.reboundVelocity;
    target[offset + FIELD.EXCITER_POSITION] = this.hammerActive
      ? 0 - this.hammerPosition
      : this.reboundPosition;
    target[offset + FIELD.EXCITER_VELOCITY] = hammerVelocity;
    target[offset + FIELD.COMPRESSION] = this.interactionCompression;
    target[offset + FIELD.NORMAL_FORCE] = this.interactionNormalForce;
    target[offset + FIELD.PEAK_NORMAL_FORCE] = this.peakNormalForce;
    target[offset + FIELD.DAMPER] = this.damperFallFrame / this.damperFallFrames;
    target[offset + FIELD.BRIDGE_FORCE] = this.previousBridgeForce;

    const partialCount = this.stringOffsets[1];
    let strikeVelocity = 0;
    for (let mode = 0; mode < partialCount; mode++) {
      // Backward difference of the displacement recurrence, centered half a sample
      // before the reported instant; this is also the velocity used by the bridge load.
      const velocity = (displacements[mode] - previousDisplacements[mode]) * sampleRate;
      interactionVelocities[mode] = velocity;
      strikeVelocity += this.strikeWeights[mode] * velocity;
    }
    target[offset + FIELD.ELEMENT_DISPLACEMENT] = this.computeStrikeDisplacement(0);
    target[offset + FIELD.ELEMENT_VELOCITY] = strikeVelocity;
    target[offset + FIELD.RELATIVE_VELOCITY] = hammerVelocity + strikeVelocity;
    for (let point = 0; point < layout.displacementCount; point++) {
      let displacement = 0;
      let velocity = 0;
      const shapeOffset = point * partialCount;
      for (let mode = 0; mode < partialCount; mode++) {
        const shape = profileShapes[shapeOffset + mode];
        displacement += shape * displacements[mode];
        velocity += shape * interactionVelocities[mode];
      }
      target[offset + layout.displacementOffset + point] = displacement;
      target[offset + layout.velocityOffset + point] = velocity;
    }
    for (let board = 0; board < layout.bodyModeCount; board++) {
      const mode = this.stringModeCount + board;
      target[offset + layout.bodyDisplacementOffset + board] = displacements[mode];
      target[offset + layout.bodyVelocityOffset + board] =
        (displacements[mode] - previousDisplacements[mode]) * sampleRate;
    }
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }

  /**
   * Writes the modal displacements in metres: each string in order, with increasing partial
   * order within that string, followed by the active soundboard modes in model order.
   */
  getModalAmplitudes(target: Float32Array): void {
    target.set(this.displacements);
  }

  /** Returns the string count, per-string partial counts, and the appended soundboard mode count. */
  getStringModeLayout(): PianoStringModeLayout {
    return this.layout;
  }

  /** Clears string and soundboard motion, feedback history, and hammer state. */
  reset(): void {
    this.displacements.fill(0);
    this.previousDisplacements.fill(0);
    this.summedDisplacementDifferences.fill(0);
    this.hammerForces.fill(0);
    this.hammerPosition = 0;
    this.hammerVelocity = 0;
    this.hammerActive = false;
    this.contactFrames = 0;
    this.lastContactFrames = 0;
    this.previousBridgeForce = 0;
    this.framesUntilStateCheck = STATE_CHECK_FRAMES;
    this.silent = true;
    this.damperDelay = -1;
    this.damperFallFrame = 0;
    this.reboundPosition = this.hammerBlowDistance;
    this.reboundVelocity = 0;
    this.interactionCompression = 0;
    this.interactionNormalForce = 0;
    this.peakNormalForce = 0;
    this.interactionFrames = 0;
    this.interactionContactFrames = 0;
  }

  private computeStrikeDisplacement(stringIndex: number): number {
    let displacement = 0;
    const end = this.stringOffsets[stringIndex + 1];
    for (let modeIndex = this.stringOffsets[stringIndex]; modeIndex < end; modeIndex++) {
      displacement += this.displacements[modeIndex] * this.strikeWeights[modeIndex];
    }
    return displacement;
  }

  private advanceHammer(capture: boolean): void {
    // Chaigne & Askenfelt (1994, doi:10.1121/1.408459) use a compression power law.
    // Reversible elastic felt leaves out the loading history in Stulov's (1995) model.
    let totalForce = 0;
    let maximumCompression = 0;
    for (let stringIndex = 0; stringIndex < this.layout.stringCount; stringIndex++) {
      const compression = this.hammerPosition - this.computeStrikeDisplacement(stringIndex);
      const force = this.hammer.stiffness * Math.max(0, compression) ** this.hammer.exponent;
      this.hammerForces[stringIndex] = force;
      totalForce += force;
      if (capture) {
        maximumCompression = Math.max(maximumCompression, compression);
      }
    }
    if (capture) {
      this.interactionCompression = maximumCompression;
      this.interactionNormalForce = totalForce;
      this.peakNormalForce = Math.max(this.peakNormalForce, totalForce);
      this.interactionContactFrames += Number(totalForce > 0);
    }
    if (totalForce === 0 && this.contactFrames > 0 && this.hammerVelocity <= 0) {
      if (capture) {
        this.reboundPosition = -this.hammerPosition;
        this.reboundVelocity = -this.hammerVelocity;
      }
      this.lastContactFrames = this.contactFrames;
      this.hammerActive = false;
      this.hammerPosition = 0;
      this.hammerVelocity = 0;
      return;
    }
    if (totalForce > 0) {
      this.contactFrames++;
    }
    this.hammerVelocity -= (totalForce / this.hammer.mass) * this.samplePeriod;
    this.hammerPosition += this.hammerVelocity * this.samplePeriod;
  }

  private advanceRebound(frameCount: number): void {
    // Coast with separation velocity until the backcheck/rest stops the hammer
    // at the blow distance. This kinematic return never drives the string modes.
    this.reboundPosition += this.reboundVelocity * frameCount * this.samplePeriod;
    if (this.reboundPosition >= this.hammerBlowDistance) {
      this.reboundPosition = this.hammerBlowDistance;
      this.reboundVelocity = 0;
    }
  }

  private updateDamper(): void {
    // Freeze the current dashpot setting for one sample of the slow fall, then
    // sample the exact constant-damping poles and force response for that setting.
    const engagement = ++this.damperFallFrame / this.damperFallFrames;
    const coefficients = this.dampingCoefficients;
    for (let mode = 0; mode < this.stringModeCount; mode++) {
      writeCoefficients(
        coefficients,
        this.modalFrequencies[mode],
        this.modalDecayRates[mode] + engagement * this.damperRates[mode],
        this.sampleRate,
        this.modalMasses[mode]
      );
      const feedback = this.bridgeFeedbackScales[mode] * coefficients[2];
      this.dampedFirst[mode] = coefficients[0] - (this.coupled ? 0 : feedback);
      this.dampedSecond[mode] = coefficients[1] + (this.coupled ? 0 : feedback);
      this.dampedHammerInputs[mode] = coefficients[2] * this.strikeWeights[mode];
      this.dampedBridgeFeedback[mode] = feedback;
    }
  }

  private renderActiveBlock(
    output: Float32Array,
    start: number,
    end: number,
    damping: boolean
  ): void {
    const {
      firstCoefficients,
      secondCoefficients,
      displacements,
      previousDisplacements,
      stringOffsets,
      hammerInputs,
      hammerForces,
      stringModeCount,
      bridgeFeedback,
      bridgeForceWeights,
      directWeights,
      soundboardInputs,
      soundboardRadiationDifferences,
      soundboardRadiationDisplacements,
      summedDisplacementDifferences,
      sampleRate,
      outputGain,
      coupled
    } = this;
    const {stringCount, soundboardModeCount} = this.layout;
    const capture = this.interactionLayout !== undefined;
    const applyDashpot = damping && this.damperResistance > 0;
    const stringFirst = applyDashpot ? this.dampedFirst : firstCoefficients;
    const stringSecond = applyDashpot ? this.dampedSecond : secondCoefficients;
    const stringInputs = applyDashpot ? this.dampedHammerInputs : hammerInputs;
    const stringFeedback = applyDashpot ? this.dampedBridgeFeedback : bridgeFeedback;
    let previousBridgeForce = this.previousBridgeForce;
    for (let frame = start; frame < end; frame++) {
      if (this.hammerActive) {
        this.advanceHammer(capture);
      } else if (capture && this.reboundVelocity > 0) {
        this.advanceRebound(1);
      }
      if (damping && this.damperFallFrame < this.damperFallFrames) {
        if (applyDashpot) {
          this.updateDamper();
        } else {
          this.damperFallFrame++;
        }
      }
      if (coupled) {
        // Sum previous velocities by partial before any string is advanced. The sample rate
        // factor for the backward difference is already included in bridgeFeedback.
        summedDisplacementDifferences.fill(0);
        for (let stringIndex = 0; stringIndex < stringCount; stringIndex++) {
          const offset = stringOffsets[stringIndex];
          const modeEnd = stringOffsets[stringIndex + 1];
          for (let modeIndex = offset; modeIndex < modeEnd; modeIndex++) {
            summedDisplacementDifferences[modeIndex - offset] +=
              displacements[modeIndex] - previousDisplacements[modeIndex];
          }
        }
      }
      let bridgeForce = 0;
      let directDifference = 0;
      for (let stringIndex = 0; stringIndex < stringCount; stringIndex++) {
        const force = hammerForces[stringIndex];
        const offset = stringOffsets[stringIndex];
        const modeEnd = stringOffsets[stringIndex + 1];
        for (let modeIndex = offset; modeIndex < modeEnd; modeIndex++) {
          const previous = displacements[modeIndex];
          let next =
            stringFirst[modeIndex] * previous +
            stringSecond[modeIndex] * previousDisplacements[modeIndex] +
            stringInputs[modeIndex] * force;
          if (coupled) {
            next -= stringFeedback[modeIndex] * summedDisplacementDifferences[modeIndex - offset];
          }
          previousDisplacements[modeIndex] = previous;
          displacements[modeIndex] = next;
          bridgeForce += bridgeForceWeights[modeIndex] * next;
          directDifference += directWeights[modeIndex] * (next - previous);
        }
      }
      let pressure = sampleRate * directDifference;
      for (let boardIndex = 0; boardIndex < soundboardModeCount; boardIndex++) {
        const modeIndex = stringModeCount + boardIndex;
        const previous = displacements[modeIndex];
        const next =
          firstCoefficients[modeIndex] * previous +
          secondCoefficients[modeIndex] * previousDisplacements[modeIndex] +
          soundboardInputs[boardIndex] * previousBridgeForce;
        previousDisplacements[modeIndex] = previous;
        displacements[modeIndex] = next;
        pressure +=
          soundboardRadiationDifferences[boardIndex] * (next - previous) +
          soundboardRadiationDisplacements[boardIndex] * next;
      }
      previousBridgeForce = bridgeForce;
      const sample = outputGain * pressure;
      if (Math.abs(sample) >= SILENCE_FLOOR) {
        output[frame] += sample;
      }
    }
    this.previousBridgeForce = previousBridgeForce;
  }

  private flushSilentState(): void {
    let active = this.hammerActive;
    for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
      const current = this.displacements[modeIndex];
      const previous = this.previousDisplacements[modeIndex];
      if (Math.abs(current) < SILENCE_FLOOR && Math.abs(previous) < SILENCE_FLOOR) {
        this.displacements[modeIndex] = 0;
        this.previousDisplacements[modeIndex] = 0;
      } else {
        active = true;
      }
    }
    if (!active) {
      this.previousBridgeForce = 0;
      this.silent = true;
    }
  }
}

function createStringModes(
  string: StringPhysicalProperties,
  sampleRate: number,
  frequencyLimit: number,
  maxPartialCount: number,
  strikeFraction: number,
  detuneCents: number,
  bridgeConductance: number,
  directStringGain: number
): StringMode[] {
  const {
    length,
    tension,
    linearDensity,
    diameter,
    youngsModulus,
    frequencyIndependentDecayRate,
    frequencyDependentDecayCoefficient
  } = string;
  if (
    !(
      [length, tension, linearDensity, diameter].every(
        value => Number.isFinite(value) && value > 0
      ) &&
      [youngsModulus, frequencyIndependentDecayRate, frequencyDependentDecayCoefficient].every(
        value => Number.isFinite(value) && value >= 0
      )
    )
  ) {
    throw new RangeError(
      'PianoString requires valid positive string dimensions, tension, and density, and nonnegative stiffness and damping'
    );
  }
  const fundamental = computeStringFundamental(length, tension, linearDensity);
  const inharmonicity = computeStiffStringInharmonicity(string);
  const detuning = 2 ** (detuneCents / 1200);
  const modalMass = (linearDensity * length) / 2;
  const waveImpedance = computeWaveImpedance(tension, linearDensity);
  // Weinreich (1977, doi:10.1121/1.381677): a purely resistive bridge has amplitude reflection
  // (1 − Z₀G)/(1 + Z₀G) ≈ 1 − 2 Z₀G for small Z₀G. One bridge reflection per round
  // trip (f₀ per second) gives amplitude decay σbridge ≈ 2 f₀ Z₀G.
  const bridgeDecayRate = 2 * fundamental * waveImpedance * bridgeConductance;
  if (
    !(
      fundamental > 0 &&
      detuning > 0 &&
      [fundamental, inharmonicity, detuning, bridgeDecayRate].every(Number.isFinite)
    )
  ) {
    throw new RangeError('PianoString string parameters exceed the finite synthesis range');
  }
  const modes: StringMode[] = [];
  for (let partial = 1; partial <= maxPartialCount; partial++) {
    const frequency = detuning * computeStringPartialFrequency(fundamental, inharmonicity, partial);
    if (frequency >= frequencyLimit) {
      break;
    }
    const decayRate = computePartialDecayRate(string, frequency);
    const [first, second, input] = computeCoefficients(frequency, decayRate, sampleRate, modalMass);
    const strikeWeight = Math.sin(partial * Math.PI * strikeFraction);
    const bridgeSign = partial % 2 === 0 ? 1 : -1;
    const bridgeForceWeight = (bridgeSign * tension * partial * Math.PI) / length;
    const bridgeFeedbackScale = 2 * bridgeDecayRate * modalMass * sampleRate;
    modes.push({
      first,
      second,
      strikeWeight,
      hammerInput: input * strikeWeight,
      // The load acts on the common velocity sum, so N matched strings have an added
      // Nσbridge decay in phase and no bridge decay when their velocities sum to zero.
      bridgeFeedback: bridgeFeedbackScale * input,
      bridgeForceWeight,
      // A small broadband direct path uses the bridge-facing traveling-wave velocity.
      // Convert slope force to its velocity scale with Z₀, and q to q̇ with angular frequency.
      directWeight:
        (directStringGain * bridgeForceWeight) / (2 * Math.PI * frequency * waveImpedance),
      frequency,
      decayRate,
      mass: modalMass,
      bridgeFeedbackScale
    });
  }
  return modes;
}

function validateBridgeStability(strings: readonly StringMode[][], maxPartials: number): void {
  for (let partialIndex = 0; partialIndex < maxPartials; partialIndex++) {
    // After diagonal rescaling by sqrt(feedback), the coupled recurrence matrices are
    // symmetric. The scalar Jury conditions then apply to each eigenvector's quadratic.
    // At z = −1 the requirement is diag(1 + a₁ − a₂) > 2 uuᵀ, u = sqrt(feedback).
    // At +1 feedback cancels, and the third condition follows from −a₂ ≤ 1.
    let stabilityLimit = 0;
    for (const modes of strings) {
      const mode = modes[partialIndex];
      if (mode) {
        stabilityLimit += (2 * mode.bridgeFeedback) / (1 + mode.first - mode.second);
      }
    }
    if (!(stabilityLimit < 1)) {
      throw new RangeError(
        'PianoString bridgeConductance exceeds the stable explicit feedback limit'
      );
    }
  }
}

function selectSoundboardModes(soundboard: SoundboardModel | false, sampleRate: number): number[] {
  const indices: number[] = [];
  if (soundboard) {
    if (soundboard.radiationWeightUnits === 'newton-per-modal-displacement') {
      throw new RangeError('PianoString soundboard requires pressure weights.');
    }
    if (
      soundboard.radiationWeightUnits === 'relative-pascal-per-modal-velocity' &&
      !Number.isFinite(soundboard.relativeRadiationOutputGain ?? 1)
    ) {
      throw new RangeError('PianoString soundboard relativeRadiationOutputGain must be finite.');
    }
    const {modeCount, frequencies, modalMasses, dampingRatios, driveWeights, radiationWeights} =
      soundboard;
    if (
      !Number.isSafeInteger(modeCount) ||
      modeCount < 0 ||
      [frequencies, modalMasses, dampingRatios, driveWeights, radiationWeights].some(
        values => values.length !== modeCount
      )
    ) {
      throw new RangeError('PianoString soundboard arrays must match the mode count');
    }
    for (let index = 0; index < modeCount; index++) {
      const frequency = frequencies[index];
      if (
        !(
          frequency > 0 &&
          modalMasses[index] > 0 &&
          dampingRatios[index] >= 0 &&
          [
            frequency,
            modalMasses[index],
            dampingRatios[index],
            driveWeights[index],
            radiationWeights[index]
          ].every(Number.isFinite)
        )
      ) {
        throw new RangeError(
          'PianoString soundboard modes require finite weights, positive mass and frequency, and nonnegative damping'
        );
      }
      if (frequency < 0.45 * sampleRate) {
        indices.push(index);
      }
    }
  }
  return indices;
}

function computeCoefficients(
  frequency: number,
  decayRate: number,
  sampleRate: number,
  mass: number
): ResonatorCoefficients {
  const coefficients: [number, number, number] = [0, 0, 0];
  writeCoefficients(coefficients, frequency, decayRate, sampleRate, mass);
  return coefficients;
}

function writeCoefficients(
  target: Float64Array | [number, number, number],
  frequency: number,
  decayRate: number,
  sampleRate: number,
  mass: number
): void {
  const angularStep = (2 * Math.PI * frequency) / sampleRate;
  const decayStep = decayRate / sampleRate;
  const radius = Math.exp(-decayStep);
  target[1] = -(radius ** 2);
  const inputScale = 1 / (mass * sampleRate ** 2);
  // Same impulse-invariant update as ModalResonatorBank: sampling the displacement
  // impulse response gives a zero at t = 0, so the drive is delayed one sample.
  if (decayStep < angularStep) {
    const dampedStep = Math.sqrt((angularStep - decayStep) * (angularStep + decayStep));
    target[0] = 2 * radius * Math.cos(dampedStep);
    target[2] = radius * (Math.sin(dampedStep) / dampedStep) * inputScale;
    return;
  }
  if (decayStep === angularStep) {
    target[0] = 2 * radius;
    target[2] = radius * inputScale;
    return;
  }
  const separation = Math.sqrt((decayStep - angularStep) * (decayStep + angularStep));
  const slowPole = Math.exp(-(angularStep ** 2) / (decayStep + separation));
  target[0] = slowPole * (1 + Math.exp(-2 * separation));
  target[2] = ((slowPole * -Math.expm1(-2 * separation)) / (2 * separation)) * inputScale;
}
