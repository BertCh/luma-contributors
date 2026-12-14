// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MATERIALS, type ModalModel, type Vector3Tuple} from '../modal-analysis/index';
import {
  COUPLED_TUBE_STEP_LENGTH,
  CoupledModalTube,
  MODAL_CONTACT_MAXIMUM_SUBSTEPS,
  advanceCoupledTubeRow
} from './coupled-modal-tube';
import type {ExcitationEvent} from './excitation';
import {MALLETS, type MalletProperties, computeHertzianContact} from './hertzian-contact';
import {
  INTERACTION_FIELD,
  type InteractionStateLayout,
  type InteractionStateOptions,
  type InteractionStateVoice,
  createInteractionStateLayout
} from './interaction-state';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';

const FIELD = INTERACTION_FIELD;
const PULSE_COUNT = 4;
/** Flushes dormant modal coordinates and tube history below this absolute floor. @internal */
export const MODAL_SILENCE_FLOOR = 1e-15;
/** Maximum frames between checks for dormant modal coordinates. @internal */
export const MODAL_STATE_CHECK_FRAMES = 128;
// Levine and Schwinger's low-frequency end correction for an unflanged circular pipe.
const TUBE_END_CORRECTION = 0.61;

/** Closed quarter-wave resonator driven by the first structural mode of the bar. */
export interface TubeResonatorProperties {
  /** Physical tube length in metres, including neither end correction nor clearance. */
  length: number;
  /** Inside radius at the open mouth in metres. */
  radius: number;
  /** Legacy drive gain, or effective fraction of the tube area with two-way coupling. Defaults to 0.6. */
  coupling?: number;
  /** Overrides total tube loss. Defaults to 40 for the one-way model and to physical losses for two-way coupling. Use Infinity for a lossless two-way tube. */
  qualityFactor?: number;
  /** Enables reciprocal bar–tube loading. Defaults to false. */
  twoWayCoupling?: boolean;
  /** Retunes the bar stiffness to the original fundamental. Defaults to true with two-way coupling. */
  compensatePitch?: boolean;
}

/** Audio and excitation settings for the bank. */
export interface ModalResonatorBankOptions {
  /** Render rate in samples per second. Modes at or above 45% of this rate are disabled. */
  sampleRate: number;
  /** Elastic contact properties in SI units. Defaults to hard rubber outside the factories. */
  mallet?: MalletProperties;
  /** Linear gain on the summed pressure (absolute or model-relative). Defaults to 1. */
  outputGain?: number;
  /**
   * Direct modal radiation. Defaults to 'velocity'. 'acceleration' divides modal
   * acceleration by the undamped angular frequency (rad/s), which is the velocity
   * response's resonance frequency. Zero-frequency modes give no direct acceleration
   * pressure. Both laws drive the tube with velocity. Acceleration radiation uses
   * the tube's volume-flow derivative, normalized against the velocity reference gain.
   */
  radiationLaw?: 'velocity' | 'acceleration';
  /** Optional quarter-wave tube with its dimensions in metres. */
  tubeResonator?: TubeResonatorProperties;
  /** Fallback vertex when the event has no usable position. Defaults to 0. */
  excitationVertexIndex?: number;
  /** Dynamic Hertz contact or a prescribed half-sine pulse. Defaults to 'dynamic'. */
  contactModel?: 'dynamic' | 'half-sine';
}

/** Inverts the closed quarter-wave resonance at frequency in hertz for the tube length in metres. */
export function solveTubeLength(frequency: number, radius: number): number {
  const length = SPEED_OF_SOUND_IN_AIR / (4 * frequency) - TUBE_END_CORRECTION * radius;
  if (!(frequency > 0 && radius > 0 && length > 0 && Number.isFinite(length))) {
    throw new RangeError(
      'solveTubeLength requires a positive frequency and radius with a positive tube length'
    );
  }
  return length;
}

/** Modal percussion voice with dynamic or prescribed contact force in newtons. */
export class ModalResonatorBank implements InteractionStateVoice {
  /** Render rate in samples per second. */
  readonly sampleRate: number;
  /** Number of structural displacement modes, including any disabled by the sample rate. */
  readonly modeCount: number;

  private readonly firstCoefficients: Float64Array;
  private readonly secondCoefficients: Float64Array;
  private readonly inputCoefficients: Float64Array;
  private readonly displacements: Float64Array;
  private readonly previousDisplacements: Float64Array;
  private readonly radiation: Float64Array;
  private readonly radiationDifferences: Float64Array;
  private readonly radiationDisplacements: Float64Array;
  private readonly acceleration?: {
    angularFrequencies: Float64Array;
    dampingGains: Float64Array;
    forceGains: Float64Array;
    endForces: Float64Array;
  };
  private readonly forceGains: Float64Array;
  private readonly pulseStarts = new Float64Array(PULSE_COUNT);
  private readonly pulseDurations = new Float64Array(PULSE_COUNT);
  private readonly pulseScales = new Float64Array(PULSE_COUNT);
  private readonly previousForces = new Float64Array(PULSE_COUNT);
  private readonly mallet: MalletProperties;
  private readonly outputGain: number;
  private readonly excitationVertexIndex: number;
  private readonly meshCenter: Vector3Tuple;
  private readonly longestAxis: number;
  private readonly longestAxisLength: number;
  private readonly dynamicContact?: DynamicMalletContact;
  private readonly tubeFirstCoefficient: number;
  private readonly tubeSecondCoefficient: number;
  private readonly tubeInputCoefficient: number;
  private readonly tubePressureScale: number;
  private readonly tubeRadiation?: ReturnType<typeof computeModalTubeAccelerationGains>;
  private readonly coupledTube?: CoupledModalTube;
  private readonly pulseTubeForceGains?: Float64Array;
  private pulseTubeVelocity = 0;
  private tubePressure = 0;
  private previousTubePressure = 0;
  private previousTubeDrive = 0;
  private frame = 0;
  private silent = true;
  private interactionLayout?: InteractionStateLayout;
  private captureInteraction = false;
  private interactionStartFrame = 0;
  private contactSamples = 0;
  private peakNormalForce = 0;
  private latestSlot = -1;
  private latestVertex = 0;
  private latestPulseForce = 0;
  private latestPulseForceFrame = -1;

  /** Creates a voice from a mesh and structural modes with frequencies in hertz. */
  constructor(
    private readonly model: ModalModel,
    options: ModalResonatorBankOptions
  ) {
    const {sampleRate, tubeResonator, contactModel = 'dynamic'} = options;
    if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
      throw new RangeError('ModalResonatorBank sampleRate must be positive and finite');
    }
    if (model.radiationWeightUnits === 'newton-per-modal-displacement') {
      throw new RangeError(
        'ModalResonatorBank requires pressure weights. Route bridge forces through a radiating body.'
      );
    }
    this.sampleRate = sampleRate;
    this.modeCount = model.modeCount;
    this.mallet = options.mallet ?? MALLETS['rubber-hard'];
    this.outputGain =
      (options.outputGain ?? 1) *
      (model.radiationWeightUnits === 'relative-pascal-per-modal-velocity'
        ? (model.relativeRadiationOutputGain ?? 1)
        : 1);
    this.excitationVertexIndex = options.excitationVertexIndex ?? 0;
    const {center, axis, axisLength} = computeMeshBounds(model);
    this.meshCenter = center;
    this.longestAxis = axis;
    this.longestAxisLength = axisLength;
    this.firstCoefficients = new Float64Array(this.modeCount);
    this.secondCoefficients = new Float64Array(this.modeCount);
    this.inputCoefficients = new Float64Array(this.modeCount);
    this.displacements = new Float64Array(this.modeCount);
    this.previousDisplacements = new Float64Array(this.modeCount);
    this.radiation = new Float64Array(this.modeCount);
    this.radiationDifferences = new Float64Array(this.modeCount);
    this.radiationDisplacements = new Float64Array(this.modeCount);
    this.forceGains = new Float64Array(PULSE_COUNT * this.modeCount);
    if (options.radiationLaw === 'acceleration') {
      this.acceleration = {
        angularFrequencies: new Float64Array(this.modeCount),
        dampingGains: new Float64Array(this.modeCount),
        forceGains: new Float64Array(this.modeCount),
        endForces: new Float64Array(this.modeCount)
      };
    }
    for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
      const frequency = model.frequencies[modeIndex];
      if (frequency > 0 && frequency < 0.45 * sampleRate) {
        const dampingRatio = model.dampingRatios[modeIndex];
        const [first, second, input] = computeCoefficients(frequency, dampingRatio, sampleRate);
        this.firstCoefficients[modeIndex] = first;
        this.secondCoefficients[modeIndex] = second;
        this.inputCoefficients[modeIndex] = input;
        this.radiation[modeIndex] = model.radiationWeights[modeIndex];
        if (this.acceleration && this.radiation[modeIndex] !== 0) {
          const angularFrequency = 2 * Math.PI * frequency;
          this.acceleration.angularFrequencies[modeIndex] = angularFrequency;
          this.acceleration.dampingGains[modeIndex] = 2 * dampingRatio;
          this.acceleration.forceGains[modeIndex] =
            1 / (model.modalMasses?.[modeIndex] ?? 1) / angularFrequency;
        }
        if (contactModel === 'half-sine' && this.radiation[modeIndex] !== 0) {
          const [difference, displacement] = computeRadiationVelocityCoefficients(
            first,
            second,
            input * sampleRate,
            2 * Math.PI * frequency * dampingRatio,
            sampleRate
          );
          this.radiationDifferences[modeIndex] = this.radiation[modeIndex] * difference;
          this.radiationDisplacements[modeIndex] = this.radiation[modeIndex] * displacement;
        }
      }
    }
    if (tubeResonator?.twoWayCoupling) {
      this.coupledTube = computeCoupledModalTube(
        model,
        tubeResonator,
        sampleRate,
        contactModel === 'dynamic',
        center
      );
      if (this.coupledTube && contactModel === 'half-sine') {
        this.pulseTubeForceGains = new Float64Array(PULSE_COUNT);
      }
    }
    if (contactModel === 'dynamic') {
      this.dynamicContact = new DynamicMalletContact(
        model,
        this.mallet,
        sampleRate,
        this.displacements,
        this.coupledTube
      );
      for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
        if (model.frequencies[modeIndex] === 0) {
          this.radiation[modeIndex] = model.radiationWeights[modeIndex];
        }
      }
    }

    [
      this.tubeFirstCoefficient,
      this.tubeSecondCoefficient,
      this.tubeInputCoefficient,
      this.tubePressureScale
    ] =
      tubeResonator && !tubeResonator.twoWayCoupling
        ? computeModalTubeCoefficients(model, tubeResonator, sampleRate, this.radiation[0], center)
        : [0, 0, 0, 0];
    if (tubeResonator && this.acceleration && this.tubeInputCoefficient !== 0) {
      this.tubeRadiation = computeModalTubeAccelerationGains(
        tubeResonator,
        sampleRate,
        model.frequencies[0]
      );
    }
  }

  /**
   * Starts a strike or hammer at the next render frame. The impact velocity is in metres per
   * second. Without velocity, force in newtons implies a dynamic impact speed via rigid Hertz
   * theory or sets the half-sine peak directly. The default speed is 1 m/s. Only half-sine
   * pulses accept a duration override in seconds. A fifth concurrent hit replaces the oldest.
   */
  excite(event: ExcitationEvent): void {
    if (event.kind !== 'strike' && event.kind !== 'hammer') {
      return;
    }
    const vertex = this.resolveExcitationVertex(event);
    if (vertex < 0 || vertex >= this.model.vertexCount || !Number.isInteger(vertex)) {
      throw new RangeError('ModalResonatorBank strike vertexIndex is outside the model');
    }
    if (this.dynamicContact) {
      if (this.dynamicContact.excite(event, vertex, this.frame)) {
        this.latestVertex = vertex;
        this.silent = false;
      }
      return;
    }
    const velocity = event.velocity ?? 1;
    if (!(velocity > 0 && Number.isFinite(velocity))) {
      return;
    }
    // For models with no material data, approximate the target as a stiff steel half-space.
    const material = this.model.material ?? MATERIALS.steel;
    const shapeOffset = vertex * this.modeCount;
    let inverseTargetMass = 0;
    for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
      if (this.inputCoefficients[modeIndex] !== 0) {
        const shape = this.model.modeShapes[shapeOffset + modeIndex];
        inverseTargetMass += shape ** 2 / (this.model.modalMasses?.[modeIndex] ?? 1);
      }
    }
    // Local inertance of the retained modes, with unit masses for mass-normalized shapes.
    // This treats the band-limited target as a free mass over the brief contact.
    const contact = computeHertzianContact({
      mallet: this.mallet,
      surfaceYoungsModulus: material.youngsModulus,
      surfacePoissonRatio: material.poissonRatio,
      impactVelocity: velocity,
      effectiveTargetMass: 1 / inverseTargetMass
    });
    const durationSeconds = event.duration ?? contact.contactDuration;
    const duration = durationSeconds * this.sampleRate;
    const peakForce =
      event.velocity === undefined && event.force !== undefined
        ? event.force
        : (Math.PI * contact.impulse) / (2 * durationSeconds);
    if (
      !(duration > 0 && Number.isFinite(duration) && peakForce > 0 && Number.isFinite(peakForce))
    ) {
      return;
    }

    let slot = 0;
    for (let pulseIndex = 0; pulseIndex < PULSE_COUNT; pulseIndex++) {
      if (this.pulseDurations[pulseIndex] === 0 && this.previousForces[pulseIndex] === 0) {
        slot = pulseIndex;
        break;
      }
      if (this.pulseStarts[pulseIndex] < this.pulseStarts[slot]) {
        slot = pulseIndex;
      }
    }
    this.pulseStarts[slot] = this.frame;
    this.pulseDurations[slot] = duration;
    this.pulseScales[slot] = (2 * peakForce * duration) / Math.PI;
    this.previousForces[slot] = 0;
    this.latestSlot = slot;
    this.latestVertex = vertex;
    this.latestPulseForce = 0;
    this.contactSamples = 0;
    this.peakNormalForce = 0;
    if (this.pulseTubeForceGains) {
      this.pulseTubeForceGains[slot] = this.model.modeShapes[shapeOffset];
    }
    const gainOffset = slot * this.modeCount;
    for (let modeIndex = 0; modeIndex < this.modeCount; modeIndex++) {
      this.forceGains[gainOffset + modeIndex] =
        (this.inputCoefficients[modeIndex] * this.model.modeShapes[shapeOffset + modeIndex]) /
        (this.model.modalMasses?.[modeIndex] ?? 1);
    }
    this.silent = false;
  }

  /** Adds dimensionless mono output into the requested frame range without allocating. */
  renderBlock(output: Float32Array, frameOffset: number, frameCount: number): void {
    const blockEnd = frameOffset + frameCount;
    let start = frameOffset;
    while (start < blockEnd && !this.silent) {
      const end = Math.min(start + MODAL_STATE_CHECK_FRAMES, blockEnd);
      if (this.dynamicContact) {
        this.renderDynamicBlock(this.dynamicContact, output, start, end);
      } else {
        this.renderActiveBlock(output, start, end);
      }
      this.flushSilentState();
      start = end;
    }
    this.frame += blockEnd - start;
  }

  /** Writes modal displacement coordinates in the model's normalization into the target array. */
  getModalAmplitudes(target: Float32Array): void {
    target.set(this.displacements);
  }

  /**
   * Returns combined fundamental and tube energies in joules and instantaneous loss in watts.
   * barLossPower includes all damping supplied in the bar model. Returns undefined without
   * an active two-way fundamental and tube.
   */
  getTubeEnergy(): ReturnType<CoupledModalTube['getEnergy']> | undefined {
    return this.coupledTube?.getEnergy(
      this.displacements[0],
      this.dynamicContact?.velocities[0] ?? this.pulseTubeVelocity
    );
  }

  /** @internal Coupled poles in bar/tube order and the uncompensated pull in cents. */
  getTubeTuning(): Pick<CoupledModalTube, 'poles' | 'pitchPullCents'> | undefined {
    const tube = this.coupledTube;
    return tube && {poles: tube.poles, pitchPullCents: tube.pitchPullCents};
  }

  /** Enables interaction capture for the mallet and the structural modal coordinates. */
  enableInteractionState(_options?: InteractionStateOptions): InteractionStateLayout {
    if (!this.interactionLayout) {
      this.interactionLayout = createInteractionStateLayout({
        exciterKind: 'mallet',
        displacementKind: 'modal',
        displacementCount: this.modeCount
      });
      this.captureInteraction = true;
      this.interactionStartFrame = this.frame;
      if (this.dynamicContact) {
        this.dynamicContact.captureInteraction = true;
      }
    }
    return this.interactionLayout;
  }

  /**
   * Writes the latest strike and modal state at the render clock. Position and velocity use
   * metres and m/s. Dynamic compression and compression rate are evaluated at the same
   * midpoint as the reported last-substep force in newtons. For half-sine pulses, exciter
   * kinematics are zero and modal velocity is the legacy backward difference. Tube pressure
   * in pascals uses that same backward difference on the lumped acoustic response.
   */
  writeInteractionState(target: Float32Array, offset: number): void {
    const layout = this.interactionLayout;
    if (!layout) {
      return;
    }
    target.fill(0, offset, offset + layout.displacementOffset);
    const dynamic = this.dynamicContact;
    const vertex = this.latestVertex;
    const {modeCount, displacements, previousDisplacements, sampleRate} = this;
    const {modeShapes, vertexPositions} = this.model;
    const shapeOffset = vertex * modeCount;
    const hasStrike = dynamic ? dynamic.latestSlot >= 0 : this.latestSlot >= 0;
    const periodFrames = this.frame - this.interactionStartFrame;
    target[offset + FIELD.EXCITER_KIND] = 1;
    target[offset + FIELD.RESONATOR_PRESSURE] = this.coupledTube
      ? this.coupledTube.pressureScale * this.coupledTube.pressure
      : this.tubePressureScale * (this.tubePressure - this.previousTubePressure);
    let elementDisplacement = 0;
    let elementVelocity = 0;
    const displacementOffset = offset + layout.displacementOffset;
    const velocityOffset = offset + layout.velocityOffset;
    if (dynamic) {
      const {velocities} = dynamic;
      target.set(displacements, displacementOffset);
      target.set(velocities, velocityOffset);
      if (hasStrike) {
        for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
          const shape = modeShapes[shapeOffset + modeIndex];
          elementDisplacement += shape * displacements[modeIndex];
          elementVelocity += shape * velocities[modeIndex];
        }
      }
    } else {
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        const displacement = displacements[modeIndex];
        const velocity =
          modeIndex === 0 && this.coupledTube
            ? this.pulseTubeVelocity
            : (displacement - previousDisplacements[modeIndex]) * sampleRate;
        target[displacementOffset + modeIndex] = displacement;
        target[velocityOffset + modeIndex] = velocity;
        if (hasStrike) {
          const shape = modeShapes[shapeOffset + modeIndex];
          elementDisplacement += shape * displacement;
          elementVelocity += shape * velocity;
        }
      }
    }
    if (hasStrike) {
      const pointOffset = 3 * vertex;
      target[offset + FIELD.CONTACT_POINT_X] = vertexPositions[pointOffset];
      target[offset + FIELD.CONTACT_POINT_Y] = vertexPositions[pointOffset + 1];
      target[offset + FIELD.CONTACT_POINT_Z] = vertexPositions[pointOffset + 2];
      if (this.longestAxisLength > 0) {
        const relativePosition =
          (vertexPositions[pointOffset + this.longestAxis] - this.meshCenter[this.longestAxis]) /
            this.longestAxisLength +
          0.5;
        target[offset + FIELD.CONTACT_POSITION] = Math.max(0, Math.min(1, relativePosition));
      }
      target[offset + FIELD.ELEMENT_DISPLACEMENT] = elementDisplacement;
      target[offset + FIELD.ELEMENT_VELOCITY] = elementVelocity;
    }
    if (dynamic) {
      dynamic.writeInteractionState(target, offset, this.frame, periodFrames, elementVelocity);
    } else {
      const force = this.latestPulseForceFrame === this.frame ? this.latestPulseForce : 0;
      target[offset + FIELD.CONTACT] = Number(force > 0);
      target[offset + FIELD.NORMAL_FORCE] = force;
      target[offset + FIELD.PEAK_NORMAL_FORCE] = this.peakNormalForce;
      if (periodFrames > 0) {
        target[offset + FIELD.CONTACT_FRACTION] = this.contactSamples / periodFrames;
      }
      this.peakNormalForce = 0;
      this.contactSamples = 0;
    }
    this.interactionStartFrame = this.frame;
  }

  /** Clears displacements, pulse history, tube response and the elapsed sample clock. */
  reset(): void {
    this.displacements.fill(0);
    this.previousDisplacements.fill(0);
    this.tubePressure = 0;
    this.previousTubePressure = 0;
    this.previousTubeDrive = 0;
    this.pulseTubeVelocity = 0;
    if (this.coupledTube) {
      this.coupledTube.pressure = 0;
      this.coupledTube.flow = 0;
    }
    this.pulseDurations.fill(0);
    this.previousForces.fill(0);
    this.dynamicContact?.reset();
    this.latestSlot = -1;
    this.latestPulseForce = 0;
    this.latestPulseForceFrame = -1;
    this.contactSamples = 0;
    this.peakNormalForce = 0;
    this.interactionStartFrame = 0;
    this.frame = 0;
    this.silent = true;
  }

  private renderActiveBlock(output: Float32Array, start: number, end: number): void {
    const {
      modeCount,
      firstCoefficients,
      secondCoefficients,
      displacements,
      previousDisplacements,
      radiation,
      radiationDifferences,
      radiationDisplacements,
      acceleration,
      tubeRadiation,
      coupledTube,
      pulseTubeForceGains,
      forceGains,
      previousForces,
      outputGain
    } = this;
    let tubePressure = this.tubePressure;
    let previousTubePressure = this.previousTubePressure;
    let previousTubeDrive = this.previousTubeDrive;
    const renderTube = this.tubeInputCoefficient !== 0;
    for (let sampleIndex = start; sampleIndex < end; sampleIndex++) {
      let pressure = 0;
      let fundamentalPressure = 0;
      const firstForce = previousForces[0];
      const secondForce = previousForces[1];
      const thirdForce = previousForces[2];
      const fourthForce = previousForces[3];
      const striking =
        firstForce !== 0 || secondForce !== 0 || thirdForce !== 0 || fourthForce !== 0;
      if (coupledTube) {
        const force =
          striking && pulseTubeForceGains
            ? firstForce * pulseTubeForceGains[0] +
              secondForce * pulseTubeForceGains[1] +
              thirdForce * pulseTubeForceGains[2] +
              fourthForce * pulseTubeForceGains[3]
            : 0;
        this.pulseTubeVelocity = advanceCoupledState(
          coupledTube,
          coupledTube.sampleStep,
          0,
          displacements,
          this.pulseTubeVelocity,
          force
        );
        pressure =
          radiation[0] *
          (acceleration
            ? getCoupledAcceleration(coupledTube, displacements[0], this.pulseTubeVelocity, force)
            : this.pulseTubeVelocity);
      }
      for (let modeIndex = coupledTube ? 1 : 0; modeIndex < modeCount; modeIndex++) {
        const previous = displacements[modeIndex];
        let displacement =
          firstCoefficients[modeIndex] * previous +
          secondCoefficients[modeIndex] * previousDisplacements[modeIndex];
        if (striking) {
          displacement +=
            firstForce * forceGains[modeIndex] +
            secondForce * forceGains[modeCount + modeIndex] +
            thirdForce * forceGains[2 * modeCount + modeIndex] +
            fourthForce * forceGains[3 * modeCount + modeIndex];
        }
        const velocityPressure =
          radiationDifferences[modeIndex] * (displacement - previous) +
          radiationDisplacements[modeIndex] * displacement;
        // The legacy half-sine injects boundary impulses. At the sampled end of
        // the interval the state is free, before the next impulse changes velocity.
        pressure += acceleration
          ? -acceleration.angularFrequencies[modeIndex] * displacement * radiation[modeIndex] -
            acceleration.dampingGains[modeIndex] * velocityPressure
          : velocityPressure;
        if (modeIndex === 0) {
          fundamentalPressure = velocityPressure;
        }
        previousDisplacements[modeIndex] = previous;
        displacements[modeIndex] = displacement;
      }
      if (coupledTube) pressure += coupledTube.getRadiation(Boolean(acceleration));
      if (renderTube) {
        const nextTubePressure =
          this.tubeFirstCoefficient * tubePressure +
          this.tubeSecondCoefficient * previousTubePressure +
          this.tubeInputCoefficient * previousTubeDrive;
        previousTubePressure = tubePressure;
        tubePressure = nextTubePressure;
        previousTubeDrive = fundamentalPressure;
        pressure += tubeRadiation
          ? tubeRadiation[0] * (tubePressure - previousTubePressure) +
            tubeRadiation[1] * tubePressure
          : tubePressure;
      }
      const sample = outputGain * pressure;
      if (Math.abs(sample) >= 1e-30) {
        output[sampleIndex] += sample;
      }

      if (this.captureInteraction) {
        this.latestPulseForce = previousForces[this.latestSlot];
        if (this.latestPulseForce > 0) {
          this.contactSamples++;
          this.peakNormalForce = Math.max(this.peakNormalForce, this.latestPulseForce);
        }
      } else if (sampleIndex === end - 1) {
        this.latestPulseForce = previousForces[this.latestSlot];
      }
      for (let pulseIndex = 0; pulseIndex < PULSE_COUNT; pulseIndex++) {
        const duration = this.pulseDurations[pulseIndex];
        previousForces[pulseIndex] = 0;
        if (duration > 0) {
          const elapsed = this.frame - this.pulseStarts[pulseIndex];
          const next = Math.min(elapsed + 1, duration);
          // Average the half-sine over one sample interval so even a sub-sample pulse retains
          // its impulse. The recurrence uses this force on the next sample.
          previousForces[pulseIndex] =
            this.pulseScales[pulseIndex] *
            Math.sin((Math.PI * (next + elapsed)) / (2 * duration)) *
            Math.sin((Math.PI * (next - elapsed)) / (2 * duration));
          if (next === duration) {
            this.pulseDurations[pulseIndex] = 0;
          }
        }
      }
      this.frame++;
    }
    this.tubePressure = tubePressure;
    this.previousTubePressure = previousTubePressure;
    this.previousTubeDrive = previousTubeDrive;
    this.latestPulseForceFrame = this.frame;
  }

  private renderDynamicBlock(
    dynamic: DynamicMalletContact,
    output: Float32Array,
    start: number,
    end: number
  ): void {
    const {
      displacements,
      radiation,
      acceleration,
      modeCount,
      outputGain,
      tubeRadiation,
      coupledTube
    } = this;
    const {velocities, fullSample} = dynamic;
    const {displacement, displacementFromVelocity, velocityFromDisplacement, velocity} = fullSample;
    let tubePressure = this.tubePressure;
    let previousTubePressure = this.previousTubePressure;
    let previousTubeDrive = this.previousTubeDrive;
    const renderTube = this.tubeInputCoefficient !== 0;
    for (let sampleIndex = start; sampleIndex < end; sampleIndex++) {
      let pressure = 0;
      if (dynamic.activeCount > 0) {
        dynamic.advanceContact(this.frame, acceleration?.endForces);
        if (coupledTube) {
          pressure =
            radiation[0] *
            (acceleration
              ? getCoupledAcceleration(
                  coupledTube,
                  displacements[0],
                  velocities[0],
                  acceleration.endForces[0]
                )
              : velocities[0]);
        }
        for (let modeIndex = coupledTube ? 1 : 0; modeIndex < modeCount; modeIndex++) {
          const speed = velocities[modeIndex];
          // q̈/ω = F/(mω) − 2ζq̇ − ωq, evaluated under the last substep's force.
          const radiationSpeed = acceleration
            ? acceleration.forceGains[modeIndex] * acceleration.endForces[modeIndex] -
              acceleration.dampingGains[modeIndex] * speed -
              acceleration.angularFrequencies[modeIndex] * displacements[modeIndex]
            : speed;
          pressure += radiation[modeIndex] * radiationSpeed;
        }
      } else {
        if (coupledTube) {
          velocities[0] = advanceCoupledState(
            coupledTube,
            coupledTube.sampleStep,
            0,
            displacements,
            velocities[0],
            0
          );
          pressure =
            radiation[0] *
            (acceleration
              ? getCoupledAcceleration(coupledTube, displacements[0], velocities[0], 0)
              : velocities[0]);
        }
        for (let modeIndex = coupledTube ? 1 : 0; modeIndex < modeCount; modeIndex++) {
          const coordinate = displacements[modeIndex];
          const speed = velocities[modeIndex];
          displacements[modeIndex] =
            displacement[modeIndex] * coordinate + displacementFromVelocity[modeIndex] * speed;
          const nextVelocity =
            velocityFromDisplacement[modeIndex] * coordinate + velocity[modeIndex] * speed;
          velocities[modeIndex] = nextVelocity;
          const radiationSpeed = acceleration
            ? -acceleration.dampingGains[modeIndex] * nextVelocity -
              acceleration.angularFrequencies[modeIndex] * displacements[modeIndex]
            : nextVelocity;
          pressure += radiation[modeIndex] * radiationSpeed;
        }
      }
      if (coupledTube) pressure += coupledTube.getRadiation(Boolean(acceleration));
      if (renderTube) {
        const nextTubePressure =
          this.tubeFirstCoefficient * tubePressure +
          this.tubeSecondCoefficient * previousTubePressure +
          this.tubeInputCoefficient * previousTubeDrive;
        previousTubePressure = tubePressure;
        tubePressure = nextTubePressure;
        previousTubeDrive = modeCount > 0 ? radiation[0] * velocities[0] : 0;
        pressure += tubeRadiation
          ? tubeRadiation[0] * (tubePressure - previousTubePressure) +
            tubeRadiation[1] * tubePressure
          : tubePressure;
      }
      const sample = outputGain * pressure;
      if (Math.abs(sample) >= 1e-30) {
        output[sampleIndex] += sample;
      }
      this.frame++;
    }
    this.tubePressure = tubePressure;
    this.previousTubePressure = previousTubePressure;
    this.previousTubeDrive = previousTubeDrive;
  }

  private flushSilentState(): void {
    const dynamic = this.dynamicContact;
    let silent = !dynamic?.activeCount;
    for (let pulseIndex = 0; pulseIndex < PULSE_COUNT; pulseIndex++) {
      if (this.pulseDurations[pulseIndex] > 0 || this.previousForces[pulseIndex] !== 0) {
        silent = false;
        break;
      }
    }
    if (
      Math.max(
        Math.abs(this.tubePressure),
        Math.abs(this.previousTubePressure),
        Math.abs(this.previousTubeDrive)
      ) >= MODAL_SILENCE_FLOOR
    ) {
      silent = false;
    } else {
      this.tubePressure = 0;
      this.previousTubePressure = 0;
      this.previousTubeDrive = 0;
    }
    const tube = this.coupledTube;
    if (tube) {
      const barVelocity = dynamic?.velocities[0] ?? this.pulseTubeVelocity;
      if (
        Math.max(
          Math.abs(this.displacements[0]),
          Math.abs(barVelocity),
          Math.abs(tube.pressure),
          Math.abs(tube.flow)
        ) >= MODAL_SILENCE_FLOOR
      ) {
        silent = false;
      } else {
        this.displacements[0] = 0;
        if (dynamic) dynamic.velocities[0] = 0;
        this.pulseTubeVelocity = 0;
        tube.pressure = 0;
        tube.flow = 0;
      }
    }
    // Flush each dormant mode even while a more slowly damped mode continues to ring.
    for (let modeIndex = tube ? 1 : 0; modeIndex < this.modeCount; modeIndex++) {
      if (
        Math.max(
          Math.abs(this.displacements[modeIndex]),
          Math.abs(dynamic ? dynamic.velocities[modeIndex] : this.previousDisplacements[modeIndex])
        ) >= MODAL_SILENCE_FLOOR
      ) {
        silent = false;
      } else {
        this.displacements[modeIndex] = 0;
        this.previousDisplacements[modeIndex] = 0;
        if (dynamic) {
          dynamic.velocities[modeIndex] = 0;
        }
      }
    }
    this.silent = silent;
  }

  private resolveExcitationVertex(event: ExcitationEvent): number {
    if (event.vertexIndex !== undefined) {
      return event.vertexIndex;
    }
    const {position} = event;
    if (Array.isArray(position)) {
      return findNearestVertex(this.model, position[0], position[1], position[2]);
    }
    if (typeof position === 'number' && position >= 0 && position <= 1) {
      const shift = (position - 0.5) * this.longestAxisLength;
      const [centerX, centerY, centerZ] = this.meshCenter;
      return findNearestVertex(
        this.model,
        centerX + (this.longestAxis === 0 ? shift : 0),
        centerY + (this.longestAxis === 1 ? shift : 0),
        centerZ + (this.longestAxis === 2 ? shift : 0)
      );
    }
    return this.excitationVertexIndex;
  }
}

/** @internal Creates the reciprocal fundamental and quarter-wave propagators and loss model. */
export function computeCoupledModalTube(
  model: ModalModel,
  tubeResonator: TubeResonatorProperties,
  sampleRate: number,
  contactSubsteps: boolean,
  center = computeMeshBounds(model).center
): CoupledModalTube | undefined {
  const {length, radius, coupling = 0.6, qualityFactor, compensatePitch = true} = tubeResonator;
  const effectiveLength = length + TUBE_END_CORRECTION * radius;
  if (
    !(
      length > 0 &&
      radius > 0 &&
      [effectiveLength, coupling].every(Number.isFinite) &&
      (qualityFactor === undefined || qualityFactor > 0)
    )
  ) {
    throw new RangeError(
      'ModalResonatorBank tubeResonator requires positive finite dimensions, positive qualityFactor and finite coupling'
    );
  }
  const barFrequency = model.frequencies[0];
  if (
    !(
      barFrequency > 0 &&
      barFrequency < 0.45 * sampleRate &&
      computeTubeFrequency(tubeResonator) < 0.45 * sampleRate &&
      model.vertexCount > 0
    )
  )
    return undefined;

  const axisVertex = findNearestVertex(model, center[0], center[1], center[2]);
  const effectiveBarArea =
    coupling * Math.PI * radius ** 2 * model.modeShapes[axisVertex * model.modeCount];
  const mass = model.modalMasses?.[0] ?? 1;
  const dampingRatio = model.dampingRatios[0];
  if (
    !(
      mass > 0 &&
      dampingRatio >= 0 &&
      [mass, dampingRatio, effectiveBarArea].every(Number.isFinite)
    )
  ) {
    throw new RangeError(
      'ModalResonatorBank twoWayCoupling requires finite fundamental shape, positive mass and nonnegative damping'
    );
  }
  const tube = new CoupledModalTube({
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
  });
  if (!tube.sampleStep.every(Number.isFinite)) {
    throw new RangeError('ModalResonatorBank tubeResonator must give a finite two-way propagator');
  }
  return tube;
}

function getCoupledAcceleration(
  tube: CoupledModalTube,
  coordinate: number,
  speed: number,
  force: number
): number {
  return (
    (force / tube.mass -
      2 * tube.barDecayRate * speed -
      tube.barAngularFrequency ** 2 * coordinate -
      (tube.couplingRate / Math.sqrt(tube.mass)) * tube.pressure) /
    tube.targetAngularFrequency
  );
}

function advanceCoupledState(
  tube: CoupledModalTube,
  coefficients: Float64Array,
  offset: number,
  displacements: Float64Array,
  speed: number,
  force: number
): number {
  const coordinate = displacements[0];
  const {pressure, flow} = tube;
  displacements[0] = advanceCoupledTubeRow(
    coefficients,
    offset,
    coordinate,
    coordinate,
    speed,
    pressure,
    flow,
    force
  );
  const nextSpeed = advanceCoupledTubeRow(
    coefficients,
    offset + 5,
    speed,
    coordinate,
    speed,
    pressure,
    flow,
    force
  );
  tube.pressure = advanceCoupledTubeRow(
    coefficients,
    offset + 10,
    pressure,
    coordinate,
    speed,
    pressure,
    flow,
    force
  );
  tube.flow = advanceCoupledTubeRow(
    coefficients,
    offset + 15,
    flow,
    coordinate,
    speed,
    pressure,
    flow,
    force
  );
  return nextSpeed;
}

/** Computes the tube pressure recurrence and the mouth pressure conversion in pascals. @internal */
export function computeModalTubeCoefficients(
  model: ModalModel,
  tubeResonator: TubeResonatorProperties,
  sampleRate: number,
  firstRadiation: number,
  center = computeMeshBounds(model).center
): [
  firstCoefficient: number,
  secondCoefficient: number,
  inputCoefficient: number,
  pressureScale: number
] {
  let firstCoefficient = 0;
  let secondCoefficient = 0;
  let inputCoefficient = 0;
  let pressureScale = 0;
  const {length, radius, qualityFactor = 40, coupling = 0.6} = tubeResonator;
  if (
    !(
      length > 0 &&
      radius > 0 &&
      qualityFactor > 0 &&
      [length, radius, qualityFactor, coupling].every(Number.isFinite)
    )
  ) {
    throw new RangeError(
      'ModalResonatorBank tubeResonator requires positive finite dimensions and qualityFactor, and finite coupling'
    );
  }
  const frequency = computeTubeFrequency(tubeResonator);
  if (frequency < 0.45 * sampleRate) {
    const [first, second, input] = computeCoefficients(
      frequency,
      1 / (2 * qualityFactor),
      sampleRate
    );
    firstCoefficient = first;
    secondCoefficient = second;
    // Scale the one-way velocity drive so its resonant amplitude gain is about coupling.
    // The first bar mode at the tube mouth substitutes for a spatial coupling integral.
    inputCoefficient = (input * coupling * (2 * Math.PI * frequency) ** 2) / qualityFactor;
    if (firstRadiation && model.vertexCount > 0) {
      const axisVertex = findNearestVertex(model, center[0], center[1], center[2]);
      const effectiveLength = length + TUBE_END_CORRECTION * radius;
      const angularFrequency = 2 * Math.PI * frequency;
      const mouthMode = Math.sin(
        (angularFrequency * (effectiveLength - length)) / SPEED_OF_SOUND_IN_AIR
      );
      // A pressure mode has a node at the end-corrected opening, beyond the physical mouth.
      // Project the mouth volume acceleration onto that mode: p'' + ... =
      // ρc² ψ(mouth) U' / (area × effectiveLength / 2). Evaluate p at the mouth again.
      // U = area × coupling × φ(axis) q̇. The area and coupling cancel when converting
      // the derivative of the existing audio state, driven by coupling × ω²/Q × weight × q̇.
      pressureScale =
        (2 *
          AIR_DENSITY *
          SPEED_OF_SOUND_IN_AIR ** 2 *
          mouthMode ** 2 *
          model.modeShapes[axisVertex * model.modeCount] *
          qualityFactor *
          sampleRate) /
        (effectiveLength * angularFrequency ** 2 * firstRadiation);
    }
  }
  return [firstCoefficient, secondCoefficient, inputCoefficient, pressureScale];
}

function computeTubeFrequency({length, radius}: TubeResonatorProperties): number {
  return SPEED_OF_SOUND_IN_AIR / (4 * (length + TUBE_END_CORRECTION * radius));
}

/** @internal Converts tube state and its difference per sample to acceleration-law pressure. */
export function computeModalTubeAccelerationGains(
  tubeResonator: TubeResonatorProperties,
  sampleRate: number,
  barFrequency: number
): [difference: number, coordinate: number] {
  if (!(barFrequency > 0 && barFrequency < 0.45 * sampleRate)) return [0, 0];
  const frequency = computeTubeFrequency(tubeResonator);
  const dampingRatio = 1 / (2 * (tubeResonator.qualityFactor ?? 40));
  const [first, second, input] = computeCoefficients(frequency, dampingRatio, sampleRate);
  const [difference, coordinate] = computeRadiationVelocityCoefficients(
    first,
    second,
    input * sampleRate,
    2 * Math.PI * frequency * dampingRatio,
    sampleRate
  );
  // The linear tube recurrence filters the bar's volume-flow proxy into a mouth
  // volume-flow proxy U. Monopole pressure is proportional to dU/dt. Recover it
  // from the two recurrence coordinates at the sample boundary, before the next
  // impulse. For a harmonic at angular frequency Ω this applies iΩ to the tube
  // output, just as differentiating bar velocity applies iΩ to the direct output.
  // Divide both by the bar's ω₀ so the calibrated gain and relative phase are
  // preserved at Ω = ω₀, even if the tube itself is detuned. The separate mouth
  // pressure scale converts to local acoustic pressure for interaction capture.
  const barAngularFrequency = 2 * Math.PI * barFrequency;
  return [difference / barAngularFrequency, coordinate / barAngularFrequency];
}

/** Recovers the end-of-step velocity from two displacement samples of an impulse-invariant mode. @internal */
export function computeRadiationVelocityCoefficients(
  first: number,
  second: number,
  displacementFromVelocity: number,
  decayRate: number,
  sampleRate: number
): [difference: number, displacement: number] {
  // The free state transition A satisfies A₁₂ vₙ = A₂₂ qₙ − det(A) qₙ₋₁.
  // Impulses at sample boundaries leave q continuous. Here det(A) = −second and
  // A₂₂ = first/2 − decayRate·A₁₂. Group the two nearby displacements as a difference.
  const difference = -second / displacementFromVelocity;
  const displacement = (first / 2 + second) / displacementFromVelocity - decayRate;
  return Number.isFinite(difference) && Number.isFinite(displacement)
    ? [difference, displacement]
    : [sampleRate, 0];
}

function computeCoefficients(
  frequency: number,
  dampingRatio: number,
  sampleRate: number
): [first: number, second: number, input: number] {
  const angularStep = (2 * Math.PI * frequency) / sampleRate;
  const radius = Math.exp(-dampingRatio * angularStep);
  if (dampingRatio < 1) {
    const dampedStep = angularStep * Math.sqrt(1 - dampingRatio ** 2);
    // Sample T times the impulse response exp(-ζωt) sin(ωd t)/ωd. Its first
    // coefficient is at t=T, hence the one-sample delay on the driving force.
    return [
      2 * radius * Math.cos(dampedStep),
      -(radius ** 2),
      (radius * Math.sin(dampedStep)) / (dampedStep * sampleRate ** 2)
    ];
  }
  if (dampingRatio === 1) {
    return [2 * radius, -(radius ** 2), radius / sampleRate ** 2];
  }
  const separation = Math.sqrt(dampingRatio ** 2 - 1);
  const poleStep = separation * angularStep;
  const slowPole = Math.exp(-angularStep / (dampingRatio + separation));
  const fastPole = slowPole * Math.exp(-2 * poleStep);
  return [
    slowPole + fastPole,
    -(radius ** 2),
    (slowPole * -Math.expm1(-2 * poleStep)) / (2 * poleStep * sampleRate ** 2)
  ];
}

/** Finds the mesh center and longest axis, with lengths in metres. @internal */
export function computeMeshBounds(model: ModalModel): {
  center: Vector3Tuple;
  axis: number;
  axisLength: number;
} {
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (let vertexIndex = 0; vertexIndex < model.vertexCount; vertexIndex++) {
    for (let coordinate = 0; coordinate < 3; coordinate++) {
      const value = model.vertexPositions[3 * vertexIndex + coordinate];
      minimum[coordinate] = Math.min(value, minimum[coordinate]);
      maximum[coordinate] = Math.max(value, maximum[coordinate]);
    }
  }
  let axis = 0;
  for (let coordinate = 1; coordinate < 3; coordinate++) {
    if (maximum[coordinate] - minimum[coordinate] > maximum[axis] - minimum[axis]) {
      axis = coordinate;
    }
  }
  return {
    center: [
      (minimum[0] + maximum[0]) / 2,
      (minimum[1] + maximum[1]) / 2,
      (minimum[2] + maximum[2]) / 2
    ],
    axis,
    axisLength: maximum[axis] - minimum[axis]
  };
}

/** Finds the closest mesh vertex to a point in metres. @internal */
export function findNearestVertex(
  model: ModalModel,
  pointX: number,
  pointY: number,
  pointZ: number
): number {
  let closestIndex = 0;
  let closestDistance = Infinity;
  for (let vertexIndex = 0; vertexIndex < model.vertexCount; vertexIndex++) {
    const offset = 3 * vertexIndex;
    const distance =
      (model.vertexPositions[offset] - pointX) ** 2 +
      (model.vertexPositions[offset + 1] - pointY) ** 2 +
      (model.vertexPositions[offset + 2] - pointZ) ** 2;
    if (distance < closestDistance) {
      closestIndex = vertexIndex;
      closestDistance = distance;
    }
  }
  return closestIndex;
}

/** Maps (q, q̇) and constant generalized force to the state at the end of a time step. @internal */
export class ModalPropagator {
  readonly displacement: Float64Array;
  readonly displacementFromVelocity: Float64Array;
  readonly velocityFromDisplacement: Float64Array;
  readonly velocity: Float64Array;
  readonly displacementFromForce: Float64Array;
  readonly velocityFromForce: Float64Array;

  constructor(modeCount: number) {
    this.displacement = new Float64Array(modeCount);
    this.displacementFromVelocity = new Float64Array(modeCount);
    this.velocityFromDisplacement = new Float64Array(modeCount);
    this.velocity = new Float64Array(modeCount);
    this.displacementFromForce = new Float64Array(modeCount);
    this.velocityFromForce = new Float64Array(modeCount);
  }

  configure(model: ModalModel, sampleRate: number, step: number): void {
    for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
      const frequency = model.frequencies[modeIndex];
      if (!(frequency >= 0 && frequency < 0.45 * sampleRate)) {
        continue;
      }
      const inverseMass = 1 / (model.modalMasses?.[modeIndex] ?? 1);
      const angularFrequency = 2 * Math.PI * frequency;
      const angularStep = angularFrequency * step;
      const dampingRatio = model.dampingRatios[modeIndex];
      const decayStep = dampingRatio * angularStep;
      let center = 1;
      let sineOverFrequency = step;
      if (frequency > 0 && dampingRatio < 1) {
        const dampedStep = angularStep * Math.sqrt(1 - dampingRatio ** 2);
        const decay = Math.exp(-decayStep);
        center = decay * Math.cos(dampedStep);
        sineOverFrequency =
          decay * step * (dampedStep === 0 ? 1 : Math.sin(dampedStep) / dampedStep);
      } else if (frequency > 0 && dampingRatio === 1) {
        center = Math.exp(-decayStep);
        sineOverFrequency = center * step;
      } else if (frequency > 0) {
        const separation = Math.sqrt(dampingRatio ** 2 - 1);
        const poleStep = separation * angularStep;
        const slowPole = Math.exp(-angularStep / (dampingRatio + separation));
        center = (slowPole * (1 + Math.exp(-2 * poleStep))) / 2;
        sineOverFrequency = (slowPole * step * -Math.expm1(-2 * poleStep)) / (2 * poleStep);
      }
      const decayRate = dampingRatio * angularFrequency;
      const angularSquared = angularFrequency ** 2;
      const displacement = center + decayRate * sineOverFrequency;
      this.displacement[modeIndex] = displacement;
      this.displacementFromVelocity[modeIndex] = sineOverFrequency;
      this.velocityFromDisplacement[modeIndex] = -angularSquared * sineOverFrequency;
      this.velocity[modeIndex] = center - decayRate * sineOverFrequency;
      // A constant force shifts the oscillator equilibrium by F/(mω²). Near ωh=0,
      // use its integrated impulse-response series to avoid cancellation and include
      // the exact rigid-body limit h²/(2m). The velocity input is h/m in that limit.
      this.displacementFromForce[modeIndex] =
        inverseMass *
        (Math.max(Math.abs(decayStep), angularStep) < 0.001
          ? step ** 2 *
            (0.5 -
              decayStep / 3 +
              (4 * decayStep ** 2 - angularStep ** 2) / 24 +
              (4 * decayStep * angularStep ** 2 - 8 * decayStep ** 3) / 120)
          : (1 - displacement) / angularSquared);
      this.velocityFromForce[modeIndex] = inverseMass * sineOverFrequency;
    }
  }
}

/** Coefficients on the grid selected by a strike, including the midpoint force response. */
class ContactIntegrator {
  readonly fullStep: ModalPropagator;
  readonly halfStep: ModalPropagator;
  readonly displacementResponse = new Float64Array(PULSE_COUNT ** 2);
  readonly velocityResponse = new Float64Array(PULSE_COUNT ** 2);
  substeps = 1;
  step = 0;
  private coupledHalfStep?: Float64Array;
  private coupledOffset = 0;

  constructor(modeCount: number) {
    this.fullStep = new ModalPropagator(modeCount);
    this.halfStep = new ModalPropagator(modeCount);
  }

  configure(
    model: ModalModel,
    sampleRate: number,
    substeps: number,
    tube?: CoupledModalTube
  ): void {
    this.coupledHalfStep = tube?.halfSteps;
    this.coupledOffset = (substeps - 1) * COUPLED_TUBE_STEP_LENGTH;
    this.substeps = substeps;
    this.step = 1 / (sampleRate * substeps);
    this.fullStep.configure(model, sampleRate, this.step);
    this.halfStep.configure(model, sampleRate, this.step / 2);
  }

  configureResponse(model: ModalModel, slots: MalletSlot[], inverseMass: number): void {
    const {modeCount, modeShapes} = model;
    for (let receiver = 0; receiver < PULSE_COUNT; receiver++) {
      if (!slots[receiver].active) {
        continue;
      }
      const receiverOffset = slots[receiver].shapeOffset;
      for (let source = 0; source <= receiver; source++) {
        if (!slots[source].active) {
          continue;
        }
        const sourceOffset = slots[source].shapeOffset;
        let displacement = receiver === source ? (this.step ** 2 * inverseMass) / 8 : 0;
        let velocity = receiver === source ? (this.step * inverseMass) / 2 : 0;
        for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
          const shapeProduct =
            modeShapes[receiverOffset + modeIndex] * modeShapes[sourceOffset + modeIndex];
          if (modeIndex === 0 && this.coupledHalfStep) {
            displacement += shapeProduct * this.coupledHalfStep[this.coupledOffset + 4];
            velocity += shapeProduct * this.coupledHalfStep[this.coupledOffset + 9];
          } else {
            displacement += shapeProduct * this.halfStep.displacementFromForce[modeIndex];
            velocity += shapeProduct * this.halfStep.velocityFromForce[modeIndex];
          }
        }
        this.displacementResponse[receiver * PULSE_COUNT + source] = displacement;
        this.displacementResponse[source * PULSE_COUNT + receiver] = displacement;
        this.velocityResponse[receiver * PULSE_COUNT + source] = velocity;
        this.velocityResponse[source * PULSE_COUNT + receiver] = velocity;
      }
    }
  }
}

class MalletSlot {
  readonly integrator: ContactIntegrator;
  active = false;
  order = 0;
  shapeOffset = 0;
  flightFrame = 0;

  constructor(modeCount: number) {
    this.integrator = new ContactIntegrator(modeCount);
  }
}

class DynamicMalletContact {
  readonly fullSample: ModalPropagator;
  readonly velocities: Float64Array;
  activeCount = 0;
  latestSlot = -1;
  captureInteraction = false;

  private readonly slots: MalletSlot[];
  // Mallet penetration and velocity are positive towards the element.
  private readonly penetrations = new Float64Array(PULSE_COUNT);
  private readonly malletVelocities = new Float64Array(PULSE_COUNT);
  private readonly freeCompression = new Float64Array(PULSE_COUNT);
  private readonly freeRelativeVelocity = new Float64Array(PULSE_COUNT);
  private readonly forces = new Float64Array(PULSE_COUNT);
  private readonly activeSlots = new Uint8Array(PULSE_COUNT);
  private readonly inverseMass: number;
  private readonly stiffness: number;
  private readonly unitPeakForce: number;
  private readonly unitContactDuration: number;
  private readonly hysteresisDamping: number;
  private strikeOrder = 0;
  private lastForceFrame = -1;
  private lastForce = 0;
  private lastCompression = 0;
  private lastRelativeVelocity = 0;
  private peakForce = 0;
  private contactSamples = 0;

  constructor(
    private readonly model: ModalModel,
    mallet: MalletProperties,
    private readonly sampleRate: number,
    private readonly displacements: Float64Array,
    private readonly coupledTube?: CoupledModalTube
  ) {
    const {modeCount, material = MATERIALS.steel} = model;
    this.fullSample = new ModalPropagator(modeCount);
    this.fullSample.configure(model, sampleRate, 1 / sampleRate);
    this.velocities = new Float64Array(modeCount);
    this.slots = Array.from({length: PULSE_COUNT}, () => new MalletSlot(modeCount));
    const unitImpact = computeHertzianContact({
      mallet,
      surfaceYoungsModulus: material.youngsModulus,
      surfacePoissonRatio: material.poissonRatio,
      impactVelocity: 1
    });
    this.inverseMass = 1 / mallet.mass;
    this.stiffness = unitImpact.contactStiffness;
    this.unitPeakForce = unitImpact.peakForce;
    this.unitContactDuration = unitImpact.contactDuration;
    this.hysteresisDamping = mallet.hysteresisDamping ?? 0;
    if (!(this.hysteresisDamping >= 0 && Number.isFinite(this.hysteresisDamping))) {
      throw new RangeError('ModalResonatorBank hysteresisDamping must be non-negative and finite');
    }
  }

  excite(event: ExcitationEvent, vertex: number, frame: number): boolean {
    // δmax ∝ v^(4/5), hence Hertz peak force ∝ v^(6/5) and duration ∝ v^(-1/5).
    const velocity =
      event.velocity ??
      (event.force === undefined ? 1 : (event.force / this.unitPeakForce) ** (5 / 6));
    if (!(velocity > 0 && Number.isFinite(velocity))) {
      return false;
    }
    const duration = this.unitContactDuration * velocity ** -0.2;
    if (!(duration > 0 && Number.isFinite(duration))) {
      return false;
    }
    const substeps = Math.max(
      1,
      Math.min(MODAL_CONTACT_MAXIMUM_SUBSTEPS, Math.ceil(32 / (duration * this.sampleRate)))
    );
    const {modeCount, modeShapes} = this.model;
    let slotIndex = 0;
    for (let candidate = 0; candidate < PULSE_COUNT; candidate++) {
      if (!this.slots[candidate].active) {
        slotIndex = candidate;
        break;
      }
      if (this.slots[candidate].order < this.slots[slotIndex].order) {
        slotIndex = candidate;
      }
    }
    const slot = this.slots[slotIndex];
    if (!slot.active) {
      this.activeCount++;
    }
    const shapeOffset = vertex * modeCount;
    let surfaceDisplacement = 0;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      surfaceDisplacement += modeShapes[shapeOffset + modeIndex] * this.displacements[modeIndex];
    }
    slot.active = true;
    slot.order = ++this.strikeOrder;
    slot.shapeOffset = shapeOffset;
    this.penetrations[slotIndex] = surfaceDisplacement;
    this.malletVelocities[slotIndex] = velocity;
    slot.flightFrame = frame;
    slot.integrator.configure(this.model, this.sampleRate, substeps, this.coupledTube);
    for (let activeIndex = 0; activeIndex < PULSE_COUNT; activeIndex++) {
      if (this.slots[activeIndex].active) {
        this.slots[activeIndex].integrator.configureResponse(
          this.model,
          this.slots,
          this.inverseMass
        );
      }
    }
    this.latestSlot = slotIndex;
    this.lastForceFrame = -1;
    this.peakForce = 0;
    this.contactSamples = 0;
    return true;
  }

  advanceContact(frame: number, endForces?: Float64Array): void {
    const {
      slots,
      activeSlots,
      forces,
      penetrations,
      malletVelocities,
      latestSlot,
      captureInteraction
    } = this;
    let integrator: ContactIntegrator | undefined;
    let count = 0;
    for (let slotIndex = 0; slotIndex < PULSE_COUNT; slotIndex++) {
      const slot = slots[slotIndex];
      if (slot.active) {
        activeSlots[count++] = slotIndex;
        if (!integrator || slot.integrator.substeps > integrator.substeps) {
          integrator = slot.integrator;
        }
      }
    }
    if (!integrator) {
      return;
    }

    const {step, substeps, displacementResponse, velocityResponse} = integrator;
    const coupledOffset = (substeps - 1) * COUPLED_TUBE_STEP_LENGTH;
    const latest = slots[latestSlot];
    let touched = captureInteraction && latest.active && this.lastForceFrame === frame;
    for (let substepIndex = 0; substepIndex < substeps; substepIndex++) {
      this.prepareMidpoint(integrator.halfStep, step, count, coupledOffset);
      this.solveMidpointForces(integrator, count);
      if (latest.active) {
        const responseOffset = latestSlot * PULSE_COUNT;
        let compression = this.freeCompression[latestSlot];
        let relativeVelocity = this.freeRelativeVelocity[latestSlot];
        for (let index = 0; index < count; index++) {
          const source = activeSlots[index];
          compression -= displacementResponse[responseOffset + source] * forces[source];
          relativeVelocity -= velocityResponse[responseOffset + source] * forces[source];
        }
        const force = forces[latestSlot];
        this.lastForceFrame = frame + 1;
        this.lastForce = force;
        this.lastCompression = Math.max(0, compression);
        this.lastRelativeVelocity = relativeVelocity;
        if (captureInteraction && compression > 0) {
          touched = true;
          this.peakForce = Math.max(this.peakForce, force);
        }
      } else {
        this.lastForceFrame = -1;
      }

      this.advanceModes(
        integrator.fullStep,
        count,
        coupledOffset,
        substepIndex === substeps - 1 ? endForces : undefined
      );
      const {modeCount, modeShapes} = this.model;
      let remaining = 0;
      for (let index = 0; index < count; index++) {
        const slotIndex = activeSlots[index];
        const slot = slots[slotIndex];
        const previousVelocity = malletVelocities[slotIndex];
        const velocity = previousVelocity - forces[slotIndex] * this.inverseMass * step;
        malletVelocities[slotIndex] = velocity;
        penetrations[slotIndex] += ((previousVelocity + velocity) / 2) * step;
        let surfaceDisplacement = 0;
        for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
          surfaceDisplacement +=
            modeShapes[slot.shapeOffset + modeIndex] * this.displacements[modeIndex];
        }
        if (penetrations[slotIndex] <= surfaceDisplacement) {
          slot.active = false;
          // Advance the remaining substeps as free flight in closed form. Later trajectory
          // samples extrapolate from this audio-frame boundary, even when the bank is silent.
          penetrations[slotIndex] += velocity * (substeps - substepIndex - 1) * step;
          slot.flightFrame = frame + 1;
          this.activeCount--;
        } else {
          activeSlots[remaining++] = slotIndex;
          if (captureInteraction && slotIndex === latestSlot) {
            touched = true;
          }
        }
      }
      count = remaining;
    }
    if (captureInteraction && touched) {
      this.contactSamples++;
    }
  }

  private prepareMidpoint(
    propagator: ModalPropagator,
    step: number,
    count: number,
    coupledOffset: number
  ): void {
    const {modeCount, modeShapes} = this.model;
    const {
      displacements,
      velocities,
      activeSlots,
      slots,
      freeCompression,
      freeRelativeVelocity,
      forces
    } = this;
    const {displacement, displacementFromVelocity, velocityFromDisplacement, velocity} = propagator;
    for (let index = 0; index < count; index++) {
      const slotIndex = activeSlots[index];
      const velocity = this.malletVelocities[slotIndex];
      freeCompression[slotIndex] = this.penetrations[slotIndex] + (step / 2) * velocity;
      freeRelativeVelocity[slotIndex] = velocity;
      forces[slotIndex] = 0;
    }
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      const coordinate = displacements[modeIndex];
      const speed = velocities[modeIndex];
      const tube = modeIndex === 0 ? this.coupledTube : undefined;
      const midpointDisplacement = tube
        ? advanceCoupledTubeRow(
            tube.halfSteps,
            coupledOffset,
            coordinate,
            coordinate,
            speed,
            tube.pressure,
            tube.flow,
            0
          )
        : displacement[modeIndex] * coordinate + displacementFromVelocity[modeIndex] * speed;
      const midpointVelocity = tube
        ? advanceCoupledTubeRow(
            tube.halfSteps,
            coupledOffset + 5,
            speed,
            coordinate,
            speed,
            tube.pressure,
            tube.flow,
            0
          )
        : velocityFromDisplacement[modeIndex] * coordinate + velocity[modeIndex] * speed;
      for (let index = 0; index < count; index++) {
        const slotIndex = activeSlots[index];
        const shape = modeShapes[slots[slotIndex].shapeOffset + modeIndex];
        freeCompression[slotIndex] -= shape * midpointDisplacement;
        freeRelativeVelocity[slotIndex] -= shape * midpointVelocity;
      }
    }
  }

  private solveMidpointForces(integrator: ContactIntegrator, count: number): void {
    const {displacementResponse, velocityResponse} = integrator;
    const {
      activeSlots,
      freeCompression,
      freeRelativeVelocity,
      forces,
      stiffness,
      hysteresisDamping
    } = this;
    // Both the point mass and the modes are propagated under the same constant force.
    // Solve for its value at the true time midpoint, which makes the elastic step symmetric.
    // With concurrent contacts, Gauss–Seidel updates each unilateral force against the others.
    for (let iteration = 0; iteration < 24 && count > 0; iteration++) {
      let largestForce = 0;
      let largestChange = 0;
      for (let index = 0; index < count; index++) {
        const slotIndex = activeSlots[index];
        const responseOffset = slotIndex * PULSE_COUNT;
        let compression = freeCompression[slotIndex];
        let relativeVelocity = freeRelativeVelocity[slotIndex];
        for (let otherIndex = 0; otherIndex < count; otherIndex++) {
          const source = activeSlots[otherIndex];
          if (source !== slotIndex) {
            compression -= displacementResponse[responseOffset + source] * forces[source];
            relativeVelocity -= velocityResponse[responseOffset + source] * forces[source];
          }
        }
        const force = solveHertzForce(
          stiffness,
          compression,
          1 + hysteresisDamping * relativeVelocity,
          displacementResponse[responseOffset + slotIndex],
          hysteresisDamping * velocityResponse[responseOffset + slotIndex]
        );
        largestForce = Math.max(largestForce, force);
        largestChange = Math.max(largestChange, Math.abs(force - forces[slotIndex]));
        forces[slotIndex] = force;
      }
      if (count === 1 || largestChange <= 1e-10 * largestForce) {
        break;
      }
    }
  }

  private advanceModes(
    propagator: ModalPropagator,
    count: number,
    coupledOffset: number,
    endForces?: Float64Array
  ): void {
    const {modeCount, modeShapes} = this.model;
    const {displacements, velocities, activeSlots, slots, forces} = this;
    const {
      displacement,
      displacementFromVelocity,
      velocityFromDisplacement,
      velocity,
      displacementFromForce,
      velocityFromForce
    } = propagator;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      let generalizedForce = 0;
      for (let index = 0; index < count; index++) {
        const slotIndex = activeSlots[index];
        generalizedForce +=
          modeShapes[slots[slotIndex].shapeOffset + modeIndex] * forces[slotIndex];
      }
      if (endForces) endForces[modeIndex] = generalizedForce;
      const tube = modeIndex === 0 ? this.coupledTube : undefined;
      if (tube) {
        const midpointSpeed = advanceCoupledState(
          tube,
          tube.halfSteps,
          coupledOffset,
          displacements,
          velocities[0],
          generalizedForce
        );
        velocities[0] = advanceCoupledState(
          tube,
          tube.halfSteps,
          coupledOffset,
          displacements,
          midpointSpeed,
          generalizedForce
        );
        continue;
      }
      const coordinate = displacements[modeIndex];
      const speed = velocities[modeIndex];
      displacements[modeIndex] =
        displacement[modeIndex] * coordinate +
        displacementFromVelocity[modeIndex] * speed +
        displacementFromForce[modeIndex] * generalizedForce;
      velocities[modeIndex] =
        velocityFromDisplacement[modeIndex] * coordinate +
        velocity[modeIndex] * speed +
        velocityFromForce[modeIndex] * generalizedForce;
    }
  }

  writeInteractionState(
    target: Float32Array,
    offset: number,
    frame: number,
    periodFrames: number,
    elementVelocity: number
  ): void {
    if (this.latestSlot < 0) {
      return;
    }
    const latest = this.latestSlot;
    const slot = this.slots[latest];
    const velocity = this.malletVelocities[latest];
    const penetration =
      this.penetrations[latest] +
      (slot.active ? 0 : (velocity * (frame - slot.flightFrame)) / this.sampleRate);
    const midpoint = this.lastForceFrame === frame;
    target[offset + FIELD.CONTACT] = Number(slot.active);
    target[offset + FIELD.EXCITER_POSITION] = 0 - penetration;
    target[offset + FIELD.EXCITER_VELOCITY] = -velocity;
    target[offset + FIELD.COMPRESSION] = midpoint ? this.lastCompression : 0;
    target[offset + FIELD.NORMAL_FORCE] = midpoint ? this.lastForce : 0;
    target[offset + FIELD.RELATIVE_VELOCITY] = midpoint
      ? this.lastRelativeVelocity
      : velocity - elementVelocity;
    target[offset + FIELD.PEAK_NORMAL_FORCE] = this.peakForce;
    if (periodFrames > 0) {
      target[offset + FIELD.CONTACT_FRACTION] = this.contactSamples / periodFrames;
    }
    this.contactSamples = 0;
    this.peakForce = 0;
  }

  reset(): void {
    this.velocities.fill(0);
    for (let slotIndex = 0; slotIndex < PULSE_COUNT; slotIndex++) {
      this.slots[slotIndex].active = false;
    }
    this.activeCount = 0;
    this.latestSlot = -1;
    this.strikeOrder = 0;
    this.lastForceFrame = -1;
    this.peakForce = 0;
    this.contactSamples = 0;
  }
}

/** Solves the monotone scalar midpoint residual with Newton steps bracketed by zero force
 * and the smaller of the free Hertz force and the force required to open the contact. */
function solveHertzForce(
  stiffness: number,
  freeCompression: number,
  freeDampingFactor: number,
  compliance: number,
  dampingResponse: number
): number {
  if (!(freeCompression > 0 && freeDampingFactor > 0)) {
    return 0;
  }
  let lower = 0;
  let upper = Math.min(
    stiffness * freeCompression * Math.sqrt(freeCompression) * freeDampingFactor,
    freeCompression / compliance,
    freeDampingFactor / dampingResponse
  );
  let force = upper;
  for (let iteration = 0; iteration < 32; iteration++) {
    const compression = Math.max(0, freeCompression - compliance * force);
    const dampingFactor = Math.max(0, freeDampingFactor - dampingResponse * force);
    const hertzSlope = stiffness * Math.sqrt(compression);
    const residual = force - hertzSlope * compression * dampingFactor;
    if (Math.abs(residual) <= 1e-12 * force) {
      break;
    }
    if (residual > 0) {
      upper = force;
    } else {
      lower = force;
    }
    const slope =
      1 + hertzSlope * (1.5 * compliance * dampingFactor + compression * dampingResponse);
    const candidate = force - residual / slope;
    force = candidate > lower && candidate < upper ? candidate : (lower + upper) / 2;
  }
  return force;
}
