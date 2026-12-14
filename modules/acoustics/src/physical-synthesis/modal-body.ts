// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addRadiationDamping} from '../modal-analysis/circular-sampling';
import {MATERIALS} from '../modal-analysis/materials';
import type {ModalModel, Vector3Tuple} from '../modal-analysis/modal-model';
import {
  computeRectangularPlateFrequencies,
  createRectangularPlateModalModel,
  type RectangularPlateModalOptions
} from '../modal-analysis/plate-modes';
import {
  computeBoxedPlateRadiationWeights,
  computeThinBodyRadiationDampingRatios,
  normalizeRadiationWeights
} from '../modal-analysis/radiation';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';
import {createHarpBodyModel} from './harp-body';

const DEFAULT_HARP_SOUNDBOARD_RADIATION_MODEL = 'compact-monopole';
const DEFAULT_HARP_SOUNDBOARD_RADIATION_DAMPING = 'compact-monopole';
const DEFAULT_HARP_BODY_MODEL = 'flat-plate';
const RADIATION_AIR = {airDensity: AIR_DENSITY, speedOfSound: SPEED_OF_SOUND_IN_AIR};

/** Equivalent spruce plate overrides. Dimensions are in metres, frequency limits in Hz. */
export type ModalBodyOptions = Partial<
  Pick<
    RectangularPlateModalOptions,
    | 'lengthX'
    | 'lengthY'
    | 'thickness'
    | 'modeCount'
    | 'maximumFrequency'
    | 'damping'
    | 'includeRadiationDamping'
  >
> & {
  /** Defaults to 'compact-monopole', the signed area integral. 'boxed-simple-source' retains
   * propagation phase for spherical RMS pressure. */
  radiationModel?: 'compact-monopole' | 'boxed-simple-source';
  /** Defaults to 'compact-monopole', using the plate's compact monopole and dipole moments.
   * 'far-field-power' requires 'boxed-simple-source'. Set includeRadiationDamping to false
   * to disable air damping with either option. */
  radiationDamping?: 'compact-monopole' | 'far-field-power';
  /** Harp only. Defaults to 'flat-plate', the equivalent uniform rectangle. 'tapered-soundbox'
   * builds createHarpBodyModel: a tapered cross-grain board with its string bar, coupled to the
   * soundbox air and its sound holes, and uses that model's own radiation and damping. */
  body?: 'flat-plate' | 'tapered-soundbox';
};

/** Mechanical load and output for one string polarization and a point bridge. */
export interface ModalBodyCouplingOptions {
  /** Mesh and modes, with damping ratios, frequencies (Hz) and optional modal masses (kg). */
  model: ModalModel;
  /** Exact bridge vertex. Takes precedence over bridgePoint. */
  bridgeVertexIndex?: number;
  /** Nearest mesh vertex to this local point (m). Defaults to the mesh bounding box centre. */
  bridgePoint?: Vector3Tuple;
  /**
   * Signed area integrals of the mode shapes, in m² (shape dimensionless) or m²/kg¹ᐟ²
   * (mass-normalized). Multiplying by modal velocity gives volume velocity. When supplied,
   * the body converts these integrals to compact monopole pressure gains at 1 m using ρω/(4π).
   * Otherwise the body uses model.radiationWeights as pressure gains.
   */
  volumeVelocityWeights?: Float64Array;
  /** Linear gain on body pressure (absolute or model-relative). Defaults to 1. */
  outputGain?: number;
  /** Adds the voice's original pickup/output to the body output. Defaults to false. */
  includeStringOutput?: boolean;
  /**
   * Direct modal radiation. Defaults to 'velocity', pressure = w·q̇. 'acceleration' radiates
   * w·q̈/ω per mode, with ω the undamped angular frequency, as ModalResonatorBank does: equal
   * at resonance, and f/f_mode below it, so a quasi-static push radiates as a compact source.
   * q̈ uses the end-of-step state and the held bridge force.
   */
  radiationLaw?: 'velocity' | 'acceleration';
}

/**
 * Couples a velocity wave to a collocated modal load. Only transverse motion along the
 * local body displacement direction is modelled. Bridge rocking and the soundpost are
 * outside this point model. The string filters remain lumped on the incident side. The
 * body's reactive admittance shifts the pitch physically, with no compensation.
 */
export class ModalBodyCoupling {
  /** Number of body modes in input model order. */
  readonly modeCount: number;
  /** Mesh vertex at the bridge. */
  readonly bridgeVertexIndex: number;
  /** Linear gain on body pressure. */
  readonly outputGain: number;
  /** Whether to add the string's original pickup to the body output. */
  readonly includeStringOutput: boolean;
  private readonly sampleRate: number;
  private readonly angularFrequencies: Float64Array;
  private readonly decayRates: Float64Array;
  private readonly inverseRootMass: Float64Array;
  private readonly bridgeShapes: Float64Array;
  private readonly radiationWeights: Float64Array;
  private readonly displacements: Float64Array;
  private readonly velocities: Float64Array;
  private readonly freeDisplacementSteps: Float64Array;
  private readonly displacementChange: Float64Array;
  private readonly displacementFromVelocity: Float64Array;
  private readonly velocityFromDisplacement: Float64Array;
  private readonly velocityRetention: Float64Array;
  private readonly displacementPerForce: Float64Array;
  private readonly velocityPerForce: Float64Array;
  private readonly stepAdmittance: number;
  private readonly accelerationRadiation: boolean;
  private force = 0;
  private radiation = 0;

  /** Precomputes the exact held-force modal step at sampleRate (Hz). */
  constructor(options: ModalBodyCouplingOptions & {sampleRate: number}) {
    const {model, sampleRate, volumeVelocityWeights, outputGain = 1} = options;
    const weights = volumeVelocityWeights ?? model.radiationWeights;
    if (!volumeVelocityWeights && model.radiationWeightUnits === 'newton-per-modal-displacement') {
      throw new RangeError(
        'ModalBodyCoupling requires pressure weights or explicit volumeVelocityWeights.'
      );
    }
    const relativeOutputGain =
      model.radiationWeightUnits === 'relative-pascal-per-modal-velocity'
        ? (model.relativeRadiationOutputGain ?? 1)
        : 1;
    const {
      modeCount,
      frequencies,
      dampingRatios,
      modalMasses,
      modeShapes,
      vertexCount,
      vertexPositions
    } = model;
    if (
      !Number.isFinite(sampleRate) ||
      sampleRate <= 0 ||
      !Number.isFinite(outputGain) ||
      !Number.isSafeInteger(modeCount) ||
      modeCount < 1 ||
      !Number.isSafeInteger(vertexCount) ||
      vertexCount < 1 ||
      frequencies.length !== modeCount ||
      dampingRatios.length !== modeCount ||
      (modalMasses !== undefined && modalMasses.length !== modeCount) ||
      weights.length !== modeCount ||
      vertexPositions.length !== 3 * vertexCount ||
      modeShapes.length !== modeCount * vertexCount
    ) {
      throw new RangeError(
        'ModalBodyCoupling requires a positive sample rate, finite outputGain and consistent model dimensions'
      );
    }
    this.bridgeVertexIndex = resolveBridgeVertex(options);
    this.modeCount = modeCount;
    this.sampleRate = sampleRate;
    this.outputGain = outputGain;
    this.includeStringOutput = options.includeStringOutput ?? false;
    const radiationLaw = options.radiationLaw ?? 'velocity';
    if (radiationLaw !== 'velocity' && radiationLaw !== 'acceleration') {
      throw new RangeError("ModalBodyCoupling radiationLaw must be 'velocity' or 'acceleration'");
    }
    this.accelerationRadiation = radiationLaw === 'acceleration';
    this.angularFrequencies = new Float64Array(modeCount);
    this.decayRates = new Float64Array(modeCount);
    this.inverseRootMass = new Float64Array(modeCount);
    this.bridgeShapes = new Float64Array(modeCount);
    this.radiationWeights = new Float64Array(modeCount);
    this.displacements = new Float64Array(modeCount);
    this.velocities = new Float64Array(modeCount);
    this.freeDisplacementSteps = new Float64Array(modeCount);
    this.displacementChange = new Float64Array(modeCount);
    this.displacementFromVelocity = new Float64Array(modeCount);
    this.velocityFromDisplacement = new Float64Array(modeCount);
    this.velocityRetention = new Float64Array(modeCount);
    this.displacementPerForce = new Float64Array(modeCount);
    this.velocityPerForce = new Float64Array(modeCount);

    let displacementAdmittance = 0;
    for (let mode = 0; mode < modeCount; mode++) {
      const angularFrequency = 2 * Math.PI * frequencies[mode];
      const dampingRatio = dampingRatios[mode];
      const decayRate = dampingRatio * angularFrequency;
      const mass = modalMasses?.[mode] ?? 1;
      const bridgeShape = modeShapes[this.bridgeVertexIndex * modeCount + mode];
      const pressureScale = volumeVelocityWeights
        ? (AIR_DENSITY * angularFrequency) / (4 * Math.PI)
        : relativeOutputGain;
      const radiationWeight = weights[mode] * pressureScale;
      if (
        !Number.isFinite(angularFrequency ** 2) ||
        angularFrequency <= 0 ||
        !Number.isFinite(dampingRatio) ||
        dampingRatio < 0 ||
        !Number.isFinite(decayRate) ||
        !Number.isFinite(mass) ||
        mass <= 0 ||
        !Number.isFinite(bridgeShape) ||
        !Number.isFinite(radiationWeight)
      ) {
        throw new RangeError(
          'ModalBodyCoupling requires positive frequencies and modal masses, non-negative damping, and finite bridge shapes and radiation weights'
        );
      }

      // Work in unit-mass coordinates internally. Transform both the force and motion at
      // the bridge with the same shape, so the port transfers the same mechanical power.
      const inverseRootMass = 1 / Math.sqrt(mass);
      const shape = bridgeShape * inverseRootMass;
      const step = computeModalStep(angularFrequency, dampingRatio, sampleRate);
      this.angularFrequencies[mode] = angularFrequency;
      this.decayRates[mode] = decayRate;
      this.inverseRootMass[mode] = inverseRootMass;
      this.bridgeShapes[mode] = shape;
      this.radiationWeights[mode] = radiationWeight * inverseRootMass;
      this.displacementChange[mode] = step.displacementChange;
      this.displacementFromVelocity[mode] = step.displacementFromVelocity;
      this.velocityFromDisplacement[mode] =
        -(angularFrequency ** 2) * step.displacementFromVelocity;
      this.velocityRetention[mode] = step.velocityRetention;
      this.displacementPerForce[mode] = shape * step.displacementPerAcceleration;
      this.velocityPerForce[mode] = shape * step.displacementFromVelocity;
      displacementAdmittance += shape * this.displacementPerForce[mode];
    }
    this.stepAdmittance = sampleRate * displacementAdmittance;
    if (!Number.isFinite(this.stepAdmittance)) {
      throw new RangeError(
        'ModalBodyCoupling modal parameters exceed the finite discrete admittance range'
      );
    }
  }

  /** Continuous driving-point mobility (m/(N·s)) at frequency (Hz), using exp(+jωt). */
  computeBridgeAdmittance(frequency: number): {real: number; imaginary: number} {
    if (!Number.isFinite(frequency) || frequency < 0) {
      throw new RangeError('ModalBodyCoupling frequency must be finite and non-negative');
    }
    let real = 0;
    let imaginary = 0;
    if (frequency > 0) {
      const angularFrequency = 2 * Math.PI * frequency;
      for (let mode = 0; mode < this.modeCount; mode++) {
        const shape = this.bridgeShapes[mode];
        if (shape === 0) {
          continue;
        }
        // Divide the complex dynamic stiffness by jω to express it as an impedance.
        const resistance = 2 * this.decayRates[mode];
        const naturalFrequency = this.angularFrequencies[mode];
        const reactance =
          (angularFrequency - naturalFrequency) * (1 + naturalFrequency / angularFrequency);
        const magnitude = Math.hypot(resistance, reactance);
        if (magnitude === 0) {
          real = Infinity; // Pole of a lossless mode, approached with positive damping.
        } else {
          const scale = shape ** 2 / magnitude;
          real += scale * (resistance / magnitude);
          imaginary -= scale * (reactance / magnitude);
        }
      }
    }
    return {real, imaginary};
  }

  /**
   * Advances one sample and returns the reflected transverse velocity wave (m/s).
   * The incident wave is in m/s and string impedance Z = √(Tμ) is in N·s/m.
   */
  scatter(incidentVelocity: number, impedance: number): number {
    const {
      displacements,
      velocities,
      freeDisplacementSteps,
      displacementChange,
      displacementFromVelocity,
      velocityFromDisplacement,
      velocityRetention,
      displacementPerForce,
      velocityPerForce,
      bridgeShapes,
      radiationWeights,
      angularFrequencies,
      decayRates,
      accelerationRadiation,
      modeCount,
      sampleRate,
      stepAdmittance
    } = this;
    let freeBridgeDisplacement = 0;
    for (let mode = 0; mode < modeCount; mode++) {
      const displacementStep =
        displacementChange[mode] * displacements[mode] +
        displacementFromVelocity[mode] * velocities[mode];
      freeDisplacementSteps[mode] = displacementStep;
      freeBridgeDisplacement += bridgeShapes[mode] * displacementStep;
    }
    // Use the mean bridge velocity over the sample, Δx/Δt = v_free + G·F.
    // With ZOH force the body's work is exactly F·Δx. This equals the string's
    // wave energy difference Z(v_in² − v_out²)Δt for v_out = v_b − v_in and
    // F = Z(2v_in − v_b). An end-of-step velocity in this solve breaks that identity.
    const freeBridgeVelocity = sampleRate * freeBridgeDisplacement;
    const force = (2 * incidentVelocity - freeBridgeVelocity) / (1 / impedance + stepAdmittance);
    let radiation = 0;
    for (let mode = 0; mode < modeCount; mode++) {
      velocities[mode] =
        velocityFromDisplacement[mode] * displacements[mode] +
        velocityRetention[mode] * velocities[mode] +
        velocityPerForce[mode] * force;
      displacements[mode] += freeDisplacementSteps[mode] + displacementPerForce[mode] * force;
      if (accelerationRadiation) {
        // Unit-mass coordinates: q̈ = φ·F − 2ζω·q̇ − ω²·q at the end of the step, F held.
        const angularFrequency = angularFrequencies[mode];
        const acceleration =
          bridgeShapes[mode] * force -
          2 * decayRates[mode] * velocities[mode] -
          angularFrequency ** 2 * displacements[mode];
        radiation += (radiationWeights[mode] * acceleration) / angularFrequency;
      } else {
        radiation += radiationWeights[mode] * velocities[mode];
      }
    }
    this.force = force;
    this.radiation = radiation;
    return freeBridgeVelocity + stepAdmittance * force - incidentVelocity;
  }

  /** Most recent force exerted by the string on the body, in N. */
  get bridgeForce(): number {
    return this.force;
  }

  /** Body pressure in Pa or model-relative pressure units, before outputGain. */
  get radiatedPressure(): number {
    return this.radiation;
  }

  /** @deprecated Alias for radiatedPressure, retained for existing voice consumers. */
  get radiatedVolumeVelocity(): number {
    return this.radiatedPressure;
  }

  /** Bridge displacement in metres at the current render instant. */
  getBridgeDisplacement(): number {
    let displacement = 0;
    for (let mode = 0; mode < this.modeCount; mode++) {
      displacement += this.bridgeShapes[mode] * this.displacements[mode];
    }
    return displacement;
  }

  /** Instantaneous bridge velocity in m/s, for animation and observation. */
  getBridgeVelocity(): number {
    let velocity = 0;
    for (let mode = 0; mode < this.modeCount; mode++) {
      velocity += this.bridgeShapes[mode] * this.velocities[mode];
    }
    return velocity;
  }

  /** Writes q in the model's normalization (m, or m·kg¹ᐟ² for mass-normalized modes). */
  getModalDisplacements(target: Float32Array | Float64Array, offset = 0): void {
    for (let mode = 0; mode < this.modeCount; mode++) {
      target[offset + mode] = this.displacements[mode] * this.inverseRootMass[mode];
    }
  }

  /** Writes q̇ in the model's normalization per second. */
  getModalVelocities(target: Float32Array | Float64Array, offset = 0): void {
    for (let mode = 0; mode < this.modeCount; mode++) {
      target[offset + mode] = this.velocities[mode] * this.inverseRootMass[mode];
    }
  }

  /** Clears modal motion, bridge force (N) and pressure. */
  reset(): void {
    this.displacements.fill(0);
    this.velocities.fill(0);
    this.force = 0;
    this.radiation = 0;
  }
}

function resolveBridgeVertex({
  model,
  bridgeVertexIndex,
  bridgePoint
}: ModalBodyCouplingOptions): number {
  const {vertexCount, vertexPositions} = model;
  if (bridgeVertexIndex !== undefined) {
    if (
      !Number.isSafeInteger(bridgeVertexIndex) ||
      bridgeVertexIndex < 0 ||
      bridgeVertexIndex >= vertexCount
    ) {
      throw new RangeError('ModalBodyCoupling bridgeVertexIndex is outside the model mesh');
    }
    return bridgeVertexIndex;
  }
  if (
    !vertexPositions.every(Number.isFinite) ||
    (bridgePoint && !bridgePoint.every(Number.isFinite))
  ) {
    throw new RangeError(
      'ModalBodyCoupling requires finite bridgePoint and vertexPositions coordinates'
    );
  }
  const point = new Float64Array(3);
  for (let axis = 0; axis < 3; axis++) {
    let minimum = Infinity;
    let maximum = -Infinity;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const component = vertexPositions[3 * vertex + axis];
      minimum = Math.min(minimum, component);
      maximum = Math.max(maximum, component);
    }
    point[axis] = bridgePoint?.[axis] ?? (minimum + maximum) / 2;
  }
  let bestDistance = Infinity;
  let closestVertex = 0;
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const base = 3 * vertex;
    const distance =
      (vertexPositions[base] - point[0]) ** 2 +
      (vertexPositions[base + 1] - point[1]) ** 2 +
      (vertexPositions[base + 2] - point[2]) ** 2;
    if (distance < bestDistance) {
      bestDistance = distance;
      closestVertex = vertex;
    }
  }
  return closestVertex;
}

function computeModalStep(angularFrequency: number, dampingRatio: number, sampleRate: number) {
  const angularStep = angularFrequency / sampleRate;
  const decay = dampingRatio * angularStep;
  const dampedStep =
    angularStep * Math.sqrt(Math.abs(1 - dampingRatio)) * Math.sqrt(1 + dampingRatio);
  let cosine: number;
  let sineOverPhase: number;
  let overdampedIntegral: number | undefined;
  if (dampingRatio <= 1 || dampedStep < 0.001) {
    const envelope = Math.exp(-decay);
    if (dampedStep === 0) {
      cosine = envelope;
      sineOverPhase = envelope;
    } else if (dampingRatio < 1) {
      cosine = envelope * Math.cos(dampedStep);
      sineOverPhase = (envelope * Math.sin(dampedStep)) / dampedStep;
    } else {
      cosine = envelope * Math.cosh(dampedStep);
      sineOverPhase = envelope * (Math.sinh(dampedStep) / dampedStep);
    }
  } else {
    // Use the characteristic roots for overdamping. The rationalized slow root
    // avoids cancellation and keeps the hyperbolic exponentials from overflowing.
    const fastRoot = -decay - dampedStep;
    const slowRoot = angularStep * (angularStep / fastRoot);
    const slowExponential = Math.exp(slowRoot);
    const fastExponential = Math.exp(fastRoot);
    cosine = (slowExponential + fastExponential) / 2;
    sineOverPhase = (slowExponential - fastExponential) / (2 * dampedStep);
    // Integrate the two exponential impulse terms directly: 1 − A₁₁ can
    // also lose precision with a very slow pole and a strongly damped fast pole.
    const slowIntegral = slowRoot === 0 ? 1 : Math.expm1(slowRoot) / slowRoot;
    overdampedIntegral = (slowIntegral - Math.expm1(fastRoot) / fastRoot) / (2 * dampedStep);
  }

  // exp(A·Δt) has position diagonal C + α·Δt·S and off-diagonal Δt·S.
  // The constant-force response is the static displacement times (1 − A₁₁).
  // Evaluate that difference by integrating the impulse response's Taylor series
  // for small angular and decay steps, where subtraction loses precision.
  const smallStep = Math.max(angularStep, decay) < 0.001;
  const stepIntegral = smallStep
    ? 0.5 -
      decay / 3 +
      (4 * decay ** 2 - angularStep ** 2) / 24 +
      (4 * decay * angularStep ** 2 - 8 * decay ** 3) / 120
    : (overdampedIntegral ?? (1 - (cosine + decay * sineOverPhase)) / angularStep ** 2);
  return {
    displacementChange: -(angularStep ** 2) * stepIntegral,
    displacementFromVelocity: sineOverPhase / sampleRate,
    velocityRetention: cosine - decay * sineOverPhase,
    displacementPerAcceleration: stepIntegral / sampleRate ** 2
  };
}

/**
 * Creates a simply supported equivalent isotropic spruce plate for a violin (m, Hz).
 * A flat uniform top represents the body and omits the back, arching and grain anisotropy.
 * The Gosiewski Stradivari-model violin in the Polish national collection gives 0.355 m
 * length and 0.206 m lower bout. A uniform 0.003 m thickness represents the range between
 * cheeks and bridge given for Stradivari tops. The lowest modes are 228, 400, 688 and 740 Hz.
 * Damping defaults to spruce loss factor 0.008 (ζ = 0.004) plus compact-source air radiation.
 * Relative pressure uses the compact monopole of the top at each mode's frequency.
 * https://www.skrzypce.instrumenty.edu.pl/en/violin/show/instrument/95/manufacturer/15
 * https://amati.com/maker/stradivari-antonio/?id=16487
 */
export function createViolinBodyModel(options: ModalBodyOptions = {}): ModalModel {
  return createPlateBody({
    lengthX: 0.355,
    lengthY: 0.206,
    thickness: 0.003,
    label: 'Violin equivalent spruce plate',
    ...options,
    material: MATERIALS.spruce
  });
}

/**
 * Creates a simply supported equivalent isotropic spruce plate for a concert harp (m, Hz).
 * Waltham (Acoustics 08) gives a 1.4 m board tapering from 0.50 to 0.10 m in width and
 * roughly 0.012 to 0.002 m in thickness. Use the mean width and thickness for a flat,
 * uniform rectangle with no ribs or orthotropy. The lowest modes are 196, 222,
 * 265 and 326 Hz. Relative pressure defaults to the compact monopole. Select 'boxed-simple-source'
 * for spherical RMS pressure. Damping defaults to ζ = 0.004 plus the plate's compact monopole
 * and dipole losses. With 'boxed-simple-source', select 'far-field-power' to use its radiated power.
 * https://dael.euracoustics.org/confs/acoustics2008/data/articles/000392.pdf
 */
export function createHarpSoundboardModel(options: ModalBodyOptions = {}): ModalModel {
  if ((options.body ?? DEFAULT_HARP_BODY_MODEL) === 'tapered-soundbox') {
    const {lengthX, lengthY, modeCount, maximumFrequency, includeRadiationDamping} = options;
    return createHarpBodyModel({
      lengthX,
      lengthY,
      modeCount,
      maximumFrequency,
      includeRadiationDamping
    });
  }
  const radiationModel = options.radiationModel ?? DEFAULT_HARP_SOUNDBOARD_RADIATION_MODEL;
  return createPlateBody({
    lengthX: 1.4,
    lengthY: 0.3,
    thickness: 0.007,
    label: 'Harp equivalent spruce soundboard',
    ...options,
    radiationModel,
    radiationDamping:
      options.radiationDamping ??
      (radiationModel === 'boxed-simple-source'
        ? DEFAULT_HARP_SOUNDBOARD_RADIATION_DAMPING
        : undefined),
    material: MATERIALS.spruce
  });
}

function createPlateBody({
  radiationModel = 'compact-monopole',
  radiationDamping,
  ...options
}: Omit<RectangularPlateModalOptions, 'radiationModel'> &
  Pick<ModalBodyOptions, 'radiationModel' | 'radiationDamping'>): ModalModel {
  if (radiationDamping === 'far-field-power' && radiationModel !== 'boxed-simple-source') {
    throw new RangeError(
      "Plate body radiationDamping 'far-field-power' requires 'boxed-simple-source'"
    );
  }
  const useFarFieldDamping = radiationDamping === 'far-field-power';
  const {lengthX, lengthY} = options;
  const frequencies = computeRectangularPlateFrequencies(options);
  const frequencyRatio = frequencies.length
    ? frequencies[frequencies.length - 1] / frequencies[0]
    : 1;
  const inverseLength = Math.hypot(1 / lengthX, 1 / lengthY);
  const orderBound = Math.sqrt(frequencyRatio) * inverseLength;
  // The upper modal frequency bounds the sine orders in both directions. Use at least
  // eight Simpson panels per possible full wavelength, with a 25×25 minimum mesh.
  const panelsX = Math.max(24, 4 * Math.floor(orderBound * lengthX));
  const panelsY = Math.max(24, 4 * Math.floor(orderBound * lengthY));
  const vertexPositions = new Float32Array(3 * (panelsX + 1) * (panelsY + 1));
  for (let column = 0; column <= panelsX; column++) {
    for (let row = 0; row <= panelsY; row++) {
      const vertex = column * (panelsY + 1) + row;
      vertexPositions[3 * vertex] = (lengthX * column) / panelsX;
      vertexPositions[3 * vertex + 1] = (lengthY * row) / panelsY;
    }
  }

  const model = createRectangularPlateModalModel({
    ...options,
    vertexPositions,
    includeRadiationDamping: useFarFieldDamping ? false : options.includeRadiationDamping
  });
  if (radiationModel === 'boxed-simple-source') {
    const absoluteWeights = setBoxedPlateBodyRadiation(model, lengthX * lengthY, panelsX, panelsY);
    if (useFarFieldDamping && options.includeRadiationDamping !== false) {
      addRadiationDamping(
        model.dampingRatios,
        computeThinBodyRadiationDampingRatios(model.frequencies, absoluteWeights, RADIATION_AIR)
      );
    }
    return model;
  }
  // Integrate signed shape displacement for the compact monopole; opposing patches
  // cancel. Use the original fundamental area integral to retain the legacy output level.
  const areaScale = (lengthX * lengthY) / (9 * panelsX * panelsY);
  model.radiationWeights.fill(0);
  for (let column = 0; column <= panelsX; column++) {
    const columnWeight = column === 0 || column === panelsX ? 1 : column % 2 === 0 ? 2 : 4;
    for (let row = 0; row <= panelsY; row++) {
      const rowWeight = row === 0 || row === panelsY ? 1 : row % 2 === 0 ? 2 : 4;
      const weight = areaScale * columnWeight * rowWeight;
      const firstMode = (column * (panelsY + 1) + row) * model.modeCount;
      for (let mode = 0; mode < model.modeCount; mode++) {
        model.radiationWeights[mode] += weight * model.modeShapes[firstMode + mode];
      }
    }
  }
  model.relativeRadiationOutputGain = normalizeRadiationWeights(
    model.frequencies,
    model.radiationWeights
  );
  model.radiationWeightUnits = 'relative-pascal-per-modal-velocity';
  return model;
}

function setBoxedPlateBodyRadiation(
  model: ModalModel,
  area: number,
  panelsX: number,
  panelsY: number
): Float64Array {
  const {frequencies, modeCount, modeShapes, vertexPositions, vertexCount} = model;
  // Assign the compact integral's Simpson area weights to the phased samples.
  const areaScale = area / (9 * panelsX * panelsY);
  const sampleAreas = new Float64Array(vertexCount);
  for (let column = 0; column <= panelsX; column++) {
    const columnWeight = column === 0 || column === panelsX ? 1 : column % 2 === 0 ? 2 : 4;
    for (let row = 0; row <= panelsY; row++) {
      const rowWeight = row === 0 || row === panelsY ? 1 : row % 2 === 0 ? 2 : 4;
      sampleAreas[column * (panelsY + 1) + row] = areaScale * columnWeight * rowWeight;
    }
  }
  const weights = computeBoxedPlateRadiationWeights(
    {frequencies, modeCount, modeShapes, samplePositions: vertexPositions, sampleAreas},
    RADIATION_AIR
  );
  const referenceIndex = weights.findIndex(weight => weight > 0);
  const referenceWeight = weights[referenceIndex];
  // Remove the reference frequency's monopole pressure factor for model-relative playback.
  model.relativeRadiationOutputGain =
    referenceIndex < 0
      ? 1
      : (referenceWeight * 4 * Math.PI) / (AIR_DENSITY * 2 * Math.PI * frequencies[referenceIndex]);
  model.radiationWeights =
    referenceIndex < 0 ? weights : weights.map(weight => weight / referenceWeight);
  model.radiationWeightUnits = 'relative-pascal-per-modal-velocity';
  return weights;
}
