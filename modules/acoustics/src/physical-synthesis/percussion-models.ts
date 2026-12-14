// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type BarUndercut,
  type MaterialProperties,
  type ModalModel,
  computeBeamCharacteristicRoots,
  computeBesselJ,
  computeMembraneFrequencies,
  createBarModalModel,
  createMembraneModalModel,
  solveBarLengthForFrequency
} from '../modal-analysis/index';
import {sampleMassNormalizedBeamShapes} from '../modal-analysis/bar-modes';
import {
  addRadiationDamping,
  computeAngularNorm,
  sampleCircularModes
} from '../modal-analysis/circular-sampling';
import type {BeamTheory} from '../modal-analysis/finite-element/beam-elements';
import {createBeamModalModel} from '../modal-analysis/finite-element/beam-modal-model';
import {computeBaffledMembraneAddedMass} from '../modal-analysis/membrane-modes';
import {createUnitQuadrature, validatePositiveParameter} from '../modal-analysis/modal-sampling';
import {
  computeBoxedPlateRadiationWeights,
  computeSlenderTubeRadiationWeights,
  computeThinBodyRadiationDampingRatios,
  normalizeRadiationWeights,
  type StripCrossSection
} from '../modal-analysis/radiation';
import {AIR_DENSITY, SPEED_OF_SOUND_IN_AIR} from './tuning';

/** Dimensions and sample-grid resolution for a uniform free-free bar. */
export interface FreeFreeBarModelOptions {
  /** Bar length along x in metres. */
  length: number;
  /** Bar width along y in metres. */
  width: number;
  /** Bar thickness along z in metres. */
  thickness: number;
  /** Structural material in SI units. */
  material: MaterialProperties;
  /** Number of elastic bending modes. Defaults to 8. */
  modeCount?: number;
  /** Number of mesh segments along x. Defaults to 64. */
  lengthSegments?: number;
  /** Number of mesh segments across y. Defaults to 4. */
  widthSegments?: number;
  /** Beam kinematics. Defaults to Euler–Bernoulli for direct bar model construction. */
  beamTheory?: BeamTheory;
  /** Defaults to 'lamb-strip', which keeps the across-width phase in radiation and damping. 'axial-line' is the compact legacy model. */
  stripCrossSection?: StripCrossSection;
  /** Material loss law. Defaults to 'constant-loss', a frequency-independent wood loss factor of
   * 0.004 (WOOD_CONSTANT_LOSS_FACTOR) for rosewood, else the material loss factor.
   * 'square-root-loss' is the legacy law: the loss factor at 1 kHz scaled by √(f/1 kHz). */
  materialDamping?: 'square-root-loss' | 'constant-loss';
}

/** Dimensions, undercut and sample-grid resolution for an undercut free-free bar. */
export interface UndercutBarModelOptions extends FreeFreeBarModelOptions {
  undercut: BarUndercut;
}

/** Dimensions and axial sample resolution for a free-free tubular bell. */
export interface TubularBellModelOptions {
  /** Tube length along x in metres. */
  length: number;
  /** Outer tube radius in metres. */
  outerRadius: number;
  /** Tube wall thickness in metres. */
  wallThickness: number;
  /** Structural material in SI units. */
  material: MaterialProperties;
  /** Number of elastic bending modes. Defaults to 10. */
  modeCount?: number;
  /** Number of axial mesh segments. Defaults to 64. */
  lengthSegments?: number;
  /** Defaults to 'transverse-dipole', the spherical RMS pressure of a rigid circular cylinder in
   * transverse motion. 'line-volume' is the legacy two-angle volume-source projection. */
  radiationModel?: 'line-volume' | 'transverse-dipole';
  /** Defaults to 'far-field-power', the transverse dipole's radiated power (no effect with
   * 'line-volume'). 'compact-multipole' is the legacy compact-moment damping. */
  radiationDamping?: 'compact-multipole' | 'far-field-power';
}

/** Physical parameters and polar sample-grid resolution of an air-loaded timpani head. */
export interface TimpaniModelOptions {
  /** Membrane radius in metres. */
  radius: number;
  /** Film mass per unit area in kilograms per square metre. */
  surfaceDensity: number;
  /** Uniform rim tension in newtons per metre. */
  tension: number;
  /** Number of modes to retain, up to the 18 available. Defaults to 18. */
  modeCount?: number;
  /** Number of radial mesh segments. Defaults to 24. */
  radialSegments?: number;
  /** Number of mesh segments in azimuth. Defaults to 48. */
  angularSegments?: number;
  /** Defaults to 'fixed-axisymmetric', adding ζ = 0.017 for axisymmetric modes.
   * 'far-field-power' uses the power of the head radiating from a closed kettle. */
  radiationDamping?: 'fixed-axisymmetric' | 'far-field-power';
}

const TIMPANI_FILM: MaterialProperties = Object.freeze({
  name: 'Polyester film (Mylar)',
  density: 1380,
  youngsModulus: 4e9,
  poissonRatio: 0.38,
  lossFactor: 0.006
});
// Model each face as an incompressible baffled half-space. Using the same
// loading on the kettle side approximates its air inertia without a cavity geometry.
const TIMPANI_LOADING_DENSITY = 2 * AIR_DENSITY;

// A unit radius, unit surface density and wave speed 2π make the numerical frequencies equal
// to the dimensionless Bessel roots. Cache their positions in the builder's ordered spectrum.
const TIMPANI_MODES = findTimpaniModes();
const TIMPANI_PITCH_MODE = TIMPANI_MODES[1];
const BELL_STRIKE_MODE = 3;
const DEFAULT_TUBULAR_BELL_RADIATION_MODEL = 'transverse-dipole';
// Bell decay times: the brass loss factor (ζ = 2.5e-4, Q = 2000) is an assumption and the main
// uncertainty. 'far-field-power' radiation damping is of the same size at the strike note (ka ≈ 0.8).
const DEFAULT_TUBULAR_BELL_RADIATION_DAMPING = 'far-field-power';
// Prerequisite for flipping to 'far-field-power': a timpani kettle cavity model. Without the
// kettle's air stiffness the (0,1) mode sits too low and its monopole radiation damping comes
// out below the legacy 0.017, lengthening its decay (open item).
const DEFAULT_TIMPANI_RADIATION_DAMPING = 'fixed-axisymmetric';
// Rosewood loss factor for 'constant-loss'. Hill (2011, UIUC REU, "Exponential Time Decay
// Constants of Marimba Bars") fitted the decays of partials f1, f4, f10 and f20 on the C2–C6
// bars of a Yamaha YM-5100A with the resonators removed: τ is inversely proportional to
// frequency, so the total η is frequency independent, at 0.0036–0.0068 with a mean of 0.0045.
// Rossing (Percussive Notes Research Edition, "Acoustics of Bar Percussion Instruments")
// measured bar-only T60 of 3.2 s at E3 and 0.5 s at E6, which is η ≈ 0.0042 and 0.0033. The
// bar adds its own air loss to 0.004, giving a total η of about 0.0042 at f0. Chaigne and
// Doutaut's (1997) xylophone law α = a0 + a2·ω² is not used, because the marimba data are flat
// in η, including the upper partials.
const WOOD_CONSTANT_LOSS_FACTOR = 0.004;
const DEFAULT_BAR_MATERIAL_DAMPING: 'square-root-loss' | 'constant-loss' = 'constant-loss';
const DEFAULT_BAR_STRIP_CROSS_SECTION = 'lamb-strip';
const RADIATION_AIR = {airDensity: AIR_DENSITY, speedOfSound: SPEED_OF_SOUND_IN_AIR};

/**
 * Builds mass-normalized bending modes (kg⁻¹ᐟ²) on the bar's top face.
 * The default Euler–Bernoulli beam has ratios 1:2.756:5.404 for a uniform section.
 * Rigid-body and torsional modes are omitted.
 * Relative pressure weights have unit fundamental gain. The default 'lamb-strip' retains Lamb-strip
 * across-width phase. Select 'axial-line' for the compact cross-section model.
 */
export function createFreeFreeBarModel(options: FreeFreeBarModelOptions): ModalModel {
  return createSampledFreeFreeBarModel(options);
}

/** Builds bending modes and relative pressure weights on the same top-face grid as a uniform bar.
 * Dipole radiation and damping default to 'lamb-strip'. Select 'axial-line' for the compact model. */
export function createUndercutBarModel(options: UndercutBarModelOptions): ModalModel {
  return createSampledFreeFreeBarModel(options, options.undercut);
}

function createSampledFreeFreeBarModel(
  options: FreeFreeBarModelOptions,
  undercut?: BarUndercut
): ModalModel {
  const {
    length,
    width,
    thickness,
    material,
    modeCount,
    lengthSegments = 64,
    widthSegments = 4,
    stripCrossSection = DEFAULT_BAR_STRIP_CROSS_SECTION,
    materialDamping = DEFAULT_BAR_MATERIAL_DAMPING
  } = options;
  const damping =
    materialDamping === 'constant-loss'
      ? {
          kind: 'loss-factor' as const,
          lossFactor: /\brosewood\b/i.test(material.name)
            ? WOOD_CONSTANT_LOSS_FACTOR
            : material.lossFactor
        }
      : undefined;
  validateSegments(lengthSegments, 'lengthSegments');
  validateSegments(widthSegments, 'widthSegments');
  const positions = new Float32Array(3 * (lengthSegments + 1) * (widthSegments + 1));
  for (let lengthIndex = 0; lengthIndex <= lengthSegments; lengthIndex++) {
    for (let widthIndex = 0; widthIndex <= widthSegments; widthIndex++) {
      const offset = 3 * (lengthIndex * (widthSegments + 1) + widthIndex);
      positions[offset] = (length * lengthIndex) / lengthSegments;
      positions[offset + 1] = width * (widthIndex / widthSegments - 0.5);
      positions[offset + 2] = thickness / 2;
    }
  }

  const beamOptions = {
    length,
    width,
    thickness,
    material,
    modeCount,
    radiationModel: 'thin-body-dipole' as const,
    stripCrossSection,
    ...(damping ? {damping} : {}),
    boundary: 'free-free' as const,
    vertexPositions: positions,
    undercut,
    label: undercut ? 'Undercut free-free bar' : 'Uniform free-free bar'
  };
  const timoshenko = options.beamTheory === 'timoshenko';
  const model = timoshenko
    ? createBeamModalModel(
        {
          ...createRectangularBeamOptions(options, undercut),
          vertexPositions: positions,
          label: beamOptions.label,
          radiationModel: beamOptions.radiationModel,
          stripCrossSection,
          ...(damping ? {damping} : {})
        },
        getBarBreakpoints(length, undercut)
      )
    : createBarModalModel(beamOptions);
  // The absolute weights already include the frequency dependence of pressure per velocity.
  const fundamentalWeight = model.radiationWeights[0];
  if (fundamentalWeight > 0) {
    for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
      model.radiationWeights[modeIndex] /= fundamentalWeight;
    }
  }
  model.radiationWeightUnits = 'relative-pascal-per-modal-velocity';
  return model;
}

/** Converts a rectangular percussion bar and optional cut to beam FEM inputs. */
export function createRectangularBeamOptions(
  options: FreeFreeBarModelOptions,
  undercut?: BarUndercut
) {
  const {length, width, thickness, material, beamTheory, modeCount} = options;
  if (
    undercut &&
    !(
      undercut.length > 0 &&
      undercut.length <= length &&
      undercut.depth >= 0 &&
      undercut.depth < thickness
    )
  ) {
    throw new RangeError('The undercut must fit inside the bar length and thickness.');
  }
  const section = {width, thickness};
  const halfChord = (undercut?.length ?? 0) / 2;
  const depth = undercut?.depth ?? 0;
  const circular = undercut?.profile === 'circular';
  if (circular && depth > halfChord) {
    throw new RangeError('Circular undercut depth must not exceed half the cut length.');
  }
  const radius = circular && depth > 0 ? (halfChord ** 2 + depth ** 2) / (2 * depth) : 0;
  const exponent = undercut?.profile === 'polynomial' ? 4 : 2;
  return {
    length,
    material,
    modeCount,
    beamTheory,
    section(position: number) {
      const offset = Math.abs(position - length / 2);
      section.thickness = thickness;
      if (offset < halfChord && depth > 0) {
        const removed = circular
          ? depth -
            offset ** 2 / (radius + Math.sqrt(Math.max(0, (radius - offset) * (radius + offset))))
          : depth * (1 - (offset / halfChord) ** exponent);
        section.thickness -= removed;
      }
      return section;
    }
  };
}

export function getBarBreakpoints(length: number, undercut?: BarUndercut): number[] {
  return undercut ? [(length - undercut.length) / 2, (length + undercut.length) / 2] : [];
}

/** Solves the uniform bar length in metres from mode one's frequency in hertz. */
export function solveFreeFreeBarLength(
  frequency: number,
  thickness: number,
  material: MaterialProperties
): number {
  // Width cancels in I/A. The shared solver needs only thickness and material for the inversion.
  return solveBarLengthForFrequency({frequency, width: thickness, thickness, material});
}

/**
 * Builds mass-normalized transverse bending modes (kg⁻¹ᐟ²) of a free-free tube.
 * One axial line on the outer surface represents motion in one radial direction (+z).
 * The default 'transverse-dipole' gives spherical RMS pressure with the rigid-cylinder response;
 * 'line-volume' uses the legacy two off-normal projections. Both scale the fundamental to one.
 * Damping defaults to the material law plus the dipole's radiated power ('far-field-power');
 * 'compact-multipole' restores the legacy compact losses.
 */
export function createTubularBellModel(options: TubularBellModelOptions): ModalModel {
  const {
    length,
    outerRadius,
    wallThickness,
    material,
    modeCount = 10,
    lengthSegments = 64,
    radiationModel = DEFAULT_TUBULAR_BELL_RADIATION_MODEL,
    radiationDamping = DEFAULT_TUBULAR_BELL_RADIATION_DAMPING
  } = options;
  validateSegments(lengthSegments, 'lengthSegments');
  const {area, momentPerArea} = computeTubeSection(outerRadius, wallThickness);
  // An equivalent rectangle with the same A and I/A yields the tube's frequencies and mass
  // normalization in the shared free-free beam builder.
  const thickness = Math.sqrt(12 * momentPerArea);
  const width = area / thickness;
  const positions = new Float32Array(3 * (lengthSegments + 1));
  for (let lengthIndex = 0; lengthIndex <= lengthSegments; lengthIndex++) {
    positions[3 * lengthIndex] = (length * lengthIndex) / lengthSegments;
    positions[3 * lengthIndex + 2] = outerRadius;
  }
  const useFarFieldDamping =
    radiationModel === 'transverse-dipole' && radiationDamping === 'far-field-power';
  const model = createBarModalModel({
    length,
    width,
    thickness,
    material,
    modeCount,
    boundary: 'free-free',
    includeRadiationDamping: !useFarFieldDamping,
    vertexPositions: positions,
    label: 'Free-free tubular bell'
  });
  if (radiationModel === 'transverse-dipole') {
    const absoluteWeights = setTransverseDipoleRadiation(
      model,
      length,
      outerRadius,
      material.density * width * thickness
    );
    if (useFarFieldDamping) {
      addRadiationDamping(
        model.dampingRatios,
        computeThinBodyRadiationDampingRatios(model.frequencies, absoluteWeights, RADIATION_AIR)
      );
    }
  } else {
    setTubularBellRadiation(model, length);
  }
  return model;
}

/**
 * Solves the tube length in metres for a strike note in hertz. Modes 4–6 approximate
 * 2:3:4 of the missing fundamental (Rossing, The Science of Sound); tune mode 4 to twice the note.
 */
export function solveTubularBellLength(
  strikeNoteFrequency: number,
  outerRadius: number,
  wallThickness: number,
  material: MaterialProperties
): number {
  validatePositiveParameter(strikeNoteFrequency, 'strikeNoteFrequency');
  const {momentPerArea} = computeTubeSection(outerRadius, wallThickness);
  const roots = computeBeamCharacteristicRoots('free-free', BELL_STRIKE_MODE + 1);
  return (
    roots[BELL_STRIKE_MODE] *
    Math.sqrt(
      Math.sqrt((material.youngsModulus * momentPerArea) / material.density) /
        (4 * Math.PI * strikeNoteFrequency)
    )
  );
}

/**
 * Builds mass-normalized air-loaded membrane modes (kg⁻¹ᐟ²) with a fixed rim. Samples
 * the cosine angular modes with orders m=0–5 and n=1–3. Sine partners are omitted.
 * Relative pressure weights use a listener 45° off the normal in the cosine antinode plane.
 * Damping defaults to film losses plus a fixed axisymmetric term. Select 'far-field-power'
 * to compute the radiation loss from the head's spherical RMS pressure on a closed kettle.
 */
export function createTimpaniModel(options: TimpaniModelOptions): ModalModel {
  const {
    radius,
    surfaceDensity,
    tension,
    modeCount = TIMPANI_MODES.length,
    radialSegments = 24,
    angularSegments = 48,
    radiationDamping = DEFAULT_TIMPANI_RADIATION_DAMPING
  } = options;
  validateSegments(radialSegments, 'radialSegments');
  validateSegments(angularSegments, 'angularSegments');
  if (!Number.isInteger(modeCount) || modeCount < 1 || modeCount > TIMPANI_MODES.length) {
    throw new RangeError(
      `createTimpaniModel modeCount must be between 1 and ${TIMPANI_MODES.length}`
    );
  }

  const positions = createTimpaniPositions(radius, radialSegments, angularSegments);
  const membrane = createMembraneModalModel({
    radius,
    tension,
    arealDensity: surfaceDensity,
    modeCount: TIMPANI_MODES[modeCount - 1].membraneIndex + 1,
    includeDegenerateModes: false,
    vertexPositions: positions,
    label: 'Air-loaded timpani head'
  });
  const frequencies = new Float64Array(modeCount);
  const dampingRatios = new Float64Array(modeCount);
  const radiationWeights = new Float64Array(modeCount);
  const modeShapes = new Float32Array(membrane.vertexCount * modeCount);
  const useFarFieldDamping = radiationDamping === 'far-field-power';
  const normalizations = useFarFieldDamping ? new Float64Array(modeCount) : undefined;
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const {membraneIndex, root, circularOrder} = TIMPANI_MODES[modeIndex];
    const effectiveDensity = computeTimpaniDensity(surfaceDensity, radius, circularOrder, root);
    const densityScale = Math.sqrt(surfaceDensity / effectiveDensity);
    const frequency = densityScale * membrane.frequencies[membraneIndex];
    frequencies[modeIndex] = frequency;
    // Fixed axisymmetric damping represents monopole losses with an extra 0.017.
    dampingRatios[modeIndex] =
      TIMPANI_FILM.lossFactor / 2 + (!useFarFieldDamping && circularOrder === 0 ? 0.017 : 0);
    for (let vertexIndex = 0; vertexIndex < membrane.vertexCount; vertexIndex++) {
      modeShapes[vertexIndex * modeCount + modeIndex] =
        densityScale * membrane.modeShapes[vertexIndex * membrane.modeCount + membraneIndex];
    }
    // Use the same effective mass as the exported mode shapes for both pressure calculations.
    const rimSlope = computeBesselJ(circularOrder + 1, root);
    const normalization =
      Math.sqrt(2 / (effectiveDensity * radius ** 2 * computeAngularNorm(circularOrder))) /
      Math.abs(rimSlope);
    if (normalizations) {
      normalizations[modeIndex] = normalization;
    }
    radiationWeights[modeIndex] = computeTimpaniRadiation(
      root,
      circularOrder,
      frequency,
      radius,
      rimSlope,
      normalization
    );
  }
  if (normalizations) {
    const modes = Array.from(frequencies, (frequency, modeIndex) => ({
      mode: {...TIMPANI_MODES[modeIndex], frequency},
      sine: false
    }));
    const maximumAcousticPhase =
      (2 * Math.PI * radius * Math.max(...frequencies)) / SPEED_OF_SOUND_IN_AIR;
    const samples = sampleCircularModes(
      modes,
      radius,
      ({root, circularOrder}, fraction, modeIndex) =>
        normalizations[modeIndex] * computeBesselJ(circularOrder, root * fraction),
      maximumAcousticPhase
    );
    const absoluteWeights = computeBoxedPlateRadiationWeights(
      {frequencies, ...samples},
      RADIATION_AIR
    );
    addRadiationDamping(
      dampingRatios,
      computeThinBodyRadiationDampingRatios(frequencies, absoluteWeights, RADIATION_AIR)
    );
  }
  const relativeRadiationOutputGain = normalizeRadiationWeights(frequencies, radiationWeights);
  return {
    ...membrane,
    frequencies,
    dampingRatios,
    radiationWeights,
    radiationWeightUnits: 'relative-pascal-per-modal-velocity',
    relativeRadiationOutputGain,
    modeShapes,
    modeCount,
    material: {...TIMPANI_FILM}
  };
}

/**
 * Solves uniform timpani tension in N/m for the air-loaded (1,1) mode at pitchFrequency in
 * hertz. Radius is in metres and surface density is in kg/m².
 */
export function solveTimpaniTension(
  pitchFrequency: number,
  radius: number,
  surfaceDensity: number
): number {
  validatePositiveParameter(pitchFrequency, 'pitchFrequency');
  validatePositiveParameter(radius, 'radius');
  validatePositiveParameter(surfaceDensity, 'surfaceDensity');
  const {circularOrder, root} = TIMPANI_PITCH_MODE;
  const effectiveDensity = computeTimpaniDensity(surfaceDensity, radius, circularOrder, root);
  return effectiveDensity * ((2 * Math.PI * radius * pitchFrequency) / root) ** 2;
}

function computeTubeSection(outerRadius: number, wallThickness: number) {
  validatePositiveParameter(outerRadius, 'outerRadius');
  validatePositiveParameter(wallThickness, 'wallThickness');
  if (wallThickness >= outerRadius) {
    throw new RangeError('Tube wallThickness must be less than outerRadius');
  }
  const innerRadius = outerRadius - wallThickness;
  return {
    area: Math.PI * wallThickness * (outerRadius + innerRadius),
    momentPerArea: (outerRadius ** 2 + innerRadius ** 2) / 4
  };
}

function setTransverseDipoleRadiation(
  model: ModalModel,
  length: number,
  outerRadius: number,
  linearDensity: number
): Float64Array {
  const {frequencies, modeCount} = model;
  const roots = computeBeamCharacteristicRoots('free-free', modeCount);
  const acousticPhase =
    (2 * Math.PI * (frequencies[modeCount - 1] ?? 0) * length) / SPEED_OF_SOUND_IN_AIR;
  // Resolve the product of the fastest structural and acoustic oscillations.
  const sampleCount = Math.max(
    20 * modeCount,
    Math.ceil((acousticPhase + (roots[modeCount - 1] ?? 0)) / 2) + 8
  );
  const quadrature = createUnitQuadrature(sampleCount);
  const {sampleShapes} = sampleMassNormalizedBeamShapes(
    'free-free',
    roots,
    linearDensity * length,
    quadrature
  );
  const samplePositions = new Float64Array(3 * sampleCount);
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    samplePositions[3 * sampleIndex] = quadrature.nodes[sampleIndex] * length;
  }
  const weights = computeSlenderTubeRadiationWeights(
    {
      frequencies,
      modeCount,
      modeShapes: sampleShapes,
      samplePositions,
      sampleLengths: quadrature.weights.map(weight => weight * length),
      outerRadius,
      crossSection: 'rigid-cylinder'
    },
    RADIATION_AIR
  );
  const fundamentalWeight = weights[0];
  model.radiationWeights =
    fundamentalWeight > 0 ? weights.map(weight => weight / fundamentalWeight) : weights;
  model.radiationWeightUnits = 'relative-pascal-per-modal-velocity';
  return weights;
}

function setTubularBellRadiation(model: ModalModel, length: number): void {
  const roots = computeBeamCharacteristicRoots('free-free', model.modeCount);
  for (let modeIndex = 0; modeIndex < model.modeCount; modeIndex++) {
    const acousticPhase =
      (2 * Math.PI * model.frequencies[modeIndex] * length) / SPEED_OF_SOUND_IN_AIR;
    const root = roots[modeIndex];
    const shapeAtEnd = model.modeShapes[modeIndex];
    const edgeExponential = Math.exp(-root);
    const sigma =
      (1 + edgeExponential ** 2 - 2 * edgeExponential * Math.cos(root)) /
      (1 - edgeExponential ** 2 - 2 * edgeExponential * Math.sin(root));
    const edgeSlope = -sigma * root * shapeAtEnd;
    const symmetric = modeIndex % 2 === 0;
    // Far-field line-source volume velocity at two representative angles from the normal.
    // The exact monopole and dipole vanish by orthogonality to rigid translation and rotation.
    // Finite propagation phase retains the next spatial moments: even (quadrupole) and odd
    // (octupole).
    model.radiationWeights[modeIndex] = Math.hypot(
      computeBeamRadiation(root, shapeAtEnd, edgeSlope, acousticPhase * 0.35, symmetric),
      computeBeamRadiation(root, shapeAtEnd, edgeSlope, acousticPhase * 0.65, symmetric)
    );
  }
  normalizeRadiationWeights(model.frequencies, model.radiationWeights);
  model.radiationWeightUnits = 'relative-pascal-per-modal-velocity';
}

function computeBeamRadiation(
  root: number,
  edgeShape: number,
  edgeSlope: number,
  phase: number,
  symmetric: boolean
): number {
  // Integrate the harmonic phase factor against the mode using φ'''' = β⁴φ, with zero
  // bending moment and shear at both ends. Resolve the removable pole at phase = β by
  // differentiating the numerator and the vanishing denominator factor.
  const atPole = Math.abs(root - phase) < 1e-6 * root;
  const angle = (atPole ? root : phase) / 2;
  const sine = Math.sin(angle);
  const cosine = Math.cos(angle);
  const projection = atPole
    ? symmetric
      ? (edgeSlope / 2 + edgeShape) * sine + (root * edgeShape * cosine) / 2
      : -(edgeSlope / 2 + edgeShape) * cosine + (root * edgeShape * sine) / 2
    : (symmetric
        ? edgeSlope * cosine - phase * edgeShape * sine
        : edgeSlope * sine + phase * edgeShape * cosine) /
      (root - phase);
  return (2 * phase ** 2 * projection) / ((root + phase) * (root ** 2 + phase ** 2));
}

function findTimpaniModes() {
  const {frequencies, circularOrders, radialOrders} = computeMembraneFrequencies({
    radius: 1,
    tension: (2 * Math.PI) ** 2,
    arealDensity: 1,
    modeCount: 48,
    includeDegenerateModes: false
  });
  return Array.from(frequencies, (root, membraneIndex) => ({
    root,
    membraneIndex,
    circularOrder: circularOrders[membraneIndex],
    radialOrder: radialOrders[membraneIndex]
  })).filter(({circularOrder, radialOrder}) => circularOrder <= 5 && radialOrder <= 3);
}

function computeTimpaniDensity(
  surfaceDensity: number,
  radius: number,
  circularOrder: number,
  root: number
): number {
  return (
    surfaceDensity +
    computeBaffledMembraneAddedMass(radius, TIMPANI_LOADING_DENSITY, circularOrder, root)
  );
}

function createTimpaniPositions(radius: number, radialSegments: number, angularSegments: number) {
  const positions = new Float32Array(3 * (1 + radialSegments * angularSegments));
  for (let radialIndex = 1; radialIndex <= radialSegments; radialIndex++) {
    const ringRadius = (radius * radialIndex) / radialSegments;
    for (let angleIndex = 0; angleIndex < angularSegments; angleIndex++) {
      const angle = (2 * Math.PI * angleIndex) / angularSegments;
      const offset = 3 * (1 + (radialIndex - 1) * angularSegments + angleIndex);
      positions[offset] = ringRadius * Math.cos(angle);
      positions[offset + 1] = ringRadius * Math.sin(angle);
    }
  }
  return positions;
}

function computeTimpaniRadiation(
  root: number,
  circularOrder: number,
  frequency: number,
  radius: number,
  rimSlope: number,
  normalization: number
): number {
  // Finite-wavelength projection to a listener 45° off the normal, in the plane of the
  // cosine antinode. The angular integral gives J_m of the acoustic phase. At long
  // wavelengths m=0 reduces to the volume monopole and m=1 to the dipole.
  const phase = (2 * Math.PI * frequency * radius * Math.SQRT1_2) / SPEED_OF_SOUND_IN_AIR;
  const projection =
    Math.abs(root - phase) < 1e-6 * root
      ? rimSlope ** 2 / 2
      : (root * rimSlope * computeBesselJ(circularOrder, phase)) / (root ** 2 - phase ** 2);
  return Math.abs(2 * Math.PI * radius ** 2 * normalization * projection);
}

function validateSegments(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new RangeError(`${name} must be a positive integer`);
  }
}
