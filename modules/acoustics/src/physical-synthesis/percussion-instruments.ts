// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type BarUndercut,
  MATERIALS,
  type MaterialName,
  type MaterialProperties,
  type ModalModel,
  solveBarLengthForFrequency,
  solveBarUndercutForPartialRatios
} from '../modal-analysis/index';
import type {BeamTheory} from '../modal-analysis/finite-element/beam-elements';
import {computeBeamFrequencies} from '../modal-analysis/finite-element/beam-modal-model';
import {MALLETS, type MalletProperties} from './hertzian-contact';
import {
  ModalResonatorBank,
  type ModalResonatorBankOptions,
  solveTubeLength
} from './modal-resonator-bank';
import {
  createFreeFreeBarModel,
  createRectangularBeamOptions,
  createTimpaniModel,
  createTubularBellModel,
  createUndercutBarModel,
  type FreeFreeBarModelOptions,
  getBarBreakpoints,
  solveFreeFreeBarLength,
  solveTimpaniTension,
  solveTubularBellLength,
  type TimpaniModelOptions,
  type TubularBellModelOptions
} from './percussion-models';
import {computeMidiNoteFrequency} from './tuning';

/** A percussion voice, its shared structural model and the intended musical pitch. */
export interface PercussionInstrument {
  /** Stateful mono renderer. */
  voice: ModalResonatorBank;
  /** Modal geometry in metres and structural frequencies in hertz. */
  model: ModalModel;
  /** Fundamental or perceived strike note in hertz. */
  targetFrequency: number;
  /** Human-readable description of the instrument and its physical dimensions. */
  description: string;
}

/** Render and modal settings shared by the percussion factories. */
export interface PercussionInstrumentOptions {
  /** Audio render rate in samples per second. Defaults to 48000. */
  sampleRate?: number;
  /** Mallet head properties in SI units. Defaults to the instrument's usual mallet. */
  mallet?: MalletProperties;
  /** Linear audio gain. Defaults to an instrument-specific value. */
  outputGain?: number;
  /** Number of structural modes. Defaults to the model's preset. */
  modeCount?: number;
  /** Dynamic Hertz contact by default. Use 'half-sine' for prescribed pulses. */
  contactModel?: ModalResonatorBankOptions['contactModel'];
}

/** Marimba settings, optionally including the tuned resonator tube. */
export interface MarimbaBarOptions extends PercussionInstrumentOptions {
  /** Adds a quarter-wave resonator at the first bar frequency. Its inner diameter equals the bar width. Defaults to true. */
  withResonatorTube?: boolean;
  /** Defaults to a quartic undercut tuned to 1:4:10. Uniform preserves the uncut bar. */
  tuning?: 'undercut' | 'uniform';
  /** Includes shear deformation and rotary inertia by default. */
  beamTheory?: BeamTheory;
  /** Defaults to 'lamb-strip' (across-width phase in radiation and damping). 'axial-line' is the compact legacy model. */
  stripCrossSection?: FreeFreeBarModelOptions['stripCrossSection'];
}

interface MarimbaBarGeometry {
  length: number;
  /** Width in metres, graduated by MIDI note or 0.055 for explicit lengths. */
  width: number;
  thickness: number;
  undercut?: BarUndercut;
}

const MARIMBA_WIDTH = 0.055;
const MARIMBA_THICKNESS = 0.02;
const MARIMBA_UNDERCUT_PROFILE = 'polynomial';
const MARIMBA_REFERENCE_MATERIAL = MATERIALS['wood-rosewood'];
let marimbaUndercut: {lengthFraction: number; depth: number; lengthAtOneHertz: number} | undefined;
const marimbaGeometryCache = new Map<string, MarimbaBarGeometry>();

/**
 * Returns bar width in metres from MIDI note using the digi-orc 88055d3 fit
 * (1.4 mm RMS) to commercial five-octave rosewood marimba widths tabulated by
 * J. La Favre (https://www.lafavre.us/marimba-bars.htm).
 */
export function computeMarimbaBarWidth(note: number): number {
  if (!Number.isFinite(note)) {
    throw new RangeError('computeMarimbaBarWidth requires a finite MIDI note');
  }
  return 0.0283 + 0.0426 * Math.exp(-(note - 36) / 48.5);
}

/**
 * Creates a 20 mm thick marimba bar with width graduated by MIDI note.
 * An explicit length in metres uses 55 mm wide stock. By default a central quartic
 * undercut tunes the first three bending partials to 1:4:10. Set tuning to 'uniform'
 * for the uncut bar.
 * Dipole radiation and damping default to 'lamb-strip'. Select 'axial-line' for the compact model.
 */
export function createMarimbaBar(
  noteOrLength: number | {lengthMeters: number},
  material: MaterialName | MaterialProperties = 'wood-rosewood',
  options: MarimbaBarOptions = {}
): PercussionInstrument & {barGeometry: MarimbaBarGeometry} {
  const barMaterial = typeof material === 'string' ? MATERIALS[material] : material;
  const {beamTheory = 'timoshenko', tuning = 'undercut'} = options;
  const noteFrequency =
    typeof noteOrLength === 'number' ? computeMidiNoteFrequency(noteOrLength) : undefined;
  const fixedLength = typeof noteOrLength === 'number' ? undefined : noteOrLength.lengthMeters;
  const width =
    typeof noteOrLength === 'number' ? computeMarimbaBarWidth(noteOrLength) : MARIMBA_WIDTH;
  const barGeometry =
    beamTheory === 'timoshenko'
      ? solveTimoshenkoMarimbaGeometry(
          noteFrequency,
          fixedLength,
          width,
          barMaterial,
          tuning === 'undercut'
        )
      : getEulerBernoulliMarimbaGeometry(
          noteFrequency,
          fixedLength,
          width,
          barMaterial,
          tuning === 'undercut'
        );
  const {length, undercut} = barGeometry;
  const modelOptions = {
    ...barGeometry,
    beamTheory,
    material: barMaterial,
    modeCount: options.modeCount,
    stripCrossSection: options.stripCrossSection
  };
  const model = undercut
    ? createUndercutBarModel({...modelOptions, undercut})
    : createFreeFreeBarModel(modelOptions);
  if (model.modeCount === 0) {
    throw new RangeError('createMarimbaBar requires at least one bending mode');
  }
  const barFrequency = model.frequencies[0];
  const targetFrequency = noteFrequency ?? barFrequency;
  // La Favre's built tubes have inner diameters close to the bar widths. At C6,
  // ka ≈ 0.42, within the low-ka end correction and radiation resistance range
  // (about 0.5). At C7, ka reaches about 0.78.
  const radius = barGeometry.width / 2;
  const tubeResonator =
    options.withResonatorTube === false
      ? undefined
      : {
          length: solveTubeLength(barFrequency, radius),
          radius
        };
  // As on an acoustic marimba, the higher bars need firmer mallets with shorter contact.
  const defaultMallet =
    targetFrequency < 200
      ? MALLETS.yarn
      : targetFrequency < 400
        ? MALLETS['rubber-soft']
        : MALLETS['rubber-hard'];
  const voice = new ModalResonatorBank(model, {
    sampleRate: options.sampleRate ?? 48000,
    mallet: options.mallet ?? defaultMallet,
    contactModel: options.contactModel,
    outputGain: options.outputGain ?? 2,
    excitationVertexIndex: Math.floor(model.vertexCount / 2),
    tubeResonator
  });
  return {
    voice,
    model,
    targetFrequency,
    barGeometry,
    description: `${barMaterial.name} bar, ${length.toFixed(3)} m long, ${barGeometry.width.toFixed(3)} m wide${undercut ? ', quartic undercut tuned 1:4:10' : ''}${tubeResonator ? ' with a tuned tube' : ''}`
  };
}

function getEulerBernoulliMarimbaGeometry(
  frequency: number | undefined,
  fixedLength: number | undefined,
  width: number,
  material: MaterialProperties,
  tuneUndercut: boolean
): MarimbaBarGeometry {
  const cut = tuneUndercut ? getMarimbaUndercut() : undefined;
  const length = fixedLength ?? solveMarimbaLength(frequency!, material, cut);
  const undercut: BarUndercut | undefined = cut && {
    length: length * cut.lengthFraction,
    depth: cut.depth,
    profile: MARIMBA_UNDERCUT_PROFILE
  };
  return {length, width, thickness: MARIMBA_THICKNESS, undercut};
}

function solveTimoshenkoMarimbaGeometry(
  frequency: number | undefined,
  fixedLength: number | undefined,
  width: number,
  material: MaterialProperties,
  tuneUndercut: boolean
): MarimbaBarGeometry {
  const key = JSON.stringify([
    frequency,
    fixedLength,
    width,
    tuneUndercut,
    material.youngsModulus,
    material.density,
    material.poissonRatio,
    material.shearModulus
  ]);
  const cached = marimbaGeometryCache.get(key);
  if (cached) return {...cached, undercut: cached.undercut && {...cached.undercut}};

  // Use a uniform slender-beam pitch estimate as a starting length. The optimizer
  // then varies length, normalized cut chord and normalized cut depth together.
  const initialLength =
    fixedLength ?? solveFreeFreeBarLength(frequency!, MARIMBA_THICKNESS, material);
  const parameters = tuneUndercut ? [0, 0.45, 0.56] : [0];
  const createGeometry = ([logLength, cutChord, cutDepth]: number[]): MarimbaBarGeometry => {
    const length = initialLength * Math.exp(logLength);
    return {
      length,
      width,
      thickness: MARIMBA_THICKNESS,
      undercut: tuneUndercut
        ? {
            length: cutChord * length,
            depth: cutDepth * MARIMBA_THICKNESS,
            profile: MARIMBA_UNDERCUT_PROFILE
          }
        : undefined
    };
  };
  const evaluate = (values: number[]) => {
    const geometry = createGeometry(values);
    const options = createRectangularBeamOptions(
      {...geometry, material, beamTheory: 'timoshenko', modeCount: tuneUndercut ? 3 : 1},
      geometry.undercut
    );
    const [first, second, third] = computeBeamFrequencies(
      {...options, elementCount: 80},
      getBarBreakpoints(geometry.length, geometry.undercut),
      true
    );
    const pitchError = frequency === undefined ? values[0] : Math.log(first / frequency);
    return tuneUndercut
      ? [pitchError, Math.log(second / (4 * first)), Math.log(third / (10 * first))]
      : [pitchError];
  };
  if (tuneUndercut || frequency !== undefined) {
    const difference = 0.0002;
    let errors = evaluate(parameters);
    for (let iteration = 0; Math.hypot(...errors) > 0.00001; iteration++) {
      const jacobian = parameters.map((_, column) => {
        const perturbed = parameters.slice();
        perturbed[column] += difference;
        return evaluate(perturbed).map((error, row) => (error - errors[row]) / difference);
      });
      const step = solveMarimbaTuningStep(jacobian, errors);
      let improved = false;
      for (let gain = 1; gain >= 1 / 128; gain /= 2) {
        const candidate = parameters.map((value, index) => value - gain * step[index]);
        if (
          tuneUndercut &&
          !(candidate[1] > 0 && candidate[1] < 1 && candidate[2] > 0 && candidate[2] < 1)
        ) {
          continue;
        }
        const candidateErrors = evaluate(candidate);
        if (Math.hypot(...candidateErrors) < Math.hypot(...errors)) {
          parameters.splice(0, parameters.length, ...candidate);
          errors = candidateErrors;
          improved = true;
          break;
        }
      }
      if (!improved || iteration === 23) {
        throw new RangeError('Marimba bar could not be tuned to the requested pitch and ratios.');
      }
    }
  }
  const geometry = createGeometry(parameters);
  if (marimbaGeometryCache.size >= 256) {
    const oldest = marimbaGeometryCache.keys().next();
    if (!oldest.done) marimbaGeometryCache.delete(oldest.value);
  }
  marimbaGeometryCache.set(key, geometry);
  return {...geometry, undercut: geometry.undercut && {...geometry.undercut}};
}

/** Solves the at-most 3 × 3 tuning Jacobian with partial pivoting. */
function solveMarimbaTuningStep(columns: number[][], errors: number[]): number[] {
  const size = errors.length;
  const rows = errors.map((error, row) => [...columns.map(column => column[row]), error]);
  for (let pivot = 0; pivot < size; pivot++) {
    let largest = pivot;
    for (let row = pivot + 1; row < size; row++) {
      if (Math.abs(rows[row][pivot]) > Math.abs(rows[largest][pivot])) largest = row;
    }
    [rows[pivot], rows[largest]] = [rows[largest], rows[pivot]];
    const diagonal = rows[pivot][pivot];
    for (let column = pivot; column <= size; column++) rows[pivot][column] /= diagonal;
    for (let row = 0; row < size; row++) {
      if (row === pivot) continue;
      const scale = rows[row][pivot];
      for (let column = pivot; column <= size; column++)
        rows[row][column] -= scale * rows[pivot][column];
    }
  }
  return rows.map(row => row[size]);
}

function getMarimbaUndercut(): NonNullable<typeof marimbaUndercut> {
  if (!marimbaUndercut) {
    const length = 0.4;
    const referenceBar = {
      length,
      width: MARIMBA_WIDTH,
      thickness: MARIMBA_THICKNESS,
      material: MARIMBA_REFERENCE_MATERIAL
    };
    const {depth, undercutLength} = solveBarUndercutForPartialRatios({
      ...referenceBar,
      undercut: {length: 0.6 * length, depth: 0, profile: MARIMBA_UNDERCUT_PROFILE},
      targetRatios: [4, 10]
    });
    marimbaUndercut = {
      depth,
      lengthFraction: undercutLength / length,
      lengthAtOneHertz: solveBarLengthForFrequency({
        ...referenceBar,
        undercut: {length: undercutLength, depth, profile: MARIMBA_UNDERCUT_PROFILE},
        frequency: 1
      })
    };
  }
  return marimbaUndercut;
}

function solveMarimbaLength(
  frequency: number,
  material: MaterialProperties,
  cut: typeof marimbaUndercut
): number {
  if (!cut) {
    return solveFreeFreeBarLength(frequency, MARIMBA_THICKNESS, material);
  }
  // With depth/thickness and cut length/bar length fixed, the rectangular
  // section's width cancels. Every frequency scales as √(E/ρ) / length².
  const materialScale =
    material.youngsModulus /
    material.density /
    (MARIMBA_REFERENCE_MATERIAL.youngsModulus / MARIMBA_REFERENCE_MATERIAL.density);
  return (cut.lengthAtOneHertz * materialScale ** 0.25) / Math.sqrt(frequency);
}

/** Creates a brass tubular bell with a 38 mm diameter, a 1.5 mm wall, and a MIDI strike note.
 * Defaults to rigid-cylinder 'transverse-dipole' pressure with 'far-field-power' air damping derived
 * from that pressure. 'line-volume' and 'compact-multipole' select the legacy models. */
export function createTubularBell(
  note: number,
  options: PercussionInstrumentOptions &
    Pick<TubularBellModelOptions, 'radiationModel' | 'radiationDamping'> = {}
): PercussionInstrument {
  const targetFrequency = computeMidiNoteFrequency(note);
  const outerRadius = 0.019;
  const wallThickness = 0.0015;
  const material = MATERIALS.brass;
  const length = solveTubularBellLength(targetFrequency, outerRadius, wallThickness, material);
  const model = createTubularBellModel({
    length,
    outerRadius,
    wallThickness,
    material,
    modeCount: options.modeCount,
    radiationModel: options.radiationModel,
    radiationDamping: options.radiationDamping
  });
  const voice = new ModalResonatorBank(model, {
    sampleRate: options.sampleRate ?? 48000,
    mallet: options.mallet ?? MALLETS['brass-hammer'],
    contactModel: options.contactModel,
    outputGain: options.outputGain ?? 0.04
  });
  return {voice, model, targetFrequency, description: `Brass tube, ${length.toFixed(3)} m long`};
}

/** Creates an air-loaded timpani head from a MIDI pitch using a 0.19 mm Mylar film.
 * Defaults to 'fixed-axisymmetric' radiation damping. Select 'far-field-power' for closed-kettle loss. */
export function createTimpani(
  note: number,
  options: PercussionInstrumentOptions & Pick<TimpaniModelOptions, 'radiationDamping'> = {}
): PercussionInstrument {
  const targetFrequency = computeMidiNoteFrequency(note);
  // Typical orchestral kettles in this register run from about 26 to 32 inches in diameter.
  // Interpolate radius across the target range A2–A3; tension sets pitch for any chosen radius.
  const radius = 0.4 - 0.07 * Math.min(1, Math.max(0, (note - 45) / 12));
  const surfaceDensity = 1380 * 0.00019;
  const tension = solveTimpaniTension(targetFrequency, radius, surfaceDensity);
  const radialSegments = 24;
  const angularSegments = 48;
  const model = createTimpaniModel({
    radius,
    surfaceDensity,
    tension,
    modeCount: options.modeCount,
    radiationDamping: options.radiationDamping,
    radialSegments,
    angularSegments
  });
  // The default strike vertex is on the x-axis about 60% of the way from the centre to the rim.
  const strikeRing = Math.round(0.6 * radialSegments);
  const voice = new ModalResonatorBank(model, {
    sampleRate: options.sampleRate ?? 48000,
    mallet: options.mallet ?? MALLETS['felt-timpani'],
    contactModel: options.contactModel,
    outputGain: options.outputGain ?? 1,
    excitationVertexIndex: 1 + (strikeRing - 1) * angularSegments
  });
  return {
    voice,
    model,
    targetFrequency,
    description: `Mylar head, ${radius.toFixed(3)} m radius and ${tension.toFixed(0)} N/m tension`
  };
}
