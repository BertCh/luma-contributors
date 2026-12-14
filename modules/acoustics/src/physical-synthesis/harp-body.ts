// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHarpGeometry} from '../modal-analysis/instrument-geometry/harp-geometry';
import {solveGeneralizedSymmetricEigenproblem} from '../modal-analysis/linear-algebra/dense-matrix';
import {VIOLIN_MAPLE, VIOLIN_SPRUCE} from '../modal-analysis/materials';
import {computeTetrahedralMeshSamples} from '../modal-analysis/mesh/tetrahedral-mesh-sampling';
import type {ModalModel} from '../modal-analysis/modal-model';
import {createUnitQuadrature, validatePositiveParameter} from '../modal-analysis/modal-sampling';
import {
  computeSphericalMonopoleRadiation,
  computeThinBodyRadiationDampingRatios
} from '../modal-analysis/radiation';
import {createAcousticModalModel} from '../modal-analysis/structural-acoustic/acoustic-modal-model';
import type {AcousticModalModel} from '../modal-analysis/structural-acoustic/structural-acoustic-types';
import {
  computeHarpSoundboardWidth,
  evaluateHarpSoundboardBasis,
  type HarpSoundboardParameters,
  solveHarpSoundboard
} from './harp-soundboard';

const DEFAULT_MAXIMUM_FREQUENCY = 1700;
// Scratch experiment switch: 'spruce' uses the wood loss factor (ζ = η/2); 'q-25' and 'q-40' use
// the assembled-instrument modal Q reported for harp soundboards (Le Carrou et al.).
const HARP_BODY_STRUCTURAL_DAMPING = 'q-25';
// Scratch experiment switch for the string bar cross-section (width × thickness, m).
const HARP_STRING_BAR = 'standard';
const STRING_BAR_BY_MODEL: Record<string, [number, number]> = {
  standard: [0.025, 0.008],
  'bar-40x15': [0.04, 0.015],
  'bar-50x20': [0.05, 0.02]
};
const STRUCTURAL_DAMPING_BY_MODEL: Record<string, number> = {'q-25': 0.02, 'q-40': 0.0125};
const HARP_BODY_DENSITY = 'ribs';
const DENSITY_BY_MODEL = {
  'board-only': {ribs: false, back: false},
  ribs: {ribs: true, back: false},
  'ribs-back': {ribs: true, back: true}
};
const SOUNDBOX_BASS_DEPTH = 0.121;
const SOUNDBOX_TREBLE_DEPTH = 0.034;
const SOUNDBOX_BACK_THICKNESS = 0.006;
const TWO_PI = 2 * Math.PI;

/** Controls for the concert-harp body. Dimensions are in metres, frequencies in Hz. */
export interface HarpBodyOptions {
  /** Soundboard length, default 1.4 m. The bass end is at x = 0. */
  lengthX?: number;
  /** Mean soundboard width, default 0.3 m. End widths are 5/3 and 1/3 of this value. */
  lengthY?: number;
  /** Upper cutoff in Hz for returned coupled modes, default 1700 Hz. */
  maximumFrequency?: number;
  /** Optional cap on the number of modes below the frequency cutoff. */
  modeCount?: number;
  /** Include plate and opening radiation losses, default true. */
  includeRadiationDamping?: boolean;
  /** Dimensionless structural loss ratio, default spruce loss factor divided by two. */
  structuralDampingRatio?: number;
  /** Dimensionless cavity damping ratio added to the opening losses, default zero. */
  additionalCavityDampingRatio?: number;
  /** Number of x columns in the output grid, default 57. */
  columns?: number;
  /** Number of vertices across each column, default 17. */
  rows?: number;
  /** @internal Overrides the experimental harp body density switch. */
  density?: keyof typeof DENSITY_BY_MODEL;
}

/** Builds a tapered spruce soundboard, maple string bar and five-hole soundbox as real modes.
 * Shapes are in kg⁻¹ᐟ², sampled in column-major order from bass to treble.
 * The returned spherical RMS pressure weights use the first radiating mode as reference at 1 m. */
export function createHarpBodyModel(options: HarpBodyOptions = {}): ModalModel {
  return solveHarpBody(options).model;
}

/** Default board dimensions in metres. Planform and thickness follow Waltham,
 * Acoustics 08, Vibrational Characteristics of Harp Soundboards, §2.
 * https://dael.euracoustics.org/confs/acoustics2008/data/articles/000392.pdf
 */
export function getHarpSoundboardParameters(
  length: number,
  meanWidth: number
): HarpSoundboardParameters {
  return {
    length,
    bassWidth: (5 * meanWidth) / 3,
    trebleWidth: meanWidth / 3,
    bassThickness: 0.012,
    trebleThickness: 0.002,
    material: VIOLIN_SPRUCE,
    stringBar: {
      width: STRING_BAR_BY_MODEL[HARP_STRING_BAR][0],
      thickness: STRING_BAR_BY_MODEL[HARP_STRING_BAR][1],
      material: VIOLIN_MAPLE
    },
    longitudinalOrder: 28,
    transverseOrder: 7
  };
}

/**
 * Reduces the undamped gyroscopic system with π = ṙ + Γᵀq. The fluid equation gives
 * π̇ = −Ω_f²r, so ṙ = π − Γᵀq and π̈ = −Ω_f²(π − Γᵀq). Substituting ṙ into the
 * structural equation gives the real pencil M = diag(I, Ω_f⁻²) and
 * K = [[Ω_s² + ΓΓᵀ, −Γ], [−Γᵀ, I]], with string forces applied in the soundboard rows.
 * A zero fluid pole has constant π; for oscillatory response set it to zero and
 * keep its compression stiffness in ΓΓᵀ. The Schur complement in the structural block
 * is Ω_s² plus any zero-pole stiffness. Eigenvectors have unit M-norm. Angular
 * frequencies and the row-major coupling matrix Γ are in s⁻¹.
 */
export function solveHarpMomentumModes(
  structuralRates: Float64Array,
  cavityRates: Float64Array,
  coupling: Float64Array
) {
  const structuralModeCount = structuralRates.length;
  const cavityModeCount = cavityRates.length;
  const oscillatoryModes = Array.from(cavityRates.keys()).filter(mode => cavityRates[mode] > 0);
  const size = structuralModeCount + oscillatoryModes.length;
  const stiffness = new Float64Array(size * size);
  const mass = new Float64Array(size * size);
  for (let first = 0; first < structuralModeCount; first++) {
    mass[first * size + first] = 1;
    for (let second = 0; second <= first; second++) {
      let value = first === second ? structuralRates[first] ** 2 : 0;
      for (let fluid = 0; fluid < cavityModeCount; fluid++) {
        value +=
          coupling[first * cavityModeCount + fluid] * coupling[second * cavityModeCount + fluid];
      }
      stiffness[first * size + second] = stiffness[second * size + first] = value;
    }
  }
  for (const [offset, fluid] of oscillatoryModes.entries()) {
    const row = structuralModeCount + offset;
    mass[row * size + row] = 1 / cavityRates[fluid] ** 2;
    stiffness[row * size + row] = 1;
    for (let structural = 0; structural < structuralModeCount; structural++) {
      stiffness[row * size + structural] = stiffness[structural * size + row] =
        -coupling[structural * cavityModeCount + fluid];
    }
  }
  return {...solveGeneralizedSymmetricEigenproblem(stiffness, mass, size), oscillatoryModes};
}

function createSoundbox(
  parameters: HarpSoundboardParameters,
  maximumFrequency: number,
  additionalDampingRatio: number,
  holes: {holeWidth: number; holeLength: number}
): AcousticModalModel {
  // In the geometry builder, the longitudinal coordinate runs from treble to bass.
  // Keep its 0.121 m → 0.034 m depth taper and 6 mm shell, with five back holes.
  // It approximates the semi-conical cavity with a trapezoid of rectangular sections.
  const [fluid] = createHarpGeometry({
    kind: 'harp-soundbox',
    length: parameters.length,
    bassWidth: parameters.bassWidth,
    trebleWidth: parameters.trebleWidth,
    bassDepth: SOUNDBOX_BASS_DEPTH,
    trebleDepth: SOUNDBOX_TREBLE_DEPTH,
    bassThickness: parameters.bassThickness,
    trebleThickness: parameters.trebleThickness,
    backThickness: SOUNDBOX_BACK_THICKNESS,
    holeCount: 5,
    ...holes
  }).fluids;
  // The default mesh needs roughly 100 poles to bracket 3.4 kHz. Increase
  // the request if a different planform leaves the upper cutoff unbracketed.
  let modeCount = Math.min(fluid.mesh.nodeCount, Math.max(12, Math.ceil(maximumFrequency / 35)));
  for (;;) {
    const cavity = createAcousticModalModel({
      ...fluid,
      modeCount,
      elementOrder: 'linear',
      additionalDampingRatio,
      eigenOptions: {tolerance: 1e-7, blockSize: Math.min(24, modeCount)}
    });
    if (
      cavity.frequencies[modeCount - 1] >= maximumFrequency ||
      modeCount === fluid.mesh.nodeCount
    ) {
      return cavity;
    }
    modeCount = Math.min(2 * modeCount, fluid.mesh.nodeCount);
  }
}

function sampleSoundboard(
  parameters: HarpSoundboardParameters,
  longitudinal: Float64Array,
  transverse: Float64Array,
  center: number
) {
  const sampleCount = longitudinal.length * transverse.length;
  const samplePositions = new Float64Array(3 * sampleCount);
  const basisSize = parameters.longitudinalOrder * parameters.transverseOrder;
  const sampleBasis = new Float64Array(sampleCount * basisSize);
  for (const [column, along] of longitudinal.entries()) {
    const width = computeHarpSoundboardWidth(parameters, along);
    for (const [row, across] of transverse.entries()) {
      const sample = column * transverse.length + row;
      samplePositions[3 * sample] = along * parameters.length;
      samplePositions[3 * sample + 1] = center + (across - 0.5) * width;
      evaluateHarpSoundboardBasis(
        parameters,
        along,
        across,
        sampleBasis.subarray(sample * basisSize, (sample + 1) * basisSize)
      );
    }
  }
  return {samplePositions, sampleBasis, sampleCount};
}

function computeSoundboardAreas(
  parameters: HarpSoundboardParameters,
  longitudinal: ReturnType<typeof createUnitQuadrature>,
  transverse: ReturnType<typeof createUnitQuadrature>
): Float64Array {
  return Float64Array.from(
    {length: longitudinal.nodes.length * transverse.nodes.length},
    (_, sample) => {
      const column = Math.floor(sample / transverse.nodes.length);
      const row = sample % transverse.nodes.length;
      return (
        longitudinal.weights[column] *
        transverse.weights[row] *
        parameters.length *
        computeHarpSoundboardWidth(parameters, longitudinal.nodes[column])
      );
    }
  );
}

function projectSoundboardSamples(
  sampleBasis: Float64Array,
  coefficients: Float64Array,
  modeCount: number
): Float64Array {
  if (modeCount === 0) return new Float64Array(0);
  const basisSize = coefficients.length / modeCount;
  const sampleCount = sampleBasis.length / basisSize;
  const shapes = new Float64Array(sampleCount * modeCount);
  for (let sample = 0; sample < sampleCount; sample++) {
    for (let basis = 0; basis < basisSize; basis++) {
      const value = sampleBasis[sample * basisSize + basis];
      for (let mode = 0; mode < modeCount; mode++) {
        shapes[sample * modeCount + mode] += value * coefficients[basis * modeCount + mode];
      }
    }
  }
  return shapes;
}

function computeSoundboxCoupling(
  cavity: AcousticModalModel,
  platePositions: Float64Array,
  areas: Float64Array,
  plateShapes: Float64Array,
  plateModeCount: number,
  cavityModeCount: number,
  length: number,
  center: number,
  normalSign = -1
): Float64Array {
  const cavityPositions = platePositions.slice();
  for (let sample = 0; sample < areas.length; sample++) {
    cavityPositions[3 * sample] = platePositions[3 * sample + 1] - center;
    cavityPositions[3 * sample + 1] = length - platePositions[3 * sample];
  }
  const {nodeIndices, weights} = computeTetrahedralMeshSamples(cavity.mesh, cavityPositions);
  const {elementNodeCount, nodeCount} = cavity.mesh;
  const coupling = new Float64Array(plateModeCount * cavityModeCount);
  for (let sample = 0; sample < areas.length; sample++) {
    // Both plates use +z displacement. Their normals into the fluid point
    // toward −z on the board and +z on the back. Projected area gives the normal flux.
    const scale = normalSign * cavity.fluid.density * areas[sample];
    for (let fluid = 0; fluid < cavityModeCount; fluid++) {
      let potential = 0;
      for (let local = 0; local < elementNodeCount; local++) {
        const index = sample * elementNodeCount + local;
        potential +=
          weights[index] * cavity.potentialShapes[fluid * nodeCount + nodeIndices[index]];
      }
      for (let plate = 0; plate < plateModeCount; plate++) {
        coupling[plate * cavityModeCount + fluid] +=
          scale * plateShapes[sample * plateModeCount + plate] * potential;
      }
    }
  }
  return coupling;
}

function sampleSoundboxBack(
  positions: Float64Array,
  areas: Float64Array,
  length: number,
  center: number,
  openings: AcousticModalModel['openings'],
  {holeWidth, holeLength}: {holeWidth: number; holeLength: number},
  faceOffset: number
) {
  const backPositions = positions.slice();
  const backAreas = areas.slice();
  for (let sample = 0; sample < areas.length; sample++) {
    const along = length - positions[3 * sample];
    const across = positions[3 * sample + 1] - center;
    const depth =
      SOUNDBOX_TREBLE_DEPTH + (along / length) * (SOUNDBOX_BASS_DEPTH - SOUNDBOX_TREBLE_DEPTH);
    backPositions[3 * sample + 2] = -depth - faceOffset;
    // The apertures remain acoustic openings in the otherwise continuous plate.
    if (
      Math.abs(across) < holeWidth / 2 &&
      openings.some(opening => Math.abs(along - opening.centroid[1]) < holeLength / 2)
    ) {
      backAreas[sample] = 0;
    }
  }
  return {positions: backPositions, areas: backAreas};
}

function computeHarpModeDamping(
  modes: ReturnType<typeof solveHarpMomentumModes>,
  modeCount: number,
  structuralRates: Float64Array,
  cavityRates: Float64Array,
  coupling: Float64Array,
  structuralDampingRatio: number,
  cavityDampingRatios: Float64Array
) {
  const structuralEnergyFractions = new Float64Array(modeCount);
  const dampingRatios = new Float64Array(modeCount);
  const momentumRows = new Int32Array(cavityRates.length).fill(-1);
  for (const [offset, fluid] of modes.oscillatoryModes.entries()) {
    momentumRows[fluid] = structuralRates.length + offset;
  }
  for (let mode = 0; mode < modeCount; mode++) {
    const rateSquared = modes.eigenvalues[mode];
    let structuralEnergy = 0;
    for (let structural = 0; structural < structuralRates.length; structural++) {
      const displacement = modes.eigenvectors[structural * modes.size + mode];
      structuralEnergy += (rateSquared + structuralRates[structural] ** 2) * displacement ** 2;
    }
    let fluidEnergy = 0;
    let fluidLoss = 0;
    for (let fluid = 0; fluid < cavityRates.length; fluid++) {
      const momentumRow = momentumRows[fluid];
      const momentum = momentumRow < 0 ? 0 : modes.eigenvectors[momentumRow * modes.size + mode];
      let potentialRate = momentum;
      for (let structural = 0; structural < structuralRates.length; structural++) {
        potentialRate -=
          coupling[structural * cavityRates.length + fluid] *
          modes.eigenvectors[structural * modes.size + mode];
      }
      // Time-average the original physical energies of q and r. Both common ¼
      // factors cancel. The zero pole stores only compression (ṙ²) energy.
      const energy =
        potentialRate ** 2 +
        (momentumRow < 0 ? 0 : rateSquared * (momentum / cavityRates[fluid]) ** 2);
      fluidEnergy += energy;
      fluidLoss += cavityDampingRatios[fluid] * energy;
    }
    const total = structuralEnergy + fluidEnergy;
    structuralEnergyFractions[mode] = structuralEnergy / total;
    dampingRatios[mode] = (structuralDampingRatio * structuralEnergy + fluidLoss) / total;
  }
  return {structuralEnergyFractions, dampingRatios};
}

function countModesBelow(frequencies: Float64Array, maximum: number): number {
  const firstExcluded = frequencies.findIndex(frequency => frequency > maximum);
  return firstExcluded < 0 ? frequencies.length : firstExcluded;
}

function solvePlateModes(parameters: HarpSoundboardParameters, cutoff: number) {
  const plate = solveHarpSoundboard(parameters);
  const modeCount = countModesBelow(plate.angularFrequencies, cutoff * TWO_PI);
  const rates = plate.angularFrequencies.slice(0, modeCount);
  const coefficients = new Float64Array(plate.size * modeCount);
  for (let basis = 0; basis < plate.size; basis++) {
    coefficients.set(
      plate.eigenvectors.subarray(basis * plate.size, basis * plate.size + modeCount),
      basis * modeCount
    );
  }
  return {size: plate.size, rates, coefficients};
}

function computeCoupledPlateCoefficients(
  plate: ReturnType<typeof solvePlateModes>,
  modes: ReturnType<typeof solveHarpMomentumModes>,
  modeCount: number,
  structuralOffset = 0
): Float64Array {
  const plateModeCount = plate.rates.length;
  const coefficients = new Float64Array(plate.size * modeCount);
  for (let basis = 0; basis < plate.size; basis++) {
    for (let plateMode = 0; plateMode < plateModeCount; plateMode++) {
      const coefficient = plate.coefficients[basis * plateModeCount + plateMode];
      for (let mode = 0; mode < modeCount; mode++) {
        coefficients[basis * modeCount + mode] +=
          coefficient * modes.eigenvectors[(structuralOffset + plateMode) * modes.size + mode];
      }
    }
  }
  return coefficients;
}

function validateGridCount(value: number, name: string) {
  if (!Number.isSafeInteger(value) || value < 2) {
    throw new RangeError(`Harp body ${name} must be an integer of at least 2`);
  }
}

/** Internal data from the production solve, used to verify reduction and acoustic power. */
export function solveHarpBody(options: HarpBodyOptions) {
  const {
    lengthX = 1.4,
    lengthY = 0.3,
    maximumFrequency = DEFAULT_MAXIMUM_FREQUENCY,
    modeCount: requestedModeCount = Infinity,
    columns = 57,
    rows = 17,
    includeRadiationDamping = true,
    structuralDampingRatio = STRUCTURAL_DAMPING_BY_MODEL[HARP_BODY_STRUCTURAL_DAMPING] ??
      VIOLIN_SPRUCE.lossFactor / 2,
    additionalCavityDampingRatio = 0,
    density = HARP_BODY_DENSITY
  } = options;
  validatePositiveParameter(lengthX, 'Harp body lengthX');
  validatePositiveParameter(lengthY, 'Harp body lengthY');
  validatePositiveParameter(maximumFrequency, 'Harp body maximumFrequency');
  if (
    options.modeCount !== undefined &&
    (!Number.isSafeInteger(requestedModeCount) || requestedModeCount < 0)
  ) {
    throw new RangeError('Harp body modeCount must be a nonnegative integer');
  }
  validateGridCount(columns, 'columns');
  validateGridCount(rows, 'rows');
  for (const [name, ratio] of Object.entries({
    structuralDampingRatio,
    additionalCavityDampingRatio
  })) {
    if (!(ratio >= 0 && ratio < 1)) {
      throw new RangeError(`Harp body ${name} must be in [0, 1)`);
    }
  }
  const densityModel = DENSITY_BY_MODEL[density];
  const parameters = getHarpSoundboardParameters(lengthX, lengthY);
  if (densityModel.ribs) {
    parameters.ribs = {
      positions: [0.2, 0.35, 0.5, 0.65, 0.8],
      width: 0.012,
      height: 0.01,
      material: VIOLIN_SPRUCE
    };
  }
  const cutoff = 2 * maximumFrequency;
  const board = solvePlateModes(parameters, cutoff);
  const boardRates = board.rates;
  const boardModeCount = boardRates.length;
  const back = densityModel.back
    ? solvePlateModes(
        {
          ...parameters,
          bassThickness: SOUNDBOX_BACK_THICKNESS,
          trebleThickness: SOUNDBOX_BACK_THICKNESS,
          material: VIOLIN_MAPLE,
          stringBar: undefined,
          ribs: undefined
        },
        cutoff
      )
    : undefined;
  const holes = {
    holeWidth: Math.min(0.05, 0.6 * Math.min(parameters.bassWidth, parameters.trebleWidth)),
    holeLength: Math.min(0.045, parameters.length / 12)
  };
  const cavity = createSoundbox(parameters, cutoff, additionalCavityDampingRatio, holes);
  const cavityModeCount = countModesBelow(cavity.frequencies, cutoff);
  const cavityRates = cavity.frequencies
    .slice(0, cavityModeCount)
    .map(frequency => TWO_PI * frequency);

  const longitudinalRule = createUnitQuadrature(2 * parameters.longitudinalOrder);
  const transverseRule = createUnitQuadrature(2 * parameters.transverseOrder + 4);
  const center = lengthY / 2;
  const quadrature = sampleSoundboard(
    parameters,
    longitudinalRule.nodes,
    transverseRule.nodes,
    center
  );
  const areas = computeSoundboardAreas(parameters, longitudinalRule, transverseRule);
  const boardShapes = projectSoundboardSamples(
    quadrature.sampleBasis,
    board.coefficients,
    boardModeCount
  );
  let coupling = computeSoundboxCoupling(
    cavity,
    quadrature.samplePositions,
    areas,
    boardShapes,
    boardModeCount,
    cavityModeCount,
    lengthX,
    center
  );
  let structuralRates = boardRates;
  if (back) {
    // Both plates share the projected planform and trial basis.
    const backFace = sampleSoundboxBack(
      quadrature.samplePositions,
      areas,
      lengthX,
      center,
      cavity.openings,
      holes,
      0
    );
    const backModeCount = back.rates.length;
    const backShapes = projectSoundboardSamples(
      quadrature.sampleBasis,
      back.coefficients,
      backModeCount
    );
    const backCoupling = computeSoundboxCoupling(
      cavity,
      backFace.positions,
      backFace.areas,
      backShapes,
      backModeCount,
      cavityModeCount,
      lengthX,
      center,
      1
    );
    structuralRates = new Float64Array(boardModeCount + backModeCount);
    structuralRates.set(boardRates);
    structuralRates.set(back.rates, boardModeCount);
    const stackedCoupling = new Float64Array(coupling.length + backCoupling.length);
    stackedCoupling.set(coupling);
    stackedCoupling.set(backCoupling, coupling.length);
    coupling = stackedCoupling;
  }
  const modes = solveHarpMomentumModes(structuralRates, cavityRates, coupling);
  const spectrum = modes.eigenvalues.map(value => Math.sqrt(value) / TWO_PI);
  const modeCount = Math.min(requestedModeCount, countModesBelow(spectrum, maximumFrequency));
  const frequencies = spectrum.slice(0, modeCount);

  const coefficients = computeCoupledPlateCoefficients(board, modes, modeCount);
  const grid = sampleSoundboard(
    parameters,
    Float64Array.from({length: columns}, (_, column) => column / (columns - 1)),
    Float64Array.from({length: rows}, (_, row) => row / (rows - 1)),
    center
  );
  const shapes = projectSoundboardSamples(grid.sampleBasis, coefficients, modeCount);
  // A smooth phased surface integral needs fewer points than the piecewise-linear
  // FEM trace used for coupling. Resolve both the trial functions and the acoustic phase.
  const maximumWavenumber = (TWO_PI * (frequencies.at(-1) ?? 0)) / cavity.fluid.soundSpeed;
  const radiationLongitudinal = createUnitQuadrature(
    Math.max(parameters.longitudinalOrder + 8, Math.ceil((maximumWavenumber * lengthX) / 2) + 8)
  );
  const radiationTransverse = createUnitQuadrature(
    Math.max(
      parameters.transverseOrder + 5,
      Math.ceil((maximumWavenumber * parameters.bassWidth) / 2) + 5
    )
  );
  const radiationSamples = sampleSoundboard(
    parameters,
    radiationLongitudinal.nodes,
    radiationTransverse.nodes,
    center
  );
  const radiationAreas = computeSoundboardAreas(
    parameters,
    radiationLongitudinal,
    radiationTransverse
  );
  const quadratureShapes = projectSoundboardSamples(
    radiationSamples.sampleBasis,
    coefficients,
    modeCount
  );
  const boardSampleCount = radiationSamples.sampleCount;
  const plateSampleCount = boardSampleCount + (back ? boardSampleCount : 0);
  const sourcePositions = new Float64Array(3 * (plateSampleCount + cavity.openings.length));
  sourcePositions.set(radiationSamples.samplePositions);
  const volumeVelocities = new Float64Array((sourcePositions.length / 3) * modeCount);
  for (let sample = 0; sample < boardSampleCount; sample++) {
    // The outer face is one board thickness above the wetted plane. With
    // displacement along +z, the projected area gives the same normal flux.
    const along = sourcePositions[3 * sample] / lengthX;
    sourcePositions[3 * sample + 2] =
      parameters.bassThickness + along * (parameters.trebleThickness - parameters.bassThickness);
    for (let mode = 0; mode < modeCount; mode++) {
      volumeVelocities[sample * modeCount + mode] =
        radiationAreas[sample] * quadratureShapes[sample * modeCount + mode];
    }
  }
  if (back) {
    const backFace = sampleSoundboxBack(
      radiationSamples.samplePositions,
      radiationAreas,
      lengthX,
      center,
      cavity.openings,
      holes,
      SOUNDBOX_BACK_THICKNESS
    );
    const backCoefficients = computeCoupledPlateCoefficients(
      back,
      modes,
      modeCount,
      boardModeCount
    );
    const backShapes = projectSoundboardSamples(
      radiationSamples.sampleBasis,
      backCoefficients,
      modeCount
    );
    sourcePositions.set(backFace.positions, 3 * boardSampleCount);
    for (let sample = 0; sample < boardSampleCount; sample++) {
      for (let mode = 0; mode < modeCount; mode++) {
        // The back's exterior normal points toward −z.
        volumeVelocities[(boardSampleCount + sample) * modeCount + mode] =
          -backFace.areas[sample] * backShapes[sample * modeCount + mode];
      }
    }
  }
  for (const [hole, opening] of cavity.openings.entries()) {
    const sample = plateSampleCount + hole;
    const [crosswise, along, depth] = opening.centroid;
    sourcePositions.set([lengthX - along, center + crosswise, depth], 3 * sample);
    for (const [offset, fluid] of modes.oscillatoryModes.entries()) {
      // U = −∫ψr/Δ and r = −Ω_f⁻²π̇. A positive exterior plate velocity
      // draws fluid in through the back apertures in the quasistatic limit.
      const scale =
        opening.openingPotentialIntegrals[fluid] /
        (opening.endCorrection * cavityRates[fluid] ** 2);
      const momentumRow = structuralRates.length + offset;
      for (let mode = 0; mode < modeCount; mode++) {
        volumeVelocities[sample * modeCount + mode] +=
          scale * modes.eigenvectors[momentumRow * modes.size + mode];
      }
    }
  }
  const radiationOptions = {
    airDensity: cavity.fluid.density,
    speedOfSound: cavity.fluid.soundSpeed
  };
  const {pressure, primaryPressure} = computeSphericalMonopoleRadiation(
    {
      frequencies,
      samplePositions: sourcePositions,
      volumeVelocities,
      primarySampleCount: includeRadiationDamping ? plateSampleCount : 0
    },
    radiationOptions
  );
  const fluidDamping = includeRadiationDamping
    ? cavity.dampingRatios
    : new Float64Array(cavityModeCount).fill(additionalCavityDampingRatio);
  const {dampingRatios, structuralEnergyFractions} = computeHarpModeDamping(
    modes,
    modeCount,
    structuralRates,
    cavityRates,
    coupling,
    structuralDampingRatio,
    fluidDamping
  );
  if (includeRadiationDamping) {
    const radiationDamping = computeThinBodyRadiationDampingRatios(
      frequencies,
      primaryPressure,
      radiationOptions
    );
    for (let mode = 0; mode < modeCount; mode++) {
      dampingRatios[mode] += radiationDamping[mode];
    }
  }
  const reference = pressure.findIndex(weight => weight > 0);
  const model: ModalModel = {
    frequencies,
    dampingRatios,
    modeCount,
    vertexPositions: Float32Array.from(grid.samplePositions),
    vertexCount: grid.sampleCount,
    modeShapes: Float32Array.from(shapes),
    radiationWeights:
      reference < 0 ? pressure : pressure.map(weight => weight / pressure[reference]),
    radiationWeightUnits: 'relative-pascal-per-modal-velocity',
    relativeRadiationOutputGain:
      reference < 0
        ? 1
        : (pressure[reference] * 4 * Math.PI) /
          (cavity.fluid.density * TWO_PI * frequencies[reference]),
    material: VIOLIN_SPRUCE,
    label: 'Concert harp soundboard and soundbox'
  };
  return {
    model,
    modes,
    boardRates,
    cavityRates,
    coupling,
    cavity,
    structuralEnergyFractions,
    volumeVelocities,
    boardSampleCount,
    pressure
  };
}
