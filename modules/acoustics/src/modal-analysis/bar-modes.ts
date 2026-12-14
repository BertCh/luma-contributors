// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createBarMaterialDamping, type DampingModel} from './damping';
import {
  type BeamModalOptions,
  computeBeamFrequencies,
  createBeamModalModel
} from './finite-element/beam-modal-model';
import type {MaterialProperties} from './materials';
import type {ModalModel} from './modal-model';
import {
  createAxisVertices,
  createSampledModalModel,
  createUnitQuadrature,
  validateModeCount,
  validatePositiveParameter
} from './modal-sampling';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface,
  computeThinBodyRadiationDampingRatios,
  computeThinBodyRadiationWeights,
  type StripCrossSection,
  type SurfaceRadiationModel
} from './radiation';

/** End conditions of a uniform Euler–Bernoulli beam, ordered from x = 0 to x = length. */
export type BarBoundaryCondition =
  | 'free-free'
  | 'clamped-free'
  | 'clamped-clamped'
  | 'pinned-pinned';

/** Centred thickness reduction along the bar's x axis, in metres. */
export interface BarUndercut {
  /** Axial chord length, in metres. */
  length: number;
  /** Thickness removed at the centre, in metres. */
  depth: number;
  /** Defaults to parabolic. Circular uses the minor arc through the shoulders and centre.
   * Polynomial uses a quartic with a flatter centre than the parabola. */
  profile?: 'parabolic' | 'circular' | 'polynomial';
}

/** Rectangular Euler–Bernoulli bar vibrating in the thickness direction (+z). */
export interface BarModalOptions {
  /** Length along +x, in metres. */
  length: number;
  /** Width along y, in metres. */
  width: number;
  /** Thickness along z, in metres. */
  thickness: number;
  /** Material density in kg/m³ and Young's modulus in Pa. */
  material: MaterialProperties;
  /** Support condition, defaulting to free-free. */
  boundary?: BarBoundaryCondition;
  /** Maximum number of bending modes, excluding rigid modes. Defaults to 8. */
  modeCount?: number;
  /** Inclusive upper frequency limit in Hz. */
  maximumFrequency?: number;
  /** Structural damping law. Wood defaults to frequency-dependent loss. */
  damping?: DampingModel;
  /** Adds air damping from the selected radiation model, default true. */
  includeRadiationDamping?: boolean;
  /** Defaults to monopole-surface. The dipole option assumes a slender thin strip. */
  radiationModel?: SurfaceRadiationModel;
  /** Across-width phase for dipole radiation and damping. Defaults to axial-line. */
  stripCrossSection?: StripCrossSection;
  /** Optional central underside cut. */
  undercut?: BarUndercut;
  /** Packed xyz vertices in metres. The x coordinate is evaluated; defaults to 64 axial samples. */
  vertexPositions?: Float32Array;
  /** Optional name for the resulting model. */
  label?: string;
}

/** Computes the first count positive dimensionless βL roots, excluding rigid-body modes. */
export function computeBeamCharacteristicRoots(
  boundary: BarBoundaryCondition,
  count: number
): Float64Array {
  const roots = new Float64Array(validateModeCount(count));
  for (let modeIndex = 0; modeIndex < count; modeIndex++) {
    if (boundary === 'pinned-pinned') {
      roots[modeIndex] = (modeIndex + 1) * Math.PI;
      continue;
    }

    const cantilever = boundary === 'clamped-free';
    const sign = cantilever ? -1 : 1;
    let root = (modeIndex + (cantilever ? 0.5 : 1.5)) * Math.PI;
    // Solve cos(βL) = ±sech(βL) so the characteristic equation cannot overflow.
    for (let iteration = 0; iteration < 12; iteration++) {
      const negativeExponential = Math.exp(-root);
      const hyperbolicSecant = (2 * negativeExponential) / (1 + negativeExponential ** 2);
      const residual = Math.cos(root) - sign * hyperbolicSecant;
      const derivative = -Math.sin(root) + sign * hyperbolicSecant * Math.tanh(root);
      const correction = residual / derivative;
      root -= correction;
      if (Math.abs(correction) <= Number.EPSILON * root) {
        break;
      }
    }
    roots[modeIndex] = root;
  }
  return roots;
}

/** Computes ascending elastic bending frequencies of the bar, in Hz. */
export function computeBarFrequencies(options: BarModalOptions): Float64Array {
  if (options.undercut) {
    const {beam, breakpoints} = createUndercutBeam(options, options.undercut);
    return computeBeamFrequencies(beam, breakpoints);
  }
  return computeBarSpectrum(options).frequencies;
}

/** Samples mass-normalized bar displacement (kg⁻¹ᐟ²) and computes its radiation weights. */
export function createBarModalModel(options: BarModalOptions): ModalModel {
  if (options.undercut) {
    const {beam, breakpoints} = createUndercutBeam(options, options.undercut);
    return createBeamModalModel(beam, breakpoints);
  }
  const {length, width, thickness, material, boundary = 'free-free', label} = options;
  const {frequencies, roots} = computeBarSpectrum(options);
  const modeCount = frequencies.length;
  const {nodes, weights} = createUnitQuadrature(20 * modeCount);
  const samplePositions = new Float64Array(3 * nodes.length);
  const sampleAreas = new Float64Array(nodes.length);
  const linearDensity = material.density * width * thickness;
  for (let sampleIndex = 0; sampleIndex < nodes.length; sampleIndex++) {
    samplePositions[3 * sampleIndex] = nodes[sampleIndex] * length;
    sampleAreas[sampleIndex] = weights[sampleIndex] * length * width;
  }
  const {sampleShapes, evaluateMode} = sampleMassNormalizedBeamShapes(
    boundary,
    roots,
    linearDensity * length,
    {nodes, weights}
  );
  const surface = {frequencies, modeShapes: sampleShapes, modeCount, samplePositions, sampleAreas};
  const moments =
    options.radiationModel === 'thin-body-dipole'
      ? undefined
      : computeModalMultipoleMoments(surface);
  const radiationWeights = moments
    ? computeRadiationWeightsFromSurface(surface, {}, moments)
    : computeThinBodyRadiationWeights({
        ...surface,
        stripWidth: width,
        stripCrossSection: options.stripCrossSection
      });
  const model = createSampledModalModel({
    frequencies,
    vertexPositions: options.vertexPositions ?? createAxisVertices(length),
    evaluateMode: (modeIndex, position) => evaluateMode(modeIndex, position / length),
    radiationWeights,
    ...(moments ? {} : {radiationWeightUnits: 'pascal-per-modal-velocity' as const}),
    damping: options.damping ?? createBarMaterialDamping(material),
    material,
    label
  });
  if (options.includeRadiationDamping ?? true) {
    const radiationRatios = moments
      ? computeRadiationDampingRatios({...moments, frequencies})
      : computeThinBodyRadiationDampingRatios(frequencies, radiationWeights);
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      model.dampingRatios[modeIndex] = Math.min(
        0.999,
        model.dampingRatios[modeIndex] + radiationRatios[modeIndex]
      );
    }
  }
  return model;
}

/**
 * Solves for the bar length in metres at the fundamental frequency in Hz. For an undercut,
 * supply the reference bar length. The cut's length scales with the result, keeping its
 * fraction of the bar constant, and its depth stays fixed in metres.
 */
export function solveBarLengthForFrequency(
  options: Omit<BarModalOptions, 'length'> & {length?: number; frequency: number}
): number {
  const {boundary = 'free-free', thickness, material, frequency} = options;
  validatePositiveParameter(frequency, 'frequency');
  validatePositiveParameter(thickness, 'thickness');
  if (options.undercut) {
    const length = options.length ?? NaN;
    validatePositiveParameter(length, 'reference bar length');
    const [reference] = computeBarFrequencies({
      ...options,
      length,
      modeCount: 1,
      maximumFrequency: Infinity
    });
    // With the section fixed as a function of x/L, the Hermite eigenfrequencies scale as L⁻².
    return length * Math.sqrt(reference / frequency);
  }
  const [root] = computeBeamCharacteristicRoots(boundary, 1);
  return (
    root * Math.sqrt((thickness * computeBarMaterialScale(material)) / (2 * Math.PI * frequency))
  );
}

/** Solves for the bar thickness in metres at the first elastic bending frequency in Hz. */
export function solveBarThicknessForFrequency(
  options: Omit<BarModalOptions, 'thickness'> & {frequency: number}
): number {
  const {boundary = 'free-free', length, material, frequency} = options;
  validatePositiveParameter(frequency, 'frequency');
  validatePositiveParameter(length, 'length');
  const [root] = computeBeamCharacteristicRoots(boundary, 1);
  return (2 * Math.PI * frequency * (length / root) ** 2) / computeBarMaterialScale(material);
}

/** Tunes the fundamental in Hz by changing the cut depth in metres, holding both lengths fixed.
 * With no cut supplied, uses a parabolic cut spanning 60% of the bar. Throws if unreachable. */
export function solveBarUndercutDepthForFrequency(
  options: BarModalOptions & {frequency: number}
): number {
  validatePositiveParameter(options.frequency, 'frequency');
  const cut = getTuningUndercut(options);
  const solution = findUndercutDepth(
    options,
    cut,
    1,
    options.frequency,
    frequencies => frequencies[0]
  );
  if (solution === undefined) {
    throw new RangeError(
      `Fundamental ${options.frequency} Hz is unreachable at this undercut length.`
    );
  }
  return solution;
}

/** Tunes f₂/f₁ by changing depth only. The supplied cut length in metres stays fixed.
 * Defaults to a centred parabolic cut spanning 60% of the bar. Throws if unreachable. */
export function solveBarUndercutForPartialRatio(options: BarModalOptions & {targetRatio: number}): {
  depth: number;
  undercutLength: number;
} {
  validatePartialRatio(options.targetRatio);
  const cut = getTuningUndercut(options);
  const depth = findUndercutDepth(
    options,
    cut,
    2,
    options.targetRatio,
    frequencies => frequencies[1] / frequencies[0]
  );
  if (depth === undefined) {
    throw new RangeError(
      `Partial ratio ${options.targetRatio} is unreachable at this undercut length.`
    );
  }
  return {depth, undercutLength: cut.length};
}

/**
 * Fits both dimensionless ratios [f₂/f₁, f₃/f₁] by varying cut length and depth in metres.
 * Tracks the lower-depth solution for f₂/f₁ and returns the closest f₃/f₁ along that contour
 * if both targets cannot be matched. Throws if the first ratio could not be bracketed.
 */
export function solveBarUndercutForPartialRatios(
  options: BarModalOptions & {targetRatios: readonly [number, number]}
): {depth: number; undercutLength: number; achievedRatios: [number, number]} {
  const [secondTarget, thirdTarget] = options.targetRatios;
  validatePartialRatio(secondTarget);
  validatePartialRatio(thirdTarget);
  if (thirdTarget <= secondTarget) {
    throw new RangeError('The third partial ratio must exceed the second.');
  }
  const cut = getTuningUndercut(options);

  function evaluate(fraction: number) {
    const undercutLength = options.length * fraction;
    const candidate = {...cut, length: undercutLength};
    const depth = findUndercutDepth(
      options,
      candidate,
      3,
      secondTarget,
      frequencies => frequencies[1] / frequencies[0]
    );
    if (depth === undefined) {
      return undefined;
    }
    const [first, second, third] = computeTuningFrequencies(options, {...candidate, depth}, 3);
    const achievedRatios: [number, number] = [second / first, third / first];
    return {depth, undercutLength, achievedRatios};
  }

  const fractions = Array.from({length: 20}, (_, index) => (index + 1) / 20);
  fractions.push(cut.length / options.length);
  fractions.sort((first, second) => first - second);
  let best: ReturnType<typeof evaluate>;
  let bestFraction = 0;
  let bestError = Infinity;
  let previousFraction = 0;
  let previousError = NaN;
  for (const fraction of fractions) {
    const solution = evaluate(fraction);
    if (!solution) {
      previousError = NaN;
      continue;
    }
    const error = Math.log(solution.achievedRatios[1] / thirdTarget);
    if (Math.abs(error) < bestError) {
      best = solution;
      bestError = Math.abs(error);
      bestFraction = fraction;
    }
    if (best && bestError < 1e-5) {
      return finalize(best);
    }
    if (error * previousError < 0) {
      let left = previousFraction;
      let right = fraction;
      for (let iteration = 0; iteration < 18; iteration++) {
        const middle = (left + right) / 2;
        const candidate = evaluate(middle);
        if (!candidate) {
          break;
        }
        const middleError = Math.log(candidate.achievedRatios[1] / thirdTarget);
        if (Math.abs(middleError) < bestError) {
          best = candidate;
          bestError = Math.abs(middleError);
          bestFraction = middle;
        }
        if (best && bestError < 1e-5) {
          return finalize(best);
        }
        if (middleError * previousError > 0) {
          left = middle;
        } else {
          right = middle;
        }
      }
    }
    previousFraction = fraction;
    previousError = error;
  }

  if (!best) {
    throw new RangeError(
      `Partial ratio ${secondTarget} is unreachable with the selected undercut profile.`
    );
  }
  // Refine the best sampled neighborhood when the target was outside a sign bracket.
  for (let step = 0.025; step >= 0.0001; step /= 2) {
    for (const direction of [-1, 1]) {
      const fraction = bestFraction + direction * step;
      if (fraction <= 0 || fraction > 1) {
        continue;
      }
      const candidate = evaluate(fraction);
      const error = candidate
        ? Math.abs(Math.log(candidate.achievedRatios[1] / thirdTarget))
        : Infinity;
      if (candidate && error < bestError) {
        best = candidate;
        bestError = error;
        bestFraction = fraction;
      }
    }
  }
  return finalize(best);

  function finalize(solution: NonNullable<ReturnType<typeof evaluate>>): typeof solution {
    // Report ratios from the same dense path used to build the bar model.
    const [first, second, third] = computeBarFrequencies({
      ...options,
      maximumFrequency: Infinity,
      modeCount: 3,
      undercut: {...cut, length: solution.undercutLength, depth: solution.depth}
    });
    return {...solution, achievedRatios: [second / first, third / first]};
  }
}

function validatePartialRatio(ratio: number): void {
  if (!(ratio > 1) || !Number.isFinite(ratio)) {
    throw new RangeError('A partial ratio must be finite and greater than one.');
  }
}

function getTuningUndercut(options: BarModalOptions): BarUndercut {
  const cut = options.undercut ?? {length: 0.6 * options.length, depth: 0};
  createUndercutBeam(options, cut);
  return cut;
}

function computeTuningFrequencies(
  options: BarModalOptions,
  cut: BarUndercut,
  modeCount: number
): Float64Array {
  const {beam, breakpoints} = createUndercutBeam(
    {...options, modeCount, maximumFrequency: Infinity},
    cut
  );
  return computeBeamFrequencies(beam, breakpoints, true);
}

function findUndercutDepth(
  options: BarModalOptions,
  cut: BarUndercut,
  modeCount: number,
  target: number,
  measure: (frequencies: Float64Array) => number
): number | undefined {
  const limit = Math.min(
    options.thickness * (1 - Number.EPSILON),
    cut.profile === 'circular' ? cut.length / 2 : Infinity
  );
  const evaluate = (depth: number) =>
    Math.log(measure(computeTuningFrequencies(options, {...cut, depth}, modeCount)) / target);
  let left = 0;
  let leftError = evaluate(left);
  if (Math.abs(leftError) < 1e-7) {
    return 0;
  }
  // Scan before bisecting: the partial ratio need not be monotone for every length and support.
  for (const fraction of [0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.96, 0.985, 1]) {
    let right = limit * fraction;
    const rightError = evaluate(right);
    if (Math.abs(rightError) < 1e-7) {
      return right;
    }
    if (leftError * rightError < 0) {
      for (let iteration = 0; iteration < 25; iteration++) {
        const middle = (left + right) / 2;
        const error = evaluate(middle);
        if (Math.abs(error) < 1e-7) {
          return middle;
        }
        if (leftError * error > 0) {
          left = middle;
          leftError = error;
        } else {
          right = middle;
        }
      }
      return (left + right) / 2;
    }
    left = right;
    leftError = rightError;
  }
  return undefined;
}

function createUndercutBeam(
  options: BarModalOptions,
  cut: BarUndercut
): {
  beam: BeamModalOptions;
  breakpoints: readonly number[];
} {
  const {length, width, thickness} = options;
  validatePositiveParameter(length, 'length');
  validatePositiveParameter(width, 'width');
  validatePositiveParameter(thickness, 'thickness');
  validatePositiveParameter(cut.length, 'undercut length');
  if (cut.length > length || !(cut.depth >= 0 && cut.depth < thickness)) {
    throw new RangeError(
      'Undercut length must not exceed bar length, and depth must be nonnegative and less than bar thickness.'
    );
  }
  const halfChord = cut.length / 2;
  const circular = cut.profile === 'circular';
  if (circular && cut.depth > halfChord) {
    throw new RangeError('Circular undercut depth must not exceed half the cut length.');
  }
  const radius =
    circular && cut.depth > 0 ? (halfChord ** 2 + cut.depth ** 2) / (2 * cut.depth) : 0;
  const exponent = cut.profile === 'polynomial' ? 4 : 2;
  const sectionDimensions = {width, thickness};
  const section = (position: number) => {
    const offset = Math.abs(position - length / 2);
    sectionDimensions.thickness = thickness;
    if (offset < halfChord && cut.depth > 0) {
      const removed = circular
        ? cut.depth -
          offset ** 2 / (radius + Math.sqrt(Math.max(0, (radius - offset) * (radius + offset))))
        : cut.depth * (1 - (offset / halfChord) ** exponent);
      sectionDimensions.thickness -= removed;
    }
    return sectionDimensions;
  };
  return {
    beam: {...options, section},
    breakpoints: [(length - cut.length) / 2, (length + cut.length) / 2]
  };
}

function computeBarSpectrum(options: BarModalOptions): {
  frequencies: Float64Array;
  roots: Float64Array;
} {
  const {
    length,
    width,
    thickness,
    material,
    modeCount = 8,
    maximumFrequency = Infinity,
    boundary = 'free-free'
  } = options;
  validatePositiveParameter(length, 'length');
  validatePositiveParameter(width, 'width');
  validatePositiveParameter(thickness, 'thickness');
  const scale = (thickness * computeBarMaterialScale(material)) / (2 * Math.PI * length ** 2);
  const roots = computeBeamCharacteristicRoots(boundary, modeCount);
  const frequencies = new Float64Array(modeCount);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const frequency = scale * roots[modeIndex] ** 2;
    if (frequency > maximumFrequency) {
      return {frequencies: frequencies.slice(0, modeIndex), roots: roots.slice(0, modeIndex)};
    }
    frequencies[modeIndex] = frequency;
  }
  return {frequencies, roots};
}

function computeBarMaterialScale(material: MaterialProperties): number {
  return Math.sqrt(material.youngsModulus / (12 * material.density));
}

/**
 * Samples Euler–Bernoulli shapes in kg⁻¹ᐟ² and returns an evaluator on fractional beam length.
 * The roots and quadrature are dimensionless, and mass is in kg.
 * @internal
 */
export function sampleMassNormalizedBeamShapes(
  boundary: BarBoundaryCondition,
  roots: Float64Array,
  mass: number,
  {nodes, weights}: ReturnType<typeof createUnitQuadrature>
): {sampleShapes: Float64Array; evaluateMode: (modeIndex: number, fraction: number) => number} {
  const modeCount = roots.length;
  const evaluators = Array.from(roots, root => createBeamShape(boundary, root));
  const normalizations = new Float64Array(modeCount);
  const sampleShapes = new Float64Array(nodes.length * modeCount);
  for (let sampleIndex = 0; sampleIndex < nodes.length; sampleIndex++) {
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      const shape = evaluators[modeIndex](nodes[sampleIndex]);
      sampleShapes[sampleIndex * modeCount + modeIndex] = shape;
      normalizations[modeIndex] += weights[sampleIndex] * shape ** 2;
    }
  }
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const normalization = 1 / Math.sqrt(mass * normalizations[modeIndex]);
    normalizations[modeIndex] = normalization;
    for (let sampleIndex = 0; sampleIndex < nodes.length; sampleIndex++) {
      sampleShapes[sampleIndex * modeCount + modeIndex] *= normalization;
    }
  }
  return {
    sampleShapes,
    evaluateMode: (modeIndex, fraction) =>
      normalizations[modeIndex] * evaluators[modeIndex](fraction)
  };
}

function createBeamShape(
  boundary: BarBoundaryCondition,
  root: number
): (fraction: number) => number {
  if (boundary === 'pinned-pinned') {
    return fraction => Math.sin(root * fraction);
  }

  const edgeSine = Math.sin(root);
  const edgeCosine = Math.cos(root);
  const edgeExponential = Math.exp(-root);
  const sigmaSign = boundary === 'clamped-free' ? -1 : 1;
  const trigSign = boundary === 'free-free' ? 1 : -1;
  // Evaluate (1 − σ)e^root/2 without subtracting σ from 1 or forming e^root.
  const growingCoefficient =
    (sigmaSign * (edgeCosine - edgeSine) - edgeExponential) /
    (1 - edgeExponential ** 2 - 2 * sigmaSign * edgeSine * edgeExponential);
  const decayingCoefficient = 1 - growingCoefficient * edgeExponential;
  const sigma = 1 - 2 * growingCoefficient * edgeExponential;
  return fraction => {
    const argument = root * fraction;
    const hyperbolic =
      decayingCoefficient * Math.exp(-argument) +
      growingCoefficient * Math.exp(root * (fraction - 1));
    return hyperbolic + trigSign * (Math.cos(argument) - sigma * Math.sin(argument));
  };
}
