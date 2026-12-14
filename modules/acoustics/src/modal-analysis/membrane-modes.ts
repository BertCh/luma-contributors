// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type AngularMode,
  type CircularMode,
  computeAngularNorm,
  createCircularFrequencyArrays,
  createCircularSampledModel,
  selectCircularModes
} from './circular-sampling';
import type {DampingModel} from './damping';
import type {ModalModel} from './modal-model';
import {createUnitQuadrature, validateModeCount, validatePositiveParameter} from './modal-sampling';
import {computeBesselJ, computeBesselJZeros, findRootsByScanning} from './special-functions';

/** Ideal circular membrane, fixed at the rim, centred at the origin in the xy-plane. */
export interface MembraneModalOptions {
  /** Radius in metres. */
  radius: number;
  /** Tension per unit edge length in N/m. */
  tension: number;
  /** Structural mass per area in kg/m². */
  arealDensity: number;
  /** Maximum number of modes, counting angular degeneracy. Defaults to 24. */
  modeCount?: number;
  /** Inclusive upper frequency limit in Hz. */
  maximumFrequency?: number;
  /** Include cosine and sine modes for positive circular orders, subject to modeCount. Defaults to true. */
  includeDegenerateModes?: boolean;
  /** Optional air loading. Air density defaults to 1.204 kg/m³ when enabled. */
  airLoading?:
    | {
        airDensity?: number;
        /** Defaults to ρ_air/k ('plane-wave'). 'baffled-mode' uses the incompressible
         * added mass of one baffled face for each mode, neglecting coupling between modes. */
        model?: 'plane-wave' | 'baffled-mode';
      }
    | false;
  /** Defaults to a frequency-independent amplitude decay rate of 1 s⁻¹. */
  damping?: DampingModel;
  /**
   * Adds compact-source radiation damping (monopole and dipole power, see
   * computeRadiationDampingRatios) to the structural damping. Defaults to true.
   */
  includeRadiationDamping?: boolean;
  /** Packed xyz positions in metres. Defaults to a polar grid; only x and y are evaluated. */
  vertexPositions?: Float32Array;
  /** Optional name for the resulting model. */
  label?: string;
}

/** Computes frequencies in Hz and the matching circular order m and one-based radial order n.
 * The optional air-loading approximation lowers frequencies using a baffled radiation mass. */
export function computeMembraneFrequencies(options: MembraneModalOptions): {
  frequencies: Float64Array;
  circularOrders: Uint32Array;
  radialOrders: Uint32Array;
} {
  return createCircularFrequencyArrays(computeMembraneModes(options));
}

/** Samples fixed-rim displacement along +z in kg⁻¹ᐟ², normalized to structural mass.
 * Optional air loading changes the frequencies while retaining the structural mode shapes. */
export function createMembraneModalModel(options: MembraneModalOptions): ModalModel {
  const {radius, arealDensity, vertexPositions, label} = options;
  const modes = computeMembraneModes(options);
  const normalizations = new Map<CircularMode, number>();
  for (const {mode} of modes) {
    if (!normalizations.has(mode)) {
      const {root, circularOrder} = mode;
      const rimDerivative = computeBesselJ(circularOrder + 1, root);
      const modalMass =
        (arealDensity * radius ** 2 * computeAngularNorm(circularOrder) * rimDerivative ** 2) / 2;
      normalizations.set(mode, 1 / Math.sqrt(modalMass));
    }
  }
  return createCircularSampledModel({
    modes,
    radius,
    evaluateRadial: (mode, fraction) =>
      (normalizations.get(mode) ?? 0) * computeBesselJ(mode.circularOrder, mode.root * fraction),
    vertexPositions,
    damping: options.damping ?? {
      kind: 'decay-rate',
      constantDecayRate: 1,
      quadraticDecayCoefficient: 0
    },
    includeRadiationDamping: options.includeRadiationDamping ?? true,
    label
  });
}

/** Returns tension in N/m for a fundamental in Hz, including the requested air loading. */
export function solveMembraneTensionForFrequency(
  options: Omit<MembraneModalOptions, 'tension'> & {frequency: number}
): number {
  const {radius, arealDensity, frequency} = options;
  validatePositiveParameter(radius, 'radius');
  validatePositiveParameter(arealDensity, 'arealDensity');
  validatePositiveParameter(frequency, 'frequency');
  const [root] = computeBesselJZeros(0, 1);
  return (
    arealDensity *
    ((2 * Math.PI * radius * frequency) / root) ** 2 *
    computeAirMassRatio(options, root, 0)
  );
}

function computeMembraneModes(options: MembraneModalOptions): AngularMode[] {
  const {
    radius,
    tension,
    arealDensity,
    modeCount = 24,
    maximumFrequency = Infinity,
    includeDegenerateModes = true
  } = options;
  validatePositiveParameter(radius, 'radius');
  validatePositiveParameter(tension, 'tension');
  validatePositiveParameter(arealDensity, 'arealDensity');
  validateModeCount(modeCount);
  if (modeCount === 0 || maximumFrequency <= 0) {
    return [];
  }

  const frequencyScale = Math.sqrt(tension / arealDensity) / (2 * Math.PI * radius);
  const computeFrequency = (root: number, circularOrder: number) =>
    (root * frequencyScale) / Math.sqrt(computeAirMassRatio(options, root, circularOrder));
  const airLoading = options.airLoading;
  const baffled = airLoading && airLoading.model === 'baffled-mode';
  // The integral of 1/(2π distance) over the disk is at most its value at the
  // centre, radius. This bounds every Rayleigh quotient and gives a frequency
  // floor for roots we have yet to consider, even if loading reorders them.
  const baffledFrequencyScale = baffled
    ? frequencyScale / Math.sqrt(1 + ((airLoading.airDensity ?? 1.204) * radius) / arealDensity)
    : 0;

  // The first zero of J_m exceeds m. Expanding the dimensionless cutoff therefore
  // exhausts all orders below it.
  for (let cutoff = Math.max(4, 2 * Math.sqrt(modeCount)); ; cutoff *= 1.5) {
    const candidates: CircularMode[] = [];
    let candidateCount = 0;
    for (let circularOrder = 0; circularOrder < cutoff; circularOrder++) {
      const roots = findRootsByScanning(
        value => computeBesselJ(circularOrder, value),
        Math.max(circularOrder, 0.1),
        cutoff,
        0.1,
        modeCount
      );
      for (let rootIndex = 0; rootIndex < roots.length; rootIndex++) {
        const root = roots[rootIndex];
        candidates.push({
          root,
          frequency: computeFrequency(root, circularOrder),
          circularOrder,
          radialOrder: rootIndex + 1
        });
        candidateCount += includeDegenerateModes && circularOrder > 0 ? 2 : 1;
      }
    }
    if (baffled) {
      const unseenFrequencyFloor = cutoff * baffledFrequencyScale;
      const selected = selectCircularModes(
        candidates,
        modeCount,
        maximumFrequency,
        includeDegenerateModes
      );
      if (
        unseenFrequencyFloor >= maximumFrequency ||
        (selected.length === modeCount &&
          unseenFrequencyFloor >= selected[modeCount - 1].mode.frequency)
      ) {
        return selected;
      }
    } else if (candidateCount >= modeCount || computeFrequency(cutoff, 0) >= maximumFrequency) {
      return selectCircularModes(candidates, modeCount, maximumFrequency, includeDegenerateModes);
    }
  }
}

function computeAirMassRatio(
  options: Pick<MembraneModalOptions, 'airLoading' | 'radius' | 'arealDensity'>,
  root: number,
  circularOrder: number
): number {
  if (options.airLoading && options.airLoading.model === 'baffled-mode') {
    return (
      1 +
      computeBaffledMembraneAddedMass(
        options.radius,
        options.airLoading.airDensity ?? 1.204,
        circularOrder,
        root
      ) /
        options.arealDensity
    );
  }
  return options.airLoading
    ? 1 +
        ((options.airLoading.airDensity ?? 1.204) * options.radius) / (options.arealDensity * root)
    : 1;
}

const AIR_MASS_QUADRATURE = createUnitQuadrature(8);

/** Returns one baffled face's incompressible added mass per unit area (kg/m²) for a Bessel root. */
export function computeBaffledMembraneAddedMass(
  radius: number,
  airDensity: number,
  circularOrder: number,
  root: number
): number {
  if (airDensity === 0) {
    return 0;
  }
  validatePositiveParameter(airDensity, 'airDensity');
  // The static Rayleigh kernel 1/(2π distance) has a 2D Fourier multiplier 1/κ.
  // For w = J_m(root r/a) cos(mθ), the angular norm cancels in the quotient
  // ∫|W(κ)|² dκ / ∫w(r)² r dr, where W(κ) = ∫w(r) J_m(κr) r dr uses
  // only the radial part. With phase = κa, the Lommel identity gives
  // W = a² root J_{m+1}(root) J_m(phase)/(root² − phase²). Dividing by
  // a² J_{m+1}(root)²/2 and converting dκ gives the integral below times ρa.
  const {nodes, weights} = AIR_MASS_QUADRATURE;
  const rimValue = computeBesselJ(circularOrder + 1, root);
  // Past this cutoff the Bessel envelope is O(phase⁻¹ᐟ²); the omitted
  // dimensionless mass is O(root² / cutoff⁴). Resolve lobes before the tail.
  const intervalCount = Math.ceil((64 + 2 * root) / Math.PI);
  let integral = 0;
  for (let intervalIndex = 0; intervalIndex < intervalCount; intervalIndex++) {
    for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex++) {
      const phase = Math.PI * (intervalIndex + nodes[nodeIndex]);
      const projection =
        Math.abs(phase - root) < 1e-7
          ? rimValue / 2
          : (root * computeBesselJ(circularOrder, phase)) / ((root - phase) * (root + phase));
      integral += weights[nodeIndex] * projection ** 2;
    }
  }
  return 2 * Math.PI * radius * airDensity * integral;
}
