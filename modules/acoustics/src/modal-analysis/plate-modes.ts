// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type AngularMode,
  type CircularMode,
  computeAngularNorm,
  createCircularFrequencyArrays,
  addRadiationDamping,
  createCircularSampledModel,
  selectCircularModes
} from './circular-sampling';
import type {DampingModel} from './damping';
import type {MaterialProperties} from './materials';
import type {ModalModel} from './modal-model';
import {
  createPolarVertices,
  createSampledModalModel,
  createUnitQuadrature,
  validateModeCount,
  validatePositiveParameter
} from './modal-sampling';
import {computeCompactPlateRadiationWeights} from './plate-radiation';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface,
  computeThinBodyRadiationDampingRatios,
  type SurfaceRadiationModel
} from './radiation';
import {
  computeBesselJ,
  computeBesselJDerivative,
  computeModifiedBesselI,
  computeModifiedBesselIDerivative,
  findRootsByScanning
} from './special-functions';

/** Uniform rectangular Kirchhoff plate, simply supported on every edge and vibrating along +z. */
export interface RectangularPlateModalOptions {
  /** Side length along +x, in metres. */
  lengthX: number;
  /** Side length along +y, in metres. */
  lengthY: number;
  /** Plate thickness in metres. */
  thickness: number;
  /** Material density in kg/m³, Young's modulus in Pa, and dimensionless Poisson ratio. */
  material: MaterialProperties;
  /** Maximum number of modes, defaulting to 24. */
  modeCount?: number;
  /** Inclusive upper frequency limit in Hz. */
  maximumFrequency?: number;
  /** Damping law, defaulting to the material loss factor. */
  damping?: DampingModel;
  /** Adds air damping from the selected radiation model, default true. */
  includeRadiationDamping?: boolean;
  /** Defaults to monopole-surface. Thin-body dipole pressure uses compact unbaffled fluid loading. */
  radiationModel?: SurfaceRadiationModel;
  /** Packed xyz samples in metres. Defaults to a grid on [0, lengthX] × [0, lengthY]. */
  vertexPositions?: Float32Array;
  /** Optional name for the resulting model. */
  label?: string;
}

/** Rim condition of a circular Kirchhoff plate, in the usual bending moment and shear conventions. */
export type CircularPlateBoundaryCondition = 'clamped' | 'simply-supported' | 'free';

/** Uniform circular Kirchhoff plate, centred in the xy-plane and vibrating along +z. */
export interface CircularPlateModalOptions {
  /** Radius in metres. */
  radius: number;
  /** Plate thickness in metres. */
  thickness: number;
  /** Material density in kg/m³, Young's modulus in Pa, and dimensionless Poisson ratio. */
  material: MaterialProperties;
  /** Rim condition, defaulting to free. Rigid modes are excluded. */
  boundary?: CircularPlateBoundaryCondition;
  /** Maximum number of modes, defaulting to 24, within the supported root and order range. */
  modeCount?: number;
  /** Inclusive upper frequency limit in Hz. */
  maximumFrequency?: number;
  /** Include cosine and sine modes for positive circular orders, subject to modeCount. Defaults to true. */
  includeDegenerateModes?: boolean;
  /** Damping law, defaulting to the material loss factor. */
  damping?: DampingModel;
  /** Adds air damping from the selected radiation model, default true. */
  includeRadiationDamping?: boolean;
  /** Defaults to monopole-surface. Thin-body dipole pressure uses compact unbaffled fluid loading. */
  radiationModel?: SurfaceRadiationModel;
  /** Packed xyz samples in metres. Defaults to a polar grid; only x and y are evaluated. */
  vertexPositions?: Float32Array;
  /** Optional name for the resulting model. */
  label?: string;
}

interface RectangularMode {
  orderX: number;
  orderY: number;
  frequency: number;
}

/** Computes ascending simply supported rectangular plate frequencies in Hz. */
export function computeRectangularPlateFrequencies(
  options: RectangularPlateModalOptions
): Float64Array {
  return Float64Array.from(computeRectangularModes(options), mode => mode.frequency);
}

/** Samples mass-normalized rectangular plate shapes in kg⁻¹ᐟ², with the selected acoustic radiation model. */
export function createRectangularPlateModalModel(
  options: RectangularPlateModalOptions
): ModalModel {
  const {lengthX, lengthY, thickness, material, label} = options;
  const modes = computeRectangularModes(options);
  const modeCount = modes.length;
  const frequencies = Float64Array.from(modes, mode => mode.frequency);
  const totalMass = material.density * thickness * lengthX * lengthY;
  const normalization = 2 / Math.sqrt(totalMass);
  const evaluateMode = (modeIndex: number, x: number, y: number) =>
    normalization *
    Math.sin((Math.PI * modes[modeIndex].orderX * x) / lengthX) *
    Math.sin((Math.PI * modes[modeIndex].orderY * y) / lengthY);
  const modelInput = {
    frequencies,
    vertexPositions: options.vertexPositions ?? createRectangularVertices(lengthX, lengthY),
    evaluateMode,
    damping: options.damping ?? {kind: 'loss-factor' as const, lossFactor: material.lossFactor},
    material,
    label
  };
  if (options.radiationModel === 'thin-body-dipole') {
    return createThinPlateModel(
      modelInput,
      {minimumX: 0, minimumY: 0, lengthX, lengthY},
      options.includeRadiationDamping ?? true
    );
  }

  const countX = modes.reduce((count, mode) => Math.max(count, 2 * mode.orderX + 4), 16);
  const countY = modes.reduce((count, mode) => Math.max(count, 2 * mode.orderY + 4), 16);
  const quadratureX = createUnitQuadrature(countX);
  const quadratureY = createUnitQuadrature(countY);
  const samplePositions = new Float64Array(3 * countX * countY);
  const sampleAreas = new Float64Array(countX * countY);
  const modeShapes = new Float64Array(sampleAreas.length * modeCount);
  for (let xIndex = 0; xIndex < countX; xIndex++) {
    const x = lengthX * quadratureX.nodes[xIndex];
    for (let yIndex = 0; yIndex < countY; yIndex++) {
      const y = lengthY * quadratureY.nodes[yIndex];
      const sampleIndex = xIndex * countY + yIndex;
      samplePositions[3 * sampleIndex] = x;
      samplePositions[3 * sampleIndex + 1] = y;
      sampleAreas[sampleIndex] =
        lengthX * lengthY * quadratureX.weights[xIndex] * quadratureY.weights[yIndex];
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        modeShapes[sampleIndex * modeCount + modeIndex] = evaluateMode(modeIndex, x, y);
      }
    }
  }

  const surface = {frequencies, modeShapes, modeCount, samplePositions, sampleAreas};
  const moments = computeModalMultipoleMoments(surface);
  const model = createSampledModalModel({
    ...modelInput,
    radiationWeights: computeRadiationWeightsFromSurface(surface, {}, moments)
  });
  if (options.includeRadiationDamping ?? true) {
    addRadiationDamping(
      model.dampingRatios,
      computeRadiationDampingRatios({...moments, frequencies})
    );
  }
  return model;
}

/** Computes circular plate frequencies in Hz, circular orders (nodal diameters), radial orders
 * (interior nodal circles), and dimensionless eigenvalues λ². Searches orders 0–12 and λ ≤ 40. */
export function computeCircularPlateFrequencies(options: CircularPlateModalOptions): {
  frequencies: Float64Array;
  circularOrders: Uint32Array;
  radialOrders: Uint32Array;
  eigenvalues: Float64Array;
} {
  const modes = computeCircularPlateModes(options);
  return {
    ...createCircularFrequencyArrays(modes),
    eigenvalues: Float64Array.from(modes, ({mode}) => mode.root ** 2)
  };
}

/** Samples circular Kirchhoff plate displacement in kg⁻¹ᐟ² with the selected acoustic radiation model. */
export function createCircularPlateModalModel(options: CircularPlateModalOptions): ModalModel {
  const {radius, thickness, material, boundary = 'free', vertexPositions, label} = options;
  const modes = computeCircularPlateModes(options);
  const radialShapes = new Map<CircularMode, (fraction: number) => number>();
  const surfaceDensity = material.density * thickness;
  for (const {mode} of modes) {
    if (radialShapes.has(mode)) {
      continue;
    }
    const {circularOrder, root} = mode;
    const mixing = computePlateMixingCoefficient(
      boundary,
      material.poissonRatio,
      circularOrder,
      root
    );
    const evaluateUnnormalized = (fraction: number) => {
      const argument = root * fraction;
      return (
        computeBesselJ(circularOrder, argument) +
        mixing * computeModifiedBesselI(circularOrder, argument)
      );
    };
    const {nodes, weights} = createUnitQuadrature(Math.max(32, Math.ceil(root) + 8));
    let integral = 0;
    for (let sampleIndex = 0; sampleIndex < nodes.length; sampleIndex++) {
      const fraction = nodes[sampleIndex];
      integral += weights[sampleIndex] * fraction * evaluateUnnormalized(fraction) ** 2;
    }
    const normalization =
      1 / Math.sqrt(surfaceDensity * radius ** 2 * computeAngularNorm(circularOrder) * integral);
    radialShapes.set(mode, fraction => normalization * evaluateUnnormalized(fraction));
  }
  const evaluateRadial = (mode: CircularMode, fraction: number) =>
    radialShapes.get(mode)?.(fraction) ?? 0;
  const damping = options.damping ?? {
    kind: 'loss-factor' as const,
    lossFactor: material.lossFactor
  };
  if (options.radiationModel === 'thin-body-dipole') {
    return createThinPlateModel(
      {
        frequencies: Float64Array.from(modes, ({mode}) => mode.frequency),
        vertexPositions: vertexPositions ?? createPolarVertices(radius),
        evaluateMode(modeIndex, x, y) {
          const {mode, sine} = modes[modeIndex];
          const angle = mode.circularOrder * Math.atan2(y, x);
          return (
            evaluateRadial(mode, Math.hypot(x, y) / radius) *
            (sine ? Math.sin(angle) : Math.cos(angle))
          );
        },
        damping,
        material,
        label
      },
      {minimumX: -radius, minimumY: -radius, lengthX: 2 * radius, lengthY: 2 * radius, radius},
      options.includeRadiationDamping ?? true
    );
  }
  return createCircularSampledModel({
    modes,
    radius,
    evaluateRadial,
    vertexPositions,
    damping,
    includeRadiationDamping: options.includeRadiationDamping ?? true,
    material,
    label
  });
}

function createThinPlateModel(
  input: Omit<
    Parameters<typeof createSampledModalModel>[0],
    'radiationWeights' | 'radiationWeightUnits'
  >,
  geometry: Parameters<typeof computeCompactPlateRadiationWeights>[0],
  includeRadiationDamping: boolean
): ModalModel {
  const {frequencies, evaluateMode} = input;
  const radiationWeights = computeCompactPlateRadiationWeights(geometry, frequencies, evaluateMode);
  const model = createSampledModalModel({
    ...input,
    radiationWeights,
    radiationWeightUnits: 'pascal-per-modal-velocity'
  });
  if (includeRadiationDamping) {
    addRadiationDamping(
      model.dampingRatios,
      computeThinBodyRadiationDampingRatios(frequencies, radiationWeights)
    );
  }
  return model;
}

function computeRectangularModes(options: RectangularPlateModalOptions): RectangularMode[] {
  const {lengthX, lengthY, modeCount = 24, maximumFrequency = Infinity} = options;
  validatePositiveParameter(lengthX, 'lengthX');
  validatePositiveParameter(lengthY, 'lengthY');
  validateModeCount(modeCount);
  if (modeCount === 0 || maximumFrequency <= 0) {
    return [];
  }

  const scale = (Math.PI * computeBendingScale(options)) / 2;
  const inverseLengthX = 1 / lengthX;
  const inverseLengthY = 1 / lengthY;
  const maximumEigenvalue = maximumFrequency / scale;
  const fundamentalEigenvalue = inverseLengthX ** 2 + inverseLengthY ** 2;
  // Exhaust a frequency region before selecting its lowest modes, including elongated plates.
  let cutoff = Math.min(maximumEigenvalue, fundamentalEigenvalue * 2);
  for (;;) {
    const bound = cutoff * (1 + 4 * Number.EPSILON);
    const modes: RectangularMode[] = [];
    // An order greater than modeCount has at least modeCount lower modes on its axis.
    const lastOrderX = Math.min(modeCount, Math.ceil(lengthX * Math.sqrt(bound)));
    for (let orderX = 1; orderX <= lastOrderX; orderX++) {
      const eigenvalueX = (orderX * inverseLengthX) ** 2;
      const lastOrderY = Math.min(
        modeCount,
        Math.ceil(lengthY * Math.sqrt(Math.max(0, bound - eigenvalueX)))
      );
      for (let orderY = 1; orderY <= lastOrderY; orderY++) {
        const eigenvalue = eigenvalueX + (orderY * inverseLengthY) ** 2;
        const frequency = scale * eigenvalue;
        if (eigenvalue > bound || frequency > maximumFrequency) {
          break;
        }
        modes.push({orderX, orderY, frequency});
      }
    }
    if (modes.length >= modeCount || cutoff >= maximumEigenvalue) {
      modes.sort(
        (first, second) =>
          first.frequency - second.frequency ||
          first.orderX - second.orderX ||
          first.orderY - second.orderY
      );
      return modes.slice(0, modeCount);
    }
    cutoff = Math.min(2 * cutoff, maximumEigenvalue);
  }
}

function createRectangularVertices(lengthX: number, lengthY: number): Float32Array {
  const edgeCount = 25;
  const positions = new Float32Array(3 * edgeCount ** 2);
  for (let xIndex = 0; xIndex < edgeCount; xIndex++) {
    for (let yIndex = 0; yIndex < edgeCount; yIndex++) {
      const positionIndex = 3 * (xIndex * edgeCount + yIndex);
      positions[positionIndex] = (lengthX * xIndex) / (edgeCount - 1);
      positions[positionIndex + 1] = (lengthY * yIndex) / (edgeCount - 1);
    }
  }
  return positions;
}

function computeCircularPlateModes(options: CircularPlateModalOptions): AngularMode[] {
  const {
    radius,
    material,
    boundary = 'free',
    modeCount = 24,
    maximumFrequency = Infinity,
    includeDegenerateModes = true
  } = options;
  validatePositiveParameter(radius, 'radius');
  validateModeCount(modeCount);
  if (modeCount === 0 || maximumFrequency <= 0) {
    return [];
  }
  const scale = computeBendingScale(options) / (2 * Math.PI * radius ** 2);
  const candidates: CircularMode[] = [];
  for (let circularOrder = 0; circularOrder <= 12; circularOrder++) {
    const roots = findRootsByScanning(
      root => computePlateDeterminant(boundary, material.poissonRatio, circularOrder, root),
      0.1,
      40,
      0.1,
      modeCount
    );
    // The free m = 0 and m = 1 zero eigenvalues are translation and tilt.
    // Their first elastic modes each have one interior nodal circle.
    const firstRadialOrder = boundary === 'free' && circularOrder <= 1 ? 1 : 0;
    for (let rootIndex = 0; rootIndex < roots.length; rootIndex++) {
      const root = roots[rootIndex];
      candidates.push({
        root,
        frequency: scale * root ** 2,
        circularOrder,
        radialOrder: rootIndex + firstRadialOrder
      });
    }
  }
  return selectCircularModes(candidates, modeCount, maximumFrequency, includeDegenerateModes);
}

function computeBendingScale(options: {thickness: number; material: MaterialProperties}): number {
  const {
    thickness,
    material: {density, youngsModulus, poissonRatio}
  } = options;
  validatePositiveParameter(thickness, 'thickness');
  // sqrt(D / (ρh)), with D = Eh³ / (12(1 − ν²)).
  const scale = thickness * Math.sqrt(youngsModulus / (12 * density * (1 - poissonRatio ** 2)));
  validatePositiveParameter(scale, 'plate bending scale');
  return scale;
}

function computePlateDeterminant(
  boundary: CircularPlateBoundaryCondition,
  poissonRatio: number,
  circularOrder: number,
  root: number
): number {
  const ordinary = computeBesselJ(circularOrder, root);
  const ordinarySlope = root * computeBesselJDerivative(circularOrder, root);
  const modified = computeModifiedBesselI(circularOrder, root);
  const scaledModifiedSlope =
    (root * computeModifiedBesselIDerivative(circularOrder, root)) / modified;
  // Divide the I column by I_m(λ). Slopes are derivatives with respect to r/a at the rim.
  if (boundary === 'clamped') {
    return ordinary * scaledModifiedSlope - ordinarySlope;
  }

  const momentScale = 1 - poissonRatio;
  const angularTerm = momentScale * circularOrder ** 2;
  const eigenvalue = root ** 2;
  const ordinaryMoment = computeRimMoment(
    ordinary,
    ordinarySlope,
    angularTerm - eigenvalue,
    momentScale
  );
  const scaledModifiedMoment = computeRimMoment(
    1,
    scaledModifiedSlope,
    angularTerm + eigenvalue,
    momentScale
  );
  if (boundary === 'simply-supported') {
    return ordinary * scaledModifiedMoment - ordinaryMoment;
  }

  // Kirchhoff effective shear includes the tangential derivative of the twisting
  // moment: V_r / (-D/a³) = (Δw)′ − (1 − ν)m²(w′ − w) at the rim.
  const ordinaryShear = (-eigenvalue - angularTerm) * ordinarySlope + angularTerm * ordinary;
  const scaledModifiedShear = (eigenvalue - angularTerm) * scaledModifiedSlope + angularTerm;
  return ordinaryMoment * scaledModifiedShear - ordinaryShear * scaledModifiedMoment;
}

function computePlateMixingCoefficient(
  boundary: CircularPlateBoundaryCondition,
  poissonRatio: number,
  circularOrder: number,
  root: number
): number {
  const ordinary = computeBesselJ(circularOrder, root);
  const modified = computeModifiedBesselI(circularOrder, root);
  if (boundary !== 'free') {
    return -ordinary / modified;
  }

  const momentScale = 1 - poissonRatio;
  const angularTerm = momentScale * circularOrder ** 2;
  const ordinaryMoment = computeRimMoment(
    ordinary,
    root * computeBesselJDerivative(circularOrder, root),
    angularTerm - root ** 2,
    momentScale
  );
  const modifiedMoment = computeRimMoment(
    modified,
    root * computeModifiedBesselIDerivative(circularOrder, root),
    angularTerm + root ** 2,
    momentScale
  );
  return -ordinaryMoment / modifiedMoment;
}

function computeRimMoment(
  displacement: number,
  slope: number,
  displacementFactor: number,
  momentScale: number
): number {
  // M_r / (-D/a²) = w″ + ν(w′ − m²w). The Bessel equations give
  // w″ = (±λ² + m²)w − w′, with + for I and − for J.
  return displacementFactor * displacement - momentScale * slope;
}
