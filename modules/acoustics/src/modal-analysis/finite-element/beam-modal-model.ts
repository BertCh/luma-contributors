// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type BarBoundaryCondition, computeBeamCharacteristicRoots} from '../bar-modes';
import {createBarMaterialDamping, type DampingModel} from '../damping';
import {solveGeneralizedSymmetricEigenproblem} from '../linear-algebra/dense-matrix';
import {solveSparseGeneralizedEigenproblem} from '../linear-algebra/lanczos';
import {
  applyDirichletConstraints,
  convertSparseToDense,
  reduceSparseMatrix,
  SparseMatrixBuilder
} from '../linear-algebra/sparse-matrix';
import type {MaterialProperties} from '../materials';
import type {ModalModel} from '../modal-model';
import {
  createAxisVertices,
  createSampledModalModel,
  createUnitQuadrature,
  validateModeCount,
  validatePositiveParameter
} from '../modal-sampling';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface,
  computeThinBodyRadiationDampingRatios,
  computeThinBodyRadiationWeights,
  type StripCrossSection,
  type SurfaceRadiationModel
} from '../radiation';
import {
  type BeamSection,
  type BeamTheory,
  computeBeamBendingFraction,
  computeBeamElementMatrices,
  evaluateBeamShapeFunctions
} from './beam-elements';

/** Variable-section beam along +x, vibrating along +z. */
export interface BeamModalOptions {
  /** Length in metres. */
  length: number;
  /** Density in kg/m³ and Young's modulus in Pa. */
  material: MaterialProperties;
  /** Rectangular cross-section at x in metres, with x between 0 and length. */
  section: (position: number) => BeamSection;
  /** Beam kinematics. Defaults to Euler–Bernoulli. */
  beamTheory?: BeamTheory;
  /** End support conditions, default free-free. */
  boundary?: BarBoundaryCondition;
  /** Uniform Hermite element count, default 120. */
  elementCount?: number;
  /** Maximum elastic mode count, default 8. */
  modeCount?: number;
  /** Inclusive frequency ceiling in Hz. */
  maximumFrequency?: number;
  /** Material damping law. Wood defaults to frequency-dependent loss. */
  damping?: DampingModel;
  /** Adds air damping from the selected radiation model, default true. */
  includeRadiationDamping?: boolean;
  /** Defaults to monopole-surface. The dipole option assumes slender thin sections. */
  radiationModel?: SurfaceRadiationModel;
  /** Across-width phase for dipole radiation and damping. Defaults to axial-line. */
  stripCrossSection?: StripCrossSection;
  /** Packed xyz positions in metres. Defaults to 64 uniformly spaced axial points. */
  vertexPositions?: Float32Array;
  label?: string;
}

const DEFAULT_ELEMENT_COUNT = 120;
const RADIATION_QUADRATURE = createUnitQuadrature(4);

/** Samples mass-normalized beam displacements (kg⁻¹ᐟ²) along +z and returns elastic modes in Hz. */
export function createBeamModalModel(
  options: BeamModalOptions,
  breakpoints: readonly number[] = []
): ModalModel {
  const {length, material, label, section, elementCount = DEFAULT_ELEMENT_COUNT} = options;
  const shearModulus = resolveShearModulus(options);
  const {frequencies, shapes} = solveBeamModes(options, breakpoints, shearModulus !== undefined);
  const modeCount = frequencies.length;
  const elementLength = length / elementCount;
  const degreeCount = 2 * (elementCount + 1);
  const shapeCoefficients = new Float64Array(4);
  const bendingFractions =
    shearModulus === undefined
      ? undefined
      : Float64Array.from({length: elementCount}, (_, element) =>
          computeBeamBendingFraction(
            elementLength,
            section((element + 0.5) * elementLength).thickness,
            material.youngsModulus,
            shearModulus
          )
        );
  const evaluateMode = (mode: number, position: number): number => {
    const scaledPosition = Math.max(0, Math.min(elementCount, position / elementLength));
    const element = Math.min(elementCount - 1, Math.floor(scaledPosition));
    // Rotational degrees were scaled by the element length during assembly.
    evaluateBeamShapeFunctions(
      scaledPosition - element,
      1,
      shapeCoefficients,
      bendingFractions?.[element]
    );
    const offset = mode * degreeCount + 2 * element;
    let displacement = 0;
    for (let index = 0; index < 4; index++) {
      displacement += shapes[offset + index] * shapeCoefficients[index];
    }
    return displacement;
  };

  const sampleCount = modeCount === 0 ? 0 : elementCount * RADIATION_QUADRATURE.nodes.length;
  const samplePositions = new Float64Array(3 * sampleCount);
  const sampleAreas = new Float64Array(sampleCount);
  const modeShapes = new Float64Array(sampleCount * modeCount);
  const stripWidth =
    options.radiationModel === 'thin-body-dipole' ? new Float64Array(sampleCount) : undefined;
  for (let sample = 0; sample < sampleCount; sample++) {
    const quadratureIndex = sample % RADIATION_QUADRATURE.nodes.length;
    const element = Math.floor(sample / RADIATION_QUADRATURE.nodes.length);
    const position = (element + RADIATION_QUADRATURE.nodes[quadratureIndex]) * elementLength;
    samplePositions[3 * sample] = position;
    const width = section(position).width;
    sampleAreas[sample] = elementLength * RADIATION_QUADRATURE.weights[quadratureIndex] * width;
    if (stripWidth) stripWidth[sample] = width;
    for (let mode = 0; mode < modeCount; mode++) {
      modeShapes[sample * modeCount + mode] = evaluateMode(mode, position);
    }
  }
  const surface = {frequencies, modeCount, samplePositions, sampleAreas, modeShapes};
  const moments = stripWidth ? undefined : computeModalMultipoleMoments(surface);
  const radiationWeights = stripWidth
    ? computeThinBodyRadiationWeights({
        ...surface,
        stripWidth,
        stripCrossSection: options.stripCrossSection
      })
    : computeRadiationWeightsFromSurface(surface, {}, moments);
  const model = createSampledModalModel({
    frequencies,
    vertexPositions: options.vertexPositions ?? createAxisVertices(length),
    evaluateMode,
    radiationWeights,
    ...(stripWidth ? {radiationWeightUnits: 'pascal-per-modal-velocity' as const} : {}),
    damping: options.damping ?? createBarMaterialDamping(material),
    material,
    label
  });
  if (options.includeRadiationDamping ?? true) {
    const radiationRatios = moments
      ? computeRadiationDampingRatios({...moments, frequencies})
      : computeThinBodyRadiationDampingRatios(frequencies, radiationWeights);
    for (let mode = 0; mode < modeCount; mode++) {
      model.dampingRatios[mode] = Math.min(
        0.999,
        model.dampingRatios[mode] + radiationRatios[mode]
      );
    }
  }
  return model;
}

/** Computes elastic frequencies in Hz. Tuning can use the same mesh with a targeted sparse solve. */
export function computeBeamFrequencies(
  options: BeamModalOptions,
  breakpoints: readonly number[] = [],
  useSparse = false
): Float64Array {
  return solveBeamModes(options, breakpoints, useSparse).frequencies;
}

function solveBeamModes(
  options: BeamModalOptions,
  breakpoints: readonly number[],
  useSparse: boolean
): {frequencies: Float64Array; shapes: Float64Array} {
  const {
    length,
    material,
    section,
    boundary = 'free-free',
    elementCount = DEFAULT_ELEMENT_COUNT,
    modeCount = 8,
    maximumFrequency = Infinity
  } = options;
  validatePositiveParameter(length, 'length');
  validatePositiveParameter(material.youngsModulus, 'youngsModulus');
  validatePositiveParameter(material.density, 'density');
  validateModeCount(modeCount);
  if (!Number.isSafeInteger(elementCount) || elementCount < 1) {
    throw new RangeError('elementCount must be a positive integer.');
  }
  if (modeCount === 0 || maximumFrequency <= 0) {
    return {frequencies: new Float64Array(0), shapes: new Float64Array(0)};
  }

  const degreeCount = 2 * (elementCount + 1);
  const elementLength = length / elementCount;
  const shearModulus = resolveShearModulus(options);
  const stiffnessBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const massBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const indices = new Int32Array(4);
  const elementStiffness = new Float64Array(16);
  const elementMass = new Float64Array(16);
  let maximumThickness = 0;
  for (let element = 0; element < elementCount; element++) {
    const elementMatrices = computeBeamElementMatrices(
      element * elementLength,
      elementLength,
      material,
      section,
      breakpoints,
      elementStiffness,
      elementMass,
      shearModulus
    );
    maximumThickness = Math.max(maximumThickness, elementMatrices.maximumThickness);
    for (let row = 0; row < 4; row++) {
      indices[row] = 2 * element + row;
      for (let column = 0; column < 4; column++) {
        const scale = elementLength ** ((row % 2) + (column % 2));
        elementStiffness[row * 4 + column] /= scale;
        elementMass[row * 4 + column] /= scale;
      }
    }
    stiffnessBuilder.addBlock(indices, elementStiffness);
    massBuilder.addBlock(indices, elementMass);
  }

  const constraints = new Uint8Array(degreeCount);
  if (boundary !== 'free-free') {
    constraints[0] = 1;
    if (boundary !== 'pinned-pinned') {
      constraints[1] = 1;
    }
    if (boundary !== 'clamped-free') {
      constraints[degreeCount - 2] = 1;
    }
    if (boundary === 'clamped-clamped') {
      constraints[degreeCount - 1] = 1;
    }
  }
  const {matrix: stiffness, keptDegrees} = applyDirichletConstraints(
    stiffnessBuilder.build(),
    constraints
  );
  const mass = reduceSparseMatrix(massBuilder.build(), keptDegrees);
  const reducedSize = keptDegrees.length;
  const rigidCount = boundary === 'free-free' ? 2 : 0;
  const requested = Math.min(modeCount + rigidCount, reducedSize);
  if (requested <= rigidCount) {
    return {frequencies: new Float64Array(0), shapes: new Float64Array(0)};
  }
  let sparse = useSparse || elementCount > 300;
  let eigenvalues: Float64Array<ArrayBufferLike> = new Float64Array(0);
  let eigenvectors: Float64Array<ArrayBufferLike> = new Float64Array(0);
  if (sparse) {
    const [root] = computeBeamCharacteristicRoots(boundary, 1);
    const eigenvalueScale =
      ((root / length) ** 4 * material.youngsModulus * maximumThickness ** 2) /
      (12 * material.density);
    // The scale of the lowest elastic modes avoids a mesh-dependent shift growing as h⁻⁴.
    // Stiffness application at fine resolution loses precision at the same h⁻⁴ rate.
    const tolerance = Math.max(1e-8, 4096 * Number.EPSILON * (elementCount / root) ** 4);
    const decomposition = solveSparseGeneralizedEigenproblem(stiffness, mass, {
      modeCount: requested,
      shift: -eigenvalueScale,
      tolerance
    });
    if (decomposition.converged) {
      ({eigenvalues, eigenvectors} = decomposition);
    } else if (useSparse && elementCount <= 300) {
      // During cut searches the fundamental can become far softer than the shift's reference beam.
      sparse = false;
    } else {
      throw new Error(
        `Beam eigensolver did not converge (residuals ${decomposition.residualNorms}).`
      );
    }
  }
  if (!sparse) {
    ({eigenvalues, eigenvectors} = solveGeneralizedSymmetricEigenproblem(
      convertSparseToDense(stiffness),
      convertSparseToDense(mass),
      reducedSize
    ));
  }
  const frequencies = new Float64Array(requested - rigidCount);
  const shapes = new Float64Array(frequencies.length * degreeCount);
  let count = 0;
  for (let mode = rigidCount; mode < requested; mode++) {
    const frequency = Math.sqrt(Math.max(0, eigenvalues[mode])) / (2 * Math.PI);
    if (frequency > maximumFrequency) {
      break;
    }
    frequencies[count] = frequency;
    for (let degree = 0; degree < reducedSize; degree++) {
      shapes[count * degreeCount + keptDegrees[degree]] =
        eigenvectors[sparse ? mode * reducedSize + degree : degree * reducedSize + mode];
    }
    count++;
  }
  return {
    frequencies: frequencies.subarray(0, count),
    shapes: shapes.subarray(0, count * degreeCount)
  };
}

function resolveShearModulus(options: BeamModalOptions): number | undefined {
  if (options.beamTheory !== 'timoshenko') return undefined;
  const {material} = options;
  const shearModulus =
    material.shearModulus ?? material.youngsModulus / (2 * (1 + material.poissonRatio));
  validatePositiveParameter(shearModulus, 'beam shear modulus');
  return shearModulus;
}
