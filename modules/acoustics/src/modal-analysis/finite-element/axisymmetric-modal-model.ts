// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeDampingRatios, type DampingModel} from '../damping';
import type {MaterialProperties} from '../materials';
import type {ModalModel} from '../modal-model';
import {validateModeCount, validatePositiveParameter} from '../modal-sampling';
import {assembleAxisymmetricOperators} from './axisymmetric-elasticity';
import {
  type AxisymmetricOrderStatistics,
  countAxisymmetricNodalCircles,
  solveAxisymmetricOrder
} from './axisymmetric-order';
import {type AxisymmetricSectionMesh, validatePositiveInteger} from './axisymmetric-section-mesh';
import {
  type AxisymmetricSurfaceMode,
  computeAxisymmetricRadiation,
  sampleAxisymmetricVertices
} from './axisymmetric-surface';

/** Fourier mode labels, in the same ascending-Hz order as the modal arrays. */
export interface AxisymmetricModeInfo {
  circumferentialOrder: number;
  /** Sign changes of the normal displacement on the crown-to-lip mid-surface. */
  nodalCircleCount: number;
  /** Azimuth measured from +x toward +y about the z axis. */
  orientation: 'cosine' | 'sine';
  /** Frequency in Hz, including any requested sine-partner detuning. */
  frequency: number;
}

/** Free or circumferentially clamped isotropic solid with a meridian section in metres. */
export interface AxisymmetricModalOptions {
  section: AxisymmetricSectionMesh;
  /** Isotropic elastic modulus in Pa, density in kg/m³ and dimensionless Poisson ratio and loss. */
  material: MaterialProperties;
  /** Maximum total mode count, including both orientations and excluding rigid motions. */
  modeCount: number;
  /** Highest dimensionless azimuthal Fourier order, inclusive. Defaults to 8. */
  maximumCircumferentialOrder?: number;
  /** Meridian nodes fixed in all components around their entire ring. */
  fixedNodes?: Uint32Array;
  /** Defaults to the material loss factor plus simple-source radiation damping. */
  damping?: DampingModel;
  /** Number of samples around each default boundary ring. Defaults to 48. */
  angularDivisions?: number;
  /** Packed xyz points in metres within the section, with directions from the nearest surface. */
  vertexPositions?: Float32Array;
  /** Retains both orientations for positive orders, subject to modeCount. Defaults to true. */
  includeDegenerateModes?: boolean;
  /** In Hz, added to sine partners as a non-physical way to model bell beating. Defaults to zero. */
  degenerateSplitHertz?: number;
  label?: string;
}

/** Elapsed times in milliseconds, and unshifted eigenproblem diagnostics per Fourier order. */
export interface AxisymmetricModalStatistics {
  orderStatistics: AxisymmetricOrderStatistics[];
  samplingMilliseconds: number;
  totalMilliseconds: number;
}

/** Mass-normalized 3D displacements (kg⁻¹ᐟ²), Fourier labels and solve timing. */
export interface AxisymmetricModalModel extends ModalModel {
  modes: AxisymmetricModeInfo[];
  statistics: AxisymmetricModalStatistics;
  modeShapeVectors: Float32Array;
  displacementDirections: Float32Array;
}

/**
 * Solves the 3D linear-elastic vibration of a solid of revolution in Hz and samples the modes
 * at revolved boundary nodes or supplied xyz points in metres. Displacements have unit 3D modal mass.
 * Pressure gains at 1 m use direction-averaged simple-source radiation: compact moments
 * for orders 0 and 1, and finite-wavelength ring integration for higher orders.
 */
export function createAxisymmetricModalModel(
  options: AxisymmetricModalOptions
): AxisymmetricModalModel {
  const start = Date.now();
  const {
    section,
    material,
    modeCount,
    maximumCircumferentialOrder = 8,
    fixedNodes = new Uint32Array(0),
    angularDivisions = 48,
    vertexPositions,
    includeDegenerateModes = true,
    degenerateSplitHertz = 0,
    label
  } = options;
  validateModeCount(modeCount);
  validatePositiveInteger(angularDivisions, 'angularDivisions');
  if (!Number.isSafeInteger(maximumCircumferentialOrder) || maximumCircumferentialOrder < 0) {
    throw new RangeError('maximumCircumferentialOrder must be a non-negative integer.');
  }
  if (!Number.isFinite(degenerateSplitHertz) || degenerateSplitHertz < 0) {
    throw new RangeError('degenerateSplitHertz must be finite and non-negative.');
  }
  const {lengthScale} = validateAxisymmetricInputs(section, material);
  for (const node of fixedNodes) {
    if (2 * node >= section.nodePositions.length) {
      throw new RangeError('fixedNodes must contain valid section node indices.');
    }
  }
  const orders = [];
  const orderStatistics: AxisymmetricOrderStatistics[] = [];
  for (let order = 0; modeCount > 0 && order <= maximumCircumferentialOrder; order++) {
    const system = createAxisymmetricOrderSystem(section, material, order, fixedNodes);
    orderStatistics.push(system.statistics);
    const limit = Math.min(
      modeCount,
      system.statistics.degreeCount - system.statistics.rigidModeCount
    );
    const requested = Math.min(4, limit);
    const meridianModes = solveAxisymmetricOrder(
      system.operators,
      material,
      lengthScale,
      requested,
      system.statistics
    );
    orders.push({system, limit, meridianModes, order});
  }

  let surfaceModes: AxisymmetricSurfaceMode[];
  for (;;) {
    const candidates: AxisymmetricSurfaceMode[] = [];
    for (const {order, meridianModes} of orders) {
      for (const mode of meridianModes) {
        candidates.push({...mode, circumferentialOrder: order, orientation: 'cosine'});
        if (order > 0 && includeDegenerateModes) {
          candidates.push({
            ...mode,
            frequency: mode.frequency + degenerateSplitHertz,
            circumferentialOrder: order,
            orientation: 'sine'
          });
        }
      }
    }
    candidates.sort((first, second) => first.frequency - second.frequency);
    surfaceModes = candidates.slice(0, modeCount);
    const cutoff =
      surfaceModes.length < modeCount ? Infinity : (surfaceModes.at(-1)?.frequency ?? Infinity);
    let expanded = false;
    for (const entry of orders) {
      const {system, meridianModes, limit} = entry;
      if (meridianModes.length < limit && (meridianModes.at(-1)?.frequency ?? 0) < cutoff) {
        entry.meridianModes = solveAxisymmetricOrder(
          system.operators,
          material,
          lengthScale,
          Math.min(2 * meridianModes.length, limit),
          system.statistics
        );
        expanded = true;
      }
    }
    if (!expanded) {
      break;
    }
  }

  const samplingStart = Date.now();
  const circleCounts = new Map<Float64Array, number>();
  const modes: AxisymmetricModeInfo[] = [];
  for (const {frequency, circumferentialOrder, orientation, displacements} of surfaceModes) {
    let nodalCircleCount = circleCounts.get(displacements);
    if (nodalCircleCount === undefined) {
      nodalCircleCount = countAxisymmetricNodalCircles(section, displacements);
      circleCounts.set(displacements, nodalCircleCount);
    }
    modes.push({circumferentialOrder, nodalCircleCount, orientation, frequency});
  }
  const frequencies = Float64Array.from(modes, mode => mode.frequency);
  const samples = sampleAxisymmetricVertices(
    section,
    surfaceModes,
    angularDivisions,
    vertexPositions
  );
  const {radiationWeights, radiationDamping} = computeAxisymmetricRadiation(
    section,
    surfaceModes,
    frequencies
  );
  const dampingRatios = computeDampingRatios(
    frequencies,
    options.damping ?? {kind: 'loss-factor', lossFactor: material.lossFactor}
  );
  if (!options.damping) {
    for (let modeIndex = 0; modeIndex < modes.length; modeIndex++) {
      dampingRatios[modeIndex] = Math.min(
        0.999,
        dampingRatios[modeIndex] + radiationDamping[modeIndex]
      );
    }
  }
  const finish = Date.now();
  return {
    ...samples,
    frequencies,
    dampingRatios,
    radiationWeights,
    modeCount: modes.length,
    vertexCount: samples.vertexPositions.length / 3,
    material,
    label,
    modes,
    statistics: {
      orderStatistics,
      samplingMilliseconds: finish - samplingStart,
      totalMilliseconds: finish - start
    }
  };
}

/** Assembles one harmonic with degree counts and an assembly time in milliseconds. @internal */
export function createAxisymmetricOrderSystem(
  section: AxisymmetricSectionMesh,
  material: MaterialProperties,
  order: number,
  fixedNodes: Uint32Array = new Uint32Array(0)
): {
  operators: ReturnType<typeof assembleAxisymmetricOperators>;
  statistics: AxisymmetricOrderStatistics;
} {
  const start = Date.now();
  const operators = assembleAxisymmetricOperators(section, material, order, fixedNodes);
  return {
    operators,
    statistics: {
      circumferentialOrder: order,
      degreeCount: operators.stiffness.rowCount,
      rigidModeCount: operators.rigidModeCount,
      solvedModeCount: 0,
      assemblyMilliseconds: Date.now() - start,
      solveMilliseconds: 0,
      maximumResidualNorm: 0,
      maximumMassOrthonormalityError: 0
    }
  };
}

/** Validates the material in SI units and returns the section's radial and overall scales in metres. @internal */
export function validateAxisymmetricInputs(
  section: AxisymmetricSectionMesh,
  material: MaterialProperties
): {lengthScale: number; maximumRadius: number} {
  validatePositiveParameter(material.youngsModulus, 'youngsModulus');
  validatePositiveParameter(material.density, 'density');
  if (!(material.poissonRatio > -1 && material.poissonRatio < 0.5)) {
    throw new RangeError('poissonRatio must be greater than -1 and less than 0.5.');
  }
  if (!Number.isFinite(material.lossFactor) || material.lossFactor < 0) {
    throw new RangeError('lossFactor must be finite and non-negative.');
  }
  const {nodePositions, elements, boundaryEdges, meridianSamples} = section;
  if (
    nodePositions.length % 2 !== 0 ||
    elements.length === 0 ||
    elements.length % 9 !== 0 ||
    boundaryEdges.length === 0 ||
    boundaryEdges.length % 3 !== 0 ||
    meridianSamples.length % 3 !== 0
  ) {
    throw new RangeError('section must contain complete nodes, Q9 elements and boundary edges.');
  }
  let maximumRadius = 0;
  let minimumHeight = Infinity;
  let maximumHeight = -Infinity;
  for (let offset = 0; offset < nodePositions.length; offset += 2) {
    const radius = nodePositions[offset];
    const height = nodePositions[offset + 1];
    if (!Number.isFinite(radius) || radius < 0 || !Number.isFinite(height)) {
      throw new RangeError('section node coordinates must be finite with non-negative radii.');
    }
    maximumRadius = Math.max(maximumRadius, radius);
    minimumHeight = Math.min(minimumHeight, height);
    maximumHeight = Math.max(maximumHeight, height);
  }
  for (const node of elements) {
    if (2 * node >= nodePositions.length) {
      throw new RangeError('section elements must refer to valid nodes.');
    }
  }
  for (const node of boundaryEdges) {
    if (2 * node >= nodePositions.length) {
      throw new RangeError('section edges must refer to valid nodes.');
    }
  }
  validatePositiveParameter(maximumRadius, 'maximum section radius');
  return {lengthScale: Math.max(maximumRadius, maximumHeight - minimumHeight), maximumRadius};
}
