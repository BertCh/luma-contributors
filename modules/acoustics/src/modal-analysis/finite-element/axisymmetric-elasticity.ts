// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeAngularNorm} from '../circular-sampling';
import type {CompressedSparseRowMatrix} from '../linear-algebra/sparse-matrix';
import {SparseMatrixBuilder} from '../linear-algebra/sparse-matrix';
import type {MaterialProperties} from '../materials';
import {createUnitQuadrature} from '../modal-sampling';
import {createAxisymmetricElementSample, evaluateAxisymmetricElement} from './axisymmetric-element';
import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';

// The consistent mass integrand NᵢNⱼ · r · det(J) has degree at most nine per axis.
const QUADRATURE = createUnitQuadrature(5);
const ELEMENT_DEGREE_COUNT = 27;

/** Reduced harmonic operators in N/m and kg, with a map from cylindrical nodal components. @internal */
export interface AxisymmetricOperators {
  stiffness: CompressedSparseRowMatrix;
  mass: CompressedSparseRowMatrix;
  componentDegrees: Int32Array;
  componentSigns: Int8Array;
  rigidModeCount: number;
}

/**
 * Assembles the three-dimensional Q9 harmonic stiffness and consistent mass in SI units.
 * Uses (U cos mθ, V sin mθ, W cos mθ) in (r, θ, z), with V constant for axisymmetric torsion.
 * At r = 0, m = 0 keeps W, m = 1 ties V = −U and drops W, and higher orders drop all three.
 * The shared reduced degree for V = −U makes the cancellation exact before integration.
 * @internal
 */
export function assembleAxisymmetricOperators(
  section: AxisymmetricSectionMesh,
  material: MaterialProperties,
  order: number,
  fixedNodes: Uint32Array
): AxisymmetricOperators {
  const nodeCount = section.nodePositions.length / 2;
  const fixed = new Uint8Array(nodeCount);
  for (const node of fixedNodes) {
    if (node >= nodeCount) {
      throw new RangeError('fixedNodes must contain valid section node indices.');
    }
    fixed[node] = 1;
  }
  const componentDegrees = new Int32Array(3 * nodeCount).fill(-1);
  const componentSigns = new Int8Array(3 * nodeCount).fill(1);
  let degreeCount = 0;
  for (let nodeIndex = 0; nodeIndex < nodeCount; nodeIndex++) {
    if (fixed[nodeIndex]) {
      continue;
    }
    const componentOffset = 3 * nodeIndex;
    if (section.nodePositions[2 * nodeIndex] !== 0) {
      componentDegrees[componentOffset] = degreeCount++;
      componentDegrees[componentOffset + 1] = degreeCount++;
      componentDegrees[componentOffset + 2] = degreeCount++;
    } else if (order === 0) {
      componentDegrees[componentOffset + 2] = degreeCount++;
    } else if (order === 1) {
      componentDegrees[componentOffset] = degreeCount;
      componentDegrees[componentOffset + 1] = degreeCount++;
      componentSigns[componentOffset + 1] = -1;
    }
  }

  const stiffness = new SparseMatrixBuilder(degreeCount, degreeCount);
  const mass = new SparseMatrixBuilder(degreeCount, degreeCount);
  const shearModulus = material.youngsModulus / (2 * (1 + material.poissonRatio));
  const lameParameter =
    (2 * shearModulus * material.poissonRatio) / (1 - 2 * material.poissonRatio);
  const angularNorm = computeAngularNorm(order);
  const sample = createAxisymmetricElementSample();
  const activeDegrees = new Int32Array(ELEMENT_DEGREE_COUNT);
  const localDegrees = new Int32Array(ELEMENT_DEGREE_COUNT);
  const strains = new Float64Array(6 * ELEMENT_DEGREE_COUNT);
  const displacements = new Float64Array(3 * ELEMENT_DEGREE_COUNT);
  const localStiffness = new Float64Array(ELEMENT_DEGREE_COUNT ** 2);
  const localMass = new Float64Array(ELEMENT_DEGREE_COUNT ** 2);
  const {nodes, weights} = QUADRATURE;

  for (let elementOffset = 0; elementOffset < section.elements.length; elementOffset += 9) {
    let activeCount = 0;
    for (let localNode = 0; localNode < 9; localNode++) {
      const componentOffset = 3 * section.elements[elementOffset + localNode];
      for (let component = 0; component < 3; component++) {
        const degree = componentDegrees[componentOffset + component];
        let localDegree = -1;
        if (degree >= 0) {
          if (componentSigns[componentOffset + component] === -1) {
            localDegree = activeCount - 1;
          } else {
            localDegree = activeCount++;
            activeDegrees[localDegree] = degree;
          }
        }
        localDegrees[3 * localNode + component] = localDegree;
      }
    }
    localStiffness.fill(0);
    localMass.fill(0);
    for (let thicknessIndex = 0; thicknessIndex < nodes.length; thicknessIndex++) {
      for (let profileIndex = 0; profileIndex < nodes.length; profileIndex++) {
        const determinant = evaluateAxisymmetricElement(
          section,
          elementOffset,
          nodes[profileIndex],
          nodes[thicknessIndex],
          sample
        );
        if (!(determinant > 0) || !(sample.radius > 0)) {
          throw new RangeError(
            `Section element ${elementOffset / 9} is inverted or crosses the axis.`
          );
        }
        const integrationWeight =
          angularNorm *
          sample.radius *
          determinant *
          weights[thicknessIndex] *
          weights[profileIndex];
        const massWeight = material.density * integrationWeight;
        const shearWeight = shearModulus * integrationWeight;
        const volumeWeight = lameParameter * integrationWeight;
        strains.fill(0);
        displacements.fill(0);
        // Cylindrical engineering strains (rr, θθ, zz, rz, rθ, θz), with sine on the last two
        // for m > 0. See Zienkiewicz & Taylor, The Finite Element Method, §5.5.
        for (let localNode = 0; localNode < 9; localNode++) {
          const radialDerivative =
            (sample.heightThickness * sample.profileDerivative[localNode] -
              sample.heightProfile * sample.thicknessDerivative[localNode]) /
            determinant;
          const axialDerivative =
            (sample.radiusProfile * sample.thicknessDerivative[localNode] -
              sample.radiusThickness * sample.profileDerivative[localNode]) /
            determinant;
          const shape = sample.shape[localNode];
          const hoop = shape / sample.radius;
          const radialDegree = localDegrees[3 * localNode];
          const tangentialDegree = localDegrees[3 * localNode + 1];
          const axialDegree = localDegrees[3 * localNode + 2];

          if (radialDegree >= 0) {
            const offset = 6 * radialDegree;
            strains[offset] = radialDerivative;
            strains[offset + 1] = hoop;
            strains[offset + 3] = axialDerivative;
            strains[offset + 4] = -order * hoop;
            displacements[3 * radialDegree] = shape;
          }
          if (tangentialDegree >= 0) {
            const offset = 6 * tangentialDegree;
            if (tangentialDegree === radialDegree) {
              strains[offset + 1] = 0;
              strains[offset + 4] = -radialDerivative;
              strains[offset + 5] = -axialDerivative;
              displacements[3 * tangentialDegree + 1] = -shape;
            } else {
              strains[offset + 1] = order * hoop;
              strains[offset + 4] = radialDerivative - hoop;
              strains[offset + 5] = axialDerivative;
              displacements[3 * tangentialDegree + 1] = shape;
            }
          }
          if (axialDegree >= 0) {
            const offset = 6 * axialDegree;
            strains[offset + 2] = axialDerivative;
            strains[offset + 3] = radialDerivative;
            strains[offset + 5] = -order * hoop;
            displacements[3 * axialDegree + 2] = shape;
          }
        }
        for (let row = 0; row < activeCount; row++) {
          const left = 6 * row;
          const leftTrace = strains[left] + strains[left + 1] + strains[left + 2];
          for (let column = row; column < activeCount; column++) {
            const right = 6 * column;
            const rightTrace = strains[right] + strains[right + 1] + strains[right + 2];
            const normal =
              strains[left] * strains[right] +
              strains[left + 1] * strains[right + 1] +
              strains[left + 2] * strains[right + 2];
            const shear =
              strains[left + 3] * strains[right + 3] +
              strains[left + 4] * strains[right + 4] +
              strains[left + 5] * strains[right + 5];
            const offset = row * ELEMENT_DEGREE_COUNT + column;
            localStiffness[offset] +=
              shearWeight * (2 * normal + shear) + volumeWeight * leftTrace * rightTrace;
            localMass[offset] +=
              massWeight *
              (displacements[3 * row] * displacements[3 * column] +
                displacements[3 * row + 1] * displacements[3 * column + 1] +
                displacements[3 * row + 2] * displacements[3 * column + 2]);
          }
        }
      }
    }
    for (let row = 0; row < activeCount; row++) {
      for (let column = row; column < activeCount; column++) {
        const offset = row * ELEMENT_DEGREE_COUNT + column;
        addSymmetricEntry(
          stiffness,
          activeDegrees[row],
          activeDegrees[column],
          localStiffness[offset]
        );
        addSymmetricEntry(mass, activeDegrees[row], activeDegrees[column], localMass[offset]);
      }
    }
  }
  return {
    stiffness: stiffness.build(),
    mass: mass.build(),
    componentDegrees,
    componentSigns,
    rigidModeCount: countRigidModes(section, order, fixedNodes)
  };
}

function addSymmetricEntry(
  builder: SparseMatrixBuilder,
  row: number,
  column: number,
  value: number
): void {
  if (value !== 0) {
    builder.add(row, column, value);
    if (row !== column) {
      builder.add(column, row, value);
    }
  }
}

function countRigidModes(
  section: AxisymmetricSectionMesh,
  order: number,
  fixedNodes: Uint32Array
): number {
  if (order > 1) {
    return 0;
  }
  if (fixedNodes.length === 0) {
    return 2;
  }
  // An off-axis clamp eliminates both translations/rotations in either harmonic.
  // On the axis, m = 0 retains axial rotation, and m = 1 retains tilt about a lone clamp height.
  const referenceHeight = section.nodePositions[2 * fixedNodes[0] + 1];
  for (const node of fixedNodes) {
    if (
      section.nodePositions[2 * node] > 0 ||
      (order === 1 && section.nodePositions[2 * node + 1] !== referenceHeight)
    ) {
      return 0;
    }
  }
  return 1;
}
