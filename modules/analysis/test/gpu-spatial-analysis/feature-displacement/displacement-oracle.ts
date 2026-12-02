// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {solveCPUEquilibratedSystem} from '../../../src/analysis-core/kernels/cpu-equilibrated-solve';

type Point = readonly [number, number];

export function getPoint(positions: ArrayLike<number>, row: number): Point {
  return [positions[2 * row], positions[2 * row + 1]];
}

export function getPairDistance(
  positions: ArrayLike<number>,
  first: number,
  second: number
): number {
  const [firstX, firstY] = getPoint(positions, first);
  const [secondX, secondY] = getPoint(positions, second);
  return Math.hypot(firstX - secondX, firstY - secondY);
}

export function countConflicts(positions: ArrayLike<number>, separation: number): number {
  let count = 0;
  for (let first = 0; first < positions.length / 2; first++) {
    for (let second = first + 1; second < positions.length / 2; second++) {
      if (getPairDistance(positions, first, second) < separation) count++;
    }
  }
  return count;
}

/**
 * Builds one dense design row per original conflict, forms the normal equations in float64,
 * and uses direct factorization. This oracle is for cases where the displacement ball does not
 * bind and the safety check accepts the solution. Binding-cap cases use closed-form fixtures.
 */
export function solveDenseDisplacement(
  positions: ArrayLike<number>,
  separation: number,
  anchorWeight: number,
  paddingRatio: number
): Float64Array {
  const size = positions.length;
  const normalMatrix = new Float64Array(size * size);
  const rightHandSide = new Float64Array(size);
  for (let component = 0; component < size; component++) {
    normalMatrix[component * size + component] = anchorWeight;
  }
  for (let first = 0; first < size / 2; first++) {
    for (let second = first + 1; second < size / 2; second++) {
      const distance = getPairDistance(positions, first, second);
      if (!(distance < separation)) continue;
      const [firstX, firstY] = getPoint(positions, first);
      const [secondX, secondY] = getPoint(positions, second);
      const normalX = distance === 0 ? -1 : (firstX - secondX) / distance;
      const normalY = distance === 0 ? 0 : (firstY - secondY) / distance;
      const design = new Float64Array(size);
      design.set([normalX, normalY], first * 2);
      design.set([-normalX, -normalY], second * 2);
      const target = separation * (1 + paddingRatio) - distance;
      for (let row = 0; row < size; row++) {
        rightHandSide[row] += design[row] * target;
        for (let column = 0; column < size; column++) {
          normalMatrix[row * size + column] += design[row] * design[column];
        }
      }
    }
  }
  const {solution} = solveCPUEquilibratedSystem(normalMatrix, rightHandSide, 0);
  if (!solution) throw new Error('displacement oracle expected a positive definite normal matrix');
  return Float64Array.from(solution, (movement, component) => positions[component] + movement);
}
