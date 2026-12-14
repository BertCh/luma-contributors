// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type AxisymmetricElementSample, evaluateAxisymmetricElement} from './axisymmetric-element';
import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';

/** Searches in (radius, z) metres, filling Q9 interpolation coefficients on a hit. @internal */
export function createAxisymmetricSectionSearch(
  section: AxisymmetricSectionMesh,
  tolerance: number
): (radius: number, height: number, sample: AxisymmetricElementSample) => number {
  const {elements, nodePositions} = section;
  const elementCount = elements.length / 9;
  const bounds = new Float64Array(4 * elementCount);
  const controlPoints = new Float64Array(9);
  const minimum = [Infinity, Infinity];
  const maximum = [-Infinity, -Infinity];
  for (let elementIndex = 0; elementIndex < elementCount; elementIndex++) {
    for (let axis = 0; axis < 2; axis++) {
      for (let localNode = 0; localNode < 9; localNode++) {
        controlPoints[localNode] = nodePositions[2 * elements[9 * elementIndex + localNode] + axis];
      }
      // Convert the two Lagrange axes to Bernstein form. Their control hull bounds curved elements.
      for (let index = 0; index < 3; index++) {
        const row = 3 * index;
        controlPoints[row + 1] =
          2 * controlPoints[row + 1] - (controlPoints[row] + controlPoints[row + 2]) / 2;
      }
      for (let index = 0; index < 3; index++) {
        controlPoints[index + 3] =
          2 * controlPoints[index + 3] - (controlPoints[index] + controlPoints[index + 6]) / 2;
      }
      const lower = Math.min(...controlPoints) - tolerance;
      const upper = Math.max(...controlPoints) + tolerance;
      bounds[4 * elementIndex + axis] = lower;
      bounds[4 * elementIndex + 2 + axis] = upper;
      minimum[axis] = Math.min(minimum[axis], lower);
      maximum[axis] = Math.max(maximum[axis], upper);
    }
  }
  const divisionCount = Math.ceil(Math.sqrt(elementCount));
  const radialScale = divisionCount / (maximum[0] - minimum[0]);
  const axialScale = divisionCount / (maximum[1] - minimum[1]);
  const cells: number[][] = Array.from({length: divisionCount ** 2}, () => []);
  const indexAt = (coordinate: number, axis: number, scale: number) =>
    Math.min(divisionCount - 1, Math.floor((coordinate - minimum[axis]) * scale));

  for (let elementIndex = 0; elementIndex < elementCount; elementIndex++) {
    const offset = 4 * elementIndex;
    const maximumRow = indexAt(bounds[offset + 3], 1, axialScale);
    const maximumColumn = indexAt(bounds[offset + 2], 0, radialScale);
    for (let row = indexAt(bounds[offset + 1], 1, axialScale); row <= maximumRow; row++) {
      for (
        let column = indexAt(bounds[offset], 0, radialScale);
        column <= maximumColumn;
        column++
      ) {
        cells[row * divisionCount + column].push(elementIndex);
      }
    }
  }

  return (radius, height, sample) => {
    if (radius < minimum[0] || radius > maximum[0] || height < minimum[1] || height > maximum[1]) {
      return -1;
    }
    const cell =
      cells[indexAt(height, 1, axialScale) * divisionCount + indexAt(radius, 0, radialScale)];
    for (const elementIndex of cell) {
      const elementOffset = 9 * elementIndex;
      let profile = 0.5;
      let thickness = 0.5;
      for (let iteration = 0; iteration < 16; iteration++) {
        const determinant = evaluateAxisymmetricElement(
          section,
          elementOffset,
          profile,
          thickness,
          sample
        );
        const radialError = radius - sample.radius;
        const axialError = height - sample.height;
        if (Math.hypot(radialError, axialError) <= tolerance * 0.1) {
          break;
        }
        if (!(determinant > 0)) {
          break;
        }
        profile +=
          (sample.heightThickness * radialError - sample.radiusThickness * axialError) /
          determinant;
        thickness +=
          (sample.radiusProfile * axialError - sample.heightProfile * radialError) / determinant;
        profile = Math.max(-0.5, Math.min(1.5, profile));
        thickness = Math.max(-0.5, Math.min(1.5, thickness));
      }
      evaluateAxisymmetricElement(
        section,
        elementOffset,
        Math.max(0, Math.min(1, profile)),
        Math.max(0, Math.min(1, thickness)),
        sample
      );
      if (Math.hypot(radius - sample.radius, height - sample.height) <= tolerance) {
        return elementOffset;
      }
    }
    return -1;
  };
}
