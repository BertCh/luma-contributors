// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeCholeskyFactorization, solveCholeskySystem} from './linear-algebra/dense-matrix';
import {computeThinBodyRadiationWeights} from './radiation';

const PANEL_COUNT_LONG_AXIS = 32;
const PANEL_COUNT_MINIMUM = 8;

interface PlateRadiationGeometry {
  minimumX: number;
  minimumY: number;
  lengthX: number;
  lengthY: number;
  radius?: number;
}

/**
 * Solves the incompressible, two-sided potential flow driven by each mode on a thin,
 * unbaffled plate. The potential jump vanishes off the plate. On the plate its normal
 * velocity satisfies |∇| jump / 2 = velocity (the sign of the jump is chosen accordingly).
 * This is the low-frequency limit of the unbaffled screen equation. See E. G. Williams,
 * "Numerical evaluation of the radiation from unbaffled, finite plates using the FFT" (1983).
 *
 * Constant panel collocation integrates the planar hypersingular kernel exactly per
 * panel, including its finite-part diagonal. The pressure jump is ρω times the
 * resulting potential jump. This approximation is intended for ka ≪ 1.
 */
export function computeCompactPlateRadiationWeights(
  geometry: PlateRadiationGeometry,
  frequencies: Float64Array,
  evaluateMode: (modeIndex: number, x: number, y: number) => number
): Float64Array {
  const modeCount = frequencies.length;
  if (modeCount === 0) return new Float64Array();
  const {lengthX, lengthY, minimumX, minimumY, radius} = geometry;
  const targetSpacing = Math.max(lengthX, lengthY) / PANEL_COUNT_LONG_AXIS;
  const countX = Math.max(PANEL_COUNT_MINIMUM, Math.ceil(lengthX / targetSpacing));
  const countY = Math.max(PANEL_COUNT_MINIMUM, Math.ceil(lengthY / targetSpacing));
  const panelWidth = lengthX / countX;
  const panelHeight = lengthY / countY;
  const halfWidth = panelWidth / 2;
  const halfHeight = panelHeight / 2;
  const panelIndices: {xIndex: number; yIndex: number}[] = [];
  const positions: number[] = [];
  for (let xIndex = 0; xIndex < countX; xIndex++) {
    const x = minimumX + (xIndex + 0.5) * panelWidth;
    for (let yIndex = 0; yIndex < countY; yIndex++) {
      const y = minimumY + (yIndex + 0.5) * panelHeight;
      if (radius !== undefined && x ** 2 + y ** 2 >= radius ** 2) continue;
      panelIndices.push({xIndex, yIndex});
      positions.push(x, y, 0);
    }
  }

  const kernelScale = 1 / (4 * Math.PI);
  const kernel = new Float64Array(countX * countY);
  // The diagonal integrates r⁻³ over the plane exterior to the collocation panel.
  kernel[0] = (4 * Math.hypot(halfWidth, halfHeight) * kernelScale) / (halfWidth * halfHeight);
  for (let xIndex = 0; xIndex < countX; xIndex++) {
    for (let yIndex = 0; yIndex < countY; yIndex++) {
      if (xIndex === 0 && yIndex === 0) continue;
      const x = xIndex * panelWidth;
      const y = yIndex * panelHeight;
      kernel[xIndex * countY + yIndex] =
        -kernelScale *
        (evaluateKernelPrimitive(x + halfWidth, y + halfHeight) +
          evaluateKernelPrimitive(x - halfWidth, y - halfHeight) -
          evaluateKernelPrimitive(x - halfWidth, y + halfHeight) -
          evaluateKernelPrimitive(x + halfWidth, y - halfHeight));
    }
  }

  const panelCount = panelIndices.length;
  const matrix = new Float64Array(panelCount ** 2);
  for (let row = 0; row < panelCount; row++) {
    const first = panelIndices[row];
    for (let column = 0; column <= row; column++) {
      const second = panelIndices[column];
      // The shared panel geometry makes this collocation matrix symmetric.
      matrix[row * panelCount + column] =
        kernel[
          Math.abs(first.xIndex - second.xIndex) * countY + Math.abs(first.yIndex - second.yIndex)
        ];
    }
  }
  const factor = computeCholeskyFactorization(matrix, panelCount);
  const potentialJumps = new Float64Array(panelCount * modeCount);
  const velocity = new Float64Array(panelCount);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    for (let panelIndex = 0; panelIndex < panelCount; panelIndex++) {
      velocity[panelIndex] = evaluateMode(
        modeIndex,
        positions[3 * panelIndex],
        positions[3 * panelIndex + 1]
      );
    }
    solveCholeskySystem(factor, panelCount, velocity, velocity);
    for (let panelIndex = 0; panelIndex < panelCount; panelIndex++) {
      potentialJumps[panelIndex * modeCount + modeIndex] = velocity[panelIndex];
    }
  }
  return computeThinBodyRadiationWeights({
    frequencies,
    modeCount,
    potentialJumps,
    samplePositions: Float64Array.from(positions),
    sampleAreas: new Float64Array(panelCount).fill(panelWidth * panelHeight)
  });
}

function evaluateKernelPrimitive(x: number, y: number): number {
  return -Math.hypot(x, y) / (x * y);
}
