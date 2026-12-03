// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getSymmetricEigenOnCPU} from '../../../src/analysis-core/kernels/symmetric-eigen';
import type {GPUGraphSignalFilterBandParameters} from '../../../src/gpu-network/graph-signal-filter/index';

export type GraphSignalFixture = {
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
  signal: Float32Array;
};

export function getWeightedPathSignal(): GraphSignalFixture {
  return {
    offsets: Uint32Array.of(0, 1, 3, 4, 4),
    neighbors: Uint32Array.of(1, 0, 2, 1),
    weights: Float32Array.of(2, 2, 3, 3),
    signal: Float32Array.of(1, -3, 2, 7)
  };
}

export function getLoopedPairSignal(): GraphSignalFixture {
  return {
    offsets: Uint32Array.of(0, 2, 4),
    neighbors: Uint32Array.of(0, 1, 0, 1),
    weights: Float32Array.of(3, 1, 1, 7),
    signal: Float32Array.of(-1, 3)
  };
}

/**
 * Dense float64 oracle for tiny valid inputs. Builds L directly, diagonalizes it, applies the
 * exact transfer function to each mode and projects back. No GPU polynomial or power bound.
 */
export function evaluateGraphSignalSpectrally(
  {offsets, neighbors, weights, signal}: GraphSignalFixture,
  settings: readonly GPUGraphSignalFilterBandParameters[]
): {eigenvalues: Float64Array; filtered: Float64Array} {
  const vertexCount = signal.length;
  const adjacency = new Float64Array(vertexCount * vertexCount);
  const degrees = new Float64Array(vertexCount);
  const offDiagonalDegrees = new Float64Array(vertexCount);
  for (let row = 0; row < vertexCount; row++) {
    for (let edge = offsets[row]; edge < offsets[row + 1]; edge++) {
      const neighbor = neighbors[edge];
      adjacency[row * vertexCount + neighbor] += weights[edge];
      degrees[row] += weights[edge];
      if (neighbor !== row) offDiagonalDegrees[row] += weights[edge];
    }
  }
  const matrix = new Float64Array(adjacency.length);
  for (let row = 0; row < vertexCount; row++) {
    for (let column = 0; column < vertexCount; column++) {
      if (degrees[row] === 0 || degrees[column] === 0) continue;
      const offset = row * vertexCount + column;
      matrix[offset] =
        row === column
          ? offDiagonalDegrees[row] / degrees[row]
          : -adjacency[offset] / Math.sqrt(degrees[row] * degrees[column]);
    }
  }
  const {values: eigenvalues, vectors} = getSymmetricEigenOnCPU(matrix, vertexCount);
  const filtered = new Float64Array(vertexCount * settings.length);
  for (let mode = 0; mode < vertexCount; mode++) {
    let amplitude = 0;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      amplitude += signal[vertex] * vectors[vertex * vertexCount + mode];
    }
    for (const [band, setting] of settings.entries()) {
      const response = getResponse(setting, Math.max(0, eigenvalues[mode]));
      for (let vertex = 0; vertex < vertexCount; vertex++) {
        filtered[band * vertexCount + vertex] +=
          vectors[vertex * vertexCount + mode] * amplitude * response;
      }
    }
  }
  return {eigenvalues, filtered};
}

function getResponse(setting: GPUGraphSignalFilterBandParameters, eigenvalue: number): number {
  const argument = setting.scale * eigenvalue;
  if (setting.kind === 'heat') return Math.exp(-argument);
  if (setting.kind === 'bandPass') {
    return Math.exp(-argument) * -Math.expm1((setting.scale - setting.longScale) * eigenvalue);
  }
  if (argument <= 1) return argument;
  if (argument >= 2) return 2 / argument;
  // Expanded cubic solving the endpoint value and derivative constraints on [1, 2].
  return ((argument / 2 - 3) * argument + 11 / 2) * argument - 2;
}
