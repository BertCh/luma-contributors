// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeEndpointOrderInput} from './automatic-normal-forest-reference';

export function makeIndexedEndpointTieInput() {
  const input = makeEndpointOrderInput();
  // Reflect X so the two equally weighted bridges arrive in the opposite order in index storage.
  input.positions[6] = -3;
  input.positions[9] = -3;
  return input;
}

export function makeIndexedRadiusBudgetInput() {
  return {
    positions: Float32Array.of(0, 0, 0, 0.5, 2, 0, 1, 0, 0, 8, 0, 0, 9, 0, 0),
    normals: Float32Array.of(1, -0, 0, 1, 0, 0, -1, 0, -0, -1, 0, 0, 1, 0, -0),
    radius: 1
  };
}

export function makeIndexedAxisSelectionInput() {
  return {
    positions: Float32Array.of(0, 0, 0, 0, -(2 ** -25), 0, 0, 0, 0, 1, 1, 0),
    normals: Float32Array.of(1, -0, 0, 1, 0, 0, -1, 0, -0, 1, 0, 0),
    radius: 0
  };
}

/** Closed-form answer for disjoint Z pairs stored in separate endpoint blocks. */
export function makeSparseIndexedOrientationInput(pairCount = 512) {
  const isolatedRow = 2 * pairCount;
  const pointCount = isolatedRow + 1;
  const positions = new Float32Array(3 * pointCount);
  const normals = new Float32Array(3 * pointCount);
  const resultNormals = new Float32Array(3 * pointCount);
  const componentRows = new Uint32Array(pointCount);
  const validity = new Uint32Array(pointCount).fill(1);
  for (let pair = 0; pair < pairCount; pair++) {
    const firstRow = pair;
    const secondRow = pair + pairCount;
    positions[3 * firstRow + 2] = 4 * pair;
    positions[3 * secondRow + 2] = 4 * pair + 1;
    normals[3 * firstRow] = 1;
    normals[3 * secondRow] = -1;
    const anchor = Math.min(firstRow, secondRow);
    componentRows[firstRow] = anchor;
    componentRows[secondRow] = anchor;
    resultNormals[3 * firstRow] = 1;
    resultNormals.set([1, -0, -0], 3 * secondRow);
  }
  positions[3 * isolatedRow + 2] = 4 * pairCount;
  normals[3 * isolatedRow] = 1;
  resultNormals[3 * isolatedRow] = 1;
  componentRows[isolatedRow] = isolatedRow;
  return {
    positions,
    normals,
    radius: 1,
    expected: {
      normals: resultNormals,
      componentRows,
      validity,
      candidateOverflow: 0,
      inputIncomplete: 0
    }
  };
}
