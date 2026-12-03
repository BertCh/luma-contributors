// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SIGNAL_MAGNITUDE} from '../graph-signal-filter-parameters';
import {GPU_GRAPH_FOURIER_BASIS_NORM_TOLERANCE} from './graph-fourier-parameters';

export const GRAPH_FOURIER_VERTEX_COUNT_WGSL = 'override VERTEX_COUNT: u32;';

export const GRAPH_FOURIER_OFFSETS_BODY = /* wgsl */ `
  modeOffsets[modeOffsetsOffset + index] = index * VERTEX_COUNT;
`;

export const GRAPH_FOURIER_VALIDATE_SIGNAL_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_SIGNAL_MAGNITUDE: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SIGNAL_MAGNITUDE}.0;
`;

export const GRAPH_FOURIER_VALIDATE_SIGNAL_BODY = /* wgsl */ `
  let value = signal[signalOffset + index];
  let valid = isFiniteValue(value) && abs(value) <= MAXIMUM_SIGNAL_MAGNITUDE;
  invalidVertices[invalidVerticesOffset + index] = u32(!valid);
`;

export const GRAPH_FOURIER_SQUARES_BODY = /* wgsl */ `
  let basisValue = basisVectors[basisVectorsOffset + index];
  // The norm sum is nonnegative. A term of 4 forces rejection without introducing NaN to
  // the reducer. A vector containing any entry of magnitude greater than 2 cannot pass.
  var square = 4.0;
  if (isFiniteValue(basisValue) && abs(basisValue) <= 2.0) {
    square = basisValue * basisValue;
  }
  squares[squaresOffset + index] = square;
`;

export const GRAPH_FOURIER_PUBLISH_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const BASIS_NORM_TOLERANCE: f32 = ${GPU_GRAPH_FOURIER_BASIS_NORM_TOLERANCE};
`;

export function getGraphFourierPublishBodies(hasCertificate: boolean) {
  const inputIncomplete = hasCertificate ? 'basisComplete[basisCompleteOffset] != 1u' : 'false';
  return {
    modes: /* wgsl */ `
  let inputIncomplete = ${inputIncomplete};
  let squareSum = squareSums[squareSumsOffset + index];
  let unitNorm = abs(squareSum - 1.0) <= BASIS_NORM_TOLERANCE;
  let coefficient = rawCoefficients[rawCoefficientsOffset + index];
  // The dense product may have seen invalid inputs. Reject using independent signal and norm checks.
  let usable = unitNorm && !inputIncomplete && invalidVertexCount[invalidVertexCountOffset] == 0u &&
    isFiniteValue(coefficient);
  var publishedCoefficient = getNaN();
  if (usable) { publishedCoefficient = coefficient; }
  coefficients[coefficientsOffset + index] = publishedCoefficient;
  basisNormSquared[basisNormSquaredOffset + index] = select(getNaN(), squareSum, unitNorm);
  validity[validityOffset + index] = u32(usable);
`,
    status: /* wgsl */ `
  completeStatus[completeStatusOffset] = allModesValid[allModesValidOffset];
  incompleteStatus[incompleteStatusOffset] = u32(${inputIncomplete});
  invalidCount[invalidCountOffset] = invalidVertexCount[invalidVertexCountOffset];
`
  };
}
