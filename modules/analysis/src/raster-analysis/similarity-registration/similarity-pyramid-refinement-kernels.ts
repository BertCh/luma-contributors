// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE,
  getSegmentTreeSumWGSL
} from '../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  SIMILARITY_MAXIMUM_SCALE,
  SIMILARITY_MINIMUM_SCALE
} from './similarity-registration-parameters';

const FIT_PARAMETER_COUNT = 6;
const NORMAL_PAIRS = Array.from({length: FIT_PARAMETER_COUNT}, (_, row) =>
  Array.from({length: row + 1}, (_, column) => ({row, column}))
).flat();
const NORMAL_COUNT = NORMAL_PAIRS.length;
export const SIMILARITY_REFINEMENT_WORD_COUNT = FIT_PARAMETER_COUNT + 1;
export const SIMILARITY_MOMENT_COUNT = NORMAL_COUNT + FIT_PARAMETER_COUNT + 1;
// State holds scale, rotation, full-resolution column/row shift, gain, bias, exit and
// a sticky exhaustion flag carried forward from earlier levels.
export const SIMILARITY_REFINEMENT_STATE_COUNT = 8;
export const SIMILARITY_REFINEMENT_EXIT = {
  unseeded: 0,
  active: 1,
  converged: 2,
  unsolvable: 3,
  exhausted: 4
} as const;

// Uses the surrounding raster kernel's finite() and missing() helpers.
export const SIMILARITY_CONTRAST_NORMALIZATION_WGSL = /* wgsl */ `
fn contrastNormalized(value: f32, minimum: f32, maximum: f32) -> f32 {
  if (!finite(value)) { return missing(); }
  // Halving these large operands prevents overflow for a range spanning both signs.
  // At smaller magnitudes subtract first, retaining narrow contrast on a large offset.
  let weight = select(1.0, 0.5, max(abs(minimum), abs(maximum)) >= 1.7014117e38);
  let span = maximum * weight - minimum * weight;
  if (span <= 0.0) { return 0.0; }
  let fraction = (value * weight - minimum * weight) / span;
  return 2.0 * fraction - 1.0;
}
`;

export const SIMILARITY_REFINEMENT_WARP_BODY = /* wgsl */ `
let scale = state[stateOffset];
let rotation = state[stateOffset + 1u];
let shift = vec2<f32>(state[stateOffset + 2u], state[stateOffset + 3u]) / PIXEL_SPACING;
let source = inverseSimilarity(cellPosition(index) - shift, scale, rotation);
warped[warpedOffset + index] = sampleMoving(source, 1.0);
`;

export const SIMILARITY_LINEARIZATION_WGSL = /* wgsl */ `
override PIXEL_SPACING: f32;

fn readGradientCell(position: vec2<i32>) -> f32 {
  return warped[warpedOffset + u32(position.y) * GRID_WIDTH + u32(position.x)];
}
`;

export const SIMILARITY_LINEARIZATION_BODY = /* wgsl */ `
let position = cellPosition(index);
let referenceValue = reference[referenceOffset + index];
let warpedValue = warped[warpedOffset + index];
let stencil = getRegistrationGradientStencil(vec2<i32>(position), vec2<i32>(GRID_SIZE));
let start = linearizationOffset + index * ${SIMILARITY_REFINEMENT_WORD_COUNT}u;
if (!isFiniteValue(referenceValue) || !isFiniteValue(warpedValue) ||
    !isRegistrationGradientValid(stencil)) {
  for (var word = 0u; word < ${SIMILARITY_REFINEMENT_WORD_COUNT}u; word++) {
    linearization[start + word] = 0.0;
  }
  return;
}
let shift = vec2<f32>(state[stateOffset + 2u], state[stateOffset + 3u]) / PIXEL_SPACING;
let gain = state[stateOffset + 4u];
let bias = state[stateOffset + 5u];
let relative = position - GRID_CENTER - shift;
let gradient = -gain * getRegistrationGradient(stencil, 1.0);

// Forward increments act around the translated center. Inverse sampling moves by
// minus the increment, with angular derivative (-row, column) and log-scale
// derivative (column, row). The fitted gain and bias absorb band-wide photometry.
linearization[start] = gradient.x;
linearization[start + 1u] = gradient.y;
linearization[start + 2u] = dot(gradient, vec2<f32>(-relative.y, relative.x));
linearization[start + 3u] = dot(gradient, relative);
linearization[start + 4u] = warpedValue;
linearization[start + 5u] = 1.0;
linearization[start + 6u] = referenceValue - (gain * warpedValue + bias);
`;

const normalIndices = (name: string, key: 'row' | 'column') =>
  `const ${name} = array<u32, ${NORMAL_COUNT}>(${NORMAL_PAIRS.map(pair => `${pair[key]}u`).join(', ')});`;
const NORMAL_INDICES_WGSL =
  normalIndices('MOMENT_ROW', 'row') + '\n' + normalIndices('MOMENT_COLUMN', 'column');

export const SIMILARITY_PARTIAL_MOMENTS_WGSL = /* wgsl */ `
override CELL_COUNT: u32;
override PARTIAL_COUNT: u32;
${NORMAL_INDICES_WGSL}
${SEGMENT_PARTIAL_SUMS_WGSL}
`;

export const SIMILARITY_PARTIAL_MOMENTS_BODY = /* wgsl */ `
let moment = workgroupIndex / PARTIAL_COUNT;
let partialIndex = workgroupIndex % PARTIAL_COUNT;
let cell = partialIndex * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
var partialSum = 0.0;
if (workgroupIndex < PARTIAL_COUNT * ${SIMILARITY_MOMENT_COUNT}u && cell < CELL_COUNT) {
  let start = linearizationOffset + cell * ${SIMILARITY_REFINEMENT_WORD_COUNT}u;
  if (moment < ${NORMAL_COUNT}u) {
    partialSum = linearization[start + MOMENT_ROW[moment]] * linearization[start + MOMENT_COLUMN[moment]];
  } else if (moment < ${SIMILARITY_MOMENT_COUNT - 1}u) {
    partialSum = linearization[start + moment - ${NORMAL_COUNT}u] * linearization[start + 6u];
  } else {
    partialSum = linearization[start + 5u];
  }
}
${getSegmentTreeSumWGSL()}
if (workgroupIndex < PARTIAL_COUNT * ${SIMILARITY_MOMENT_COUNT}u && localInvocationIndex == 0u) {
  partials[partialsOffset + workgroupIndex] = partialSums[0];
}
`;

export const SIMILARITY_REFINE_WGSL = /* wgsl */ `
override PIXEL_SPACING: f32;
override CELL_COUNT: u32;
override RASTER_RADIUS: f32;
override LAST_ROUND: u32;
${IS_FINITE_VALUE_WGSL}
${NORMAL_INDICES_WGSL}
${getDenseCholeskyWGSL(FIT_PARAMETER_COUNT)}
`;

export function getSimilarityRefineBody(disarm: string): string {
  return /* wgsl */ `
if (state[stateOffset + 6u] != ${SIMILARITY_REFINEMENT_EXIT.active}.0) { return; }
var normalMatrix: array<f32, ${FIT_PARAMETER_COUNT ** 2}>;
var update: array<f32, ${FIT_PARAMETER_COUNT}>;
for (var word = 0u; word < ${NORMAL_COUNT}u; word++) {
  let row = MOMENT_ROW[word];
  let column = MOMENT_COLUMN[word];
  normalMatrix[row * ${FIT_PARAMETER_COUNT}u + column] = totals[totalsOffset + word];
}
for (var parameter = 0u; parameter < ${FIT_PARAMETER_COUNT}u; parameter++) {
  update[parameter] = totals[totalsOffset + ${NORMAL_COUNT}u + parameter];
}
let support = totals[totalsOffset + ${SIMILARITY_MOMENT_COUNT - 1}u];
// The final shift validator applies the caller's overlap requirement to the actual
// resampling footprint. Here each gradient needs an additional one-pixel stencil.
let minimumSupport = max(12.0, f32(CELL_COUNT) * parameters[parametersOffset + 2u] * 0.75);
var factorization = factorDenseCholesky_${FIT_PARAMETER_COUNT}(&normalMatrix, ${FIT_PARAMETER_COUNT}u, true, 1e-6);
if (support < minimumSupport || factorization.status != 0u ||
    !solveDenseCholesky_${FIT_PARAMETER_COUNT}(&normalMatrix, &factorization, &update)) {
  state[stateOffset + 6u] = ${SIMILARITY_REFINEMENT_EXIT.unsolvable}.0;
  ${disarm}
  return;
}
let translationStep = vec2<f32>(update[0], update[1]);
let geometricStep = max(length(translationStep), max(abs(update[2]), abs(update[3])) * RASTER_RADIUS);
let damping = min(1.0, 1.5 / max(1.5, geometricStep));
let oldScale = state[stateOffset];
let scale = clamp(oldScale * exp(damping * update[3]),
  ${SIMILARITY_MINIMUM_SCALE}, ${SIMILARITY_MAXIMUM_SCALE}.0);
state[stateOffset] = scale;
let angleStep = damping * update[2];
let rotation = state[stateOffset + 1u] + angleStep;
let halfTurn = 3.141592653589793f;
let fullTurn = 2.0 * halfTurn;
state[stateOffset + 1u] = rotation - fullTurn * floor((rotation + halfTurn) / fullTurn);
let appliedTranslation = damping * translationStep;
state[stateOffset + 2u] += PIXEL_SPACING * appliedTranslation.x;
state[stateOffset + 3u] += PIXEL_SPACING * appliedTranslation.y;
let oldGain = state[stateOffset + 4u];
let oldBias = state[stateOffset + 5u];
let gain = clamp(oldGain + damping * update[4], 0.125, 8.0);
let bias = clamp(oldBias + damping * update[5], -4.0, 4.0);
state[stateOffset + 4u] = gain;
state[stateOffset + 5u] = bias;
let appliedGeometricStep = max(length(appliedTranslation),
  max(abs(angleStep), abs(log(scale / oldScale))) * RASTER_RADIUS);
if (appliedGeometricStep < 0.01 && max(abs(gain - oldGain), abs(bias - oldBias)) < 0.0001) {
  state[stateOffset + 6u] = ${SIMILARITY_REFINEMENT_EXIT.converged}.0;
  ${disarm}
} else if (LAST_ROUND != 0u) {
  state[stateOffset + 6u] = ${SIMILARITY_REFINEMENT_EXIT.exhausted}.0;
  state[stateOffset + 7u] = 1.0;
  ${disarm}
}

`;
}
