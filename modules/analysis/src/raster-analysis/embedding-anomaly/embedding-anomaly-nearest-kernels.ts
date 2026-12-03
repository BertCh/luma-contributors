// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {RASTER_EMBEDDING_NO_LABEL} from '../raster-embeddings/raster-embedding-common';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {EMBEDDING_SCALED_NORM_WGSL} from './embedding-anomaly-kernels';

/** @internal Refines a published top-1 seed with range-safe embedding distances. */
export function getEmbeddingAnomalyNearestKernelSource(
  dimensions: number,
  labelCount: number,
  metric: 'euclidean' | 'cosine',
  hasMask: boolean
): {declarations: string; body: string} {
  const cosine = metric === 'cosine';
  return {
    declarations: /* wgsl */ `
${RASTER_FINITE_WGSL}
${EMBEDDING_SCALED_NORM_WGSL}
${cosine ? '' : COMPENSATED_SUM_WGSL}
const DIMENSIONS = ${dimensions}u;
const LABEL_COUNT = ${labelCount}u;
const NO_LABEL = ${RASTER_EMBEDDING_NO_LABEL}u;

struct CandidateDistance {
  squaredNorm: PlanarDistanceValue,
  correction: f32,
  valid: bool
}

fn emptyCandidate() -> CandidateDistance {
  return CandidateDistance(PlanarDistanceValue(0.0, 0), 0.0, false);
}

fn isGreaterDistance(firstCandidate: CandidateDistance, secondCandidate: CandidateDistance) -> bool {
  let first = firstCandidate.squaredNorm;
  let second = secondCandidate.squaredNorm;
  if (first.significand == 0.0) { return false; }
  if (second.significand == 0.0) { return true; }
  if (first.exponent != second.exponent) { return first.exponent > second.exponent; }
  if (first.significand != second.significand) { return first.significand > second.significand; }
  return firstCandidate.correction > secondCandidate.correction;
}

${
  cosine
    ? /* wgsl */ `
struct EmbeddingNorm {
  scale: PlanarDistanceValue,
  value: PlanarDistanceValue,
  valid: bool
}

fn getEmbeddingComponent(row: u32, band: u32, isPixel: bool) -> f32 {
  if (isPixel) { return vectors[vectorsOffset + row * DIMENSIONS + band]; }
  return labelVectors[labelVectorsOffset + row * DIMENSIONS + band];
}

fn getRelativeDirectionComponent(component: f32, scale: PlanarDistanceValue) -> PlanarDistanceValue {
  let value = getPlanarDistanceValue(component, 0);
  if (abs(value.significand) == scale.significand) {
    return getPlanarDistanceValue(sign(value.significand), value.exponent - scale.exponent);
  }
  return divideEmbeddingValues(value, scale);
}

fn getDirectionNorm(row: u32, isPixel: bool) -> EmbeddingNorm {
  let zero = PlanarDistanceValue(0.0, 0);
  var maximum = 0.0;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let component = getEmbeddingComponent(row, band, isPixel);
    if (!finite(component)) { return EmbeddingNorm(zero, zero, false); }
    maximum = max(maximum, abs(component));
  }
  if (maximum == 0.0) { return EmbeddingNorm(zero, zero, true); }
  // Proportional vectors share the same component ratios before the norm rounds.
  let scale = getPlanarDistanceValue(maximum, 0);
  var squaredNorm = zero;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let scaled = getRelativeDirectionComponent(getEmbeddingComponent(row, band, isPixel), scale);
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(scaled, scaled));
  }
  return EmbeddingNorm(scale, getEmbeddingNorm(squaredNorm), true);
}

fn getDirectionComponent(component: f32, norm: EmbeddingNorm) -> PlanarDistanceValue {
  return divideEmbeddingValues(getRelativeDirectionComponent(component, norm.scale), norm.value);
}

fn getCandidateDistance(
  pixel: u32, label: u32, best: CandidateDistance, pixelNorm: EmbeddingNorm
) -> CandidateDistance {
  let exampleNorm = getDirectionNorm(label, false);
  if (!exampleNorm.valid) { return emptyCandidate(); }
  if (pixelNorm.value.significand == 0.0 || exampleNorm.value.significand == 0.0) {
    let bothZero = pixelNorm.value.significand == exampleNorm.value.significand;
    return CandidateDistance(getPlanarDistanceValue(select(2.0, 0.0, bothZero), 0), 0.0, true);
  }
  var squaredNorm = PlanarDistanceValue(0.0, 0);
  for (var band = 0u; band < DIMENSIONS; band++) {
    let pixelValue = vectors[vectorsOffset + pixel * DIMENSIONS + band];
    let labelValue = labelVectors[labelVectorsOffset + label * DIMENSIONS + band];
    // Squared chord distance retains small angles that round away in 1 - dot(unitX, unitY).
    let delta = addPlanarDistanceValues(getDirectionComponent(pixelValue, pixelNorm),
      negatePlanarDistanceValue(getDirectionComponent(labelValue, exampleNorm)));
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(delta, delta));
    // Remaining nonnegative terms cannot improve this rounded sum. Keep equality for lower IDs.
    if (best.valid && isGreaterDistance(CandidateDistance(squaredNorm, 0.0, true), best)) {
      return emptyCandidate();
    }
  }
  return CandidateDistance(squaredNorm, 0.0, true);
}
`
    : /* wgsl */ `
fn alignSquaredDistance(value: f32, shift: i32) -> f32 {
  if (shift < PLANAR_MINIMUM_ALIGNMENT_EXPONENT) { return 0.0; }
  return ldexp(value, shift);
}

fn getCandidateDistance(pixel: u32, label: u32) -> CandidateDistance {
  var sum = vec2f(0.0);
  var exponent = 0;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let pixelValue = vectors[vectorsOffset + pixel * DIMENSIONS + band];
    let labelValue = labelVectors[labelVectorsOffset + label * DIMENSIONS + band];
    if (!finite(pixelValue) || !finite(labelValue)) { return emptyCandidate(); }
    let delta = getPlanarDistanceDifference(pixelValue, labelValue);
    let term = multiplyPlanarDistanceValues(delta, delta);
    if (term.significand == 0.0) { continue; }
    if (sum.x == 0.0) {
      exponent = term.exponent;
    } else if (term.exponent > exponent) {
      // Keep a common exponent without ever forming a float32 square in the original units.
      let shift = exponent - term.exponent;
      sum = vec2f(alignSquaredDistance(sum.x, shift), alignSquaredDistance(sum.y, shift));
      exponent = term.exponent;
    }
    // Rank after accumulating all terms so rounding in a partial sum cannot prune the winner.
    addCompensated(&sum, alignSquaredDistance(term.significand, term.exponent - exponent));
  }
  let total = getCompensated(sum);
  let squaredNorm = getPlanarDistanceValue(total, exponent);
  let correction = getAdditionRoundingError(sum.x, sum.y, total);
  return CandidateDistance(squaredNorm, alignSquaredDistance(correction, exponent - squaredNorm.exponent), true);
}
`
}

fn publishNearestLabel(pixel: u32, label: u32, score: f32) {
  let valid = label != NO_LABEL && finite(score);
  distance[distanceOffset + pixel] = select(missing(), score, valid);
  nearestLabelIndex[nearestLabelIndexOffset + pixel] = select(NO_LABEL, label, valid);
  validity[validityOffset + pixel] = u32(valid);
}
`,
    body: /* wgsl */ `
${
  hasMask
    ? /* wgsl */ `
if (mask[maskOffset + index] == 0u) {
  publishNearestLabel(index, NO_LABEL, 0.0);
  return;
}
`
    : ''
}
${
  cosine
    ? /* wgsl */ `
let pixelNorm = getDirectionNorm(index, true);
if (!pixelNorm.valid) {
  publishNearestLabel(index, NO_LABEL, 0.0);
  return;
}
`
    : ''
}
let seed = nearestLabelIndex[nearestLabelIndexOffset + index];
var bestLabel = NO_LABEL;
var best = emptyCandidate();
if (seed < LABEL_COUNT) {
  best = getCandidateDistance(index, seed${cosine ? ', best, pixelNorm' : ''});
  if (best.valid) { bestLabel = seed; }
}
for (var label = 0u; label < LABEL_COUNT; label++) {
  if (label == seed) { continue; }
  let candidate = getCandidateDistance(index, label${cosine ? ', best, pixelNorm' : ''});
  if (!candidate.valid) { continue; }
  if (!best.valid || isGreaterDistance(best, candidate) ||
      (!isGreaterDistance(candidate, best) && label < bestLabel)) {
    best = candidate;
    bestLabel = label;
  }
}
${
  cosine
    ? 'let score = min(2.0, convertPlanarDistanceValue(PlanarDistanceValue(best.squaredNorm.significand, best.squaredNorm.exponent - 1)));'
    : 'let score = convertPlanarDistanceValue(getEmbeddingNorm(best.squaredNorm));'
}
publishNearestLabel(index, bestLabel, score);
`
  };
}
