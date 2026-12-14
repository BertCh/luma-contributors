// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {fp64arithmetic} from '@luma.gl/shaders';
import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSpatialSampleLocalVarianceProps} from './gpu-spatial-sample-local-variance';

/** A single u32 encodes neighborhood membership. The dense factor is at most 4096 private bytes. */
export const MAXIMUM_LOCAL_VARIANCE_SITE_COUNT = 32;
/** 64 float32 epsilons relative to the sum of absolute contrast terms. */
export const LOCAL_VARIANCE_NEGATIVE_TOLERANCE = 2 ** -17;
const OPERATION = 'GPUSpatialSampleLocalVariance';

export function createSurveyVarianceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSpatialSampleLocalVarianceProps
): readonly GPUCommandNode<Parameters>[] {
  const siteCount = props.positions.length;
  const pairCount = siteCount * siteCount;
  const distances = createTransientView(graph, `${id}-squared-distances`, 'float32x4', pairCount);
  const nearest = createTransientView(graph, `${id}-nearest`, 'uint32', siteCount);
  // The optional last word carries the exact population count to the estimator without a
  // ninth storage binding. Neighborhood masks occupy the unchanged site-count prefix.
  const neighbors = createTransientView(
    graph,
    `${id}-neighborhoods`,
    'uint32',
    siteCount + Number(props.parameters !== undefined)
  );
  const priors = createTransientView(graph, `${id}-prior-weights`, 'float32', pairCount);
  const distanceDeclarations = /* wgsl */ `
const SITE_COUNT = ${siteCount}u;
fn readPoint(row: u32) -> vec2f {
  let start = positionsOffset + 2u * row;
  return vec2f(positions[start], positions[start + 1u]);
}
fn isFinitePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}`;
  const probabilityDeclarations = /* wgsl */ `
// Minimum positive normal f32, avoiding subnormal input and a nonportable reciprocal.
fn isUsableProbability(probability: f32) -> bool {
  return isFiniteValue(probability) && probability >= 1.17549435e-38 && probability <= 1.0;
}`;
  const neighborhoodDeclarations = /* wgsl */ `
const SITE_COUNT = ${siteCount}u;
fn siteBit(row: u32) -> u32 { return 1u << row; }
fn isNearer(center: u32, first: u32, second: u32) -> bool {
  if (second == SITE_COUNT || first == center) { return true; }
  if (second == center) { return false; }
  let firstOffset = distancesOffset + 4u * (center * SITE_COUNT + first);
  let secondOffset = distancesOffset + 4u * (center * SITE_COUNT + second);
  let firstExponent = distances[firstOffset];
  let secondExponent = distances[secondOffset];
  let firstSignificand = distances[firstOffset + 1u];
  let secondSignificand = distances[secondOffset + 1u];
  let firstTail = distances[firstOffset + 2u];
  let secondTail = distances[secondOffset + 2u];
  return firstExponent < secondExponent ||
    (firstExponent == secondExponent && (firstSignificand < secondSignificand ||
      (firstSignificand == secondSignificand && (firstTail < secondTail ||
        (firstTail == secondTail && first < second)))));
}`;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-distance`,
      operation: OPERATION,
      variant: 'planar-squared-distance',
      invocationCount: pairCount,
      bindings: [
        {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
        {name: 'distances', view: distances, type: 'f32', access: 'read_write'}
      ],
      modules: [fp64arithmetic],
      declarations: `${IS_FINITE_VALUE_WGSL}${distanceDeclarations}${SURVEY_DISTANCE_WGSL}`,
      body: /* wgsl */ `
  let center = readPoint(index / SITE_COUNT);
  let other = readPoint(index % SITE_COUNT);
  // A zero distance sorts before every representable nonzero squared float32 difference.
  var key = vec3f(-1024.0, 0.0, 0.0);
  if (isFinitePoint(center) && isFinitePoint(other)) {
    key = squaredDistanceKey(center, other);
  }
  distances[distancesOffset + 4u * index] = key.x;
  distances[distancesOffset + 4u * index + 1u] = key.y;
  distances[distancesOffset + 4u * index + 2u] = key.z;
  distances[distancesOffset + 4u * index + 3u] = 0.0;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-nearest`,
      operation: OPERATION,
      variant: 'three-nearest-sites',
      invocationCount: siteCount,
      bindings: [
        {name: 'distances', view: distances, type: 'f32', access: 'read'},
        {name: 'nearest', view: nearest, type: 'u32', access: 'read_write'}
      ],
      declarations: neighborhoodDeclarations,
      body: /* wgsl */ `
  var included = siteBit(index);
  for (var rank = 1u; rank < min(4u, SITE_COUNT); rank++) {
    var closest = SITE_COUNT;
    for (var candidate = 0u; candidate < SITE_COUNT; candidate++) {
      if ((included & siteBit(candidate)) == 0u && isNearer(index, candidate, closest)) {
        closest = candidate;
      }
    }
    included |= siteBit(closest);
  }
  nearest[nearestOffset + index] = included;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-priors`,
      operation: OPERATION,
      variant: 'symmetric-neighborhood-rank-taper',
      invocationCount: siteCount,
      bindings: [
        {name: 'distances', view: distances, type: 'f32', access: 'read'},
        {name: 'nearest', view: nearest, type: 'u32', access: 'read'},
        {name: 'probabilities', view: props.inclusionProbabilities, type: 'f32', access: 'read'},
        ...(props.parameters
          ? [
              {
                name: 'parameters',
                view: props.parameters,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read_write'},
        {name: 'priors', view: priors, type: 'f32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}${probabilityDeclarations}${neighborhoodDeclarations}`,
      body: /* wgsl */ `
  var included = nearest[nearestOffset + index];
  for (var other = 0u; other < SITE_COUNT; other++) {
    if ((nearest[nearestOffset + other] & siteBit(index)) != 0u) { included |= siteBit(other); }
  }
  neighbors[neighborsOffset + index] = included;
  ${
    props.parameters
      ? `if (index == 0u) {
    neighbors[neighborsOffset + SITE_COUNT] = parameters[parametersOffset];
  }`
      : ''
  }
  let degree = countOneBits(included);
  var minimumProbability = 1.0;
  for (var column = 0u; column < SITE_COUNT; column++) {
    if ((included & siteBit(column)) == 0u) { continue; }
    let probability = probabilities[probabilitiesOffset + column];
    if (isUsableProbability(probability)) {
      minimumProbability = min(minimumProbability, probability);
    }
  }
  var rawWeights: array<f32, ${siteCount}>;
  var weightSum = 0.0;
  for (var column = 0u; column < SITE_COUNT; column++) {
    if ((included & siteBit(column)) == 0u) { continue; }
    let probability = probabilities[probabilitiesOffset + column];
    if (!isUsableProbability(probability)) { continue; }
    var rank = 0u;
    for (var other = 0u; other < SITE_COUNT; other++) {
      if (other != column && (included & siteBit(other)) != 0u && isNearer(index, other, column)) {
        rank++;
      }
    }
    let weight = f32(degree - rank) * (minimumProbability / probability);
    rawWeights[column] = weight;
    weightSum += weight;
  }
  for (var column = 0u; column < SITE_COUNT; column++) {
    priors[priorsOffset + index * SITE_COUNT + column] = rawWeights[column] / max(1.0, weightSum);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-estimate`,
      operation: OPERATION,
      variant: 'stevens-olsen-local-variance',
      modules: [fp64arithmetic],
      // Reference tier, dense least-squares weight projection
      // and local contrasts over MAXIMUM_LOCAL_VARIANCE_SITE_COUNT = 32 construction-capped sites.
      // contract-allow: single-invocation
      invocationCount: 1,
      bindings: [
        {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
        {name: 'values', view: props.values, type: 'f32', access: 'read'},
        {name: 'probabilities', view: props.inclusionProbabilities, type: 'f32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
        {name: 'priors', view: priors, type: 'f32', access: 'read'},
        {name: 'variance', view: props.output.variance, type: 'f32', access: 'read_write'},
        {name: 'validity', view: props.output.validity, type: 'u32', access: 'read_write'},
        {
          name: 'invalidCount',
          view: props.output.status.invalidCount,
          type: 'u32',
          access: 'read_write'
        }
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}${SCALED_PLANAR_DISTANCE_WGSL}${getDenseCholeskyWGSL(siteCount)}${distanceDeclarations}
${probabilityDeclarations}
${SURVEY_CONTRAST_WGSL}
fn siteBit(row: u32) -> u32 { return 1u << row; }
fn prior(row: u32, column: u32) -> f32 { return priors[priorsOffset + row * SITE_COUNT + column]; }
fn neighborhood(row: u32) -> u32 { return neighbors[neighborsOffset + row]; }
`,
      body: getSurveyVarianceEstimateBody(siteCount, props.parameters !== undefined)
    })
  ];
}

function getSurveyVarianceEstimateBody(siteCount: number, hasPopulationCount: boolean): string {
  return /* wgsl */ `
  variance[varianceOffset] = bitcast<f32>(0x7fc00000u | (index & 0u));
  validity[validityOffset] = 0u;
  var rejected = 0u;
  var census = true;
  var responseExponents: array<i32, ${siteCount}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    let probability = probabilities[probabilitiesOffset + row];
    let response = values[valuesOffset + row];
    if (!isFinitePoint(readPoint(row)) || !isUsableProbability(probability) ||
        !isFiniteValue(response)) {
      rejected++;
      continue;
    }
    let responseParts = frexp(response);
    let probabilityParts = frexp(probability);
    let quotientExponent = responseParts.exp - probabilityParts.exp;
    // At exponent 128 the significand ratio must be strictly below one. The adjacent
    // float32 significands then guarantee it is at most 1 - 2^-24, the finite endpoint.
    if (response != 0.0 && (quotientExponent > 128 ||
        (quotientExponent == 128 && abs(responseParts.fract) >= probabilityParts.fract))) {
      rejected++;
      continue;
    }
    responseExponents[row] = select(quotientExponent, -512, response == 0.0);
    census = census && probability == 1.0;
  }
  invalidCount[invalidCountOffset] = rejected;
  if (rejected > 0u) { return; }
  ${
    hasPopulationCount
      ? `let populationCount = neighbors[neighborsOffset + SITE_COUNT];
  if (populationCount < SITE_COUNT || (census && populationCount != SITE_COUNT)) { return; }`
      : ''
  }
  if (census) {
    variance[varianceOffset] = 0.0;
    validity[validityOffset] = 1u;
    return;
  }
  if (SITE_COUNT < 4u) { return; }

  // One pinned column potential per connected component removes exactly the nullspace of
  // D - A^T D^-1 A, where A is symmetric neighborhood incidence and D is the degree diagonal.
  var visited = 0u;
  var anchors = 0u;
  for (var start = 0u; start < SITE_COUNT; start++) {
    if ((visited & siteBit(start)) != 0u) { continue; }
    anchors |= siteBit(start);
    var component = siteBit(start);
    for (var expansion = 0u; expansion < SITE_COUNT; expansion++) {
      var expanded = component;
      for (var row = 0u; row < SITE_COUNT; row++) {
        if ((component & siteBit(row)) != 0u) { expanded |= neighborhood(row); }
      }
      if (expanded == component) { break; }
      component = expanded;
    }
    visited |= component;
  }

  var inverseDegree: array<f32, ${siteCount}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    inverseDegree[row] = 1.0 / f32(countOneBits(neighborhood(row)));
  }
  // If x is the column potential, the least-squares change on edge (i,j) is
  // x[j] - mean(x[k] over neighbors of i). Eliminating the row potentials yields the system below.
  var matrix: array<f32, ${siteCount * siteCount}>;
  var potentials: array<f32, ${siteCount}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    if ((anchors & siteBit(row)) != 0u) {
      matrix[row * SITE_COUNT + row] = 1.0;
      continue;
    }
    let rowNeighborhood = neighborhood(row);
    var priorColumnSum = 0.0;
    for (var other = 0u; other < SITE_COUNT; other++) {
      priorColumnSum += prior(other, row);
    }
    potentials[row] = 1.0 - priorColumnSum;
    for (var column = 0u; column <= row; column++) {
      if ((anchors & siteBit(column)) != 0u) { continue; }
      let sharedNeighbors = rowNeighborhood & neighborhood(column);
      var entry = select(0.0, f32(countOneBits(rowNeighborhood)), row == column);
      for (var other = 0u; other < SITE_COUNT; other++) {
        if ((sharedNeighbors & siteBit(other)) != 0u) { entry -= inverseDegree[other]; }
      }
      matrix[row * SITE_COUNT + column] = entry;
    }
  }
  var factor = factorDenseCholesky_${siteCount}(&matrix, SITE_COUNT, false, 0.0);
  if (factor.status != 0u || !solveDenseCholesky_${siteCount}(&matrix, &factor, &potentials)) { return; }

  var columnSums: array<f32, ${siteCount}>;
  var estimate = getPlanarDistanceValue(0.0, 0);
  var magnitude = getPlanarDistanceValue(0.0, 0);
  for (var row = 0u; row < SITE_COUNT; row++) {
    let included = neighborhood(row);
    var meanPotential = 0.0;
    var scaleExponent = -512;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) != 0u) {
        meanPotential += potentials[column] * inverseDegree[row];
        scaleExponent = max(scaleExponent, responseExponents[column]);
      }
    }
    // Scale each neighborhood on its own so a remote, high-magnitude component cannot erase
    // small contrasts here. Accumulate the resulting local variances with separate exponents.
    var rowSum = 0.0;
    var centeredMean = 0.0;
    var weights: array<f32, ${siteCount}>;
    var differences: array<f32, ${siteCount}>;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) == 0u) { continue; }
      let weight = prior(row, column) + (potentials[column] - meanPotential);
      weights[column] = weight;
      rowSum += weight;
      columnSums[column] += weight;
      let difference = centeredWeightedResponse(column, row, scaleExponent);
      differences[column] = difference;
      centeredMean += weight * difference;
    }
    if (abs(rowSum - 1.0) > 0.0002) { return; }
    var neighborhoodEstimate = 0.0;
    var neighborhoodMagnitude = 0.0;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) == 0u) { continue; }
      let contrast = differences[column] - centeredMean;
      let term = weights[column] * contrast * contrast;
      neighborhoodEstimate += term;
      neighborhoodMagnitude += abs(term);
    }
    if (!isFiniteValue(neighborhoodEstimate)) { return; }
    estimate = addPlanarDistanceValues(estimate,
      getPlanarDistanceValue(neighborhoodEstimate, 2 * scaleExponent));
    magnitude = addPlanarDistanceValues(magnitude,
      getPlanarDistanceValue(neighborhoodMagnitude, 2 * scaleExponent));
  }
  for (var column = 0u; column < SITE_COUNT; column++) {
    if (abs(columnSums[column] - 1.0) > 0.0002) { return; }
  }
  if (estimate.significand < 0.0) {
    let roundoff = multiplyPlanarDistanceValues(magnitude,
      getPlanarDistanceValue(${LOCAL_VARIANCE_NEGATIVE_TOLERANCE}, 0));
    if (addPlanarDistanceValues(estimate, roundoff).significand < 0.0) { return; }
    estimate = getPlanarDistanceValue(0.0, 0);
  }
  if (estimate.exponent > 128) { return; }
  let restored = convertPlanarDistanceValue(estimate);
  if (isFiniteValue(restored)) {
    variance[varianceOffset] = restored;
    validity[validityOffset] = 1u;
  }`;
}

// Distance keys carry a binary exponent and the high and low words of the squared significand.
// Normalize each axis separately so a large coordinate on one axis does not mask the other axis.
const SURVEY_DISTANCE_WGSL = /* wgsl */ `
fn alignDistanceWords(words: vec2f, shift: i32) -> vec2f {
  if (shift < -110 || words.x == 0.0) { return vec2f(0.0); }
  return vec2f(ldexp(words.x, shift), ldexp(words.y, shift));
}
fn squaredAxisKey(first: f32, second: f32) -> vec3f {
  if (first == second) { return vec3f(-1024.0, 0.0, 0.0); }
  let scale = clamp(frexp(max(abs(first), abs(second))).exp, -126, 126);
  let difference = sub_fp64(vec2f(ldexp(first, -scale), 0.0),
    vec2f(ldexp(second, -scale), 0.0));
  if (difference.x == 0.0) { return vec3f(-1024.0, 0.0, 0.0); }
  let normalization = frexp(difference.x).exp;
  let words = alignDistanceWords(difference, -normalization);
  return vec3f(f32(2 * (scale + normalization)), mul_fp64(words, words));
}
fn squaredDistanceKey(first: vec2f, second: vec2f) -> vec3f {
  let horizontal = squaredAxisKey(first.x, second.x);
  let vertical = squaredAxisKey(first.y, second.y);
  let exponent = i32(max(horizontal.x, vertical.x));
  if (exponent == -1024) { return vec3f(-1024.0, 0.0, 0.0); }
  let sum = sum_fp64(alignDistanceWords(horizontal.yz, i32(horizontal.x) - exponent),
    alignDistanceWords(vertical.yz, i32(vertical.x) - exponent));
  let normalization = frexp(sum.x).exp;
  return vec3f(f32(exponent + normalization), alignDistanceWords(sum, -normalization));
}
`;

const SURVEY_CONTRAST_WGSL = /* wgsl */ `
fn scaleResponseSignificand(significand: f32, shift: i32) -> f32 {
  if (significand == 0.0 || shift < -110) { return 0.0; }
  return ldexp(significand, shift);
}
fn centeredWeightedResponse(row: u32, center: u32, scale: i32) -> f32 {
  let rowProbability = frexp(probabilities[probabilitiesOffset + row]);
  let centerProbability = frexp(probabilities[probabilitiesOffset + center]);
  let rowResponse = frexp(values[valuesOffset + row]);
  let centerResponse = frexp(values[valuesOffset + center]);
  let first = vec2f(scaleResponseSignificand(rowResponse.fract,
    rowResponse.exp - rowProbability.exp - scale), 0.0);
  let second = vec2f(scaleResponseSignificand(centerResponse.fract,
    centerResponse.exp - centerProbability.exp - scale), 0.0);
  let firstProbability = vec2f(rowProbability.fract, 0.0);
  let secondProbability = vec2f(centerProbability.fract, 0.0);
  // Equal significands admit subtraction before division even if the probabilities have
  // different binary exponents. Otherwise subtract extended-precision cross-products.
  if (firstProbability.x == secondProbability.x) {
    return div_fp64(sub_fp64(first, second), firstProbability).x;
  }
  let numerator = sub_fp64(mul_fp64(first, secondProbability),
    mul_fp64(second, firstProbability));
  return div_fp64(numerator, mul_fp64(firstProbability, secondProbability)).x;
}
`;
