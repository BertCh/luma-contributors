// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {RECTANGULAR_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/rectangular-grid-coordinate';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterEmbeddingSimilarity} from '../raster-embeddings/index';
import type {TextPointingPlan} from './gpu-text-pointing';
import {TEXT_POINTING_ID} from './text-pointing-parameters';

const PATCH_OWNERSHIP_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn centerAtOrAboveEdge(numerator: u32, denominator: u32, edge: f32) -> bool {
  // Edges are clipped to [0, 16384]. The smallest center is 1 / (2 * 4096).
  let edgeBits = bitcast<u32>(edge);
  let biasedExponent = (edgeBits >> 23u) & 0xffu;
  if (biasedExponent < 114u) { return true; }
  // Compare numerator / denominator with significand * 2^(biasedExponent - 150).
  // At most 27 numerator bits plus a 36-bit shift, and 24 significand bits times
  // a denominator of at most 8192, fit in the exact unsigned word pairs.
  let significand = (edgeBits & 0x7fffffu) | 0x800000u;
  let scaledNumerator = shiftLeftUint64(vec2<u32>(0u, numerator), 150u - biasedExponent);
  let scaledEdge = multiplyUint32Wide(significand, denominator);
  return isLessOrEqualUint64(scaledEdge, scaledNumerator);
}
`;

const TRANSFORMED_PATCH_OWNERSHIP_WGSL = /* wgsl */ `
${ANALYSIS_GRID_COORDINATE_WGSL}
${RECTANGULAR_GRID_COORDINATE_WGSL}

fn centerAtOrAboveMappedEdge(
  numerator: u32, denominator: u32, scale: f32, offset: f32, edge: f32
) -> bool {
  // The shared exact predicate accumulates the three signed products. This is
  // scale*numerator + offset*denominator - edge*denominator >= 0.
  return isAtOrAboveWideGridEdge(
    vec3u(bitcast<u32>(scale), bitcast<u32>(offset), bitcast<u32>(edge) ^ 0x80000000u),
    vec3u(numerator, denominator, denominator)
  );
}
`;

type MappedTensor = Extract<TextPointingPlan['query'], {kind: 'dinov2'}>['mappedTensor'];

function createDirectionValidityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  vectors: GraphDataView<'float32'>,
  embeddingWidth: number,
  validity: GraphDataView<'uint32'>,
  evidence?: GraphDataView<'uint32'>,
  exactCertificate = false,
  mappedTensor?: MappedTensor
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: TEXT_POINTING_ID,
    invocationCount: validity.length,
    bindings: [
      binding('vectors', vectors),
      ...(evidence ? [binding('evidence', evidence)] : []),
      ...(mappedTensor ? [binding('mapping', mappedTensor.parameters)] : []),
      binding('validity', validity, 'read_write')
    ],
    declarations:
      IS_FINITE_VALUE_WGSL +
      (mappedTensor
        ? /* wgsl */ `
fn patchMappingValid() -> bool {
  let scaleX = mapping[mappingOffset];
  let scaleY = mapping[mappingOffset + 1u];
  let lower = vec2f(mapping[mappingOffset + 4u], mapping[mappingOffset + 5u]);
  let upper = vec2f(mapping[mappingOffset + 6u], mapping[mappingOffset + 7u]);
  return isFiniteValue(scaleX) && scaleX >= 0x1p-126 &&
    isFiniteValue(scaleY) && scaleY >= 0x1p-126 &&
    isFiniteValue(mapping[mappingOffset + 2u]) && isFiniteValue(mapping[mappingOffset + 3u]) &&
    isFiniteValue(lower.x) && isFiniteValue(lower.y) && isFiniteValue(upper.x) && isFiniteValue(upper.y) &&
    all(lower >= vec2f(0.0)) && all(upper <= vec2f(${mappedTensor.width}.0, ${mappedTensor.height}.0)) &&
    all(lower < upper) && all(lower == floor(lower)) && all(upper == floor(upper));
}
`
        : ''),
    // The delegated cosine defines zero-vector similarities. Pointing requires a direction.
    body: /* wgsl */ `
let first = vectorsOffset + index * ${embeddingWidth}u;
var scale = 0.0;
var finite = true;
for (var channel = 0u; channel < ${embeddingWidth}u; channel++) {
  let value = vectors[first + channel];
  finite = finite && isFiniteValue(value);
  scale = max(scale, abs(value));
}
validity[validityOffset + index] = u32(finite && scale > 0.0
  ${mappedTensor ? '&& patchMappingValid()' : ''}
  ${evidence ? `&& evidence[evidenceOffset + index] ${exactCertificate ? '== 1u' : '!= 0u'}` : ''});
`
  });
}

export function createTextPointingExemplarNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TextPointingPlan,
  query: Extract<TextPointingPlan['query'], {kind: 'dinov2'}>,
  boxes: GraphDataView<'float32x4'>
) {
  const {id, capacity, width, height} = plan;
  const {
    patchCount,
    patchColumns,
    patchRows,
    embeddingWidth,
    patchEmbeddings,
    patchValidity,
    exemplarEmbedding,
    exemplarComplete,
    mappedTensor
  } = query;
  const scratchId = `${id}-internal`;
  const queryComplete = createContributorTransientView(
    graph,
    `${scratchId}-exemplar-valid`,
    'uint32',
    1
  );
  const eligiblePatches = createContributorTransientView(
    graph,
    `${scratchId}-patch-valid`,
    'uint32',
    patchCount
  );
  const patchScores = createContributorTransientView(
    graph,
    `${scratchId}-patch-scores`,
    'float32',
    patchCount
  );
  const scores = createContributorTransientView(
    graph,
    `${scratchId}-exemplar-box-keys`,
    'uint32',
    capacity
  );
  const nodes = [
    createDirectionValidityNode(
      graph,
      `${id}-exemplar-validity`,
      exemplarEmbedding,
      embeddingWidth,
      queryComplete,
      exemplarComplete,
      true,
      mappedTensor
    ),
    createDirectionValidityNode(
      graph,
      `${id}-patch-validity`,
      patchEmbeddings,
      embeddingWidth,
      eligiblePatches,
      patchValidity
    ),
    ...new GPURasterEmbeddingSimilarity({
      id: `${scratchId}-patch-cosines`,
      pixelCount: patchCount,
      dimensions: embeddingWidth,
      vectors: patchEmbeddings,
      mask: eligiblePatches,
      queryCount: 1,
      queries: exemplarEmbedding,
      metric: 'cosine',
      output: {similarity: patchScores}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-recover-cancelled-cosine`,
      operation: TEXT_POINTING_ID,
      invocationCount: patchCount,
      bindings: [
        binding('exemplar', exemplarEmbedding),
        binding('patches', patchEmbeddings),
        binding('queryComplete', queryComplete),
        binding('scores', patchScores, 'read_write')
      ],
      declarations:
        IS_FINITE_VALUE_WGSL + UINT64_WGSL + getExactFloat32ProductWGSL(18) + SCALED_QUOTIENT_WGSL,
      body: /* wgsl */ `
// Cauchy-Schwarz bounds the sum of absolute dot terms by the product of the norms.
// With float32 unit roundoff u, the n additions contribute gamma(n), and scaled
// division, product and norm rounding add fixed and n-dependent error. At widths
// up to 1024, 8*(n+8)*u covers these errors with headroom for relaxed division.
let destination = scoresOffset + index;
let score = scores[destination];
let signUncertainty = f32(${embeddingWidth + 8}u) * ${2 ** -21};
if (queryComplete[queryCompleteOffset] != 1u || !isFiniteValue(score) ||
    abs(score) > signUncertainty) { return; }
let first = patchesOffset + index * ${embeddingWidth}u;
var exemplarScale = 0.0;
var patchScale = 0.0;
// At most 1024 finite float32 products have total magnitude below 2^266.
// With units of 2^-298, 18 words hold the signed dot without overflow.
var product: array<u32, 18>;
for (var band = 0u; band < ${embeddingWidth}u; band++) {
  let left = exemplar[exemplarOffset + band];
  let right = patches[first + band];
  exemplarScale = max(exemplarScale, abs(left));
  patchScale = max(patchScale, abs(right));
  addExactFloat32Product(&product, bitcast<u32>(left), bitcast<u32>(right), 1u, false);
}
let negative = (product[17] & 0x80000000u) != 0u;
var carry = u32(negative);
var leadingWord = 0u;
for (var word = 0u; word < 18u; word++) {
  let bits = select(product[word], ~product[word], negative);
  let magnitude = bits + carry;
  carry = u32(magnitude < bits);
  product[word] = magnitude;
  if (magnitude != 0u) { leadingWord = word + 1u; }
}
if (leadingWord == 0u) {
  if (score != 0.0) { scores[destination] = 0.0; }
  return;
}
// Keep delegated magnitudes when their nonzero sign already agrees with the exact dot.
if (score != 0.0 && (score < 0.0) == negative) { return; }
var exemplarLength = 0.0;
var patchLength = 0.0;
for (var band = 0u; band < ${embeddingWidth}u; band++) {
  let left = getScaledQuotient(exemplar[exemplarOffset + band], exemplarScale, 1.0, 0);
  let right = getScaledQuotient(patches[first + band], patchScale, 1.0, 0);
  exemplarLength += left * left;
  patchLength += right * right;
}
let high = leadingWord - 1u;
let low = select(0u, product[max(high, 1u) - 1u], high > 0u);
let mantissa = f32(product[high]) + f32(low) * 2.3283064365386963e-10;
let scaledDot = getScaledQuotient(mantissa, exemplarScale, patchScale, i32(32u * high) - 298);
let cosine = scaledDot / sqrt(exemplarLength * patchLength);
// Keep a negative sign observable at a zero cutoff even if conversion flushes the magnitude.
scores[destination] = select(cosine, -max(cosine, 1.1754943508222875e-38), negative);
`
    })
  ];
  if (capacity > 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-initialize-exemplar-box-keys`,
        operation: TEXT_POINTING_ID,
        view: scores,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-exemplar-patches-in-boxes`,
        operation: TEXT_POINTING_ID,
        invocationCount: capacity * patchCount,
        bindings: [
          binding('boxes', boxes),
          binding('patchScores', patchScores),
          ...(mappedTensor
            ? [binding('mapping', mappedTensor.parameters), binding('queryComplete', queryComplete)]
            : []),
          binding('keys', scores, 'atomic')
        ],
        declarations:
          IS_FINITE_VALUE_WGSL +
          GET_ORDERED_KEY_WGSL +
          (mappedTensor ? TRANSFORMED_PATCH_OWNERSHIP_WGSL : PATCH_OWNERSHIP_WGSL),
        body: /* wgsl */ `
let boxRow = index / ${patchCount}u;
let patchIndex = index % ${patchCount}u;
let score = patchScores[patchScoresOffset + patchIndex];
if (!isFiniteValue(score)) { return; }
let column = patchIndex % ${patchColumns}u;
let row = patchIndex / ${patchColumns}u;
let numeratorX = (2u * column + 1u) * ${mappedTensor?.width ?? width}u;
let numeratorY = (2u * row + 1u) * ${mappedTensor?.height ?? height}u;
let firstWord = boxesOffset + 4u * boxRow;
${
  mappedTensor
    ? /* wgsl */ `
if (queryComplete[queryCompleteOffset] != 1u) { return; }
let denominatorX = ${2 * patchColumns}u;
let denominatorY = ${2 * patchRows}u;
if (numeratorX < u32(mapping[mappingOffset + 4u]) * denominatorX ||
    numeratorY < u32(mapping[mappingOffset + 5u]) * denominatorY ||
    numeratorX >= u32(mapping[mappingOffset + 6u]) * denominatorX ||
    numeratorY >= u32(mapping[mappingOffset + 7u]) * denominatorY) { return; }
let scaleX = mapping[mappingOffset];
let scaleY = mapping[mappingOffset + 1u];
let offsetX = mapping[mappingOffset + 2u];
let offsetY = mapping[mappingOffset + 3u];
let inside = centerAtOrAboveMappedEdge(numeratorX, denominatorX, scaleX, offsetX, boxes[firstWord]) &&
  centerAtOrAboveMappedEdge(numeratorY, denominatorY, scaleY, offsetY, boxes[firstWord + 1u]) &&
  !centerAtOrAboveMappedEdge(numeratorX, denominatorX, scaleX, offsetX, boxes[firstWord + 2u]) &&
  !centerAtOrAboveMappedEdge(numeratorY, denominatorY, scaleY, offsetY, boxes[firstWord + 3u]);
`
    : /* wgsl */ `
let inside = centerAtOrAboveEdge(numeratorX, ${2 * patchColumns}u, boxes[firstWord]) &&
    centerAtOrAboveEdge(numeratorY, ${2 * patchRows}u, boxes[firstWord + 1u]) &&
    !centerAtOrAboveEdge(numeratorX, ${2 * patchColumns}u, boxes[firstWord + 2u]) &&
    !centerAtOrAboveEdge(numeratorY, ${2 * patchRows}u, boxes[firstWord + 3u]);
`
}
if (inside) {
  atomicMax(&keys[keysOffset + boxRow], getOrderedKey(clamp(score, -1.0, 1.0)));
}
`
      })
    );
  }
  return {nodes, scores, queryComplete};
}
