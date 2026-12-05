// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_GRID_COORDINATE_WGSL,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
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
${GPU_GRID_COORDINATE_WGSL}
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
    }).getCommandNodes(graph)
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
