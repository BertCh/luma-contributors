// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IMAGE_GEOMETRY_WORKGROUP_SIZE} from './image-geometry-kernels';
import {IMAGE_GEOMETRY_WORD_BYTES} from './image-geometry-parameters';

const HEAD_WIDTH = 64;
const KEYS_PER_TILE = 16;

/** Several queries share one staged K/V tile. Scores and softmax stay in workgroup memory. */
export function getImageGeometryTiledAttention(
  tokens: number,
  width: number,
  heads: number,
  maximumWorkgroupBytes: number
) {
  if (width / heads !== HEAD_WIDTH || tokens < KEYS_PER_TILE * 2) return undefined;
  const paddedTokens = Math.ceil(tokens / KEYS_PER_TILE) * KEYS_PER_TILE;
  const lanes = IMAGE_GEOMETRY_WORKGROUP_SIZE;
  const workgroupBytes = (queries: number) =>
    (queries * (paddedTokens + HEAD_WIDTH) + KEYS_PER_TILE * HEAD_WIDTH + lanes) *
    IMAGE_GEOMETRY_WORD_BYTES;
  const queries = [8, 4].find(count => workgroupBytes(count) <= maximumWorkgroupBytes);
  if (queries === undefined) return undefined;
  const rowLanes = lanes / queries;
  const groupCount = Math.ceil(tokens / queries) * heads;
  const keyOffsets = Array.from({length: KEYS_PER_TILE / rowLanes}, (_, key) => key * rowLanes);
  const channelOffsets = Array.from(
    {length: HEAD_WIDTH / rowLanes},
    (_, channel) => channel * rowLanes
  );
  return {
    workgroupBytes: workgroupBytes(queries),
    invocationCount: groupCount * lanes,
    workgroupSize: lanes,
    cooperative: true,
    declarations: /* wgsl */ `
const QUERY_LANES = ${rowLanes}u;
const KEY_TILE_SIZE = ${KEYS_PER_TILE}u;
const HEAD_WIDTH = ${HEAD_WIDTH}u;
const TOKEN_STRIDE = ${paddedTokens}u;
const QKV_STRIDE = ${3 * width}u;
var<workgroup> queryTile: array<f32, ${queries * HEAD_WIDTH}>;
var<workgroup> keyValueTile: array<f32, ${KEYS_PER_TILE * HEAD_WIDTH}>;
var<workgroup> scores: array<f32, ${queries * paddedTokens}>;
var<workgroup> reductions: array<f32, ${lanes}>;
`,
    body: /* wgsl */ `
if (workgroupIndex >= ${groupCount}u) { return; }
let lane = localInvocationIndex;
let queryInTile = lane / QUERY_LANES;
let channelLane = lane % QUERY_LANES;
let headBase = workgroupIndex % ${heads}u * HEAD_WIDTH;
let firstQuery = workgroupIndex / ${heads}u * ${queries}u;
let query = firstQuery + queryInTile;
let scoreBase = queryInTile * TOKEN_STRIDE;
// Contiguous lanes load contiguous head channels. Transpose K on store so the score
// lanes can read different keys of the same channel together.
for (var row = 0u; row < ${queries}u; row++) {
  var value = 0.0;
  if (firstQuery + row < ${tokens}u) {
    value = projections[projectionsOffset + (firstQuery + row) * QKV_STRIDE + headBase + lane];
  }
  queryTile[row * HEAD_WIDTH + lane] = value * inverseSqrt(${HEAD_WIDTH}.0);
}
var maximum = -3.4028234663852886e38;
for (var start = 0u; start < TOKEN_STRIDE; start += KEY_TILE_SIZE) {
  for (var key = 0u; key < KEY_TILE_SIZE; key++) {
    var value = 0.0;
    if (start + key < ${tokens}u) {
      value = projections[projectionsOffset + (start + key) * QKV_STRIDE + ${width}u + headBase + lane];
    }
    keyValueTile[lane * KEY_TILE_SIZE + key] = value;
  }
  workgroupBarrier();
  ${keyOffsets.map((_, index) => `var score${index} = 0.0;`).join('\n  ')}
  for (var channel = 0u; channel < HEAD_WIDTH; channel++) {
    let scaledQuery = queryTile[queryInTile * HEAD_WIDTH + channel];
    let keyBase = channel * KEY_TILE_SIZE + channelLane;
    ${keyOffsets.map((offset, index) => `score${index} += scaledQuery * keyValueTile[keyBase + ${offset}u];`).join('\n    ')}
  }
  ${keyOffsets
    .map(
      (offset, index) => `{
    let key = start + channelLane + ${offset}u;
    let score = select(-3.4028234663852886e38, score${index}, key < ${tokens}u);
    scores[scoreBase + key] = score;
    maximum = max(maximum, score);
  }`
    )
    .join('\n  ')}
  workgroupBarrier();
}

reductions[lane] = maximum;
workgroupBarrier();
for (var stride = QUERY_LANES / 2u; stride > 0u; stride /= 2u) {
  if (channelLane < stride) { reductions[lane] = max(reductions[lane], reductions[lane + stride]); }
  workgroupBarrier();
}
let rowMaximum = reductions[lane - channelLane];
var partial = 0.0;
for (var key = channelLane; key < TOKEN_STRIDE; key += QUERY_LANES) {
  let weight = select(0.0, exp(scores[scoreBase + key] - rowMaximum), key < ${tokens}u);
  scores[scoreBase + key] = weight;
  partial += weight;
}
workgroupBarrier();
reductions[lane] = partial;
workgroupBarrier();
for (var stride = QUERY_LANES / 2u; stride > 0u; stride /= 2u) {
  if (channelLane < stride) { reductions[lane] += reductions[lane + stride]; }
  workgroupBarrier();
}
let inverseTotal = 1.0 / reductions[lane - channelLane];
// Normalize the shared probabilities before multiplying by V. An unnormalized sum
// could overflow on large finite values even when the weighted mean is representable.
for (var key = channelLane; key < TOKEN_STRIDE; key += QUERY_LANES) {
  scores[scoreBase + key] *= inverseTotal;
}
workgroupBarrier();

// V stays channel-contiguous. Each lane owns its output channels over all the key tiles,
// so AV needs no per-channel workgroup reduction.
${channelOffsets.map((_, index) => `var output${index} = 0.0;`).join('\n')}
for (var start = 0u; start < TOKEN_STRIDE; start += KEY_TILE_SIZE) {
  for (var key = 0u; key < KEY_TILE_SIZE; key++) {
    var value = 0.0;
    if (start + key < ${tokens}u) {
      value = projections[projectionsOffset + (start + key) * QKV_STRIDE + ${2 * width}u + headBase + lane];
    }
    keyValueTile[key * HEAD_WIDTH + lane] = value;
  }
  workgroupBarrier();
  for (var key = 0u; key < KEY_TILE_SIZE; key++) {
    let weight = scores[scoreBase + start + key];
    let valueBase = key * HEAD_WIDTH + channelLane;
    ${channelOffsets.map((offset, index) => `output${index} += weight * keyValueTile[valueBase + ${offset}u];`).join('\n    ')}
  }
  workgroupBarrier();
}
if (query < ${tokens}u) {
  let base = destinationOffset + query * ${width}u + headBase + channelLane;
  ${channelOffsets.map((offset, index) => `destination[base + ${offset}u] = output${index};`).join('\n  ')}
}
`
  };
}
