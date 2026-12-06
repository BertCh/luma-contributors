// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createContributorTransientView} from '../kernels/contributor-transient-view';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {getDecodeAttentionSumWGSL} from './decode/decode-attention-sum-wgsl';
import {
  ATTENTION_SUMMARY_WORDS,
  ATTENTION_VALUE_RANGE_WGSL,
  getNeuralAttentionMergeShader
} from './neural-attention-merge-wgsl';
import {
  type neuralBinding,
  neuralElementCount,
  NEURAL_WORKGROUP_SIZE,
  type NeuralFloatView
} from './neural-kernel';

/** Bounds the key loop per tile; longer rows use a fixed binary tree of tile summaries. */
const ATTENTION_MAXIMUM_TILE_KEYS = 16;
/** WebGPU charges each workgroup variable rounded separately to this byte alignment. */
const WORKGROUP_VARIABLE_ALIGNMENT = 16;
const DOT_PARTIAL_BYTES = 12; // f32 significand, i32 exponent, u32 invalid flag.

function alignedWorkgroupBytes(bytes: number) {
  return Math.ceil(bytes / WORKGROUP_VARIABLE_ALIGNMENT) * WORKGROUP_VARIABLE_ALIGNMENT;
}

function summaryWorkgroupBytes(keys: number) {
  return (
    alignedWorkgroupBytes(NEURAL_WORKGROUP_SIZE * DOT_PARTIAL_BYTES) +
    alignedWorkgroupBytes(8 * keys) + // scores and inclusion flags
    alignedWorkgroupBytes(4 * keys) + // probabilities
    alignedWorkgroupBytes(16) // four-word tile state
  );
}

export function selectNeuralAttentionTile(
  queryWidth: number,
  valueWidth: number,
  keyCount: number,
  storageByteLimit: number
) {
  // A single cached key offers no reuse across scores. Use the channel-striped path if
  // a larger cache cannot fit, including when either individual row exceeds workgroup memory.
  for (let keys = Math.min(keyCount, ATTENTION_MAXIMUM_TILE_KEYS); keys >= 2; keys--) {
    const bytes =
      summaryWorkgroupBytes(keys) +
      alignedWorkgroupBytes(keys * queryWidth * 4) +
      alignedWorkgroupBytes(keys * valueWidth * 4);
    if (bytes <= storageByteLimit) return {keys, cached: true, bytes};
  }
  const keys = Math.min(keyCount, ATTENTION_MAXIMUM_TILE_KEYS);
  return {keys, cached: false, bytes: summaryWorkgroupBytes(keys)};
}

type NeuralAttentionPlan = {
  batchSize: number;
  headCount: number;
  queryCount: number;
  keyCount: number;
  queryWidth: number;
  valueWidth: number;
  maskStrides?: readonly number[];
  parameters: boolean;
  rotary?: {declarations: string; positionCount: number};
  /** Pre-rotated queries and keys that require matching prefill and decode arithmetic. */
  recoverCancelledDot?: boolean;
};

export function planNeuralAttention(id: string, device: Device, plan: NeuralAttentionPlan) {
  validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
  const {batchSize, headCount, queryCount, keyCount, queryWidth, valueWidth} = plan;
  const queryRows = batchSize * headCount * queryCount;
  const tile = selectNeuralAttentionTile(
    queryWidth,
    valueWidth,
    keyCount,
    device.limits.maxComputeWorkgroupStorageSize
  );
  const tileCount = Math.ceil(keyCount / tile.keys);
  const mergePasses = Math.ceil(Math.log2(tileCount));
  validateCommandNodeBudget(id, 3 + mergePasses);
  const invocationCount = neuralElementCount(
    id,
    'attention tile dispatch invocation count',
    queryRows,
    tileCount,
    NEURAL_WORKGROUP_SIZE
  );
  const leadingScratch =
    tileCount > 1
      ? neuralElementCount(
          id,
          'attention summary element count',
          queryRows,
          tileCount,
          valueWidth + ATTENTION_SUMMARY_WORDS
        )
      : 0;
  if (leadingScratch > 0) {
    const scratchBytes = leadingScratch * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      'attention summary scratch',
      scratchBytes,
      'reduce query rows, keys or valueWidth'
    );
    validateMaximumCount(
      id,
      'attention summary scratch byteLength',
      scratchBytes,
      device.limits.maxBufferSize
    );
  }
  return {
    tile,
    tileCount,
    mergePasses,
    queryRows,
    leadingScratch,
    invocationCount: Math.max(
      invocationCount,
      mergePasses > 1
        ? queryRows * Math.ceil(tileCount / 2) * (valueWidth + ATTENTION_SUMMARY_WORDS)
        : 0
    )
  };
}

export function getNeuralAttentionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: NeuralAttentionPlan,
  layout: ReturnType<typeof planNeuralAttention>,
  bindings: readonly ReturnType<typeof neuralBinding>[],
  output: NeuralFloatView
) {
  const {tile, tileCount, queryRows, leadingScratch} = layout;
  const summaryWidth = plan.valueWidth + ATTENTION_SUMMARY_WORDS;
  const first =
    tileCount > 1
      ? createContributorTransientView(graph, `${id}-summary-even`, 'float32', leadingScratch)
      : output;
  const second =
    tileCount > 2
      ? createContributorTransientView(
          graph,
          `${id}-summary-odd`,
          'float32',
          queryRows * Math.ceil(tileCount / 2) * summaryWidth
        )
      : undefined;
  const nodes = [
    createWGSLKernelNode(graph, {
      ...getNeuralAttentionTileShader(plan, tile, tileCount, queryRows),
      id: `${id}-compute`,
      operation: id,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      bindings: [...bindings, getWGSLKernelBinding('destination', first, 'read_write')]
    })
  ];
  let current = first;
  for (
    let remaining = tileCount, pass = 0;
    remaining > 1;
    remaining = Math.ceil(remaining / 2), pass++
  ) {
    const final = remaining === 2;
    const destination = final ? output : current === first ? second! : first;
    const merge = getNeuralAttentionMergeShader(queryRows, plan.valueWidth, remaining, final);
    nodes.push(
      createWGSLKernelNode(graph, {
        ...merge,
        id: `${id}-merge-${pass}`,
        operation: id,
        variant: 'fixed-order-summary-merge',
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL + merge.declarations,
        bindings: [
          getWGSLKernelBinding('summaries', current),
          getWGSLKernelBinding('destination', destination, 'read_write')
        ]
      })
    );
    current = destination;
  }
  return nodes;
}

function getNeuralAttentionTileShader(
  plan: NeuralAttentionPlan,
  tile: ReturnType<typeof selectNeuralAttentionTile>,
  tileCount: number,
  queryRows: number
) {
  const {headCount, queryCount, keyCount, queryWidth, valueWidth, maskStrides, parameters, rotary} =
    plan;
  // Decode and its prefill path pack product sign flags and the peak exponent
  // into the validity word. The invalid sentinel propagates through the merge.
  const recoverCancelledDot = plan.recoverCancelledDot;
  const {keys, cached} = tile;
  const lanesPerKey = NEURAL_WORKGROUP_SIZE / 2 ** Math.ceil(Math.log2(keys));
  const groupCount = queryRows * tileCount;
  const [batchStride, headStride, queryStride, keyStride] = maskStrides ?? [];
  const outputStride = tileCount > 1 ? valueWidth + ATTENTION_SUMMARY_WORDS : valueWidth;
  const queryValue = rotary
    ? 'rotate_query(queryBase, channel, queryRow + queryPositionOffset)'
    : 'query[queryOffset + queryBase + channel]';
  const keyValue = rotary
    ? 'rotate_key(keyBase, channel, keyRow + keyPositionOffset)'
    : 'key[keyOffset + keyBase + channel]';
  const loadValue = cached
    ? `valueTile[slot * ${valueWidth}u + channel]`
    : `inputValues[inputValuesOffset + ((headBatch * ${keyCount}u + keyStart + slot) * ${valueWidth}u) + channel]`;

  return {
    invocationCount: groupCount * NEURAL_WORKGROUP_SIZE,
    guardIndex: false,
    variant: `${cached ? 'cached' : 'channel-tiled'}-softmax-${keys}`,
    declarations: `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
${ATTENTION_VALUE_RANGE_WGSL}
${rotary?.declarations ?? ''}
${
  recoverCancelledDot
    ? getDecodeAttentionSumWGSL(
        queryWidth,
        NEURAL_WORKGROUP_SIZE / ATTENTION_MAXIMUM_TILE_KEYS,
        NEURAL_WORKGROUP_SIZE
      )
    : ''
}
const EXCLUDED_SCORE: u32 = 0xff800000u;
struct DotPartial { value: PlanarDistanceValue, invalid: u32 }
var<workgroup> partials: array<DotPartial, ${NEURAL_WORKGROUP_SIZE}>;
var<workgroup> tileScores: array<vec2u, ${keys}>;
var<workgroup> probabilities: array<f32, ${keys}>;
var<workgroup> summary: vec4f;
${
  cached
    ? `var<workgroup> keyTile: array<f32, ${keys * queryWidth}>;
var<workgroup> valueTile: array<f32, ${keys * valueWidth}>;`
    : ''
}
`,
    body: `
  if (workgroupIndex >= ${groupCount}u) { return; }
  let lane = localInvocationIndex;
  let outputRow = workgroupIndex / ${tileCount}u;
  let headBatch = outputRow / ${queryCount}u;
  let queryRow = outputRow % ${queryCount}u;
  let keyStart = (workgroupIndex % ${tileCount}u) * ${keys}u;
  let tileLength = min(${keys}u, ${keyCount}u - keyStart);
  let defaultScale = inverseSqrt(f32(${queryWidth}u));
  ${
    parameters
      ? `let scaleWord = parameters[parametersOffset];
  let scale = select(bitcast<f32>(scaleWord), defaultScale, scaleWord == 0u);`
      : 'let scale = defaultScale;'
  }
  ${
    rotary
      ? `let queryPositionOffset = ${parameters ? 'parameters[parametersOffset + 1u]' : '0u'};
  let keyPositionOffset = ${parameters ? 'parameters[parametersOffset + 2u]' : '0u'};
  let validPositions = queryPositionOffset <= ${rotary.positionCount - queryCount}u &&
    keyPositionOffset <= ${rotary.positionCount - keyCount}u;`
      : 'let validPositions = true;'
  }
  let validParameters = validPositions && isFiniteValue(scale) && scale >= 0x1p-126f;
  let queryBase = outputRow * ${queryWidth}u;
  ${
    cached
      ? `for (var word = lane; word < tileLength * ${queryWidth}u; word += ${NEURAL_WORKGROUP_SIZE}u) {
    let keyRow = keyStart + word / ${queryWidth}u;
    let channel = word % ${queryWidth}u;
    let keyBase = (headBatch * ${keyCount}u + keyRow) * ${queryWidth}u;
    if (validPositions) { keyTile[word] = ${keyValue}; }
  }
  for (var word = lane; word < tileLength * ${valueWidth}u; word += ${NEURAL_WORKGROUP_SIZE}u) {
    let keyRow = keyStart + word / ${valueWidth}u;
    let channel = word % ${valueWidth}u;
    valueTile[word] = inputValues[inputValuesOffset + (headBatch * ${keyCount}u + keyRow) * ${valueWidth}u + channel];
  }
  workgroupBarrier();`
      : ''
  }

  let localKey = lane / ${lanesPerKey}u;
  let channelLane = lane % ${lanesPerKey}u;
  let keyRow = keyStart + localKey;
  var adjustment = 0.0;
  ${
    maskStrides
      ? `if (localKey < tileLength) {
    let maskIndex = (headBatch / ${headCount}u) * ${batchStride}u + (headBatch % ${headCount}u) * ${headStride}u +
      queryRow * ${queryStride}u + keyRow * ${keyStride}u;
    adjustment = mask[maskOffset + maskIndex];
  }`
      : ''
  }
  let included = localKey < tileLength && bitcast<u32>(adjustment) != EXCLUDED_SCORE;
  var accumulator = PlanarDistanceValue(0.0, 0);
  var invalid = 0u;
  if (included && validParameters) {
    ${cached ? '' : `let keyBase = (headBatch * ${keyCount}u + keyRow) * ${queryWidth}u;`}
    for (var channel = channelLane; channel < ${queryWidth}u; channel += ${lanesPerKey}u) {
      let querySample = ${queryValue};
      let keySample = ${cached ? `keyTile[localKey * ${queryWidth}u + channel]` : keyValue};
      if (isFiniteValue(querySample) && isFiniteValue(keySample)) {
        let product = multiplyPlanarDistanceValues(getPlanarDistanceValue(querySample, 0), getPlanarDistanceValue(keySample, 0));
        ${
          recoverCancelledDot
            ? 'invalid = mergeDecodeDotFlags(invalid, getDecodeProductFlags(product));'
            : ''
        }
        accumulator = addPlanarDistanceValues(accumulator, product);
      } else {
        invalid = ${recoverCancelledDot ? 'DECODE_DOT_INVALID' : '1u'};
      }
    }
  }
  partials[lane] = DotPartial(accumulator, invalid);
  workgroupBarrier();
  for (var distance = ${lanesPerKey / 2 >= 1 ? lanesPerKey / 2 : 0}u; distance > 0u; distance >>= 1u) {
    if (channelLane < distance) {
      let first = partials[lane];
      let second = partials[lane + distance];
      partials[lane] = DotPartial(addPlanarDistanceValues(first.value, second.value), ${recoverCancelledDot ? 'mergeDecodeDotFlags(first.invalid, second.invalid)' : 'first.invalid | second.invalid'});
    }
    workgroupBarrier();
  }
  if (channelLane == 0u && localKey < tileLength) {
    var score = 0.0;
    var status = 0u;
    if (included && validParameters) {
      status = 2u;
      if (partials[lane].invalid ${recoverCancelledDot ? '!= DECODE_DOT_INVALID' : '== 0u'} && isFiniteValue(adjustment)) {
        ${
          recoverCancelledDot
            ? `let dotValue = recoverDecodeDot(partials[lane].value, partials[lane].invalid, scale,
          queryBase, (headBatch * ${keyCount}u + keyRow) * ${queryWidth}u);`
            : ''
        }
        let scaled = multiplyPlanarDistanceValues(${recoverCancelledDot ? 'dotValue' : 'partials[lane].value'}, getPlanarDistanceValue(scale, 0));
        // The finite mask term cancels when it is the same for every key in the row.
        let adjusted = ${keyStride ? 'addPlanarDistanceValues(scaled, getPlanarDistanceValue(adjustment, 0))' : 'scaled'};
        if (adjusted.exponent <= 128) {
          score = convertPlanarDistanceValue(adjusted);
          if (isFiniteValue(score)) { status = 1u; }
        }
      }
    }
    tileScores[localKey] = vec2u(bitcast<u32>(score), status);
  }
  workgroupBarrier();
  let destinationBase = destinationOffset + workgroupIndex * ${outputStride}u;
  if (lane == 0u) {
    var maximum = 0.0;
    var found = false;
    var failed = !validParameters;
    for (var slot = 0u; slot < tileLength; slot++) {
      let score = tileScores[slot];
      if (score.y == 2u) { failed = true; }
      if (score.y == 1u) {
        let logit = bitcast<f32>(score.x);
        if (!found || logit > maximum) { maximum = logit; }
        found = true;
      }
    }
    for (var slot = 0u; slot < tileLength; slot++) {
      let score = tileScores[slot];
      var weight = PlanarDistanceValue(0.0, 0);
      if (score.y == 1u) { weight = relativeWeight(bitcast<f32>(score.x), maximum); }
      probabilities[slot] = attentionWeightMass(weight);
      tileScores[slot] = vec2u(bitcast<u32>(weight.significand), bitcast<u32>(weight.exponent));
    }
    // Small probability masses can join each other before encountering the maximum
    // weight of one. Keep the decomposed weights for the numerator.
    for (var stride = 1u; stride < tileLength; stride *= 2u) {
      for (var slot = 0u; slot + stride < tileLength; slot += stride * 2u) {
        probabilities[slot] += probabilities[slot + stride];
      }
    }
    let mass = probabilities[0];
    summary = vec4f(maximum, mass, select(0.0, 1.0, failed), 0.0);
    ${
      tileCount > 1
        ? `destination[destinationBase] = maximum;
    destination[destinationBase + 1u] = mass;
    destination[destinationBase + 2u] = summary.z;`
        : ''
    }
  }
  workgroupBarrier();
  for (var channel = lane; channel < ${valueWidth}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    var result = 0.0;
    if (summary.z != 0.0) {
      result = getNaN();
    } else if (summary.y > 0.0) {
      var magnitude = 0.0;
      var finiteValues = true;
      var weighted = PlanarDistanceValue(0.0, 0);
      for (var slot = 0u; slot < tileLength; slot++) {
        let bits = tileScores[slot];
        let weight = PlanarDistanceValue(bitcast<f32>(bits.x), bitcast<i32>(bits.y));
        if (weight.significand > 0.0) {
          let value = ${loadValue};
          if (isFiniteValue(value)) {
            magnitude = max(magnitude, abs(value));
            let contribution = multiplyPlanarDistanceValues(weight, getPlanarDistanceValue(value, 0));
            weighted = addPlanarDistanceValues(weighted, contribution);
          } else if (attentionWeightMass(weight) > 0.0) {
            finiteValues = false;
          }
        }
      }
      if (finiteValues) {
        result = normalizeAttentionValue(weighted, summary.y, magnitude);
      } else {
        result = getNaN();
      }
    }
    destination[destinationBase + ${tileCount > 1 ? ATTENTION_SUMMARY_WORDS : 0}u + channel] = result;
  }
`
  };
}
