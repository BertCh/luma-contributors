// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUInstanceDeduplicationBoxProps} from './gpu-instance-deduplication';
import {MAXIMUM_DEDUPLICATION_BOX_COORDINATE} from './instance-deduplication-layout';
import {MINIMUM_NORMAL_FLOAT32} from './instance-deduplication-parameters';

const OPERATION = 'GPUInstanceDeduplication';

const BOX_WGSL = /* wgsl */ `
fn readBoxWords(row: u32) -> vec4<u32> {
  let offset = boxesOffset + row * 4u;
  return vec4<u32>(boxes[offset], boxes[offset + 1u], boxes[offset + 2u], boxes[offset + 3u]);
}

fn readBox(row: u32) -> vec4<f32> {
  return bitcast<vec4<f32>>(readBoxWords(row));
}

fn rectangleArea(span: vec2<f32>) -> f32 {
  let positiveSpan = max(span, vec2<f32>(0.0));
  return positiveSpan.x * positiveSpan.y;
}

fn boxAreaScale(leftSpan: vec2<f32>, rightSpan: vec2<f32>) -> f32 {
  let maximumArea = max(rectangleArea(leftSpan), rectangleArea(rightSpan));
  // A common power of two on both axes preserves the ratio. Cap the span shift at 63
  // (spans are at most 2^61) and reserve exponent headroom to sum the scaled areas.
  return ldexp(1.0, min(63, (125 - frexp(maximumArea).exp) / 2));
}

fn boxIntersectionOverUnion(left: vec4<f32>, right: vec4<f32>) -> f32 {
  let leftSpan = left.zw - left.xy;
  let rightSpan = right.zw - right.xy;
  let scale = boxAreaScale(leftSpan, rightSpan);
  // Scale before subtracting the overlap endpoints so a narrow span can also survive flushing.
  let intersection = rectangleArea(min(left.zw, right.zw) * scale - max(left.xy, right.xy) * scale);
  let unionArea = rectangleArea(leftSpan * scale) + rectangleArea(rightSpan * scale) - intersection;
  return min(1.0, intersection / unionArea);
}
`;

const HARD_CUTOFF_WGSL = /* wgsl */ `
fn preciseBoxArea(lower: vec2<f32>, upper: vec2<f32>) -> vec2<f32> {
  let width = sub_fp64(vec2f(upper.x, 0.0), vec2f(lower.x, 0.0));
  let height = sub_fp64(vec2f(upper.y, 0.0), vec2f(lower.y, 0.0));
  return mul_fp64(width, height);
}

fn exceedsBoxCutoff(left: vec4<f32>, right: vec4<f32>, threshold: f32) -> bool {
  if (threshold == 1.0) { return false; }
  let lower = max(left.xy, right.xy);
  let upper = min(left.zw, right.zw);
  if (any(upper <= lower)) { return false; }
  if (threshold == 0.0) { return true; }
  let overlap = boxIntersectionOverUnion(left, right);
  // Only revisit close decisions. Subtracting endpoints, multiplying spans,
  // forming the union and dividing can each round near a strict cutoff.
  let comparisonBand = threshold * ${getWGSLFloatLiteral(8 * 2 ** -23)};
  if (abs(overlap - threshold) > comparisonBand) {
    return overlap > threshold;
  }
  let scale = boxAreaScale(left.zw - left.xy, right.zw - right.xy);
  let intersection = preciseBoxArea(lower * scale, upper * scale);
  let leftArea = preciseBoxArea(left.xy * scale, left.zw * scale);
  let rightArea = preciseBoxArea(right.xy * scale, right.zw * scale);
  let unionArea = sub_fp64(sum_fp64(leftArea, rightArea), intersection);
  let difference = sub_fp64(intersection, mul_fp64(vec2f(threshold, 0.0), unionArea));
  return difference.x > 0.0;
}
`;

const GAUSSIAN_DECAY_WGSL = /* wgsl */ `
fn decayGaussianScore(score: f32, overlap: f32, sigma: f32) -> f32 {
  if (score == 0.0 || sigma > ${getWGSLFloatLiteral(2 ** 126)}) { return score; }
  // Divide first so a subnormal overlap squared cannot erase a representable penalty.
  let decay = (overlap / sigma) * overlap;
  if (decay <= 80.0) { return score * exp(-decay); }
  // In this range exp(-decay) can underflow while the scaled score is still normal.
  if (score < ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)}) { return 0.0; }
  return exp(log(score) - decay);
}
`;

export function getInstanceDeduplicationBoxNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUInstanceDeduplicationBoxProps
): GPUCommandNode<Parameters>[] {
  const count = props.boxes.length;
  const capacity = props.output.ids.length;
  const suppression = props.suppression ?? 'hard';
  const hard = suppression === 'hard';
  const wordCount = Math.ceil(count / 32);
  const boxesBinding = {...binding('boxes', props.boxes), type: 'u32' as const};
  const control = createTransientView(graph, `${id}-control`, 'uint32', 3);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const validityDeclaration =
    IS_FINITE_VALUE_WGSL +
    /* wgsl */ `
fn parametersValid() -> bool {
  ${
    suppression === 'gaussian'
      ? `let sigma = parameters[parametersOffset + 2u];
  if (!isFiniteValue(sigma) || sigma < ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)}) { return false; }`
      : `let threshold = parameters[parametersOffset];
  if (!isFiniteValue(threshold) || threshold < 0.0 || threshold > 1.0) { return false; }`
  }
  ${
    hard
      ? ''
      : `let scoreFloor = parameters[parametersOffset + 1u];
  if (!isFiniteValue(scoreFloor) || scoreFloor < 0.0) { return false; }`
  }
  return true;
}`;

  if (count === 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-empty-boxes`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          binding('parameters', props.parameters),
          binding('control', control, 'read_write')
        ],
        declarations: validityDeclaration,
        body: `control[controlOffset] = 0u;
control[controlOffset + 1u] = 0u;
control[controlOffset + 2u] = u32(parametersValid());`
      })
    );
  } else {
    const keys = createTransientView(graph, `${id}-keys`, 'uint32', count);
    const rows = hard ? createTransientView(graph, `${id}-rows`, 'uint32', count) : undefined;
    const orderedKeys = hard
      ? createTransientView(graph, `${id}-ordered-keys`, 'uint32', count)
      : keys;
    const orderedRows = hard
      ? createTransientView(graph, `${id}-ordered-rows`, 'uint32', count)
      : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-box-order-keys`,
        operation: OPERATION,
        invocationCount: count,
        bindings: [
          boxesBinding,
          binding('inputScores', props.scores),
          ...(props.classAgnostic ? [] : [binding('classIds', props.classIds)]),
          binding('keys', keys, 'read_write'),
          ...(rows ? [binding('rows', rows, 'read_write')] : [])
        ],
        declarations: BOX_WGSL + IS_FINITE_VALUE_WGSL + GET_ORDERED_KEY_WGSL,
        body: `let score = inputScores[inputScoresOffset + index];
let boxWords = readBoxWords(index);
let coordinateWord = boxWords & vec4<u32>(0x7fffffffu);
let subnormal = (coordinateWord - vec4<u32>(1u)) < vec4<u32>(0x007fffffu);
let limit = bitcast<u32>(${getWGSLFloatLiteral(MAXIMUM_DEDUPLICATION_BOX_COORDINATE)});
var key = 0xffffffffu;
if (isFiniteValue(score)${hard ? '' : ' && score >= 0.0'}
    ${props.classAgnostic ? '' : '&& classIds[classIdsOffset + index] != 0xffffffffu'} && !any(subnormal) && all(coordinateWord <= vec4<u32>(limit))) {
  let box = bitcast<vec4<f32>>(boxWords);
  let span = box.zw - box.xy;
  let minimumNormal = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};
  if (all(span >= vec2<f32>(minimumNormal)) && rectangleArea(span) >= minimumNormal) {
    // Canonicalize the sign of zero before ordering numerically equal scores by input row.
    let canonicalScore = select(score, 0.0, (bitcast<u32>(score) & 0x7fffffffu) == 0u);
    key = ~getOrderedKey(canonicalScore);
  }
}
keys[keysOffset + index] = key;
${rows ? 'rows[rowsOffset + index] = index;' : ''}`
      })
    );
    if (rows && orderedRows) {
      nodes.push(
        ...new GPUSort({
          id: `${id}-score-sort`,
          keys,
          values: rows,
          outputKeys: orderedKeys,
          outputValues: orderedRows,
          algorithm: 'bitonic'
        }).getCommandNodes(graph)
      );
    }

    const matrix = createTransientView(
      graph,
      `${id}-pair-matrix`,
      hard ? 'uint32' : 'float32',
      count * (hard ? wordCount : count)
    );
    const classBinding = props.classAgnostic ? [] : [binding('classIds', props.classIds)];
    const classTest = props.classAgnostic
      ? 'true'
      : 'classIds[classIdsOffset + leftRow] == classIds[classIdsOffset + rightRow]';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-pair-matrix`,
        operation: OPERATION,
        invocationCount: matrix.length,
        bindings: [
          boxesBinding,
          binding('orderKeys', orderedKeys),
          ...classBinding,
          ...(orderedRows ? [binding('orderedRows', orderedRows)] : []),
          ...(hard ? [binding('parameters', props.parameters)] : []),
          binding('matrix', matrix, 'read_write')
        ],
        modules: hard ? [fp64arithmetic] : undefined,
        declarations: hard ? BOX_WGSL + HARD_CUTOFF_WGSL : BOX_WGSL,
        body: hard
          ? /* wgsl */ `
let leftRank = index / ${wordCount}u;
let firstRank = (index % ${wordCount}u) * 32u;
var suppressionWord = 0u;
if (firstRank + 31u > leftRank && orderKeys[orderKeysOffset + leftRank] != 0xffffffffu) {
  let leftRow = orderedRows[orderedRowsOffset + leftRank];
  let leftBox = readBox(leftRow);
  let threshold = parameters[parametersOffset];
  // Each invocation owns its word and only visits later ranks in that word.
  for (var bit = 0u; bit < 32u; bit++) {
    let rightRank = firstRank + bit;
    if (rightRank >= ${count}u) { break; }
    if (rightRank <= leftRank || orderKeys[orderKeysOffset + rightRank] == 0xffffffffu) { continue; }
    let rightRow = orderedRows[orderedRowsOffset + rightRank];
    if ((${classTest}) && exceedsBoxCutoff(leftBox, readBox(rightRow), threshold)) {
      suppressionWord |= 1u << bit;
    }
  }
}
matrix[matrixOffset + index] = suppressionWord;`
          : /* wgsl */ `
let leftRow = index / ${count}u;
let rightRow = index % ${count}u;
var overlap = 0.0;
if (leftRow != rightRow && orderKeys[orderKeysOffset + leftRow] != 0xffffffffu &&
    orderKeys[orderKeysOffset + rightRow] != 0xffffffffu && (${classTest})) {
  overlap = boxIntersectionOverUnion(readBox(leftRow), readBox(rightRow));
}
matrix[matrixOffset + index] = overlap;`
      })
    );

    const workingScores = hard
      ? undefined
      : createTransientView(graph, `${id}-working-scores`, 'float32', count);
    const writeSelected =
      capacity === 0
        ? ''
        : `
  if (requiredCount < ${capacity}u) {
    selectedIds[selectedIdsOffset + requiredCount] = selectedRow;
    selectedScores[selectedScoresOffset + requiredCount] = selectedScore;
  }`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-box-resolve`,
        operation: OPERATION,
        // contract-allow: single-invocation Hard walks at most 1,024 ranks and 32 words per selection; soft visits at most 256 scores per pass and makes at most 256 selections.
        invocationCount: 1,
        bindings: [
          binding('inputScores', props.scores),
          binding('orderKeys', orderedKeys),
          ...(orderedRows ? [binding('orderedRows', orderedRows)] : []),
          binding('matrix', matrix),
          binding('parameters', props.parameters),
          ...(capacity > 0
            ? [
                binding('selectedIds', props.output.ids, 'read_write'),
                binding('selectedScores', props.output.scores, 'read_write')
              ]
            : []),
          binding('control', control, 'read_write'),
          ...(workingScores ? [binding('currentScores', workingScores, 'read_write')] : [])
        ],
        declarations: validityDeclaration + (suppression === 'gaussian' ? GAUSSIAN_DECAY_WGSL : ''),
        body: /* wgsl */ `
var validCount = 0u;
var requiredCount = 0u;
let usableParameters = parametersValid();
${
  hard
    ? /* wgsl */ `
var suppressed: array<u32, ${wordCount}>;
for (var rank = 0u; rank < ${count}u; rank++) {
  if (orderKeys[orderKeysOffset + rank] == 0xffffffffu) { break; }
  validCount += 1u;
  if (!usableParameters || (suppressed[rank / 32u] & (1u << (rank % 32u))) != 0u) { continue; }
  let selectedRow = orderedRows[orderedRowsOffset + rank];
  let selectedScore = inputScores[inputScoresOffset + selectedRow];
  ${writeSelected}
  requiredCount += 1u;
  for (var word = rank / 32u; word < ${wordCount}u; word++) {
    suppressed[word] |= matrix[matrixOffset + rank * ${wordCount}u + word];
  }
}`
    : /* wgsl */ `
for (var row = 0u; row < ${count}u; row++) {
  let valid = orderKeys[orderKeysOffset + row] != 0xffffffffu;
  validCount += u32(valid);
  currentScores[currentScoresOffset + row] = select(-1.0, inputScores[inputScoresOffset + row], valid);
}
if (usableParameters) {
  let scoreFloor = parameters[parametersOffset + 1u];
  for (var selection = 0u; selection < ${count}u; selection++) {
    var selectedRow = 0u;
    var selectedScore = -1.0;
    for (var row = 0u; row < ${count}u; row++) {
      if (currentScores[currentScoresOffset + row] > selectedScore) {
        selectedRow = row;
        selectedScore = currentScores[currentScoresOffset + row];
      }
    }
    if (selectedScore < scoreFloor) { break; }
    ${writeSelected}
    requiredCount += 1u;
    currentScores[currentScoresOffset + selectedRow] = -1.0;
    for (var row = 0u; row < ${count}u; row++) {
      let overlap = matrix[matrixOffset + selectedRow * ${count}u + row];
      if (currentScores[currentScoresOffset + row] < scoreFloor || overlap == 0.0) { continue; }
      ${
        suppression === 'linear'
          ? 'if (overlap >= parameters[parametersOffset]) { currentScores[currentScoresOffset + row] *= 1.0 - overlap; }'
          : 'currentScores[currentScoresOffset + row] = decayGaussianScore(currentScores[currentScoresOffset + row], overlap, parameters[parametersOffset + 2u]);'
      }
    }
  }
}`
}
control[controlOffset] = requiredCount;
control[controlOffset + 1u] = ${count}u - validCount;
control[controlOffset + 2u] = u32(usableParameters);`
      })
    );
  }

  const {status} = props.output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-box-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('control', control),
        ...Object.entries(status).map(([name, view]) => binding(name, view, 'read_write'))
      ],
      body: /* wgsl */ `
let required = control[controlOffset];
let invalid = control[controlOffset + 1u];
count[countOffset] = min(required, ${capacity}u);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = u32(required > ${capacity}u);
complete[completeOffset] = u32(control[controlOffset + 2u] != 0u && invalid == 0u && required <= ${capacity}u);
invalidCount[invalidCountOffset] = invalid;`
    })
  );
  return nodes;
}
