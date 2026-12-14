// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCompaction, GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {ObjectDetectionPlan} from './gpu-image-object-detection';
import type {DetectionFloatView, ObjectDetectionGraph} from './object-detection-graph';

const LOAD_BOX_WGSL = /* wgsl */ `let center = vec2f(boxes[word], boxes[word + 1u]);
let extent = vec2f(boxes[word + 2u], boxes[word + 3u]);`;
const CLIP_BOX_WGSL = /* wgsl */ `let first = clamp(center - 0.5 * extent, vec2f(0.0), vec2f(1.0));
let second = clamp(center + 0.5 * extent, vec2f(0.0), vec2f(1.0));`;

export function publishObjectDetections<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: Pick<ObjectDetectionPlan, 'classCount' | 'pointPixels' | 'parameters' | 'output'> & {
    topology: Pick<ObjectDetectionPlan['topology'], 'queryCount' | 'inputSize'>;
  },
  boxes: DetectionFloatView,
  logits: DetectionFloatView,
  invalid: GraphDataView<'uint32'>
): void {
  const {topology, classCount, pointPixels, parameters, output} = plan;
  const {queryCount, inputSize} = topology;
  const frame = commands.integers('usable-frame', 1);
  commands.dispatch(
    'check-frame',
    1,
    [
      ['parameters', parameters],
      ['invalid', invalid],
      ['frame', frame, 'read_write']
    ],
    /* wgsl */ `
let threshold = parameters[parametersOffset];
let determinant = parameters[parametersOffset + 1u] * parameters[parametersOffset + 5u] -
  parameters[parametersOffset + 2u] * parameters[parametersOffset + 4u];
var valid = invalid[invalidOffset] == 0u && threshold >= 0.0 && threshold <= 1.0 &&
  isFiniteValue(determinant) && determinant != 0.0;
for (var word = 0u; word < 7u; word++) {
  valid = valid && isFiniteValue(parameters[parametersOffset + word]);
}
frame[frameOffset] = u32(valid);
`,
    IS_FINITE_VALUE_WGSL
  );
  const bounds = commands.floats('affine-boxes', queryCount * 4);
  const usable = commands.integers('usable-queries', queryCount);
  const invalidQueries = commands.integers('invalid-queries', queryCount);
  const finiteLogits = commands.integers('finite-logits', queryCount);
  commands.dispatch(
    'prepare-affine-boxes',
    queryCount,
    [
      ['boxes', boxes],
      ['logits', logits],
      ['parameters', parameters],
      ['frame', frame],
      ['bounds', bounds, 'read_write'],
      ['usable', usable, 'read_write'],
      ['invalidQueries', invalidQueries, 'read_write'],
      ['finiteLogits', finiteLogits, 'read_write']
    ],
    /* wgsl */ `
usable[usableOffset + index] = 0u;
invalidQueries[invalidQueriesOffset + index] = 0u;
finiteLogits[finiteLogitsOffset + index] = 0u;
if (frame[frameOffset] == 0u) { return; }
let word = boxesOffset + index * 4u;
${LOAD_BOX_WGSL}
var logitsUsable = true;
// contract-allow: single-invocation bounded class axis, at most 256 checkpoint classes.
for (var classIndex = 0u; classIndex < ${classCount}u; classIndex++) {
  logitsUsable = logitsUsable && isFiniteValue(logits[logitsOffset + index * ${classCount}u + classIndex]);
}
finiteLogits[finiteLogitsOffset + index] = u32(logitsUsable);
let boxUsable = isFiniteValue(center.x) && isFiniteValue(center.y) &&
  isFiniteValue(extent.x) && isFiniteValue(extent.y) && all(extent > vec2f(0.0));
if (!boxUsable || !logitsUsable) {
  invalidQueries[invalidQueriesOffset + index] = 1u;
  return;
}
${CLIP_BOX_WGSL}
// A box entirely outside the image has no intersection to report.
if (any(first >= second)) { return; }
let lower = first * ${inputSize}.0 - vec2f(${pointPixels ? '0.5' : '0.0'});
let upper = second * ${inputSize}.0 - vec2f(${pointPixels ? '0.5' : '0.0'});
let column = vec2f(parameters[parametersOffset + 1u], parameters[parametersOffset + 4u]);
let row = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
let origin = vec2f(parameters[parametersOffset + 3u], parameters[parametersOffset + 6u]);
let columnFirst = column * lower.x;
let columnLast = column * upper.x;
let rowFirst = row * lower.y;
let rowLast = row * upper.y;
let minimum = origin + min(columnFirst, columnLast) + min(rowFirst, rowLast);
let maximum = origin + max(columnFirst, columnLast) + max(rowFirst, rowLast);
if (!isFiniteValue(minimum.x) || !isFiniteValue(minimum.y) ||
    !isFiniteValue(maximum.x) || !isFiniteValue(maximum.y) || any(minimum >= maximum)) {
  invalidQueries[invalidQueriesOffset + index] = 1u;
  return;
}
let outputWord = boundsOffset + index * 4u;
bounds[outputWord] = minimum.x;
bounds[outputWord + 1u] = minimum.y;
bounds[outputWord + 2u] = maximum.x;
bounds[outputWord + 3u] = maximum.y;
usable[usableOffset + index] = 1u;
`,
    IS_FINITE_VALUE_WGSL
  );
  const pairCount = queryCount * classCount;
  const keys = commands.integers('candidate-keys', pairCount);
  const ids = commands.integers('candidate-ids', pairCount);
  commands.dispatch(
    'score-query-class-pairs',
    pairCount,
    [
      ['logits', logits],
      ['finiteLogits', finiteLogits],
      ['keys', keys, 'read_write'],
      ['ids', ids, 'read_write']
    ],
    /* wgsl */ `
ids[idsOffset + index] = index;
var score = 0.0;
if (finiteLogits[finiteLogitsOffset + index / ${classCount}u] != 0u) {
  let logit = logits[logitsOffset + index];
  let tail = exp(-abs(logit));
  score = select(tail, 1.0, logit >= 0.0) / (1.0 + tail);
}
keys[keysOffset + index] = bitcast<u32>(score);
`
  );
  const sortedKeys = commands.integers('sorted-candidate-keys', pairCount);
  const sortedIds = commands.integers('sorted-candidate-ids', pairCount);
  commands.add(
    new GPUSort({
      id: commands.name('sort-detections'),
      keys,
      values: ids,
      outputKeys: sortedKeys,
      outputValues: sortedIds,
      algorithm: 'bitonic',
      direction: 'descending'
    })
  );
  // The checkpoint selects 300 query/class pairs. Clipping or thresholding removes rows
  // from that prefix. Pairs below the model cutoff never take the place of dropped rows.
  const topIds = commands.graph.createDataView(sortedIds.buffer, {
    format: 'uint32',
    byteOffset: sortedIds.byteOffset,
    length: queryCount
  });
  const accepted = commands.integers('accepted-candidates', queryCount);
  commands.dispatch(
    'filter-ranked-detections',
    queryCount,
    [
      ['sortedKeys', sortedKeys],
      ['topIds', topIds],
      ['usable', usable],
      ['parameters', parameters],
      ['accepted', accepted, 'read_write']
    ],
    /* wgsl */ `
let candidate = topIds[topIdsOffset + index];
let score = bitcast<f32>(sortedKeys[sortedKeysOffset + index]);
accepted[acceptedOffset + index] = u32(
  score > parameters[parametersOffset] && usable[usableOffset + candidate / ${classCount}u] != 0u
);
`
  );
  const compactIds = commands.integers('compact-detection-ids', queryCount);
  const required = commands.integers('required-count', 1);
  const rejected = commands.integers('invalid-count', 1);
  commands.add(
    new GPUCompaction({
      id: commands.name('compact-detections'),
      input: topIds,
      flags: accepted,
      output: compactIds,
      count: required
    })
  );
  commands.add(
    new GPUReduction({
      id: commands.name('reduce-invalid-count'),
      input: invalidQueries,
      operation: 'sum',
      output: rejected
    })
  );
  const capacity = output.boxes.length;
  commands.dispatch(
    'publish-detections',
    capacity,
    [
      ['keys', keys],
      ['compactIds', compactIds],
      ['required', required],
      ['bounds', bounds],
      ['destination', output.boxes, 'read_write'],
      ['scores', output.scores, 'read_write'],
      ['classIds', output.classIds, 'read_write'],
      ['queryIds', output.queryIds, 'read_write']
    ],
    /* wgsl */ `
if (index >= required[requiredOffset]) { return; }
let candidate = compactIds[compactIdsOffset + index];
let query = candidate / ${classCount}u;
let sourceWord = boundsOffset + query * 4u;
let destinationWord = destinationOffset + index * 4u;
for (var component = 0u; component < 4u; component++) {
  destination[destinationWord + component] = bounds[sourceWord + component];
}
scores[scoresOffset + index] = bitcast<f32>(keys[keysOffset + candidate]);
classIds[classIdsOffset + index] = candidate % ${classCount}u;
queryIds[queryIdsOffset + index] = query;
`
  );
  const {pixelBoxes} = output;
  if (pixelBoxes !== undefined) {
    // Clip only retained rows using the same normalized edges as the affine kernel.
    // Reading the decoder boxes here keeps the affine shader and binding limits identical.
    commands.dispatch(
      'publish-pixel-boxes',
      capacity,
      [
        ['compactIds', compactIds],
        ['required', required],
        ['boxes', boxes],
        ['pixelBoxes', pixelBoxes, 'read_write']
      ],
      /* wgsl */ `
if (index >= required[requiredOffset]) { return; }
let candidate = compactIds[compactIdsOffset + index];
let query = candidate / ${classCount}u;
let word = boxesOffset + query * 4u;
${LOAD_BOX_WGSL}
${CLIP_BOX_WGSL}
let lower = first * ${inputSize}.0;
let upper = second * ${inputSize}.0;
let destinationWord = pixelBoxesOffset + index * 4u;
pixelBoxes[destinationWord] = lower.x;
pixelBoxes[destinationWord + 1u] = lower.y;
pixelBoxes[destinationWord + 2u] = upper.x;
pixelBoxes[destinationWord + 3u] = upper.y;
`
    );
  }
  commands.dispatch(
    'publish-status',
    1,
    [
      ['frame', frame],
      ['required', required],
      ['rejected', rejected],
      ['count', output.status.count, 'read_write'],
      ['requiredCount', output.status.requiredCount, 'read_write'],
      ['overflow', output.status.overflow, 'read_write'],
      ['complete', output.status.complete, 'read_write'],
      ['invalidCount', output.status.invalidCount, 'read_write']
    ],
    /* wgsl */ `
let total = required[requiredOffset];
let invalidRows = rejected[rejectedOffset];
let dropped = total > ${capacity}u;
count[countOffset] = min(total, ${capacity}u);
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = u32(dropped);
invalidCount[invalidCountOffset] = invalidRows;
complete[completeOffset] = u32(frame[frameOffset] != 0u && !dropped && invalidRows == 0u);
`
  );
}
