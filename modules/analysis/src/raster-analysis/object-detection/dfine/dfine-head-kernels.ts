// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {DetectionFloatView, ObjectDetectionGraph} from '../object-detection-graph';
import {
  DFINE_HEAD_BIN_COUNT,
  DFINE_HEAD_DISTRIBUTION_WIDTH,
  DFINE_HEAD_LAYER_COUNT,
  DFINE_HEAD_QUALITY_TOP_COUNT,
  DFINE_HEAD_QUALITY_WIDTH,
  DFINE_HEAD_SIDE_COUNT,
  type DFineHeadTopology
} from './dfine-head-parameters';

// D-FINE-N/S use reg_scale = 4 and up = 0.5. The interior offsets are symmetric about
// zero, with magnitude (1 + up * reg_scale)^(distance from center / 15) - 1.
// The endpoints have twice the range of the interior. See the D-FINE paper, section 3.1.
const REGRESSION_SCALE = 4;
const INNER_PROJECTION_BOUND = 0.5 * REGRESSION_SCALE;
// Refined reference components lie in [0, 1]. Integrated distances lie near [-4, 4].
// Reserve finite values outside those domains and consume them before doing box arithmetic.
const INVALID_REFERENCE_COMPONENT = -1;
const INVALID_CORNER_DISTANCE = -5;
const CENTER_BIN = (DFINE_HEAD_BIN_COUNT - 1) / 2;
const PROJECTION_VALUES = Array.from({length: DFINE_HEAD_BIN_COUNT}, (_, binIndex) => {
  const signedStep = binIndex - CENTER_BIN;
  const magnitude =
    Math.abs(signedStep) === CENTER_BIN
      ? 2 * INNER_PROJECTION_BOUND
      : Math.expm1(
          (Math.log1p(INNER_PROJECTION_BOUND) * Math.abs(signedStep)) / (CENTER_BIN - 1)
        );
  return getWGSLFloatLiteral(Math.sign(signedStep) * magnitude);
});

export function createDFineHeadKernels<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  {queryCount, hiddenWidth}: DFineHeadTopology,
  classCount: number,
  decoderQueries: readonly DetectionFloatView[],
  referenceBoxes: DetectionFloatView
): {boxes: DetectionFloatView; logits: DetectionFloatView; invalid: GraphDataView<'uint32'>} {
  const invalid = commands.integers('invalid-head', 1);
  commands.dispatch(
    'clear-invalid-head',
    1,
    [['invalid', invalid, 'read_write']],
    'invalid[invalidOffset] = 0u;'
  );

  // Certify the affine result before ReLU can hide a nonfinite value.
  const linearRelu = (
    name: string,
    source: DetectionFloatView,
    inputWidth: number,
    outputWidth: number
  ) => {
    const affine = commands.linear(name, source, [queryCount, inputWidth, outputWidth], invalid);
    return commands.write(
      'head-relu',
      affine.length,
      [['source', affine]],
      'destination[destinationOffset + index] = max(source[sourceOffset + index], 0.0);'
    );
  };
  const regress = (name: string, source: DetectionFloatView, outputWidth: number) => {
    const first = linearRelu(`${name}.layers.0`, source, hiddenWidth, hiddenWidth);
    const second = linearRelu(`${name}.layers.1`, first, hiddenWidth, hiddenWidth);
    return commands.linear(
      `${name}.layers.2`,
      second,
      [queryCount, hiddenWidth, outputWidth],
      invalid
    );
  };
  const deltas = regress('pre_bbox_head', decoderQueries[0], DFINE_HEAD_SIDE_COUNT);
  const initialBoxes = commands.write(
    'initial-reference-boxes',
    deltas.length,
    [
      ['anchors', referenceBoxes],
      ['deltas', deltas]
    ],
    /* wgsl */ `
let anchor = anchors[anchorsOffset + index];
let delta = deltas[deltasOffset + index];
var probability = ${INVALID_REFERENCE_COMPONENT}.0;
if (isFiniteValue(anchor) && anchor >= 0.0 && anchor <= 1.0 && isFiniteValue(delta)) {
  let logOdds = log(max(anchor, 1e-5)) - log(max(1.0 - anchor, 1e-5));
  let logit = logOdds + delta;
  let tail = exp(-abs(logit));
  probability = select(tail, 1.0, logit >= 0.0) / (1.0 + tail);
}
destination[destinationOffset + index] = probability;
`,
    IS_FINITE_VALUE_WGSL
  );

  let distributions = regress('dec_bbox_head.0', decoderQueries[0], DFINE_HEAD_DISTRIBUTION_WIDTH);
  // These are exactly three deployed layers, all evaluated. Each adds the previous decoder
  // output to its regression input and adds its new corner logits to the existing logits.
  for (let layerIndex = 1; layerIndex < DFINE_HEAD_LAYER_COUNT; layerIndex++) {
    const summedQueries = commands.sum(decoderQueries[layerIndex], decoderQueries[layerIndex - 1]);
    const correction = regress(
      `dec_bbox_head.${layerIndex}`,
      summedQueries,
      DFINE_HEAD_DISTRIBUTION_WIDTH
    );
    distributions = commands.sum(correction, distributions);
  }

  const qualitySideWidth = DFINE_HEAD_QUALITY_TOP_COUNT + 1;
  const qualityInputWidth = DFINE_HEAD_SIDE_COUNT * qualitySideWidth;
  const distances = commands.floats('corner-distances', queryCount * DFINE_HEAD_SIDE_COUNT);
  const qualityFeatures = commands.floats('quality-features', queryCount * qualityInputWidth);
  commands.dispatch(
    'integrate-corner-distributions',
    distances.length,
    [
      ['distributions', distributions],
      ['distances', distances, 'read_write'],
      ['qualityFeatures', qualityFeatures, 'read_write']
    ],
    /* wgsl */ `
let firstBin = distributionsOffset + index * ${DFINE_HEAD_BIN_COUNT}u;
let firstStatistic = qualityFeaturesOffset + index * ${qualitySideWidth}u;
var largest = distributions[firstBin];
// contract-allow: single-invocation bounded D-FINE checkpoint axis of 33 bins per side.
for (var binIndex = 0u; binIndex < ${DFINE_HEAD_BIN_COUNT}u; binIndex++) {
  let logit = distributions[firstBin + binIndex];
  if (!isFiniteValue(logit)) {
    distances[distancesOffset + index] = ${INVALID_CORNER_DISTANCE}.0;
    qualityFeatures[firstStatistic] = 0.0;
    qualityFeatures[firstStatistic + 1u] = 0.0;
    qualityFeatures[firstStatistic + 2u] = 0.0;
    qualityFeatures[firstStatistic + 3u] = 0.0;
    qualityFeatures[firstStatistic + 4u] = 0.0;
    return;
  }
  largest = max(largest, logit);
}
var mass = 0.0;
var moment = 0.0;
var topMasses = vec4f(0.0);
// contract-allow: single-invocation bounded D-FINE checkpoint axis of 33 bins per side.
for (var binIndex = 0u; binIndex < ${DFINE_HEAD_BIN_COUNT}u; binIndex++) {
  let relativeMass = exp(distributions[firstBin + binIndex] - largest);
  mass += relativeMass;
  moment += relativeMass * DFINE_PROJECTION[binIndex];
  topMasses = max(topMasses, min(vec4f(1.0, topMasses.xyz), vec4f(relativeMass)));
}
let topProbabilities = topMasses / mass;
distances[distancesOffset + index] = moment / mass;
qualityFeatures[firstStatistic] = topProbabilities.x;
qualityFeatures[firstStatistic + 1u] = topProbabilities.y;
qualityFeatures[firstStatistic + 2u] = topProbabilities.z;
qualityFeatures[firstStatistic + 3u] = topProbabilities.w;
qualityFeatures[firstStatistic + 4u] = dot(topProbabilities, vec4f(0.25));
`,
    /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const DFINE_PROJECTION = array<f32, ${DFINE_HEAD_BIN_COUNT}>(${PROJECTION_VALUES.join(', ')});
`
  );

  const boxes = commands.floats('dfine-decoded-boxes', queryCount * DFINE_HEAD_SIDE_COUNT);
  commands.dispatch(
    'decode-corner-distances',
    queryCount,
    [
      ['initialBoxes', initialBoxes],
      ['distances', distances],
      ['boxes', boxes, 'read_write']
    ],
    /* wgsl */ `
let referenceWord = initialBoxesOffset + index * 4u;
let distanceWord = distancesOffset + index * 4u;
let outputWord = boxesOffset + index * 4u;
let center = vec2f(initialBoxes[referenceWord], initialBoxes[referenceWord + 1u]);
let extent = vec2f(initialBoxes[referenceWord + 2u], initialBoxes[referenceWord + 3u]);
let nearCorrection = vec2f(distances[distanceWord], distances[distanceWord + 1u]);
let farCorrection = vec2f(distances[distanceWord + 2u], distances[distanceWord + 3u]);
if (any(center == vec2f(${INVALID_REFERENCE_COMPONENT}.0)) ||
    any(extent == vec2f(${INVALID_REFERENCE_COMPONENT}.0)) ||
    any(nearCorrection == vec2f(${INVALID_CORNER_DISTANCE}.0)) ||
    any(farCorrection == vec2f(${INVALID_CORNER_DISTANCE}.0))) {
  // The publisher counts the zero extent as invalid and still ranks the query's scores.
  boxes[outputWord] = 0.0;
  boxes[outputWord + 1u] = 0.0;
  boxes[outputWord + 2u] = 0.0;
  boxes[outputWord + 3u] = 0.0;
  return;
}
let unit = extent / ${REGRESSION_SCALE}.0;
let nearCorner = center - (vec2f(${REGRESSION_SCALE / 2}.0) + nearCorrection) * unit;
let farCorner = center + (vec2f(${REGRESSION_SCALE / 2}.0) + farCorrection) * unit;
let refinedCenter = 0.5 * (nearCorner + farCorner);
let refinedExtent = farCorner - nearCorner;
boxes[outputWord] = refinedCenter.x;
boxes[outputWord + 1u] = refinedCenter.y;
boxes[outputWord + 2u] = refinedExtent.x;
boxes[outputWord + 3u] = refinedExtent.y;
`
  );

  const finalLayer = DFINE_HEAD_LAYER_COUNT - 1;
  const scoreHeadName = `dec_score_head.${finalLayer}`;
  // Check the bias directly because nonfinite operands can have indeterminate affine results.
  commands.dispatch(
    'check-score-bias',
    classCount,
    [
      ['scoreBias', commands.weight(`${scoreHeadName}.bias`)],
      ['invalid', invalid, 'atomic']
    ],
    /* wgsl */ `
if (!isFiniteValue(scoreBias[scoreBiasOffset + index])) {
  atomicOr(&invalid[invalidOffset], 1u);
}
`,
    IS_FINITE_VALUE_WGSL
  );
  const classLogits = commands.linear(
    scoreHeadName,
    decoderQueries[finalLayer],
    [queryCount, hiddenWidth, classCount],
    invalid
  );
  const qualityName = `decoder.lqe_layers.${finalLayer}.reg_conf`;
  const hiddenQuality = linearRelu(
    `${qualityName}.layers.0`,
    qualityFeatures,
    qualityInputWidth,
    DFINE_HEAD_QUALITY_WIDTH
  );
  const quality = commands.linear(
    `${qualityName}.layers.1`,
    hiddenQuality,
    [queryCount, DFINE_HEAD_QUALITY_WIDTH, 1],
    invalid
  );
  const logits = commands.write(
    'quality-adjusted-class-logits',
    classLogits.length,
    [
      ['classLogits', classLogits],
      ['quality', quality]
    ],
    /* wgsl */ `
destination[destinationOffset + index] =
  classLogits[classLogitsOffset + index] + quality[qualityOffset + index / ${classCount}u];
`
  );
  return {boxes, logits, invalid};
}
