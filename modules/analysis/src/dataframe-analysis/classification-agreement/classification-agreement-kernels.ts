// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUHistogram, GPUSegmentedReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_WEIGHT,
  GPU_CLASSIFICATION_AGREEMENT_MINIMUM_POSITIVE_WEIGHT,
  GPU_CLASSIFICATION_AGREEMENT_STATUS as STATUS,
  GPU_CLASSIFICATION_AGREEMENT_VALIDITY as VALIDITY
} from './classification-agreement-parameters';
import type {GPUClassificationAgreementOutput} from './gpu-classification-agreement';

const OPERATION = 'GPUClassificationAgreement';

export type ClassificationAgreementLabelSource = {
  values: GraphDataView<GPURasterScalarFormat>;
  mask?: GraphDataView<'uint32'>;
  noDataValue?: number;
};

type ClassificationAgreementKernelProps = {
  id: string;
  classOrder: readonly number[];
  reference: ClassificationAgreementLabelSource;
  prediction: ClassificationAgreementLabelSource;
  mask?: GraphDataView<'uint32'>;
  weights?: GraphDataView<'float32'>;
  output: GPUClassificationAgreementOutput;
};

export function createClassificationAgreementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ClassificationAgreementKernelProps
): GPUCommandNode<Parameters>[] {
  const {id, output, classOrder, weights, reference} = props;
  const classCount = classOrder.length;
  const matrixSize = classCount * classCount;
  const rowCount = reference.values.length;
  const createScratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const nodes: GPUCommandNode<Parameters>[] = [];
  let evidence: GraphDataView<'uint32'> | undefined;
  if (rowCount === 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-empty-matrix`,
        operation: OPERATION,
        view: output.confusionMatrix,
        type: 'f32',
        value: '0.0'
      })
    );
  } else {
    const pairKeys = createScratch('pair-keys', 'uint32', rowCount);
    const weightWords = weights ? createScratch('weight-words', 'uint32', rowCount) : undefined;
    nodes.push(createPairKeysNode(graph, props, pairKeys, weightWords));
    if (weightWords) {
      const sortedKeys = createScratch('sorted-keys', 'uint32', rowCount);
      const sortedWeightWords = createScratch('sorted-weight-words', 'uint32', rowCount);
      const offsets = createScratch('offsets', 'uint32', matrixSize + 2);
      evidence = offsets;
      nodes.push(
        ...new GPUSort({
          id: `${id}-internal-sort`,
          keys: pairKeys,
          values: weightWords,
          outputKeys: sortedKeys,
          outputValues: sortedWeightWords,
          keyBits: getSortKeyBits(matrixSize + 1)
        }).getCommandNodes(graph),
        createSortedSegmentOffsetsNode(graph, {
          id: `${id}-pair-offsets`,
          operation: OPERATION,
          segmentCount: matrixSize + 1,
          sortedKeys,
          segmentOffsets: offsets
        }),
        ...new GPUSegmentedReduction({
          id: `${id}-sum-weights`,
          input: graph.createDataView(sortedWeightWords.buffer, {
            format: 'float32',
            length: rowCount
          }),
          // The last two keys are exclusions and malformed pairs. Only the matrix is reduced.
          segmentOffsets: graph.createDataView(offsets.buffer, {
            format: 'uint32',
            length: matrixSize + 1
          }),
          output: output.confusionMatrix,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    } else {
      const counts = createScratch('counts', 'uint32', matrixSize + 2);
      evidence = counts;
      nodes.push(
        ...new GPUHistogram({
          id: `${id}-internal-histogram`,
          input: pairKeys,
          output: counts,
          // floor(key * binCount / domainWidth) = key for every generated key.
          domain: [0, counts.length]
        }).getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${id}-publish-matrix`,
          operation: OPERATION,
          invocationCount: matrixSize,
          bindings: [
            getWGSLKernelBinding('counts', counts),
            getWGSLKernelBinding('matrix', output.confusionMatrix, 'read_write')
          ],
          body: 'matrix[matrixOffset + index] = f32(counts[countsOffset + index]);'
        })
      );
    }
  }

  const classMoments = createScratch('class-moments', 'float32', classCount * 4);
  nodes.push(
    createClassScoresNode(graph, props, classMoments),
    createOverallScoresNode(graph, props, classMoments, evidence)
  );
  return nodes;
}

function createPairKeysNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ClassificationAgreementKernelProps,
  pairKeys: GraphDataView<'uint32'>,
  weightWords?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {id, classOrder, reference, prediction, mask, weights} = props;
  const classCount = classOrder.length;
  const matrixSize = classCount * classCount;
  const masks = [
    ['referenceMask', reference.mask],
    ['predictionMask', prediction.mask],
    ['rowMask', mask]
  ] as const;
  return createWGSLKernelNode(graph, {
    id: `${id}-pair-keys`,
    operation: OPERATION,
    invocationCount: pairKeys.length,
    bindings: [
      getWGSLKernelBinding('referenceValues', reference.values),
      getWGSLKernelBinding('predictionValues', prediction.values),
      ...masks.flatMap(([name, view]) => (view ? [getWGSLKernelBinding(name, view)] : [])),
      ...(weights && weightWords
        ? [
            getWGSLKernelBinding('weights', weights),
            getWGSLKernelBinding('weightWords', weightWords, 'read_write')
          ]
        : []),
      getWGSLKernelBinding('pairKeys', pairKeys, 'read_write')
    ],
    declarations: `
const CLASS_COUNT: u32 = ${classCount}u;
const EXCLUDED_KEY: u32 = ${matrixSize}u;
const INVALID_KEY: u32 = ${matrixSize + 1}u;
${
  weights
    ? `
const MINIMUM_WEIGHT_WORD: u32 = ${getLabelWord(GPU_CLASSIFICATION_AGREEMENT_MINIMUM_POSITIVE_WEIGHT, 'float32')}u;
const MAXIMUM_WEIGHT_WORD: u32 = ${getLabelWord(GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_WEIGHT, 'float32')}u;
`
    : ''
}
${getLabelLookup('Reference', reference.values.format, classOrder)}
${getLabelLookup('Prediction', prediction.values.format, classOrder)}
`,
    body: `
  pairKeys[pairKeysOffset + index] = EXCLUDED_KEY;
  ${weights ? 'weightWords[weightWordsOffset + index] = 0u;' : ''}
  ${masks
    .map(([name, view]) => (view ? `if (${name}[${name}Offset + index] == 0u) { return; }` : ''))
    .join('\n  ')}
  let referenceWord = bitcast<u32>(referenceValues[referenceValuesOffset + index]);
  let predictionWord = bitcast<u32>(predictionValues[predictionValuesOffset + index]);
  if (${getMissingLabelExpression(reference, 'referenceWord')} ||
      ${getMissingLabelExpression(prediction, 'predictionWord')}) { return; }

  ${
    weights
      ? `
  let weightWord = bitcast<u32>(weights[weightsOffset + index]);
  if ((weightWord & 0x7fffffffu) == 0u) { return; }
  // Positive float32 words sort by magnitude. This also rejects negatives, infinities and NaNs.
  if (weightWord < MINIMUM_WEIGHT_WORD || weightWord > MAXIMUM_WEIGHT_WORD) {
    pairKeys[pairKeysOffset + index] = INVALID_KEY;
    return;
  }
  `
      : ''
  }
  let referenceClass = lookupReference(referenceWord);
  let predictionClass = lookupPrediction(predictionWord);
  if (referenceClass == CLASS_COUNT || predictionClass == CLASS_COUNT) {
    pairKeys[pairKeysOffset + index] = INVALID_KEY;
    return;
  }
  pairKeys[pairKeysOffset + index] = referenceClass * CLASS_COUNT + predictionClass;
  ${weights ? 'weightWords[weightWordsOffset + index] = weightWord;' : ''}
`
  });
}

function getLabelLookup(
  suffix: string,
  format: GPURasterScalarFormat,
  classOrder: readonly number[]
): string {
  const cases = classOrder.flatMap((label, classIndex) => {
    // An ID may be absent because this particular input cannot represent it exactly.
    if (
      (format === 'uint32' && label < 0) ||
      (format === 'sint32' && label > 0x7fffffff) ||
      (format === 'float32' && Math.fround(label) !== label)
    ) {
      return [];
    }
    return [`case ${getLabelWord(label, format)}u: { return ${classIndex}u; }`];
  });
  // Handle both float zero encodings as the same label identity.
  const word = format === 'float32' ? 'select(word, 0u, (word & 0x7fffffffu) == 0u)' : 'word';
  return `
fn lookup${suffix}(word: u32) -> u32 {
  switch ${word} {
    ${cases.join('\n    ')}
    default: { return CLASS_COUNT; }
  }
}
`;
}

function getMissingLabelExpression(
  source: ClassificationAgreementLabelSource,
  word: string
): string {
  const format = source.values.format;
  const conditions = [];
  if (format === 'uint32') conditions.push(`${word} == 0xffffffffu`);
  if (format === 'float32') conditions.push(`(${word} & 0x7fffffffu) > 0x7f800000u`);
  const noDataValue = source.noDataValue;
  if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
    conditions.push(
      format === 'float32' && Math.fround(noDataValue) === 0
        ? `(${word} & 0x7fffffffu) == 0u`
        : `${word} == ${getLabelWord(noDataValue, format)}u`
    );
  }
  return conditions.length ? conditions.join(' || ') : 'false';
}

function getLabelWord(label: number, format: GPURasterScalarFormat): number {
  return format === 'float32' ? new Uint32Array(Float32Array.of(label).buffer)[0] : label >>> 0;
}

function createClassScoresNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ClassificationAgreementKernelProps,
  classMoments: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const {id, classOrder, output} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-class-scores`,
    operation: OPERATION,
    invocationCount: classOrder.length,
    bindings: [
      getWGSLKernelBinding('matrix', output.confusionMatrix),
      getWGSLKernelBinding('classMoments', classMoments, 'read_write'),
      getWGSLKernelBinding('support', output.support, 'read_write'),
      getWGSLKernelBinding('classPrecision', output.precision, 'read_write'),
      getWGSLKernelBinding('recall', output.recall, 'read_write'),
      getWGSLKernelBinding('f1', output.f1, 'read_write'),
      getWGSLKernelBinding('intersectionOverUnion', output.intersectionOverUnion, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ],
    declarations: `
const CLASS_COUNT: u32 = ${classOrder.length}u;
${IS_FINITE_VALUE_WGSL}
fn ratioOrZero(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && isFiniteValue(denominator)) { return numerator / denominator; }
  return 0.0;
}
`,
    body: `
  let diagonal = matrix[matrixOffset + index * CLASS_COUNT + index];
  var falseNegative = 0.0;
  var falsePositive = 0.0;
  for (var otherClass = 0u; otherClass < CLASS_COUNT; otherClass += 1u) {
    if (otherClass != index) {
      falseNegative += matrix[matrixOffset + index * CLASS_COUNT + otherClass];
      falsePositive += matrix[matrixOffset + otherClass * CLASS_COUNT + index];
    }
  }
  let referenceMass = diagonal + falseNegative;
  let predictionMass = diagonal + falsePositive;
  let unionMass = referenceMass + falsePositive;
  let classBase = classMomentsOffset + index * 4u;
  classMoments[classBase] = referenceMass;
  classMoments[classBase + 1u] = predictionMass;
  classMoments[classBase + 2u] = diagonal;
  classMoments[classBase + 3u] = falseNegative;
  support[supportOffset + index] = referenceMass;
  classPrecision[classPrecisionOffset + index] = ratioOrZero(diagonal, predictionMass);
  recall[recallOffset + index] = ratioOrZero(diagonal, referenceMass);
  let overlap = ratioOrZero(diagonal, unionMass);
  f1[f1Offset + index] = (2.0 * overlap) / (1.0 + overlap);
  intersectionOverUnion[intersectionOverUnionOffset + index] = overlap;
  validity[validityOffset + index] =
      select(0u, ${VALIDITY.precision}u, predictionMass > 0.0 && isFiniteValue(predictionMass)) |
      select(0u, ${VALIDITY.recall}u, referenceMass > 0.0 && isFiniteValue(referenceMass)) |
      select(0u, ${VALIDITY.f1 | VALIDITY.intersectionOverUnion}u, unionMass > 0.0 && isFiniteValue(unionMass));
`
  });
}

function createOverallScoresNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ClassificationAgreementKernelProps,
  classMoments: GraphDataView<'float32'>,
  evidence?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {id, classOrder, output, weights, reference} = props;
  const rowCount = reference.values.length;
  const matrixSize = classOrder.length ** 2;
  const {status} = output;
  return createWGSLKernelNode(graph, {
    id: `${id}-overall-scores`,
    operation: OPERATION,
    // Three passes over class marginals. The constructor caps classOrder.length at
    // contract-allow: single-invocation GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT = 64.
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('classMoments', classMoments),
      ...(evidence ? [getWGSLKernelBinding('evidence', evidence)] : []),
      getWGSLKernelBinding('overallAccuracy', output.overallAccuracy, 'read_write'),
      getWGSLKernelBinding('kappa', output.kappa, 'read_write'),
      getWGSLKernelBinding('validCount', status.validCount, 'read_write'),
      getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write'),
      getWGSLKernelBinding('statusCode', status.code, 'read_write')
    ],
    declarations: `
const CLASS_COUNT: u32 = ${classOrder.length}u;
const ROW_COUNT: u32 = ${rowCount}u;
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
`,
    body: `
  ${
    evidence
      ? weights
        ? `
  let validRows = evidence[evidenceOffset + ${matrixSize}u];
  let invalidRows = ROW_COUNT - evidence[evidenceOffset + ${matrixSize + 1}u];`
        : `
  let invalidRows = evidence[evidenceOffset + ${matrixSize + 1}u];
  let validRows = ROW_COUNT - invalidRows - evidence[evidenceOffset + ${matrixSize}u];`
      : `
  let validRows = 0u;
  let invalidRows = 0u;`
  }
  validCount[validCountOffset] = validRows;
  invalidCount[invalidCountOffset] = invalidRows;

  var weightSum = 0.0;
  var predictedWeightSum = 0.0;
  var observedAgreement = 0.0;
  var observedDisagreement = 0.0;
  var largestPredictionClass = 0u;
  var largestPredictionMass = 0.0;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
    let classBase = classMomentsOffset + classIndex * 4u;
    let predictionMass = classMoments[classBase + 1u];
    weightSum += classMoments[classBase];
    predictedWeightSum += predictionMass;
    observedAgreement += classMoments[classBase + 2u];
    observedDisagreement += classMoments[classBase + 3u];
    if (predictionMass > largestPredictionMass) {
      largestPredictionMass = predictionMass;
      largestPredictionClass = classIndex;
    }
  }
  var accuracyValue = 0.0;
  var kappaValue = 0.0;
  var codeValue = ${STATUS.empty}u;
  let finiteTotals = isFiniteValue(weightSum) && isFiniteValue(predictedWeightSum) &&
    isFiniteValue(observedAgreement) && isFiniteValue(observedDisagreement);
  if (!finiteTotals) {
    accuracyValue = getNaN();
    kappaValue = getNaN();
    codeValue = ${STATUS.nonFiniteWeightSum}u;
  } else if (weightSum > 0.0 && predictedWeightSum > 0.0) {
    accuracyValue = clamp(observedAgreement / weightSum, 0.0, 1.0);

    // Sum the complement of the largest column directly. Every other column is at most
    // half of the total, so subtraction cannot erase a small complement.
    var otherPredictionMass = 0.0;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
      if (classIndex != largestPredictionClass) {
        otherPredictionMass += classMoments[classMomentsOffset + classIndex * 4u + 1u];
      }
    }
    var expectedDisagreement = 0.0;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
      let classBase = classMomentsOffset + classIndex * 4u;
      let referenceMass = classMoments[classBase];
      let complement = select(predictedWeightSum - classMoments[classBase + 1u],
        otherPredictionMass, classIndex == largestPredictionClass);
      // Expected disagreement in units of sample weight: sum(reference * complement / total).
      // Divide the larger operand first so that a small nonzero complement is preserved.
      let fraction = min(max(referenceMass, complement) / predictedWeightSum, 1.0);
      expectedDisagreement += fraction * min(referenceMass, complement);
    }
    if (!isFiniteValue(expectedDisagreement)) {
      accuracyValue = getNaN();
      kappaValue = getNaN();
      codeValue = ${STATUS.nonFiniteWeightSum}u;
    } else if (expectedDisagreement > 0.0) {
      kappaValue = clamp(1.0 - observedDisagreement / expectedDisagreement, -1.0, 1.0);
      codeValue = ${STATUS.success}u;
    } else {
      codeValue = ${STATUS.undefinedKappa}u;
    }
  }
  overallAccuracy[overallAccuracyOffset] = accuracyValue;
  kappa[kappaOffset] = kappaValue;
  statusCode[statusCodeOffset] = codeValue;
  complete[completeOffset] = u32(invalidRows == 0u && codeValue != ${STATUS.nonFiniteWeightSum}u);
`
  });
}
