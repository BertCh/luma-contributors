// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createFixedPointClearNode,
  createFixedPointDecodeNode,
  createFixedPointScaleNodes,
  FIXED_POINT_WORD_COUNT,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUPermutationImportanceProps} from './gpu-permutation-importance';
import {
  ACCUMULATE_PERMUTATION_CHANGES_WGSL,
  FINITE_SCORE_WGSL,
  getPermutationChangeTermCount,
  getPermutationScoreScale,
  getPermutationScoreWGSL,
  PERMUTATION_SCORE_WORKGROUP_SIZE,
  SUMMARIZE_PERMUTATION_SCORES_WGSL
} from './permutation-importance-kernels';
import {
  PERMUTATION_IMPORTANCE_ID,
  PERMUTATION_IMPORTANCE_ORDER_PURPOSE
} from './permutation-importance-parameters';

// Graph handles belong to the declaring graph, which has no rollback or transfer API. A rejected
// expansion leaves unused declarations only. Use fresh names for a retry without invoking the
// adapter twice or changing its graph and model views.
const rejectedExpansions = new WeakMap<object, Map<string, number>>();

export function getPermutationImportanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUPermutationImportanceProps>
): GPUCommandNode<Parameters>[] {
  const {
    rowCount,
    featureCount,
    repeatCount,
    features,
    targets,
    parameters,
    blockIds,
    output,
    predictor
  } = props;
  const rejectedCount = rejectedExpansions.get(graph)?.get(id) ?? 0;
  const scope = rejectedCount === 0 ? id : `${id}-retry-${rejectedCount}`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = rowCount
  ) => createTransientView(graph, `${scope}-${name}`, format, length);
  const predictions = scratch('predictions', 'float32');
  const baselinePredictions = scratch('baseline-predictions', 'float32');
  const permutedFeatures = scratch('permuted-features', 'float32', rowCount * featureCount);
  const losses = scratch('losses', 'float32');
  const baselineLosses = scratch('baseline-losses', 'float32');
  const regression = props.metric !== 'accuracy';
  const termsPerRow = getPermutationChangeTermCount(props.metric);
  const changeTermCount = rowCount * termsPerRow;
  const changes = scratch('changes', 'float32', changeTermCount);
  const fixedPoint = regression && {
    scale: scratch('change-scale', 'uint32', 1),
    words: scratch('change-words', 'uint32', FIXED_POINT_WORD_COUNT)
  };
  const rowStatuses = scratch('row-statuses', 'uint32');
  const reducedScore = scratch('reduced-score', 'float32', 1);
  const reducedChange = scratch('reduced-change', 'float32', 1);
  const scoreStatus = scratch('score-status', 'uint32', 1);
  // Slot zero holds the baseline loss in output units. Other slots hold normalized changes.
  const trialChanges = scratch('trial-changes', 'float32', 1 + featureCount * repeatCount);
  const rowIds = scratch('row-ids', 'uint32');
  const randomKeys = scratch('random-keys', 'uint32');
  const orderedKeys = scratch('ordered-keys', 'uint32');
  const randomRows = scratch('random-rows', 'uint32');
  const blockOrder = blockIds && {
    keys: blockIds,
    canonicalKeys: scratch('canonical-block-keys', 'uint32'),
    canonicalRows: scratch('canonical-block-rows', 'uint32'),
    randomBlockKeys: scratch('random-block-keys', 'uint32'),
    shuffledRows: scratch('shuffled-block-rows', 'uint32')
  };

  const addKernel = (
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${scope}-${name}`,
        operation: PERMUTATION_IMPORTANCE_ID
      })
    );
  };
  const readBinding = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view);
  const writeBinding = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const addSort = (
    name: string,
    keys: GraphDataView<'uint32'>,
    values: GraphDataView<'uint32'>,
    outputKeys: GraphDataView<'uint32'>,
    outputValues: GraphDataView<'uint32'>
  ) =>
    nodes.push(
      ...new GPUSort({
        id: `${scope}-${name}`,
        keys,
        values,
        outputKeys,
        outputValues
      }).getCommandNodes(graph)
    );

  const {residualScale, restoreFactor, scoreLimit} = getPermutationScoreScale(
    props.metric,
    rowCount
  );
  const addReduction = <Format extends 'uint32' | 'float32'>(
    name: string,
    source: GraphDataView<Format>,
    destination: GraphDataView<Format>,
    operation: 'sum' | 'max' = 'sum'
  ) =>
    nodes.push(
      ...new GPUReduction({
        id: `${scope}-${name}`,
        input: source,
        output: destination,
        operation
      }).getCommandNodes(graph)
    );

  const addChangeReduction = (trial: number) => {
    if (!fixedPoint) {
      addReduction(`reduce-change-${trial}`, changes, reducedChange);
      return;
    }
    const {scale, words} = fixedPoint;
    const reductionId = `${scope}-reduce-change-${trial}`;
    const operation = PERMUTATION_IMPORTANCE_ID;
    nodes.push(
      ...createFixedPointScaleNodes(graph, {
        id: `${reductionId}-scale`,
        operation,
        values: changes,
        scale
      }),
      createFixedPointClearNode(graph, {id: `${reductionId}-clear`, operation, words})
    );
    addKernel(`accumulate-change-${trial}`, {
      variant: 'accumulate-regression-change',
      invocationCount: rowCount,
      workgroupSize: PERMUTATION_SCORE_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        readBinding('changes', changes),
        readBinding('scale', scale),
        getWGSLKernelBinding('sumWords', words, 'atomic')
      ],
      constants: {
        HEADROOM_BITS: getFixedPointHeadroomBits(changeTermCount),
        CHANGE_TERM_COUNT: termsPerRow
      },
      ...ACCUMULATE_PERMUTATION_CHANGES_WGSL
    });
    nodes.push(
      createFixedPointDecodeNode(graph, {
        id: `${reductionId}-decode`,
        operation,
        words,
        scale,
        maximumTermCount: changeTermCount,
        output: reducedChange
      })
    );
  };

  const addPredictionScore = (input: GraphDataView<'float32'>, trial: number) => {
    const paired = trial !== 0;
    const predictionId = `${scope}-prediction-${trial}`;
    const predictionView = paired ? predictions : baselinePredictions;
    try {
      const predictionNodes = predictor.getCommandNodes(graph, {
        id: predictionId,
        features: input,
        predictions: predictionView,
        rowCount,
        featureCount
      });
      validateCapacity(
        id,
        `predictor request ${predictionId} command node count`,
        predictionNodes.length,
        1,
        predictor.estimatedCommandNodeCount
      );
      nodes.push(...predictionNodes);
    } catch (error) {
      const retries = rejectedExpansions.get(graph) ?? new Map<string, number>();
      retries.set(id, rejectedCount + 1);
      rejectedExpansions.set(graph, retries);
      throw error;
    }
    addKernel(`score-rows-${trial}`, {
      variant: `score-rows-${props.metric}-${paired ? 'paired' : 'baseline'}`,
      invocationCount: rowCount,
      bindings: [
        readBinding('predictions', predictionView),
        readBinding('targets', targets),
        writeBinding('losses', losses),
        writeBinding('rowStatuses', rowStatuses),
        ...(paired
          ? [readBinding('baselineLosses', baselineLosses), writeBinding('changes', changes)]
          : [writeBinding('baselineLosses', baselineLosses)]),
        ...(paired && residualScale !== undefined
          ? [readBinding('baselinePredictions', baselinePredictions)]
          : [])
      ],
      constants: {
        SCORE_LIMIT: scoreLimit,
        ...(residualScale === undefined ? {} : {RESIDUAL_SCALE: residualScale})
      },
      ...getPermutationScoreWGSL(props.metric, paired)
    });
    addReduction(`reduce-score-${trial}`, losses, reducedScore);
    addReduction(`reduce-status-${trial}`, rowStatuses, scoreStatus, 'max');
    if (paired) addChangeReduction(trial);
    addKernel(`store-score-${trial}`, {
      variant: paired ? 'store-trial-change' : 'store-baseline-score',
      invocationCount: 1,
      bindings: [
        readBinding('reducedScore', reducedScore),
        readBinding('scoreStatus', scoreStatus),
        writeBinding('trialChanges', trialChanges),
        ...(paired ? [readBinding('reducedChange', reducedChange)] : [])
      ],
      declarations: `${GET_NAN_WGSL}
override SCORE_LIMIT: f32;
${paired ? 'override TRIAL_INDEX: u32;' : 'override SCORE_RESTORE: f32;'}`,
      constants: {
        SCORE_LIMIT: scoreLimit,
        ...(paired ? {TRIAL_INDEX: trial} : {SCORE_RESTORE: restoreFactor})
      },
      body: /* wgsl */ `let score = reducedScore[reducedScoreOffset];
  let rowStatus = scoreStatus[scoreStatusOffset];
  var result = getNaN();
  if ((rowStatus == 0u || (rowStatus == 1u && score > 0.0)) && score <= SCORE_LIMIT) {
    ${paired ? 'result = reducedChange[reducedChangeOffset];' : 'result = score * SCORE_RESTORE;'}
  }
  trialChanges[trialChangesOffset${paired ? ' + TRIAL_INDEX' : ''}] = result;`
    });
  };

  addKernel('copy-features', {
    variant: 'copy-features',
    invocationCount: rowCount * featureCount,
    bindings: [
      readBinding('features', features),
      writeBinding('permutedFeatures', permutedFeatures)
    ],
    body: 'permutedFeatures[permutedFeaturesOffset + index] = features[featuresOffset + index];'
  });
  addKernel('row-indices', {
    variant: 'row-indices',
    invocationCount: rowCount,
    bindings: [writeBinding('rowIds', rowIds)],
    body: 'rowIds[rowIdsOffset + index] = index;'
  });
  if (blockOrder) {
    addSort(
      'sort-canonical-blocks',
      blockOrder.keys,
      rowIds,
      blockOrder.canonicalKeys,
      blockOrder.canonicalRows
    );
  }
  addPredictionScore(features, 0);

  for (let featureIndex = 0; featureIndex < featureCount; featureIndex++) {
    for (let repeatIndex = 0; repeatIndex < repeatCount; repeatIndex++) {
      const trial = 1 + featureIndex * repeatCount + repeatIndex;
      addKernel(`random-keys-${trial}`, {
        variant: 'philox-row-keys',
        invocationCount: rowCount,
        bindings: [readBinding('parameters', parameters), writeBinding('randomKeys', randomKeys)],
        declarations: `${PHILOX_WGSL}\noverride FEATURE_INDEX: u32;\noverride REPEAT_INDEX: u32;`,
        constants: {FEATURE_INDEX: featureIndex, REPEAT_INDEX: repeatIndex},
        body: /* wgsl */ `let seed = vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  randomKeys[randomKeysOffset + index] = philox4x32(
    vec4<u32>(index, REPEAT_INDEX, FEATURE_INDEX + 1u, ${PERMUTATION_IMPORTANCE_ORDER_PURPOSE}u), seed).x;`
      });
      addSort(`sort-random-${trial}`, randomKeys, rowIds, orderedKeys, randomRows);
      if (blockOrder) {
        addKernel(`random-block-keys-${trial}`, {
          variant: 'random-block-keys',
          invocationCount: rowCount,
          bindings: [
            readBinding('randomRows', randomRows),
            readBinding('blockIds', blockOrder.keys),
            writeBinding('randomBlockKeys', blockOrder.randomBlockKeys)
          ],
          body: /* wgsl */ `let sourceRow = randomRows[randomRowsOffset + index];
  randomBlockKeys[randomBlockKeysOffset + index] = blockIds[blockIdsOffset + sourceRow];`
        });
        // Stable grouping keeps the random ordering inside each individual block.
        addSort(
          `sort-shuffled-blocks-${trial}`,
          blockOrder.randomBlockKeys,
          randomRows,
          orderedKeys,
          blockOrder.shuffledRows
        );
      }
      addKernel(`permute-${trial}`, {
        variant: blockOrder ? 'permute-within-block' : 'permute-global',
        invocationCount: rowCount,
        bindings: [
          readBinding('features', features),
          readBinding('shuffledRows', blockOrder?.shuffledRows ?? randomRows),
          writeBinding('permutedFeatures', permutedFeatures),
          ...(blockOrder
            ? [
                readBinding('canonicalRows', blockOrder.canonicalRows),
                readBinding('canonicalKeys', blockOrder.canonicalKeys)
              ]
            : [])
        ],
        declarations: 'override FEATURE_OFFSET: u32;',
        constants: {FEATURE_OFFSET: featureIndex * rowCount},
        body: /* wgsl */ `let shuffledRow = shuffledRows[shuffledRowsOffset + index];
  ${
    blockOrder
      ? /* wgsl */ `let destinationRow = canonicalRows[canonicalRowsOffset + index];
  let hasBlock = canonicalKeys[canonicalKeysOffset + index] != 0xffffffffu;
  let sourceRow = select(destinationRow, shuffledRow, hasBlock);`
      : 'let destinationRow = index;\n  let sourceRow = shuffledRow;'
  }
  permutedFeatures[permutedFeaturesOffset + FEATURE_OFFSET + destinationRow] =
    features[featuresOffset + FEATURE_OFFSET + sourceRow];`
      });
      addPredictionScore(permutedFeatures, trial);
    }
    if (featureIndex + 1 < featureCount) {
      addKernel(`restore-feature-${featureIndex}`, {
        variant: 'restore-feature',
        invocationCount: rowCount,
        bindings: [
          readBinding('features', features),
          writeBinding('permutedFeatures', permutedFeatures)
        ],
        declarations: 'override FEATURE_OFFSET: u32;',
        constants: {FEATURE_OFFSET: featureIndex * rowCount},
        body: /* wgsl */ `let element = FEATURE_OFFSET + index;
  permutedFeatures[permutedFeaturesOffset + element] = features[featuresOffset + element];`
      });
    }
  }

  addKernel('summarize', {
    variant: 'summarize-repeats',
    invocationCount: featureCount,
    bindings: [
      readBinding('trialChanges', trialChanges),
      writeBinding('baselineScore', output.baselineScore),
      writeBinding('mean', output.mean),
      writeBinding('standardDeviation', output.standardDeviation),
      writeBinding('validity', output.validity)
    ],
    declarations: `${FINITE_SCORE_WGSL}
override REPEAT_COUNT: u32;
override SCORE_LIMIT: f32;
override SCORE_RESTORE: f32;`,
    constants: {REPEAT_COUNT: repeatCount, SCORE_LIMIT: scoreLimit, SCORE_RESTORE: restoreFactor},
    body: SUMMARIZE_PERMUTATION_SCORES_WGSL
  });
  nodes.push(
    ...new GPUReduction({
      id: `${scope}-complete`,
      input: output.validity,
      output: output.status.complete,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  return nodes;
}
