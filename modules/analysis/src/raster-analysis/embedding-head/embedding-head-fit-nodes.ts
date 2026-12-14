// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GPUDenseNetwork} from '../../analysis-core/dense-network/index';
import {getDenseNetworkControlCount} from '../../analysis-core/dense-network/dense-network-parameters';
import {GPUAdamStep} from '../../analysis-core/kernels/gpu-adam-step';
import {GPUFittingGradientSums} from '../../analysis-core/kernels/gpu-fitting-gradient-sums';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL, rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {RasterEmbeddingHeadPlan} from './embedding-head-parameters';
import {
  EMBEDDING_HEAD_LINEAR_RANGE_WGSL,
  EMBEDDING_HEAD_LOG_ONE_PLUS_WGSL,
  EMBEDDING_HEAD_SOFTMAX_WGSL
} from './embedding-head-wgsl';
import type {EmbeddingHeadFitSnapshot} from './gpu-raster-embedding-head';

const OPERATION = 'GPURasterEmbeddingHead';

export function getEmbeddingHeadFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: RasterEmbeddingHeadPlan,
  pixelCount: number,
  props: EmbeddingHeadFitSnapshot
): readonly GPUCommandNode<Parameters>[] {
  const {layout, layers, kind} = plan;
  const {inputWidth, outputWidth, parameterCount} = layout;
  const {vectors, validity, pixelRows, targets, initialWeights, maximumIterations, output} = props;
  const {weights, lossHistory, status} = output;
  const rowCount = pixelRows.length;
  const classification = kind === 'classification';
  const linearClassifier = classification && layers.length === 1;
  const inRange = linearClassifier ? 'embeddingHeadLinearValueInRange' : 'finite';
  const rangeDeclarations = linearClassifier ? EMBEDDING_HEAD_LINEAR_RANGE_WGSL : '';
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const node = (description: Omit<WGSLKernelProps<Parameters>, 'operation'>) =>
    createWGSLKernelNode(graph, {...description, operation: OPERATION});
  const firstMoment = scratch('first-moment', parameterCount);
  const secondMoment = scratch('second-moment', parameterCount);
  const controls = scratch('dense-controls', getDenseNetworkControlCount(layers.length));
  const rows = scratch('labelled-vectors', rowCount * inputWidth);
  const included = words('included', rowCount);
  const validCount = words('valid-count', 1);
  const representativeRows = words('representative-rows', rowCount);
  const representative = words('representative-row', 1);
  const scores = scratch('scores', rowCount * outputWidth);
  const adjoints = scratch('output-adjoints', rowCount * outputWidth);
  const rowLosses = scratch('row-losses', rowCount);
  const summedLoss = scratch('summed-loss', 1);
  const loss = scratch('certified-loss', 1);
  const forwardComplete = words('forward-complete', 1);
  const optimizerInvalid = words('optimizer-invalid', 1);
  const nodes: GPUCommandNode<Parameters>[] = [
    node({
      id: `${id}-reset`,
      variant: 'reset-model-moments-history-and-status',
      invocationCount: Math.max(parameterCount, maximumIterations + 1),
      bindings: [
        rasterBinding('initialWeights', initialWeights),
        rasterBinding('weights', weights, true),
        rasterBinding('firstMoment', firstMoment, true),
        rasterBinding('secondMoment', secondMoment, true),
        rasterBinding('lossHistory', lossHistory, true),
        rasterBinding('iterations', status.iterationCount, true),
        rasterBinding('converged', status.converged, true),
        rasterBinding('limited', status.iterationLimitReached, true)
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `if (index < ${parameterCount}u) {
    weights[weightsOffset + index] = initialWeights[initialWeightsOffset + index];
    firstMoment[firstMomentOffset + index] = 0.0;
    secondMoment[secondMomentOffset + index] = 0.0;
  }
  if (index <= ${maximumIterations}u) { lossHistory[lossHistoryOffset + index] = missing(); }
  if (index == 0u) {
    iterations[iterationsOffset] = 0u;
    converged[convergedOffset] = 0u;
    limited[limitedOffset] = 0u;
  }`
    }),
    createFillNode(graph, {
      id: `${id}-initialize-dense-controls`,
      operation: OPERATION,
      view: controls,
      type: 'f32',
      value: '1.0'
    }),
    node({
      id: `${id}-gather-labelled-pixels`,
      variant: 'gather-finite-labelled-embeddings',
      invocationCount: rowCount,
      bindings: [
        rasterBinding('pixelRows', pixelRows),
        rasterBinding('targets', targets),
        rasterBinding('vectors', vectors),
        ...(validity ? [rasterBinding('mask', validity)] : []),
        rasterBinding('included', included, true),
        rasterBinding('representativeRows', representativeRows, true)
      ],
      declarations: RASTER_FINITE_WGSL + rangeDeclarations,
      body: `let pixel = pixelRows[pixelRowsOffset + index];
  var usable = pixel < ${pixelCount}u;
  ${validity ? 'if (usable) { usable = mask[maskOffset + pixel] != 0u; }' : ''}
  ${
    classification
      ? `usable = usable && targets[targetsOffset + index] < ${outputWidth}u;`
      : `for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    if (!finite(targets[targetsOffset + index * ${outputWidth}u + channel])) { usable = false; break; }
  }`
  }
  if (usable) {
    for (var dimension = 0u; dimension < ${inputWidth}u; dimension++) {
      if (!${inRange}(vectors[vectorsOffset + pixel * ${inputWidth}u + dimension])) { usable = false; break; }
    }
  }
  included[includedOffset + index] = u32(usable);
  representativeRows[representativeRowsOffset + index] = select(0xffffffffu, index, usable);`
    }),
    ...new GPUReduction({
      id: `${id}-count-labelled-pixels`,
      input: included,
      output: validCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-first-labelled-pixel`,
      input: representativeRows,
      output: representative,
      operation: 'min'
    }).getCommandNodes(graph),
    node({
      id: `${id}-prepare-labelled-vectors`,
      variant: 'pad-excluded-rows-with-a-valid-embedding',
      invocationCount: rowCount * inputWidth,
      bindings: [
        rasterBinding('vectors', vectors),
        rasterBinding('pixelRows', pixelRows),
        rasterBinding('included', included),
        rasterBinding('representative', representative),
        rasterBinding('validCount', validCount),
        rasterBinding('rows', rows, true)
      ],
      // The dense network requires a fixed batch shape. Replicating a participating embedding
      // keeps the forward certificate independent of excluded rows. Their loss and adjoints stay zero.
      body: `if (validCount[validCountOffset] == 0u) { return; }
  let row = index / ${inputWidth}u;
  let observation = select(representative[representativeOffset], row, included[includedOffset + row] != 0u);
  let pixel = pixelRows[pixelRowsOffset + observation];
  rows[rowsOffset + index] = vectors[vectorsOffset + pixel * ${inputWidth}u + index % ${inputWidth}u];`
    })
  ];

  const forward = new GPUDenseNetwork({
    id: `${id}-forward`,
    rowCount,
    inputWidth,
    layers,
    inputs: rows,
    parameters: weights,
    controls,
    output: {predictions: scores, status: {complete: forwardComplete}}
  }).getCommandNodes(graph);

  const objective = node({
    id: `${id}-objective`,
    variant: classification ? 'cross-entropy-and-adjoint' : 'mean-square-and-adjoint',
    invocationCount: rowCount,
    bindings: [
      rasterBinding('scores', scores),
      rasterBinding('targets', targets),
      rasterBinding('validCount', validCount),
      rasterBinding('included', included),
      rasterBinding('rowLosses', rowLosses, true),
      rasterBinding('adjoints', adjoints, true)
    ],
    declarations:
      EMBEDDING_HEAD_SOFTMAX_WGSL + (classification ? EMBEDDING_HEAD_LOG_ONE_PLUS_WGSL : ''),
    body: `let start = index * ${outputWidth}u;
  if (included[includedOffset + index] == 0u) {
    rowLosses[rowLossesOffset + index] = 0.0;
    for (var channel = 0u; channel < ${outputWidth}u; channel++) {
      adjoints[adjointsOffset + start + channel] = 0.0;
    }
    return;
  }
  ${
    classification
      ? `let classIndex = targets[targetsOffset + index];
  var peakIndex = 0u;
  var largest = scores[scoresOffset + start];
  for (var channel = 1u; channel < ${outputWidth}u; channel++) {
    let logit = scores[scoresOffset + start + channel];
    if (logit > largest) { largest = logit; peakIndex = channel; }
  }
  var nonPeakMass = 0.0;
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    if (channel != peakIndex) {
      nonPeakMass += embeddingHeadSoftmaxTerm(scores[scoresOffset + start + channel], largest);
    }
  }
  let inverseCount = 1.0 / f32(validCount[validCountOffset]);
  let correct = scores[scoresOffset + start + classIndex];
  let margin = largest - correct;
  var meanMargin = margin * inverseCount;
  if (!finite(margin)) { meanMargin = largest * inverseCount - correct * inverseCount; }
  rowLosses[rowLossesOffset + index] = embeddingHeadLogOnePlus(nonPeakMass) * inverseCount + meanMargin;
  let adjointScale = inverseCount / (1.0 + nonPeakMass);
  var otherClassMass = 0.0;
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    if (channel != classIndex) {
      let mass = embeddingHeadSoftmaxTerm(scores[scoresOffset + start + channel], largest);
      adjoints[adjointsOffset + start + channel] = mass * adjointScale;
      otherClassMass += mass;
    }
  }
  adjoints[adjointsOffset + start + classIndex] = -otherClassMass * adjointScale;
  `
      : `let termCount = f32(validCount[validCountOffset] * ${outputWidth}u);
  let rootTermCount = sqrt(termCount);
  var rowLoss = 0.0;
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    let residual = scores[scoresOffset + start + channel] - targets[targetsOffset + start + channel];
    let scaled = residual / rootTermCount;
    rowLoss += scaled * scaled;
    adjoints[adjointsOffset + start + channel] = (residual / termCount) * 2.0;
  }
  rowLosses[rowLossesOffset + index] = rowLoss;`
  }`
  });
  const reduction = new GPUFittingGradientSums({
    id: `${id}-loss-sum`,
    rowCount,
    parameterCount: 1,
    gradients: rowLosses,
    output: {sums: summedLoss}
  }).getCommandNodes(graph);

  const certifyLoss = node({
    id: `${id}-certify-loss`,
    variant: 'certify-finite-model-objective',
    invocationCount: 1,
    bindings: [
      rasterBinding('summedLoss', summedLoss),
      rasterBinding('forwardComplete', forwardComplete),
      rasterBinding('loss', loss, true)
    ],
    declarations: RASTER_FINITE_WGSL,
    body: `let objective = summedLoss[summedLossOffset];
  let usable = forwardComplete[forwardCompleteOffset] == 1u && finite(objective);
  loss[lossOffset] = select(missing(), objective, usable);`
  });

  const evaluation = [...forward, objective, ...reduction, certifyLoss];
  let updates: readonly GPUCommandNode<Parameters>[] = [];
  let adamControl: GPUCommandNode<Parameters> | undefined;
  let adamUpdate: GPUCommandNode<Parameters> | undefined;
  if (maximumIterations > 0) {
    const parameterGradients = scratch('parameter-gradients', parameterCount);
    const backward = new GPUDenseNetwork({
      id: `${id}-backward`,
      rowCount,
      inputWidth,
      layers,
      inputs: rows,
      parameters: weights,
      controls,
      output: {
        predictions: scratch('backward-predictions', rowCount * outputWidth),
        status: {complete: words('backward-complete', 1)}
      },
      backward: {
        outputGradients: adjoints,
        parameterGradients,
        inputGradients: scratch('input-gradients', rowCount * inputWidth)
      }
    }).getCommandNodes(graph);
    [adamControl, adamUpdate] = new GPUAdamStep({
      id: `${id}-adam`,
      gradients: parameterGradients,
      loss,
      parameters: props.adamParameters,
      maximumIterations,
      output: {
        weights,
        firstMoment,
        secondMoment,
        lossHistory,
        status: {
          iterationCount: status.iterationCount,
          converged: status.converged,
          iterationLimitReached: status.iterationLimitReached,
          invalidCount: optimizerInvalid
        }
      }
    }).getCommandNodes(graph);

    // The dense certificate includes input gradients, which Adam doesn't consume.
    // Certify the parameter gradient directly. Evaluation certifies the model and its loss.
    updates = [
      ...evaluation,
      ...backward,
      node({
        id: `${id}-check-parameter-gradients`,
        variant: 'check-finite-parameter-gradients',
        invocationCount: parameterCount,
        bindings: [
          rasterBinding('gradients', parameterGradients),
          {name: 'invalid', view: optimizerInvalid, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations: RASTER_FINITE_WGSL,
        body: `if (!finite(gradients[gradientsOffset + index])) { atomicStore(&invalid[invalidOffset], 1u); }`
      })
    ];
  }

  const checkOptimizer = node({
    id: `${id}-check-optimizer`,
    variant: 'check-finite-optimizer-state',
    invocationCount: parameterCount,
    bindings: [
      rasterBinding('weights', weights),
      rasterBinding('firstMoment', firstMoment),
      rasterBinding('secondMoment', secondMoment),
      {name: 'invalid', view: optimizerInvalid, type: 'atomic<u32>', access: 'read_write'}
    ],
    declarations: RASTER_FINITE_WGSL + rangeDeclarations,
    body: `if (!(${inRange}(weights[weightsOffset + index]) &&
    finite(firstMoment[firstMomentOffset + index]) && finite(secondMoment[secondMomentOffset + index]))) {
    atomicStore(&invalid[invalidOffset], 1u);
  }`
  });

  // Each condition carries the original one-dimensional workgroup count. Use alternate
  // buffers so a round's advance dispatch can write the next round's indirect commands.
  const evaluationPasses = [
    ...evaluation,
    ...updates,
    checkOptimizer,
    ...(adamControl ? [adamControl] : [])
  ];
  const workgroupCounts = [
    ...new Set(
      evaluationPasses.map(pass => {
        const count = pass.workload?.maximumWorkgroupCount ?? 0;
        validateRequirement(
          id,
          pass.type === 'compute' &&
            !pass.condition &&
            pass.workload?.commandCount === 1 &&
            count > 0 &&
            count <= graph.device.limits.maxComputeWorkgroupsPerDimension,
          `fit pass ${pass.id} must use one ungated 1-D dispatch within maxComputeWorkgroupsPerDimension`
        );
        return count;
      })
    )
  ];
  const slotCount = workgroupCounts.length;
  const slotsPerBank = slotCount * Math.ceil((maximumIterations + 1) / 2);
  const dispatchBanks = ['even', 'odd'].map(parity =>
    createTransientView(
      graph,
      `${id}-${parity}-round-dispatch`,
      'uint32',
      3 * slotsPerBank,
      Buffer.STORAGE | Buffer.INDIRECT
    )
  );
  const groupCounts = `const ROUND_GROUPS = array<u32, ${slotCount}>(${workgroupCounts.map(count => `${count}u`).join(', ')});`;
  const adamCondition = adamUpdate?.condition;
  const adamDispatch =
    adamCondition?.source === 'gpu'
      ? graph.createDataView(adamCondition.buffer, {
          format: 'uint32',
          length: 3,
          byteOffset: adamCondition.byteOffset
        })
      : undefined;
  validateRequirement(
    id,
    !adamUpdate || adamDispatch !== undefined,
    'GPUAdamStep must supply one writable indirect dispatch'
  );
  nodes.push(
    createFillNode(graph, {
      id: `${id}-reset-invalid`,
      operation: OPERATION,
      view: optimizerInvalid,
      type: 'u32',
      value: '0u'
    }),
    checkOptimizer,
    node({
      id: `${id}-initialize-gate`,
      variant: 'clear-all-rounds-and-arm-first-if-usable',
      invocationCount: slotsPerBank,
      bindings: [
        rasterBinding('validCount', validCount),
        rasterBinding('invalid', optimizerInvalid),
        rasterBinding('evenDispatch', dispatchBanks[0], true),
        rasterBinding('oddDispatch', dispatchBanks[1], true),
        ...(adamDispatch ? [rasterBinding('adamDispatch', adamDispatch, true)] : [])
      ],
      declarations: groupCounts,
      body: `let nonempty = validCount[validCountOffset] != 0u;
  var groups = 0u;
  if (nonempty && invalid[invalidOffset] == 0u && index < ${slotCount}u) {
    groups = ROUND_GROUPS[index];
  }
  let word = index * 3u;
  evenDispatch[evenDispatchOffset + word] = groups;
  oddDispatch[oddDispatchOffset + word] = 0u;
  evenDispatch[evenDispatchOffset + word + 1u] = 1u;
  oddDispatch[oddDispatchOffset + word + 1u] = 1u;
  evenDispatch[evenDispatchOffset + word + 2u] = 1u;
  oddDispatch[oddDispatchOffset + word + 2u] = 1u;
  ${
    adamDispatch
      ? `if (index == 0u) {
    adamDispatch[adamDispatchOffset] = 0u;
    adamDispatch[adamDispatchOffset + 1u] = 1u;
    adamDispatch[adamDispatchOffset + 2u] = 1u;
  }`
      : ''
  }`
    })
  );

  function gateRound(pass: GPUCommandNode<Parameters>, round: number): GPUCommandNode<Parameters> {
    const roundId = `${pass.id}-round-${round}`;
    const slot = workgroupCounts.indexOf(pass.workload?.maximumWorkgroupCount ?? 0);
    validateRequirement(
      id,
      pass.type === 'compute' && slot >= 0,
      `fit pass ${pass.id} must have a round dispatch slot`
    );
    const bank = dispatchBanks[round % 2];
    const word = 3 * (Math.floor(round / 2) * slotCount + slot);
    return {
      ...pass,
      id: roundId,
      condition: {
        id: `${roundId}-dispatch`,
        source: 'gpu',
        mode: 'indirect',
        buffer: bank.buffer,
        byteOffset: bank.byteOffset + 4 * word
      },
      resources: [...(pass.resources ?? []), {buffer: bank, usage: 'indirect'}]
    };
  }
  if (adamControl && adamUpdate && adamDispatch) {
    for (let round = 0; round < maximumIterations; round++) {
      const nextRound = round + 1;
      const nextBank = dispatchBanks[nextRound % 2];
      const nextWord = 3 * Math.floor(nextRound / 2) * slotCount;
      const advance = node({
        id: `${id}-gate-next`,
        variant: 'arm-next-round-if-still-fitting',
        invocationCount: slotCount,
        bindings: [
          rasterBinding('converged', status.converged),
          rasterBinding('invalid', optimizerInvalid),
          rasterBinding('nextDispatch', nextBank, true),
          rasterBinding('adamDispatch', adamDispatch, true)
        ],
        declarations: groupCounts + '\noverride NEXT_ROUND_WORD: u32;',
        constants: {NEXT_ROUND_WORD: nextWord},
        body: `if (converged[convergedOffset] == 0u && invalid[invalidOffset] == 0u) {
    nextDispatch[nextDispatchOffset + NEXT_ROUND_WORD + index * 3u] = ROUND_GROUPS[index];
  }
  // Each round starts with the shared Adam update disabled, even if control is skipped.
  if (index == 0u) { adamDispatch[adamDispatchOffset] = 0u; }`
      });
      nodes.push(
        ...updates.map(pass => gateRound(pass, round)),
        gateRound(adamControl, round),
        {...adamUpdate, id: `${adamUpdate.id}-round-${round}`},
        gateRound(checkOptimizer, round),
        gateRound(advance, round)
      );
    }
  }
  nodes.push(...evaluation.map(pass => gateRound(pass, maximumIterations)));
  if (adamControl) nodes.push(gateRound(adamControl, maximumIterations));

  nodes.push(
    node({
      id: `${id}-publish-fit-status`,
      variant: 'publish-fit-status-and-invalid-label-count',
      invocationCount: 1,
      bindings: [
        rasterBinding('invalid', optimizerInvalid),
        rasterBinding('validCount', validCount),
        rasterBinding('complete', status.complete, true),
        rasterBinding('invalidCount', status.invalidCount, true),
        rasterBinding('converged', status.converged, true),
        rasterBinding('limited', status.iterationLimitReached, true),
        ...(maximumIterations === 0
          ? [rasterBinding('loss', loss), rasterBinding('history', lossHistory, true)]
          : [])
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `let count = validCount[validCountOffset];
  var usable = count != 0u && invalid[invalidOffset] == 0u;
  ${
    maximumIterations === 0
      ? `if (usable) {
    let value = loss[lossOffset];
    usable = finite(value);
    history[historyOffset] = select(missing(), value, usable);
  }
  limited[limitedOffset] = u32(usable);`
      : ''
  }
  complete[completeOffset] = u32(usable);
  invalidCount[invalidCountOffset] = ${rowCount}u - count;
  if (!usable) {
    converged[convergedOffset] = 0u;
    limited[limitedOffset] = 0u;
  }`
    })
  );
  return nodes;
}
