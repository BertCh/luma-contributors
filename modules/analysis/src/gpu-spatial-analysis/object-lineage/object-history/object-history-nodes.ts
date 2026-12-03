// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUGather,
  GPUUint32Gather,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUBayesianChangeAccumulation} from '../../bayesian-change/index';
import {read, write, type AddLineageKernel} from '../object-lineage-kernels';
import {GPU_OBJECT_LINEAGE_NO_ROW} from '../object-lineage-types';
import type {GPUObjectLineageChangeProps} from './gpu-object-lineage-change';
import {
  COMBINE_LIKELIHOODS_WGSL,
  getCombineLikelihoodsBody,
  getLookupHistoryBody,
  HISTORY_KEY_WGSL,
  LOOKUP_HISTORY_WGSL,
  PACK_HISTORY_KEYS_WGSL,
  SEARCH_HISTORY_WGSL,
  WRITE_LIKELIHOODS_WGSL
} from './object-history-kernels';
import {OBJECT_LINEAGE_CHANGE_ID} from './object-history-parameters';

export function createObjectHistoryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUObjectLineageChangeProps
): readonly GPUCommandNode<Parameters>[] {
  const {lineage, output, epochCount, mask} = props;
  const {history} = lineage;
  const {status} = output;
  const rowCount = mask.length;
  const observationCount = history.objectIds.length;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add: AddLineageKernel<Parameters> = (variant, options) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: OBJECT_LINEAGE_CHANGE_ID,
        variant,
        ...options
      })
    );
  };
  const completenessBindings = [
    read('lineageComplete', lineage.status.complete),
    write('complete', status.complete),
    write('inputIncomplete', status.inputIncomplete)
  ];
  if (rowCount === 0) {
    add('empty-status', {
      bindings: [
        ...completenessBindings,
        write('invalidCount', status.invalidCount),
        write('approximation', status.approximation)
      ],
      invocationCount: 1,
      body: /* wgsl */ `
  let certified = lineageComplete[lineageCompleteOffset] == 1u;
  complete[completeOffset] = u32(certified);
  inputIncomplete[inputIncompleteOffset] = u32(!certified);
  invalidCount[invalidCountOffset] = 0u;
  approximation[approximationOffset] = 0u;`
    });
    return nodes;
  }

  const slotDestinations = [
    write('observationRows', output.observationRows),
    write('observationStates', output.observationStates)
  ];
  if (observationCount > 0) {
    const historyKeys = createTransientView(graph, `${id}-history-keys`, 'uint32', observationCount);
    add('pack-keys', {
      bindings: [
        read('historyObjectIds', history.objectIds),
        read('historyEpochs', history.epochs),
        write('historyKeys', historyKeys)
      ],
      invocationCount: observationCount,
      declarations: HISTORY_KEY_WGSL,
      body: PACK_HISTORY_KEYS_WGSL
    });
    add('lookup-history', {
      bindings: [
        read('objectIds', props.objectIds),
        read('coverageMask', mask),
        read('historyKeys', historyKeys),
        read('historyRows', history.observationRows),
        ...slotDestinations
      ],
      invocationCount: rowCount,
      declarations: SEARCH_HISTORY_WGSL,
      body: getLookupHistoryBody(epochCount, observationCount)
    });
  } else {
    add('lookup-empty-history', {
      bindings: slotDestinations,
      invocationCount: rowCount,
      declarations: LOOKUP_HISTORY_WGSL,
      body: 'writeSlot(index, INVALID, NO_ROW);'
    });
  }

  nodes.push(
    ...new GPUUint32Gather({
      id: `${id}-gather-semantics`,
      source: props.semanticLabels,
      indices: output.observationRows,
      output: output.semanticLabels,
      invalidValue: GPU_OBJECT_LINEAGE_NO_ROW
    }).getCommandNodes(graph),
    ...new GPUGather({
      id: `${id}-gather-appearance`,
      source: props.appearanceEvidence,
      indices: output.observationRows,
      output: output.appearanceEvidence
    }).getCommandNodes(graph)
  );

  const likelihoods = createTransientView(graph, `${id}-likelihoods`, 'float32x3', rowCount);
  const likelihoodDestination = write('likelihoods', likelihoods);
  if (observationCount > 0) {
    add('combine-likelihoods', {
      bindings: [
        read('observationRows', output.observationRows),
        read('observationStates', output.observationStates),
        read('semanticLabels', output.semanticLabels),
        read('appearanceEvidence', output.appearanceEvidence),
        read('semanticLikelihoods', props.semanticLikelihoods),
        read('missedLikelihoods', props.missedLikelihoods),
        likelihoodDestination
      ],
      invocationCount: rowCount,
      declarations: COMBINE_LIKELIHOODS_WGSL,
      body: getCombineLikelihoodsBody(epochCount, observationCount)
    });
  } else {
    add('empty-history-likelihoods', {
      bindings: [likelihoodDestination],
      invocationCount: rowCount,
      declarations: WRITE_LIKELIHOODS_WGSL,
      body: 'writeLikelihoods(index, INVALID_LIKELIHOODS);'
    });
  }

  const bayesianComplete = createTransientView(graph, `${id}-bayesian-complete`, 'uint32', 1);
  const bayesian = new GPUBayesianChangeAccumulation({
    id: `${id}-bayesian`,
    epochCount,
    priors: props.priors,
    likelihoods,
    output: {
      posterior: output.posterior,
      validity: output.validity,
      status: {
        complete: bayesianComplete,
        approximation: status.approximation,
        invalidCount: status.invalidCount
      }
    }
  });
  nodes.push(...bayesian.getCommandNodes(graph));
  add('publish-status', {
    bindings: [...completenessBindings, read('bayesianComplete', bayesianComplete)],
    invocationCount: 1,
    body: /* wgsl */ `
  let certified = lineageComplete[lineageCompleteOffset] == 1u;
  complete[completeOffset] = u32(certified && bayesianComplete[bayesianCompleteOffset] == 1u);
  inputIncomplete[inputIncompleteOffset] = u32(!certified);`
  });
  return nodes;
}
