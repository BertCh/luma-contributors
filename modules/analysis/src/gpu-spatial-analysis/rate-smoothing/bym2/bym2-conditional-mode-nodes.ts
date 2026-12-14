// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {validateGPUStorageBindingByteLength} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createWeightsLossNodes,
  getWeightsLossSources
} from '../../spatial-weights/spatial-weights-loss';
import {
  getBYM2InitializationWGSL,
  getBYM2IterationWGSL,
  getBYM2StateLayout
} from './bym2-conditional-mode-kernels';
import type {GPUBYM2ConditionalMode} from './gpu-bym2-conditional-mode';

const OPERATION = 'GPUBYM2ConditionalMode';
const SOLVE_WORKGROUP_SIZE = 32;

/** @internal Bounded setup and Newton steps, followed by fixed-row and scalar publication. */
export function getBYM2ConditionalModeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUBYM2ConditionalMode
): GPUCommandNode<Parameters>[] {
  const {id, props, maximumIterations} = contributor;
  const rowCount = props.counts.length;
  const {stateLength, declarations} = getBYM2StateLayout(rowCount, maximumIterations);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'fit state',
    stateLength * Float32Array.BYTES_PER_ELEMENT,
    'use fewer input areas'
  );
  const fitState = createContributorTransientView(
    graph,
    `${id}-internal-fit-state`,
    'float32',
    stateLength
  );
  const weightsLoss = createContributorTransientView(
    graph,
    `${id}-internal-weights-loss`,
    'uint32',
    1
  );
  const stateRead: WGSLKernelBinding = {
    name: 'fitState',
    view: fitState,
    type: 'f32',
    access: 'read'
  };
  const stateWrite: WGSLKernelBinding = {...stateRead, access: 'read_write'};
  const loss = getWeightsLossSources([props.weights], id, true);
  const inheritedIncomplete = props.weights.status?.inputIncomplete;
  const lossFlags = [...loss.overflow, ...loss.candidateOverflow];
  if (inheritedIncomplete) lossFlags.push(inheritedIncomplete);
  const nodes = createWeightsLossNodes(
    graph,
    `${id}-weights-loss`,
    [...new Set(lossFlags)],
    weightsLoss,
    false,
    loss.complete
  );
  const initialization = getBYM2InitializationWGSL(
    rowCount,
    props.weights.neighbors.length,
    stateLength
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      // contract-allow: single-invocation reference tier
      // GPU_BYM2_MAXIMUM_ROW_COUNT = 16 and GPU_BYM2_MAXIMUM_SLOT_COUNT = 256.
      invocationCount: 1,
      workgroupSize: SOLVE_WORKGROUP_SIZE,
      bindings: [
        stateWrite,
        {name: 'weightsLoss', view: weightsLoss, type: 'u32', access: 'read'},
        {name: 'counts', view: props.counts, type: 'u32', access: 'read'},
        {name: 'expectedCounts', view: props.expectedCounts, type: 'f32', access: 'read'},
        {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
        {name: 'rowOffsets', view: props.weights.offsets, type: 'u32', access: 'read'},
        {name: 'neighbors', view: props.weights.neighbors, type: 'u32', access: 'read'},
        {name: 'weights', view: props.weights.weights, type: 'f32', access: 'read'}
      ],
      declarations: declarations + initialization.declarations,
      body: initialization.body
    })
  );
  if (maximumIterations > 0) {
    const gate = createWGSLDispatchGate(graph, {
      id: `${id}-internal-dispatch`,
      operation: OPERATION,
      shapes: [[1, SOLVE_WORKGROUP_SIZE]]
    });
    const iteration = getBYM2IterationWGSL(rowCount);
    for (let round = 0; round < maximumIterations; round++) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-gate-${round}`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [stateRead, gate.binding],
          declarations,
          body: /* wgsl */ `
if (getFitValue(VALIDITY) == 1.0 && getFitValue(CONVERGED) == 0.0) {
  ${gate.armWGSL}
} else {
  ${gate.disarmWGSL}
}`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-newton-${round}`,
          operation: OPERATION,
          // contract-allow: single-invocation reference tier
          // GPU_BYM2_MAXIMUM_ROW_COUNT = 16 bounds the dense system to order 31.
          invocationCount: 1,
          workgroupSize: SOLVE_WORKGROUP_SIZE,
          ...gate.getGate(0),
          bindings: [stateWrite],
          declarations: declarations + iteration.declarations,
          body: iteration.body
        })
      );
    }
  }

  const {output} = props;
  const {status} = output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-effects`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        stateRead,
        {
          name: 'structuredOutput',
          view: output.structuredEffects,
          type: 'f32',
          access: 'read_write'
        },
        {
          name: 'unstructuredOutput',
          view: output.unstructuredEffects,
          type: 'f32',
          access: 'read_write'
        },
        {name: 'logRiskOutput', view: output.logRelativeRisks, type: 'f32', access: 'read_write'},
        {name: 'fittedOutput', view: output.fittedCounts, type: 'f32', access: 'read_write'}
      ],
      declarations,
      body: /* wgsl */ `
let valid = getFitValue(VALIDITY) == 1.0;
let structured = getFitValue(STRUCTURED + index);
let unstructured = getFitValue(UNSTRUCTURED + index);
structuredOutput[structuredOutputOffset + index] = select(getNaN(), structured, valid);
unstructuredOutput[unstructuredOutputOffset + index] = select(getNaN(), unstructured, valid);
logRiskOutput[logRiskOutputOffset + index] = select(getNaN(), structured + unstructured, valid);
fittedOutput[fittedOutputOffset + index] = select(getNaN(), getFitValue(MEANS + index), valid);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        stateRead,
        {name: 'validityOutput', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'iterationOutput', view: status.iterationCount, type: 'u32', access: 'read_write'},
        {name: 'convergedOutput', view: status.converged, type: 'u32', access: 'read_write'},
        {
          name: 'limitOutput',
          view: status.iterationLimitReached,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'incompleteOutput', view: status.inputIncomplete, type: 'u32', access: 'read_write'}
      ],
      declarations,
      body: /* wgsl */ `
let valid = getFitValue(VALIDITY) == 1.0;
let converged = valid && getFitValue(CONVERGED) == 1.0;
let iterations = u32(getFitValue(ITERATION_COUNT));
validityOutput[validityOutputOffset] = u32(valid);
iterationOutput[iterationOutputOffset] = iterations;
convergedOutput[convergedOutputOffset] = u32(converged);
limitOutput[limitOutputOffset] = u32(valid && !converged && iterations == MAXIMUM_ITERATIONS);
incompleteOutput[incompleteOutputOffset] = u32(getFitValue(INPUT_INCOMPLETE));
`
    })
  );
  return nodes;
}
