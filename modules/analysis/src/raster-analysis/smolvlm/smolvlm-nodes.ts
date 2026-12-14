// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import type {AnalysisWorkgroups} from '../../analysis-core/kernels/analysis-dispatch';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNeuralRotaryTable} from '../../analysis-core/neural-kernels/index';
import {GPUNeuralTokenSampling} from '../../analysis-core/neural-kernels/decode/index';
import {
  createSamplerPrimitiveGate,
  isSamplerPrimitiveDispatch
} from '../../analysis-core/neural-kernels/decode/sampler-dispatch';
import type {resolveSmolVLMProps} from './gpu-smolvlm';
import {createSmolVLMCaches, decodeSmolVLM} from './smolvlm-decoder';
import {
  createSmolVLMKernelContext,
  SMOLVLM_COUNT,
  SMOLVLM_HEALTH,
  SMOLVLM_STATE_WORDS,
  SMOLVLM_STOPPED,
  type SmolVLMFloatView,
  type SmolVLMKernelContext,
  type SmolVLMUintView
} from './smolvlm-kernels';
import {encodeSmolVLMVision} from './smolvlm-vision';

type SmolVLMPlan = ReturnType<typeof resolveSmolVLMProps>;
type SmolVLMPublicationPlan = Pick<
  SmolVLMPlan,
  'id' | 'output' | 'maximumNewTokens' | 'weightMismatch'
>;
type SmolVLMDecodeGate<Parameters> = ReturnType<typeof createSamplerPrimitiveGate<Parameters>>;

/** Chain the model's phases and repeated scratch uses in declaration order. */
export function sequenceSmolVLMNodes<Parameters>(
  nodes: readonly GPUCommandNode<Parameters>[]
): GPUCommandNode<Parameters>[] {
  return nodes.map((node, index) =>
    index === 0
      ? node
      : {
          ...node,
          dependsOn: [...new Set([...(node.dependsOn ?? []), nodes[index - 1].id])]
        }
  );
}

export function createSmolVLMPublicationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SmolVLMPublicationPlan,
  state?: SmolVLMUintView
) {
  const {id, output, maximumNewTokens, weightMismatch} = plan;
  const statusBindings = Object.entries(output.status).map(([name, view]) =>
    getWGSLKernelBinding(name, view, 'read_write')
  );
  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: id,
    invocationCount: state ? 1 : maximumNewTokens,
    bindings: [
      ...statusBindings,
      ...(state
        ? [getWGSLKernelBinding('state', state)]
        : [getWGSLKernelBinding('tokenIds', output.tokenIds, 'read_write')])
    ],
    body: state
      ? `
  let generated = state[stateOffset + ${SMOLVLM_COUNT}u];
  let healthy = state[stateOffset + ${SMOLVLM_HEALTH}u] == 1u;
  let ended = healthy && state[stateOffset + ${SMOLVLM_STOPPED}u] != 0u;
  count[countOffset] = generated;
  complete[completeOffset] = u32(ended);
  converged[convergedOffset] = u32(ended);
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(healthy && !ended && generated == ${maximumNewTokens}u);
  weightMismatch[weightMismatchOffset] = 0u;`
      : `
  tokenIds[tokenIdsOffset + index] = 0xffffffffu;
  if (index == 0u) {
    count[countOffset] = 0u;
    complete[completeOffset] = 0u;
    converged[convergedOffset] = 0u;
    iterationLimitReached[iterationLimitReachedOffset] = 0u;
    weightMismatch[weightMismatchOffset] = ${Number(weightMismatch)}u;
  }`
  });
}

export function appendSmolVLMSampler<Parameters>(
  context: SmolVLMKernelContext<Parameters>,
  plan: Pick<SmolVLMPlan, 'model' | 'samplingParameters'>,
  logits: SmolVLMFloatView,
  token: SmolVLMUintView,
  selected: SmolVLMUintView
) {
  const {samplingParameters} = plan;
  const {device, uints, kernel, state, name, nodes, graph} = context;
  const sampling = samplingParameters ? uints('sampling-parameters', 8) : undefined;
  if (sampling && samplingParameters) {
    kernel('sampling-step-parameters', {
      invocationCount: 8,
      bindings: [
        getWGSLKernelBinding('baseParameters', samplingParameters),
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('sampling', sampling, 'read_write')
      ],
      // The shared parameter packer stores the Philox step at word 6.
      body: `let offset = select(0u, state[stateOffset + ${SMOLVLM_COUNT}u], index == 6u);
  sampling[samplingOffset + index] = baseParameters[baseParametersOffset + index] + offset;`
    });
  }
  nodes.push(
    ...new GPUNeuralTokenSampling({
      id: name('select-token'),
      device,
      vocabularySize: plan.model.vocabularySize,
      logits,
      output: {token, status: {complete: selected}},
      ...(sampling
        ? ({mode: 'sample', parameters: sampling} as const)
        : ({mode: 'greedy'} as const))
    }).getCommandNodes(graph)
  );
}

export function createSmolVLMDecodeGate<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  leaves: readonly GPUCommandNode<Parameters>[]
) {
  const maximumDimension = graph.device.limits.maxComputeWorkgroupsPerDimension;
  const slots = new Map<number, number>();
  const dispatches = leaves.map(node => {
    validateRequirement(
      id,
      node.type === 'compute' && !node.condition,
      `decode node ${node.id} must be a single direct compute dispatch`
    );
    if (isSamplerPrimitiveDispatch(node)) return {node};
    const groups = node.workload?.maximumWorkgroupCount;
    validateRequirement(
      id,
      groups !== undefined && node.workload?.commandCount === 1,
      `decode node ${node.id} must declare one direct compute dispatch with its workgroup count`
    );
    validateCapacity(
      id,
      `decode node ${node.id} flat workgroup count`,
      groups,
      1,
      maximumDimension
    );
    if (!slots.has(groups)) slots.set(groups, slots.size);
    return {node, slot: slots.get(groups)!};
  });
  const fixed = Array.from(slots.keys(), (groups): AnalysisWorkgroups => [groups, 1, 1]);
  const delegated = dispatches.flatMap(({node, slot}) => (slot === undefined ? [node] : []));
  const gate = createSamplerPrimitiveGate(graph, id, fixed, delegated);
  return {
    gate,
    leaves: dispatches.map(({node, slot}) => {
      if (slot === undefined) return gate.gatePrimitive(node);
      const {condition, extraResources} = gate.getFixedGate(slot);
      return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
    })
  };
}

function appendTokenPublication<Parameters>(
  context: SmolVLMKernelContext<Parameters>,
  plan: SmolVLMPlan,
  token: SmolVLMUintView,
  selected: SmolVLMUintView,
  position: SmolVLMUintView,
  gate?: SmolVLMDecodeGate<Parameters>
) {
  const {tokenIds, model, maximumNewTokens, output} = plan;
  const end = model.endTokenIds.map(value => `tokenValue == ${value}u`).join(' || ');
  context.kernel('record-token', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('state', context.state, 'read_write'),
      getWGSLKernelBinding('selected', selected),
      getWGSLKernelBinding('token', token),
      getWGSLKernelBinding('position', position, 'read_write'),
      getWGSLKernelBinding('tokenIds', output.tokenIds, 'read_write'),
      ...(gate?.bindings ?? [])
    ],
    body: `
  let countIndex = stateOffset + ${SMOLVLM_COUNT}u;
  let healthIndex = stateOffset + ${SMOLVLM_HEALTH}u;
  let stopIndex = stateOffset + ${SMOLVLM_STOPPED}u;
  let ordinal = state[countIndex];
  if (state[healthIndex] == 1u && state[stopIndex] == 0u && ordinal < ${maximumNewTokens}u) {
    let tokenValue = token[tokenOffset];
    if (selected[selectedOffset] == 1u && tokenValue < ${model.vocabularySize}u) {
      tokenIds[tokenIdsOffset + ordinal] = tokenValue;
      state[countIndex] = ordinal + 1u;
      state[stopIndex] = u32(${end});
      position[positionOffset] = ${tokenIds.length}u + ordinal;
    } else {
      state[healthIndex] = 0u;
    }
  }
  ${
    gate
      ? gate.updateWGSL(
          `state[healthIndex] == 1u && state[stopIndex] == 0u && state[countIndex] < ${maximumNewTokens}u`
        )
      : ''
  }`
  });
}

export function createSmolVLMNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SmolVLMPlan,
  observe?: (stage: string, view: SmolVLMFloatView) => GPUCommandNode<Parameters> | undefined
): GPUCommandNode<Parameters>[] {
  const {
    id,
    model,
    tiles,
    tensors,
    maximumNewTokens,
    tokenIds,
    imageOrdinals,
    capacity,
    continuation
  } = plan;
  if (plan.weightMismatch) {
    const publication = createSmolVLMPublicationNode(graph, plan);
    if (!continuation) return [publication];
    const invalidate = createFillNode(graph, {
      id: `${id}-invalidate-continuation`,
      operation: id,
      view: continuation.state,
      type: 'u32',
      value: '0u'
    });
    return sequenceSmolVLMNodes([invalidate, publication]);
  }
  const state =
    continuation?.state ??
    createContributorTransientView(
      graph,
      `${id}-internal-generation-state`,
      'uint32',
      SMOLVLM_STATE_WORDS
    );
  const prefill = createSmolVLMKernelContext(graph, id, 'prefill', tensors, state);
  const position = continuation?.position ?? prefill.uints('decoder-position');
  const token = continuation?.token ?? prefill.uints('selected-token');
  const selected = prefill.uints('selection-complete');
  const logits = prefill.floats('logits', model.vocabularySize);
  const visionEpsilon = prefill.floats('vision-epsilon', 1);
  const textEpsilon = prefill.floats('text-epsilon', 1);
  const halfWidth = model.headWidth / 2;
  const rotary: GPUNeuralRotaryTable = continuation?.rotary ?? {
    rotaryWidth: model.headWidth,
    positionCount: capacity,
    pairing: 'split-half',
    cosine: prefill.floats('rotary-cosine', capacity * halfWidth),
    sine: prefill.floats('rotary-sine', capacity * halfWidth)
  };

  prefill.nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-output`,
      operation: id,
      view: plan.output.tokenIds,
      type: 'u32',
      value: '0xffffffffu'
    })
  );
  prefill.kernel('initialize-generation', {
    invocationCount: capacity * halfWidth,
    bindings: [
      getWGSLKernelBinding('state', state, 'read_write'),
      getWGSLKernelBinding('visionEpsilon', visionEpsilon, 'read_write'),
      getWGSLKernelBinding('textEpsilon', textEpsilon, 'read_write'),
      getWGSLKernelBinding('cosine', rotary.cosine, 'read_write'),
      getWGSLKernelBinding('sine', rotary.sine, 'read_write')
    ],
    declarations:
      'override VISION_EPSILON: f32; override TEXT_EPSILON: f32; override ROTARY_THETA: f32;',
    constants: {
      VISION_EPSILON: model.visionEpsilon,
      TEXT_EPSILON: model.textEpsilon,
      ROTARY_THETA: model.rotaryTheta
    },
    body: `
  let frequency = pow(ROTARY_THETA, -f32(index % ${halfWidth}u) / ${halfWidth}.0);
  let angle = f32(index / ${halfWidth}u) * frequency;
  cosine[cosineOffset + index] = cos(angle);
  sine[sineOffset + index] = sin(angle);
  if (index == 0u) {
    state[stateOffset + ${SMOLVLM_COUNT}u] = 0u;
    state[stateOffset + ${SMOLVLM_HEALTH}u] = 1u;
    state[stateOffset + ${SMOLVLM_STOPPED}u] = 0u;
    visionEpsilon[visionEpsilonOffset] = VISION_EPSILON;
    textEpsilon[textEpsilonOffset] = TEXT_EPSILON;
  }`
  });
  const observePrefill =
    observe &&
    ((stage: string, view: SmolVLMFloatView) => {
      const node = observe(stage, view);
      if (node) prefill.nodes.push(node);
    });
  const imageTokens = encodeSmolVLMVision(prefill, model, tiles, visionEpsilon, observePrefill);
  const caches = continuation?.caches ?? createSmolVLMCaches(prefill, model, capacity);
  decodeSmolVLM(
    prefill,
    model,
    caches,
    rotary,
    textEpsilon,
    {
      kind: 'prompt',
      tokenIds,
      imageOrdinals,
      imageTokens
    },
    logits,
    observePrefill && ((stage, view) => observePrefill(`prefill-${stage}`, view))
  );
  appendSmolVLMSampler(prefill, plan, logits, token, selected);

  if (maximumNewTokens === 1) {
    appendTokenPublication(prefill, plan, token, selected, position);
    return sequenceSmolVLMNodes([
      ...prefill.nodes,
      createSmolVLMPublicationNode(graph, plan, state)
    ]);
  }

  const step = createSmolVLMKernelContext(graph, id, 'decode', tensors, state);
  const observedDecodeViews = new Map<number, {stage: string; view: SmolVLMFloatView}>();
  decodeSmolVLM(
    step,
    model,
    caches,
    rotary,
    textEpsilon,
    {kind: 'token', tokenId: token, position},
    logits,
    observe &&
      ((stage, view) => {
        observedDecodeViews.set(step.nodes.length - 1, {stage, view});
      })
  );
  appendSmolVLMSampler(step, plan, logits, token, selected);
  const {gate, leaves} = createSmolVLMDecodeGate(graph, id, step.nodes);
  prefill.nodes.push(gate.upload);
  appendTokenPublication(prefill, plan, token, selected, position, gate);
  appendTokenPublication(step, plan, token, selected, position, gate);
  const roundNodes = [...leaves, step.nodes[step.nodes.length - 1]];

  const nodes = [...prefill.nodes];
  const stepIds = new Set(roundNodes.map(node => node.id));
  for (let round = 1; round < maximumNewTokens; round++) {
    for (const [index, node] of roundNodes.entries()) {
      const suffix = `-round-${round}`;
      const roundId = node.id + suffix;
      const dependsOn = node.dependsOn?.map(dependency =>
        stepIds.has(dependency) ? dependency + suffix : dependency
      );
      nodes.push({...node, id: roundId, dependsOn});
      const observed = observedDecodeViews.get(index);
      const observation = observed && observe?.(`decode-${round}-${observed.stage}`, observed.view);
      if (observation) nodes.push(observation);
    }
  }
  nodes.push(createSmolVLMPublicationNode(graph, plan, state));
  if (!observe)
    validateCapacity(
      id,
      'planned command node count',
      nodes.length,
      1,
      plan.estimatedCommandNodeCount
    );
  return sequenceSmolVLMNodes(nodes);
}
