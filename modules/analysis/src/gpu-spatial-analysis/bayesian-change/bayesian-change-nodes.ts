// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {BAYESIAN_CHANGE_ENCODE_WGSL, BAYESIAN_CHANGE_PUBLISH_WGSL} from './bayesian-change-kernels';
import {BAYESIAN_CHANGE_ZERO_COUNT_BITS} from './bayesian-change-parameters';
import type {GPUBayesianChangeAccumulationProps} from './gpu-bayesian-change-accumulation';

const OPERATION = 'GPUBayesianChangeAccumulation';
const EVIDENCE_FIELDS = ['unchanged', 'disappearance', 'modification', 'zeroCounts'] as const;

export function createBayesianChangeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {epochCount, priors, likelihoods, mask, output}: GPUBayesianChangeAccumulationProps
): readonly GPUCommandNode<Parameters>[] {
  const rowCount = likelihoods.length;
  const statusBindings: WGSLKernelBinding[] = [
    {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'},
    {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
    {name: 'approximation', view: output.status.approximation, type: 'u32', access: 'read_write'}
  ];
  if (rowCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-empty-status`,
        operation: OPERATION,
        variant: 'empty-status',
        invocationCount: 1,
        bindings: statusBindings,
        body: /* wgsl */ `
  invalidCount[invalidCountOffset] = 0u;
  complete[completeOffset] = 1u;
  approximation[approximationOffset] = 0u;`
      })
    ];
  }

  const evidence = EVIDENCE_FIELDS.map(name => ({
    name,
    input: createContributorTransientView(graph, `${id}-${name}-evidence`, 'uint32', rowCount),
    prefix: createContributorTransientView(graph, `${id}-${name}-prefix`, 'uint32', rowCount)
  }));
  const segmentStarts = createContributorTransientView(
    graph,
    `${id}-segment-starts`,
    'uint32',
    rowCount
  );
  const observationValidity = createContributorTransientView(
    graph,
    `${id}-observation-validity`,
    'uint32',
    rowCount
  );
  const validCount = createContributorTransientView(graph, `${id}-valid-count`, 'uint32', 1);

  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-encode-evidence`,
      operation: OPERATION,
      variant: mask ? 'masked-evidence' : 'evidence',
      invocationCount: rowCount,
      bindings: [
        {name: 'likelihoods', view: likelihoods, type: 'u32', access: 'read'},
        ...(mask
          ? [{name: 'observationMask', view: mask, type: 'u32', access: 'read'} as const]
          : []),
        ...evidence.map(
          ({name, input}) => ({name, view: input, type: 'u32', access: 'read_write'}) as const
        ),
        {name: 'segmentStarts', view: segmentStarts, type: 'u32', access: 'read_write'},
        {name: 'observationValidity', view: observationValidity, type: 'u32', access: 'read_write'}
      ],
      declarations: BAYESIAN_CHANGE_ENCODE_WGSL,
      body: /* wgsl */ `
  segmentStarts[segmentStartsOffset + index] = select(0u, 1u, index % ${epochCount}u == 0u);
  var words = vec3u(0x3f800000u);
  ${mask ? 'if (observationMask[observationMaskOffset + index] != 0u) {' : '{'}
    let source = likelihoodsOffset + 3u * index;
    words = vec3u(likelihoods[source], likelihoods[source + 1u], likelihoods[source + 2u]);
  }
  let valid = isProbability(words.x) && isProbability(words.y) && isProbability(words.z);
  observationValidity[observationValidityOffset + index] = select(0u, 1u, valid);
  if (!valid) { words = vec3u(0x3f800000u); }
  unchanged[unchangedOffset + index] = encodeLikelihood(words.x);
  disappearance[disappearanceOffset + index] = encodeLikelihood(words.y);
  modification[modificationOffset + index] = encodeLikelihood(words.z);
  // Each 9-bit field sums at most 256 ones, so the packed addition cannot carry between classes.
  zeroCounts[zeroCountsOffset + index] = select(0u, 1u, isZeroProbability(words.x)) |
    (select(0u, 1u, isZeroProbability(words.y)) << ${BAYESIAN_CHANGE_ZERO_COUNT_BITS}u) |
    (select(0u, 1u, isZeroProbability(words.z)) << ${2 * BAYESIAN_CHANGE_ZERO_COUNT_BITS}u);`
    })
  ];
  for (const {name, input, prefix} of evidence) {
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan-${name}`,
        input,
        output: prefix,
        mode: 'inclusive',
        segmentFlags: segmentStarts
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-posterior`,
      operation: OPERATION,
      variant: 'posterior',
      invocationCount: rowCount,
      bindings: [
        {name: 'priors', view: priors, type: 'u32', access: 'read'},
        ...evidence.map(
          ({name, prefix}) => ({name, view: prefix, type: 'u32', access: 'read'}) as const
        ),
        {name: 'observationValidity', view: observationValidity, type: 'u32', access: 'read'},
        {name: 'posterior', view: output.posterior, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
      ],
      declarations: BAYESIAN_CHANGE_PUBLISH_WGSL,
      body: /* wgsl */ `
  let priorSource = priorsOffset + 3u * (index / ${epochCount}u);
  let prior = vec3u(priors[priorSource], priors[priorSource + 1u], priors[priorSource + 2u]);
  if (observationValidity[observationValidityOffset + index] == 0u ||
      !isProbability(prior.x) || !isProbability(prior.y) || !isProbability(prior.z)) {
    writePosterior(index, vec4f(getNaN()), 0u);
    return;
  }
  let counts = zeroCounts[zeroCountsOffset + index];
  let unchangedCost = liveEvidenceCost(prior.x, counts, unchanged[unchangedOffset + index]);
  let disappearanceCost = liveEvidenceCost(prior.y, counts >> ZERO_COUNT_BITS,
    disappearance[disappearanceOffset + index]);
  let modificationCost = liveEvidenceCost(prior.z, counts >> (2u * ZERO_COUNT_BITS),
    modification[modificationOffset + index]);
  let minimumCost = min(unchangedCost, min(disappearanceCost, modificationCost));
  if (minimumCost == EXCLUDED_COST) {
    writePosterior(index, vec4f(getNaN()), 0u);
    return;
  }
  let costs = vec3f(relativeCost(prior.x, unchangedCost, minimumCost),
    relativeCost(prior.y, disappearanceCost, minimumCost),
    relativeCost(prior.z, modificationCost, minimumCost));
  let minimumRelativeCost = min(costs.x, min(costs.y, costs.z));
  let live = vec3u(unchangedCost, disappearanceCost, modificationCost) != vec3u(EXCLUDED_COST);
  let weights = select(vec3f(0.0), exp2(vec3f(minimumRelativeCost) - costs), live);
  let changeWeight = weights.y + weights.z;
  let totalWeight = weights.x + changeWeight;
  writePosterior(index, vec4f(weights / totalWeight, changeWeight / totalWeight), 1u);`
    }),
    ...new GPUReduction({
      id: `${id}-sum-validity`,
      input: output.validity,
      output: validCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'status',
      invocationCount: 1,
      bindings: [
        {name: 'validCount', view: validCount, type: 'u32', access: 'read'},
        ...statusBindings
      ],
      body: /* wgsl */ `
  let invalidRows = ${rowCount}u - validCount[validCountOffset];
  invalidCount[invalidCountOffset] = invalidRows;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u);
  approximation[approximationOffset] = 1u;`
    })
  );
  return nodes;
}
