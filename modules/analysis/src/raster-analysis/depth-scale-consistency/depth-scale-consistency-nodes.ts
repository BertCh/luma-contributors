// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DEPTH_SCALE_AFFINE_CONDITIONING,
  DEPTH_SCALE_AFFINE_VOTE_DECLARATIONS,
  DEPTH_SCALE_CLASSIFY_DECLARATIONS,
  DEPTH_SCALE_COMMIT_DECLARATIONS,
  DEPTH_SCALE_DISTINCT_INLIER_BODY,
  DEPTH_SCALE_DISTINCT_INLIER_DECLARATIONS,
  DEPTH_SCALE_DRIFT_BODY,
  DEPTH_SCALE_DRIFT_DECLARATIONS,
  DEPTH_SCALE_FILTER_DECLARATIONS,
  DEPTH_SCALE_MEDIAN_DECLARATIONS,
  DEPTH_SCALE_SUPPORT_DECLARATIONS,
  DEPTH_SCALE_VOTE_DECLARATIONS,
  getDepthScaleApplyBody,
  getDepthScaleClassifyBody,
  getDepthScaleCommitBody,
  getDepthScaleDepthDeclarations,
  getDepthScaleFilterBody,
  getDepthScaleGatherBody,
  getDepthScaleLogVoteBody,
  getDepthScaleMedianBody,
  getDepthScaleShiftVoteBody,
  getDepthScaleSupportBody
} from './depth-scale-consistency-kernels';
import {
  DEPTH_SCALE_RESULT_LENGTH,
  DEPTH_SCALE_SAMPLE_WORD_COUNT
} from './depth-scale-consistency-parameters';
import type {DepthScaleConsistencyPlan} from './gpu-depth-scale-consistency';

const binding = getWGSLKernelBinding;

export function createDepthScaleConsistencyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: DepthScaleConsistencyPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    cellCount,
    sampleCount,
    pairCount,
    inlierPixelWordCount,
    model,
    metric,
    estimateShift,
    inverseDepth,
    parameters,
    state,
    output,
    drift
  } = plan;
  const nodes: GPUCommandNode<Parameters>[] = [];
  function kernel(
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...description,
        id: `${id}-${name}`,
        operation: 'GPUDepthScaleConsistency'
      })
    );
  }
  function scratch<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> {
    return createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  }

  const records = scratch('samples', 'float32', sampleCount * DEPTH_SCALE_SAMPLE_WORD_COUNT);
  const rawLogScale = scratch('raw-log-scale', 'float32', 1);
  const rawShift = estimateShift ? scratch('raw-shift', 'float32', 1) : undefined;
  const refinedShift = estimateShift ? scratch('refined-shift', 'float32', 1) : undefined;
  const inliers = scratch('inlier-flags', 'uint32', sampleCount);
  const invalid = scratch('invalid-flags', 'uint32', sampleCount);
  // Affine filtering carries the intercept gain to the commit pass alongside the result words.
  const filtered = scratch(
    'filtered',
    'float32',
    DEPTH_SCALE_RESULT_LENGTH + 2 * Number(estimateShift)
  );
  const result = scratch('result', 'float32', DEPTH_SCALE_RESULT_LENGTH);
  // [first supporting pair, endpoint exclusion bits]. Both words are initialized on replay.
  const pairSupport = estimateShift ? scratch('pair-support', 'uint32', 2) : undefined;

  const modelBindings = [
    binding('modelDepth', model.values),
    ...(model.validity ? [binding('modelValidity', model.validity)] : [])
  ];
  const referenceStatusBindings = metric.complete
    ? [binding('referenceComplete', metric.complete)]
    : [];
  const depthDeclarations = getDepthScaleDepthDeclarations(estimateShift);
  kernel('gather', {
    invocationCount: sampleCount,
    bindings: [
      ...modelBindings,
      binding('referenceDepth', metric.values),
      ...(metric.validity ? [binding('referenceValidity', metric.validity)] : []),
      ...(metric.pixelRows ? [binding('pixelRows', metric.pixelRows)] : []),
      ...(metric.weights ? [binding('sampleWeights', metric.weights)] : []),
      binding('records', records, 'read_write')
    ],
    declarations: depthDeclarations,
    body: getDepthScaleGatherBody({
      cellCount,
      hasPixelRows: Boolean(metric.pixelRows),
      packedLandmarks: metric.layout === 'landmarks',
      hasModelValidity: Boolean(model.validity),
      hasReferenceValidity: Boolean(metric.validity),
      hasWeights: Boolean(metric.weights),
      inverseDepth
    })
  });

  function weightedMedian(
    name: string,
    voteCount: number,
    inputBindings: WGSLKernelBinding[],
    voteBody: string,
    medianValue: GraphDataView<'float32'>,
    declarations = DEPTH_SCALE_VOTE_DECLARATIONS
  ): void {
    const keys = scratch(`${name}-keys`, 'uint32', voteCount);
    const voteWeights = scratch(`${name}-vote-weights`, 'uint32', voteCount);
    const sortedKeys = scratch(`${name}-sorted-keys`, 'uint32', voteCount);
    const sortedWeights = scratch(`${name}-sorted-weights`, 'uint32', voteCount);
    const prefixWeights = scratch(`${name}-prefix-weights`, 'uint32', voteCount);
    kernel(`${name}-votes`, {
      invocationCount: voteCount,
      bindings: [
        binding('records', records),
        ...inputBindings,
        binding('keys', keys, 'read_write'),
        binding('voteWeights', voteWeights, 'read_write')
      ],
      declarations,
      body: voteBody
    });
    nodes.push(
      ...new GPUSort({
        id: `${id}-internal-${name}-sort`,
        keys,
        values: voteWeights,
        outputKeys: sortedKeys,
        outputValues: sortedWeights
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-internal-${name}-scan`,
        input: sortedWeights,
        output: prefixWeights,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );
    kernel(`${name}-median`, {
      invocationCount: 1,
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('prefixWeights', prefixWeights),
        binding('medianValue', medianValue, 'read_write')
      ],
      declarations: DEPTH_SCALE_MEDIAN_DECLARATIONS,
      body: getDepthScaleMedianBody(voteCount)
    });
  }

  weightedMedian(
    'log-scale',
    pairCount || sampleCount,
    estimateShift ? [] : [binding('parameters', parameters)],
    getDepthScaleLogVoteBody(sampleCount, estimateShift),
    rawLogScale,
    estimateShift ? DEPTH_SCALE_AFFINE_VOTE_DECLARATIONS : DEPTH_SCALE_VOTE_DECLARATIONS
  );
  if (rawShift) {
    weightedMedian(
      'raw-shift',
      sampleCount,
      [binding('rawLogScale', rawLogScale)],
      getDepthScaleShiftVoteBody(false),
      rawShift
    );
  }

  kernel('classify', {
    invocationCount: sampleCount,
    bindings: [
      binding('records', records),
      binding('rawLogScale', rawLogScale),
      ...(rawShift ? [binding('rawShift', rawShift)] : []),
      binding('parameters', parameters),
      ...referenceStatusBindings,
      binding('inliers', inliers, 'read_write'),
      binding('invalid', invalid, 'read_write')
    ],
    declarations: DEPTH_SCALE_CLASSIFY_DECLARATIONS,
    body: getDepthScaleClassifyBody(estimateShift, Boolean(metric.complete))
  });
  let countedInliers = inliers;
  if (inlierPixelWordCount > 0) {
    const seenPixels = scratch('seen-inlier-pixels', 'uint32', inlierPixelWordCount);
    countedInliers = scratch('distinct-inlier-flags', 'uint32', sampleCount);
    nodes.push(
      createFillNode(graph, {
        id: `${id}-reset-seen-inlier-pixels`,
        operation: 'GPUDepthScaleConsistency',
        view: seenPixels,
        type: 'u32',
        value: '0u'
      })
    );
    kernel('distinct-inlier-pixels', {
      invocationCount: sampleCount,
      bindings: [
        binding('records', records),
        binding('inliers', inliers),
        binding('seenPixels', seenPixels, 'atomic'),
        binding('distinctInliers', countedInliers, 'read_write')
      ],
      declarations: DEPTH_SCALE_DISTINCT_INLIER_DECLARATIONS,
      body: DEPTH_SCALE_DISTINCT_INLIER_BODY
    });
  }
  for (const [name, flags, destination] of [
    ['inliers', countedInliers, output.inlierCount],
    ['invalid', invalid, output.status.invalidCount]
  ] as const) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-count-${name}`,
        input: flags,
        output: destination,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  if (pairSupport) {
    const supportBinding = binding('pairSupport', pairSupport, 'atomic');
    kernel('reset-pair-support', {
      invocationCount: 1,
      bindings: [supportBinding],
      body: /* wgsl */ `
atomicStore(&pairSupport[pairSupportOffset], 0xffffffffu);
atomicStore(&pairSupport[pairSupportOffset + 1u], 0u);
`
    });
    for (const [name, selectFirstPair] of [
      ['first-pair', true],
      ['independent-support', false]
    ] as const) {
      kernel(name, {
        invocationCount: pairCount,
        bindings: [
          binding('records', records),
          binding('inliers', inliers),
          binding('rawLogScale', rawLogScale),
          binding('parameters', parameters),
          supportBinding
        ],
        declarations: DEPTH_SCALE_SUPPORT_DECLARATIONS,
        body: getDepthScaleSupportBody(sampleCount, selectFirstPair)
      });
    }
  }
  kernel('filter', {
    invocationCount: 1,
    bindings: [
      binding('state', state),
      binding('parameters', parameters),
      binding('rawLogScale', rawLogScale),
      binding('inlierCount', output.inlierCount),
      ...(pairSupport ? [binding('pairSupport', pairSupport)] : []),
      ...(metric.propagated ? [binding('propagated', metric.propagated)] : []),
      binding('filtered', filtered, 'read_write')
    ],
    declarations: DEPTH_SCALE_FILTER_DECLARATIONS,
    body: getDepthScaleFilterBody(estimateShift, Boolean(metric.propagated))
  });
  if (refinedShift) {
    weightedMedian(
      'refined-shift',
      sampleCount,
      [binding('filtered', filtered), binding('inliers', inliers)],
      getDepthScaleShiftVoteBody(true),
      refinedShift
    );
  }
  kernel('commit', {
    invocationCount: 1,
    bindings: [
      binding('filtered', filtered),
      ...(refinedShift ? [binding('refinedShift', refinedShift)] : []),
      binding('state', state, 'read_write'),
      binding('result', result, 'read_write')
    ],
    declarations: DEPTH_SCALE_COMMIT_DECLARATIONS,
    body: getDepthScaleCommitBody(estimateShift)
  });
  kernel('apply', {
    invocationCount: cellCount,
    bindings: [
      ...modelBindings,
      binding('result', result),
      binding('correctedDepth', output.corrected.values, 'read_write'),
      binding('correctedValidity', output.corrected.validity, 'read_write')
    ],
    declarations: depthDeclarations + (estimateShift ? DEPTH_SCALE_AFFINE_CONDITIONING : ''),
    body: getDepthScaleApplyBody(Boolean(model.validity), estimateShift, inverseDepth)
  });
  kernel('publish', {
    invocationCount: 1,
    bindings: [
      binding('result', result),
      binding('scaleOutput', output.scale, 'read_write'),
      binding('varianceOutput', output.variance, 'read_write'),
      ...(output.shift ? [binding('shiftOutput', output.shift, 'read_write')] : []),
      binding('validity', output.validity, 'read_write')
    ],
    body: /* wgsl */ `
scaleOutput[scaleOutputOffset] = result[resultOffset];
varianceOutput[varianceOutputOffset] = result[resultOffset + 1u];
${output.shift ? 'shiftOutput[shiftOutputOffset] = result[resultOffset + 2u];' : ''}
validity[validityOffset] = u32(result[resultOffset + 3u]);
`
  });

  const driftComplete = drift ? scratch('drift-complete', 'uint32', 1) : undefined;
  if (drift && driftComplete) {
    kernel('pose-drift', {
      invocationCount: 1,
      bindings: [
        binding('estimatedWorldToCamera', drift.transform),
        binding('estimatedValidity', drift.validity),
        binding('knownWorldToCamera', drift.knownWorldToCamera),
        binding('driftValues', drift.output.values, 'read_write'),
        binding('driftValidity', drift.output.validity, 'read_write'),
        binding('complete', driftComplete, 'read_write')
      ],
      declarations: DEPTH_SCALE_DRIFT_DECLARATIONS,
      body: DEPTH_SCALE_DRIFT_BODY
    });
  }
  kernel('status', {
    invocationCount: 1,
    bindings: [
      binding('result', result),
      ...referenceStatusBindings,
      ...(driftComplete ? [binding('driftComplete', driftComplete)] : []),
      binding('complete', output.status.complete, 'read_write'),
      binding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
      binding('approximation', output.status.approximation, 'read_write')
    ],
    body: /* wgsl */ `
let fresh = result[resultOffset + 4u] == 1.0;
complete[completeOffset] = u32(fresh ${driftComplete ? '&& driftComplete[driftCompleteOffset] != 0u' : ''});
inputIncomplete[inputIncompleteOffset] = ${metric.complete ? 'u32(referenceComplete[referenceCompleteOffset] != 1u)' : '0u'};
approximation[approximationOffset] = ${estimateShift ? 'u32(result[resultOffset + 3u])' : '0u'};
`
  });
  return nodes;
}
