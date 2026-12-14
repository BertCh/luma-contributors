// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUGroupStatistics} from '../../dataframe-analysis/group-statistics/index';
import {GPURasterMaskWarp} from '../optical-flow/mask-warp/index';
import type {ObjectPropagationPlan} from './gpu-object-propagation';
import {
  CLASSIFY_DESTINATIONS_WGSL,
  COUNT_RECOVERED_SOURCES_WGSL,
  getClassifySourcePixelsWGSL,
  getComposeFlowWGSL,
  getFlowHistoryEligibilityWGSL,
  getPublishObjectIdentitiesWGSL,
  getPublishObjectPropagationStatusWGSL,
  INITIALIZE_MATCHES_WGSL,
  NEGATE_FLOW_WGSL,
  PROPAGATE_BOXES_WGSL,
  PUBLISH_OBJECT_DIAGNOSTICS_WGSL,
  SUMMARIZE_MOTION_WGSL,
  VALIDATE_DICTIONARY_WGSL
} from './object-propagation-kernels';

const OPERATION = 'GPUObjectPropagation';
// Published sort, scan and reduction use 256 lanes. Reduction declares three arrays of that size.
const WORKGROUP_WIDTH = 256;
const WORKGROUP_STORAGE_BYTES = 3 * WORKGROUP_WIDTH * Uint32Array.BYTES_PER_ELEMENT;
const MAXIMUM_STORAGE_BINDINGS = 8;
const BOX_EVIDENCE_WORDS = 2;
const MOTION_WORDS = 3;

export function createObjectPropagationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ObjectPropagationPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, width, height, pixelCount, objectCount, objects, input, output, parameters} = plan;
  validateGraphChunkBindingRanges(graph, id, {...plan.namedInputs, ...plan.namedOutputs});
  const {limits} = graph.device;
  validateMaximumCount(
    id,
    'storage bindings per stage',
    MAXIMUM_STORAGE_BINDINGS,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'workgroup invocations',
    WORKGROUP_WIDTH,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(id, 'workgroup width', WORKGROUP_WIDTH, limits.maxComputeWorkgroupSizeX);
  validateMaximumCount(
    id,
    'workgroup storage bytes',
    WORKGROUP_STORAGE_BYTES,
    limits.maxComputeWorkgroupStorageSize
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'correspondence and grouped motion scratch',
    Math.max(pixelCount, MOTION_WORDS * objectCount) * Uint32Array.BYTES_PER_ELEMENT,
    'reduce grid pixel count or objectCount'
  );

  const scratchPrefix = `${id}-internal`;
  const integers = (name: string, length = pixelCount) =>
    createContributorTransientView(graph, `${scratchPrefix}-${name}`, 'uint32', length);
  const floats = (name: string, length = pixelCount) =>
    createContributorTransientView(graph, `${scratchPrefix}-${name}`, 'float32', length);
  const sourceIndices = integers('source-indices');
  const sourceMatched = integers('source-matched');
  const sourceGroups = integers('source-groups');
  const sourceCounts = integers('source-counts', 1 + 2 * objectCount);
  const warpedIndices = integers('warped-indices');
  const indexValidity = integers('index-validity');
  const indexCoverage = integers('index-coverage');
  const sampleGroups = integers('sample-groups');
  const destinationCounts = integers('destination-counts', objectCount);
  const forwardHorizontal = floats('forward-horizontal');
  const forwardVertical = floats('forward-vertical');
  const motion = floats('motion', MOTION_WORDS * objectCount);
  const boxEvidence = integers('box-evidence', BOX_EVIDENCE_WORDS * objectCount);
  const rowStatus = integers('row-status', objectCount);
  const reducedStatus = integers('reduced-status', 1);

  const allocateComponentStatistics = (axis: string) => ({
    median: floats(`${axis}-median`, objectCount),
    minimum: floats(`${axis}-minimum`, objectCount),
    maximum: floats(`${axis}-maximum`, objectCount)
  });
  const horizontal = allocateComponentStatistics('horizontal');
  const vertical = allocateComponentStatistics('vertical');
  const statistics = new GPUGroupStatistics({
    id: `${scratchPrefix}-grouped-motion`,
    keys: sampleGroups,
    keyCount: objectCount,
    scratchMode: 'packed',
    columns: [
      {values: forwardHorizontal, statistics: ['median', 'minimum', 'maximum'], output: horizontal},
      {values: forwardVertical, statistics: ['median', 'minimum', 'maximum'], output: vertical}
    ],
    output: {
      keys: integers('group-keys', objectCount),
      rowCount: destinationCounts,
      status: {count: integers('group-count', 1), overflow: integers('group-overflow', 1)}
    }
  });
  // Only a row key smaller than objectCount can reach the dense group table, which has exactly
  // objectCount rows. Its overflow count therefore cannot signal a lost object.
  const frameGap = plan.frameGap && getWGSLKernelBinding('frameGap', plan.frameGap);
  const gatedFlowValidity = frameGap && integers('positive-gap-flow-validity');
  const warpProps = {
    ...plan.warpProps,
    flowValidity: gatedFlowValidity ?? plan.flowValidity
  };
  const indexWarp = new GPURasterMaskWarp({
    ...warpProps,
    id: `${scratchPrefix}-index-warp`,
    input: {
      id: `${scratchPrefix}-index-band`,
      format: 'uint32',
      storage: {kind: 'buffer', values: sourceIndices}
    },
    output: {values: warpedIndices, validity: indexValidity, coverage: indexCoverage}
  });
  const labelWarp = new GPURasterMaskWarp({
    ...warpProps,
    id: `${scratchPrefix}-mask`,
    input,
    output: output.mask
  });
  const objectIds = getWGSLKernelBinding('objectIds', objects.objectIds);
  const referenceBoxes = getWGSLKernelBinding('referenceBoxes', objects.boxes);
  const thresholdParameters = getWGSLKernelBinding('parameters', parameters);
  const atomicSourceCounts = getWGSLKernelBinding('sourceCounts', sourceCounts, 'atomic');
  const certificateBindings = [
    ...(plan.inputComplete ? [getWGSLKernelBinding('inputCertificate', plan.inputComplete)] : []),
    ...(plan.flowComplete ? [getWGSLKernelBinding('flowCertificate', plan.flowComplete)] : [])
  ];
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (frameGap && gatedFlowValidity) {
    const masks = plan.flowValidity ? [getWGSLKernelBinding('flowUsable', plan.flowValidity)] : [];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-frame-gap`,
        operation: OPERATION,
        invocationCount: pixelCount,
        bindings: [
          ...masks,
          frameGap,
          getWGSLKernelBinding('eligible', gatedFlowValidity, 'read_write')
        ],
        body: getFlowHistoryEligibilityWGSL(
          masks.map(binding => binding.name),
          [],
          true
        )
      })
    );
  }
  if (output.currentToReference) {
    const eligible = integers('history-eligible');
    const history = plan.previousToReference;
    const maskBindings = [
      getWGSLKernelBinding('visibility', plan.visibility),
      ...(warpProps.flowValidity
        ? [getWGSLKernelBinding('flowUsable', warpProps.flowValidity)]
        : [])
    ];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-history-eligibility`,
        operation: OPERATION,
        invocationCount: pixelCount,
        bindings: [
          ...maskBindings,
          ...certificateBindings,
          getWGSLKernelBinding('eligible', eligible, 'read_write')
        ],
        body: getFlowHistoryEligibilityWGSL(
          maskBindings.map(binding => binding.name),
          certificateBindings.map(binding => binding.name),
          false
        )
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-compose-backward-flow`,
        operation: OPERATION,
        invocationCount: pixelCount,
        constants: {WIDTH: width, HEIGHT: height},
        bindings: [
          getWGSLKernelBinding('eligible', eligible),
          getWGSLKernelBinding('horizontal', plan.flow.u),
          getWGSLKernelBinding('vertical', plan.flow.v),
          ...(history
            ? [
                getWGSLKernelBinding('previousHorizontal', history.u),
                getWGSLKernelBinding('previousVertical', history.v)
              ]
            : []),
          getWGSLKernelBinding('nextHorizontal', output.currentToReference.u, 'read_write'),
          getWGSLKernelBinding('nextVertical', output.currentToReference.v, 'read_write')
        ],
        ...getComposeFlowWGSL(Boolean(history))
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-matches`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('sourceIndices', sourceIndices, 'read_write'),
        getWGSLKernelBinding('sourceMatched', sourceMatched, 'read_write')
      ],
      body: INITIALIZE_MATCHES_WGSL
    }),
    createFillNode(graph, {
      id: `${id}-clear-source-counts`,
      operation: OPERATION,
      view: sourceCounts,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-dictionary`,
      operation: OPERATION,
      invocationCount: objectCount,
      bindings: [objectIds, atomicSourceCounts],
      ...VALIDATE_DICTIONARY_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-classify-source-pixels`,
      operation: OPERATION,
      invocationCount: pixelCount,
      constants: {WIDTH: width, HEIGHT: height, OBJECT_COUNT: objectCount},
      bindings: [
        objectIds,
        referenceBoxes,
        atomicSourceCounts,
        getWGSLKernelBinding('referenceLabels', input.storage.values),
        ...(input.validity ? [getWGSLKernelBinding('sourceValidity', input.validity)] : []),
        getWGSLKernelBinding('sourceGroups', sourceGroups, 'read_write')
      ],
      ...getClassifySourcePixelsWGSL(input.validity !== undefined)
    }),
    ...labelWarp.getCommandNodes(graph),
    ...indexWarp.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-classify-destinations`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('warpedIndices', warpedIndices),
        getWGSLKernelBinding('sourceGroups', sourceGroups),
        getWGSLKernelBinding('sampleGroups', sampleGroups, 'read_write'),
        getWGSLKernelBinding('sourceMatched', sourceMatched, 'atomic')
      ],
      ...CLASSIFY_DESTINATIONS_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-recovered-sources`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('sourceGroups', sourceGroups),
        getWGSLKernelBinding('sourceMatched', sourceMatched),
        atomicSourceCounts
      ],
      ...COUNT_RECOVERED_SOURCES_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-negate-backward-flow`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('horizontal', plan.warpProps.flow.u),
        getWGSLKernelBinding('vertical', plan.warpProps.flow.v),
        getWGSLKernelBinding('forwardHorizontal', forwardHorizontal, 'read_write'),
        getWGSLKernelBinding('forwardVertical', forwardVertical, 'read_write')
      ],
      body: NEGATE_FLOW_WGSL
    }),
    ...statistics.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-summarize-motion`,
      operation: OPERATION,
      invocationCount: objectCount,
      bindings: [
        getWGSLKernelBinding('horizontalMedian', horizontal.median),
        getWGSLKernelBinding('horizontalMinimum', horizontal.minimum),
        getWGSLKernelBinding('horizontalMaximum', horizontal.maximum),
        getWGSLKernelBinding('verticalMedian', vertical.median),
        getWGSLKernelBinding('verticalMinimum', vertical.minimum),
        getWGSLKernelBinding('verticalMaximum', vertical.maximum),
        getWGSLKernelBinding('motion', motion, 'read_write')
      ],
      body: SUMMARIZE_MOTION_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-propagate-boxes`,
      operation: OPERATION,
      invocationCount: objectCount,
      constants: {WIDTH: width, HEIGHT: height},
      bindings: [
        objectIds,
        referenceBoxes,
        thresholdParameters,
        getWGSLKernelBinding('motion', motion),
        getWGSLKernelBinding('destinationCounts', destinationCounts),
        getWGSLKernelBinding('nextBoxes', output.boxes, 'read_write'),
        getWGSLKernelBinding('boxEvidence', boxEvidence, 'read_write')
      ],
      ...PROPAGATE_BOXES_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-identities`,
      operation: OPERATION,
      invocationCount: objectCount,
      bindings: [
        objectIds,
        getWGSLKernelBinding('inputAge', objects.age),
        ...(frameGap ? [frameGap] : []),
        getWGSLKernelBinding('nextObjectIds', output.objectIds, 'read_write'),
        getWGSLKernelBinding('nextAge', output.age, 'read_write')
      ],
      ...getPublishObjectIdentitiesWGSL(plan.frameGap !== undefined)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-diagnostics`,
      operation: OPERATION,
      invocationCount: objectCount,
      bindings: [
        objectIds,
        getWGSLKernelBinding('boxEvidence', boxEvidence),
        getWGSLKernelBinding('sourceCounts', sourceCounts),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('drift', output.drift, 'read_write'),
        getWGSLKernelBinding('propagatedFraction', output.propagatedFraction, 'read_write'),
        getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
      ],
      ...PUBLISH_OBJECT_DIAGNOSTICS_WGSL
    }),
    ...new GPUReduction({
      id: `${scratchPrefix}-reduce-status`,
      input: rowStatus,
      output: reducedStatus,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        thresholdParameters,
        ...certificateBindings,
        ...(frameGap ? [frameGap] : []),
        getWGSLKernelBinding('reducedStatus', reducedStatus),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('unresolvedCount', output.status.unresolvedCount, 'read_write')
      ],
      ...getPublishObjectPropagationStatusWGSL(
        certificateBindings.map(binding => binding.name),
        Boolean(frameGap)
      )
    })
  );
  return nodes;
}
