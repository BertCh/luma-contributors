// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointCloudPlotMetricsProps} from './gpu-pointcloud-plot-metrics';
import {GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT} from './plot-metrics-parameters';
import {
  getPlotMetricsPublicationNodes,
  type PlotMetricsSortedRows
} from './plot-metrics-publication';

const OPERATION = 'GPUPointCloudPlotMetrics';

/** Status ports actually bound by the completeness kernel, with their loss predicates. */
export function getPlotMetricsStatusSources(props: GPUPointCloudPlotMetricsProps) {
  const {membership, sourceStatus} = props;
  const status = membership.status;
  const overflow =
    membership.kind === 'polygons' && status?.candidateOverflow !== undefined
      ? undefined
      : status?.overflow;
  return [
    ['sourceStatus.complete', 'sourceComplete', sourceStatus?.complete, '== 1u'],
    ['membership.status.complete', 'membershipComplete', status?.complete, '== 1u'],
    ['membership.status.overflow', 'membershipOverflow', overflow, '== 0u'],
    [
      'membership.status.candidateOverflow',
      'membershipCandidateOverflow',
      status?.candidateOverflow,
      '== 0u'
    ],
    [
      'membership.status.unresolvedCount',
      'membershipUnresolvedCount',
      status?.unresolvedCount,
      '== 0u'
    ],
    [
      'membership.status.uncertainCount',
      'membershipUncertainCount',
      status?.uncertainCount,
      '== 0u'
    ],
    [
      'membership.status.antimeridianUncertainCount',
      'antimeridianUncertainCount',
      status?.antimeridianUncertainCount,
      '== 0u'
    ],
    [
      'membership.status.poleUncertainCount',
      'poleUncertainCount',
      status?.poleUncertainCount,
      '== 0u'
    ]
  ] as const;
}

export function getPointCloudPlotMetricsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudPlotMetricsProps,
  membershipCount: number
): GPUCommandNode<Parameters>[] {
  const groupCount = props.areas.length;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (groupCount > 0) {
    const state =
      membershipCount > 0 ? sortMemberships(graph, id, props, membershipCount, nodes) : undefined;
    nodes.push(...getPlotMetricsPublicationNodes(graph, id, props, state));
  }
  const binding = getWGSLKernelBinding;
  const sources = getPlotMetricsStatusSources(props);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-completeness`,
      operation: OPERATION,
      variant: 'completeness',
      invocationCount: 1,
      bindings: [
        ...sources.flatMap(([, name, view]) => (view ? [binding(name, view)] : [])),
        binding('completeOut', props.output.status.complete, 'read_write')
      ],
      body: `completeOut[completeOutOffset] = u32(true${sources
        .filter(([, , view]) => view !== undefined)
        .map(([, name, , comparison]) => ` && ${name}[${name}Offset] ${comparison}`)
        .join('')});`
    })
  );
  return nodes;
}

function sortMemberships<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudPlotMetricsProps,
  membershipCount: number,
  nodes: GPUCommandNode<Parameters>[]
): PlotMetricsSortedRows {
  const {membership, elevations, sourceRows, returnNumber, mask} = props;
  const groupCount = props.areas.length;
  const internalId = `${id}-internal`;
  const heightKeys = createTransientView(
    graph,
    `${internalId}-height-keys`,
    'uint32',
    membershipCount
  );
  const groupKeys = createTransientView(
    graph,
    `${internalId}-group-keys`,
    'uint32',
    membershipCount
  );
  const heightsByHeight = createTransientView(
    graph,
    `${internalId}-heights-by-height`,
    'uint32',
    membershipCount
  );
  const groupsByHeight = createTransientView(
    graph,
    `${internalId}-groups-by-height`,
    'uint32',
    membershipCount
  );
  const sortedGroups = createTransientView(
    graph,
    `${internalId}-sorted-groups`,
    'uint32',
    membershipCount
  );
  const sortedHeights = createTransientView(
    graph,
    `${internalId}-sorted-heights`,
    'uint32',
    membershipCount
  );
  const segmentOffsets = createTransientView(
    graph,
    `${internalId}-segment-offsets`,
    'uint32',
    groupCount + 1
  );
  const returnClassCount = GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT;
  const returnCounts = returnNumber
    ? createTransientView(
        graph,
        `${internalId}-return-counts`,
        'uint32',
        groupCount * returnClassCount
      )
    : undefined;
  if (returnCounts) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-return-counts`,
        operation: OPERATION,
        view: returnCounts,
        type: 'u32',
        value: '0u'
      })
    );
  }
  const binding = getWGSLKernelBinding;
  const membershipView =
    membership.kind === 'cells' ? membership.cellRows : membership.featurePolygonMembership;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pack-memberships`,
      operation: OPERATION,
      variant: membership.kind,
      invocationCount: membershipCount,
      bindings: [
        binding('memberships', membershipView),
        // Keep subnormal heights and signed zeros intact when producing their ordered keys.
        {name: 'elevations', view: elevations, type: 'u32', access: 'read'},
        ...(sourceRows ? [binding('sourceRows', sourceRows)] : []),
        ...(mask ? [binding('pointMask', mask)] : []),
        ...(returnNumber ? [binding('returnNumbers', returnNumber)] : []),
        ...(returnCounts ? [binding('returnCounts', returnCounts, 'atomic')] : []),
        binding('heightKeys', heightKeys, 'read_write'),
        binding('groupKeys', groupKeys, 'read_write')
      ],
      declarations: /* wgsl */ `
${IS_FINITE_VALUE_BITS_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
const GROUP_COUNT: u32 = ${groupCount}u;
const SOURCE_COUNT: u32 = ${elevations.length}u;`,
      body: /* wgsl */ `
  groupKeys[groupKeysOffset + index] = GROUP_COUNT;
  heightKeys[heightKeysOffset + index] = 0u;
  ${
    membership.kind === 'cells'
      ? `let pointRow = index;
  let groupRow = memberships[membershipsOffset + index];
  if (groupRow >= GROUP_COUNT) { return; }`
      : `if (memberships[membershipsOffset + index] == 0u) { return; }
  let pointRow = index / GROUP_COUNT;
  let groupRow = index % GROUP_COUNT;`
  }
  let sourceRow = ${sourceRows ? 'sourceRows[sourceRowsOffset + pointRow]' : 'pointRow'};
  if (sourceRow >= SOURCE_COUNT) { return; }
  ${mask ? 'if (pointMask[pointMaskOffset + sourceRow] == 0u) { return; }' : ''}
  let elevationWord = elevations[elevationsOffset + sourceRow];
  if (!isFiniteValueBits(elevationWord)) { return; }
  groupKeys[groupKeysOffset + index] = groupRow;
  heightKeys[heightKeysOffset + index] = getZeroNormalizedOrderedKeyFromBits(elevationWord);
  ${
    returnCounts
      ? `let returnClass = returnNumbers[returnNumbersOffset + sourceRow];
  if (returnClass >= 1u && returnClass <= ${returnClassCount}u) {
    atomicAdd(&returnCounts[returnCountsOffset + groupRow * ${returnClassCount}u + returnClass - 1u], 1u);
  }`
      : ''
  }`
    })
  );
  // The second sort is stable: grouping by plot preserves the first sort's height order.
  nodes.push(
    ...new GPUSort({
      id: `${internalId}-sort-height`,
      keys: heightKeys,
      values: groupKeys,
      outputKeys: heightsByHeight,
      outputValues: groupsByHeight
    }).getCommandNodes(graph)
  );
  nodes.push(
    ...new GPUSort({
      id: `${internalId}-sort-group`,
      keys: groupsByHeight,
      values: heightsByHeight,
      outputKeys: sortedGroups,
      outputValues: sortedHeights,
      keyBits: getSortKeyBits(groupCount)
    }).getCommandNodes(graph)
  );
  nodes.push(
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-segment-offsets`,
      operation: OPERATION,
      segmentCount: groupCount,
      sortedKeys: sortedGroups,
      segmentOffsets
    })
  );
  return {segmentOffsets, sortedHeights, returnCounts};
}
