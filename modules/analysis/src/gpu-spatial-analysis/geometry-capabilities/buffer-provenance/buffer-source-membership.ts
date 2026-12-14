// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCompactPairPort} from '../../../analysis-core/contracts/ports';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  GPUSpatialPredicateJoin,
  preflightGPUSpatialPredicateJoin
} from '../../spatial-join/gpu-spatial-predicate-join';
import type {GPUPolygonOverlayMembership} from '../gpu-polygon-overlay-with-membership';
import type {GPUBufferSurfaceWithMembershipOutput} from './gpu-buffer-surface-with-membership';
import type {GPUBufferSurfaceProps} from '../../polygon-buffer/gpu-buffer-surface';

const OPERATION = 'GPUBufferSurfaceWithMembership';
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'uncertainCount',
  'complete'
] as const;

// Keep one lookahead pair below the predicate join's signed-addressable range.
const MAXIMUM_MEMBERSHIP_CAPACITY = 0x7ffffffd;

export function captureBufferMembership(id: string, input: GPUPolygonOverlayMembership) {
  const path = 'output.membership';
  validateRequirement(id, Boolean(input), `${path} is required`);
  const {
    leftRows,
    rightRows,
    status: statusInput
  } = captureConstructionFields(input, ['leftRows', 'rightRows', 'status']);
  validateRequirement(id, Boolean(statusInput), `${path}.status is required`);
  const status = captureWritableStatusFields(id, statusInput, STATUS_FIELDS, `${path}.status`);
  for (const [name, view] of [
    ['leftRows', leftRows],
    ['rightRows', rightRows],
    ...STATUS_FIELDS.map(key => [`status.${key}`, status[key]] as const)
  ] as const) {
    const port = `${path}.${name}`;
    validateRequirement(id, Boolean(view), `${port} is required`);
    validateSinglePackedView(view, ['uint32'], `${id} ${port}`);
    validateCapacity(
      id,
      `${port}.length`,
      view.length,
      1,
      name.startsWith('status.') ? 1 : MAXIMUM_MEMBERSHIP_CAPACITY
    );
  }
  validateCapacity(
    id,
    `${path}.rightRows.length`,
    rightRows.length,
    leftRows.length,
    leftRows.length
  );
  return Object.freeze({leftRows, rightRows, status});
}

export function getBufferMembershipNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUBufferSurfaceProps['geometry'],
  spatialContext: GPUBufferSurfaceProps['spatialContext'],
  output: GPUBufferSurfaceWithMembershipOutput,
  candidateCapacity: number
): GPUCommandNode<Parameters>[] {
  const membership = output.membership;
  const capacity = membership.leftRows.length;
  const leftRows = createTransientView(graph, `${id}-pair-left`, 'uint32', capacity + 1);
  const rightRows = createTransientView(graph, `${id}-pair-right`, 'uint32', capacity + 1);
  const count = createTransientView(graph, `${id}-pair-count`, 'uint32', 1);
  const overflow = createTransientView(graph, `${id}-pair-overflow`, 'uint32', 1);
  const leftCount = output.geometry.featureOffsets.length - 1;
  const candidateTruncated = createTransientView(
    graph,
    `${id}-candidate-truncated`,
    'uint32',
    leftCount
  );
  const truncatedRows = createTransientView(graph, `${id}-truncated-rows`, 'uint32', leftCount);
  const firstTruncated = createTransientView(graph, `${id}-first-truncated`, 'uint32', 1);
  const status = membership.status;
  const join = createBufferMembershipJoin(
    id,
    geometry,
    spatialContext,
    output,
    candidateCapacity,
    {
      leftRows,
      rightRows,
      status: {
        count,
        overflow,
        requiredCount: status.requiredCount,
        candidateOverflow: status.candidateOverflow
      }
    },
    candidateTruncated
  );
  return [
    ...join.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-mark-truncated-rows`,
      operation: OPERATION,
      invocationCount: leftCount,
      bindings: [
        getWGSLKernelBinding('candidateTruncated', candidateTruncated),
        getWGSLKernelBinding('truncatedRows', truncatedRows, 'read_write')
      ],
      body: `truncatedRows[truncatedRowsOffset + index] =
  select(0xffffffffu, index, candidateTruncated[candidateTruncatedOffset + index] != 0u);`
    }),
    ...new GPUReduction({
      id: `${id}-first-truncated`,
      input: truncatedRows,
      output: firstTruncated,
      operation: 'min'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-whole-feature-prefix`,
      operation: OPERATION,
      // captureBufferMembership validates pair capacity against MAXIMUM_MEMBERSHIP_CAPACITY = 0x7ffffffd.
      // contract-allow: single-invocation binary search of that bounded prefix takes at most 31 bisections.
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('leftRows', leftRows),
        getWGSLKernelBinding('matchedCount', count),
        getWGSLKernelBinding('firstTruncated', firstTruncated),
        getWGSLKernelBinding('candidateOverflow', status.candidateOverflow),
        getWGSLKernelBinding('uncertainCount', status.uncertainCount),
        getWGSLKernelBinding('count', status.count, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: `let matched = matchedCount[matchedCountOffset];
  let overCapacity = matched > ${capacity}u;
  var omittedFeature = firstTruncated[firstTruncatedOffset];
  if (overCapacity) {
    // The lookahead pair identifies the first group that cannot fit in the pair destination.
    omittedFeature = min(omittedFeature, leftRows[leftRowsOffset + ${capacity}u]);
  }
  var lower = 0u;
  var upper = min(matched, ${capacity}u);
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (leftRows[leftRowsOffset + middle] < omittedFeature) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  count[countOffset] = lower;
  overflow[overflowOffset] = select(0u, 1u, overCapacity);
  complete[completeOffset] = select(0u, 1u,
    !overCapacity && (candidateOverflow[candidateOverflowOffset] | uncertainCount[uncertainCountOffset]) == 0u);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-pairs`,
      operation: OPERATION,
      invocationCount: capacity,
      bindings: [
        getWGSLKernelBinding('leftRows', leftRows),
        getWGSLKernelBinding('rightRows', rightRows),
        getWGSLKernelBinding('count', status.count),
        getWGSLKernelBinding('outputRows', membership.leftRows, 'read_write'),
        getWGSLKernelBinding('sourceRows', membership.rightRows, 'read_write')
      ],
      body: `if (index >= count[countOffset]) { return; }
  outputRows[outputRowsOffset + index] = leftRows[leftRowsOffset + index];
  sourceRows[sourceRowsOffset + index] = rightRows[rightRowsOffset + index];`
    })
  ];
}

/** Uses the caller's pair views for a side-effect-free join validation before scratch allocation. */
export function preflightBufferMembership<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUBufferSurfaceProps['geometry'],
  spatialContext: GPUBufferSurfaceProps['spatialContext'],
  output: GPUBufferSurfaceWithMembershipOutput,
  candidateCapacity: number
): void {
  const {leftRows, rightRows, status} = output.membership;
  const {count, requiredCount, overflow, candidateOverflow} = status;
  const join = createBufferMembershipJoin(id, geometry, spatialContext, output, candidateCapacity, {
    leftRows,
    rightRows,
    status: {count, requiredCount, overflow, candidateOverflow}
  });
  preflightGPUSpatialPredicateJoin(join, graph);
}

function createBufferMembershipJoin(
  id: string,
  geometry: GPUBufferSurfaceProps['geometry'],
  spatialContext: GPUBufferSurfaceProps['spatialContext'],
  output: GPUBufferSurfaceWithMembershipOutput,
  candidateCapacity: number,
  pairs: GPUCompactPairPort,
  candidateTruncated?: GraphDataView<'uint32'>
) {
  return new GPUSpatialPredicateJoin({
    id,
    left: output.geometry,
    leftFeatureCount: output.status.count,
    leftStatus: {
      overflow: output.status.overflow,
      candidateOverflow: output.status.candidateOverflow
    },
    right: geometry,
    spatialContext,
    predicate: 'relate',
    pattern: geometry.kind === 'polygons' ? '2********' : '1********',
    candidateCapacity,
    output: {
      pairs,
      candidateTruncated,
      status: {uncertainCount: output.membership.status.uncertainCount}
    }
  });
}
