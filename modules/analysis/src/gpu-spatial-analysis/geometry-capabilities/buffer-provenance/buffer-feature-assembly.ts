// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SCAN_TOTAL_WGSL} from '../../../analysis-core/kernels/scan-total';
import type {
  GPUBufferSurfaceOutput,
  GPUBufferSurfaceProps
} from '../../polygon-buffer/gpu-buffer-surface';

const OPERATION = 'GPUBufferSurfaceWithMembership';

type BufferGeometry = GPUBufferSurfaceOutput['geometry'];

export function createBufferFeatureOutput<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  polygonCapacity: number,
  vertexCapacity: number,
  boundaryCapacity: number
) {
  const scalar = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', 1);
  const offsets = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', polygonCapacity + 1);
  return {
    geometry: {
      kind: 'polygons' as const,
      positions: createTransientView(graph, `${id}-positions`, 'float32x2', vertexCapacity),
      featureOffsets: offsets('features'),
      polygonOffsets: offsets('polygons'),
      ringOffsets: offsets('rings')
    },
    status: {
      count: scalar('count'),
      requiredRingCount: scalar('required-ring-count'),
      overflow: scalar('overflow'),
      candidateOverflow: scalar('candidate-overflow'),
      uncertainCount: scalar('uncertain-count'),
      nodedSegmentRequiredCount: scalar('noded-segment-required-count')
    },
    boundary: {
      endpoints: createTransientView(graph, `${id}-edges`, 'float32x4', boundaryCapacity),
      operandIds: createTransientView(graph, `${id}-edge-operands`, 'uint32', boundaryCapacity),
      sourceFeatureIds: createTransientView(
        graph,
        `${id}-edge-sources`,
        'uint32',
        boundaryCapacity
      ),
      status: {
        count: scalar('edge-count'),
        requiredCount: scalar('edge-required-count'),
        overflow: scalar('edge-overflow'),
        candidateOverflow: scalar('edge-candidate-overflow')
      }
    }
  };
}

// State words 0..3 are running polygon, ring, vertex and boundary-edge counts.
// Words 4..10 carry candidate loss, final loss, four requirements/diagnostics and boundary loss.
// Word 11 reports intermediate loss of the source currently being appended.
// The append plan snapshots the four starting counts and the four accepted increments.
const STATE_WORD_COUNT = 12;
const PLAN_WORD_COUNT = 8;
const CANDIDATE_OVERFLOW = 4;

export function createBufferFeatureAssembly<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUBufferSurfaceOutput,
  featureCount: number,
  dissolve: boolean
) {
  const state = createTransientView(graph, `${id}-assembly-state`, 'uint32', STATE_WORD_COUNT);
  const plan = createTransientView(graph, `${id}-assembly-plan`, 'uint32', PLAN_WORD_COUNT);
  const ringCapacity = output.geometry.ringOffsets.length - 1;
  const grouped: BufferGeometry = dissolve
    ? {
        kind: 'polygons',
        positions: createTransientView(
          graph,
          `${id}-grouped-positions`,
          'float32x2',
          featureCount * output.geometry.positions.length
        ),
        featureOffsets: createTransientView(
          graph,
          `${id}-grouped-features`,
          'uint32',
          featureCount + 1
        ),
        polygonOffsets: createTransientView(
          graph,
          `${id}-grouped-polygons`,
          'uint32',
          featureCount * ringCapacity + 1
        ),
        ringOffsets: createTransientView(
          graph,
          `${id}-grouped-rings`,
          'uint32',
          featureCount * ringCapacity + 1
        )
      }
    : output.geometry;
  return {
    state,
    plan,
    grouped,
    reset: createFillNode(graph, {
      id: `${id}-reset-assembly`,
      operation: OPERATION,
      view: state,
      type: 'u32',
      value: '0u'
    })
  };
}

export function getBufferFeatureAppendNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  row: number,
  source: GPUBufferSurfaceProps,
  local: ReturnType<typeof createBufferFeatureOutput<Parameters>>,
  assembly: ReturnType<typeof createBufferFeatureAssembly<Parameters>>,
  ranges: GraphDataView<'uint32'>,
  dissolve: boolean
): GPUCommandNode<Parameters>[] {
  const {state, plan, grouped} = assembly;
  const {output} = source;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-record-noding-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('nodedRequired', local.status.nodedSegmentRequiredCount),
        getWGSLKernelBinding('uncertainCount', local.status.uncertainCount)
      ],
      declarations: SCAN_TOTAL_WGSL,
      body: `let required = nodedRequired[nodedRequiredOffset];
  state[stateOffset + 8u] = getSaturatedScanSum(state[stateOffset + 8u], uncertainCount[uncertainCountOffset]);
  state[stateOffset + 9u] = max(state[stateOffset + 9u], required);
  state[stateOffset + 11u] = select(0u, 1u, required > ${source.capacity.nodedSegments}u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-append-plan`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('plan', plan, 'read_write'),
        getWGSLKernelBinding('ranges', ranges),
        getWGSLKernelBinding('polygonCount', local.status.count),
        getWGSLKernelBinding('polygonOffsets', local.geometry.polygonOffsets),
        getWGSLKernelBinding('ringOffsets', local.geometry.ringOffsets),
        getWGSLKernelBinding('candidateOverflow', local.status.candidateOverflow),
        getWGSLKernelBinding('overflow', local.status.overflow)
      ],
      body: `let polygons = polygonCount[polygonCountOffset];
  let rings = polygonOffsets[polygonOffsetsOffset + polygons];
  let vertices = ringOffsets[ringOffsetsOffset + rings];
  let polygonBase = state[stateOffset];
  let ringBase = state[stateOffset + 1u];
  let vertexBase = state[stateOffset + 2u];
  let edgeBase = state[stateOffset + 3u];
  let candidateLoss = candidateOverflow[candidateOverflowOffset] | ranges[rangesOffset + 6u] |
    state[stateOffset + 11u];
  state[stateOffset + 11u] = candidateLoss;
  let localLoss = overflow[overflowOffset] != 0u;
  let fit = rings <= ${grouped.ringOffsets.length - 1}u - ringBase &&
    vertices <= ${grouped.positions.length}u - vertexBase;
  ${
    dissolve
      ? `let accept = candidateLoss == 0u && !localLoss && fit;
  state[stateOffset + 4u] |= select(0u, 1u, !accept);`
      : `let accept = candidateLoss == 0u && !localLoss && fit && state[stateOffset + 5u] == 0u;
  state[stateOffset + 4u] |= candidateLoss;
  state[stateOffset + 5u] |= select(0u, 1u, candidateLoss == 0u && (localLoss || !fit));`
  }
  plan[planOffset] = polygonBase;
  plan[planOffset + 1u] = ringBase;
  plan[planOffset + 2u] = vertexBase;
  plan[planOffset + 3u] = edgeBase;
  plan[planOffset + 4u] = select(0u, polygons, accept);
  plan[planOffset + 5u] = select(0u, rings, accept);
  plan[planOffset + 6u] = select(0u, vertices, accept);
  plan[planOffset + 7u] = select(0u, 1u, accept);`
    })
  ];
  if (!dissolve) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-append-boundary-plan`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('state', state, 'read_write'),
          getWGSLKernelBinding('plan', plan, 'read_write'),
          getWGSLKernelBinding('edgeCount', local.boundary.status.count),
          getWGSLKernelBinding('edgeRequired', local.boundary.status.requiredCount),
          getWGSLKernelBinding('ringRequired', local.status.requiredRingCount),
          getWGSLKernelBinding('edgeOverflow', local.boundary.status.overflow)
        ],
        declarations: SCAN_TOTAL_WGSL,
        body: `let edges = edgeCount[edgeCountOffset];
  let fits = edges <= ${output.boundary.endpoints.length}u - plan[planOffset + 3u];
  let reliable = state[stateOffset + 11u] == 0u;
  let lost = reliable && (edgeOverflow[edgeOverflowOffset] != 0u || !fits);
  let accepted = plan[planOffset + 7u] != 0u && !lost;
  if (!accepted) {
    plan[planOffset + 4u] = 0u;
    plan[planOffset + 5u] = 0u;
    plan[planOffset + 6u] = 0u;
  }
  plan[planOffset + 7u] = select(0u, edges, accepted);
  state[stateOffset + 5u] |= select(0u, 1u, lost);
  state[stateOffset + 10u] |= select(0u, 1u, reliable && !accepted &&
    (edgeOverflow[edgeOverflowOffset] != 0u || (edges > 0u && state[stateOffset + 5u] != 0u)));
  state[stateOffset + 6u] = getSaturatedScanSum(state[stateOffset + 6u], ringRequired[ringRequiredOffset]);
  state[stateOffset + 7u] = getSaturatedScanSum(state[stateOffset + 7u], edgeRequired[edgeRequiredOffset]);`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-append-positions`,
      operation: OPERATION,
      invocationCount: local.geometry.positions.length,
      bindings: [
        getWGSLKernelBinding('plan', plan),
        getWGSLKernelBinding('positions', local.geometry.positions),
        getWGSLKernelBinding('destination', grouped.positions, 'read_write')
      ],
      body: `if (index >= plan[planOffset + 6u]) { return; }
  let row = plan[planOffset + 2u] + index;
  destination[destinationOffset + 2u * row] = positions[positionsOffset + 2u * index];
  destination[destinationOffset + 2u * row + 1u] = positions[positionsOffset + 2u * index + 1u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-append-offsets`,
      operation: OPERATION,
      invocationCount: local.geometry.ringOffsets.length,
      bindings: [
        getWGSLKernelBinding('plan', plan),
        getWGSLKernelBinding('sourcePolygons', local.geometry.polygonOffsets),
        getWGSLKernelBinding('sourceRings', local.geometry.ringOffsets),
        getWGSLKernelBinding('features', grouped.featureOffsets, 'read_write'),
        getWGSLKernelBinding('polygons', grouped.polygonOffsets, 'read_write'),
        getWGSLKernelBinding('rings', grouped.ringOffsets, 'read_write')
      ],
      body: `let polygonBase = plan[planOffset];
  let ringBase = plan[planOffset + 1u];
  let vertexBase = plan[planOffset + 2u];
  let polygonCount = plan[planOffset + 4u];
  let ringCount = plan[planOffset + 5u];
  if (index <= polygonCount) {
    polygons[polygonsOffset + polygonBase + index] = ringBase + sourcePolygons[sourcePolygonsOffset + index];
    ${dissolve ? '' : 'features[featuresOffset + polygonBase + index] = polygonBase + index;'}
  }
  if (index <= ringCount) {
    rings[ringsOffset + ringBase + index] = vertexBase + sourceRings[sourceRingsOffset + index];
  }
  ${
    dissolve
      ? `if (index == 0u) {
    features[featuresOffset + ${row}u] = polygonBase;
    features[featuresOffset + ${row + 1}u] = polygonBase + polygonCount;
  }`
      : ''
  }`
    })
  );
  if (!dissolve) {
    const {boundary, featureSources} = output;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-append-boundary`,
        operation: OPERATION,
        invocationCount: Math.min(local.boundary.endpoints.length, boundary.endpoints.length),
        bindings: [
          getWGSLKernelBinding('plan', plan),
          getWGSLKernelBinding('edges', local.boundary.endpoints),
          getWGSLKernelBinding('endpoints', boundary.endpoints, 'read_write'),
          getWGSLKernelBinding('operands', boundary.operandIds, 'read_write'),
          getWGSLKernelBinding('identities', boundary.sourceFeatureIds, 'read_write'),
          ...(boundary.sourceFeatureRows
            ? [getWGSLKernelBinding('sourceRows', boundary.sourceFeatureRows, 'read_write')]
            : []),
          ...(source.geometry.sourceIds
            ? [getWGSLKernelBinding('sourceIds', source.geometry.sourceIds)]
            : [])
        ],
        body: `if (index >= plan[planOffset + 7u]) { return; }
  let row = plan[planOffset + 3u] + index;
  for (var component = 0u; component < 4u; component++) {
    endpoints[endpointsOffset + 4u * row + component] = edges[edgesOffset + 4u * index + component];
  }
  operands[operandsOffset + row] = 0u;
  identities[identitiesOffset + row] = ${source.geometry.sourceIds ? `sourceIds[sourceIdsOffset + ${row}u]` : `${row}u`};
  ${boundary.sourceFeatureRows ? `sourceRows[sourceRowsOffset + row] = ${row}u;` : ''}`
      })
    );
    if (featureSources) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-append-representatives`,
          operation: OPERATION,
          invocationCount: local.geometry.featureOffsets.length - 1,
          bindings: [
            getWGSLKernelBinding('plan', plan),
            getWGSLKernelBinding('sourceRows', featureSources.sourceRows, 'read_write'),
            getWGSLKernelBinding('operands', featureSources.operandIds, 'read_write'),
            getWGSLKernelBinding('mixed', featureSources.mixed, 'read_write')
          ],
          body: `if (index >= plan[planOffset + 4u]) { return; }
  let row = plan[planOffset] + index;
  sourceRows[sourceRowsOffset + row] = ${row}u;
  operands[operandsOffset + row] = 0u;
  mixed[mixedOffset + row] = 0u;`
        })
      );
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-advance-prefix`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('plan', plan)
      ],
      body: `state[stateOffset] += plan[planOffset + 4u];
  state[stateOffset + 1u] += plan[planOffset + 5u];
  state[stateOffset + 2u] += plan[planOffset + 6u];
  ${dissolve ? '' : 'state[stateOffset + 3u] += plan[planOffset + 7u];'}`
    })
  );
  return nodes;
}

export function getBufferFeatureFinishNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUBufferSurfaceOutput,
  assembly: ReturnType<typeof createBufferFeatureAssembly<Parameters>>,
  dissolve: boolean
): GPUCommandNode<Parameters>[] {
  const {state, grouped} = assembly;
  const {status, boundary, featureSources} = output;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-pad-offsets`,
      operation: OPERATION,
      invocationCount: grouped.ringOffsets.length,
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('polygons', grouped.polygonOffsets, 'read_write'),
        getWGSLKernelBinding('rings', grouped.ringOffsets, 'read_write'),
        ...(dissolve
          ? []
          : [getWGSLKernelBinding('features', grouped.featureOffsets, 'read_write')]),
        ...(!dissolve && featureSources
          ? [
              getWGSLKernelBinding('sourceRows', featureSources.sourceRows, 'read_write'),
              getWGSLKernelBinding('operands', featureSources.operandIds, 'read_write'),
              getWGSLKernelBinding('mixed', featureSources.mixed, 'read_write')
            ]
          : [])
      ],
      body: `let polygonsWritten = state[stateOffset];
  let ringsWritten = state[stateOffset + 1u];
  if (index > polygonsWritten) {
    polygons[polygonsOffset + index] = ringsWritten;
    ${dissolve ? '' : 'features[featuresOffset + index] = polygonsWritten;'}
  }
  if (index > ringsWritten) { rings[ringsOffset + index] = state[stateOffset + 2u]; }
  ${
    !dissolve && featureSources
      ? `if (index >= polygonsWritten && index < ${featureSources.sourceRows.length}u) {
    sourceRows[sourceRowsOffset + index] = 0xffffffffu;
    operands[operandsOffset + index] = 0xffffffffu;
    mixed[mixedOffset + index] = 0u;
  }`
      : ''
  }`
    })
  ];
  if (!dissolve) {
    const publish = (
      name: string,
      fields: ReadonlyArray<readonly [string, GraphDataView<'uint32'> | undefined, number]>
    ) => {
      const views = fields.flatMap(([field, view, word]) => (view ? [{field, view, word}] : []));
      return createWGSLKernelNode(graph, {
        id: `${id}-publish-${name}`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('state', state),
          ...views.map(({field, view}) => getWGSLKernelBinding(field, view, 'read_write'))
        ],
        body: views
          .map(({field, word}) => `${field}[${field}Offset] = state[stateOffset + ${word}u];`)
          .join('\n')
      });
    };
    nodes.push(
      publish('status', [
        ['count', status.count, 0],
        ['ringCount', status.ringCount, 1],
        ['candidateOverflow', status.candidateOverflow, CANDIDATE_OVERFLOW],
        ['overflow', status.overflow, 5],
        ['requiredRingCount', status.requiredRingCount, 6],
        ['uncertainCount', status.uncertainCount, 8],
        ['nodedRequired', status.nodedSegmentRequiredCount, 9]
      ]),
      publish('boundary-status', [
        ['count', boundary.status.count, 3],
        ['requiredCount', boundary.status.requiredCount, 7],
        ['candidateOverflow', boundary.status.candidateOverflow, CANDIDATE_OVERFLOW],
        ['overflow', boundary.status.overflow, 10]
      ])
    );
  }
  return nodes;
}

export function getBufferFeatureDissolveStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  state: GraphDataView<'uint32'>,
  output: GPUBufferSurfaceOutput,
  counts: {
    nodedSegmentRequiredCount: GraphDataView<'uint32'>;
    ringCount: GraphDataView<'uint32'>;
    requiredRingCount: GraphDataView<'uint32'>;
  },
  nodedCapacity: number
): GPUCommandNode<Parameters>[] {
  const capacityLoss = createTransientView(graph, `${id}-dissolve-capacity-loss`, 'uint32', 2);
  const measureCapacityLoss = createWGSLKernelNode(graph, {
    id: `${id}-measure-dissolve-capacity-loss`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('boundaryRequired', output.boundary.status.requiredCount),
      getWGSLKernelBinding('ringsWritten', counts.ringCount),
      getWGSLKernelBinding('ringsRequired', counts.requiredRingCount),
      getWGSLKernelBinding('capacityLoss', capacityLoss, 'read_write')
    ],
    body: `let boundaryLoss = boundaryRequired[boundaryRequiredOffset] > ${output.boundary.endpoints.length}u;
  // Ring assembly counts a ring only if it fits into both the ring table and vertex buffer.
  let ringLoss = ringsRequired[ringsRequiredOffset] > ringsWritten[ringsWrittenOffset];
  capacityLoss[capacityLossOffset] = select(0u, 1u, boundaryLoss);
  capacityLoss[capacityLossOffset + 1u] = select(0u, 1u, boundaryLoss || ringLoss);`
  });
  const publishLoss = createWGSLKernelNode(graph, {
    id: `${id}-source-buffer-loss`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('state', state),
      getWGSLKernelBinding('dissolveRequired', counts.nodedSegmentRequiredCount),
      getWGSLKernelBinding('capacityLoss', capacityLoss),
      getWGSLKernelBinding('candidateOverflow', output.status.candidateOverflow, 'read_write'),
      getWGSLKernelBinding(
        'boundaryCandidateOverflow',
        output.boundary.status.candidateOverflow,
        'read_write'
      ),
      getWGSLKernelBinding('overflow', output.status.overflow, 'read_write'),
      getWGSLKernelBinding('boundaryOverflow', output.boundary.status.overflow, 'read_write'),
      ...(output.status.nodedSegmentRequiredCount
        ? [
            getWGSLKernelBinding(
              'nodedRequired',
              output.status.nodedSegmentRequiredCount,
              'read_write'
            )
          ]
        : [])
    ],
    body: `let required = dissolveRequired[dissolveRequiredOffset];
  let dissolveNodingLoss = required > ${nodedCapacity}u;
  let loss = state[stateOffset + ${CANDIDATE_OVERFLOW}u] | select(0u, 1u, dissolveNodingLoss);
  candidateOverflow[candidateOverflowOffset] |= loss;
  boundaryCandidateOverflow[boundaryCandidateOverflowOffset] |= loss;
  if (dissolveNodingLoss) {
    // Remove the inherited noding flag and retain independently observed destination loss.
    overflow[overflowOffset] = capacityLoss[capacityLossOffset + 1u];
    boundaryOverflow[boundaryOverflowOffset] = capacityLoss[capacityLossOffset];
  }
  ${
    output.status.nodedSegmentRequiredCount
      ? 'nodedRequired[nodedRequiredOffset] = max(required, state[stateOffset + 9u]);'
      : ''
  }`
  });
  const nodes = [measureCapacityLoss, publishLoss];
  if (output.status.uncertainCount) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-dissolve-uncertainty`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('state', state),
          getWGSLKernelBinding('uncertainCount', output.status.uncertainCount, 'read_write')
        ],
        declarations: SCAN_TOTAL_WGSL,
        body: `uncertainCount[uncertainCountOffset] =
  getSaturatedScanSum(state[stateOffset + 8u], uncertainCount[uncertainCountOffset]);`
      })
    );
  }
  return nodes;
}
