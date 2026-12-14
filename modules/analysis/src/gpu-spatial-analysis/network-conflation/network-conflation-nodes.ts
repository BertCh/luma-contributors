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
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createLinePrefixNode, FIND_LINE_WGSL} from '../line-segmentize/line-segmentize-kernels';
import {getSegmentBVHNodes} from '../../analysis-core/graph-support/segment-bvh';
import {getSpatialJoinCandidateNodes} from '../spatial-join/spatial-join-candidates';
import type {
  GPULinearNetworkConflationGeometry,
  GPULinearNetworkConflationProps
} from './gpu-linear-network-conflation';
import {
  CONFLATION_RESULT_WORDS,
  CONFLATION_SEGMENT_TABLE_BODY,
  CONFLATION_SEGMENT_WORDS,
  CONFLATION_VERTEX_WGSL,
  getConflationSegmentTableWGSL
} from './network-conflation-kernels';
import {
  getConflationAssignmentNodes,
  publishConflationFeatures,
  writeEmptyConflationResults
} from './network-conflation-assignment';
import {
  NETWORK_CONFLATION_MAXIMUM_COORDINATE,
  NETWORK_CONFLATION_MINIMUM_SEGMENT_AXIS_DELTA,
  NETWORK_CONFLATION_OPERATION,
  NETWORK_CONFLATION_PARAMETER_WGSL
} from './network-conflation-parameters';
import {getConflationTopologyNodes} from './network-conflation-topology-nodes';

const OPERATION = NETWORK_CONFLATION_OPERATION;

/** Assemble the network-specific stages around the existing indexed BVH join. */
export function getNetworkConflationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPULinearNetworkConflationProps,
  id: string,
  leafCapacity: number
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const {source, target, output, parameters} = props;
  const {status, segmentPairs, paths} = output;
  const topologyStage =
    props.topology && paths ? {topology: props.topology, paths, geometryStatus: status} : undefined;
  const unresolvedCount = createTransientView(graph, `${id}-unresolved`, 'uint32', 1);
  const sourceInvalid = getGeometryValidationNodes(graph, nodes, `${id}-source`, source);
  const targetInvalid = getGeometryValidationNodes(graph, nodes, `${id}-target`, target);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-invalid-count`,
      operation: OPERATION,
      variant: 'invalid-count',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('sourceInvalid', sourceInvalid),
        getWGSLKernelBinding('targetInvalid', targetInvalid),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
      ],
      declarations: NETWORK_CONFLATION_PARAMETER_WGSL,
      body: `invalidCount[invalidCountOffset] = sourceInvalid[sourceInvalidOffset] +
      targetInvalid[targetInvalidOffset] + select(1u, 0u, validConflationParameters());`
    })
  );

  const targetFeatureCount = target.lineOffsets.length - 1;
  const results =
    targetFeatureCount > 0
      ? createTransientView(
          graph,
          `${id}-results`,
          'uint32',
          targetFeatureCount * CONFLATION_RESULT_WORDS
        )
      : undefined;
  if (
    results &&
    source.lineOffsets.length > 1 &&
    source.positions.length > 1 &&
    target.positions.length > 1
  ) {
    const sourceGeometry = getSegmentGeometryNodes(
      graph,
      nodes,
      `${id}-source`,
      source,
      status.invalidCount
    );
    const targetGeometry = getSegmentGeometryNodes(
      graph,
      nodes,
      `${id}-target`,
      target,
      status.invalidCount
    );
    const {bvh, nodes: bvhNodes} = getSegmentBVHNodes(graph, {
      id: `${id}-source-index`,
      operation: OPERATION,
      minima: sourceGeometry.minima,
      maxima: sourceGeometry.maxima,
      leafCapacity,
      spatialSort: true
    });
    nodes.push(...bvhNodes);
    const candidatePairs = createTransientView(
      graph,
      `${id}-candidate-pairs`,
      'uint32x2',
      props.candidateCapacity
    );
    const candidateTruncated = topologyStage
      ? createTransientView(graph, `${id}-truncated-segments`, 'uint32', target.positions.length)
      : undefined;
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-candidates`,
        operation: OPERATION,
        view: candidatePairs,
        type: 'u32',
        value: '0xffffffffu'
      }),
      ...getSpatialJoinCandidateNodes(graph, {
        id: `${id}-probe`,
        leftCount: target.positions.length,
        rightCount: source.positions.length,
        leftMinima: targetGeometry.minima,
        leftMaxima: targetGeometry.maxima,
        tree: {
          nodeMinima: bvh.nodeMinima as GraphDataView<'float32x2'>,
          nodeMaxima: bvh.nodeMaxima as GraphDataView<'float32x2'>,
          leafIds: bvh.leafIds,
          internalNodeCount: bvh.internalNodeCount,
          spatialSort: true
        },
        candidateCapacity: props.candidateCapacity,
        margin: parameters,
        state: status.requiredCandidateCount,
        candidatePairs,
        candidateTruncated,
        candidateOverflow: status.candidateOverflow,
        bvhOverflow: bvh.overflow
      }),
      ...getConflationAssignmentNodes(graph, {
        id,
        parameters,
        candidatePairs,
        sourceSegments: sourceGeometry.segments,
        targetSegments: targetGeometry.segments,
        targetFeatureCount,
        assignmentRows: results,
        unresolvedCount,
        segmentPairs,
        topologyStage,
        candidateTruncated
      })
    );
  } else {
    if (results) nodes.push(writeEmptyConflationResults(graph, id, results, targetFeatureCount));
    const emptyScalars = {
      candidateOverflow: status.candidateOverflow,
      requiredCandidateCount: status.requiredCandidateCount,
      unresolvedCount,
      pairCount: segmentPairs?.status.count,
      pairRequiredCount: segmentPairs?.status.requiredCount,
      pairOverflow: segmentPairs?.status.overflow
    };
    for (const [name, view] of Object.entries(emptyScalars)) {
      if (view)
        nodes.push(
          createFillNode(graph, {
            id: `${id}-empty-${name}`,
            operation: OPERATION,
            view,
            type: 'u32',
            value: '0u'
          })
        );
    }
    if (topologyStage) nodes.push(...getConflationTopologyNodes(graph, id, topologyStage));
  }

  if (results) nodes.push(...publishConflationFeatures(graph, id, results, props));
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-complete`,
      operation: OPERATION,
      variant: 'complete',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('invalidCount', status.invalidCount),
        getWGSLKernelBinding('candidateOverflow', status.candidateOverflow),
        getWGSLKernelBinding('unresolvedCount', unresolvedCount),
        ...(status.unresolvedCount
          ? [getWGSLKernelBinding('unresolvedCountOutput', status.unresolvedCount, 'read_write')]
          : []),
        ...(segmentPairs
          ? [getWGSLKernelBinding('pairOverflow', segmentPairs.status.overflow)]
          : []),
        ...(paths ? [getWGSLKernelBinding('pathsComplete', paths.status.complete)] : []),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: `let unresolved = unresolvedCount[unresolvedCountOffset];
      complete[completeOffset] = select(0u, 1u,
        invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u &&
        unresolved == 0u ${segmentPairs ? '&& pairOverflow[pairOverflowOffset] == 0u' : ''}
        ${paths ? '&& pathsComplete[pathsCompleteOffset] != 0u' : ''});
      ${status.unresolvedCount ? 'unresolvedCountOutput[unresolvedCountOutputOffset] = unresolved;' : ''}`
    })
  );
  return nodes;
}

/** One flag for each malformed CSR offset or invalid vertex row. */
function getGeometryValidationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  geometry: GPULinearNetworkConflationGeometry
): GraphDataView<'uint32'> {
  const {positions, lineOffsets} = geometry;
  const flags = createTransientView(
    graph,
    `${id}-invalid-rows`,
    'uint32',
    positions.length + lineOffsets.length
  );
  const invalid = createTransientView(graph, `${id}-invalid`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-validate-geometry`,
      operation: OPERATION,
      variant: 'validate-geometry',
      invocationCount: flags.length,
      bindings: [
        getWGSLKernelBinding('lineOffsets', lineOffsets),
        ...(positions.length ? [getWGSLKernelBinding('positions', positions)] : []),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      declarations: `const OFFSET_COUNT: u32 = ${lineOffsets.length}u;
const VERTEX_COUNT: u32 = ${positions.length}u;
const MAXIMUM_COORDINATE: f32 = ${NETWORK_CONFLATION_MAXIMUM_COORDINATE}.0;
${IS_FINITE_VALUE_WGSL}
${
  positions.length
    ? `const LINE_COUNT: u32 = ${lineOffsets.length - 1}u;
const MINIMUM_SEGMENT_AXIS_DELTA: f32 = ${NETWORK_CONFLATION_MINIMUM_SEGMENT_AXIS_DELTA};
${FIND_LINE_WGSL}
${CONFLATION_VERTEX_WGSL}
fn sameCoordinate(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}
fn isValidPosition(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2f(MAXIMUM_COORDINATE));
}
fn startsUnsupportedShortSegment(row: u32, position: vec2f) -> bool {
  if (row + 1u >= VERTEX_COUNT) { return false; }
  let next = loadVertex(row + 1u);
  if (!isValidPosition(next) || any(abs(next - position) >= vec2f(MINIMUM_SEGMENT_AXIS_DELTA))) {
    return false;
  }
  // Compare stored coordinates so a flushed delta cannot masquerade as a repeated vertex.
  if (sameCoordinate(position.x, next.x) && sameCoordinate(position.y, next.y)) { return false; }
  let feature = findLine(row);
  return feature != NO_LINE && row + 1u < lineOffsets[lineOffsetsOffset + feature + 1u];
}`
    : ''
}`,
      body: `var valid = false;
  if (index < OFFSET_COUNT) {
    let offset = lineOffsets[lineOffsetsOffset + index];
    valid = offset <= VERTEX_COUNT;
    if (index == 0u) { valid = valid && offset == 0u; }
    if (index > 0u) { valid = valid && lineOffsets[lineOffsetsOffset + index - 1u] <= offset; }
    if (index + 1u == OFFSET_COUNT) { valid = valid && offset == VERTEX_COUNT; }
  }${
    positions.length
      ? ` else {
    let row = index - OFFSET_COUNT;
    let position = loadVertex(row);
    valid = isValidPosition(position) && !startsUnsupportedShortSegment(row, position);
  }`
      : ''
  }
  flags[flagsOffset + index] = select(1u, 0u, valid);`
    }),
    ...new GPUReduction({
      id: `${id}-count-invalid`,
      input: flags,
      output: invalid,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  return invalid;
}

/** Use the shared line prefix on sanitized offsets so invalid frames cannot race on measures. */
function getSegmentGeometryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  geometry: GPULinearNetworkConflationGeometry,
  invalidCount: GraphDataView<'uint32'>
) {
  const {positions, lineOffsets} = geometry;
  const safeOffsets = createTransientView(
    graph,
    `${id}-safe-offsets`,
    'uint32',
    lineOffsets.length
  );
  const measures = createTransientView(graph, `${id}-measures`, 'float32', positions.length);
  const minima = createTransientView(graph, `${id}-minima`, 'float32x2', positions.length);
  const maxima = createTransientView(graph, `${id}-maxima`, 'float32x2', positions.length);
  const segments = createTransientView(
    graph,
    `${id}-segments`,
    'uint32',
    positions.length * CONFLATION_SEGMENT_WORDS
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-sanitize-offsets`,
      operation: OPERATION,
      variant: 'sanitize-offsets',
      invocationCount: lineOffsets.length,
      bindings: [
        getWGSLKernelBinding('lineOffsets', lineOffsets),
        getWGSLKernelBinding('invalidCount', invalidCount),
        getWGSLKernelBinding('safeOffsets', safeOffsets, 'read_write')
      ],
      body: `safeOffsets[safeOffsetsOffset + index] =
    select(0u, lineOffsets[lineOffsetsOffset + index], invalidCount[invalidCountOffset] == 0u);`
    }),
    createLinePrefixNode(graph, {
      id: `${id}-line-measures`,
      operation: OPERATION,
      positions,
      lineOffsets: safeOffsets,
      coordinateSystem: 'planar',
      radius: 1,
      rowMeasures: measures
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-segment-table`,
      operation: OPERATION,
      variant: 'segment-table',
      invocationCount: positions.length,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('lineOffsets', safeOffsets),
        getWGSLKernelBinding('measures', measures),
        getWGSLKernelBinding('minima', minima, 'read_write'),
        getWGSLKernelBinding('maxima', maxima, 'read_write'),
        getWGSLKernelBinding('segments', segments, 'read_write')
      ],
      declarations: getConflationSegmentTableWGSL(lineOffsets.length - 1),
      body: CONFLATION_SEGMENT_TABLE_BODY
    })
  );
  return {minima, maxima, segments};
}
