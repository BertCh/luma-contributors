// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  COMPONENT_WORKGROUP_SIZE,
  getWeakComponentForestNodes
} from '../../../analysis-core/kernels/weak-component-forest';
import {
  createFillNode,
  createPublishNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateTrajectoryScratch} from '../../trajectory-analysis/trajectory-binding-validation';
import {
  CONVOY_MAXIMUM_BUCKET_COUNT,
  CONVOY_MAXIMUM_TRACK_COUNT,
  CONVOY_OPERATION
} from './convoy-parameters';
import type {GPUTrajectoryConvoysProps} from './gpu-trajectory-convoys';

type WordView = GraphDataView<'uint32'>;

export function createTrajectoryConvoyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUTrajectoryConvoysProps>,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {trackCount, bucketCount, edges, parameters, output} = props;
  const vertexCount = trackCount * bucketCount;
  const candidateCapacity = vertexCount * bucketCount;
  const levelCount = 1 + Math.floor(Math.log2(bucketCount));
  const neighborCapacity = vertexCount * trackCount;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  validateTrajectoryScratch(graph, id, {
    'trackCount * bucketCount component words': vertexCount * wordBytes,
    'trackCount * bucketCount adjacency offsets': (vertexCount + 1) * wordBytes,
    'trackCount² * bucketCount adjacency slots': neighborCapacity * wordBytes,
    'trackCount * bucketCount interval-mask hierarchy': levelCount * vertexCount * wordBytes,
    'trackCount * bucketCount² compaction words': candidateCapacity * wordBytes
  });
  const {layout} = preflightWGSLKernelNode(graph, {
    id,
    operation: CONVOY_OPERATION,
    invocationCount: vertexCount,
    workgroupSize: COMPONENT_WORKGROUP_SIZE,
    bindings: []
  });
  const scratchId = `${id}-internal`;
  const words = (name: string, length: number) =>
    createContributorTransientView(graph, `${scratchId}-${name}`, 'uint32', length);
  const adjacencyMasks = words('adjacency-masks', vertexCount);
  const offsets = words('offsets', vertexCount + 1);
  const neighbors = words('neighbors', neighborCapacity);
  const coreMask = words('core-mask', vertexCount);
  const parents = words('parents', vertexCount);
  const clusterLabels = words('cluster-labels', vertexCount);
  const converged = words('converged', 1);
  const iterationCount = words('iteration-count', 1);
  const invalidCount = words('invalid-count', 1);
  // Candidate capacity loss, known incomplete input, and certified source coverage.
  const inputEvidence = words('input-evidence', 3);
  const rootMasks = words('root-masks', vertexCount);
  const intervalMasks = words('interval-masks', levelCount * vertexCount);
  const candidateIds = words('candidate-ids', candidateCapacity);
  const flags = words('flags', candidateCapacity);
  const compactIds = words('compact-ids', candidateCapacity);
  const requiredCount = words('required-count', 1);
  const shape = `const TRACK_COUNT: u32 = ${trackCount}u;
const BUCKET_COUNT: u32 = ${bucketCount}u;
const VERTEX_COUNT: u32 = ${vertexCount}u;`;
  const missingComponent = '0xffffffffu';
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-adjacency`,
      operation: CONVOY_OPERATION,
      view: adjacencyMasks,
      type: 'u32',
      value: '0u'
    }),
    createFillNode(graph, {
      id: `${id}-clear-invalid-count`,
      operation: CONVOY_OPERATION,
      view: invalidCount,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-offsets`,
      operation: CONVOY_OPERATION,
      variant: 'prepare-bucket-vertices',
      bindings: [getWGSLKernelBinding('offsets', offsets, 'read_write')],
      invocationCount: vertexCount + 1,
      declarations: shape,
      body: `offsets[offsetsOffset + index] = index * TRACK_COUNT;`
    })
  ];

  if (edges.leftRows.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-observe-edges`,
        operation: CONVOY_OPERATION,
        variant: 'observe-edges',
        bindings: [
          getWGSLKernelBinding('leftRows', edges.leftRows),
          getWGSLKernelBinding('rightRows', edges.rightRows),
          getWGSLKernelBinding('buckets', edges.buckets),
          getWGSLKernelBinding('edgeCount', edges.status.count),
          getWGSLKernelBinding('adjacencyMasks', adjacencyMasks, 'atomic'),
          getWGSLKernelBinding('invalidCount', invalidCount, 'atomic')
        ],
        invocationCount: edges.leftRows.length,
        declarations: shape,
        body: `if (index >= edgeCount[edgeCountOffset]) { return; }
  let leftRow = leftRows[leftRowsOffset + index];
  let rightRow = rightRows[rightRowsOffset + index];
  let bucketIndex = buckets[bucketsOffset + index];
  if (leftRow >= TRACK_COUNT || rightRow >= TRACK_COUNT || bucketIndex >= BUCKET_COUNT) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  if (leftRow != rightRow) {
    let bucketBase = bucketIndex * TRACK_COUNT;
    atomicOr(&adjacencyMasks[adjacencyMasksOffset + bucketBase + leftRow], 1u << rightRow);
    atomicOr(&adjacencyMasks[adjacencyMasksOffset + bucketBase + rightRow], 1u << leftRow);
  }`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-core-tracks`,
      operation: CONVOY_OPERATION,
      variant: 'classify-bucket-core-tracks',
      bindings: [
        getWGSLKernelBinding('adjacencyMasks', adjacencyMasks),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('coreMask', coreMask, 'read_write')
      ],
      invocationCount: vertexCount,
      body: `let closedNeighborhoodSize = countOneBits(adjacencyMasks[adjacencyMasksOffset + index]) + 1u;
  coreMask[coreMaskOffset + index] = u32(closedNeighborhoodSize >= parameters[parametersOffset]);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-adjacency`,
      operation: CONVOY_OPERATION,
      variant: 'expand-core-adjacency',
      bindings: [
        getWGSLKernelBinding('adjacencyMasks', adjacencyMasks),
        getWGSLKernelBinding('coreMask', coreMask),
        getWGSLKernelBinding('neighbors', neighbors, 'read_write')
      ],
      invocationCount: neighborCapacity,
      declarations: shape,
      // One slot per undirected core edge. The published solver skips the out-of-range sentinel.
      body: `let vertex = index / TRACK_COUNT;
  let neighborRow = index % TRACK_COUNT;
  let vertexRow = vertex % TRACK_COUNT;
  let neighbor = vertex - vertexRow + neighborRow;
  let present = neighborRow > vertexRow && coreMask[coreMaskOffset + vertex] != 0u &&
    coreMask[coreMaskOffset + neighbor] != 0u &&
    (adjacencyMasks[adjacencyMasksOffset + vertex] & (1u << neighborRow)) != 0u;
  neighbors[neighborsOffset + index] = select(VERTEX_COUNT, neighbor, present);`
    }),
    ...getWeakComponentForestNodes(graph, {
      id: `${scratchId}-components`,
      operation: CONVOY_OPERATION,
      offsets,
      neighbors,
      vertexMask: coreMask,
      parents,
      converged,
      iterationCount,
      maximumIterations,
      solverWorkgroupCount: layout.x * layout.y * layout.z
    }),
    createConvoyInputEvidenceNode(graph, id, edges, parameters, invalidCount, inputEvidence),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-clusters`,
      operation: CONVOY_OPERATION,
      variant: 'initialize-cluster-membership',
      bindings: [
        getWGSLKernelBinding('parents', parents),
        getWGSLKernelBinding('clusterLabels', clusterLabels, 'read_write'),
        getWGSLKernelBinding('rootMasks', rootMasks, 'read_write')
      ],
      invocationCount: vertexCount,
      body: `clusterLabels[clusterLabelsOffset + index] = parents[parentsOffset + index];
  rootMasks[rootMasksOffset + index] = 0u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-assign-borders`,
      operation: CONVOY_OPERATION,
      variant: 'assign-border-tracks',
      bindings: [
        getWGSLKernelBinding('adjacencyMasks', adjacencyMasks),
        getWGSLKernelBinding('parents', parents),
        getWGSLKernelBinding('clusterLabels', clusterLabels, 'atomic')
      ],
      invocationCount: neighborCapacity,
      declarations: shape,
      // Only core labels can donate membership. Atomic min gives an order-independent tie rule.
      body: `let vertex = index / TRACK_COUNT;
  let neighborRow = index % TRACK_COUNT;
  if (parents[parentsOffset + vertex] != ${missingComponent}) { return; }
  if ((adjacencyMasks[adjacencyMasksOffset + vertex] & (1u << neighborRow)) == 0u) { return; }
  let neighbor = vertex - vertex % TRACK_COUNT + neighborRow;
  let root = parents[parentsOffset + neighbor];
  if (root < VERTEX_COUNT) {
    atomicMin(&clusterLabels[clusterLabelsOffset + vertex], root);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-root-masks`,
      operation: CONVOY_OPERATION,
      variant: 'collect-component-members',
      bindings: [
        getWGSLKernelBinding('clusterLabels', clusterLabels),
        getWGSLKernelBinding('rootMasks', rootMasks, 'atomic')
      ],
      invocationCount: vertexCount,
      declarations: shape,
      body: `let root = clusterLabels[clusterLabelsOffset + index];
  if (root < VERTEX_COUNT) {
    atomicOr(&rootMasks[rootMasksOffset + root], 1u << (index % TRACK_COUNT));
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-base-membership`,
      operation: CONVOY_OPERATION,
      variant: 'bucket-membership',
      bindings: [
        getWGSLKernelBinding('clusterLabels', clusterLabels),
        getWGSLKernelBinding('rootMasks', rootMasks),
        getWGSLKernelBinding('intervalMasks', intervalMasks, 'read_write')
      ],
      invocationCount: vertexCount,
      declarations: shape,
      body: `let root = clusterLabels[clusterLabelsOffset + index];
  intervalMasks[intervalMasksOffset + index] = 0u;
  if (root < VERTEX_COUNT) {
    intervalMasks[intervalMasksOffset + index] = rootMasks[rootMasksOffset + root];
  }`
    })
  );

  // Each dispatch writes a new level and reads only the previous level, so it is race-free
  // across workgroups. Level k holds windows of length 2^k for every start bucket and track.
  for (let level = 1; level < levelCount; level++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-intersect-${level}`,
        operation: CONVOY_OPERATION,
        variant: 'double-interval-length',
        bindings: [getWGSLKernelBinding('intervalMasks', intervalMasks, 'read_write')],
        invocationCount: vertexCount,
        declarations: `${shape}
override LEVEL: u32;`,
        constants: {LEVEL: level},
        body: `let bucketIndex = index / TRACK_COUNT;
  let halfLength = 1u << (LEVEL - 1u);
  let previous = intervalMasksOffset + (LEVEL - 1u) * VERTEX_COUNT + index;
  var members = 0u;
  if (bucketIndex + 2u * halfLength <= BUCKET_COUNT) {
    members = intervalMasks[previous] & intervalMasks[previous + halfLength * TRACK_COUNT];
  }
  intervalMasks[previous + VERTEX_COUNT] = members;`
      })
    );
  }

  const intervalFunctions = `${shape}

fn getBucketMask(bucketIndex: u32, trackRow: u32) -> u32 {
  return intervalMasks[intervalMasksOffset + bucketIndex * TRACK_COUNT + trackRow];
}

fn getWindowMask(firstBucket: u32, lastBucket: u32, trackRow: u32) -> u32 {
  let duration = lastBucket - firstBucket + 1u;
  let level = firstLeadingBit(duration);
  let span = 1u << level;
  let levelOffset = intervalMasksOffset + level * VERTEX_COUNT;
  let first = levelOffset + firstBucket * TRACK_COUNT + trackRow;
  let last = levelOffset + (lastBucket + 1u - span) * TRACK_COUNT + trackRow;
  return intervalMasks[first] & intervalMasks[last];
}`;

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-find-convoys`,
      operation: CONVOY_OPERATION,
      variant: 'maximal-consecutive-convoys',
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('inputEvidence', inputEvidence),
        getWGSLKernelBinding('intervalMasks', intervalMasks),
        getWGSLKernelBinding('candidateIds', candidateIds, 'read_write'),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      invocationCount: candidateCapacity,
      declarations: intervalFunctions,
      body: `candidateIds[candidateIdsOffset + index] = index;
  flags[flagsOffset + index] = 0u;
  // Incomplete input could invent splits or change maximal intervals; suppress results.
  if (inputEvidence[inputEvidenceOffset + 1u] != 0u) { return; }
  let trackRow = index % TRACK_COUNT;
  let windowIndex = index / TRACK_COUNT;
  let firstBucket = windowIndex / BUCKET_COUNT;
  let lastBucket = windowIndex % BUCKET_COUNT;
  if (lastBucket < firstBucket) { return; }
  if (lastBucket - firstBucket + 1u < parameters[parametersOffset + 1u]) { return; }
  let members = getWindowMask(firstBucket, lastBucket, trackRow);
  if (countOneBits(members) < parameters[parametersOffset] ||
      firstTrailingBit(members) != trackRow) { return; }
  if (firstBucket > 0u) {
    if ((getBucketMask(firstBucket - 1u, trackRow) & members) == members) { return; }
  }
  if (lastBucket + 1u < BUCKET_COUNT) {
    if ((getBucketMask(lastBucket + 1u, trackRow) & members) == members) { return; }
  }
  flags[flagsOffset + index] = 1u;`
    }),
    ...new GPUCompaction({
      id: `${scratchId}-compact-convoys`,
      input: candidateIds,
      flags,
      output: compactIds,
      count: requiredCount
    }).getCommandNodes(graph)
  );

  const outputCapacity = output.ids.length;
  if (outputCapacity > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-convoy-rows`,
        operation: CONVOY_OPERATION,
        variant: 'publish-convoy-rows',
        bindings: [
          getWGSLKernelBinding('requiredCount', requiredCount),
          getWGSLKernelBinding('compactIds', compactIds),
          getWGSLKernelBinding('intervalMasks', intervalMasks),
          getWGSLKernelBinding('ids', output.ids, 'read_write'),
          getWGSLKernelBinding('firstBuckets', output.firstBuckets, 'read_write'),
          getWGSLKernelBinding('lastBuckets', output.lastBuckets, 'read_write'),
          getWGSLKernelBinding('memberMasks', output.memberMasks, 'read_write')
        ],
        invocationCount: outputCapacity,
        declarations: intervalFunctions,
        body: `if (index >= requiredCount[requiredCountOffset]) { return; }
  let candidate = compactIds[compactIdsOffset + index];
  let trackRow = candidate % TRACK_COUNT;
  let windowIndex = candidate / TRACK_COUNT;
  let firstBucket = windowIndex / BUCKET_COUNT;
  let lastBucket = windowIndex % BUCKET_COUNT;
  ids[idsOffset + index] = trackRow;
  firstBuckets[firstBucketsOffset + index] = firstBucket;
  lastBuckets[lastBucketsOffset + index] = lastBucket;
  memberMasks[memberMasksOffset + index] = getWindowMask(firstBucket, lastBucket, trackRow);`
      })
    );
  }

  const {status} = output;
  nodes.push(
    createPublishNode(graph, {
      id: `${id}-cardinality`,
      operation: CONVOY_OPERATION,
      requiredCount,
      output: {
        ids: output.ids,
        status: {
          count: status.count,
          overflow: status.overflow,
          requiredCount: status.requiredCount
        }
      }
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-input-status`,
      operation: CONVOY_OPERATION,
      variant: 'publish-input-status',
      bindings: [
        getWGSLKernelBinding('inputEvidence', inputEvidence),
        getWGSLKernelBinding('invalidCount', invalidCount),
        getWGSLKernelBinding('candidateOverflowOut', status.candidateOverflow, 'read_write'),
        getWGSLKernelBinding('inputIncompleteOut', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('invalidCountOut', status.invalidCount, 'read_write')
      ],
      invocationCount: 1,
      body: `candidateOverflowOut[candidateOverflowOutOffset] = inputEvidence[inputEvidenceOffset];
  inputIncompleteOut[inputIncompleteOutOffset] = inputEvidence[inputEvidenceOffset + 1u];
  invalidCountOut[invalidCountOutOffset] = invalidCount[invalidCountOffset];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-solver-status`,
      operation: CONVOY_OPERATION,
      variant: 'publish-solver-status',
      bindings: [
        getWGSLKernelBinding('inputEvidence', inputEvidence),
        getWGSLKernelBinding('requiredCount', requiredCount),
        getWGSLKernelBinding('converged', converged),
        getWGSLKernelBinding('iterationCount', iterationCount),
        getWGSLKernelBinding('convergedOut', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationCountOut', status.iterationCount, 'read_write'),
        getWGSLKernelBinding(
          'iterationLimitReachedOut',
          status.iterationLimitReached,
          'read_write'
        ),
        getWGSLKernelBinding('completeOut', status.complete, 'read_write')
      ],
      invocationCount: 1,
      body: `let stable = converged[convergedOffset] != 0u;
  convergedOut[convergedOutOffset] = u32(stable);
  iterationCountOut[iterationCountOutOffset] = iterationCount[iterationCountOffset];
  iterationLimitReachedOut[iterationLimitReachedOutOffset] = u32(!stable);
  completeOut[completeOutOffset] = u32(stable && inputEvidence[inputEvidenceOffset + 1u] == 0u &&
    inputEvidence[inputEvidenceOffset + 2u] != 0u &&
    requiredCount[requiredCountOffset] <= ${outputCapacity}u);`
    })
  );
  return nodes;
}

function createConvoyInputEvidenceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  edges: GPUTrajectoryConvoysProps['edges'],
  parameters: WordView,
  invalidCount: WordView,
  inputEvidence: WordView
): GPUCommandNode<Parameters> {
  const {status} = edges;
  return createWGSLKernelNode(graph, {
    id: `${id}-check-input`,
    operation: CONVOY_OPERATION,
    variant: 'check-input-evidence',
    bindings: [
      getWGSLKernelBinding('edgeCount', status.count),
      getWGSLKernelBinding('edgeOverflow', status.overflow),
      ...(status.requiredCount
        ? [getWGSLKernelBinding('edgeRequiredCount', status.requiredCount)]
        : []),
      ...(status.candidateOverflow
        ? [getWGSLKernelBinding('edgeCandidateOverflow', status.candidateOverflow)]
        : []),
      ...(status.complete ? [getWGSLKernelBinding('edgeComplete', status.complete)] : []),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('invalidCount', invalidCount),
      getWGSLKernelBinding('inputEvidence', inputEvidence, 'read_write')
    ],
    invocationCount: 1,
    body: `let count = edgeCount[edgeCountOffset];
  let candidateLoss =
    count > ${edges.leftRows.length}u || edgeOverflow[edgeOverflowOffset] != 0u${
      status.requiredCount ? ' || edgeRequiredCount[edgeRequiredCountOffset] > count' : ''
    }${
      status.candidateOverflow ? ' || edgeCandidateOverflow[edgeCandidateOverflowOffset] != 0u' : ''
    };
  let minimumGroupSize = parameters[parametersOffset];
  let minimumBucketCount = parameters[parametersOffset + 1u];
  let parametersValid = minimumGroupSize >= 2u && minimumGroupSize <= ${CONVOY_MAXIMUM_TRACK_COUNT}u &&
    minimumBucketCount >= 1u && minimumBucketCount <= ${CONVOY_MAXIMUM_BUCKET_COUNT}u;
  let sourceCertified = ${status.complete ? 'edgeComplete[edgeCompleteOffset] == 1u' : 'false'};
  let inputIncomplete = candidateLoss || invalidCount[invalidCountOffset] != 0u || !parametersValid${
    status.requiredCount ? ' || edgeRequiredCount[edgeRequiredCountOffset] < count' : ''
  }${status.complete ? ' || !sourceCertified' : ''};
  inputEvidence[inputEvidenceOffset] = u32(candidateLoss);
  inputEvidence[inputEvidenceOffset + 1u] = u32(inputIncomplete);
  inputEvidence[inputEvidenceOffset + 2u] = u32(sourceCertified);`
  });
}
