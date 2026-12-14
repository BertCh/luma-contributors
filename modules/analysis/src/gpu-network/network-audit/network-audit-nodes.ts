// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getWeakComponentForestNodes} from '../../analysis-core/kernels/weak-component-forest';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {NetworkAuditPlan} from './gpu-network-audit';
import {
  AUDIT_DEGREE_BITS_WGSL,
  AUDIT_EDGE_CLASSIFICATION_DECLARATIONS,
  AUDIT_EDGE_CLASSIFICATION_WGSL,
  AUDIT_EDGE_RECORDS_WGSL,
  AUDIT_NONE_WGSL,
  AUDIT_SORTED_KEYS_WGSL,
  getClassifyAuditNodesWGSL,
  getPrepareAuditEdgesWGSL,
  getRegisterAuditDegreesWGSL
} from './network-audit-kernels';
import {NETWORK_AUDIT_OPERATION} from './network-audit-parameters';

type WordView = GraphDataView<'uint32'>;

export function getNetworkAuditNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: NetworkAuditPlan,
  solverWorkgroupCount: number
): GPUCommandNode<Parameters>[] {
  const {id, edges, edgeDirections, edgeGroups, edgeCount, nodeCount, noding, output} = plan;
  const {status} = output;
  const operation = NETWORK_AUDIT_OPERATION;
  const scratchId = `${id}-internal`;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${scratchId}-${name}`, 'uint32', length);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const addKernel = (
    variant: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(createWGSLKernelNode(graph, {...props, id: `${id}-${variant}`, operation, variant}));
  };
  const clear = (name: string, view: GraphDataView) => {
    nodes.push(
      createFillNode(graph, {id: `${id}-clear-${name}`, operation, view, type: 'u32', value: '0u'})
    );
  };
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const atomic = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'atomic');
  const reduce = (
    name: string,
    input: WordView,
    destination: WordView,
    operator: 'sum' | 'min' | 'max'
  ) => {
    nodes.push(
      ...new GPUReduction({
        id: `${scratchId}-${name}`,
        input,
        output: destination,
        operation: operator
      }).getCommandNodes(graph)
    );
  };

  // Frame words: clamped live node/edge counts, inherited loss, needs a component solve.
  const frame = words('frame', 4);
  const cardinalityInputs = noding
    ? [
        read('liveNodes', noding.nodeCount),
        read('liveEdges', noding.edgeCount),
        ...(noding.requiredNodeCount ? [read('requiredNodes', noding.requiredNodeCount)] : []),
        ...(noding.requiredEdgeCount ? [read('requiredEdges', noding.requiredEdgeCount)] : []),
        ...(noding.nodesComplete ? [read('nodesComplete', noding.nodesComplete)] : []),
        ...(noding.piecesComplete ? [read('piecesComplete', noding.piecesComplete)] : [])
      ]
    : [];
  addKernel('initialize-frame', {
    bindings: [...cardinalityInputs, write('frame', frame)],
    invocationCount: 1,
    body: `
  let sourceNodes = ${noding ? 'liveNodes[liveNodesOffset]' : `${nodeCount}u`};
  let sourceEdges = ${noding ? 'liveEdges[liveEdgesOffset]' : `${edgeCount}u`};
  frame[frameOffset] = min(sourceNodes, ${nodeCount}u);
  frame[frameOffset + 1u] = min(sourceEdges, ${edgeCount}u);
  frame[frameOffset + 2u] = u32(sourceNodes > ${nodeCount}u || sourceEdges > ${edgeCount}u
    ${noding?.requiredNodeCount ? '|| requiredNodes[requiredNodesOffset] != sourceNodes' : ''}
    ${noding?.requiredEdgeCount ? '|| requiredEdges[requiredEdgesOffset] != sourceEdges' : ''}
    ${noding?.nodesComplete ? '|| nodesComplete[nodesCompleteOffset] != 1u' : ''}
    ${noding?.piecesComplete ? '|| piecesComplete[piecesCompleteOffset] != 1u' : ''});
  frame[frameOffset + 3u] = 0u;`
  });
  if (noding) {
    const losses = (
      [
        ['pieceOverflow', noding.edgeOverflow],
        ['candidateOverflow', noding.candidateOverflow],
        ['buildOverflow', noding.overflow],
        ['uncertainPairs', noding.uncertainCount]
      ] as const
    ).flatMap(([name, view]) => (view ? [{name, view}] : []));
    const vertices =
      noding.vertexCount && noding.requiredVertexCount
        ? [
            read('vertexCount', noding.vertexCount),
            read('requiredVertexCount', noding.requiredVertexCount)
          ]
        : [];
    const certificate = noding.complete ? [read('buildComplete', noding.complete)] : [];
    const lossExpressions = [
      noding.complete
        ? 'buildComplete[buildCompleteOffset] != 1u'
        : String(!noding.overflow || !noding.uncertainCount),
      ...losses.map(({name}) => `${name}[${name}Offset] != 0u`),
      ...(vertices.length
        ? ['vertexCount[vertexCountOffset] != requiredVertexCount[requiredVertexCountOffset]']
        : [])
    ];
    addKernel('inherit-noding-loss', {
      bindings: [
        write('frame', frame),
        ...losses.map(({name, view}) => read(name, view)),
        ...vertices,
        ...certificate
      ],
      invocationCount: 1,
      body: `frame[frameOffset + 2u] |= u32(${lossExpressions.join(' || ')});`
    });
  }

  const rowCount = nodeCount + edgeCount;
  // Candidate rows have [issue bits, related row]. The prefix scan preserves candidate order.
  const candidates = createTransientView(
    graph,
    `${scratchId}-candidates`,
    'uint32x2',
    Math.max(1, rowCount)
  );
  const degreeData = createTransientView(
    graph,
    `${scratchId}-degrees`,
    'uint32x4',
    Math.max(1, nodeCount)
  );
  const converge = words('converged', 1);
  const iterations = words('iteration-count', 1);
  const parents = words('parents', Math.max(1, nodeCount));
  const mainRoot = words('main-root', 1);
  const invalidCount = words('invalid-count', 1);
  const unresolvedCount = words('unresolved-count', 1);
  const overflow = words('output-overflow', 1);
  const needsSolver = edgeCount > 0 && plan.maximumIterations > 0;
  let offsets: WordView | undefined;
  let neighbors: WordView | undefined;
  clear('degree-data', degreeData);

  if (edgeCount > 0) {
    const records = createTransientView(graph, `${scratchId}-edge-records`, 'uint32x4', edgeCount);
    const invalidFlags = words('invalid-flags', edgeCount);
    addKernel('prepare-edges', {
      bindings: [
        read('frame', frame),
        read('fromNodes', edges.fromNodes),
        read('toNodes', edges.toNodes),
        // Read raw bits so the sign of a nonzero subnormal cannot flush during classification.
        {name: 'edgeLengths', view: edges.lengths, type: 'u32', access: 'read'},
        ...(edgeDirections ? [read('edgeDirections', edgeDirections)] : []),
        ...(edgeGroups ? [read('edgeGroups', edgeGroups)] : []),
        write('records', records),
        write('invalidFlags', invalidFlags)
      ],
      invocationCount: edgeCount,
      declarations: AUDIT_EDGE_RECORDS_WGSL,
      body: getPrepareAuditEdgesWGSL(Boolean(edgeDirections), Boolean(edgeGroups))
    });
    reduce('reduce-invalid-count', invalidFlags, invalidCount, 'sum');

    const sortKeys = words('keys', edgeCount);
    const sortedKeys = words('sorted-keys', edgeCount);
    let sortRows = words('rows', edgeCount);
    let sortedRows = words('sorted-rows', edgeCount);
    // Stable least-significant sorts finish in (low node, high node, direction, key, source row) order.
    const keyPasses = [
      ...(edgeGroups ? [{name: 'equivalence', word: 'edge.w', bits: 32}] : []),
      {name: 'direction', word: 'edge.z & DIRECTION_MASK', bits: 2},
      {name: 'high-node', word: 'edge.y', bits: 32},
      {name: 'low-node', word: 'edge.x', bits: 32}
    ];
    for (const [pass, key] of keyPasses.entries()) {
      const firstPass = pass === 0;
      addKernel(`keys-${key.name}`, {
        bindings: [
          read('records', records),
          write('sortKeys', sortKeys),
          firstPass ? write('sortRows', sortRows) : read('sortRows', sortRows)
        ],
        invocationCount: edgeCount,
        declarations: AUDIT_EDGE_RECORDS_WGSL,
        body: `
  ${firstPass ? 'sortRows[sortRowsOffset + index] = index;' : ''}
  let edge = readEdgeRecord(${firstPass ? 'index' : 'sortRows[sortRowsOffset + index]'});
  sortKeys[sortKeysOffset + index] = ${key.word};`
      });
      nodes.push(
        ...new GPUSort({
          id: `${scratchId}-sort-${key.name}`,
          keys: sortKeys,
          values: sortRows,
          outputKeys: sortedKeys,
          outputValues: sortedRows,
          direction: 'ascending',
          algorithm: 'radix',
          keyBits: key.bits
        }).getCommandNodes(graph)
      );
      if (pass + 1 < keyPasses.length) [sortRows, sortedRows] = [sortedRows, sortRows];
    }

    const pairKeys = createTransientView(graph, `${scratchId}-pair-keys`, 'uint32x2', edgeCount);
    const equivalenceKeys = createTransientView(
      graph,
      `${scratchId}-equivalence-keys`,
      'uint32x2',
      edgeCount
    );
    addKernel('index-edge-pairs', {
      bindings: [
        read('records', records),
        read('sortedRows', sortedRows),
        write('pairKeys', pairKeys),
        write('equivalenceKeys', equivalenceKeys)
      ],
      invocationCount: edgeCount,
      declarations: AUDIT_EDGE_RECORDS_WGSL,
      body: AUDIT_SORTED_KEYS_WGSL
    });
    neighbors = words('neighbors', edgeCount);
    const unresolvedFlags = words('unresolved-flags', edgeCount);
    const edgeConstants = `const NODE_COUNT: u32 = ${nodeCount}u;\nconst EDGE_COUNT: u32 = ${edgeCount}u;`;
    addKernel('classify-edges', {
      bindings: [
        read('records', records),
        read('sortedRows', sortedRows),
        read('pairKeys', pairKeys),
        read('equivalenceKeys', equivalenceKeys),
        write('candidates', candidates),
        write('neighbors', neighbors),
        write('unresolvedFlags', unresolvedFlags)
      ],
      invocationCount: edgeCount,
      declarations: `${edgeConstants}\n${AUDIT_EDGE_CLASSIFICATION_DECLARATIONS}`,
      body: AUDIT_EDGE_CLASSIFICATION_WGSL
    });
    reduce('reduce-unresolved-count', unresolvedFlags, unresolvedCount, 'sum');
    addKernel('register-degrees', {
      bindings: [
        read('records', records),
        read('candidates', candidates),
        atomic('degreeData', degreeData),
        ...(!needsSolver ? [atomic('frame', frame)] : [])
      ],
      invocationCount: edgeCount,
      declarations: `${edgeConstants}\n${AUDIT_EDGE_RECORDS_WGSL}\n${AUDIT_DEGREE_BITS_WGSL}`,
      body: getRegisterAuditDegreesWGSL(!needsSolver)
    });
    if (needsSolver) {
      offsets = words('offsets', nodeCount + 1);
      nodes.push(
        createSortedSegmentOffsetsNode(graph, {
          id: `${id}-adjacency-offsets`,
          operation,
          segmentCount: nodeCount,
          sortedKeys,
          segmentOffsets: offsets
        })
      );
    }
  } else {
    clear('invalid-count', invalidCount);
    clear('unresolved-count', unresolvedCount);
  }

  if (offsets && neighbors) {
    const vertexMask = words('live-node-mask', nodeCount);
    addKernel('mask-live-nodes', {
      bindings: [read('frame', frame), write('vertexMask', vertexMask)],
      invocationCount: nodeCount,
      body: 'vertexMask[vertexMaskOffset + index] = u32(index < frame[frameOffset]);'
    });
    nodes.push(
      ...getWeakComponentForestNodes(graph, {
        id: scratchId,
        operation,
        offsets,
        neighbors,
        vertexMask,
        parents,
        converged: converge,
        iterationCount: iterations,
        maximumIterations: plan.maximumIterations,
        solverWorkgroupCount
      })
    );
  } else {
    // With a zero budget the labels are provisional identities unless all open edges are loops.
    addKernel('initialize-component-identities', {
      bindings: [
        read('frame', frame),
        write('parents', parents),
        write('convergence', converge),
        write('iterations', iterations)
      ],
      invocationCount: Math.max(1, nodeCount),
      declarations: AUDIT_NONE_WGSL,
      body: `
  parents[parentsOffset + index] = select(NONE, index, index < frame[frameOffset]);
  if (index == 0u) {
    convergence[convergenceOffset] = u32(frame[frameOffset + 3u] == 0u);
    iterations[iterationsOffset] = 0u;
  }`
    });
  }

  if (nodeCount > 0) {
    const componentSizes = words('component-sizes', nodeCount);
    const maximumSize = words('maximum-size', 1);
    const mainCandidates = words('main-root-candidates', nodeCount);
    clear('component-sizes', componentSizes);
    addKernel('count-component-nodes', {
      bindings: [
        read('parents', parents),
        read('convergence', converge),
        atomic('componentSizes', componentSizes)
      ],
      invocationCount: nodeCount,
      declarations: `const NODE_COUNT: u32 = ${nodeCount}u;`,
      body: `
  let root = parents[parentsOffset + index];
  if (convergence[convergenceOffset] != 0u && root < NODE_COUNT) {
    atomicAdd(&componentSizes[componentSizesOffset + root], 1u);
  }`
    });
    reduce('maximum-component-size', componentSizes, maximumSize, 'max');
    addKernel('select-main-root-candidates', {
      bindings: [
        read('componentSizes', componentSizes),
        read('maximumSize', maximumSize),
        write('mainCandidates', mainCandidates)
      ],
      invocationCount: nodeCount,
      declarations: AUDIT_NONE_WGSL,
      body: `
  let size = componentSizes[componentSizesOffset + index];
  mainCandidates[mainCandidatesOffset + index] =
    select(NONE, index, size != 0u && size == maximumSize[maximumSizeOffset]);`
    });
    reduce('main-root', mainCandidates, mainRoot, 'min');

    addKernel('classify-nodes', {
      bindings: [
        read('frame', frame),
        read('degreeData', degreeData),
        read('parents', parents),
        read('convergence', converge),
        read('mainRoot', mainRoot),
        ...(plan.preservedNodes ? [read('preservedNodes', plan.preservedNodes)] : []),
        write('candidates', candidates)
      ],
      invocationCount: nodeCount,
      declarations: `${AUDIT_NONE_WGSL}\n${AUDIT_DEGREE_BITS_WGSL}`,
      body: getClassifyAuditNodesWGSL(Boolean(plan.preservedNodes))
    });
  }

  const issueStarts = words('issue-starts', Math.max(1, rowCount));
  if (rowCount > 0) {
    const issueCounts = words('issue-counts', rowCount);
    addKernel('count-issue-rows', {
      bindings: [read('candidates', candidates), write('issueCounts', issueCounts)],
      invocationCount: rowCount,
      body: 'issueCounts[issueCountsOffset + index] = u32(candidates[candidatesOffset + index * 2u] != 0u);'
    });
    nodes.push(
      ...new GPUScan({
        id: `${scratchId}-issue-prefix`,
        input: issueCounts,
        output: issueStarts
      }).getCommandNodes(graph)
    );
    if (output.ids.length > 0) {
      addKernel('scatter-issue-rows', {
        bindings: [
          read('issueStarts', issueStarts),
          read('candidates', candidates),
          read('degreeData', degreeData),
          write('ids', output.ids),
          write('issueFlags', output.issueFlags),
          write('relatedRows', output.relatedRows),
          write('degrees', output.degrees)
        ],
        invocationCount: rowCount,
        declarations: `const NODE_COUNT: u32 = ${nodeCount}u;\nconst CAPACITY: u32 = ${output.ids.length}u;`,
        body: `
  let sourceStart = candidatesOffset + index * 2u;
  let issues = candidates[sourceStart];
  let outputRow = issueStarts[issueStartsOffset + index];
  if (issues == 0u || outputRow >= CAPACITY) { return; }
  let isNode = index < NODE_COUNT;
  var sourceRow = index;
  var counts = vec3<u32>(0u);
  if (isNode) {
    let degreeStart = degreeDataOffset + index * 4u;
    counts = vec3<u32>(degreeData[degreeStart], degreeData[degreeStart + 1u], degreeData[degreeStart + 2u]);
  } else {
    sourceRow -= NODE_COUNT;
  }
  ids[idsOffset + outputRow] = sourceRow;
  issueFlags[issueFlagsOffset + outputRow] = issues;
  relatedRows[relatedRowsOffset + outputRow] = candidates[sourceStart + 1u];
  let outputStart = degreesOffset + outputRow * 3u;
  degrees[outputStart] = counts.x;
  degrees[outputStart + 1u] = counts.y;
  degrees[outputStart + 2u] = counts.z;`
      });
    }
  }

  const last = Math.max(0, rowCount - 1);
  addKernel('publish-counts', {
    bindings: [
      ...(rowCount ? [read('issueStarts', issueStarts), read('candidates', candidates)] : []),
      write('count', status.count),
      write('requiredCount', status.requiredCount),
      write('overflow', status.overflow),
      write('overflowScratch', overflow),
      ...(status.unresolvedCount
        ? [
            read('unresolvedCount', unresolvedCount),
            write('unresolvedOutput', status.unresolvedCount)
          ]
        : [])
    ],
    invocationCount: 1,
    body: `
  let required = ${
    rowCount
      ? `issueStarts[issueStartsOffset + ${last}u] +
    u32(candidates[candidatesOffset + ${last * 2}u] != 0u)`
      : '0u'
  };
  count[countOffset] = min(required, ${output.ids.length}u);
  requiredCount[requiredCountOffset] = required;
  let overflowValue = u32(required > ${output.ids.length}u);
  overflow[overflowOffset] = overflowValue;
  overflowScratch[overflowScratchOffset] = overflowValue;
  ${status.unresolvedCount ? 'unresolvedOutput[unresolvedOutputOffset] = unresolvedCount[unresolvedCountOffset];' : ''}`
  });
  addKernel('publish-iterations', {
    bindings: [
      read('convergence', converge),
      read('iterations', iterations),
      write('converged', status.converged),
      write('iterationCount', status.iterationCount),
      write('iterationLimitReached', status.iterationLimitReached)
    ],
    invocationCount: 1,
    body: `
  let fixedPoint = convergence[convergenceOffset];
  converged[convergedOffset] = fixedPoint;
  iterationCount[iterationCountOffset] = iterations[iterationsOffset];
  iterationLimitReached[iterationLimitReachedOffset] = u32(fixedPoint == 0u);`
  });
  addKernel('publish-completeness', {
    // Keep inputs in scratch so disjoint output status slices can share a physical buffer.
    bindings: [
      read('frame', frame),
      read('convergence', converge),
      read('invalidCount', invalidCount),
      read('overflow', overflow),
      read('unresolvedCount', unresolvedCount),
      write('invalidOutput', status.invalidCount),
      write('inputIncomplete', status.inputIncomplete),
      write('complete', status.complete)
    ],
    invocationCount: 1,
    body: `
  let inputLoss = frame[frameOffset + 2u];
  invalidOutput[invalidOutputOffset] = invalidCount[invalidCountOffset];
  inputIncomplete[inputIncompleteOffset] = inputLoss;
  complete[completeOffset] = u32(inputLoss == 0u && convergence[convergenceOffset] != 0u &&
    invalidCount[invalidCountOffset] == 0u && overflow[overflowOffset] == 0u &&
    unresolvedCount[unresolvedCountOffset] == 0u);`
  });
  return nodes;
}
