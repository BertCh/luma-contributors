// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUIndexedMeshPort} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {addMeshComponentLabeling} from '../mesh-differential/mesh-component-labeling';
import type {GPUMeshMeasuresOutput} from './gpu-mesh-measures';
import {
  MESH_MEASURES_EDGE_DECLARATIONS_WGSL,
  MESH_MEASURES_EDGE_WGSL,
  MESH_MEASURES_FACE_DECLARATIONS_WGSL,
  MESH_MEASURES_FACE_WGSL,
  MESH_MEASURES_PUBLICATION_WGSL,
  MESH_MEASURES_PUBLISH_GEOMETRY_WGSL,
  MESH_MEASURES_STATE_WGSL,
  MESH_MEASURES_VOLUME_CANDIDATE_WGSL,
  MESH_MEASURES_VOLUME_DECLARATIONS_WGSL,
  MESH_MEASURES_VOLUME_DIAGNOSTICS_WGSL,
  MESH_MEASURES_VOLUME_WGSL
} from './mesh-measures-kernels';
import {
  MESH_MEASURES_EDGE_PLANES,
  MESH_MEASURES_FACE_WORD_COUNT,
  MESH_MEASURES_GEOMETRY_PLANES,
  MESH_MEASURES_OPTIONAL_STATUS_FIELDS
} from './mesh-measures-parameters';

const OPERATION = 'GPUMeshMeasures';

/** @internal Declares GPU measurement and edge-incidence commands. */
export function buildMeshMeasuresNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  mesh: GPUIndexedMeshPort,
  output: GPUMeshMeasuresOutput
): readonly GPUCommandNode<Parameters>[] {
  const prefix = `${id}-internal`;
  const {positions, triangles, status} = mesh;
  const vertexCapacity = positions.length;
  const faceCapacity = triangles.length;
  const edgeCount = 3 * faceCapacity;
  const dimensions = /* wgsl */ `
const VERTEX_CAPACITY: u32 = ${vertexCapacity}u;
const FACE_CAPACITY: u32 = ${faceCapacity}u;
const EDGE_COUNT: u32 = ${edgeCount}u;
`;
  const createWords = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${prefix}-${name}`, format, length);
  const slice = <Format extends 'uint32' | 'float32'>(
    view: GraphDataView<Format>,
    start: number,
    length: number
  ) =>
    graph.createDataView(view.buffer, {
      format: view.format,
      byteOffset: view.byteOffset + start * 4,
      length
    });
  const meshState = createWords('mesh-state', 'uint32', 3);
  const geometrySummary = createWords('geometry-summary', 'float32', 8);
  const edgeSummary = createWords('edge-summary', 'uint32', 4);
  const volumeDiagnostics = createWords('volume-diagnostics', 'uint32', 3);
  const bindings = getWGSLKernelBinding;
  const smoothingLimit = status.iterationLimitReached;
  const statusInput = [
    bindings('liveVertexCount', status.vertexCount),
    bindings('liveFaceCount', status.count),
    bindings('requiredVertexCount', status.requiredVertexCount),
    bindings('requiredFaceCount', status.requiredCount),
    bindings('sourceOverflow', status.overflow),
    bindings('sourceComplete', status.complete),
    ...(smoothingLimit ? [bindings('smoothingLimit', smoothingLimit)] : [])
  ];
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${prefix}-capture-mesh-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [...statusInput, bindings('meshState', meshState, 'read_write')],
      declarations: dimensions + MESH_MEASURES_STATE_WGSL,
      body: /* wgsl */ `
  let vertices = liveVertexCount[liveVertexCountOffset];
  let faces = liveFaceCount[liveFaceCountOffset];
  let inputIncomplete = vertices > VERTEX_CAPACITY || faces > FACE_CAPACITY ||
    (faces > 0u && vertices == 0u) || vertices != requiredVertexCount[requiredVertexCountOffset] ||
    faces != requiredFaceCount[requiredFaceCountOffset] || sourceOverflow[sourceOverflowOffset] != 0u ||
    sourceComplete[sourceCompleteOffset] != 1u${smoothingLimit ? ' || smoothingLimit[smoothingLimitOffset] != 0u' : ''};
  meshState[meshStateOffset + LIVE_VERTEX_COUNT] = min(vertices, VERTEX_CAPACITY);
  meshState[meshStateOffset + LIVE_FACE_COUNT] = min(faces, FACE_CAPACITY);
  meshState[meshStateOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);`
    })
  ];

  if (vertexCapacity === 0 || faceCapacity === 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${prefix}-empty-geometry`,
        operation: OPERATION,
        view: geometrySummary,
        type: 'f32',
        value: '0.0'
      }),
      createFillNode(graph, {
        id: `${prefix}-empty-volume`,
        operation: OPERATION,
        view: volumeDiagnostics,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${prefix}-empty-edges`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          bindings('meshState', meshState),
          bindings('edgeSummary', edgeSummary, 'read_write')
        ],
        declarations: MESH_MEASURES_STATE_WGSL,
        body: /* wgsl */ `
  edgeSummary[edgeSummaryOffset] = meshState[meshStateOffset + LIVE_FACE_COUNT];
  edgeSummary[edgeSummaryOffset + 1u] = 0u;
  edgeSummary[edgeSummaryOffset + 2u] = 0u;
  edgeSummary[edgeSummaryOffset + 3u] = 0u;`
      })
    );
  } else {
    const faceMetrics = createWords(
      'face-metrics',
      'float32',
      faceCapacity * MESH_MEASURES_FACE_WORD_COUNT
    );
    const invalidFlags = createWords('invalid-flags', 'uint32', faceCapacity);
    const lowerKeys = createWords('lower-keys', 'uint32', edgeCount);
    const upperKeys = createWords('upper-keys', 'uint32', edgeCount);
    const edgeReferences = createWords('edge-references', 'uint32', edgeCount);
    const upperSortedKeys = createWords('upper-sorted-keys', 'uint32', edgeCount);
    const upperSortedReferences = createWords('upper-sorted-references', 'uint32', edgeCount);
    const permutedLowerKeys = createWords('permuted-lower-keys', 'uint32', edgeCount);
    const sortedLowerKeys = createWords('sorted-lower-keys', 'uint32', edgeCount);
    const sortedReferences = createWords('sorted-references', 'uint32', edgeCount);
    const edgeFlags = createWords(
      'edge-flags',
      'uint32',
      edgeCount * MESH_MEASURES_EDGE_PLANES.length
    );
    const volumeTerms = createWords('volume-terms', 'float32', faceCapacity);
    const unresolvedFlags = createWords('unresolved-volume-terms', 'uint32', faceCapacity);
    const volumeCandidate = createWords('volume-candidate', 'uint32', 1);
    const rowOffsets = createWords('component-row-offsets', 'uint32', vertexCapacity + 1);
    const columnIndices = createWords('component-neighbors', 'uint32', edgeCount);
    const keyBits = getSortKeyBits(vertexCapacity);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-faces-and-edges`,
        operation: OPERATION,
        invocationCount: faceCapacity,
        bindings: [
          bindings('positions', positions),
          bindings('triangles', triangles),
          bindings('meshState', meshState),
          bindings('faceMetrics', faceMetrics, 'read_write'),
          bindings('invalidFlags', invalidFlags, 'read_write'),
          bindings('lowerKeys', lowerKeys, 'read_write'),
          bindings('upperKeys', upperKeys, 'read_write'),
          bindings('edgeReferences', edgeReferences, 'read_write')
        ],
        declarations: dimensions + MESH_MEASURES_FACE_DECLARATIONS_WGSL,
        body: MESH_MEASURES_FACE_WGSL
      }),
      ...new GPUSort({
        id: `${prefix}-sort-upper-endpoint`,
        keys: upperKeys,
        values: edgeReferences,
        outputKeys: upperSortedKeys,
        outputValues: upperSortedReferences,
        keyBits
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${prefix}-permute-lower-endpoint`,
        operation: OPERATION,
        invocationCount: edgeCount,
        bindings: [
          bindings('upperSortedReferences', upperSortedReferences),
          bindings('lowerKeys', lowerKeys),
          bindings('permutedLowerKeys', permutedLowerKeys, 'read_write')
        ],
        body: /* wgsl */ `
  let edge = upperSortedReferences[upperSortedReferencesOffset + index] >> 1u;
  permutedLowerKeys[permutedLowerKeysOffset + index] = lowerKeys[lowerKeysOffset + edge];`
      }),
      ...new GPUSort({
        id: `${prefix}-sort-lower-endpoint`,
        keys: permutedLowerKeys,
        values: upperSortedReferences,
        outputKeys: sortedLowerKeys,
        outputValues: sortedReferences,
        keyBits
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${prefix}-classify-edge-runs`,
        operation: OPERATION,
        invocationCount: edgeCount,
        bindings: [
          bindings('sortedLowerKeys', sortedLowerKeys),
          bindings('sortedReferences', sortedReferences),
          bindings('upperKeys', upperKeys),
          bindings('edgeFlags', edgeFlags, 'read_write')
        ],
        declarations: dimensions + MESH_MEASURES_EDGE_DECLARATIONS_WGSL,
        body: MESH_MEASURES_EDGE_WGSL
      }),
      ...new GPUReduction({
        id: `${prefix}-count-excluded-faces`,
        input: invalidFlags,
        output: slice(edgeSummary, 0, 1),
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    for (const [plane, name] of MESH_MEASURES_EDGE_PLANES.entries()) {
      nodes.push(
        ...new GPUReduction({
          id: `${prefix}-count-${name}`,
          input: slice(edgeFlags, plane * edgeCount, edgeCount),
          output: slice(edgeSummary, plane + 1, 1),
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
    for (const [plane, name] of MESH_MEASURES_GEOMETRY_PLANES.entries()) {
      nodes.push(
        ...new GPUReduction({
          id: `${prefix}-reduce-${name}`,
          input: slice(faceMetrics, plane * faceCapacity, faceCapacity),
          output: slice(geometrySummary, plane, 1),
          operation: plane === 0 ? 'sum' : plane <= 3 ? 'min' : 'max'
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-volume-eligibility`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          bindings('meshState', meshState),
          bindings('edgeSummary', edgeSummary),
          bindings('geometrySummary', geometrySummary),
          bindings('volumeCandidate', volumeCandidate, 'read_write')
        ],
        declarations: MESH_MEASURES_VOLUME_CANDIDATE_WGSL,
        body: 'volumeCandidate[volumeCandidateOffset] = u32(isVolumeCandidate());'
      }),
      createWGSLKernelNode(graph, {
        id: `${prefix}-volume-component-adjacency`,
        operation: OPERATION,
        invocationCount: Math.max(vertexCapacity + 1, edgeCount),
        bindings: [
          bindings('sortedLowerKeys', sortedLowerKeys),
          bindings('sortedReferences', sortedReferences),
          bindings('upperKeys', upperKeys),
          bindings('rowOffsets', rowOffsets, 'read_write'),
          bindings('columnIndices', columnIndices, 'read_write'),
          bindings('volumeCandidate', volumeCandidate)
        ],
        declarations: dimensions + getBinarySearchWGSL('sortedLowerKeys'),
        body: /* wgsl */ `
  let useEdges = volumeCandidate[volumeCandidateOffset] != 0u;
  if (index <= VERTEX_CAPACITY) {
    // The final row offset lands before all sentinel edge rows. Skipped inputs have empty CSR.
    var rowStart = 0u;
    if (useEdges) { rowStart = lowerBoundSortedLowerKeys(0u, EDGE_COUNT, index); }
    rowOffsets[rowOffsetsOffset + index] = rowStart;
  }
  if (useEdges && index < EDGE_COUNT) {
    let edge = sortedReferences[sortedReferencesOffset + index] >> 1u;
    columnIndices[columnIndicesOffset + index] = upperKeys[upperKeysOffset + edge];
  }`
      })
    );
    const {labels, fixedPoint} = addMeshComponentLabeling(graph, nodes, {
      id: `${prefix}-volume`,
      operation: OPERATION,
      laplacian: {rowOffsets, columnIndices},
      fixedPoint: {resourceSuffix: 'component-fixed-point', bindingName: 'componentFixedPoint'},
      eligibility: {
        binding: bindings('volumeCandidate', volumeCandidate),
        disableWhen: 'volumeCandidate[volumeCandidateOffset] == 0u'
      },
      accountWorkload: true
    });
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-volume-component-result`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          bindings('volumeCandidate', volumeCandidate),
          bindings('componentFixedPoint', fixedPoint),
          bindings('volumeDiagnostics', volumeDiagnostics, 'read_write')
        ],
        declarations: MESH_MEASURES_VOLUME_DIAGNOSTICS_WGSL,
        body: /* wgsl */ `
  let attempted = volumeCandidate[volumeCandidateOffset] != 0u;
  let converged = attempted && componentFixedPoint[componentFixedPointOffset] != 0u;
  volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENTS_CONVERGED] = u32(converged);
  volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENT_LIMIT_REACHED] = u32(attempted && !converged);`
      }),
      createWGSLKernelNode(graph, {
        id: `${prefix}-signed-volume-terms`,
        operation: OPERATION,
        invocationCount: faceCapacity,
        bindings: [
          bindings('positions', positions),
          bindings('triangles', triangles),
          bindings('faceMetrics', faceMetrics),
          bindings('componentLabels', labels),
          bindings('volumeDiagnostics', volumeDiagnostics),
          bindings('volumeTerms', volumeTerms, 'read_write'),
          bindings('unresolvedFlags', unresolvedFlags, 'read_write')
        ],
        declarations: dimensions + MESH_MEASURES_VOLUME_DECLARATIONS_WGSL,
        body: MESH_MEASURES_VOLUME_WGSL
      }),
      ...new GPUReduction({
        id: `${prefix}-reduce-signed-volume`,
        input: volumeTerms,
        output: slice(geometrySummary, 7, 1),
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${prefix}-count-unresolved-volume-terms`,
        input: unresolvedFlags,
        output: slice(volumeDiagnostics, 2, 1),
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }

  const publicationInputs = [
    bindings('meshState', meshState),
    bindings('geometrySummary', geometrySummary),
    bindings('edgeSummary', edgeSummary),
    bindings('volumeDiagnostics', volumeDiagnostics)
  ];
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-geometry`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...publicationInputs,
        bindings('area', output.area, 'read_write'),
        bindings('minimum', output.minimum, 'read_write'),
        bindings('maximum', output.maximum, 'read_write'),
        bindings('signedVolume', output.signedVolume, 'read_write')
      ],
      declarations: MESH_MEASURES_PUBLICATION_WGSL + GET_NAN_WGSL,
      body: MESH_MEASURES_PUBLISH_GEOMETRY_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-edge-counts`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bindings('edgeSummary', edgeSummary),
        bindings('boundaryEdgeCount', output.boundaryEdgeCount, 'read_write'),
        bindings('nonManifoldEdgeCount', output.nonManifoldEdgeCount, 'read_write'),
        bindings('inconsistentWindingEdgeCount', output.inconsistentWindingEdgeCount, 'read_write')
      ],
      body: /* wgsl */ `
  boundaryEdgeCount[boundaryEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 1u];
  nonManifoldEdgeCount[nonManifoldEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 2u];
  inconsistentWindingEdgeCount[inconsistentWindingEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 3u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...publicationInputs,
        bindings('validity', output.validity, 'read_write'),
        bindings('complete', output.status.complete, 'read_write'),
        bindings('inputIncomplete', output.status.inputIncomplete, 'read_write'),
        bindings('invalidCount', output.status.invalidCount, 'read_write')
      ],
      declarations: MESH_MEASURES_PUBLICATION_WGSL,
      body: /* wgsl */ `
  validity[validityOffset] = u32(isSignedVolumeValid());
  complete[completeOffset] = u32(isComplete());
  inputIncomplete[inputIncompleteOffset] = meshState[meshStateOffset + INPUT_INCOMPLETE];
  invalidCount[invalidCountOffset] = edgeSummary[edgeSummaryOffset];`
    })
  );
  const diagnostics = MESH_MEASURES_OPTIONAL_STATUS_FIELDS.flatMap((name, word) => {
    const view = output.status[name];
    return view ? [{name, view, word}] : [];
  });
  if (diagnostics.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-volume-diagnostics`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          bindings('volumeDiagnostics', volumeDiagnostics),
          ...diagnostics.map(({name, view}) => bindings(name, view, 'read_write'))
        ],
        body: diagnostics
          .map(
            ({name, word}) =>
              `${name}[${name}Offset] = volumeDiagnostics[volumeDiagnosticsOffset + ${word}u];`
          )
          .join('\n')
      })
    );
  }
  return nodes;
}
