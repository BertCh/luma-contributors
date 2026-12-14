// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {validateGraphChunkGroupKernelSupport} from '../../analysis-core/kernels/graph-chunk-groups';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUOffsetCurveRowsPerVertex,
  GPU_OFFSET_CURVE_PARAMETER_LENGTH
} from '../outline-geometry/index';
import {planGPUPolygonOverlay, type GPUPolygonOverlayOutput} from '../polygon-overlay/index';
import type {GPUSpatialPredicateJoin} from '../spatial-join/gpu-spatial-predicate-join';
import {GPUClosingBufferSurface} from './gpu-closing-buffer-surface';
import type {GPUMapBufferClosingProps} from './gpu-map-buffer-closing';
import {
  MAP_BUFFER_CLOSING_GEOMETRY_STATUS_WGSL,
  MAP_BUFFER_CLOSING_HANDOFF_WGSL,
  MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_DECLARATIONS,
  MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_WGSL,
  MAP_BUFFER_CLOSING_MEMBERSHIP_STATUS_WGSL,
  MAP_BUFFER_CLOSING_PARAMETER_DECLARATIONS,
  MAP_BUFFER_CLOSING_PARAMETER_WGSL
} from './map-buffer-closing-kernels';

type ClosingFields = Required<Omit<GPUMapBufferClosingProps, 'spatialContext' | 'id'>>;

export function preflightMapBufferClosing<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  spatialContext: GPUSpatialContext,
  {geometry, quadSegments, vertexTolerance, capacity, output}: ClosingFields
): void {
  validateGraphChunkGroupKernelSupport(graph, id, 8);
  const rowsPerVertex = getGPUOffsetCurveRowsPerVertex('round', quadSegments, 'buffer');
  const {expansion, contraction} = capacity;
  for (const stage of [
    {
      name: 'expansion',
      capacity: expansion,
      inputVertices: geometry.positions.length,
      inputRings: geometry.ringOffsets.length - 1,
      vertexCapacity: expansion.vertices,
      ringCapacity: expansion.rings
    },
    {
      name: 'contraction',
      capacity: contraction,
      inputVertices: expansion.vertices,
      inputRings: expansion.rings,
      vertexCapacity: output.geometry.positions.length,
      ringCapacity: output.geometry.ringOffsets.length - 1
    }
  ]) {
    // GPUBufferSurface emits the source ring and both offsets, then invokes this overlay.
    // The planned combined positions/offsets also bound the buffer's smaller preparatory views.
    planGPUPolygonOverlay(graph.device, {
      id: `${id}-${stage.name}`,
      operation: 'dissolve',
      fillRule: 'negative',
      spatialContext,
      vertexTolerance,
      left: {
        vertexCount: (1 + 2 * rowsPerVertex) * stage.inputVertices,
        ringCount: 3 * stage.inputRings
      },
      capacity: stage.capacity,
      output: {
        vertexCapacity: stage.vertexCapacity,
        ringCapacity: stage.ringCapacity,
        boundaryCapacity: stage.capacity.nodedSegments
      }
    });
  }
}

export function getMapBufferClosingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  spatialContext: GPUSpatialContext,
  {geometry, parameters, quadSegments, vertexTolerance, capacity, output}: ClosingFields,
  membershipJoin: GPUSpatialPredicateJoin
): readonly GPUCommandNode<Parameters>[] {
  const transient = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const scalar = (name: string) => transient(name, 'uint32', 1);
  const createBoundary = (
    stage: 'expansion' | 'contraction'
  ): GPUPolygonOverlayOutput['boundary'] => {
    // Overlay emits at most one selected boundary per noded segment.
    const rows = capacity[stage].nodedSegments;
    return {
      endpoints: transient(`${stage}-boundary`, 'float32x4', rows),
      operandIds: transient(`${stage}-boundary-operands`, 'uint32', rows),
      sourceFeatureIds: transient(`${stage}-boundary-sources`, 'uint32', rows),
      status: {
        count: scalar(`${stage}-boundary-count`),
        requiredCount: scalar(`${stage}-boundary-required-count`),
        overflow: scalar(`${stage}-boundary-overflow`),
        candidateOverflow: scalar(`${stage}-boundary-candidate-overflow`)
      }
    };
  };
  const expansionParameters = transient(
    'expansion-parameters',
    'float32',
    GPU_OFFSET_CURVE_PARAMETER_LENGTH
  );
  const contractionParameters = transient(
    'contraction-parameters',
    'float32',
    GPU_OFFSET_CURVE_PARAMETER_LENGTH
  );
  const expansionOffsetCount = capacity.expansion.rings + 1;
  const expanded: GPUPolygonOverlayOutput['geometry'] = {
    kind: 'polygons',
    positions: transient('expanded-positions', 'float32x2', capacity.expansion.vertices),
    featureOffsets: transient('expanded-feature-offsets', 'uint32', expansionOffsetCount),
    polygonOffsets: transient('expanded-polygon-offsets', 'uint32', expansionOffsetCount),
    ringOffsets: transient('expanded-ring-offsets', 'uint32', expansionOffsetCount)
  };
  const expansionStatus = {
    count: scalar('expansion-count'),
    overflow: scalar('expansion-overflow'),
    candidateOverflow: scalar('expansion-candidate-overflow')
  };
  const expansionLoss = scalar('expansion-loss');
  const contractionBoundary = createBoundary('contraction');
  const {status, membership} = output;
  const bufferOptions = {
    spatialContext,
    quadSegments,
    vertexTolerance,
    joinStyle: 'round'
  } as const;
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-parameters`,
      operation: 'GPUMapBufferClosing',
      invocationCount: 1,
      bindings: [
        read('parameters', parameters),
        write('expansionParameters', expansionParameters),
        write('contractionParameters', contractionParameters),
        write('unresolvedCount', status.unresolvedCount),
        write('approximation', status.approximation)
      ],
      declarations: MAP_BUFFER_CLOSING_PARAMETER_DECLARATIONS,
      body: MAP_BUFFER_CLOSING_PARAMETER_WGSL
    }),
    ...new GPUClosingBufferSurface({
      ...bufferOptions,
      id: `${id}-expansion`,
      geometry,
      parameters: expansionParameters,
      capacity: capacity.expansion,
      output: {geometry: expanded, boundary: createBoundary('expansion'), status: expansionStatus}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-handoff`,
      operation: 'GPUMapBufferClosing',
      invocationCount: expansionOffsetCount,
      bindings: [
        read('unresolvedCount', status.unresolvedCount),
        read('expansionOverflow', expansionStatus.overflow),
        read('expansionCandidateOverflow', expansionStatus.candidateOverflow),
        write('expansionLoss', expansionLoss),
        write('featureOffsets', expanded.featureOffsets),
        write('polygonOffsets', expanded.polygonOffsets),
        write('ringOffsets', expanded.ringOffsets)
      ],
      declarations: `const CAPACITY: u32 = ${capacity.expansion.rings}u;`,
      body: MAP_BUFFER_CLOSING_HANDOFF_WGSL
    }),
    ...new GPUClosingBufferSurface({
      ...bufferOptions,
      id: `${id}-contraction`,
      geometry: expanded,
      parameters: contractionParameters,
      capacity: capacity.contraction,
      output: {
        geometry: output.geometry,
        boundary: contractionBoundary,
        status: {
          count: status.count,
          ringCount: status.ringCount,
          requiredRingCount: status.requiredRingCount,
          overflow: status.overflow,
          candidateOverflow: status.candidateOverflow
        }
      }
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-geometry-status`,
      operation: 'GPUMapBufferClosing',
      invocationCount: 1,
      bindings: [
        write('overflow', status.overflow),
        read('ringCount', status.ringCount),
        read('requiredRingCount', status.requiredRingCount),
        read('boundaryOverflow', contractionBoundary.status.overflow),
        read('unresolvedCount', status.unresolvedCount),
        read('expansionLoss', expansionLoss),
        write('candidateOverflow', status.candidateOverflow),
        write('complete', status.complete)
      ],
      body: MAP_BUFFER_CLOSING_GEOMETRY_STATUS_WGSL
    }),
    ...membershipJoin.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-membership-coverage`,
      operation: 'GPUMapBufferClosing',
      invocationCount: output.geometry.featureOffsets.length - 1,
      bindings: [
        read('featureCount', status.count),
        read('pairCount', membership.status.count),
        read('leftRows', membership.leftRows),
        read('overflow', membership.status.overflow),
        read('candidateOverflow', membership.status.candidateOverflow),
        getWGSLKernelBinding('unresolvedCount', membership.status.unresolvedCount, 'atomic')
      ],
      declarations: MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_DECLARATIONS,
      body: MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-membership-status`,
      operation: 'GPUMapBufferClosing',
      invocationCount: 1,
      bindings: [
        read('geometryComplete', status.complete),
        read('overflow', membership.status.overflow),
        read('candidateOverflow', membership.status.candidateOverflow),
        read('unresolvedCount', membership.status.unresolvedCount),
        write('complete', membership.status.complete)
      ],
      body: MAP_BUFFER_CLOSING_MEMBERSHIP_STATUS_WGSL
    })
  ];
}
