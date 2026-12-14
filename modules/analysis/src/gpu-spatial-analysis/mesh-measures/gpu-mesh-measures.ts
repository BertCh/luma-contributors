// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {validateIndexedMeshCartesianFrame} from '../../analysis-core/representation-contract/indexed-mesh-cartesian-frame';
import {buildMeshMeasuresNodes} from './mesh-measures-nodes';
import {
  GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT,
  MESH_MEASURES_EDGE_PLANES,
  MESH_MEASURES_FACE_WORD_COUNT,
  MESH_MEASURES_INPUT_STATUS_FIELDS,
  MESH_MEASURES_OPTIONAL_STATUS_FIELDS,
  MESH_MEASURES_OUTPUT_STATUS_FIELDS
} from './mesh-measures-parameters';

/** Covers both sorts, scalar trees, and 32 gated rounds of component labeling. */
const MESH_MEASURES_COMMAND_NODE_ALLOWANCE = 384;
const ODD_CARTESIAN_ORDERS = new Set(['xzy', 'yxz', 'zyx']);
const ODD_COMPASS_ORDERS = new Set(['eun', 'neu', 'une']);
const COMPASS_AXES = new Map([
  ['east', 'e'],
  ['easting', 'e'],
  ['west', 'e'],
  ['westing', 'e'],
  ['north', 'n'],
  ['northing', 'n'],
  ['south', 'n'],
  ['southing', 'n'],
  ['up', 'u'],
  ['down', 'u']
]);
const REVERSED_COMPASS_AXES = new Set(['west', 'westing', 'south', 'southing', 'down']);

export type GPUMeshMeasuresStatus = Required<GPUCompletenessStatusPort & GPUInvalidStatusPort> &
  Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'> &
  Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> & {
    /** One when area, bounds and edge counts cover the complete supplied surface. */
    complete: GPUStatusScalar;
    /** One for upstream loss, inconsistent count words or a supplied smoothing budget exit. */
    inputIncomplete: GPUStatusScalar;
    /** Live faces excluded for invalid indices, coordinates or degenerate float32 geometry. */
    invalidCount: GPUStatusScalar;
    /** One when the internal volume component labels reached their fixed point. Zero if skipped. */
    converged?: GPUStatusScalar;
    /** One when a candidate for signed volume exhausted the component-labeling budget. */
    iterationLimitReached?: GPUStatusScalar;
    /** Face volume terms withheld by the minimum normal-product limit. */
    unresolvedCount?: GPUStatusScalar;
  };

/** All destinations have exactly one row and disjoint aligned binding ranges. */
export type GPUMeshMeasuresOutput = {
  /** Area of usable faces in squared stored units, zero for no usable faces. */
  area: GraphDataView<'float32'>;
  /** Bounds over usable faces' vertices, in storage-axis order. All-NaN when empty. */
  minimum: GraphDataView<'float32x3'>;
  maximum: GraphDataView<'float32x3'>;
  /** Algebraic volume in cubed stored units, positive for outward winding. NaN if invalid. */
  signedVolume: GraphDataView<'float32'>;
  /** Unique edges of usable faces with exactly one incident face. */
  boundaryEdgeCount: GraphDataView<'uint32'>;
  /** Unique edges of usable faces with more than two incident faces. */
  nonManifoldEdgeCount: GraphDataView<'uint32'>;
  /** Unique edges of usable faces with exactly two incidents in the same direction. */
  inconsistentWindingEdgeCount: GraphDataView<'uint32'>;
  /** One for an interpretable algebraic volume under the documented input and numeric limits. */
  validity: GraphDataView<'uint32'>;
  status: GPUMeshMeasuresStatus;
};

export type GPUMeshMeasuresProps = {
  id?: string;
  /** Packed Cartesian mesh capacities and GPU-resident live counts. */
  mesh: GPUIndexedMeshPort;
  output: GPUMeshMeasuresOutput;
};

/**
 * Measures indexed triangles in right-handed Cartesian storage order with one linear scale.
 * Bounds are in stored coordinates. Areas and volumes use the corresponding squared and cubed
 * units. The frame origin is metadata. Normal and source row companions are unused.
 *
 * Only the GPU-reported live prefixes are read. Face diagnostics and measurements describe usable
 * faces in the safely clamped prefix even when input is incomplete. Faces with invalid indices,
 * repeated corners, nonfinite or out-of-range coordinates, or a too-small float32 cross product
 * are excluded. See the coordinate and normal-scale limits in mesh-measures-parameters.ts.
 *
 * Signed volume requires complete input, at least one usable face, two oppositely directed
 * incidents per edge, converged component labels and no withheld face terms. Volume terms use
 * component-local anchors and a conservative lower bound on nonzero products before division.
 * Inward shells contribute negatively and components can cancel. Edge checks do not certify outward
 * orientation, vertex manifoldness, freedom from self-intersection or physical solid volume.
 * Choose right-handed storage order for custom axis labels. Rebase large coordinates before
 * packing small geometric detail.
 *
 * Compile-time: ID, mesh frame, view identities, layouts and capacities. Per-frame: positions,
 * triangles and producer status contents. Every destination is rewritten on each submission.
 */
export class GPUMeshMeasures implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = MESH_MEASURES_COMMAND_NODE_ALLOWANCE;
  private readonly mesh: GPUIndexedMeshPort;
  private readonly output: Readonly<GPUMeshMeasuresOutput>;

  constructor(props: GPUMeshMeasuresProps) {
    const captured = captureConstructionFields(props, ['id', 'mesh', 'output']);
    const id = captured.id ?? 'mesh-measures';
    this.id = id;
    const mesh = new GPUIndexedMesh(id, captured.mesh);
    this.spatialContext = resolveGPUSpatialContext(
      `${id} mesh.frame.spatialContext`,
      mesh.frame.spatialContext,
      {coordinateSpaces: ['planar'], metrics: ['native']}
    );
    validateIndexedMeshCartesianFrame(id, mesh.frame, this.spatialContext);
    const axes = mesh.frame.axes.map(axis => axis.trim().toLowerCase());
    const compassAxes = axes.map(axis => COMPASS_AXES.get(axis));
    const recognizedCompass =
      compassAxes.every(axis => axis !== undefined) && new Set(compassAxes).size === 3;
    const reversedCompass = axes.filter(axis => REVERSED_COMPASS_AXES.has(axis)).length % 2 !== 0;
    const leftHandedCompass =
      recognizedCompass && ODD_COMPASS_ORDERS.has(compassAxes.join('')) !== reversedCompass;
    validateRequirement(
      id,
      !ODD_CARTESIAN_ORDERS.has(axes.join('')) && !leftHandedCompass,
      'mesh.frame.axes must use a right-handed storage order for recognized XYZ or compass axes'
    );
    validateCapacity(
      id,
      'mesh.positions.length',
      mesh.positions.length,
      0,
      GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT
    );
    validateCapacity(
      id,
      'mesh.triangles.length',
      mesh.triangles.length,
      0,
      GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT
    );
    this.mesh = mesh;

    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must supply caller-owned views'
    );
    const output = captureConstructionFields(captured.output, [
      'area',
      'minimum',
      'maximum',
      'signedVolume',
      'boundaryEdgeCount',
      'nonManifoldEdgeCount',
      'inconsistentWindingEdgeCount',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must supply one-row uint32 destinations'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      MESH_MEASURES_OUTPUT_STATUS_FIELDS
    );
    this.output = Object.freeze({...output, status});
    const outputViews = this.getOutputViews();
    const identity = {id, contributor: 'GPUMeshMeasures'};
    const optionalStatusPaths: readonly string[] = MESH_MEASURES_OPTIONAL_STATUS_FIELDS.map(
      name => `output.status.${name}`
    );
    for (const [name, view] of Object.entries(outputViews)) {
      if (view === undefined && optionalStatusPaths.includes(name)) continue;
      const format =
        name === 'output.minimum' || name === 'output.maximum'
          ? 'float32x3'
          : name === 'output.area' || name === 'output.signedVolume'
            ? 'float32'
            : 'uint32';
      validateRequirement(identity, view !== undefined, `${name} must be one packed view`);
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(identity, name, view, 1);
    }
    const {normals, triangleSourceRows, vertexSourceRows} = mesh;
    const meshViews = {
      ...this.getInputViews(),
      'mesh.normals': normals,
      'mesh.triangleSourceRows': triangleSourceRows,
      'mesh.vertexSourceRows': vertexSourceRows,
      'mesh.status.iterationCount': mesh.status.iterationCount,
      'mesh.status.converged': mesh.status.converged
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, meshViews);
    validateWritableImportHandles(id, outputViews, meshViews);
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, mesh, output} = this;
    const {
      'mesh.positions': positions,
      'mesh.triangles': triangles,
      ...statusViews
    } = this.getInputViews();
    const scalarAndBoundsViews = {...statusViews, ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(id, graph, [
      positions,
      triangles,
      ...Object.values(scalarAndBoundsViews)
    ]);
    const hasFaceStorage = mesh.positions.length > 0 && mesh.triangles.length > 0;
    validateGraphChunkBindingRanges(
      graph,
      id,
      hasFaceStorage
        ? {...scalarAndBoundsViews, 'mesh.positions': positions, 'mesh.triangles': triangles}
        : scalarAndBoundsViews
    );
    if (hasFaceStorage) {
      const triangleCapacity = mesh.triangles.length;
      const hint = 'reduce mesh.triangles capacity';
      const faceMetricBytes = triangleCapacity * MESH_MEASURES_FACE_WORD_COUNT * 4;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'face measurement scratch',
        faceMetricBytes,
        hint
      );
      // Also bounds the smaller edge-sort, scan and reduction scratch bindings.
      const edgeFlagBytes = triangleCapacity * 3 * MESH_MEASURES_EDGE_PLANES.length * 4;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'edge incidence scratch',
        edgeFlagBytes,
        hint
      );
      validateCapacity(
        id,
        'edge incidence scratch byteLength',
        edgeFlagBytes,
        0,
        graph.device.limits.maxBufferSize
      );
      const offsetBytes = (mesh.positions.length + 1) * 4;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'component row offset scratch',
        offsetBytes,
        'reduce mesh.positions capacity'
      );
      validateCapacity(
        id,
        'face measurement scratch byteLength',
        faceMetricBytes,
        0,
        graph.device.limits.maxBufferSize
      );
      validateCapacity(
        id,
        'component row offset scratch byteLength',
        offsetBytes,
        0,
        graph.device.limits.maxBufferSize
      );
    }
    return buildMeshMeasuresNodes(graph, id, mesh, output);
  }

  private getInputViews() {
    const {positions, triangles, status} = this.mesh;
    return {
      'mesh.positions': positions,
      'mesh.triangles': triangles,
      ...Object.fromEntries(
        MESH_MEASURES_INPUT_STATUS_FIELDS.map(name => [`mesh.status.${name}`, status[name]])
      )
    };
  }

  private getOutputViews() {
    const {
      area,
      minimum,
      maximum,
      signedVolume,
      boundaryEdgeCount,
      nonManifoldEdgeCount,
      inconsistentWindingEdgeCount,
      validity,
      status
    } = this.output;
    return {
      'output.area': area,
      'output.minimum': minimum,
      'output.maximum': maximum,
      'output.signedVolume': signedVolume,
      'output.boundaryEdgeCount': boundaryEdgeCount,
      'output.nonManifoldEdgeCount': nonManifoldEdgeCount,
      'output.inconsistentWindingEdgeCount': inconsistentWindingEdgeCount,
      'output.validity': validity,
      'output.status.complete': status.complete,
      'output.status.inputIncomplete': status.inputIncomplete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.unresolvedCount': status.unresolvedCount
    };
  }
}
