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
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import {validateIndexedMeshCartesianFrame} from '../../analysis-core/representation-contract/indexed-mesh-cartesian-frame';
import {validateGPURepresentationFrameCompatibility} from '../../analysis-core/representation-contract/representation-frame';
import {
  createMeshSimplificationNodes,
  preflightMeshSimplificationScratch
} from './mesh-simplification-nodes';
import {
  GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT,
  GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
} from './mesh-simplification-parameters';

export const MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS = [
  'vertexCount',
  'requiredVertexCount',
  'count',
  'requiredCount',
  'overflow',
  'complete'
] as const;
export const MESH_SIMPLIFICATION_DIAGNOSTIC_FIELDS = [
  'candidateOverflow',
  'inputIncomplete',
  'invalidCount',
  'approximation',
  'collapseCount',
  'errorLimitReached'
] as const;
export const MESH_SIMPLIFICATION_STATUS_FIELDS = [
  ...MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS,
  ...MESH_SIMPLIFICATION_DIAGNOSTIC_FIELDS
] as const;

export type GPUMeshSimplificationStatus = Readonly<
  Required<
    Pick<
      GPUGeneratedGeometryStatusPort,
      | (typeof MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS)[number]
      | 'candidateOverflow'
      | 'invalidCount'
      | 'approximation'
    >
  > & {
    /** The upstream live-count or completeness certificate refused consumption. */
    inputIncomplete: GraphDataView<'uint32'>;
    /** Number of applied, mutually independent collapses. */
    collapseCount: GraphDataView<'uint32'>;
    /** At least one edge had a legal placement but none of its legal placements met the bound. */
    errorLimitReached: GraphDataView<'uint32'>;
  }
>;

export type GPUMeshSimplificationOutput = Readonly<{
  positions: GraphDataView<'float32x3'>;
  triangles: GraphDataView<'uint32x3'>;
  /** Representative input vertex row (smaller endpoint for a collapse). */
  vertexSourceRows: GraphDataView<'uint32'>;
  /** Surviving input triangle row. */
  triangleSourceRows: GraphDataView<'uint32'>;
  /** Input vertex row to compact output vertex row. Inactive or withheld entries are 0xffffffff. */
  remap: GraphDataView<'uint32'>;
  /** One word: upper bound in stored units, zero for unchanged geometry, NaN when output is withheld. */
  maximumDisplacement: GraphDataView<'float32'>;
  status: GPUMeshSimplificationStatus;
}>;

export type GPUMeshSimplificationProps = Readonly<{
  id?: string;
  input: GPUIndexedMeshPort;
  /** Optional explicit context for the same frame as the mesh. Defaults to the mesh frame context. */
  spatialContext?: GPUSpatialContext;
  /** Packed parameter row from getGPUMeshSimplificationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUMeshSimplificationOutput;
}>;

/**
 * One quadric simplification round for oriented Cartesian triangle manifolds.
 *
 * The position and triangle destinations cover their respective input capacities. The remap
 * has exactly the input position capacity. Compact tails stay untouched, including on refusal.
 * complete certifies a finished, untruncated round with valid input links. Invalid links contribute
 * to invalidCount and protect every candidate footprint touching them. The round then publishes
 * the preserved topology and any independent collapses with complete = 0 and a displacement bound.
 * Invalid positions or triangles, incidence overflow, or a refused upstream submission withhold
 * all rows and publish a missing remap. Isolated vertices are kept.
 *
 * Compile-time: id, frame, spatialContext, view layouts and bindings. Per-frame: view contents,
 * including producer status and maximum error. The contributor owns no persistent GPU buffers.
 */
export class GPUMeshSimplification implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly mesh: GPUIndexedMesh;
  readonly estimatedCommandNodeCount: number;
  private readonly input: GPUIndexedMesh;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPUMeshSimplificationOutput;

  constructor(props: GPUMeshSimplificationProps) {
    const {
      id = 'mesh-simplification',
      input,
      spatialContext,
      parameters,
      output
    } = captureConstructionFields(props, ['id', 'input', 'spatialContext', 'parameters', 'output']);
    this.id = id;
    this.input = new GPUIndexedMesh(id, input);
    this.spatialContext = resolveMeshSimplificationContext(id, this.input.frame, spatialContext);
    validateMeshSimplificationCapacities(
      id,
      this.input.positions.length,
      this.input.triangles.length
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH);
    this.parameters = parameters;

    validateRequirement(id, output != null, 'output must supply caller-owned views');
    const fields = captureConstructionFields(output, [
      'positions',
      'triangles',
      'vertexSourceRows',
      'triangleSourceRows',
      'remap',
      'maximumDisplacement',
      'status'
    ]);
    const status = captureMeshSimplificationStatus(id, fields.status);
    this.output = Object.freeze({...fields, status});
    this.mesh = new GPUIndexedMesh(id, {
      frame:
        spatialContext === undefined
          ? this.input.frame
          : {...this.input.frame, spatialContext: this.spatialContext},
      positions: fields.positions,
      triangles: fields.triangles,
      vertexSourceRows: fields.vertexSourceRows,
      triangleSourceRows: fields.triangleSourceRows,
      status: captureConstructionFields(status, MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS)
    });
    const vertexCapacity = this.input.positions.length;
    const triangleCapacity = this.input.triangles.length;
    validateMeshSimplificationOutputCapacities(
      id,
      vertexCapacity,
      triangleCapacity,
      fields.positions.length,
      fields.triangles.length
    );
    for (const [name, view, length] of [
      ['vertexSourceRows', fields.vertexSourceRows, fields.positions.length],
      ['triangleSourceRows', fields.triangleSourceRows, fields.triangles.length],
      ['remap', fields.remap, vertexCapacity]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${id} output.${name}`, id);
      validateViewLength(id, `output.${name}`, view, length);
    }
    validateSinglePackedView(
      fields.maximumDisplacement,
      ['float32'],
      `${id} output.maximumDisplacement`,
      id
    );
    validateViewLength(id, 'output.maximumDisplacement', fields.maximumDisplacement, 1);
    for (const name of MESH_SIMPLIFICATION_DIAGNOSTIC_FIELDS) {
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }

    const outputViews = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.getInputViews());
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    // Aligned ranges can overlap across dispatches, but never within a writable binding group.
    for (const group of [
      ['output.positions', 'output.vertexSourceRows', 'output.remap'],
      ['output.triangles', 'output.triangleSourceRows'],
      MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS.map(name => `output.status.${name}`),
      [
        ...MESH_SIMPLIFICATION_DIAGNOSTIC_FIELDS.map(name => `output.status.${name}`),
        'output.maximumDisplacement'
      ]
    ]) {
      const writable = Object.fromEntries(group.map(name => [name, outputViews[name]]));
      validateDisjointWritableViews(id, getNonemptyMeshSimplificationViews(writable), {
        strictAlignedBindings: true
      });
    }
    // At most 16 explicit stages and two packed GPUScan hierarchies (allowance of 16 each).
    this.estimatedCommandNodeCount = 48;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, parameters, output} = this;
    const {
      ['input.normals']: normals,
      ['input.vertexSourceRows']: vertexSourceRows,
      ['input.triangleSourceRows']: triangleSourceRows,
      ...boundInputViews
    } = this.getInputViews();
    validateGraphViewsBelongToGraph(id, graph, [normals, vertexSourceRows, triangleSourceRows]);
    const boundViews = {...boundInputViews, ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(id, graph, Object.values(boundViews));
    validateGraphChunkBindingRanges(graph, id, getNonemptyMeshSimplificationViews(boundViews));
    preflightMeshSimplificationScratch(graph, id, input.positions.length, input.triangles.length);
    return createMeshSimplificationNodes(graph, id, input, parameters, output);
  }

  private getInputViews() {
    const {input, parameters} = this;
    return {
      parameters,
      'input.positions': input.positions,
      'input.triangles': input.triangles,
      'input.normals': input.normals,
      'input.vertexSourceRows': input.vertexSourceRows,
      'input.triangleSourceRows': input.triangleSourceRows,
      ...Object.fromEntries(
        Object.entries(input.status).map(([name, view]) => [`input.status.${name}`, view])
      )
    };
  }

  private getOutputViews(): Record<string, GraphDataView> {
    const {status, ...views} = this.output;
    return {
      ...Object.fromEntries(Object.entries(views).map(([name, view]) => [`output.${name}`, view])),
      ...Object.fromEntries(
        Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
      )
    };
  }
}

export function captureMeshSimplificationStatus<Value>(
  id: string,
  status: Readonly<Record<(typeof MESH_SIMPLIFICATION_STATUS_FIELDS)[number], Value>>
) {
  validateRequirement(
    id,
    status != null && typeof status === 'object',
    'output.status must supply scalar destinations'
  );
  validateStatusFields(
    id,
    status,
    MESH_SIMPLIFICATION_STATUS_FIELDS,
    name =>
      `output.status.${String(name)} is unsupported; use ${MESH_SIMPLIFICATION_STATUS_FIELDS.join(', ')}`
  );
  return captureConstructionFields(status, MESH_SIMPLIFICATION_STATUS_FIELDS);
}

export function validateMeshSimplificationCapacities(
  id: string,
  vertices: number,
  triangles: number
): void {
  validateCapacity(
    id,
    'input.positions.length',
    vertices,
    0,
    GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT
  );
  validateCapacity(
    id,
    'input.triangles.length',
    triangles,
    0,
    GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT
  );
}

export function validateMeshSimplificationOutputCapacities(
  id: string,
  inputVertices: number,
  inputTriangles: number,
  outputVertices: number,
  outputTriangles: number
): void {
  validateCapacity(
    id,
    'output.positions.length',
    outputVertices,
    inputVertices,
    GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT
  );
  validateCapacity(
    id,
    'output.triangles.length',
    outputTriangles,
    inputTriangles,
    GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT
  );
}

export function resolveMeshSimplificationContext(
  id: string,
  frame: GPURepresentationFrame,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  const resolved = resolveGPUSpatialContext(
    `${id} spatialContext`,
    spatialContext ?? frame.spatialContext,
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['native', 'meters', 'kilometers']}
  );
  const resolvedFrame = {...frame, spatialContext: resolved};
  if (spatialContext !== undefined && frame.spatialContext !== undefined) {
    validateGPURepresentationFrameCompatibility(id, frame, resolvedFrame);
  }
  validateIndexedMeshCartesianFrame(id, resolvedFrame, resolved);
  return resolved;
}

function getNonemptyMeshSimplificationViews(
  views: Readonly<Record<string, GraphDataView | undefined>>
) {
  return Object.fromEntries(
    Object.entries(views).filter(([, view]) => view !== undefined && view.length > 0)
  );
}
