// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort,
  type GPUIndexedMeshStatus
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import type {GPUSplatToMeshOutput} from '../operations/gpu-splat-to-mesh';
import {validateMeshCompactStatusBindings} from './mesh-conversion-kernels';
import {
  COMPACT_STATUS_FIELDS,
  resolveMeshConversionContext,
  validateIndexedMeshCapacity,
  validateMeshConversionBindings,
  validateMeshConversionScratch,
  validateMeshSoupCapacity,
  validateMeshStatusWord
} from './mesh-conversion-layout';
import {getMeshWeldNodes, MAXIMUM_MESH_WELD_COMMAND_NODES} from './mesh-weld-kernels';
import {
  GPU_MESH_WELD_PARAMETER_LENGTH,
  MESH_WELD_ID,
  packMeshWeldParameters
} from './mesh-weld-parameters';

const SOURCE_COUNT_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const SOURCE_OPTIONAL_FIELDS = [
  'complete',
  'candidateOverflow',
  'unresolvedCount',
  'precisionCullCount',
  'approximation'
] as const;
const OUTPUT_FIELDS = [
  ...COMPACT_STATUS_FIELDS,
  'vertexCount',
  'requiredVertexCount',
  'invalidCount',
  'approximation'
] as const;

export type GPUMeshWeldStatus = Readonly<
  Omit<GPUIndexedMeshStatus, 'iterationCount' | 'converged' | 'iterationLimitReached'> &
    Required<GPUInvalidStatusPort & GPUApproximationStatusPort>
>;

export type GPUMeshWeldOutput = Readonly<
  Pick<GPUIndexedMeshPort, 'positions' | 'triangles'> &
    Required<Pick<GPUIndexedMeshPort, 'vertexSourceRows' | 'triangleSourceRows'>> & {
      status: GPUMeshWeldStatus;
    }
>;

export type GPUMeshWeldProps = {
  id?: string;
  /** Splat triangle soup. The live count is in triangles and may change on replay. */
  input: Pick<GPUSplatToMeshOutput, 'positions' | 'status'>;
  /** The stored local Cartesian XYZ frame. Its spatialContext, if supplied, must be planar/native. */
  frame: GPURepresentationFrame;
  /** Positive normal float32 spacing in frame units. Required when parameters is absent. */
  weldTolerance?: number;
  /** Optional one-row float32 view from getGPUMeshWeldParameterValues, overriding weldTolerance. */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned packed indexed mesh, provenance and scalar status views. */
  output: GPUMeshWeldOutput;
};

/**
 * Welds the live triangle soup by rounding each position component divided by weldTolerance
 * to the nearest integer, with ties to even. The grid is anchored at stored zero. Each key
 * component must fit [-8388607, 8388607]. The grid determines coincidence and weldTolerance
 * specifies its spacing in XYZ units. Within one key, each component differs by at most one
 * grid spacing. Groups follow signed lexicographic XYZ key order. The lowest eligible source
 * corner row represents each group, and its original float32 words are copied to the mesh.
 *
 * Faces preserve order, winding, duplicate faces and degenerates, including repeated
 * indices. Omit a whole face when any corner is unkeyable or beyond the vertex capacity.
 * Triangle capacity retains the first eligible faces. The vertex prefix can contain unreferenced
 * vertices after capacity truncation. Source rows address the immediate input soup.
 *
 * requiredVertexCount and requiredCount count key groups and keyable faces before either
 * output capacity is applied. overflow covers both capacities. invalidCount counts live faces
 * with unkeyable corners (also all live faces if the runtime tolerance is invalid).
 * approximation is 1 for the grid weld. complete certifies all advertised faces survived and
 * no supplied upstream loss was reported. It does not certify watertightness or field fidelity.
 *
 * Compile-time inputs are id, frame and its spatialContext, view shapes and identities.
 * Per-frame inputs are soup, input status and parameter contents. Without parameters, the constructor
 * initializes the parameter buffer from weldTolerance on each encoding.
 */
export class GPUMeshWeld implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  /** Common indexed mesh port over the caller's destination views. */
  readonly mesh: GPUIndexedMesh;

  private readonly input: GPUMeshWeldProps['input'];
  private readonly output: GPUMeshWeldOutput;
  private readonly settings: GraphDataView<'float32'> | Float32Array;
  private readonly inputTriangleCapacity: number;
  private readonly declaredViews: readonly (GraphDataView | undefined)[];
  private readonly bindings: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUMeshWeldProps) {
    const {
      id = MESH_WELD_ID,
      input,
      frame,
      weldTolerance,
      parameters,
      output
    } = captureConstructionFields(props, [
      'id',
      'input',
      'frame',
      'weldTolerance',
      'parameters',
      'output'
    ]);
    this.id = id;
    validateRequirement(
      id,
      input != null && typeof input === 'object',
      'input must be a triangle soup port'
    );
    const source = captureConstructionFields(input, ['positions', 'status']);
    this.inputTriangleCapacity = validateMeshSoupCapacity(id, 'input.positions', source.positions);
    validateRequirement(
      id,
      source.status != null && typeof source.status === 'object',
      'input.status must give one-row uint32 count, requiredCount and overflow views'
    );
    const sourceStatus = captureConstructionFields(source.status, [
      ...SOURCE_COUNT_FIELDS,
      ...SOURCE_OPTIONAL_FIELDS
    ]);
    for (const name of SOURCE_COUNT_FIELDS) {
      validateMeshStatusWord(id, `input.status.${name}`, sourceStatus[name]);
    }
    for (const name of SOURCE_OPTIONAL_FIELDS) {
      if (sourceStatus[name] !== undefined)
        validateMeshStatusWord(id, `input.status.${name}`, sourceStatus[name]);
    }
    this.input = {positions: source.positions, status: sourceStatus};

    validateRequirement(
      id,
      parameters !== undefined || weldTolerance !== undefined,
      'weldTolerance must be supplied as a positive normal float32 when parameters is absent'
    );
    const packedSettings =
      weldTolerance === undefined ? undefined : packMeshWeldParameters(id, weldTolerance);
    if (parameters !== undefined) {
      validateSinglePackedView(
        parameters,
        ['float32'],
        {id, contributor: 'GPUMeshWeld'},
        'parameters'
      );
      validateViewLength(id, 'parameters', parameters, GPU_MESH_WELD_PARAMETER_LENGTH);
    }
    this.settings = parameters ?? packedSettings!;

    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must be an indexed mesh destination'
    );
    const destination = captureConstructionFields(output, [
      'positions',
      'triangles',
      'vertexSourceRows',
      'triangleSourceRows',
      'status'
    ]);
    validateRequirement(
      id,
      destination.status != null && typeof destination.status === 'object',
      'output.status must give the indexed mesh status views'
    );
    validateStatusFields(
      id,
      destination.status,
      OUTPUT_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; accepted fields are ${OUTPUT_FIELDS.join(', ')}`
    );
    const status = captureWritableStatusFields(id, destination.status, OUTPUT_FIELDS);
    for (const name of OUTPUT_FIELDS) {
      validateMeshStatusWord(id, `output.status.${name}`, status[name]);
    }
    // Validate required provenance even at zero capacity. GPUIndexedMesh allows it to be omitted.
    const identity = {id, contributor: 'GPUMeshWeld'};
    validateSinglePackedView(
      destination.vertexSourceRows,
      ['uint32'],
      identity,
      'output.vertexSourceRows'
    );
    validateSinglePackedView(
      destination.triangleSourceRows,
      ['uint32'],
      identity,
      'output.triangleSourceRows'
    );

    const {positions, triangles, vertexSourceRows, triangleSourceRows} = destination;
    const mesh = new GPUIndexedMesh(id, {
      frame,
      positions,
      triangles,
      vertexSourceRows,
      triangleSourceRows,
      status: captureConstructionFields(status, [
        ...COMPACT_STATUS_FIELDS,
        'vertexCount',
        'requiredVertexCount'
      ])
    });
    validateIndexedMeshCapacity(id, 'output', mesh.positions, mesh.triangles);
    this.spatialContext = resolveMeshConversionContext(id, mesh.frame);
    this.mesh = mesh;
    this.output = {positions, triangles, vertexSourceRows, triangleSourceRows, status};

    const inputs = {
      'input.positions': source.positions,
      parameters,
      ...Object.fromEntries(
        Object.entries(sourceStatus).map(([name, view]) => [`input.status.${name}`, view])
      )
    };
    const outputs = {
      'output.positions': positions,
      'output.triangles': triangles,
      'output.vertexSourceRows': vertexSourceRows,
      'output.triangleSourceRows': triangleSourceRows,
      ...Object.fromEntries(
        Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
      )
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateMeshCompactStatusBindings(id, status);
    validateDisjointWritableViews(id, {
      'output.status.vertexCount': status.vertexCount,
      'output.status.requiredVertexCount': status.requiredVertexCount,
      'output.status.approximation': status.approximation
    });
    const hasFaces = this.inputTriangleCapacity > 0;
    const emitsVertices = hasFaces && positions.length > 0;
    const emitsFaces = emitsVertices && triangles.length > 0;
    if (emitsVertices) {
      validateDisjointWritableViews(id, {
        'output.positions': positions,
        'output.vertexSourceRows': vertexSourceRows
      });
    }
    if (emitsFaces) {
      validateDisjointWritableViews(id, {
        'output.triangles': triangles,
        'output.triangleSourceRows': triangleSourceRows
      });
    }
    this.declaredViews = Object.values({...inputs, ...outputs});
    this.bindings = {
      ...inputs,
      ...outputs,
      'input.positions': hasFaces ? source.positions : undefined,
      'input.status.approximation': undefined,
      parameters: hasFaces ? parameters : undefined,
      'output.positions': emitsVertices ? positions : undefined,
      'output.vertexSourceRows': emitsVertices ? vertexSourceRows : undefined,
      'output.triangles': emitsFaces ? triangles : undefined,
      'output.triangleSourceRows': emitsFaces ? triangleSourceRows : undefined
    };

    this.estimatedCommandNodeCount =
      this.inputTriangleCapacity === 0 ? 4 : MAXIMUM_MESH_WELD_COMMAND_NODES;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, output, settings, inputTriangleCapacity} = this;
    validateMeshConversionBindings(graph, id, this.declaredViews, this.bindings);
    // One word per input corner in each key column. Radix histogram and scan bindings fit below
    // this for the radix route (at least 257 corners). The small sort stays in workgroup memory.
    validateMeshConversionScratch(graph, id, Math.max(2, 3 * inputTriangleCapacity));
    return getMeshWeldNodes(graph, id, input, output, settings, inputTriangleCapacity);
  }
}
