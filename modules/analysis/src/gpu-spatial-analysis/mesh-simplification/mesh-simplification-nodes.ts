// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUIndexedMesh} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPUMeshSimplificationOutput} from './gpu-mesh-simplification';
import {
  MESH_COLLAPSE_ADJACENCY_WGSL,
  MESH_COLLAPSE_ATOMIC_STATE_WGSL,
  MESH_COLLAPSE_CANDIDATE_BODY,
  MESH_COLLAPSE_CANDIDATE_HEADER_WGSL,
  MESH_COLLAPSE_CANDIDATE_STRIDE,
  MESH_COLLAPSE_CANDIDATE_WGSL,
  MESH_COLLAPSE_INCIDENT_STRIDE,
  MESH_COLLAPSE_POSITIONS_WGSL,
  MESH_COLLAPSE_PRIORITY_WGSL,
  MESH_COLLAPSE_QUADRIC_STRIDE,
  MESH_COLLAPSE_STATE_LENGTH,
  MESH_COLLAPSE_STATE_WGSL,
  MESH_COLLAPSE_TRIANGLES_WGSL,
  MESH_COLLAPSE_VALID_STATE_WGSL,
  MESH_COLLAPSE_VERTEX_TOPOLOGY_BODY,
  MESH_COLLAPSE_VERTEX_TOPOLOGY_WGSL
} from './mesh-simplification-kernels';
import {GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR} from './mesh-simplification-parameters';

const STORAGE_BINDING_COUNT = 8;

export function preflightMeshSimplificationScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  vertexCapacity: number,
  triangleCapacity: number
): void {
  validateRequirement(
    id,
    graph.device.limits.maxStorageBuffersPerShaderStage >= STORAGE_BINDING_COUNT,
    `device.limits.maxStorageBuffersPerShaderStage must be at least ${STORAGE_BINDING_COUNT}`
  );
  // Every other scratch/scan-summary binding is bounded by one of these allocations.
  for (const [name, words] of [
    ['incidence', Math.max(vertexCapacity, 1) * MESH_COLLAPSE_INCIDENT_STRIDE],
    ['edge candidates', Math.max(3 * triangleCapacity, 1) * MESH_COLLAPSE_CANDIDATE_STRIDE],
    ['state', MESH_COLLAPSE_STATE_LENGTH]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      words * Uint32Array.BYTES_PER_ELEMENT,
      'reduce mesh view capacities'
    );
  }
}

export function createMeshSimplificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPUIndexedMesh,
  parameters: GraphDataView<'float32'>,
  output: GPUMeshSimplificationOutput
): readonly GPUCommandNode<Parameters>[] {
  const vertexCapacity = input.positions.length;
  const triangleCapacity = input.triangles.length;
  const candidateCapacity = 3 * triangleCapacity;
  const vertexRows = Math.max(vertexCapacity, 1);
  const triangleRows = Math.max(triangleCapacity, 1);
  const inputStatus = input.status;
  const outputStatus = output.status;
  const scratch = `${id}-internal`;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${scratch}-${name}`, 'uint32', length);
  const state = words('state', MESH_COLLAPSE_STATE_LENGTH);
  const incidence = words('incidence', vertexRows * MESH_COLLAPSE_INCIDENT_STRIDE);
  const candidates = words(
    'candidates',
    Math.max(candidateCapacity, 1) * MESH_COLLAPSE_CANDIDATE_STRIDE
  );
  const priorities = words('priorities', 2 * vertexRows);
  const representatives = words('representatives', 2 * vertexRows);
  const vertexFlags = words('vertex-flags', vertexRows);
  const vertexOffsets = words('vertex-offsets', vertexRows);
  const triangleFlags = words('triangle-flags', triangleRows);
  const triangleOffsets = words('triangle-offsets', triangleRows);
  const quadrics = createTransientView(
    graph,
    `${scratch}-quadrics`,
    'float32',
    vertexRows * MESH_COLLAPSE_QUADRIC_STRIDE
  );
  const normals = createTransientView(graph, `${scratch}-normals`, 'float32x3', triangleRows);
  // Zero-length graph views may have no backing storage to bind. No invocation reads a
  // placeholder row; all decisions and publication use the original capacities and live counts.
  const positions =
    vertexCapacity > 0
      ? input.positions
      : createTransientView(graph, `${scratch}-empty-positions`, 'float32x3', 1);
  const triangles =
    triangleCapacity > 0
      ? input.triangles
      : createTransientView(graph, `${scratch}-empty-triangles`, 'uint32x3', 1);

  const bind = getWGSLKernelBinding;
  const atomicState = bind('state', state, 'atomic');
  const writableState = bind('state', state, 'read_write');
  const readState = bind('state', state);
  // Inspect stored position bits before float arithmetic (including NaN and subnormal encodings).
  const positionBinding = {...bind('positions', positions), type: 'u32' as const};
  const triangleBinding = bind('triangles', triangles);
  const candidateBinding = bind('candidates', candidates);
  const incidenceBinding = bind('incidence', incidence);
  const representativeBinding = bind('representatives', representatives);
  const nodes: GPUCommandNode<Parameters>[] = [];
  function add(
    variant: string,
    invocationCount: number,
    bindings: WGSLKernelProps<Parameters>['bindings'],
    declarations: string,
    body: string,
    constants?: WGSLKernelProps<Parameters>['constants']
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: id,
        variant,
        invocationCount,
        bindings,
        declarations,
        body,
        constants
      })
    );
  }

  // contract-allow: single-invocation; initializes the fixed 13-word round state.
  add(
    'initialize',
    1,
    [
      writableState,
      bind('parameters', parameters),
      bind('vertexCountIn', inputStatus.vertexCount),
      bind('requiredVertexCountIn', inputStatus.requiredVertexCount),
      bind('triangleCountIn', inputStatus.count),
      bind('requiredTriangleCountIn', inputStatus.requiredCount),
      bind('overflowIn', inputStatus.overflow),
      bind('completeIn', inputStatus.complete)
    ],
    /* wgsl */ `
${MESH_COLLAPSE_STATE_WGSL}
${IS_FINITE_VALUE_WGSL}
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;
const STATE_LENGTH: u32 = ${MESH_COLLAPSE_STATE_LENGTH}u;
`,
    /* wgsl */ `
  for (var word = 0u; word < STATE_LENGTH; word++) { state[stateOffset + word] = 0u; }
  let vertices = vertexCountIn[vertexCountInOffset];
  let faces = triangleCountIn[triangleCountInOffset];
  if (completeIn[completeInOffset] != 1u || overflowIn[overflowInOffset] != 0u ||
      vertices > VERTEX_CAPACITY || faces > TRIANGLE_CAPACITY || (vertices < 3u && faces != 0u) ||
      vertices != requiredVertexCountIn[requiredVertexCountInOffset] ||
      faces != requiredTriangleCountIn[requiredTriangleCountInOffset]) {
    state[stateOffset + INPUT_INCOMPLETE] = 1u;
  } else {
    state[stateOffset + LIVE_VERTICES] = vertices;
    state[stateOffset + LIVE_TRIANGLES] = faces;
  }
  let limit = parameters[parametersOffset];
  let limitBits = bitcast<u32>(limit);
  if (!isFiniteValue(limit) ||
      (limitBits > 0x80000000u) || limit > ${GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR}.0) {
    state[stateOffset + INVALID_PARAMETER] = 1u;
  }
`,
    {VERTEX_CAPACITY: vertexCapacity, TRIANGLE_CAPACITY: triangleCapacity}
  );

  if (inputStatus.iterationLimitReached !== undefined) {
    add(
      'check-smoothing',
      1,
      [writableState, bind('smoothingLimit', inputStatus.iterationLimitReached)],
      MESH_COLLAPSE_STATE_WGSL,
      /* wgsl */ `
  if (smoothingLimit[smoothingLimitOffset] != 0u) { state[stateOffset + INPUT_INCOMPLETE] = 1u; }
`
    );
  }

  add(
    'initialize-vertices',
    vertexRows,
    [
      atomicState,
      positionBinding,
      bind('incidence', incidence, 'read_write'),
      bind('priorities', priorities, 'read_write'),
      bind('representatives', representatives, 'read_write')
    ],
    /* wgsl */ `
${MESH_COLLAPSE_ATOMIC_STATE_WGSL}
${MESH_COLLAPSE_ADJACENCY_WGSL}
${MESH_COLLAPSE_POSITIONS_WGSL}
`,
    /* wgsl */ `
  incidence[incidentBase(index)] = 0u;
  priorities[prioritiesOffset + 2u * index] = MISSING;
  priorities[prioritiesOffset + 2u * index + 1u] = MISSING;
  representatives[representativesOffset + 2u * index] = index;
  representatives[representativesOffset + 2u * index + 1u] = MISSING;
  if (canProcessInput() && index < atomicLoad(&state[stateOffset + LIVE_VERTICES]) &&
      !isStoredPositionValid(loadPositionBits(index))) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }
`
  );

  add(
    'scatter-faces',
    triangleCapacity,
    [
      atomicState,
      positionBinding,
      triangleBinding,
      bind('incidence', incidence, 'atomic'),
      bind('normals', normals, 'read_write')
    ],
    /* wgsl */ `
${MESH_COLLAPSE_ATOMIC_STATE_WGSL}
${MESH_COLLAPSE_ADJACENCY_WGSL}
${MESH_COLLAPSE_POSITIONS_WGSL}
${MESH_COLLAPSE_TRIANGLES_WGSL}
`,
    /* wgsl */ `
  if (!canProcessInput() || atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
      index >= atomicLoad(&state[stateOffset + LIVE_TRIANGLES])) { return; }
  let face = loadTriangle(index);
  if (any(face >= vec3<u32>(atomicLoad(&state[stateOffset + LIVE_VERTICES]))) ||
      face.x == face.y || face.y == face.z || face.z == face.x) {
    atomicAdd(&state[stateOffset + INVALID_TRIANGLE_COUNT], 1u);
    return;
  }
  let normal = getFaceNormal(loadPosition(face.x), loadPosition(face.y), loadPosition(face.z));
  if (all(normal == vec3<f32>(0.0))) {
    atomicAdd(&state[stateOffset + INVALID_TRIANGLE_COUNT], 1u);
    return;
  }
  let word = normalsOffset + 3u * index;
  normals[word] = normal.x;
  normals[word + 1u] = normal.y;
  normals[word + 2u] = normal.z;
  for (var corner = 0u; corner < 3u; corner++) {
    let base = incidentBase(face[corner]);
    let slot = atomicAdd(&incidence[base], 1u);
    if (slot < MAXIMUM_INCIDENT) {
      atomicStore(&incidence[base + 2u + slot], index);
    } else {
      atomicStore(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
    }
  }
`
  );

  add(
    'build-vertex-quadrics-and-links',
    vertexCapacity,
    [
      atomicState,
      triangleBinding,
      bind('incidence', incidence, 'read_write'),
      bind('normals', normals),
      bind('quadrics', quadrics, 'read_write')
    ],
    MESH_COLLAPSE_VERTEX_TOPOLOGY_WGSL,
    MESH_COLLAPSE_VERTEX_TOPOLOGY_BODY
  );

  add(
    'evaluate-candidates',
    candidateCapacity,
    [
      atomicState,
      positionBinding,
      triangleBinding,
      incidenceBinding,
      bind('quadrics', quadrics),
      bind('candidates', candidates, 'read_write'),
      bind('parameters', parameters)
    ],
    MESH_COLLAPSE_CANDIDATE_WGSL,
    MESH_COLLAPSE_CANDIDATE_BODY
  );

  for (const [pass, variant] of [
    'claim-costs',
    'break-ties',
    'select-independent-edges'
  ].entries()) {
    const isSelection = pass === 2;
    add(
      variant,
      candidateCapacity,
      [
        candidateBinding,
        triangleBinding,
        incidenceBinding,
        bind('priorities', priorities, 'atomic'),
        ...(isSelection
          ? [atomicState, bind('representatives', representatives, 'read_write')]
          : [])
      ],
      /* wgsl */ `
${MESH_COLLAPSE_STATE_WGSL}
${MESH_COLLAPSE_PRIORITY_WGSL}
`,
      /* wgsl */ `
  let candidate = candidateBase(index);
  let cost = candidates[candidate];
  if (cost == MISSING) { return; }
  let endpoints = getEdgeEndpoints(loadTriangle(index / 3u), index % 3u);
  if (!processFootprint(endpoints.x, cost, index) ||
      !processFootprint(endpoints.y, cost, index)) { return; }
  ${
    isSelection
      ? /* wgsl */ `
  // Winners share no vertex in their closed stars, so both writes have a unique writer.
  representatives[representativesOffset + 2u * endpoints.y] = endpoints.x;
  representatives[representativesOffset + 2u * endpoints.x + 1u] = index;
  atomicAdd(&state[stateOffset + COLLAPSE_COUNT], 1u);
  atomicMax(&state[stateOffset + MAXIMUM_DISPLACEMENT], candidates[candidate + 1u]);
`
      : ''
  }
`,
      {PRIORITY_PASS: pass}
    );
  }

  add(
    'mark-vertices',
    vertexRows,
    [readState, representativeBinding, bind('flags', vertexFlags, 'read_write')],
    MESH_COLLAPSE_VALID_STATE_WGSL,
    /* wgsl */ `
  var keep = false;
  if (canPublish() && index < state[stateOffset + LIVE_VERTICES]) {
    keep = representatives[representativesOffset + 2u * index] == index;
  }
  flags[flagsOffset + index] = select(0u, 1u, keep);
`
  );

  const remappedTrianglesWgsl = /* wgsl */ `
${MESH_COLLAPSE_TRIANGLES_WGSL}
fn remapTriangle(face: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(representatives[representativesOffset + 2u * face.x],
    representatives[representativesOffset + 2u * face.y],
    representatives[representativesOffset + 2u * face.z]);
}
`;
  add(
    'mark-triangles',
    triangleRows,
    [readState, representativeBinding, triangleBinding, bind('flags', triangleFlags, 'read_write')],
    /* wgsl */ `
${MESH_COLLAPSE_VALID_STATE_WGSL}
${remappedTrianglesWgsl}
`,
    /* wgsl */ `
  var keep = false;
  if (canPublish() && index < state[stateOffset + LIVE_TRIANGLES]) {
    let face = remapTriangle(loadTriangle(index));
    keep = face.x != face.y && face.y != face.z && face.z != face.x;
  }
  flags[flagsOffset + index] = select(0u, 1u, keep);
`
  );
  nodes.push(
    ...new GPUScan({
      id: `${scratch}-scan-vertices`,
      input: vertexFlags,
      output: vertexOffsets
    }).getCommandNodes(graph)
  );
  nodes.push(
    ...new GPUScan({
      id: `${scratch}-scan-triangles`,
      input: triangleFlags,
      output: triangleOffsets
    }).getCommandNodes(graph)
  );

  if (vertexCapacity > 0) {
    add(
      'emit-vertices',
      vertexCapacity,
      [
        readState,
        representativeBinding,
        positionBinding,
        candidateBinding,
        bind('offsets', vertexOffsets),
        bind('positionsOut', output.positions, 'read_write'),
        bind('sourcesOut', output.vertexSourceRows, 'read_write'),
        bind('remapOut', output.remap, 'read_write')
      ],
      /* wgsl */ `
${MESH_COLLAPSE_VALID_STATE_WGSL}
${MESH_COLLAPSE_POSITIONS_WGSL}
${MESH_COLLAPSE_CANDIDATE_HEADER_WGSL}
`,
      /* wgsl */ `
  remapOut[remapOutOffset + index] = MISSING;
  if (!canPublish() || index >= state[stateOffset + LIVE_VERTICES]) { return; }
  let representative = representatives[representativesOffset + 2u * index];
  let compactRow = offsets[offsetsOffset + representative];
  remapOut[remapOutOffset + index] = compactRow;
  if (representative != index) { return; }
  let edgeRow = representatives[representativesOffset + 2u * index + 1u];
  var point = loadPosition(index);
  if (edgeRow != MISSING) {
    let word = candidateBase(edgeRow) + 2u;
    point = bitcast<vec3<f32>>(vec3<u32>(candidates[word], candidates[word + 1u], candidates[word + 2u]));
  }
  let word = positionsOutOffset + 3u * compactRow;
  positionsOut[word] = point.x;
  positionsOut[word + 1u] = point.y;
  positionsOut[word + 2u] = point.z;
  sourcesOut[sourcesOutOffset + compactRow] = index;
`
    );
  }
  if (triangleCapacity > 0) {
    add(
      'emit-triangles',
      triangleCapacity,
      [
        triangleBinding,
        representativeBinding,
        bind('flags', triangleFlags),
        bind('vertexOffsets', vertexOffsets),
        bind('triangleOffsets', triangleOffsets),
        bind('trianglesOut', output.triangles, 'read_write'),
        bind('sourcesOut', output.triangleSourceRows, 'read_write')
      ],
      remappedTrianglesWgsl,
      /* wgsl */ `
  if (flags[flagsOffset + index] == 0u) { return; }
  let face = remapTriangle(loadTriangle(index));
  let compactRow = triangleOffsets[triangleOffsetsOffset + index];
  let word = trianglesOutOffset + 3u * compactRow;
  trianglesOut[word] = vertexOffsets[vertexOffsetsOffset + face.x];
  trianglesOut[word + 1u] = vertexOffsets[vertexOffsetsOffset + face.y];
  trianglesOut[word + 2u] = vertexOffsets[vertexOffsetsOffset + face.z];
  sourcesOut[sourcesOutOffset + compactRow] = index;
`
    );
  }

  add(
    'totals',
    1,
    [
      writableState,
      bind('vertexFlags', vertexFlags),
      bind('vertexOffsets', vertexOffsets),
      bind('triangleFlags', triangleFlags),
      bind('triangleOffsets', triangleOffsets)
    ],
    /* wgsl */ `
${MESH_COLLAPSE_STATE_WGSL}
override LAST_VERTEX_ROW: u32;
override LAST_TRIANGLE_ROW: u32;
`,
    /* wgsl */ `
  state[stateOffset + OUTPUT_VERTICES] = vertexOffsets[vertexOffsetsOffset + LAST_VERTEX_ROW] +
    vertexFlags[vertexFlagsOffset + LAST_VERTEX_ROW];
  state[stateOffset + OUTPUT_TRIANGLES] = triangleOffsets[triangleOffsetsOffset + LAST_TRIANGLE_ROW] +
    triangleFlags[triangleFlagsOffset + LAST_TRIANGLE_ROW];
`,
    {LAST_VERTEX_ROW: vertexRows - 1, LAST_TRIANGLE_ROW: triangleRows - 1}
  );

  add(
    'publish-geometry',
    1,
    [
      readState,
      bind('verticesOut', outputStatus.vertexCount, 'read_write'),
      bind('requiredVerticesOut', outputStatus.requiredVertexCount, 'read_write'),
      bind('facesOut', outputStatus.count, 'read_write'),
      bind('requiredFacesOut', outputStatus.requiredCount, 'read_write'),
      bind('overflowOut', outputStatus.overflow, 'read_write'),
      bind('completeOut', outputStatus.complete, 'read_write')
    ],
    MESH_COLLAPSE_VALID_STATE_WGSL,
    /* wgsl */ `
  let vertices = state[stateOffset + OUTPUT_VERTICES];
  let faces = state[stateOffset + OUTPUT_TRIANGLES];
  verticesOut[verticesOutOffset] = vertices;
  requiredVerticesOut[requiredVerticesOutOffset] = vertices;
  facesOut[facesOutOffset] = faces;
  requiredFacesOut[requiredFacesOutOffset] = faces;
  overflowOut[overflowOutOffset] = 0u;
  completeOut[completeOutOffset] = select(0u, 1u, isComplete());
`
  );
  add(
    'publish-diagnostics',
    1,
    [
      readState,
      bind('candidateOverflowOut', outputStatus.candidateOverflow, 'read_write'),
      bind('inputIncompleteOut', outputStatus.inputIncomplete, 'read_write'),
      bind('invalidCountOut', outputStatus.invalidCount, 'read_write'),
      bind('approximationOut', outputStatus.approximation, 'read_write'),
      bind('collapseCountOut', outputStatus.collapseCount, 'read_write'),
      bind('errorLimitOut', outputStatus.errorLimitReached, 'read_write'),
      bind('displacementOut', output.maximumDisplacement, 'read_write')
    ],
    MESH_COLLAPSE_VALID_STATE_WGSL,
    /* wgsl */ `
  candidateOverflowOut[candidateOverflowOutOffset] = state[stateOffset + CANDIDATE_OVERFLOW];
  inputIncompleteOut[inputIncompleteOutOffset] = state[stateOffset + INPUT_INCOMPLETE];
  invalidCountOut[invalidCountOutOffset] = state[stateOffset + INVALID_COUNT] +
    state[stateOffset + INVALID_TRIANGLE_COUNT] + state[stateOffset + INVALID_LINK_COUNT];
  let collapses = state[stateOffset + COLLAPSE_COUNT];
  approximationOut[approximationOutOffset] = select(0u, 1u, collapses != 0u);
  collapseCountOut[collapseCountOutOffset] = collapses;
  errorLimitOut[errorLimitOutOffset] = state[stateOffset + ERROR_LIMIT_REACHED];
  displacementOut[displacementOutOffset] = bitcast<f32>(
    select(0x7fc00000u, state[stateOffset + MAXIMUM_DISPLACEMENT], canPublish())
  );
`
  );
  return nodes;
}
