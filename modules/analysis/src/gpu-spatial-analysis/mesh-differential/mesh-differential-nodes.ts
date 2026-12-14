// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSortedEdgeOffsets} from '../../analysis-core/kernels/sorted-edge-offsets';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUMeshDifferentialOperatorsProps} from './gpu-mesh-differential-operators';
import {
  MESH_BUILD_GEOMETRY_WGSL,
  MESH_FACE_READ_WGSL,
  MESH_FACE_WORD_COUNT,
  MESH_FIELD_DIVERGENCE_WGSL,
  MESH_FIELD_GRADIENT_WGSL,
  MESH_TRIANGLE_WGSL
} from './mesh-differential-kernels';
import {
  getMeshDifferentialEntryCapacity,
  MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES
} from './mesh-differential-parameters';

/** @internal Shared workload label and assembly status layout. */
export const MESH_OPERATION = 'GPUMeshDifferentialOperators';
export const MESH_ASSEMBLY_STATUS_WGSL = /* wgsl */ `
const INVALID_TRIANGLES: u32 = 0u;
const INCIDENT_LIMIT_EXCEEDED: u32 = 1u;
const STIFFNESS_UNSUPPORTED: u32 = 2u;
`;

export type MeshDifferentialAssembly = {
  geometry: GraphDataView<'float32'>;
  sortedElements: GraphDataView<'uint32'>;
  incidences: GraphDataView<'uint32'>;
  entryRows: GraphDataView<'uint32'>;
  diagnostics: GraphDataView<'uint32'>;
};

/** @internal Assemble one canonical CSR entry per vertex pair and index the diagonal incidences. */
export function buildMeshDifferentialNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  props: GPUMeshDifferentialOperatorsProps
): MeshDifferentialAssembly {
  const {positions, triangles, vertexValues, faceVectors, output} = props;
  const vertexCount = positions.length;
  const triangleCount = triangles.length;
  const faceElementCount = triangleCount * 9;
  const capacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
  const invalidKey = vertexCount * vertexCount;
  const diagnostics = createTransientView(graph, `${id}-diagnostics`, 'uint32', 3);
  const geometry = createTransientView(
    graph,
    `${id}-geometry`,
    'float32',
    triangleCount * MESH_FACE_WORD_COUNT
  );
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const keys = words('keys', capacity);
  const elementIds = words('element-ids', capacity);
  const sortedKeys = words('sorted-keys', capacity);
  const sortedElements = words('sorted-elements', capacity);
  const headFlags = words('head-flags', capacity);
  const headOffsets = words('head-offsets', capacity);
  const entryRows = words('entry-rows', capacity);
  const entryColumns = words('entry-columns', capacity);
  const entryValues = createTransientView(graph, `${id}-entry-values`, 'float32', capacity);
  const incidences = words('incidences', 2 * vertexCount);
  const topology = /* wgsl */ `
const VERTEX_COUNT: u32 = ${vertexCount}u;
const FACE_ELEMENT_COUNT: u32 = ${faceElementCount}u;
const INVALID_KEY: u32 = ${invalidKey}u;
const MAXIMUM_INCIDENT_TRIANGLES: u32 = ${MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES}u;
`;

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-diagnostics`,
      operation: MESH_OPERATION,
      view: diagnostics,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-face-geometry`,
      operation: MESH_OPERATION,
      invocationCount: triangleCount,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'triangles', view: triangles, type: 'u32', access: 'read'},
        {name: 'geometry', view: geometry, type: 'f32', access: 'read_write'},
        {name: 'diagnostics', view: diagnostics, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: topology + MESH_ASSEMBLY_STATUS_WGSL + MESH_BUILD_GEOMETRY_WGSL,
      body: /* wgsl */ `
  let face = getFaceGeometry(readTriangle(index));
  let first = geometryOffset + ${MESH_FACE_WORD_COUNT}u * index;
  geometry[first] = face.basisOne.x;
  geometry[first + 1u] = face.basisOne.y;
  geometry[first + 2u] = face.basisOne.z;
  geometry[first + 3u] = face.area;
  geometry[first + 4u] = face.basisTwo.x;
  geometry[first + 5u] = face.basisTwo.y;
  geometry[first + 6u] = face.basisTwo.z;
  geometry[first + 7u] = 0.0;
  if (face.area == 0.0) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_TRIANGLES], 1u);
  } else if (!face.stiffnessSupported) {
    atomicStore(&diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED], 1u);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-element-keys`,
      operation: MESH_OPERATION,
      invocationCount: capacity,
      bindings: [
        {name: 'triangles', view: triangles, type: 'u32', access: 'read'},
        {name: 'geometry', view: geometry, type: 'f32', access: 'read'},
        {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
        {name: 'elementIds', view: elementIds, type: 'u32', access: 'read_write'}
      ],
      declarations: topology + MESH_TRIANGLE_WGSL + MESH_FACE_READ_WGSL,
      body: /* wgsl */ `
  var key = INVALID_KEY;
  if (index >= FACE_ELEMENT_COUNT) {
    let vertex = index - FACE_ELEMENT_COUNT;
    key = vertex * VERTEX_COUNT + vertex;
  } else {
    let face = index / 9u;
    let element = index % 9u;
    if (readArea(face) > 0.0) {
      let corners = readTriangle(face);
      key = corners[element / 3u] * VERTEX_COUNT + corners[element % 3u];
    }
  }
  keys[keysOffset + index] = key;
  elementIds[elementIdsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort-elements`,
      keys,
      values: elementIds,
      outputKeys: sortedKeys,
      outputValues: sortedElements,
      keyBits: getSortKeyBits(invalidKey)
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-mark-runs`,
      operation: MESH_OPERATION,
      invocationCount: capacity,
      bindings: [
        {name: 'sortedKeys', view: sortedKeys, type: 'u32', access: 'read'},
        {name: 'headFlags', view: headFlags, type: 'u32', access: 'read_write'}
      ],
      declarations: topology,
      body: /* wgsl */ `
  let key = sortedKeys[sortedKeysOffset + index];
  var beginsRun = key < INVALID_KEY;
  if (index > 0u) {
    beginsRun = beginsRun && key != sortedKeys[sortedKeysOffset + index - 1u];
  }
  headFlags[headFlagsOffset + index] = u32(beginsRun);`
    }),
    ...new GPUScan({
      id: `${id}-scan-runs`,
      input: headFlags,
      output: headOffsets,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-entries`,
      operation: MESH_OPERATION,
      invocationCount: capacity,
      bindings: [
        {name: 'entryRows', view: entryRows, type: 'u32', access: 'read_write'},
        {name: 'entryColumns', view: entryColumns, type: 'u32', access: 'read_write'},
        {name: 'entryValues', view: entryValues, type: 'f32', access: 'read_write'}
      ],
      declarations: topology,
      body: /* wgsl */ `
  entryRows[entryRowsOffset + index] = VERTEX_COUNT;
  entryColumns[entryColumnsOffset + index] = 0u;
  entryValues[entryValuesOffset + index] = 0.0;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-assemble-stiffness`,
      operation: MESH_OPERATION,
      invocationCount: capacity,
      bindings: [
        {name: 'sortedKeys', view: sortedKeys, type: 'u32', access: 'read'},
        {name: 'sortedElements', view: sortedElements, type: 'u32', access: 'read'},
        {name: 'geometry', view: geometry, type: 'f32', access: 'read'},
        {name: 'headOffsets', view: headOffsets, type: 'u32', access: 'read'},
        {name: 'entryRows', view: entryRows, type: 'u32', access: 'read_write'},
        {name: 'entryColumns', view: entryColumns, type: 'u32', access: 'read_write'},
        {name: 'entryValues', view: entryValues, type: 'f32', access: 'read_write'},
        {name: 'diagnostics', view: diagnostics, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: topology + MESH_FACE_READ_WGSL + MESH_ASSEMBLY_STATUS_WGSL,
      body: /* wgsl */ `
  let key = sortedKeys[sortedKeysOffset + index];
  if (key == INVALID_KEY) { return; }
  if (index > 0u) {
    if (sortedKeys[sortedKeysOffset + index - 1u] == key) { return; }
  }
  var stiffness = 0.0;
  var lostDiagonal = false;
  let diagonal = key / VERTEX_COUNT == key % VERTEX_COUNT;
  // All runs are bounded by their diagonal incidence count, certified in the mass pass.
  for (var incidence = 0u; incidence <= MAXIMUM_INCIDENT_TRIANGLES; incidence++) {
    let slot = index + incidence;
    if (slot >= INVOCATION_COUNT) { break; }
    if (sortedKeys[sortedKeysOffset + slot] != key) { break; }
    let element = sortedElements[sortedElementsOffset + slot];
    if (element >= FACE_ELEMENT_COUNT) { break; }
    let face = element / 9u;
    let cornerPair = element % 9u;
    // Piecewise-linear FEM stiffness: area * grad(lambda_row) dot grad(lambda_column).
    // This equals minus one half of the opposite cotangent off the diagonal.
    let contribution = readArea(face) * dot(
      readBasis(face, cornerPair / 3u), readBasis(face, cornerPair % 3u)
    );
    let sum = stiffness + contribution;
    if (diagonal && stiffness > 0.0 && contribution > 0.0) {
      let sumBits = bitcast<u32>(sum);
      lostDiagonal = lostDiagonal || sumBits == bitcast<u32>(max(stiffness, contribution));
    }
    stiffness = sum;
  }
  if (lostDiagonal) {
    atomicStore(&diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED], 1u);
  }
  let destination = headOffsets[headOffsetsOffset + index];
  entryRows[entryRowsOffset + destination] = key / VERTEX_COUNT;
  entryColumns[entryColumnsOffset + destination] = key % VERTEX_COUNT;
  entryValues[entryValuesOffset + destination] = stiffness;`
    }),
    ...createSortedEdgeOffsets({
      id: `${id}-csr`,
      rowIndices: entryRows,
      columnIndices: entryColumns,
      values: entryValues,
      rows: vertexCount,
      rowOffsets: output.laplacian.rowOffsets,
      outputColumnIndices: output.laplacian.columnIndices,
      outputValues: output.laplacian.values
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-assemble-mass`,
      operation: MESH_OPERATION,
      invocationCount: vertexCount,
      bindings: [
        {name: 'sortedKeys', view: sortedKeys, type: 'u32', access: 'read'},
        {name: 'sortedElements', view: sortedElements, type: 'u32', access: 'read'},
        {name: 'geometry', view: geometry, type: 'f32', access: 'read'},
        {name: 'diagnostics', view: diagnostics, type: 'atomic<u32>', access: 'read_write'},
        {name: 'incidences', view: incidences, type: 'u32', access: 'read_write'},
        {name: 'mass', view: output.mass, type: 'f32', access: 'read_write'}
      ],
      declarations:
        topology +
        MESH_ASSEMBLY_STATUS_WGSL +
        MESH_FACE_READ_WGSL +
        getBinarySearchWGSL('sortedKeys'),
      body: /* wgsl */ `
  let diagonalKey = index * VERTEX_COUNT + index;
  let first = lowerBoundSortedKeys(0u, ${capacity}u, diagonalKey);
  let end = upperBoundSortedKeys(first, ${capacity}u, diagonalKey);
  // The stable sort places the one explicit diagonal after all its face incidence entries.
  let faceCount = end - first - 1u;
  if (faceCount > MAXIMUM_INCIDENT_TRIANGLES) {
    atomicStore(&diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED], 1u);
  }
  let boundedCount = min(faceCount, MAXIMUM_INCIDENT_TRIANGLES);
  incidences[incidencesOffset + 2u * index] = first;
  incidences[incidencesOffset + 2u * index + 1u] = boundedCount;
  var meshMass = 0.0;
  for (var incidence = 0u; incidence < MAXIMUM_INCIDENT_TRIANGLES; incidence++) {
    if (incidence >= boundedCount) { break; }
    let face = sortedElements[sortedElementsOffset + first + incidence] / 9u;
    meshMass += readArea(face) / 3.0;
  }
  mass[massOffset + index] = meshMass;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-assembly-status`,
      operation: MESH_OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read'},
        {name: 'code', view: output.status.code, type: 'u32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'}
      ],
      declarations: MESH_ASSEMBLY_STATUS_WGSL,
      body: /* wgsl */ `
  let invalid = diagnostics[diagnosticsOffset + INVALID_TRIANGLES];
  let exceeded = diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED];
  let numericallyUnsupported = diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u;
  code[codeOffset] = select(select(0u, 2u, numericallyUnsupported), 1u, exceeded != 0u);
  complete[completeOffset] = u32(invalid == 0u && exceeded == 0u && !numericallyUnsupported);
  invalidCount[invalidCountOffset] = invalid;`
    })
  );

  if (vertexValues && output.gradient) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-gradient`,
        operation: MESH_OPERATION,
        invocationCount: triangleCount,
        bindings: [
          {name: 'triangles', view: triangles, type: 'u32', access: 'read'},
          {name: 'geometry', view: geometry, type: 'f32', access: 'read'},
          {name: 'vertexValues', view: vertexValues, type: 'f32', access: 'read'},
          {name: 'gradient', view: output.gradient, type: 'f32', access: 'read_write'}
        ],
        declarations: MESH_FIELD_GRADIENT_WGSL,
        body: /* wgsl */ `
  let value = getGradient(index);
  let result = select(vec3f(getNaN()), value, finiteVector(value));
  let first = gradientOffset + 3u * index;
  gradient[first] = result.x;
  gradient[first + 1u] = result.y;
  gradient[first + 2u] = result.z;`
      })
    );
  }

  const assembly = {geometry, sortedElements, incidences, entryRows, diagnostics};
  if (faceVectors && output.divergence) {
    nodes.push(
      buildMeshDivergenceNode(graph, {
        id: `${id}-divergence`,
        vertexCount,
        faceElementCount,
        assembly,
        faceVectors,
        mass: output.mass,
        result: output.divergence
      })
    );
  }
  return assembly;
}

/** @internal Apply the integrated adjoint, or its negative mass-normalized divergence. */
export function buildMeshDivergenceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    vertexCount: number;
    faceElementCount: number;
    assembly: MeshDifferentialAssembly;
    faceVectors: GraphDataView<'float32x3'>;
    mass?: GraphDataView<'float32'>;
    result: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const {id, vertexCount, faceElementCount, assembly, faceVectors, mass, result} = props;
  return createWGSLKernelNode(graph, {
    id,
    operation: MESH_OPERATION,
    invocationCount: vertexCount,
    bindings: [
      {name: 'geometry', view: assembly.geometry, type: 'f32', access: 'read'},
      {name: 'sortedElements', view: assembly.sortedElements, type: 'u32', access: 'read'},
      {name: 'incidences', view: assembly.incidences, type: 'u32', access: 'read'},
      {name: 'faceField', view: faceVectors, type: 'f32', access: 'read'},
      {name: 'diagnostics', view: assembly.diagnostics, type: 'u32', access: 'read'},
      ...(mass ? [{name: 'mass', view: mass, type: 'f32', access: 'read'} as const] : []),
      {name: 'result', view: result, type: 'f32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
const FACE_ELEMENT_COUNT: u32 = ${faceElementCount}u;
const MAXIMUM_INCIDENT_TRIANGLES: u32 = ${MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES}u;
${MESH_ASSEMBLY_STATUS_WGSL}
${MESH_FIELD_DIVERGENCE_WGSL}`,
    body: /* wgsl */ `
  var value = ${mass ? 'getNaN()' : '0.0'};
  if (diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] == 0u) {
    ${
      mass
        ? /* wgsl */ `
    let vertexMass = mass[massOffset + index];
    if (vertexMass > 0.0) {
      let divergence = -getIntegratedGradientAdjoint(index) / vertexMass;
      if (isFiniteValue(divergence)) { value = divergence; }
    }`
        : 'value = getIntegratedGradientAdjoint(index);'
    }
  }
  result[resultOffset + index] = value;`
  });
}
