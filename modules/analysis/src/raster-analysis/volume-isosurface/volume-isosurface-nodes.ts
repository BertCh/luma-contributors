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
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUVolumeIsosurfaceOutput} from './gpu-volume-isosurface';
import {
  VOLUME_ISOSURFACE_INTERIOR_WGSL,
  VOLUME_ISOSURFACE_TUNNEL_VERTEX_WGSL,
  VOLUME_ISOSURFACE_TUNNEL_WGSL
} from './volume-isosurface-interior-wgsl';
import {
  VOLUME_ISOSURFACE_FIELD_WGSL,
  VOLUME_ISOSURFACE_GRID_WGSL,
  VOLUME_ISOSURFACE_SETTINGS_WGSL,
  VOLUME_ISOSURFACE_TOPOLOGY_WGSL,
  VOLUME_ISOSURFACE_VERTEX_WGSL
} from './volume-isosurface-kernels';

const OPERATION = 'GPUVolumeIsosurface';

type VolumeNodeProps = {
  id: string;
  dimensions: readonly [number, number, number];
  edgeSlotCount: number;
  cellCount: number;
  resolveInterior: boolean;
  initialParameters: Float32Array;
  values: GraphDataView<'float32'>;
  validity?: GraphDataView<'uint32'>;
  parameters?: GraphDataView<'float32'>;
  output: GPUVolumeIsosurfaceOutput;
};

type VolumePassProps = VolumeNodeProps & {
  parameters: GraphDataView<'float32'>;
  cellCodes: GraphDataView<'uint32'>;
  vertexCounts: GraphDataView<'uint32'>;
  vertexPrefix: GraphDataView<'uint32'>;
  triangleCounts: GraphDataView<'uint32'>;
  trianglePrefix: GraphDataView<'uint32'>;
  firstDropped: GraphDataView<'uint32'>;
};

const VOLUME_VERTEX_LAYOUT_WGSL = /* wgsl */ `
override EDGE_SLOT_COUNT: u32;
fn getVolumeSlotStart(slot: u32) -> u32 {
  if (slot == 0u) { return 0u; }
  return vertexPrefix[vertexPrefixOffset + slot - 1u];
}
`;

const VOLUME_TUNNEL_EMIT_WGSL = /* wgsl */ `
fn appendVolumeTunnelTriangle(row: ptr<function, u32>, cellIndex: u32, vertices: vec3u) -> bool {
  if (!writeVolumeTriangle(*row, cellIndex, vertices)) { return false; }
  (*row) = (*row) + 1u;
  return true;
}

fn writeVolumeTunnelStep(
  row: ptr<function, u32>, cellIndex: u32, vertices: vec3u, bridges: vec2u, privateStart: u32
) -> bool {
  // The directed triangle is (boundary start, boundary end, opposite vertex).
  // Insert bridge vertices only on its second and third sides, preserving the boundary edge.
  if (bridges.x != VOLUME_NO_BRIDGE) {
    let after = privateStart + bridges.x;
    if (!appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.x, vertices.y))) { return false; }
    if (bridges.y != VOLUME_NO_BRIDGE) {
      let before = privateStart + bridges.y;
      return appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.z, before)) &&
        appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, before, vertices.x));
    }
    return appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.z, vertices.x));
  }
  if (bridges.y != VOLUME_NO_BRIDGE) {
    let before = privateStart + bridges.y;
    return appendVolumeTunnelTriangle(row, cellIndex, vec3u(before, vertices.x, vertices.y)) &&
      appendVolumeTunnelTriangle(row, cellIndex, vec3u(before, vertices.y, vertices.z));
  }
  return appendVolumeTunnelTriangle(row, cellIndex, vertices);
}
`;

/** Declares classify/count, the published scans, indexed emission and named publication. @internal */
export function getVolumeIsosurfaceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: VolumeNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, edgeSlotCount, cellCount, resolveInterior, output} = props;
  const {nodes, parameters} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    props.parameters ?? props.initialParameters
  );
  const vertexSlotCount = edgeSlotCount + cellCount;
  const vertexCounts = createTransientView(graph, `${id}-vertex-counts`, 'uint32', vertexSlotCount);
  const vertexPrefix = createTransientView(graph, `${id}-vertex-prefix`, 'uint32', vertexSlotCount);
  const triangleCounts = createTransientView(graph, `${id}-triangle-counts`, 'uint32', cellCount);
  const trianglePrefix = createTransientView(graph, `${id}-triangle-prefix`, 'uint32', cellCount);
  const cellCodes = createTransientView(graph, `${id}-cell-codes`, 'uint32', cellCount);
  // Word 0 tracks the first triangle dropped. In MC33, word 1 tracks the first uncertified cube.
  const firstDropped = createTransientView(
    graph,
    `${id}-first-dropped`,
    'uint32',
    resolveInterior ? 2 : 1
  );
  const passes = {
    ...props,
    parameters,
    vertexCounts,
    vertexPrefix,
    triangleCounts,
    trianglePrefix,
    cellCodes,
    firstDropped
  };
  const clearFirstDropped = () =>
    createFillNode(graph, {
      id: `${id}-clear-first-dropped`,
      operation: OPERATION,
      view: firstDropped,
      type: 'u32',
      value: '0xffffffffu'
    });
  if (resolveInterior) {
    nodes.push(clearFirstDropped());
  }
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-vertex-counts`,
      operation: OPERATION,
      view: vertexCounts,
      type: 'u32',
      value: '0u'
    }),
    createVolumeCountNode(graph, passes),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexCounts,
      output: vertexPrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-triangles`,
      input: triangleCounts,
      output: trianglePrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  );
  if (output.positions.length > 0) {
    nodes.push(createVolumeVertexNode(graph, passes));
  }
  const emitsTriangles = output.triangles.length > 0 && output.positions.length > 0;
  if (emitsTriangles) {
    if (!resolveInterior) {
      nodes.push(clearFirstDropped());
    }
    nodes.push(createVolumeTriangleNode(graph, passes));
  }
  nodes.push(...getVolumeStatusNodes(graph, passes, emitsTriangles));
  return nodes;
}

function getVolumeFieldBindings({values, validity, parameters}: VolumePassProps) {
  return [
    getWGSLKernelBinding('field', values),
    getWGSLKernelBinding('settings', parameters),
    ...(validity ? [getWGSLKernelBinding('validity', validity)] : [])
  ];
}

function getVolumeFieldDeclarations({validity}: VolumePassProps) {
  return /* wgsl */ `
${VOLUME_ISOSURFACE_GRID_WGSL}
${VOLUME_ISOSURFACE_SETTINGS_WGSL}
${VOLUME_ISOSURFACE_FIELD_WGSL}
fn isVolumeSampleUsable(sampleIndex: u32, value: f32) -> bool {
  return isFiniteValue(value)${validity ? ' && validity[validityOffset + sampleIndex] != 0u' : ''};
}
${VOLUME_ISOSURFACE_TOPOLOGY_WGSL}
`;
}

function createVolumeCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: VolumePassProps
): GPUCommandNode<Parameters> {
  const {
    id,
    dimensions,
    edgeSlotCount,
    cellCount,
    cellCodes,
    vertexCounts,
    triangleCounts,
    resolveInterior,
    firstDropped
  } = props;
  const [columns, rows, layers] = dimensions;
  return createWGSLKernelNode(graph, {
    id: `${id}-count`,
    operation: OPERATION,
    variant: 'marching-cubes-count',
    bindings: [
      ...getVolumeFieldBindings(props),
      getWGSLKernelBinding('cellCodes', cellCodes, 'read_write'),
      getWGSLKernelBinding('vertexCounts', vertexCounts, 'atomic'),
      getWGSLKernelBinding('triangleCounts', triangleCounts, 'read_write'),
      ...(resolveInterior ? [getWGSLKernelBinding('firstDropped', firstDropped, 'atomic')] : [])
    ],
    constants: {
      VOLUME_COLUMNS: columns,
      VOLUME_ROWS: rows,
      VOLUME_LAYERS: layers,
      EDGE_SLOT_COUNT: edgeSlotCount
    },
    declarations: /* wgsl */ `
${getVolumeFieldDeclarations(props)}
${resolveInterior ? VOLUME_ISOSURFACE_TUNNEL_WGSL + VOLUME_ISOSURFACE_INTERIOR_WGSL : ''}
override EDGE_SLOT_COUNT: u32;
`,
    invocationCount: cellCount,
    body: /* wgsl */ `
cellCodes[cellCodesOffset + index] = 0u;
triangleCounts[triangleCountsOffset + index] = 0u;
if (!hasValidVolumeSettings()) { return; }

let cell = getVolumeCell(index);
let isovalue = getVolumeIsovalue();
let isovalueKey = getVolumeFieldKey(isovalue);
var samples: array<f32, 8>;
var code = 0u;
${resolveInterior ? 'var topologyResolved = true;' : ''}
// contract-allow: single-invocation A cube has 8 corners.
for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
  let sampleIndex = getVolumeSampleIndex(cell + getVolumeCornerLocation(corner));
  let value = field[fieldOffset + sampleIndex];
  if (!isVolumeSampleUsable(sampleIndex, value)) { return; }
  samples[corner] = value;
  ${resolveInterior ? 'topologyResolved = topologyResolved && getVolumeFieldKey(value) != isovalueKey;' : ''}
  code |= select(0u, 1u << corner, getVolumeFieldKey(value) < isovalueKey);
}
if (code == 0u || code == 255u) {
  ${resolveInterior ? 'if (!topologyResolved) { atomicMin(&firstDropped[firstDroppedOffset + 1u], index); }' : ''}
  return;
}

// contract-allow: single-invocation A cube has 6 faces.
for (var face = 0u; face < VOLUME_FACE_COUNT; face++) {
  let corners = VOLUME_FACE_CORNERS[face];
  let first = isBelowVolumeIso(code, corners.x);
  if (first == isBelowVolumeIso(code, corners.z) &&
      first != isBelowVolumeIso(code, corners.y) && first != isBelowVolumeIso(code, corners.w)) {
    let faceSamples = vec4f(
      samples[corners.x], samples[corners.y], samples[corners.z], samples[corners.w]
    );
    if (connectFirstVolumeDiagonal(faceSamples, isovalue)) {
      code |= 1u << (VOLUME_CORNER_COUNT + face);
      // In MC33, a tie is the only determinant for which both diagonals win.
      ${resolveInterior ? 'topologyResolved = topologyResolved && !connectFirstVolumeDiagonal(faceSamples.yzwx, isovalue);' : ''}
    }
  }
}
let loops = getVolumeLoops(code);
var cursor = 0u;
var requiredTriangles = 0u;
var requiredHubs = 0u;
${
  resolveInterior
    ? /* wgsl */ `
if (topologyResolved) {
  let plan = resolveVolumeInterior(samples, isovalue, loops, code);
  code = plan.code;
  topologyResolved = plan.resolved;
}
if (!topologyResolved) { atomicMin(&firstDropped[firstDroppedOffset + 1u], index); }
let tunnel = getVolumeTunnel(loops, code);
requiredTriangles += tunnel.length + 2u * tunnel.bridgeCount;
requiredHubs += tunnel.bridgeCount;
`
    : ''
}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count) { break; }
  let length = loops.lengths[loopIndex];
  ${resolveInterior ? 'if (!usesVolumeTunnelLoop(tunnel, loopIndex)) {' : ''}
    let usesHub = getVolumeFanRoot(loops, cursor, length) == NO_VOLUME_EDGE;
    requiredTriangles += select(length - 2u, length, usesHub);
    requiredHubs += select(0u, 1u, usesHub);
  ${resolveInterior ? '}' : ''}
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let slot = getVolumeEdgeSlot(cell, loops.edges[cursor + step]);
    atomicOr(&vertexCounts[vertexCountsOffset + slot], 1u);
  }
  cursor += length;
}
cellCodes[cellCodesOffset + index] = code;
triangleCounts[triangleCountsOffset + index] = requiredTriangles;
atomicStore(&vertexCounts[vertexCountsOffset + EDGE_SLOT_COUNT + index], requiredHubs);
`
  });
}

function createVolumeVertexNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: VolumePassProps
): GPUCommandNode<Parameters> {
  const {
    id,
    dimensions,
    edgeSlotCount,
    cellCount,
    cellCodes,
    vertexPrefix,
    resolveInterior,
    output
  } = props;
  const [columns, rows, layers] = dimensions;
  return createWGSLKernelNode(graph, {
    id: `${id}-vertices`,
    operation: OPERATION,
    variant: 'marching-cubes-vertices',
    bindings: [
      ...getVolumeFieldBindings(props),
      getWGSLKernelBinding('cellCodes', cellCodes),
      getWGSLKernelBinding('vertexPrefix', vertexPrefix),
      getWGSLKernelBinding('positions', output.positions, 'read_write'),
      getWGSLKernelBinding('normals', output.normals, 'read_write')
    ],
    constants: {
      VOLUME_COLUMNS: columns,
      VOLUME_ROWS: rows,
      VOLUME_LAYERS: layers,
      EDGE_SLOT_COUNT: edgeSlotCount,
      VERTEX_CAPACITY: output.positions.length
    },
    declarations: /* wgsl */ `
${getVolumeFieldDeclarations(props)}
${VOLUME_ISOSURFACE_VERTEX_WGSL}
${resolveInterior ? VOLUME_ISOSURFACE_TUNNEL_WGSL + VOLUME_ISOSURFACE_TUNNEL_VERTEX_WGSL : ''}
${VOLUME_VERTEX_LAYOUT_WGSL}
override VERTEX_CAPACITY: u32;

fn writeVolumeVertex(row: u32, position: vec3f, normal: vec3f) {
  let word = 3u * row;
  positions[positionsOffset + word] = position.x;
  positions[positionsOffset + word + 1u] = position.y;
  positions[positionsOffset + word + 2u] = position.z;
  normals[normalsOffset + word] = normal.x;
  normals[normalsOffset + word + 1u] = normal.y;
  normals[normalsOffset + word + 2u] = normal.z;
}
`,
    invocationCount: edgeSlotCount + cellCount,
    body: /* wgsl */ `
let first = getVolumeSlotStart(index);
let end = vertexPrefix[vertexPrefixOffset + index];
if (first == end || first >= VERTEX_CAPACITY) { return; }
if (index < EDGE_SLOT_COUNT) {
  let lower = getVolumeLocation(index / 3u, VOLUME_COLUMNS, VOLUME_ROWS);
  let axis = index % 3u;
  let vertex = getVolumeEdgeVertex(lower, axis);
  writeVolumeVertex(first, vertex.position, vertex.normal);
  return;
}
let cellIndex = index - EDGE_SLOT_COUNT;
let cell = getVolumeCell(cellIndex);
let code = cellCodes[cellCodesOffset + cellIndex];
let loops = getVolumeLoops(code);
var cursor = 0u;
var outputRow = first;
${
  resolveInterior
    ? /* wgsl */ `
let tunnel = getVolumeTunnel(loops, code);
if (tunnel.bridgeCount != 0u) {
  var samples: array<f32, 8>;
  // contract-allow: single-invocation A cube has eight corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    samples[corner] = field[fieldOffset + getVolumeSampleIndex(cell + getVolumeCornerLocation(corner))];
  }
  // contract-allow: single-invocation A cube has at most 12 tunnel bridges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= tunnel.length || outputRow >= VERTEX_CAPACITY) { break; }
    if (tunnel.bridgeRows[step] != VOLUME_NO_BRIDGE) {
      let vertex = getVolumeTunnelVertex(cell, samples, tunnel.edges[step]);
      writeVolumeVertex(outputRow, vertex.position, vertex.normal);
      outputRow++;
    }
  }
}
`
    : ''
}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count || outputRow >= VERTEX_CAPACITY) { break; }
  let length = loops.lengths[loopIndex];
  if (${resolveInterior ? '!usesVolumeTunnelLoop(tunnel, loopIndex) && ' : ''}getVolumeFanRoot(loops, cursor, length) == NO_VOLUME_EDGE) {
    let vertex = getVolumeHubVertex(cell, loops, cursor, length);
    writeVolumeVertex(outputRow, vertex.position, vertex.normal);
    outputRow++;
  }
  cursor += length;
}
`
  });
}

function createVolumeTriangleNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    dimensions,
    edgeSlotCount,
    cellCount,
    cellCodes,
    vertexPrefix,
    trianglePrefix,
    firstDropped,
    resolveInterior,
    output
  }: VolumePassProps
): GPUCommandNode<Parameters> {
  const [columns, rows] = dimensions;
  return createWGSLKernelNode(graph, {
    id: `${id}-triangles`,
    operation: OPERATION,
    variant: 'marching-cubes-triangles',
    bindings: [
      getWGSLKernelBinding('cellCodes', cellCodes),
      getWGSLKernelBinding('vertexPrefix', vertexPrefix),
      getWGSLKernelBinding('trianglePrefix', trianglePrefix),
      getWGSLKernelBinding('triangles', output.triangles, 'read_write'),
      getWGSLKernelBinding('sourceCellRows', output.sourceCellRows, 'read_write'),
      getWGSLKernelBinding('firstDropped', firstDropped, 'atomic')
    ],
    constants: {
      VOLUME_COLUMNS: columns,
      VOLUME_ROWS: rows,
      EDGE_SLOT_COUNT: edgeSlotCount,
      TRIANGLE_CAPACITY: output.triangles.length,
      VERTEX_CAPACITY: output.positions.length
    },
    declarations: /* wgsl */ `
${VOLUME_ISOSURFACE_GRID_WGSL}
${VOLUME_ISOSURFACE_TOPOLOGY_WGSL}
${resolveInterior ? VOLUME_ISOSURFACE_TUNNEL_WGSL : ''}
${VOLUME_VERTEX_LAYOUT_WGSL}
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;

fn writeVolumeTriangle(row: u32, cellIndex: u32, indices: vec3u) -> bool {
  if (row >= TRIANGLE_CAPACITY) { return false; }
  if (any(indices >= vec3u(VERTEX_CAPACITY))) {
    atomicMin(&firstDropped[firstDroppedOffset], row);
    return false;
  }
  let word = 3u * row;
  triangles[trianglesOffset + word] = indices.x;
  triangles[trianglesOffset + word + 1u] = indices.y;
  triangles[trianglesOffset + word + 2u] = indices.z;
  sourceCellRows[sourceCellRowsOffset + row] = cellIndex;
  return true;
}
fn getVolumeCubeVertex(cell: vec3u, edge: u32) -> u32 {
  return getVolumeSlotStart(getVolumeEdgeSlot(cell, edge));
}
${resolveInterior ? VOLUME_TUNNEL_EMIT_WGSL : ''}
`,
    invocationCount: cellCount,
    body: /* wgsl */ `
let code = cellCodes[cellCodesOffset + index];
if (code == 0u) { return; }
var outputRow = 0u;
if (index > 0u) { outputRow = trianglePrefix[trianglePrefixOffset + index - 1u]; }
if (outputRow >= TRIANGLE_CAPACITY) { return; }

let cell = getVolumeCell(index);
let loops = getVolumeLoops(code);
var hubRow = getVolumeSlotStart(EDGE_SLOT_COUNT + index);
var cursor = 0u;
${
  resolveInterior
    ? /* wgsl */ `
let tunnel = getVolumeTunnel(loops, code);
// contract-allow: single-invocation A cube tunnel has at most 12 strip steps.
for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
  if (step >= tunnel.length) { break; }
  let following = (step + 1u) % tunnel.length;
  let before = tunnel.edges[step];
  let after = tunnel.edges[following];
  let advancesFirst = (tunnel.moves & (1u << step)) != 0u;
  let boundaryStart = getVolumeCubeVertex(cell, select(after.y, before.x, advancesFirst));
  let boundaryEnd = getVolumeCubeVertex(cell, select(before.y, after.x, advancesFirst));
  let opposite = getVolumeCubeVertex(cell, select(before.x, before.y, advancesFirst));
  let afterBoundary = select(tunnel.bridgeRows[step], tunnel.bridgeRows[following], advancesFirst);
  let beforeBoundary = select(tunnel.bridgeRows[following], tunnel.bridgeRows[step], advancesFirst);
  if (!writeVolumeTunnelStep(&outputRow, index, vec3u(boundaryStart, boundaryEnd, opposite),
    vec2u(afterBoundary, beforeBoundary), hubRow)) { return; }
}
hubRow += tunnel.bridgeCount;
`
    : ''
}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count) { break; }
  let length = loops.lengths[loopIndex];
  ${
    resolveInterior
      ? /* wgsl */ `
  if (usesVolumeTunnelLoop(tunnel, loopIndex)) {
    cursor += length;
    continue;
  }
  `
      : ''
  }
  let root = getVolumeFanRoot(loops, cursor, length);
  let usesHub = root == NO_VOLUME_EDGE;
  let first = select(root, 0u, usesHub);
  let anchor = select(getVolumeCubeVertex(cell, loops.edges[cursor + first]), hubRow, usesHub);
  let triangleCount = select(length - 2u, length, usesHub);
  // contract-allow: single-invocation A cube emits at most 12 triangles.
  for (var triangle = 0u; triangle < VOLUME_EDGE_COUNT; triangle++) {
    if (triangle >= triangleCount) { break; }
    let step = first + triangle + select(1u, 0u, usesHub);
    let second = getVolumeCubeVertex(cell, loops.edges[cursor + step % length]);
    let third = getVolumeCubeVertex(cell, loops.edges[cursor + (step + 1u) % length]);
    if (!writeVolumeTriangle(outputRow, index, vec3u(anchor, second, third))) { return; }
    outputRow++;
  }
  hubRow += select(0u, 1u, usesHub);
  cursor += length;
}
`
  });
}

function getVolumeStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    dimensions,
    cellCount,
    edgeSlotCount,
    firstDropped,
    parameters,
    vertexPrefix,
    trianglePrefix,
    resolveInterior,
    output
  }: VolumePassProps,
  emitsTriangles: boolean
): GPUCommandNode<Parameters>[] {
  const [columns, rows, layers] = dimensions;
  const {status} = output;
  const vertexCapacity = output.positions.length;
  const triangleCapacity = output.triangles.length;
  const lastVertexSlot = edgeSlotCount + cellCount - 1;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-vertex-status`,
      operation: OPERATION,
      variant: 'marching-cubes-vertex-status',
      bindings: [
        getWGSLKernelBinding('vertexPrefix', vertexPrefix),
        getWGSLKernelBinding('written', status.vertexCount, 'read_write'),
        getWGSLKernelBinding('required', status.requiredVertexCount, 'read_write')
      ],
      invocationCount: 1,
      declarations: 'override LAST_VERTEX_SLOT: u32;\noverride VERTEX_CAPACITY: u32;',
      constants: {LAST_VERTEX_SLOT: lastVertexSlot, VERTEX_CAPACITY: vertexCapacity},
      body: /* wgsl */ `
let total = vertexPrefix[vertexPrefixOffset + LAST_VERTEX_SLOT];
required[requiredOffset] = total;
written[writtenOffset] = min(total, VERTEX_CAPACITY);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-triangle-status`,
      operation: OPERATION,
      variant: 'marching-cubes-triangle-status',
      bindings: [
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('vertexPrefix', vertexPrefix),
        getWGSLKernelBinding('trianglePrefix', trianglePrefix),
        ...(emitsTriangles || resolveInterior
          ? [getWGSLKernelBinding('firstDropped', firstDropped)]
          : []),
        getWGSLKernelBinding('written', status.count, 'read_write'),
        getWGSLKernelBinding('required', status.requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      // contract-allow: single-invocation Live affine bounds use at most 19 words per exact term on each of 3 axes.
      invocationCount: 1,
      declarations: /* wgsl */ `
${VOLUME_ISOSURFACE_GRID_WGSL}
${VOLUME_ISOSURFACE_SETTINGS_WGSL}
override LAST_VERTEX_SLOT: u32;
override LAST_CELL: u32;
override VERTEX_CAPACITY: u32;
${emitsTriangles ? 'override TRIANGLE_CAPACITY: u32;' : ''}
`,
      constants: {
        VOLUME_COLUMNS: columns,
        VOLUME_ROWS: rows,
        VOLUME_LAYERS: layers,
        LAST_VERTEX_SLOT: lastVertexSlot,
        LAST_CELL: cellCount - 1,
        VERTEX_CAPACITY: vertexCapacity,
        ...(emitsTriangles ? {TRIANGLE_CAPACITY: triangleCapacity} : {})
      },
      body: /* wgsl */ `
let total = trianglePrefix[trianglePrefixOffset + LAST_CELL];
let kept = ${emitsTriangles ? 'min(min(total, TRIANGLE_CAPACITY), firstDropped[firstDroppedOffset])' : '0u'};
let drops = kept < total || vertexPrefix[vertexPrefixOffset + LAST_VERTEX_SLOT] > VERTEX_CAPACITY;
required[requiredOffset] = total;
written[writtenOffset] = kept;
overflow[overflowOffset] = select(0u, 1u, drops);
complete[completeOffset] = select(0u, 1u, !drops && hasValidVolumeSettings()${resolveInterior ? ' && firstDropped[firstDroppedOffset + 1u] == 0xffffffffu' : ''});
`
    })
  ];
}
