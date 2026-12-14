// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTerrainAdaptiveMeshOutput} from './gpu-terrain-adaptive-mesh';
import {
  TERRAIN_MESH_ERROR_WGSL,
  TERRAIN_MESH_PROJECTION_WGSL,
  TERRAIN_MESH_TRIANGLE_WGSL
} from './terrain-adaptive-mesh-kernels';
import {
  TERRAIN_ADAPTIVE_MESH_OPERATION,
  TERRAIN_ADAPTIVE_MESH_STATUS_WORDS,
  TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX,
  getTerrainAdaptiveMeshAffineWords
} from './terrain-adaptive-mesh-parameters';

type TerrainMeshPlan = {
  id: string;
  sampleCount: number;
  triangleSlots: number;
  splitLevelCount: number;
  width: number;
  sampleOffset: number;
  affine: readonly number[];
  elevation: GraphDataView<'float32'>;
  validity?: GraphDataView<'uint32'>;
  noDataValue?: number;
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainAdaptiveMeshOutput;
};

export function getTerrainAdaptiveMeshNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TerrainMeshPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    sampleCount,
    triangleSlots,
    splitLevelCount,
    width,
    sampleOffset,
    affine,
    elevation,
    validity,
    noDataValue,
    parameters,
    output
  } = plan;
  const operation = TERRAIN_ADAPTIVE_MESH_OPERATION;
  const nodes: GPUCommandNode<Parameters>[] = [];
  function scratch(name: string, length: number) {
    return createTransientView(graph, `${id}-${name}`, 'uint32', length);
  }
  function add(name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) {
    nodes.push(createWGSLKernelNode(graph, {...props, id: `${id}-${name}`, operation}));
  }

  const errors = scratch('midpoint-errors', sampleCount);
  const usedVertices = scratch('used-vertices', sampleCount);
  const vertexOffsets = scratch('vertex-offsets', sampleCount);
  const selectedTriangles = scratch('selected-triangles', triangleSlots);
  const triangleOffsets = scratch('triangle-offsets', triangleSlots);
  const invalidSamples = scratch('invalid-samples', sampleCount);
  const invalidCount = scratch('invalid-count', 1);
  // The run state stores the input tolerance (or refusal sentinel) and the projected winding failure.
  const runState = scratch('run-state', 2);
  const coordinates = scratch('rounded-coordinates', sampleCount * 2);
  const flipWinding = Number(affine[0] * affine[4] - affine[1] * affine[3] < 0);
  const statusWords = TERRAIN_ADAPTIVE_MESH_STATUS_WORDS;
  const summary = scratch('summary', statusWords.length);
  const levelSizes = Array.from({length: splitLevelCount + 1}, (_, level) => 2 ** (level + 1));
  const errorGate =
    splitLevelCount > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-error-gate`,
          operation,
          shapes: levelSizes.slice(0, -1).map(length => [length])
        })
      : undefined;

  const hasSentinel = noDataValue !== undefined && !Number.isNaN(noDataValue);
  const sentinelBits = new Uint32Array(new Float32Array([noDataValue ?? NaN]).buffer)[0];
  // Read as raw uint32 so classification preserves binary32 subnormals and no-data bit patterns.
  add('classify-samples', {
    invocationCount: sampleCount,
    bindings: [
      {name: 'elevation', view: elevation, type: 'u32', access: 'read'},
      ...(validity ? [{name: 'mask', view: validity, type: 'u32', access: 'read'} as const] : []),
      {name: 'invalidSamples', view: invalidSamples, type: 'u32', access: 'read_write'},
      {name: 'errors', view: errors, type: 'u32', access: 'read_write'},
      {name: 'usedVertices', view: usedVertices, type: 'u32', access: 'read_write'}
    ],
    ...(hasSentinel
      ? {declarations: 'override NO_DATA: u32;', constants: {NO_DATA: sentinelBits}}
      : {}),
    body: /* wgsl */ `
let bits = elevation[elevationOffset + index];
let magnitude = bits & 0x7fffffffu;
let missing = magnitude >= 0x7f800000u${validity ? ' || mask[maskOffset + index] == 0u' : ''}${hasSentinel ? ' || bits == NO_DATA || (magnitude == 0u && (NO_DATA & 0x7fffffffu) == 0u)' : ''};
invalidSamples[invalidSamplesOffset + index] = u32(missing);
errors[errorsOffset + index] = 0u;
usedVertices[usedVerticesOffset + index] = 0u;`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-reduce-invalid`,
      input: invalidSamples,
      output: invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  const affineWords = Array.from(getTerrainAdaptiveMeshAffineWords(affine));
  const affineConstants = Object.fromEntries(
    affineWords.map((word, index) => [`AFFINE_${index}`, word])
  );
  add('initialize-selection', {
    invocationCount: 1,
    bindings: [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read'},
      {name: 'runState', view: runState, type: 'u32', access: 'read_write'},
      {name: 'selected', view: selectedTriangles, type: 'u32', access: 'read_write'},
      ...(errorGate ? [errorGate.binding] : [])
    ],
    declarations: Object.keys(affineConstants)
      .map(name => `override ${name}: u32;`)
      .join('\n'),
    constants: affineConstants,
    body: /* wgsl */ `
let maxErrorBits = parameters[parametersOffset + ${TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX}u];
let magnitude = maxErrorBits & 0x7fffffffu;
let goodTolerance = magnitude < 0x7f800000u && (maxErrorBits == magnitude || magnitude == 0u);
let valid = goodTolerance && invalidCount[invalidCountOffset] == 0u &&
  ${affineWords.map((_, index) => `parameters[parametersOffset + ${index}u] == AFFINE_${index}`).join(' &&\n  ')};
// The reserved heap slots stay zero. The two roots start active on a usable tile.
selected[selectedOffset] = 0u;
selected[selectedOffset + 1u] = 0u;
selected[selectedOffset + 2u] = u32(valid);
selected[selectedOffset + 3u] = u32(valid);
runState[runStateOffset] = select(0xffffffffu, magnitude, valid);
runState[runStateOffset + 1u] = 0u;
${errorGate ? `${errorGate.armWGSL}\nif (!valid) { ${errorGate.disarmWGSL} }` : ''}`
  });

  // Each shared hypotenuse has one midpoint and two incident triangles at most. Their atomic
  // maximum chooses one split decision for the diamond. Child midpoints were finished in the
  // preceding pass and their bounds are part of both parents' conservative surface estimates.
  for (let level = splitLevelCount - 1; level >= 0; level -= 1) {
    const levelSize = levelSizes[level];
    add(`error-level-${level}`, {
      ...errorGate?.getGate(level),
      invocationCount: levelSize,
      bindings: [
        {name: 'elevation', view: elevation, type: 'u32', access: 'read'},
        {name: 'errors', view: errors, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${TERRAIN_MESH_TRIANGLE_WGSL}${TERRAIN_MESH_ERROR_WGSL}
override LEVEL_START: u32;
override HAS_CHILD_ERRORS: u32;`,
      constants: {
        GRID_WIDTH: width,
        LEVEL_START: levelSize,
        HAS_CHILD_ERRORS: Number(level + 1 < splitLevelCount)
      },
      body: /* wgsl */ `
let triangle = getTriangle(LEVEL_START + index);
let midpoint = getSampleRow((triangle.first + triangle.second) / 2u);
let localError = getMidpointError(elevation[elevationOffset + getSampleRow(triangle.first)],
  elevation[elevationOffset + getSampleRow(triangle.second)], elevation[elevationOffset + midpoint]);
var childError = 0u;
if (HAS_CHILD_ERRORS != 0u) {
  let leftMidpoint = getSampleRow((triangle.first + triangle.apex) / 2u);
  let rightMidpoint = getSampleRow((triangle.second + triangle.apex) / 2u);
  childError = max(atomicLoad(&errors[errorsOffset + leftMidpoint]), atomicLoad(&errors[errorsOffset + rightMidpoint]));
}
atomicMax(&errors[errorsOffset + midpoint], addErrorBounds(localError, childError));`
    });
  }

  // Top-down activation writes one exact leaf flag per candidate and marks the vertices. Raw
  // vertex flags use atomic stores because several selected leaves can reference one vertex.
  for (const [level, levelSize] of levelSizes.entries()) {
    add(`count-level-${level}`, {
      invocationCount: levelSize,
      bindings: [
        {name: 'selected', view: selectedTriangles, type: 'u32', access: 'read_write'},
        {name: 'errors', view: errors, type: 'u32', access: 'read'},
        {name: 'runState', view: runState, type: 'u32', access: 'read'},
        {name: 'usedVertices', view: usedVertices, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${TERRAIN_MESH_TRIANGLE_WGSL}
override LEVEL_START: u32;
override CAN_SPLIT: u32;`,
      constants: {
        GRID_WIDTH: width,
        LEVEL_START: levelSize,
        CAN_SPLIT: Number(level < splitLevelCount)
      },
      body: /* wgsl */ `
let node = LEVEL_START + index;
let activeTriangle = selected[selectedOffset + node] != 0u;
var split = false;
if (CAN_SPLIT != 0u) {
  if (activeTriangle) {
    let triangle = getTriangle(node);
    let midpoint = getSampleRow((triangle.first + triangle.second) / 2u);
    split = errors[errorsOffset + midpoint] > runState[runStateOffset];
  }
  selected[selectedOffset + 2u * node] = u32(split);
  selected[selectedOffset + 2u * node + 1u] = u32(split);
}
let leaf = activeTriangle && !split;
selected[selectedOffset + node] = u32(leaf);
if (leaf) {
  let triangle = getTriangle(node);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.first)], 1u);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.second)], 1u);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.apex)], 1u);
}`
    });
  }

  // Project once and reuse the exact rounded values for both the certificate and publication.
  add('project-vertices', {
    invocationCount: sampleCount,
    bindings: [
      {name: 'usedVertices', view: usedVertices, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'coordinates', view: coordinates, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `${TERRAIN_MESH_PROJECTION_WGSL}
override GRID_WIDTH: u32;
override TWICE_SAMPLE_OFFSET: u32;
fn getAffineCoefficient(index: u32) -> vec2u {
  let offset = parametersOffset + 2u * index;
  return vec2u(parameters[offset], parameters[offset + 1u]);
}`,
    constants: {GRID_WIDTH: width, TWICE_SAMPLE_OFFSET: 2 * sampleOffset},
    body: /* wgsl */ `
if (usedVertices[usedVerticesOffset + index] == 0u) { return; }
let twicePosition = 2u * vec2u(index % GRID_WIDTH, index / GRID_WIDTH) + vec2u(TWICE_SAMPLE_OFFSET);
for (var axis = 0u; axis < 2u; axis++) {
  let first = 3u * axis;
  coordinates[coordinatesOffset + 2u * index + axis] = projectTerrainAxis(
    getAffineCoefficient(first), getAffineCoefficient(first + 1u),
    getAffineCoefficient(first + 2u), twicePosition);
}`
  });
  add('certify-winding', {
    invocationCount: triangleSlots,
    bindings: [
      {name: 'selected', view: selectedTriangles, type: 'u32', access: 'read'},
      {name: 'coordinates', view: coordinates, type: 'u32', access: 'read'},
      {name: 'runState', view: runState, type: 'atomic<u32>', access: 'read_write'}
    ],
    declarations: /* wgsl */ `${TERRAIN_MESH_TRIANGLE_WGSL}${EXACT_ORIENTATION_WGSL}
override FLIP_WINDING: u32;
fn getProjectedPoint(point: vec2u) -> vec2f {
  let coordinate = coordinatesOffset + 2u * getSampleRow(point);
  return vec2f(bitcast<f32>(coordinates[coordinate]), bitcast<f32>(coordinates[coordinate + 1u]));
}`,
    constants: {GRID_WIDTH: width, FLIP_WINDING: flipWinding},
    body: /* wgsl */ `
if (selected[selectedOffset + index] == 0u) { return; }
let triangle = getTriangle(index);
let first = getProjectedPoint(triangle.first);
let second = getProjectedPoint(triangle.second);
let apex = getProjectedPoint(triangle.apex);
if (orientSign(first, second, apex) != select(1, -1, FLIP_WINDING != 0u)) {
  atomicOr(&runState[runStateOffset + 1u], 1u);
}`
  });

  nodes.push(
    ...new GPUScan({
      id: `${id}-scan-triangles`,
      input: selectedTriangles,
      output: triangleOffsets
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: usedVertices,
      output: vertexOffsets
    }).getCommandNodes(graph)
  );
  const statusExpressions: Record<(typeof statusWords)[number], string> = {
    count: 'select(min(requiredCount, TRIANGLE_CAPACITY), 0u, vertexOverflow)',
    requiredCount: 'requiredCount',
    vertexCount: 'min(requiredVertexCount, VERTEX_CAPACITY)',
    requiredVertexCount: 'requiredVertexCount',
    overflow: 'u32(overflow)',
    complete: 'u32(valid && !overflow)',
    validity: 'u32(valid)',
    approximation: 'u32(valid && requiredCount < (LAST_TRIANGLE + 1u) / 2u)',
    invalidCount: 'invalidCount[invalidCountOffset]',
    iterationCount: 'select(0u, LEVEL_COUNT, inputValid)'
  };
  add('summarize', {
    invocationCount: 1,
    bindings: [
      {name: 'selected', view: selectedTriangles, type: 'u32', access: 'read'},
      {name: 'triangleOffsets', view: triangleOffsets, type: 'u32', access: 'read'},
      {name: 'usedVertices', view: usedVertices, type: 'u32', access: 'read'},
      {name: 'vertexOffsets', view: vertexOffsets, type: 'u32', access: 'read'},
      {name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read'},
      {name: 'runState', view: runState, type: 'u32', access: 'read'},
      {name: 'summary', view: summary, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
override LAST_TRIANGLE: u32;
override LAST_VERTEX: u32;
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
override LEVEL_COUNT: u32;`,
    constants: {
      LAST_TRIANGLE: triangleSlots - 1,
      LAST_VERTEX: sampleCount - 1,
      TRIANGLE_CAPACITY: output.triangles.length,
      VERTEX_CAPACITY: output.vertices.length,
      LEVEL_COUNT: splitLevelCount
    },
    body: /* wgsl */ `
let inputValid = runState[runStateOffset] != 0xffffffffu;
let valid = inputValid && runState[runStateOffset + 1u] == 0u;
let requiredCount = select(0u, triangleOffsets[triangleOffsetsOffset + LAST_TRIANGLE] + selected[selectedOffset + LAST_TRIANGLE], valid);
let requiredVertexCount = select(0u, vertexOffsets[vertexOffsetsOffset + LAST_VERTEX] + usedVertices[usedVerticesOffset + LAST_VERTEX], valid);
let vertexOverflow = requiredVertexCount > VERTEX_CAPACITY;
let overflow = vertexOverflow || requiredCount > TRIANGLE_CAPACITY;
${statusWords
  .map((name, index) => `summary[summaryOffset + ${index}u] = ${statusExpressions[name]};`)
  .join('\n')}`
  });

  if (output.vertices.length > 0) {
    add('write-vertices', {
      invocationCount: sampleCount,
      bindings: [
        {name: 'usedVertices', view: usedVertices, type: 'u32', access: 'read'},
        {name: 'vertexOffsets', view: vertexOffsets, type: 'u32', access: 'read'},
        {name: 'elevation', view: elevation, type: 'u32', access: 'read'},
        {name: 'coordinates', view: coordinates, type: 'u32', access: 'read'},
        {name: 'vertices', view: output.vertices, type: 'u32', access: 'read_write'},
        {name: 'sourceRows', view: output.vertexSourceRows, type: 'u32', access: 'read_write'},
        {name: 'summary', view: summary, type: 'u32', access: 'read'}
      ],
      body: /* wgsl */ `
let vertex = vertexOffsets[vertexOffsetsOffset + index];
if (usedVertices[usedVerticesOffset + index] == 0u || vertex >= summary[summaryOffset + ${statusWords.indexOf('vertexCount')}u]) { return; }
vertices[verticesOffset + 3u * vertex] = coordinates[coordinatesOffset + 2u * index];
vertices[verticesOffset + 3u * vertex + 1u] = coordinates[coordinatesOffset + 2u * index + 1u];
vertices[verticesOffset + 3u * vertex + 2u] = elevation[elevationOffset + index];
sourceRows[sourceRowsOffset + vertex] = index;`
    });
  }

  if (output.triangles.length > 0 && output.vertices.length > 0) {
    add('write-triangles', {
      invocationCount: triangleSlots,
      bindings: [
        {name: 'selected', view: selectedTriangles, type: 'u32', access: 'read'},
        {name: 'triangleOffsets', view: triangleOffsets, type: 'u32', access: 'read'},
        {name: 'vertexOffsets', view: vertexOffsets, type: 'u32', access: 'read'},
        {name: 'triangles', view: output.triangles, type: 'u32', access: 'read_write'},
        {name: 'summary', view: summary, type: 'u32', access: 'read'}
      ],
      declarations: `${TERRAIN_MESH_TRIANGLE_WGSL}\noverride FLIP_WINDING: u32;`,
      constants: {
        GRID_WIDTH: width,
        FLIP_WINDING: flipWinding
      },
      body: /* wgsl */ `
let destination = triangleOffsets[triangleOffsetsOffset + index];
if (selected[selectedOffset + index] == 0u || destination >= summary[summaryOffset + ${statusWords.indexOf('count')}u]) { return; }
let triangle = getTriangle(index);
let first = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.first)];
let second = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.second)];
let apex = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.apex)];
triangles[trianglesOffset + 3u * destination] = first;
triangles[trianglesOffset + 3u * destination + 1u] = select(second, apex, FLIP_WINDING != 0u);
triangles[trianglesOffset + 3u * destination + 2u] = select(apex, second, FLIP_WINDING != 0u);`
    });
  }

  const maximumDestinationsPerPass = 7; // One of the eight storage bindings is the shared summary.
  for (let start = 0; start < statusWords.length; start += maximumDestinationsPerPass) {
    const fields = statusWords.slice(start, start + maximumDestinationsPerPass);
    add(`publish-${start}`, {
      invocationCount: 1,
      bindings: [
        {name: 'summary', view: summary, type: 'u32', access: 'read'},
        ...fields.map(
          name =>
            ({
              name: `${name}Out`,
              view: output.status[name],
              type: 'u32',
              access: 'read_write'
            }) as const
        )
      ],
      body: fields
        .map(
          (name, index) =>
            `${name}Out[${name}OutOffset] = summary[summaryOffset + ${start + index}u];`
        )
        .join('\n')
    });
  }
  return nodes;
}
