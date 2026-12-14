// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScanUint64} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/index';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUIndexedMeshPort} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPUMeshSamplingOutput} from './gpu-mesh-sampling';
import {
  GPU_MESH_SAMPLING_MAXIMUM_COORDINATE,
  MESH_SAMPLING_AREA_WEIGHT_SCALE,
  MESH_SAMPLING_MAXIMUM_SAMPLE_ID,
  MESH_SAMPLING_OPERATION
} from './mesh-sampling-parameters';

type MeshSamplingInputs = Readonly<{
  id: string;
  mesh: GPUIndexedMeshPort;
  parameters: GraphDataView<'uint32'>;
  sampleCount: number;
  output: GPUMeshSamplingOutput;
}>;

const MESH_READ_BINDINGS_WGSL = /* wgsl */ `
fn loadMeshPositionBits(vertexRow: u32) -> vec3<u32> {
  let word = meshPositionsOffset + 3u * vertexRow;
  return vec3<u32>(meshPositions[word], meshPositions[word + 1u], meshPositions[word + 2u]);
}

fn loadMeshPosition(vertexRow: u32) -> vec3<f32> {
  return bitcast<vec3<f32>>(loadMeshPositionBits(vertexRow));
}

fn loadTriangleVertexRows(triangleRow: u32) -> vec3<u32> {
  let word = meshTrianglesOffset + 3u * triangleRow;
  return vec3<u32>(meshTriangles[word], meshTriangles[word + 1u], meshTriangles[word + 2u]);
}`;

const MESH_AREA_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${GET_NAN_WGSL}
${MESH_READ_BINDINGS_WGSL}
override MAXIMUM_COORDINATE: f32;

fn isUsableMeshPosition(bits: vec3<u32>) -> bool {
  return all((bits & vec3<u32>(0x7fffffffu)) <= vec3<u32>(bitcast<u32>(MAXIMUM_COORDINATE)));
}

fn hasSubnormalCoordinate(bits: vec3<u32>) -> bool {
  let magnitude = bits & vec3<u32>(0x7fffffffu);
  return (magnitude.x != 0u && magnitude.x < 0x00800000u) ||
    (magnitude.y != 0u && magnitude.y < 0x00800000u) ||
    (magnitude.z != 0u && magnitude.z < 0x00800000u);
}

fn getProjectedDeterminant(first: vec2<f32>, second: vec2<f32>, third: vec2<f32>) -> f32 {
  if ((second.x == first.x || third.y == first.y) &&
      (second.y == first.y || third.x == first.x)) { return 0.0; }
  let firstEdge = second - first;
  let secondEdge = third - first;
  let left = firstEdge.x * secondEdge.y;
  let right = firstEdge.y * secondEdge.x;
  let determinant = left - right;
  // Leave headroom above the shared orientation filter's rounding bound and any flushed products.
  let errorBound = max(1.0e-6 * (abs(left) + abs(right)), 0x1p-124f);
  if (abs(determinant) > errorBound) { return determinant; }
  return orientExactDeterminant(first, second, third);
}

fn getDoubledTriangleArea(first: vec3<f32>, second: vec3<f32>, third: vec3<f32>) -> f32 {
  let normal = vec3<f32>(
    getProjectedDeterminant(first.yz, second.yz, third.yz),
    getProjectedDeterminant(first.zx, second.zx, third.zx),
    getProjectedDeterminant(first.xy, second.xy, third.xy));
  if (!(isFiniteBits(normal.x) && isFiniteBits(normal.y) && isFiniteBits(normal.z))) {
    return getNaN();
  }
  let magnitude = abs(normal);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  if (largest == 0.0) { return 0.0; }
  return largest * length(normal / largest);
}`;

/** The production interpolation, shared with the fixed-weight regression. @internal */
export const MESH_SAMPLING_INTERPOLATION_WGSL = /* wgsl */ `
fn interpolateMeshPosition(
  first: vec3<f32>, second: vec3<f32>, third: vec3<f32>, weights: vec3<f32>
) -> vec3<f32> {
  return first + weights.y * (second - first) + weights.z * (third - first);
}`;

const SAMPLE_FROM_CDF_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
${MESH_READ_BINDINGS_WGSL}
${MESH_SAMPLING_INTERPOLATION_WGSL}
${getBinarySearchWGSL('cumulativeAreas', 'u64')}

// Multiply total by a uint32 uniform and shift right by 32. A maximum random word still
// yields a threshold below total. The key and total are (high, low) word pairs in the shader.
fn getAreaThreshold(total: vec2<u32>, randomWord: u32) -> vec2<u32> {
  let lowerProduct = philoxMulHiLo(total.y, randomWord);
  let upperProduct = philoxMulHiLo(total.x, randomWord);
  let lowerWord = lowerProduct.x + upperProduct.y;
  return vec2<u32>(upperProduct.x + select(0u, 1u, lowerWord < lowerProduct.x), lowerWord);
}

fn getBarycentricWeights(firstWord: u32, secondWord: u32) -> vec3<f32> {
  let unit = 16777216u;
  var first = firstWord >> 8u;
  var second = secondWord >> 8u;
  // Fold the upper half of the unit square through (1/2, 1/2). The integer test and
  // remainder keep all weights nonnegative even immediately next to the diagonal.
  if (first + second > unit) {
    first = unit - first;
    second = unit - second;
  }
  return vec3<f32>(vec3<u32>(unit - first - second, first, second)) * (1.0 / 16777216.0);
}`;

export const MESH_SAMPLING_STATE_WORD_COUNT = 7;

const MESH_STATE_FIELDS_WGSL = /* wgsl */ `
const LIVE_TRIANGLES: u32 = 0u;
const LIVE_VERTICES: u32 = 1u;
const MESH_INCOMPLETE: u32 = 2u;
const SEED: u32 = 3u;
const SCENARIO: u32 = 4u;
const SAMPLE_ID_BASE: u32 = 5u;
const RANGE_INVALID: u32 = 6u;
`;

export function createMeshSamplingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputs: MeshSamplingInputs
): GPUCommandNode<Parameters>[] {
  const {id, mesh, sampleCount, output} = inputs;
  const operation = MESH_SAMPLING_OPERATION;
  const triangleCapacity = mesh.triangles.length;
  const outputCapacity = output.ids.length;
  const scratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const meshState = scratch('mesh-state', 'uint32', MESH_SAMPLING_STATE_WORD_COUNT);
  const nodes = createMeshStateNodes(graph, inputs, meshState);
  const meshStateBinding = {
    name: 'meshState',
    view: meshState,
    type: 'u32',
    access: 'read'
  } as const;
  const meshBindings: WGSLKernelBinding[] = [
    {name: 'meshPositions', view: mesh.positions, type: 'u32', access: 'read'},
    {name: 'meshTriangles', view: mesh.triangles, type: 'u32', access: 'read'}
  ];
  let cumulativeAreas: GraphDataView<'uint32'> | undefined;
  let faceDiagnostics: GraphDataView<'uint32'> | undefined;

  if (triangleCapacity > 0 && mesh.positions.length > 0) {
    const triangleAreas = scratch('triangle-areas', 'float32', triangleCapacity);
    const invalidTriangles = scratch('invalid-triangles', 'uint32', triangleCapacity);
    const unresolvedTriangles = scratch('unresolved-triangles', 'uint32', triangleCapacity);
    const maximumArea = scratch('maximum-area', 'float32', 1);
    faceDiagnostics = scratch('face-diagnostics', 'uint32', 2);
    const invalidTrianglesTotal = graph.createDataView(faceDiagnostics.buffer, {
      format: 'uint32',
      length: 1
    });
    const unresolvedTrianglesTotal = graph.createDataView(faceDiagnostics.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const areaLow = scratch('area-low', 'uint32', triangleCapacity);
    const areaHigh = scratch('area-high', 'uint32', triangleCapacity);
    const prefixLow = scratch('prefix-low', 'uint32', triangleCapacity);
    const prefixHigh = scratch('prefix-high', 'uint32', triangleCapacity);
    cumulativeAreas = scratch('cumulative-areas', 'uint32', 2 * triangleCapacity);

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-measure-triangles`,
        operation,
        variant: 'measure-triangles',
        bindings: [
          ...meshBindings,
          meshStateBinding,
          {name: 'triangleAreas', view: triangleAreas, type: 'f32', access: 'read_write'},
          {name: 'invalidTriangles', view: invalidTriangles, type: 'u32', access: 'read_write'},
          {
            name: 'unresolvedTriangles',
            view: unresolvedTriangles,
            type: 'u32',
            access: 'read_write'
          }
        ],
        invocationCount: triangleCapacity,
        declarations: MESH_STATE_FIELDS_WGSL + MESH_AREA_WGSL,
        constants: {MAXIMUM_COORDINATE: GPU_MESH_SAMPLING_MAXIMUM_COORDINATE},
        body: /* wgsl */ `var area = 0.0;
  var invalid = 0u;
  var unresolved = 0u;
  if (index < meshState[meshStateOffset + LIVE_TRIANGLES]) {
    let vertexRows = loadTriangleVertexRows(index);
    invalid = 1u;
    if (all(vertexRows < vec3<u32>(meshState[meshStateOffset + LIVE_VERTICES]))) {
      let first = loadMeshPositionBits(vertexRows.x);
      let second = loadMeshPositionBits(vertexRows.y);
      let third = loadMeshPositionBits(vertexRows.z);
      if (isUsableMeshPosition(first) && isUsableMeshPosition(second) && isUsableMeshPosition(third)) {
        invalid = 0u;
        unresolved = 1u;
        if (!(hasSubnormalCoordinate(first) || hasSubnormalCoordinate(second) || hasSubnormalCoordinate(third))) {
          let measured = getDoubledTriangleArea(bitcast<vec3<f32>>(first), bitcast<vec3<f32>>(second), bitcast<vec3<f32>>(third));
          if (isFiniteBits(measured)) {
            area = measured;
            unresolved = 0u;
          }
        }
      }
    }
  }
  triangleAreas[triangleAreasOffset + index] = area;
  invalidTriangles[invalidTrianglesOffset + index] = invalid;
  unresolvedTriangles[unresolvedTrianglesOffset + index] = unresolved;`
      }),
      ...new GPUReduction({
        id: `${id}-internal-maximum-area-reduction`,
        input: triangleAreas,
        output: maximumArea,
        operation: 'max'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-internal-invalid-count-reduction`,
        input: invalidTriangles,
        output: invalidTrianglesTotal,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-internal-unresolved-count-reduction`,
        input: unresolvedTriangles,
        output: unresolvedTrianglesTotal,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-quantize-areas`,
        operation,
        variant: 'quantize-areas',
        bindings: [
          {name: 'triangleAreas', view: triangleAreas, type: 'f32', access: 'read'},
          {name: 'maximumArea', view: maximumArea, type: 'f32', access: 'read'},
          {name: 'areaLow', view: areaLow, type: 'u32', access: 'read_write'},
          {name: 'areaHigh', view: areaHigh, type: 'u32', access: 'read_write'}
        ],
        invocationCount: triangleCapacity,
        declarations: 'override AREA_WEIGHT_SCALE: f32;',
        constants: {AREA_WEIGHT_SCALE: MESH_SAMPLING_AREA_WEIGHT_SCALE},
        body: /* wgsl */ `let largest = maximumArea[maximumAreaOffset];
  var weight = 0u;
  if (largest > 0.0) {
    let normalized = clamp(triangleAreas[triangleAreasOffset + index] / largest, 0.0, 1.0);
    weight = u32(round(normalized * AREA_WEIGHT_SCALE));
  }
  areaLow[areaLowOffset + index] = weight;
  areaHigh[areaHighOffset + index] = 0u;`
      }),
      ...new GPUScanUint64({
        id: `${id}-internal-area-scan`,
        inputLow: areaLow,
        inputHigh: areaHigh,
        outputLow: prefixLow,
        outputHigh: prefixHigh
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-pack-cdf`,
        operation,
        variant: 'pack-cdf',
        bindings: [
          {name: 'prefixLow', view: prefixLow, type: 'u32', access: 'read'},
          {name: 'prefixHigh', view: prefixHigh, type: 'u32', access: 'read'},
          {name: 'cumulativeAreas', view: cumulativeAreas, type: 'u32', access: 'read_write'}
        ],
        invocationCount: triangleCapacity,
        body: /* wgsl */ `let word = cumulativeAreasOffset + 2u * index;
  cumulativeAreas[word] = prefixLow[prefixLowOffset + index];
  cumulativeAreas[word + 1u] = prefixHigh[prefixHighOffset + index];`
      })
    );
  }

  const cumulativeBindings: WGSLKernelBinding[] = cumulativeAreas
    ? [{name: 'cumulativeAreas', view: cumulativeAreas, type: 'u32', access: 'read'}]
    : [];
  const requestConstants = {
    ...(cumulativeAreas ? {TRIANGLE_CAPACITY: triangleCapacity} : {}),
    SAMPLE_COUNT: sampleCount,
    OUTPUT_CAPACITY: outputCapacity
  };
  const requestDeclarations = /* wgsl */ `
${MESH_STATE_FIELDS_WGSL}
override SAMPLE_COUNT: u32;
override OUTPUT_CAPACITY: u32;
${
  cumulativeAreas
    ? /* wgsl */ `
override TRIANGLE_CAPACITY: u32;
fn getMeshAreaTotal() -> vec2<u32> {
  let word = cumulativeAreasOffset + 2u * (TRIANGLE_CAPACITY - 1u);
  return vec2<u32>(cumulativeAreas[word + 1u], cumulativeAreas[word]);
}`
    : 'fn getMeshAreaTotal() -> vec2<u32> { return vec2<u32>(0u); }'
}
fn getRequiredSampleCount() -> u32 {
  let rangeValid = meshState[meshStateOffset + RANGE_INVALID] == 0u;
  return select(0u, SAMPLE_COUNT, rangeValid && any(getMeshAreaTotal() != vec2<u32>(0u)));
}`;
  const {status} = output;
  const hasOutput = outputCapacity > 0;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-counts`,
      operation,
      variant: 'publish-counts',
      bindings: [
        ...cumulativeBindings,
        meshStateBinding,
        {name: 'outputCount', view: status.count, type: 'u32', access: 'read_write'},
        {name: 'requiredCount', view: status.requiredCount, type: 'u32', access: 'read_write'},
        {name: 'overflow', view: status.overflow, type: 'u32', access: 'read_write'},
        ...(hasOutput
          ? ([
              {name: 'sampleIds', view: output.ids, type: 'u32', access: 'read_write'},
              {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
            ] as const)
          : [])
      ],
      invocationCount: Math.max(1, outputCapacity),
      declarations: requestDeclarations,
      constants: requestConstants,
      body: /* wgsl */ `let required = getRequiredSampleCount();
  let count = min(required, OUTPUT_CAPACITY);
  if (index == 0u) {
    outputCount[outputCountOffset] = count;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, required > count);
  }
  ${
    hasOutput
      ? /* wgsl */ `let valid = index < count;
  var sampleId = 0xffffffffu;
  if (valid) { sampleId = meshState[meshStateOffset + SAMPLE_ID_BASE] + index; }
  sampleIds[sampleIdsOffset + index] = sampleId;
  validity[validityOffset + index] = select(0u, 1u, valid);`
      : ''
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      variant: 'publish-status',
      bindings: [
        ...cumulativeBindings,
        meshStateBinding,
        ...(faceDiagnostics
          ? ([
              {name: 'faceDiagnostics', view: faceDiagnostics, type: 'u32', access: 'read'}
            ] as const)
          : []),
        {name: 'invalidCount', view: status.invalidCount, type: 'u32', access: 'read_write'},
        {name: 'unresolvedCount', view: status.unresolvedCount, type: 'u32', access: 'read_write'},
        {name: 'inputIncomplete', view: status.inputIncomplete, type: 'u32', access: 'read_write'},
        {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
        {name: 'approximation', view: status.approximation, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      declarations: requestDeclarations,
      constants: requestConstants,
      body: /* wgsl */ `let required = getRequiredSampleCount();
  let missingInput = meshState[meshStateOffset + MESH_INCOMPLETE] | meshState[meshStateOffset + RANGE_INVALID];
  let rejected = ${faceDiagnostics ? 'faceDiagnostics[faceDiagnosticsOffset]' : 'meshState[meshStateOffset + LIVE_TRIANGLES]'};
  let unresolved = ${faceDiagnostics ? 'faceDiagnostics[faceDiagnosticsOffset + 1u]' : '0u'};
  inputIncomplete[inputIncompleteOffset] = missingInput;
  invalidCount[invalidCountOffset] = rejected;
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = select(0u, 1u, missingInput == 0u && rejected == 0u && unresolved == 0u && required <= OUTPUT_CAPACITY);
  approximation[approximationOffset] = select(0u, 1u, min(required, OUTPUT_CAPACITY) > 0u);`
    })
  );

  if (hasOutput) {
    const canSample = cumulativeAreas !== undefined && sampleCount > 0;
    nodes.push(
      createWGSLKernelNode(graph, {
        id,
        operation,
        variant: canSample ? 'sample-surface' : 'clear-samples',
        bindings: [
          ...(canSample ? [...meshBindings, ...cumulativeBindings, meshStateBinding] : []),
          {name: 'samplePositions', view: output.positions, type: 'f32', access: 'read_write'},
          {
            name: 'sourceTriangleRows',
            view: output.sourceTriangleRows,
            type: 'u32',
            access: 'read_write'
          },
          {
            name: 'barycentricCoordinates',
            view: output.barycentricCoordinates,
            type: 'f32',
            access: 'read_write'
          }
        ],
        invocationCount: outputCapacity,
        declarations: GET_NAN_WGSL + (canSample ? requestDeclarations + SAMPLE_FROM_CDF_WGSL : ''),
        constants: canSample ? requestConstants : {},
        body: /* wgsl */ `var weights = vec3<f32>(getNaN());
  var position = vec3<f32>(getNaN());
  var triangleRow = 0xffffffffu;
  ${
    canSample
      ? /* wgsl */ `if (index < min(getRequiredSampleCount(), OUTPUT_CAPACITY)) {
    let sampleId = meshState[meshStateOffset + SAMPLE_ID_BASE] + index;
    let seed = meshState[meshStateOffset + SEED];
    let scenario = meshState[meshStateOffset + SCENARIO];
    let words = counterRandomWords(CounterRandomKey(seed, scenario, sampleId, 0u, 0u));
    let areaThreshold = getAreaThreshold(getMeshAreaTotal(), words.x);
    triangleRow = upperBoundCumulativeAreas(0u, TRIANGLE_CAPACITY, areaThreshold);
    let vertexRows = loadTriangleVertexRows(triangleRow);
    weights = getBarycentricWeights(words.y, words.z);
    position = interpolateMeshPosition(
      loadMeshPosition(vertexRows.x), loadMeshPosition(vertexRows.y), loadMeshPosition(vertexRows.z), weights);
  }`
      : ''
  }
  let positionWord = samplePositionsOffset + 3u * index;
  samplePositions[positionWord] = position.x;
  samplePositions[positionWord + 1u] = position.y;
  samplePositions[positionWord + 2u] = position.z;
  sourceTriangleRows[sourceTriangleRowsOffset + index] = triangleRow;
  let barycentricWord = barycentricCoordinatesOffset + 3u * index;
  barycentricCoordinates[barycentricWord] = weights.x;
  barycentricCoordinates[barycentricWord + 1u] = weights.y;
  barycentricCoordinates[barycentricWord + 2u] = weights.z;`
      })
    );
  }
  return nodes;
}

function createMeshStateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, mesh, parameters, sampleCount}: MeshSamplingInputs,
  meshState: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const operation = MESH_SAMPLING_OPERATION;
  const {
    count,
    requiredCount,
    vertexCount,
    requiredVertexCount,
    overflow,
    complete,
    iterationLimitReached
  } = mesh.status;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-read-mesh-status`,
      operation,
      variant: 'read-mesh-status',
      bindings: [
        {name: 'triangleCount', view: count, type: 'u32', access: 'read'},
        {name: 'requiredTriangleCount', view: requiredCount, type: 'u32', access: 'read'},
        {name: 'vertexCount', view: vertexCount, type: 'u32', access: 'read'},
        {name: 'requiredVertexCount', view: requiredVertexCount, type: 'u32', access: 'read'},
        {name: 'meshOverflow', view: overflow, type: 'u32', access: 'read'},
        {name: 'meshComplete', view: complete, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'meshState', view: meshState, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      declarations: `${MESH_STATE_FIELDS_WGSL}
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
override MAXIMUM_SAMPLE_ID_BASE: u32;`,
      constants: {
        TRIANGLE_CAPACITY: mesh.triangles.length,
        VERTEX_CAPACITY: mesh.positions.length,
        MAXIMUM_SAMPLE_ID_BASE: MESH_SAMPLING_MAXIMUM_SAMPLE_ID - Math.max(0, sampleCount - 1)
      },
      body: /* wgsl */ `let rawTriangles = triangleCount[triangleCountOffset];
  let rawVertices = vertexCount[vertexCountOffset];
  let liveTriangles = min(rawTriangles, TRIANGLE_CAPACITY);
  let liveVertices = min(rawVertices, VERTEX_CAPACITY);
  let incomplete = meshComplete[meshCompleteOffset] != 1u || meshOverflow[meshOverflowOffset] != 0u ||
    rawTriangles != liveTriangles || rawVertices != liveVertices ||
    requiredTriangleCount[requiredTriangleCountOffset] != liveTriangles ||
    requiredVertexCount[requiredVertexCountOffset] != liveVertices ||
    (liveTriangles > 0u && liveVertices == 0u);
  let sampleIdBase = parameters[parametersOffset + 2u];
  meshState[meshStateOffset + LIVE_TRIANGLES] = liveTriangles;
  meshState[meshStateOffset + LIVE_VERTICES] = liveVertices;
  meshState[meshStateOffset + MESH_INCOMPLETE] = select(0u, 1u, incomplete);
  meshState[meshStateOffset + SEED] = parameters[parametersOffset];
  meshState[meshStateOffset + SCENARIO] = parameters[parametersOffset + 1u];
  meshState[meshStateOffset + SAMPLE_ID_BASE] = sampleIdBase;
  meshState[meshStateOffset + RANGE_INVALID] = select(0u, 1u, sampleIdBase > MAXIMUM_SAMPLE_ID_BASE);`
    })
  ];
  // Disabled smoothing publishes zero for both convergence and the budget-exit flag.
  if (iterationLimitReached) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-read-smoothing-status`,
        operation,
        variant: 'read-smoothing-status',
        bindings: [
          {name: 'iterationLimitReached', view: iterationLimitReached, type: 'u32', access: 'read'},
          {name: 'meshState', view: meshState, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        declarations: MESH_STATE_FIELDS_WGSL,
        body: /* wgsl */ `if (iterationLimitReached[iterationLimitReachedOffset] != 0u) {
    meshState[meshStateOffset + MESH_INCOMPLETE] = 1u;
  }`
      })
    );
  }
  return nodes;
}
