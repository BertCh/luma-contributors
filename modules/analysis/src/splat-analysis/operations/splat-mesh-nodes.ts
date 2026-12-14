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
import {GET_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUSplatToMeshFieldStatus,
  GPUSplatToMeshOrientation,
  GPUSplatToMeshOutput
} from './gpu-splat-to-mesh';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_MESH_CASES_WGSL} from './splat-mesh-table';
import type {GPUSplatVoxelGrid} from './splat-voxel-grid';

const OPERATION = 'GPUSplatToMesh';
// Geometric bounds for the literal classic cube topology.
const CUBE_CORNER_COUNT = 8;
const MAXIMUM_TRIANGLES_PER_CUBE = 5;

type MeshNodeProps = {
  id: string;
  dimensions: GPUSplatVoxelGrid['dimensions'];
  extractionCellCount: number;
  capacity: number;
  orientation: GPUSplatToMeshOrientation;
  field: GraphDataView<'float32'>;
  fieldStatus?: GPUSplatToMeshFieldStatus;
  weights?: GraphDataView<'float32'>;
  parameters?: GraphDataView<'float32'>;
  initialValues: Float32Array;
  output: GPUSplatToMeshOutput;
};

type MeshInputProps = Pick<MeshNodeProps, 'dimensions' | 'field' | 'weights'> & {
  parameters: GraphDataView<'float32'>;
};

const MESH_FIELD_KEY_WGSL = /* wgsl */ `fn getMeshFieldKey(value: f32) -> u32 {
  // Treat +0 and -0 as equal while preserving the ordering of subnormal values.
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}`;

const MESH_ORIGIN_WGSL = /* wgsl */ `fn getMeshOrigin() -> vec3f {
  return vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}`;

const MESH_SETTINGS_CHECK_WGSL = /* wgsl */ `let isoValue = settings[settingsOffset + 4u];
let minimumWeight = settings[settingsOffset + 5u];
let cellSize = settings[settingsOffset + 3u];
let cellSizeWord = bitcast<u32>(cellSize);
// 2^-126 is the smallest normal float32 cell size accepted by the voxel grid.
if (!isSplatFinite(isoValue) || !isSplatFinite(minimumWeight) ||
    getMeshFieldKey(minimumWeight) < 0x80000000u ||
    cellSizeWord < 0x00800000u || cellSizeWord >= 0x7f800000u) { return; }
let origin = getMeshOrigin();
let displacement = (vec3f(getMeshVoxelDimensions()) - vec3f(0.5)) * cellSize;
let lastCentre = origin + displacement;
if (!isSplatFinite(origin.x) || !isSplatFinite(origin.y) || !isSplatFinite(origin.z) ||
    !isSplatFinite(displacement.x) || !isSplatFinite(displacement.y) || !isSplatFinite(displacement.z) ||
    !isSplatFinite(lastCentre.x) || !isSplatFinite(lastCentre.y) || !isSplatFinite(lastCentre.z)) { return; }`;

const CUBE_CORNERS_WGSL = /* wgsl */ `
const MESH_CORNERS = array<vec3u, ${CUBE_CORNER_COUNT}>(
  vec3u(0u, 0u, 0u), vec3u(1u, 0u, 0u), vec3u(1u, 1u, 0u), vec3u(0u, 1u, 0u),
  vec3u(0u, 0u, 1u), vec3u(1u, 0u, 1u), vec3u(1u, 1u, 1u), vec3u(0u, 1u, 1u)
);
`;

const CUBE_EDGES_WGSL = /* wgsl */ `
// The first corner is always lexicographically lower along the changing axis, so adjacent
// extraction cells interpolate any shared edge with identical endpoints and arithmetic.
const MESH_EDGES = array<vec2u, 12>(
  vec2u(0u, 1u), vec2u(1u, 2u), vec2u(3u, 2u), vec2u(0u, 3u),
  vec2u(4u, 5u), vec2u(5u, 6u), vec2u(7u, 6u), vec2u(4u, 7u),
  vec2u(0u, 4u), vec2u(1u, 5u), vec2u(2u, 6u), vec2u(3u, 7u)
);
fn getMeshEdgeCorners(caseRow: vec2u, entry: u32) -> vec2u {
  let word = caseRow[entry >> 3u];
  let edge = (word >> ((entry & 7u) * 4u)) & 15u;
  return MESH_EDGES[edge];
}
`;

const MESH_INTERPOLATION_WGSL = /* wgsl */ `
// Decode and shift subnormal or huge inputs by a shared power before differencing. All
// significands are exactly representable. The largest scaled magnitude is below 2.
fn getMeshScaledValue(value: f32, sharedExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
  let magnitude = ldexp(f32(significand), i32(max(exponent, 1u)) - sharedExponent - 23);
  return select(magnitude, -magnitude, (bits & 0x80000000u) != 0u);
}
struct MeshEdgeInterpolation {
  fraction: f32,
  fromSecond: bool,
}
fn getMeshEdgeInterpolation(first: f32, second: f32, isovalue: f32) -> MeshEdgeInterpolation {
  let isoKey = getMeshFieldKey(isovalue);
  if (getMeshFieldKey(first) == isoKey) { return MeshEdgeInterpolation(0.0, false); }
  if (getMeshFieldKey(second) == isoKey) { return MeshEdgeInterpolation(0.0, true); }
  var span = abs(second - first);
  var firstDistance = abs(isovalue - first);
  var secondDistance = abs(second - isovalue);
  if (!isSplatFinite(span) || span < 0x1p-126f || span > 0x1p+126f ||
      min(firstDistance, secondDistance) < 0x1p-126f) {
    let magnitudes = bitcast<vec2u>(vec2f(first, second)) & vec2u(0x7fffffffu);
    let sharedExponent = i32(max(max(magnitudes.x, magnitudes.y) >> 23u, 1u));
    let scaledFirst = getMeshScaledValue(first, sharedExponent);
    let scaledSecond = getMeshScaledValue(second, sharedExponent);
    let scaledIso = getMeshScaledValue(isovalue, sharedExponent);
    span = abs(scaledSecond - scaledFirst);
    firstDistance = abs(scaledIso - scaledFirst);
    secondDistance = abs(scaledSecond - scaledIso);
  }
  if (span < 0x1p-126f) { return MeshEdgeInterpolation(0.5, false); }
  // Measure from the nearer endpoint to retain a small displacement. Ties use the first
  // endpoint in canonical lattice order, independent of which cell owns the edge.
  return MeshEdgeInterpolation(min(0.5, min(firstDistance, secondDistance) / span),
    secondDistance < firstDistance);
}
`;

const MESH_NORMALS_WGSL = /* wgsl */ `
fn getMeshDerivative(location: vec3u, axis: u32, centre: f32, minimumWeight: f32) -> f32 {
  var lower = location;
  var upper = location;
  lower[axis] = max(lower[axis], 1u) - 1u;
  upper[axis] = min(upper[axis] + 1u, getMeshVoxelDimensions()[axis] - 1u);
  let lowerIndex = getMeshVoxelIndex(lower);
  let upperIndex = getMeshVoxelIndex(upper);
  let lowerValue = field[fieldOffset + lowerIndex];
  let upperValue = field[fieldOffset + upperIndex];
  let hasLower = lower[axis] != location[axis] && isMeshUsable(lowerIndex, lowerValue, minimumWeight);
  let hasUpper = upper[axis] != location[axis] && isMeshUsable(upperIndex, upperValue, minimumWeight);
  // The common extra factor of 1/2 prevents overflow at float32 extremes. The grid is cubic,
  // so the common 1/cellSize factor can also be omitted when the gradient is normalized.
  if (hasLower && hasUpper) { return 0.25 * upperValue - 0.25 * lowerValue; }
  if (hasLower) { return 0.5 * centre - 0.5 * lowerValue; }
  if (hasUpper) { return 0.5 * upperValue - 0.5 * centre; }
  return 0.0;
}
fn getMeshGradient(location: vec3u, value: f32, minimumWeight: f32) -> vec3f {
  return vec3f(
    getMeshDerivative(location, 0u, value, minimumWeight),
    getMeshDerivative(location, 1u, value, minimumWeight),
    getMeshDerivative(location, 2u, value, minimumWeight)
  );
}
fn getMeshUnitVector(direction: vec3f, fallback: vec3f) -> vec3f {
  // Rescale by an exponent to avoid reciprocal overflow or flush-to-zero at either extreme.
  let magnitudes = bitcast<vec3u>(direction) & vec3u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), magnitudes.z);
  if (largest == 0u || largest >= 0x7f800000u) { return fallback; }
  let sharedExponent = i32(max(largest >> 23u, 1u));
  let scaled = vec3f(
    getMeshScaledValue(direction.x, sharedExponent),
    getMeshScaledValue(direction.y, sharedExponent),
    getMeshScaledValue(direction.z, sharedExponent)
  );
  return scaled * inverseSqrt(dot(scaled, scaled));
}
`;

/** Declares the parameter initialization, classification, inclusive scan, emission and status. @internal */
export function getSplatMeshNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MeshNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, extractionCellCount, capacity} = props;
  if (extractionCellCount === 0) {
    return getMeshStatusNodes(graph, props);
  }

  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameter-view`,
    props.parameters ?? props.initialValues
  );

  const meshCases = createTransientView(graph, `${id}-case-indices`, 'uint32', extractionCellCount);
  const triangleCounts = createTransientView(
    graph,
    `${id}-triangle-counts`,
    'uint32',
    extractionCellCount
  );
  const trianglePrefix = createTransientView(
    graph,
    `${id}-triangle-prefix`,
    'uint32',
    extractionCellCount
  );
  const inputs = {...props, parameters, meshCases, triangleCounts, trianglePrefix};
  nodes.push(
    createMeshClassificationNode(graph, inputs),
    ...new GPUScan({
      id: `${id}-scan`,
      input: triangleCounts,
      output: trianglePrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  );
  if (capacity > 0) {
    nodes.push(createMeshEmitNode(graph, inputs));
  }
  nodes.push(...getMeshStatusNodes(graph, {...props, trianglePrefix}));
  return nodes;
}

function getMeshInputKernel<Parameters>({
  dimensions,
  field,
  weights,
  parameters
}: MeshInputProps): Pick<WGSLKernelProps<Parameters>, 'bindings' | 'declarations' | 'constants'> {
  const [columns, rows, layers] = dimensions;
  return {
    bindings: [
      getWGSLKernelBinding('field', field),
      getWGSLKernelBinding('settings', parameters),
      ...(weights ? [getWGSLKernelBinding('weights', weights)] : [])
    ],
    constants: {VOXEL_COLUMNS: columns, VOXEL_ROWS: rows, VOXEL_LAYERS: layers},
    declarations: /* wgsl */ `
override VOXEL_COLUMNS: u32;
override VOXEL_ROWS: u32;
override VOXEL_LAYERS: u32;
${SPLAT_COVARIANCE_WGSL}
${GET_ORDERED_KEY_WGSL}
${SPLAT_MESH_CASES_WGSL}
${CUBE_CORNERS_WGSL}
fn getMeshVoxelDimensions() -> vec3u {
  return vec3u(VOXEL_COLUMNS, VOXEL_ROWS, VOXEL_LAYERS);
}
fn getMeshCellLocation(index: u32) -> vec3u {
  let columns = VOXEL_COLUMNS - 1u;
  let rows = VOXEL_ROWS - 1u;
  return vec3u(index % columns, index / columns % rows, index / (columns * rows));
}
fn getMeshVoxelIndex(location: vec3u) -> u32 {
  return location.x + VOXEL_COLUMNS * (location.y + VOXEL_ROWS * location.z);
}
${MESH_FIELD_KEY_WGSL}
fn isMeshUsable(sampleIndex: u32, value: f32, minimumWeight: f32) -> bool {
  ${
    weights
      ? `let weight = weights[weightsOffset + sampleIndex];
  return isSplatFinite(value) && isSplatFinite(weight)
    && getMeshFieldKey(weight) > getMeshFieldKey(minimumWeight);`
      : 'return isSplatFinite(value);'
  }
}
${MESH_ORIGIN_WGSL}
`
  };
}

function createMeshClassificationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MeshNodeProps &
    MeshInputProps & {
      meshCases: GraphDataView<'uint32'>;
      triangleCounts: GraphDataView<'uint32'>;
    }
): GPUCommandNode<Parameters> {
  const {id, extractionCellCount, meshCases, triangleCounts} = props;
  const kernel = getMeshInputKernel<Parameters>(props);
  return createWGSLKernelNode(graph, {
    ...kernel,
    id: `${id}-classify`,
    operation: OPERATION,
    variant: 'marching-cubes-classify',
    bindings: [
      ...kernel.bindings,
      getWGSLKernelBinding('meshCases', meshCases, 'read_write'),
      getWGSLKernelBinding('triangleCounts', triangleCounts, 'read_write')
    ],
    // contract-allow: single-invocation The geometric cube corner walk uses CUBE_CORNER_COUNT = 8.
    invocationCount: extractionCellCount,
    body: /* wgsl */ `
meshCases[meshCasesOffset + index] = 0u;
triangleCounts[triangleCountsOffset + index] = 0u;
${MESH_SETTINGS_CHECK_WGSL}

let cell = getMeshCellLocation(index);
let isoKey = getMeshFieldKey(isoValue);
var caseIndex = 0u;
for (var corner = 0u; corner < ${CUBE_CORNER_COUNT}u; corner++) {
  let sampleIndex = getMeshVoxelIndex(cell + MESH_CORNERS[corner]);
  let value = field[fieldOffset + sampleIndex];
  if (!isMeshUsable(sampleIndex, value, minimumWeight)) { return; }
  caseIndex |= select(0u, 1u << corner, getMeshFieldKey(value) < isoKey);
}
meshCases[meshCasesOffset + index] = caseIndex;
triangleCounts[triangleCountsOffset + index] = MESH_CASES[caseIndex].y >> 28u;
`
  });
}

function createMeshEmitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MeshNodeProps &
    MeshInputProps & {
      meshCases: GraphDataView<'uint32'>;
      trianglePrefix: GraphDataView<'uint32'>;
    }
): GPUCommandNode<Parameters> {
  const {id, extractionCellCount, capacity, orientation, meshCases, trianglePrefix, output} = props;
  const kernel = getMeshInputKernel<Parameters>(props);
  const {normals, extractionCellIndices} = output;
  const increasing = orientation === 'increasing';
  return createWGSLKernelNode(graph, {
    ...kernel,
    id: `${id}-emit`,
    operation: OPERATION,
    variant: 'marching-cubes-emit',
    bindings: [
      ...kernel.bindings,
      getWGSLKernelBinding('meshCases', meshCases),
      getWGSLKernelBinding('trianglePrefix', trianglePrefix),
      getWGSLKernelBinding('positions', output.positions, 'read_write'),
      ...(normals ? [getWGSLKernelBinding('normals', normals, 'read_write')] : []),
      ...(extractionCellIndices
        ? [getWGSLKernelBinding('extractionCellIndices', extractionCellIndices, 'read_write')]
        : [])
    ],
    constants: {...kernel.constants, TRIANGLE_CAPACITY: capacity},
    declarations: /* wgsl */ `
${kernel.declarations}
override TRIANGLE_CAPACITY: u32;
${CUBE_EDGES_WGSL}
${MESH_INTERPOLATION_WGSL}
${normals ? MESH_NORMALS_WGSL : ''}
struct MeshVertex {
  corner: vec3u,
  displacement: vec3f,
  ${normals ? 'gradient: vec3f, crossingDirection: vec3f,' : ''}
}
${
  normals
    ? `fn getMeshVertexDelta(first: MeshVertex, second: MeshVertex) -> vec3f {
  return (vec3f(second.corner) - vec3f(first.corner)) + (second.displacement - first.displacement);
}`
    : ''
}
fn getMeshVertex(cell: vec3u, corners: vec2u, isovalue: f32, minimumWeight: f32) -> MeshVertex {
  let first = MESH_CORNERS[corners.x];
  let second = MESH_CORNERS[corners.y];
  let firstValue = field[fieldOffset + getMeshVoxelIndex(cell + first)];
  let secondValue = field[fieldOffset + getMeshVoxelIndex(cell + second)];
  let interpolation = getMeshEdgeInterpolation(firstValue, secondValue, isovalue);
  let axis = vec3f(second - first);
  let corner = select(first, second, interpolation.fromSecond);
  let displacement = interpolation.fraction * select(axis, -axis, interpolation.fromSecond);
  ${
    normals
      ? `
  let firstGradient = getMeshGradient(cell + first, firstValue, minimumWeight);
  let secondGradient = getMeshGradient(cell + second, secondValue, minimumWeight);
  let direction = ${increasing ? '1.0' : '-1.0'};
  let crossingDirection = select(-axis, axis, getMeshFieldKey(firstValue) < getMeshFieldKey(secondValue));
  let nearGradient = select(firstGradient, secondGradient, interpolation.fromSecond);
  let farGradient = select(secondGradient, firstGradient, interpolation.fromSecond);
  return MeshVertex(corner, displacement,
    direction * ((1.0 - interpolation.fraction) * nearGradient + interpolation.fraction * farGradient),
    direction * crossingDirection);`
      : 'return MeshVertex(corner, displacement);'
  }
}
fn writeMeshVertex(row: u32, vertex: MeshVertex, cell: vec3u${normals ? ', faceNormal: vec3f' : ''}) {
  let origin = getMeshOrigin();
  let cellSize = settings[settingsOffset + 3u];
  let endpoint = fma(vec3f(cell + vertex.corner) + vec3f(0.5), vec3f(cellSize), origin);
  let position = fma(vertex.displacement, vec3f(cellSize), endpoint);
  let word = positionsOffset + row * 3u;
  positions[word] = position.x;
  positions[word + 1u] = position.y;
  positions[word + 2u] = position.z;
  ${
    normals
      ? `
  let fallback = select(vertex.crossingDirection, faceNormal, any(faceNormal != vec3f(0.0)));
  let gradientNormal = getMeshUnitVector(vertex.gradient, fallback);
  let normal = select(gradientNormal, faceNormal, dot(gradientNormal, faceNormal) < 0.0);
  let normalWord = normalsOffset + row * 3u;
  normals[normalWord] = normal.x;
  normals[normalWord + 1u] = normal.y;
  normals[normalWord + 2u] = normal.z;`
      : ''
  }
}
`,
    // contract-allow: single-invocation The classic cube emits at most MAXIMUM_TRIANGLES_PER_CUBE = 5.
    invocationCount: extractionCellCount,
    body: /* wgsl */ `
let caseRow = MESH_CASES[meshCases[meshCasesOffset + index]];
let triangleCount = caseRow.y >> 28u;
if (triangleCount == 0u) { return; }
let firstTriangle = trianglePrefix[trianglePrefixOffset + index] - triangleCount;
if (firstTriangle >= TRIANGLE_CAPACITY) { return; }
let writtenCount = min(triangleCount, TRIANGLE_CAPACITY - firstTriangle);
let cell = getMeshCellLocation(index);
let isoValue = settings[settingsOffset + 4u];
let minimumWeight = settings[settingsOffset + 5u];
for (var triangle = 0u; triangle < ${MAXIMUM_TRIANGLES_PER_CUBE}u; triangle++) {
  if (triangle >= writtenCount) { break; }
  let entry = triangle * 3u;
  let first = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry), isoValue, minimumWeight);
  let second = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry + ${increasing ? '2u' : '1u'}), isoValue, minimumWeight);
  let third = getMeshVertex(cell, getMeshEdgeCorners(caseRow, entry + ${increasing ? '1u' : '2u'}), isoValue, minimumWeight);
  ${
    normals
      ? `let faceNormal = getMeshUnitVector(
    cross(getMeshVertexDelta(first, second), getMeshVertexDelta(first, third)),
    vec3f(0.0)
  );`
      : ''
  }
  let outputTriangle = firstTriangle + triangle;
  let firstVertex = outputTriangle * 3u;
  writeMeshVertex(firstVertex, first, cell${normals ? ', faceNormal' : ''});
  writeMeshVertex(firstVertex + 1u, second, cell${normals ? ', faceNormal' : ''});
  writeMeshVertex(firstVertex + 2u, third, cell${normals ? ', faceNormal' : ''});
  ${extractionCellIndices ? 'extractionCellIndices[extractionCellIndicesOffset + outputTriangle] = index;' : ''}
}
`
  });
}

function getMeshStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    dimensions,
    extractionCellCount,
    capacity,
    fieldStatus,
    parameters,
    output: {
      status: {
        count,
        requiredCount,
        overflow,
        candidateOverflow,
        approximation,
        unresolvedCount,
        precisionCullCount,
        complete
      }
    },
    trianglePrefix
  }: MeshNodeProps & {trianglePrefix?: GraphDataView<'uint32'>}
): GPUCommandNode<Parameters>[] {
  const status = createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: 'marching-cubes-status',
    bindings: [
      ...(trianglePrefix ? [getWGSLKernelBinding('trianglePrefix', trianglePrefix)] : []),
      getWGSLKernelBinding('count', count, 'read_write'),
      getWGSLKernelBinding('requiredCount', requiredCount, 'read_write'),
      getWGSLKernelBinding('overflow', overflow, 'read_write')
    ],
    invocationCount: 1,
    declarations: `override TRIANGLE_CAPACITY: u32;${trianglePrefix ? '\noverride LAST_CELL: u32;' : ''}`,
    constants: {
      TRIANGLE_CAPACITY: capacity,
      ...(trianglePrefix ? {LAST_CELL: extractionCellCount - 1} : {})
    },
    body: /* wgsl */ `
let required = ${trianglePrefix ? 'trianglePrefix[trianglePrefixOffset + LAST_CELL]' : '0u'};
requiredCount[requiredCountOffset] = required;
count[countOffset] = min(required, TRIANGLE_CAPACITY);
overflow[overflowOffset] = select(0u, 1u, required > TRIANGLE_CAPACITY);
`
  });
  const nodes = [status];
  const candidateBindings = (
    [
      ['fieldOverflow', fieldStatus?.overflow],
      ['fieldCandidateOverflow', fieldStatus?.candidateOverflow]
    ] as const
  ).flatMap(([name, view]) => (view ? [getWGSLKernelBinding(name, view)] : []));
  const unresolvedBinding =
    fieldStatus?.unresolvedCount &&
    getWGSLKernelBinding('fieldUnresolvedCount', fieldStatus.unresolvedCount);
  const getValue = (binding: {name: string}) => `${binding.name}[${binding.name}Offset]`;
  const capacityLoss = candidateBindings.map(binding => `${getValue(binding)} != 0u`);

  if (candidateOverflow || approximation || unresolvedCount) {
    const approximationBinding =
      fieldStatus?.approximation &&
      getWGSLKernelBinding('fieldApproximation', fieldStatus.approximation);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-field-loss`,
        operation: OPERATION,
        bindings: [
          ...candidateBindings,
          ...(approximationBinding ? [approximationBinding] : []),
          ...(unresolvedBinding ? [unresolvedBinding] : []),
          ...(candidateOverflow
            ? [getWGSLKernelBinding('meshCandidateOverflow', candidateOverflow, 'read_write')]
            : []),
          ...(approximation
            ? [getWGSLKernelBinding('approximation', approximation, 'read_write')]
            : []),
          ...(unresolvedCount
            ? [getWGSLKernelBinding('unresolvedCount', unresolvedCount, 'read_write')]
            : [])
        ],
        invocationCount: 1,
        body: [
          candidateOverflow &&
            `meshCandidateOverflow[meshCandidateOverflowOffset] = select(0u, 1u, ${capacityLoss.join(' || ') || 'false'});`,
          approximation &&
            `approximation[approximationOffset] = ${approximationBinding ? `select(0u, 1u, ${getValue(approximationBinding)} != 0u)` : '0u'};`,
          unresolvedCount &&
            `unresolvedCount[unresolvedCountOffset] = ${unresolvedBinding ? getValue(unresolvedBinding) : '0u'};`
        ]
          .filter(Boolean)
          .join('\n')
      })
    );
  }
  const fieldPrecisionCount = fieldStatus?.precisionCullCount;
  const precisionBinding =
    fieldPrecisionCount && getWGSLKernelBinding('fieldPrecisionCullCount', fieldPrecisionCount);
  if (precisionCullCount) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-projection-precision`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          ...(precisionBinding ? [precisionBinding] : []),
          getWGSLKernelBinding('precisionCullCount', precisionCullCount, 'read_write')
        ],
        body: `precisionCullCount[precisionCullCountOffset] = ${precisionBinding ? getValue(precisionBinding) : '0u'};`
      })
    );
  }
  if (!complete) return nodes;

  const fieldComplete =
    fieldStatus?.complete && getWGSLKernelBinding('fieldComplete', fieldStatus.complete);
  const liveSettings = extractionCellCount > 0 ? parameters : undefined;
  const [columns, rows, layers] = dimensions;
  const incomplete = [
    ...capacityLoss,
    ...(unresolvedBinding ? [`${getValue(unresolvedBinding)} != 0u`] : []),
    ...(precisionBinding ? [`${getValue(precisionBinding)} != 0u`] : []),
    ...(fieldComplete ? [`${getValue(fieldComplete)} == 0u`] : []),
    ...(trianglePrefix
      ? ['trianglePrefix[trianglePrefixOffset + LAST_CELL] > TRIANGLE_CAPACITY']
      : [])
  ];
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-complete`,
      operation: OPERATION,
      bindings: [
        ...candidateBindings,
        ...(unresolvedBinding ? [unresolvedBinding] : []),
        ...(fieldComplete ? [fieldComplete] : []),
        ...(precisionBinding ? [precisionBinding] : []),
        ...(trianglePrefix ? [getWGSLKernelBinding('trianglePrefix', trianglePrefix)] : []),
        ...(liveSettings ? [getWGSLKernelBinding('settings', liveSettings)] : []),
        getWGSLKernelBinding('complete', complete, 'read_write')
      ],
      invocationCount: 1,
      constants: trianglePrefix
        ? {LAST_CELL: extractionCellCount - 1, TRIANGLE_CAPACITY: capacity}
        : undefined,
      declarations: /* wgsl */ `
${trianglePrefix ? 'override LAST_CELL: u32;\noverride TRIANGLE_CAPACITY: u32;' : ''}
${
  liveSettings
    ? `
${SPLAT_COVARIANCE_WGSL}
${GET_ORDERED_KEY_WGSL}
${MESH_FIELD_KEY_WGSL}
${MESH_ORIGIN_WGSL}
fn getMeshVoxelDimensions() -> vec3u { return vec3u(${columns}u, ${rows}u, ${layers}u); }
`
    : ''
}`,
      body: /* wgsl */ `
complete[completeOffset] = 0u;
${liveSettings ? MESH_SETTINGS_CHECK_WGSL : ''}
complete[completeOffset] = select(1u, 0u, ${incomplete.join(' || ') || 'false'});
`
    })
  );
  return nodes;
}
