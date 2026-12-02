// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Shared local lattice indexing. @internal */
export const LABEL_SURFACE_NETS_GRID_WGSL = /* wgsl */ `
override LABEL_COLUMNS: u32;
override LABEL_ROWS: u32;
const LABEL_AXIS_COUNT = 3u;
const LABEL_CORNER_COUNT = 8u;
const LABEL_AXIS_STEPS = array<vec3u, 3>(vec3u(1, 0, 0), vec3u(0, 1, 0), vec3u(0, 0, 1));

fn getLabelCellLocation(row: u32) -> vec3u {
  let columns = LABEL_COLUMNS - 1u;
  let rows = LABEL_ROWS - 1u;
  return vec3u(row % columns, (row / columns) % rows, row / (columns * rows));
}

fn getLabelCellRow(cell: vec3u) -> u32 {
  return cell.x + (LABEL_COLUMNS - 1u) * (cell.y + (LABEL_ROWS - 1u) * cell.z);
}
`;

/** Label lookup. Classification maps missing validity words to the missing-label sentinel. @internal */
export function getLabelSurfaceNetsSamplesWGSL(hasValidity = false): string {
  return /* wgsl */ `
const LABEL_MISSING_SAMPLE = 0xffffffffu;

fn getLabelSample(sampleLocation: vec3u) -> u32 {
  let row = sampleLocation.x + LABEL_COLUMNS * (sampleLocation.y + LABEL_ROWS * sampleLocation.z);
  ${hasValidity ? 'if (validity[validityOffset + row] == 0u) { return LABEL_MISSING_SAMPLE; }' : ''}
  return labels[labelsOffset + row];
}
`;
}

/** Mean of the midpoints and smoothing stencil for a single cell. @internal */
export const LABEL_SURFACE_NETS_CLASSIFY_BODY = /* wgsl */ `
vertexFlags[vertexFlagsOffset + index] = 0u;
stencils[stencilsOffset + index] = 0u;
let cell = getLabelCellLocation(index);
let corners = array<u32, 8>(
  getLabelSample(cell),
  getLabelSample(cell + vec3u(1, 0, 0)),
  getLabelSample(cell + vec3u(0, 1, 0)),
  getLabelSample(cell + vec3u(1, 1, 0)),
  getLabelSample(cell + vec3u(0, 0, 1)),
  getLabelSample(cell + vec3u(1, 0, 1)),
  getLabelSample(cell + vec3u(0, 1, 1)),
  getLabelSample(cell + vec3u(1, 1, 1))
);
var hasDifferentLabels = false;
// contract-allow: single-invocation A cell has exactly eight sample corners.
for (var corner = 0u; corner < LABEL_CORNER_COUNT; corner++) {
  if (corners[corner] == LABEL_MISSING_SAMPLE) { return; }
  hasDifferentLabels = hasDifferentLabels || corners[corner] != corners[0];
}
if (!hasDifferentLabels) { return; }

var twiceMidpointSum = vec3u(0u);
var crossingCount = 0u;
var faces = 0u;
// contract-allow: single-invocation A cell has exactly three edge axes.
for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
  let axisBit = 1u << axis;
  let firstPerpendicular = (axis + 1u) % LABEL_AXIS_COUNT;
  let secondPerpendicular = (axis + 2u) % LABEL_AXIS_COUNT;
  // contract-allow: single-invocation This loop visits at most eight corners of the cell.
  for (var corner = 0u; corner < LABEL_CORNER_COUNT; corner++) {
    if ((corner & axisBit) != 0u || corners[corner] == corners[corner | axisBit]) { continue; }
    let cornerLocation = vec3u(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
    twiceMidpointSum += 2u * cornerLocation + LABEL_AXIS_STEPS[axis];
    crossingCount++;
    // An edge belongs to one side of each perpendicular axis.
    faces |= 1u << (2u * firstPerpendicular + cornerLocation[firstPerpendicular]);
    faces |= 1u << (2u * secondPerpendicular + cornerLocation[secondPerpendicular]);
  }
}
let position = vec3f(cell) + vec3f(twiceMidpointSum) / f32(2u * crossingCount);
let word = positionStateOffset + 3u * index;
positionState[word] = position.x;
positionState[word + 1u] = position.y;
positionState[word + 2u] = position.z;
vertexFlags[vertexFlagsOffset + index] = 1u;
stencils[stencilsOffset + index] = faces;
`;

/** Positive-axis winding and ownership by the highest incident cell row. @internal */
export const LABEL_SURFACE_NETS_QUADS_WGSL = /* wgsl */ `
fn getLabelQuadOtherCells(cell: vec3u, axis: u32) -> vec3u {
  // Cyclic axis order makes the first step crossed with the second point along the edge.
  let first = LABEL_AXIS_STEPS[(axis + 1u) % LABEL_AXIS_COUNT];
  let second = LABEL_AXIS_STEPS[(axis + 2u) % LABEL_AXIS_COUNT];
  return vec3u(
    getLabelCellRow(cell - first),
    getLabelCellRow(cell - first - second),
    getLabelCellRow(cell - second)
  );
}
`;

/** Count the quads owned by this cell and cache their axes. @internal */
export const LABEL_SURFACE_NETS_QUAD_COUNT_BODY = /* wgsl */ `
var axes = 0u;
if (vertexFlags[vertexFlagsOffset + index] != 0u) {
  let cell = getLabelCellLocation(index);
  let firstLabel = getLabelSample(cell);
  // contract-allow: single-invocation A cell owns at most one quad per axis.
  for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
    let firstPerpendicular = (axis + 1u) % LABEL_AXIS_COUNT;
    let secondPerpendicular = (axis + 2u) % LABEL_AXIS_COUNT;
    if (cell[firstPerpendicular] == 0u || cell[secondPerpendicular] == 0u ||
        firstLabel == getLabelSample(cell + LABEL_AXIS_STEPS[axis])) { continue; }
    let cells = getLabelQuadOtherCells(cell, axis);
    if (vertexFlags[vertexFlagsOffset + cells.x] != 0u &&
        vertexFlags[vertexFlagsOffset + cells.y] != 0u &&
        vertexFlags[vertexFlagsOffset + cells.z] != 0u) {
      axes |= 1u << axis;
    }
  }
}
quadAxes[quadAxesOffset + index] = axes;
triangleCounts[triangleCountsOffset + index] = 2u * countOneBits(axes);
`;

/** Propose one cell-constrained Jacobi move per active vertex. @internal */
export const LABEL_SURFACE_NETS_PROPOSE_SMOOTHING_BODY = /* wgsl */ `
let stencil = stencils[stencilsOffset + index];
if (stencil == 0u) { return; }
let cell = getLabelCellLocation(index);
let cellShape = vec3u(LABEL_COLUMNS - 1u, LABEL_ROWS - 1u, LABEL_LAYERS - 1u);
let position = loadLabelPosition(index);
var displacement = vec3f(0.0);
var neighborCount = 0u;
// contract-allow: single-invocation A cell has at most six face neighbors.
for (var face = 0u; face < 2u * LABEL_AXIS_COUNT; face++) {
  if ((stencil & (1u << face)) == 0u) { continue; }
  let axis = face / 2u;
  let positive = (face & 1u) != 0u;
  if ((!positive && cell[axis] == 0u) || (positive && cell[axis] + 1u >= cellShape[axis])) {
    continue;
  }
  let step = LABEL_AXIS_STEPS[axis];
  let neighbor = select(cell - step, cell + step, positive);
  let neighborRow = getLabelCellRow(neighbor);
  if (stencils[stencilsOffset + neighborRow] != 0u) {
    displacement += loadLabelPosition(neighborRow) - position;
    neighborCount++;
  }
}
let cellLower = vec3f(cell);
let next = clamp(
  position + displacement / f32(2u * max(neighborCount, 1u)), cellLower, cellLower + vec3f(1.0)
);
let word = proposedPositionsOffset + 3u * index;
proposedPositions[word] = next.x;
proposedPositions[word + 1u] = next.y;
proposedPositions[word + 2u] = next.z;
`;

/** Test a proposed move against incident triangles in positive-axis order. @internal */
export const LABEL_SURFACE_NETS_CHECK_WINDING_WGSL = /* wgsl */ `
fn loadLabelProposal(row: u32) -> vec3f {
  let word = proposedPositionsOffset + 3u * row;
  return vec3f(proposedPositions[word], proposedPositions[word + 1u], proposedPositions[word + 2u]);
}

fn hasNonnegativeAxisWinding(first: vec2f, second: vec2f) -> bool {
  return first.x * second.y >= first.y * second.x;
}

fn labelTriangleAllowsMove(row: u32, triangle: vec3u, axis: u32, proposal: vec3f) -> bool {
  // Rotate the triangle cyclically so the moving vertex is at the origin of both edges.
  var others = triangle.yz;
  if (triangle.y == row) {
    others = triangle.zx;
  } else if (triangle.z == row) {
    others = triangle.xy;
  } else if (triangle.x != row) {
    return true;
  }
  let firstAxis = (axis + 1u) % LABEL_AXIS_COUNT;
  let secondAxis = (axis + 2u) % LABEL_AXIS_COUNT;
  let first = loadLabelPosition(others.x) - proposal;
  let second = loadLabelPosition(others.y) - proposal;
  let proposedFirst = loadLabelProposal(others.x) - proposal;
  let proposedSecond = loadLabelProposal(others.y) - proposal;
  let firstEdge = vec2f(first[firstAxis], first[secondAxis]);
  let secondEdge = vec2f(second[firstAxis], second[secondAxis]);
  let proposedFirstEdge = vec2f(proposedFirst[firstAxis], proposedFirst[secondAxis]);
  let proposedSecondEdge = vec2f(proposedSecond[firstAxis], proposedSecond[secondAxis]);
  // Either neighbor may independently reject its move, including because of another quad.
  return hasNonnegativeAxisWinding(firstEdge, secondEdge) &&
    hasNonnegativeAxisWinding(proposedFirstEdge, secondEdge) &&
    hasNonnegativeAxisWinding(firstEdge, proposedSecondEdge) &&
    hasNonnegativeAxisWinding(proposedFirstEdge, proposedSecondEdge);
}

fn labelMovePreservesWinding(row: u32, proposal: vec3f) -> bool {
  let cell = getLabelCellLocation(row);
  let cellShape = vec3u(LABEL_COLUMNS - 1u, LABEL_ROWS - 1u, LABEL_LAYERS - 1u);
  // contract-allow: single-invocation There are three possible incident edge axes per cell.
  for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
    let first = LABEL_AXIS_STEPS[(axis + 1u) % LABEL_AXIS_COUNT];
    let second = LABEL_AXIS_STEPS[(axis + 2u) % LABEL_AXIS_COUNT];
    // contract-allow: single-invocation Each cell has four edges along a given axis.
    for (var corner = 0u; corner < 4u; corner++) {
      let ownerCell = cell + (corner & 1u) * first + (corner >> 1u) * second;
      if (any(ownerCell >= cellShape)) { continue; }
      let owner = getLabelCellRow(ownerCell);
      if ((quadAxes[quadAxesOffset + owner] & (1u << axis)) == 0u) { continue; }
      let cells = getLabelQuadOtherCells(ownerCell, axis);
      // Emission reverses both triangles for decreasing labels. Testing the positive-axis
      // order here is equivalent and lets this pass use only the cached quad axes.
      if (!labelTriangleAllowsMove(row, vec3u(owner, cells.xy), axis, proposal) ||
          !labelTriangleAllowsMove(row, vec3u(owner, cells.yz), axis, proposal)) {
        return false;
      }
    }
  }
  return true;
}
`;

/** Commit moves that preserve winding and record actual float32 changes. @internal */
export const LABEL_SURFACE_NETS_ACCEPT_SMOOTHING_BODY = /* wgsl */ `
changed[changedOffset + index] = 0u;
if (stencils[stencilsOffset + index] == 0u) { return; }
let position = loadLabelPosition(index);
var next = loadLabelProposal(index);
if (any(next != position) && !labelMovePreservesWinding(index, next)) {
  next = position;
}
let word = nextPositionsOffset + 3u * index;
nextPositions[word] = next.x;
nextPositions[word + 1u] = next.y;
nextPositions[word + 2u] = next.z;
changed[changedOffset + index] = select(0u, 1u, any(next != position));
`;

/** Packed state position load for smoothing and vertex emission. @internal */
export const LABEL_SURFACE_NETS_LOAD_POSITION_WGSL = /* wgsl */ `
fn loadLabelPosition(row: u32) -> vec3f {
  let word = positionStateOffset + 3u * row;
  return vec3f(positionState[word], positionState[word + 1u], positionState[word + 2u]);
}
`;

/** Writes a safe prefix of the already-counted triangles, and their exact label IDs. @internal */
export const LABEL_SURFACE_NETS_TRIANGLES_BODY = /* wgsl */ `
let axes = quadAxes[quadAxesOffset + index];
if (axes == 0u) { return; }
let ownerVertex = vertexPrefix[vertexPrefixOffset + index] - 1u;
if (ownerVertex >= VERTEX_CAPACITY) { return; }
var row = trianglePrefix[trianglePrefixOffset + index] - 2u * countOneBits(axes);
if (row >= TRIANGLE_CAPACITY) { return; }
let cell = getLabelCellLocation(index);
let firstLabel = getLabelSample(cell);
// contract-allow: single-invocation A cell owns at most one quad per axis.
for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
  if ((axes & (1u << axis)) == 0u) { continue; }
  let cells = getLabelQuadOtherCells(cell, axis);
  let vertices = vec3u(
    vertexPrefix[vertexPrefixOffset + cells.x],
    vertexPrefix[vertexPrefixOffset + cells.y],
    vertexPrefix[vertexPrefixOffset + cells.z]
  ) - vec3u(1u);
  let secondLabel = getLabelSample(cell + LABEL_AXIS_STEPS[axis]);
  let forward = firstLabel < secondLabel;
  let first = select(vertices.z, vertices.x, forward);
  let last = select(vertices.x, vertices.z, forward);
  let lowLabel = min(firstLabel, secondLabel);
  let highLabel = max(firstLabel, secondLabel);
  writeLabelTriangle(row, vec3u(ownerVertex, first, vertices.y), lowLabel, highLabel, index);
  row++;
  if (row >= TRIANGLE_CAPACITY) { return; }
  writeLabelTriangle(row, vec3u(ownerVertex, vertices.y, last), lowLabel, highLabel, index);
  row++;
  if (row >= TRIANGLE_CAPACITY) { return; }
}
`;

/** Packs a triangle, its material pair and its provenance into caller destinations. @internal */
export const LABEL_SURFACE_NETS_WRITE_TRIANGLE_WGSL = /* wgsl */ `
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;

fn writeLabelTriangle(row: u32, indices: vec3u, lowLabel: u32, highLabel: u32, cellRow: u32) {
  let triangleWord = trianglesOffset + 3u * row;
  triangles[triangleWord] = indices.x;
  triangles[triangleWord + 1u] = indices.y;
  triangles[triangleWord + 2u] = indices.z;
  let pairWord = labelPairsOffset + 2u * row;
  labelPairs[pairWord] = lowLabel;
  labelPairs[pairWord + 1u] = highLabel;
  sourceCellRows[sourceCellRowsOffset + row] = cellRow;
}
`;
