// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {FIND_LINE_WGSL} from '../line-segmentize/line-segmentize-kernels';
import {GPU_LINE_NO_SOURCE} from '../line-segmentize/line-segmentize-types';
import {RECTANGLE_CROSSING_WGSL} from './rectangle-crossing-wgsl';

/** Number of float32 elements in a `GPURectangleClip` parameter buffer. */
export const GPU_RECTANGLE_CLIP_PARAMETER_LENGTH = 4;

/**
 * WGSL helpers for line clipping over the bound `positions`, `lineOffsets`, `parameters` and the
 * constants `LINE_COUNT` and `ROW_COUNT`. Track Liang-Barsky faces separately from their rounded
 * parameters so a parameter equal to an endpoint never determines whether pieces join.
 *
 * @internal
 */
const LINE_CLIP_WGSL = /* wgsl */ `
${FIND_LINE_WGSL}
${RECTANGLE_CROSSING_WGSL}

const NO_CLIP_FACE = 4u;

struct LineClip {
  startParameter: f32,
  endParameter: f32,
  startFace: u32,
  endFace: u32,
  kept: u32,
  recoverStart: u32,
  recoverEnd: u32,
}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getLineClipBounds() -> vec4<f32> {
  return vec4<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isOutsideClipFace(order: i32, face: u32) -> bool {
  return select(order > 0i, order < 0i, face < 2u);
}

fn getOutsideFaces(point: vec2<f32>, bounds: vec4<f32>) -> u32 {
  return u32(compareClipCoordinates(point.x, bounds.x) < 0i) |
    (u32(compareClipCoordinates(point.y, bounds.y) < 0i) << 1u) |
    (u32(compareClipCoordinates(point.x, bounds.z) > 0i) << 2u) |
    (u32(compareClipCoordinates(point.y, bounds.w) > 0i) << 3u);
}

// Compare the crossing on one face against the coordinate of another face. The exact
// comparison distinguishes a genuine corner touch from a short interval with equal f32 times.
fn compareClipFaces(
  first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>, face: u32, otherFace: u32
) -> i32 {
  let axis = face & 1u;
  if (axis == (otherFace & 1u)) {
    return compareClipCoordinates(bounds[face], bounds[otherFace]);
  }
  let firstOrdered = select(first, first.yx, axis == 1u);
  let secondOrdered = select(second, second.yx, axis == 1u);
  let reversed = compareClipCoordinates(firstOrdered.x, secondOrdered.x) > 0i;
  return compareRectangleCrossing(select(firstOrdered, secondOrdered, reversed),
    select(secondOrdered, firstOrdered, reversed), bounds[face], bitcast<u32>(bounds[otherFace]), false);
}

fn getExactClipFace(first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>, outside: u32) -> u32 {
  var selected = NO_CLIP_FACE;
  // Every face in this mask excludes the same endpoint. A crossing that still violates
  // another face has entered too early or exited too late, so that other face takes over.
  for (var face = 0u; face < 4u; face++) {
    if ((outside & (1u << face)) == 0u) { continue; }
    if (selected == NO_CLIP_FACE) {
      selected = face;
    } else if (isOutsideClipFace(compareClipFaces(first, second, bounds, selected, face), face)) {
      selected = face;
    }
  }
  return selected;
}

fn refineLineClip(
  first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>,
  outsideStart: u32, outsideEnd: u32, rounded: LineClip, forceRecovery: bool
) -> LineClip {
  let startFace = getExactClipFace(first, second, bounds, outsideStart);
  let endFace = getExactClipFace(first, second, bounds, outsideEnd);
  var kept = false;
  if (startFace == NO_CLIP_FACE) {
    // The first endpoint is already inside. Reject if the exit is that same endpoint.
    kept = compareClipCoordinates(first[endFace & 1u], bounds[endFace]) != 0i;
  } else if (endFace == NO_CLIP_FACE) {
    kept = compareClipCoordinates(second[startFace & 1u], bounds[startFace]) != 0i;
  } else {
    let order = compareClipFaces(first, second, bounds, startFace, endFace);
    kept = order != 0i && !isOutsideClipFace(order, endFace);
  }
  let collapsed = rounded.startParameter >= rounded.endParameter;
  return LineClip(rounded.startParameter, rounded.endParameter, startFace, endFace, u32(kept),
    u32(forceRecovery || collapsed || rounded.recoverStart != 0u || startFace != rounded.startFace),
    u32(forceRecovery || collapsed || rounded.recoverEnd != 0u || endFace != rounded.endFace));
}

fn clipParametersAreClose(first: f32, second: f32) -> bool {
  // With normal interior ratios, leave room for both subtractions and division to round.
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  return max(firstWord, secondWord) - min(firstWord, secondWord) <= 16u;
}

fn getClip(row: u32) -> LineClip {
  let line = findLine(row);
  let rejected = LineClip(0.0, 1.0, NO_CLIP_FACE, NO_CLIP_FACE, 0u, 0u, 0u);
  if (line == NO_LINE || row + 1u >= min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT)) {
    return rejected;
  }
  let first = getPosition(row);
  let second = getPosition(row + 1u);
  if (!isFiniteValue(first.x) || !isFiniteValue(first.y) ||
    !isFiniteValue(second.x) || !isFiniteValue(second.y)) {
    return rejected;
  }
  let bounds = getLineClipBounds();
  let outsideStart = getOutsideFaces(first, bounds);
  let outsideEnd = getOutsideFaces(second, bounds);
  if ((outsideStart & outsideEnd) != 0u) { return rejected; }
  var clip = LineClip(0.0, 1.0, NO_CLIP_FACE, NO_CLIP_FACE, 1u, 0u, 0u);
  let outside = outsideStart | outsideEnd;
  if (outside == 0u) { return clip; }
  if (hasWideClipCoordinates(first, second) ||
    hasSubnormalClipPosition(first) || hasSubnormalClipPosition(second)) {
    return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, true);
  }

  let delta = second - first;
  var ambiguous = false;
  // Visit faces in the original Liang-Barsky order: left, right, bottom, top.
  for (var side = 0u; side < 4u; side++) {
    let face = (side >> 1u) + 2u * (side & 1u);
    let faceBit = 1u << face;
    if ((outside & faceBit) == 0u) { continue; }
    let axis = face & 1u;
    let difference = delta[axis];
    if (!isClipDivisionInRange(difference) || isSubnormalClipCoordinate(bounds[face])) {
      return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, true);
    }
    let parameter = (bounds[face] - first[axis]) / difference;
    ambiguous = ambiguous || !isInteriorClipParameter(parameter);
    if ((outsideStart & faceBit) != 0u) {
      clip.recoverStart = u32(clip.startFace != NO_CLIP_FACE &&
        clipParametersAreClose(parameter, clip.startParameter));
      if (clip.startFace == NO_CLIP_FACE || parameter > clip.startParameter) {
        clip.startFace = face;
        clip.startParameter = parameter;
      }
    } else {
      clip.recoverEnd = u32(clip.endFace != NO_CLIP_FACE &&
        clipParametersAreClose(parameter, clip.endParameter));
      if (clip.endFace == NO_CLIP_FACE || parameter < clip.endParameter) {
        clip.endFace = face;
        clip.endParameter = parameter;
      }
    }
  }
  if (ambiguous || clip.recoverStart != 0u || clip.recoverEnd != 0u ||
    clipParametersAreClose(clip.startParameter, clip.endParameter)) {
    return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, false);
  }
  clip.kept = u32(clip.startParameter < clip.endParameter);
  return clip;
}

fn getLineStart(row: u32) -> u32 {
  return lineOffsets[lineOffsetsOffset + findLine(row)];
}

fn isContinuation(row: u32, clip: LineClip) -> bool {
  if (clip.kept == 0u || clip.startFace != NO_CLIP_FACE || row == 0u || row <= getLineStart(row)) {
    return false;
  }
  let previous = getClip(row - 1u);
  return previous.kept != 0u && previous.endFace == NO_CLIP_FACE;
}
`;

const LINE_CLIP_EMIT_WGSL = /* wgsl */ `
fn getClippedCrossing(row: u32, parameter: f32, face: u32, recover: bool) -> vec2<f32> {
  let first = getPosition(row);
  let second = getPosition(row + 1u);
  let bounds = getLineClipBounds();
  let axis = face & 1u;
  let bound = bounds[face];
  if (recover || !isInteriorClipParameter(parameter)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }

  let point = first + (second - first) * parameter;
  let otherAxis = axis ^ 1u;
  if (compareClipCoordinates(point[otherAxis], bounds[otherAxis]) < 0i ||
    compareClipCoordinates(point[otherAxis], bounds[otherAxis + 2u]) > 0i) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  // Correct a rounded constrained coordinate only when it falls outside the rectangle.
  if (compareClipCoordinates(point[axis], bounds[axis]) < 0i ||
    compareClipCoordinates(point[axis], bounds[axis + 2u]) > 0i) {
    return select(vec2<f32>(bound, point.y), vec2<f32>(point.x, bound), axis == 1u);
  }
  return point;
}
`;

/** Inputs shared by the line clip kernels. @internal */
export type LineClipInputs = {
  operation: string;
  positions: GraphDataView<'float32x2'>;
  lineOffsets: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
};

function getLineClipDeclarations(inputs: LineClipInputs): string {
  return `const LINE_COUNT: u32 = ${inputs.lineOffsets.length - 1}u;
const ROW_COUNT: u32 = ${inputs.positions.length}u;
${LINE_CLIP_WGSL}`;
}

function getLineClipBindings(inputs: LineClipInputs): WGSLKernelBinding[] {
  return [
    {name: 'positions', view: inputs.positions, type: 'f32', access: 'read'},
    {name: 'lineOffsets', view: inputs.lineOffsets, type: 'u32', access: 'read'},
    {name: 'parameters', view: inputs.parameters, type: 'f32', access: 'read'}
  ];
}

/** Per-row output vertex count (0, 1 or 2) and line-start flag of the clipped segments. @internal */
export function createLineClipCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: LineClipInputs & {
    id: string;
    counts: GraphDataView<'uint32'>;
    startFlags: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'line-count',
    bindings: [
      ...getLineClipBindings(props),
      {name: 'counts', view: props.counts, type: 'u32', access: 'read_write'},
      {name: 'startFlags', view: props.startFlags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.positions.length,
    declarations: getLineClipDeclarations(props),
    body: `let clip = getClip(index);
  let continues = isContinuation(index, clip);
  counts[countsOffset + index] = select(0u, select(2u, 1u, continues), clip.kept != 0u);
  startFlags[startFlagsOffset + index] = select(0u, 1u, clip.kept != 0u && !continues);`
  });
}

/** Writes clipped vertices, line starts and optional source lines. @internal */
export function createLineClipEmitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: LineClipInputs & {
    id: string;
    starts: GraphDataView<'uint32'>;
    lineIndices: GraphDataView<'uint32'>;
    outputPositions: GraphDataView<'float32x2'>;
    outputLineOffsets: GraphDataView<'uint32'>;
    outputSourceLineIndices?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const capacity = props.outputPositions.length;
  const lineCapacity = props.outputLineOffsets.length - 1;
  const bindings: WGSLKernelBinding[] = [
    ...getLineClipBindings(props),
    {name: 'starts', view: props.starts, type: 'u32', access: 'read'},
    {name: 'lineIndices', view: props.lineIndices, type: 'u32', access: 'read'},
    {name: 'outPositions', view: props.outputPositions, type: 'f32', access: 'read_write'},
    {name: 'outLineOffsets', view: props.outputLineOffsets, type: 'u32', access: 'read_write'}
  ];
  if (props.outputSourceLineIndices) {
    bindings.push({
      name: 'outSourceLineIndices',
      view: props.outputSourceLineIndices,
      type: 'u32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'line-emit',
    bindings,
    invocationCount: props.positions.length,
    declarations: `${getLineClipDeclarations(props)}
${LINE_CLIP_EMIT_WGSL}
const CAPACITY: u32 = ${capacity}u;
const LINE_CAPACITY: u32 = ${lineCapacity}u;
fn writeVertex(slot: u32, p: vec2<f32>) {
  if (slot < CAPACITY) {
    outPositions[outPositionsOffset + 2u * slot] = p.x;
    outPositions[outPositionsOffset + 2u * slot + 1u] = p.y;
  }
}`,
    body: `let clip = getClip(index);
  if (clip.kept == 0u) {
    return;
  }
  let continues = isContinuation(index, clip);
  // This exclusive scan has already counted the line on continuation rows.
  let lineIndex = lineIndices[lineIndicesOffset + index] - u32(continues);
  if (lineIndex >= LINE_CAPACITY) { return; }
  var slot = starts[startsOffset + index];
  if (!continues) {
    outLineOffsets[outLineOffsetsOffset + lineIndex] = min(slot, CAPACITY);
    ${props.outputSourceLineIndices ? 'outSourceLineIndices[outSourceLineIndicesOffset + lineIndex] = findLine(index);' : ''}
    if (clip.startFace == NO_CLIP_FACE) {
      writeVertex(slot, getPosition(index));
    } else {
      writeVertex(slot, getClippedCrossing(index, clip.startParameter, clip.startFace, clip.recoverStart != 0u));
    }
    slot += 1u;
  }
  if (clip.endFace == NO_CLIP_FACE) {
    writeVertex(slot, getPosition(index + 1u));
  } else {
    writeVertex(slot, getClippedCrossing(index, clip.endParameter, clip.endFace, clip.recoverEnd != 0u));
  }`
  });
}

/**
 * Publishes the overflow flag and the totals
 * `totals = [clamped vertices, clamped lines, vertices, lines]` read by {@link createLineTailNode}.
 * @internal
 */
export function createLineClipPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    capacity: number;
    lineCapacity: number;
    starts: GraphDataView<'uint32'>;
    lineIndices: GraphDataView<'uint32'>;
    totals: GraphDataView<'uint32'>;
    overflow: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'starts', view: props.starts, type: 'u32', access: 'read'},
    {name: 'lineIndices', view: props.lineIndices, type: 'u32', access: 'read'},
    {name: 'totals', view: props.totals, type: 'u32', access: 'read_write'},
    {name: 'overflowOut', view: props.overflow, type: 'u32', access: 'read_write'}
  ];
  const last = props.starts.length - 1;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'line-publish',
    bindings,
    invocationCount: 1,
    declarations: getBinarySearchWGSL('lineIndices'),
    body: `// The final input vertex cannot start a segment, so the exclusive scans end at the totals.
  let vertexTotal = starts[startsOffset + ${last}u];
  let lineTotal = lineIndices[lineIndicesOffset + ${last}u];
  let lineClamped = min(lineTotal, ${props.lineCapacity}u);
  var vertexPrefix = vertexTotal;
  if (lineClamped < lineTotal) {
    // The exclusive scan first counts the rejected line one row after its start.
    let firstRejected = upperBoundLineIndices(0u, ${props.starts.length}u, lineClamped) - 1u;
    vertexPrefix = starts[startsOffset + firstRejected];
  }
  totals[totalsOffset] = min(vertexPrefix, ${props.capacity}u);
  totals[totalsOffset + 1u] = lineClamped;
  totals[totalsOffset + 2u] = vertexTotal;
  totals[totalsOffset + 3u] = lineTotal;
  overflowOut[overflowOutOffset] = select(0u, 1u, vertexTotal > ${props.capacity}u || lineTotal > ${props.lineCapacity}u);`
  });
}

/**
 * Fills the unused tail of `lineOffsets` (lines at or after `totals[1]`) with the vertex count,
 * and optional source lines with `GPU_LINE_NO_SOURCE`, and writes the line and vertex counts from
 * the totals of {@link createLineClipPublishNode}.
 *
 * @internal
 */
export function createLineTailNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    totals: GraphDataView<'uint32'>;
    lineOffsets: GraphDataView<'uint32'>;
    sourceLineIndices?: GraphDataView<'uint32'>;
    count: GraphDataView<'uint32'>;
    requiredCount?: GraphDataView<'uint32'>;
    vertexCount?: GraphDataView<'uint32'>;
    requiredVertexCount?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'totals', view: props.totals, type: 'u32', access: 'read'},
    {name: 'lineOffsets', view: props.lineOffsets, type: 'u32', access: 'read_write'}
  ];
  // Each status scalar is written from its `totals` word on the first invocation.
  const scalars = [
    ['count', props.count, 1],
    ['requiredCount', props.requiredCount, 3],
    ['vertexCount', props.vertexCount, 0],
    ['requiredVertexCount', props.requiredVertexCount, 2]
  ] as const;
  const scalarWrites: string[] = [];
  for (const [name, view, word] of scalars) {
    if (view) {
      bindings.push({name: `${name}Out`, view, type: 'u32', access: 'read_write'});
      scalarWrites.push(`${name}Out[${name}OutOffset] = totals[totalsOffset + ${word}u];`);
    }
  }
  if (props.sourceLineIndices) {
    bindings.push({
      name: 'sourceLineIndices',
      view: props.sourceLineIndices,
      type: 'u32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'line-tail',
    bindings,
    invocationCount: props.lineOffsets.length,
    body: `if (index == 0u) {
    ${scalarWrites.join('\n    ')}
  }
  if (index >= totals[totalsOffset + 1u]) {
    lineOffsets[lineOffsetsOffset + index] = totals[totalsOffset];
    ${props.sourceLineIndices ? `if (index < ${props.sourceLineIndices.length}u) {\n      sourceLineIndices[sourceLineIndicesOffset + index] = ${GPU_LINE_NO_SOURCE}u;\n    }` : ''}
  }`
  });
}

/** Properties of one Sutherland-Hodgman stage. @internal */
export type PolygonStageInputs = {
  id: string;
  operation: string;
  /** Optional integer turns; longitude is reconstructed only in registers. */
  positionTurns?: GraphDataView<'sint32'>;
  /** Whole-turn copy subtracted while reading a wrapped source. Default zero. */
  longitudeCopy?: number;
  /** Boundary index: 0 left, 1 right, 2 bottom, 3 top. */
  boundary: number;
  positions: GraphDataView<'float32x2'>;
  ringOffsets: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  /** Optional input-ring mask for rings with nonfinite vertices. */
  invalidRings?: GraphDataView<'uint32'>;
};

/** Marks rings that contain a nonfinite vertex. The graph clears the mask before this dispatch. @internal */
export function createPolygonInvalidRingsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Pick<PolygonStageInputs, 'id' | 'operation' | 'positions' | 'ringOffsets'> & {
    invalidRings: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'polygon-invalid-rings',
    bindings: [
      {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
      {name: 'lineOffsets', view: props.ringOffsets, type: 'u32', access: 'read'},
      {name: 'invalidRings', view: props.invalidRings, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.positions.length,
    declarations: `const LINE_COUNT: u32 = ${props.ringOffsets.length - 1}u;
${FIND_LINE_WGSL}
${IS_FINITE_VALUE_WGSL}`,
    body: `let word = positionsOffset + 2u * index;
  if (!isFiniteValue(positions[word]) || !isFiniteValue(positions[word + 1u])) {
    let ring = findLine(index);
    if (ring != NO_LINE) { atomicStore(&invalidRings[invalidRingsOffset + ring], 1u); }
  }`
  });
}

const POLYGON_STAGE_WGSL = /* wgsl */ `
${FIND_LINE_WGSL}
${RECTANGLE_CROSSING_WGSL}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

const BOUND_SLOTS = array<u32, 4>(0u, 2u, 1u, 3u);

fn getBound() -> f32 {
  // left x >= minX, right x <= maxX, bottom y >= minY, top y <= maxY
  return parameters[parametersOffset + BOUND_SLOTS[BOUNDARY]];
}

fn isInside(p: vec2<f32>) -> bool {
  let order = compareClipCoordinates(p[BOUNDARY >> 1u], getBound());
  return select(order <= 0i, order >= 0i, (BOUNDARY & 1u) == 0u);
}

// Previous vertex of the ring that owns \`row\`, or false when the row is outside every ring.
fn getRingPrevious(row: u32) -> vec3<f32> {
  let ring = findLine(row);
  if (ring == NO_LINE || isInvalidRing(ring)) {
    return vec3<f32>(0.0);
  }
  let start = lineOffsets[lineOffsetsOffset + ring];
  let end = min(lineOffsets[lineOffsetsOffset + ring + 1u], INPUT_ROWS);
  let previous = getPosition(select(row - 1u, end - 1u, row == start));
  return vec3<f32>(previous, 1.0);
}
`;

const POLYGON_STAGE_EMIT_WGSL = /* wgsl */ `
// Keep the original lexicographic interpolation direction for both windings: shared edges
// must produce matching positions even when adjacent rings walk in opposite directions.
fn getIntersection(start: vec2<f32>, end: vec2<f32>) -> vec2<f32> {
  let bound = getBound();
  let axis = BOUNDARY >> 1u;
  let otherAxis = axis ^ 1u;
  let horizontalOrder = compareClipCoordinates(end.x, start.x);
  let swap = horizontalOrder < 0i ||
    (horizontalOrder == 0i && compareClipCoordinates(end.y, start.y) < 0i);
  let first = select(start, end, swap);
  let second = select(end, start, swap);
  if (hasWideClipCoordinates(first, second) || hasSubnormalClipPosition(first) ||
    hasSubnormalClipPosition(second) || isSubnormalClipCoordinate(bound)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let difference = second[axis] - first[axis];
  if (!isClipDivisionInRange(difference)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let parameter = (bound - first[axis]) / difference;
  if (!isInteriorClipParameter(parameter)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let freeCoordinate = first[otherAxis] + parameter * (second[otherAxis] - first[otherAxis]);
  if (losesPolygonCrossingPrecision(first, second, bound, axis, parameter, freeCoordinate)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  return select(vec2<f32>(bound, freeCoordinate), vec2<f32>(freeCoordinate, bound), axis == 1u);
}
`;

function getStageDeclarations(props: PolygonStageInputs): string {
  return `const BOUNDARY: u32 = ${props.boundary}u;
const LINE_COUNT: u32 = ${props.ringOffsets.length - 1}u;
const INPUT_ROWS: u32 = ${props.positions.length}u;
fn isInvalidRing(ring: u32) -> bool {
  ${props.invalidRings ? 'return invalidRings[invalidRingsOffset + ring] != 0u;' : 'return false;'}
}
${
  props.positionTurns
    ? POLYGON_STAGE_WGSL.replace(
        'positions[positionsOffset + 2u * row],',
        `positions[positionsOffset + 2u * row] + 360.0 * f32(positionTurns[positionTurnsOffset + row] - ${props.longitudeCopy ?? 0}i),`
      )
    : POLYGON_STAGE_WGSL
}`;
}

function getStageBindings(props: PolygonStageInputs): WGSLKernelBinding[] {
  return [
    {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
    {name: 'lineOffsets', view: props.ringOffsets, type: 'u32', access: 'read'},
    {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
    ...(props.invalidRings
      ? [
          {
            name: 'invalidRings',
            view: props.invalidRings,
            type: 'u32' as const,
            access: 'read' as const
          }
        ]
      : []),
    ...(props.positionTurns
      ? [
          {
            name: 'positionTurns',
            view: props.positionTurns,
            type: 'i32' as const,
            access: 'read' as const
          }
        ]
      : [])
  ];
}

/** Per-vertex output count (0, 1 or 2) of one Sutherland-Hodgman stage. @internal */
export function createPolygonStageCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PolygonStageInputs & {counts: GraphDataView<'uint32'>}
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'polygon-count',
    bindings: [
      ...getStageBindings(props),
      {name: 'counts', view: props.counts, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.positions.length,
    declarations: getStageDeclarations(props),
    body: `let previous = getRingPrevious(index);
  var count = 0u;
  if (previous.z != 0.0) {
    let endInside = isInside(getPosition(index));
    let startInside = isInside(previous.xy);
    count = select(select(0u, 1u, startInside), select(2u, 1u, startInside), endInside);
  }
  counts[countsOffset + index] = count;`
  });
}

/** Emits the vertices of one Sutherland-Hodgman stage. @internal */
export function createPolygonStageEmitNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PolygonStageInputs & {
    starts: GraphDataView<'uint32'>;
    outputPositions: GraphDataView<'float32x2'>;
    /** Wrapped output paired with integer turns, including intermediate clip stages. */
    outputTurns?: GraphDataView<'sint32'>;
  }
): GPUCommandNode<Parameters> {
  const capacity = props.outputPositions.length;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'polygon-emit',
    bindings: [
      ...getStageBindings(props),
      {name: 'starts', view: props.starts, type: 'u32', access: 'read'},
      {name: 'outPositions', view: props.outputPositions, type: 'f32', access: 'read_write'},
      ...(props.outputTurns
        ? [
            {
              name: 'outputTurns',
              view: props.outputTurns,
              type: 'i32' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ],
    invocationCount: props.positions.length,
    declarations: `${getStageDeclarations(props)}
${POLYGON_STAGE_EMIT_WGSL}
const CAPACITY: u32 = ${capacity}u;
fn writeVertex(slot: u32, p: vec2<f32>) {
  if (slot < CAPACITY) {
    ${
      props.outputTurns
        ? `let turn = select(i32(floor((p.x + 180.0) / 360.0)), 0i, abs(p.x) <= 180.0);
    outPositions[outPositionsOffset + 2u * slot] = p.x - 360.0 * f32(turn);
    outputTurns[outputTurnsOffset + slot] = turn;`
        : 'outPositions[outPositionsOffset + 2u * slot] = p.x;'
    }
    outPositions[outPositionsOffset + 2u * slot + 1u] = p.y;
  }
}
fn writeKeptVertex(slot: u32, row: u32, position: vec2<f32>) {
  ${
    props.positionTurns && props.outputTurns
      ? `if (slot < CAPACITY) {
    // Copy the original bits; reconstructing then wrapping a kept vertex loses precision.
    outPositions[outPositionsOffset + 2u * slot] = positions[positionsOffset + 2u * row];
    outPositions[outPositionsOffset + 2u * slot + 1u] = positions[positionsOffset + 2u * row + 1u];
    outputTurns[outputTurnsOffset + slot] = positionTurns[positionTurnsOffset + row] - ${props.longitudeCopy ?? 0}i;
  }`
      : 'writeVertex(slot, position);'
  }
}`,
    body: `let previous = getRingPrevious(index);
  if (previous.z == 0.0) {
    return;
  }
  let end = getPosition(index);
  let endInside = isInside(end);
  let startInside = isInside(previous.xy);
  var slot = starts[startsOffset + index];
  if (endInside) {
    if (!startInside) {
      writeVertex(slot, getIntersection(previous.xy, end));
      slot += 1u;
    }
    writeKeptVertex(slot, index, end);
  } else if (startInside) {
    writeVertex(slot, getIntersection(previous.xy, end));
  }`
  });
}

/**
 * Maps the input ring offsets of one stage to output ring offsets through the scanned counts and
 * records the stage's overflow flag.
 *
 * @internal
 */
export function createPolygonStageOffsetsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    capacity: number;
    inputOffsets: GraphDataView<'uint32'>;
    starts: GraphDataView<'uint32'>;
    counts: GraphDataView<'uint32'>;
    outputOffsets: GraphDataView<'uint32'>;
    stageFlags: GraphDataView<'uint32'>;
    stage: number;
  }
): GPUCommandNode<Parameters> {
  const rows = props.starts.length;
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'polygon-offsets',
    bindings: [
      {name: 'inputOffsets', view: props.inputOffsets, type: 'u32', access: 'read'},
      {name: 'starts', view: props.starts, type: 'u32', access: 'read'},
      {name: 'counts', view: props.counts, type: 'u32', access: 'read'},
      {name: 'outputOffsets', view: props.outputOffsets, type: 'u32', access: 'read_write'},
      {name: 'stageFlags', view: props.stageFlags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.outputOffsets.length,
    declarations: `const ROWS: u32 = ${rows}u;
const CAPACITY: u32 = ${props.capacity}u;`,
    body: `let total = starts[startsOffset + ROWS - 1u] + counts[countsOffset + ROWS - 1u];
  let row = inputOffsets[inputOffsetsOffset + index];
  let mapped = select(total, starts[startsOffset + min(row, ROWS - 1u)], row < ROWS);
  outputOffsets[outputOffsetsOffset + index] = min(mapped, CAPACITY);
  if (index == 0u) {
    stageFlags[stageFlagsOffset + ${props.stage}u] = total;
  }`
  });
}

/**
 * Publishes the accumulated overflow and the optional clamped vertex count and required vertex
 * count (exact or supplied bound).
 * @internal
 */
export function createPolygonPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    capacity: number;
    stageFlags: GraphDataView<'uint32'>;
    overflow: GraphDataView<'uint32'>;
    vertexCount?: GraphDataView<'uint32'>;
    requiredVertexCount?: GraphDataView<'uint32'>;
    /** Stage-flags word holding a caller-computed resize bound; defaults to the final total (3). */
    requiredVertexCountIndex?: number;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'stageFlags', view: props.stageFlags, type: 'u32', access: 'read'},
    {name: 'overflowOut', view: props.overflow, type: 'u32', access: 'read_write'}
  ];
  if (props.vertexCount) {
    bindings.push({name: 'countOut', view: props.vertexCount, type: 'u32', access: 'read_write'});
  }
  if (props.requiredVertexCount) {
    bindings.push({
      name: 'totalOut',
      view: props.requiredVertexCount,
      type: 'u32',
      access: 'read_write'
    });
  }
  // stageFlags holds each stage's unclamped total; any stage above capacity truncated the result.
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'polygon-publish',
    bindings,
    invocationCount: 1,
    body: `let finalTotal = stageFlags[stageFlagsOffset + 3u];
  let overflow = stageFlags[stageFlagsOffset] > ${props.capacity}u ||
    stageFlags[stageFlagsOffset + 1u] > ${props.capacity}u ||
    stageFlags[stageFlagsOffset + 2u] > ${props.capacity}u ||
    finalTotal > ${props.capacity}u;
  overflowOut[overflowOutOffset] = select(0u, 1u, overflow);
  ${props.vertexCount ? `countOut[countOutOffset] = min(finalTotal, ${props.capacity}u);` : ''}
  ${props.requiredVertexCount ? `totalOut[totalOutOffset] = stageFlags[stageFlagsOffset + ${props.requiredVertexCountIndex ?? 3}u];` : ''}`
  });
}
