// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {FIND_LINE_WGSL} from '../line-segmentize/line-segmentize-kernels';
import {GPU_LINE_NO_SOURCE} from '../line-segmentize/line-segmentize-types';

/** Number of float32 elements in a `GPURectangleClip` parameter buffer. */
export const GPU_RECTANGLE_CLIP_PARAMETER_LENGTH = 4;

/**
 * WGSL helpers for line clipping over the bound `positions`, `lineOffsets`, `parameters` and the
 * constants `LINE_COUNT` and `ROW_COUNT`: `getClip(row)` returns `(t0, t1, kept)` for the segment
 * starting at `row` (Liang-Barsky), and `isContinuation(row)` whether the clipped segment extends
 * the clipped segment before it (same line, previous kept and unclipped at its end, this one
 * unclipped at its start).
 *
 * @internal
 */
const LINE_CLIP_WGSL = /* wgsl */ `
${FIND_LINE_WGSL}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getClip(row: u32) -> vec3<f32> {
  let line = findLine(row);
  if (line == NO_LINE || row + 1u >= min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT)) {
    return vec3<f32>(0.0);
  }
  let a = getPosition(row);
  let d = getPosition(row + 1u) - a;
  let lower = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let upper = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  var t0 = 0.0;
  var t1 = 1.0;
  var p = array<f32, 4>(-d.x, d.x, -d.y, d.y);
  var q = array<f32, 4>(a.x - lower.x, upper.x - a.x, a.y - lower.y, upper.y - a.y);
  for (var side = 0u; side < 4u; side++) {
    if (p[side] == 0.0) {
      if (q[side] < 0.0) {
        return vec3<f32>(0.0);
      }
    } else {
      let r = q[side] / p[side];
      if (p[side] < 0.0) {
        if (r > t1) {
          return vec3<f32>(0.0);
        }
        t0 = max(t0, r);
      } else {
        if (r < t0) {
          return vec3<f32>(0.0);
        }
        t1 = min(t1, r);
      }
    }
  }
  // A single touching point is not a segment, except a genuinely zero-length input segment.
  if (t1 < t0 || (t1 == t0 && (d.x != 0.0 || d.y != 0.0))) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(t0, t1, 1.0);
}

fn getLineStart(row: u32) -> u32 {
  return lineOffsets[lineOffsetsOffset + findLine(row)];
}

fn isContinuation(row: u32, clip: vec3<f32>) -> bool {
  if (clip.z == 0.0 || row == 0u || row <= getLineStart(row)) {
    return false;
  }
  let previous = getClip(row - 1u);
  return previous.z != 0.0 && previous.y == 1.0 && clip.x == 0.0;
}

fn getClippedStart(row: u32, clip: vec3<f32>) -> vec2<f32> {
  let a = getPosition(row);
  return select(a + (getPosition(row + 1u) - a) * clip.x, a, clip.x == 0.0);
}

fn getClippedEnd(row: u32, clip: vec3<f32>) -> vec2<f32> {
  let a = getPosition(row);
  let b = getPosition(row + 1u);
  return select(a + (b - a) * clip.y, b, clip.y == 1.0);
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
  counts[countsOffset + index] = select(0u, select(2u, 1u, continues), clip.z != 0.0);
  startFlags[startFlagsOffset + index] = select(0u, 1u, clip.z != 0.0 && !continues);`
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
const CAPACITY: u32 = ${capacity}u;
const LINE_CAPACITY: u32 = ${lineCapacity}u;
fn writeVertex(slot: u32, p: vec2<f32>) {
  if (slot < CAPACITY) {
    outPositions[outPositionsOffset + 2u * slot] = p.x;
    outPositions[outPositionsOffset + 2u * slot + 1u] = p.y;
  }
}`,
    body: `let clip = getClip(index);
  if (clip.z == 0.0) {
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
    writeVertex(slot, getClippedStart(index, clip));
    slot += 1u;
  }
  writeVertex(slot, getClippedEnd(index, clip));`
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
};

const POLYGON_STAGE_WGSL = /* wgsl */ `
${FIND_LINE_WGSL}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

const BOUND_SLOTS = array<u32, 4>(0u, 2u, 1u, 3u);

fn getBound() -> f32 {
  // left x >= minX, right x <= maxX, bottom y >= minY, top y <= maxY
  return parameters[parametersOffset + BOUND_SLOTS[BOUNDARY]];
}

fn isInside(p: vec2<f32>) -> bool {
  let bound = getBound();
  switch (BOUNDARY) {
    case 0u: { return p.x >= bound; }
    case 1u: { return p.x <= bound; }
    case 2u: { return p.y >= bound; }
    default: { return p.y <= bound; }
  }
}

// Crossing of edge s -> e with the stage's boundary line. The interpolation always runs from the
// lexicographically smaller endpoint (x, then y), whichever way the ring walks the edge: two
// polygons that share an edge walk it in opposite directions, and interpolating from each one's
// own start gave clip points one f32 step apart, which breaks exact vertex matching downstream.
fn getIntersection(s: vec2<f32>, e: vec2<f32>) -> vec2<f32> {
  let bound = getBound();
  let swap = e.x < s.x || (e.x == s.x && e.y < s.y);
  let first = select(s, e, swap);
  let second = select(e, s, swap);
  if (BOUNDARY < 2u) {
    let t = (bound - first.x) / (second.x - first.x);
    return vec2<f32>(bound, first.y + t * (second.y - first.y));
  }
  let t = (bound - first.y) / (second.y - first.y);
  return vec2<f32>(first.x + t * (second.x - first.x), bound);
}

// Previous vertex of the ring that owns \`row\`, or false when the row is outside every ring.
fn getRingPrevious(row: u32) -> vec3<f32> {
  let ring = findLine(row);
  if (ring == NO_LINE) {
    return vec3<f32>(0.0);
  }
  let start = lineOffsets[lineOffsetsOffset + ring];
  let end = min(lineOffsets[lineOffsetsOffset + ring + 1u], INPUT_ROWS);
  let previous = getPosition(select(row - 1u, end - 1u, row == start));
  return vec3<f32>(previous, 1.0);
}
`;

function getStageDeclarations(props: PolygonStageInputs): string {
  return `const BOUNDARY: u32 = ${props.boundary}u;
const LINE_COUNT: u32 = ${props.ringOffsets.length - 1}u;
const INPUT_ROWS: u32 = ${props.positions.length}u;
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
