// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_GEOMETRY_WGSL,
  getExactRingWindingWGSL
} from '../../../analysis-core/kernels/exact-geometry-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../../analysis-core/kernels/exact-orientation-wgsl';

export const STREET_PARCEL_RING_POSITION_WGSL = /* wgsl */ `
fn ringPosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`;

export const STREET_PARCEL_SPLIT_WALKS_WGSL = /* wgsl */ `
  if (index >= walkCount[walkCountOffset]) { return; }
  let first = walkOffsets[walkOffsetsOffset + index];
  let terminal = walkOffsets[walkOffsetsOffset + index + 1u];
  var top = first;
  var destination = first;
  for (var row = first; row < terminal; row++) {
    let vertex = vertexIds[vertexIdsOffset + row];
    let repeated = stackSlots[stackSlotsOffset + vertex];
    if (repeated != NONE) {
      // A repeated vertex closes the simple cycle on the stack suffix. Include all
      // outgoing darts in that suffix; the new occurrence takes over the next dart.
      let leader = stack[stackOffset + repeated];
      let ringAddress = ringSpansOffset + 2u * leader;
      ringSpans[ringAddress] = destination;
      for (var slot = repeated; slot < top; slot++) {
        let sourceRow = stack[stackOffset + slot];
        orderedRows[orderedRowsOffset + destination] = sourceRow;
        destination++;
        let poppedVertex = vertexIds[vertexIdsOffset + sourceRow];
        stackSlots[stackSlotsOffset + poppedVertex] = NONE;
      }
      ringSpans[ringAddress + 1u] = destination;
      top = repeated;
    }
    // The duplicate closing vertex has no outgoing dart.
    if (row + 1u < terminal) {
      stack[stackOffset + top] = row;
      stackSlots[stackSlotsOffset + vertex] = top;
      top++;
    }
  }
  if (top != first || destination + 1u != terminal) {
    atomicAdd(&unresolved[unresolvedOffset], 1u);
  }
`;

export const STREET_PARCEL_CLASSIFY_RING_WGSL = /* wgsl */ `
  let span = ringSpansOffset + 2u * index;
  let first = ringSpans[span];
  let terminal = ringSpans[span + 1u];
  isHole[isHoleOffset + index] = 2u;
  let boundsAddress = boundsOffset + 4u * index;
  bounds[boundsAddress] = 0.0;
  bounds[boundsAddress + 1u] = 0.0;
  bounds[boundsAddress + 2u] = 0.0;
  bounds[boundsAddress + 3u] = 0.0;
  if (terminal == first) { return; }
  if (terminal - first < 3u) {
    atomicAdd(&unresolved[unresolvedOffset], terminal - first);
    return;
  }

  var lowestRow = first;
  var lowest = ringPosition(first);
  var minimum = lowest;
  var maximum = lowest;
  for (var row = first + 1u; row < terminal; row++) {
    let point = ringPosition(row);
    minimum = min(minimum, point);
    maximum = max(maximum, point);
    if (point.y < lowest.y || (point.y == lowest.y && point.x < lowest.x)) {
      lowest = point;
      lowestRow = row;
    }
  }
  let previous = select(lowestRow - 1u, terminal - 1u, lowestRow == first);
  let next = select(lowestRow + 1u, first, lowestRow + 1u == terminal);
  let signOfTurn = orientSign(ringPosition(previous), lowest, ringPosition(next));
  if (signOfTurn == 0 || signOfTurn == 2) {
    atomicAdd(&unresolved[unresolvedOffset], terminal - first);
    return;
  }
  isHole[isHoleOffset + index] = u32(signOfTurn < 0);
  bounds[boundsAddress] = minimum.x;
  bounds[boundsAddress + 1u] = minimum.y;
  bounds[boundsAddress + 2u] = maximum.x;
  bounds[boundsAddress + 3u] = maximum.y;
`;

export const STREET_PARCEL_SHELL_DECLARATIONS = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${STREET_PARCEL_RING_POSITION_WGSL}
${getExactRingWindingWGSL('getParcelWinding', 'ringPosition')}
fn boxForRing(ring: u32) -> vec4f {
  let address = boundsOffset + 4u * ring;
  return vec4f(bounds[address], bounds[address + 1u], bounds[address + 2u], bounds[address + 3u]);
}
fn parcelProbe(ring: u32, side: i32) -> ExactProbe {
  let first = ringSpans[ringSpansOffset + 2u * ring];
  let start = ringPosition(first);
  let end = ringPosition(first + 1u);
  return ExactProbe(0.5 * (start + end), start, end, side);
}
`;

export const STREET_PARCEL_ASSIGN_HOLES_WGSL = /* wgsl */ `
  shells[shellsOffset + index] = NONE;
  let kind = isHole[isHoleOffset + index];
  if (kind == 2u) { return; }
  if (kind == 0u) {
    shells[shellsOffset + index] = index;
    return;
  }
  let holeBounds = boxForRing(index);
  let holeProbe = parcelProbe(index, 1);
  var best = NONE;
  var bestBounds = vec4f(0.0);
  var cursor = 0u;
  loop {
    let candidate = findShell(cursor, holeBounds);
    let shell = candidate.x;
    if (shell == NONE) { break; }
    cursor = candidate.y;
    let shellBounds = boxForRing(shell);
    let hasBest = best != NONE;
    let insideBest = hasBest && boundsContain(bestBounds, shellBounds);
    let aroundBest = hasBest && boundsContain(shellBounds, bestBounds);
    if (aroundBest && !insideBest) { continue; }

    // Shells containing the same probe are nested in planar linework. When their boxes
    // coincide, test immediately outside the candidate shell to order them by containment.
    let compareShells = insideBest && aroundBest;
    var accepted = true;
    for (var phase = 0u; phase < select(1u, 2u, compareShells); phase++) {
      var probe = holeProbe;
      var testedRing = shell;
      if (phase == 1u) {
        probe = parcelProbe(shell, -1);
        testedRing = best;
      }
      let address = ringSpansOffset + 2u * testedRing;
      let result = getParcelWinding(probe, ringSpans[address], ringSpans[address + 1u]);
      if ((result.y & i32(EXACT_FLAG_UNCERTAIN)) != 0) {
        // Carry an internal sentinel so a separate dispatch can count unresolved vertices.
        shells[shellsOffset + index] = UNCERTAIN_SHELL;
        return;
      }
      if ((result.x & 1) == 0) { accepted = false; break; }
    }
    if (accepted) {
      best = shell;
      bestBounds = shellBounds;
    }
  }
  shells[shellsOffset + index] = best;
`;
