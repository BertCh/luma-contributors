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
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'GPURasterMaskPolygonSimplification';

/** Each lattice corner has at most four incident directed sides ending there. @internal */
export const MASK_POINT_OCCURRENCE_RADIUS = 3;

const SPAN_LINK_WORDS = /* wgsl */ `
const LINK_STRIDE: u32 = 4u;
const OWNER_WORD: u32 = 0u;
const NEXT_WORD: u32 = 1u;
const PREVIOUS_WORD: u32 = 2u;
const RING_WORD: u32 = 3u;
const MISSING: u32 = 0xffffffffu;
fn link(vertex: u32, word: u32) -> u32 {
  return spanLinks[spanLinksOffset + LINK_STRIDE * vertex + word];
}
`;

const POINT_AT = /* wgsl */ `
fn pointAt(vertex: u32) -> vec2u {
  let word = pointsOffset + 2u * vertex;
  return vec2u(points[word], points[word + 1u]);
}
`;

/**
 * A coincident chord is legitimate only if its two directed source spans match in reverse.
 * Link each source vertex to its enclosing kept span. At a kept span's start, look only at
 * the other incidences of that lattice corner. Then compare the proven span pair in parallel,
 * one source vertex per invocation, so long shared boundaries do not require a serial walk.
 * @internal
 */
export function createMaskPolygonShortcutProvenanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    live: GraphDataView<'uint32'>;
    liveWords: string;
    points: GraphDataView<'float32x2'>;
    implicitRings: GraphDataView<'uint32'>;
    simplifiedRings: GraphDataView<'uint32'>;
    sortedItems: GraphDataView<'uint32'>;
    keepMask: GraphDataView<'uint32'>;
    shortcutGuard: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    live,
    liveWords,
    points,
    implicitRings,
    simplifiedRings,
    sortedItems,
    keepMask,
    shortcutGuard
  } = props;
  const vertexCapacity = points.length;
  const keepRank = createTransientView(graph, `${id}-span-rank`, 'uint32', vertexCapacity);
  const keptRows = createTransientView(graph, `${id}-span-kept-rows`, 'uint32', vertexCapacity);
  const spanLinks = createTransientView(graph, `${id}-span-links`, 'uint32x4', vertexCapacity);
  const peerEnds = createTransientView(graph, `${id}-span-peer-ends`, 'uint32', vertexCapacity);
  const read = (name: string, view: GraphDataView) =>
    ({name, view, type: 'u32', access: 'read'}) as const;
  const write = (name: string, view: GraphDataView) =>
    ({name, view, type: 'u32', access: 'read_write'}) as const;
  const reject = {
    name: 'shortcutGuard',
    view: shortcutGuard,
    type: 'atomic<u32>',
    access: 'read_write'
  } as const;

  return [
    ...new GPUScan({
      id: `${id}-span-rank-scan`,
      input: keepMask,
      output: keepRank,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-span-kept-rows`,
      operation: OPERATION,
      variant: 'span-kept-rows',
      bindings: [
        read('keepMask', keepMask),
        read('keepRank', keepRank),
        write('keptRows', keptRows)
      ],
      invocationCount: vertexCapacity,
      body: `if (keepMask[keepMaskOffset + index] != 0u) {
    keptRows[keptRowsOffset + keepRank[keepRankOffset + index]] = index;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-link-source-spans`,
      operation: OPERATION,
      variant: 'link-source-spans',
      bindings: [
        read('live', live),
        read('implicitRings', implicitRings),
        read('simplifiedRings', simplifiedRings),
        read('keepMask', keepMask),
        read('keepRank', keepRank),
        read('keptRows', keptRows),
        write('spanLinks', spanLinks)
      ],
      invocationCount: vertexCapacity,
      declarations: liveWords + getBinarySearchWGSL('implicitRings') + SPAN_LINK_WORDS,
      body: `
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  if (index >= implicitRings[implicitRingsOffset + ringCount]) { return; }
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, index) - 1u;
  let firstRank = simplifiedRings[simplifiedRingsOffset + ring];
  let endRank = simplifiedRings[simplifiedRingsOffset + ring + 1u];
  let base = spanLinksOffset + LINK_STRIDE * index;
  spanLinks[base + RING_WORD] = ring;
  if (endRank <= firstRank) {
    spanLinks[base + OWNER_WORD] = MISSING;
    return;
  }
  let rank = keepRank[keepRankOffset + index];
  let precedingRank = select(endRank - 1u, rank - 1u, rank > firstRank);
  let ownerRank = select(precedingRank, rank, keepMask[keepMaskOffset + index] != 0u);
  let nextRank = select(ownerRank + 1u, firstRank, ownerRank + 1u == endRank);
  let previousRank = select(ownerRank - 1u, endRank - 1u, ownerRank == firstRank);
  spanLinks[base + OWNER_WORD] = keptRows[keptRowsOffset + ownerRank];
  spanLinks[base + NEXT_WORD] = keptRows[keptRowsOffset + nextRank];
  spanLinks[base + PREVIOUS_WORD] = keptRows[keptRowsOffset + previousRank];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-find-coincident-spans`,
      operation: OPERATION,
      variant: 'find-coincident-spans',
      bindings: [
        read('live', live),
        read('points', points),
        read('sortedItems', sortedItems),
        read('keepMask', keepMask),
        read('spanLinks', spanLinks),
        write('peerEnds', peerEnds),
        reject
      ],
      invocationCount: vertexCapacity,
      declarations: `
${liveWords}
${SPAN_LINK_WORDS}
${POINT_AT}
const OCCURRENCE_RADIUS: u32 = ${MASK_POINT_OCCURRENCE_RADIUS}u;`,
      body: `
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let liveLength = live[liveOffset + LIVE_VERTEX_COUNT] - live[liveOffset + LIVE_RING_COUNT];
  if (index >= liveLength) { return; }
  let vertex = sortedItems[sortedItemsOffset + index];
  if (keepMask[keepMaskOffset + vertex] == 0u) { return; }
  let startPoint = pointAt(vertex);
  let endPoint = pointAt(link(vertex, NEXT_WORD));
  if (all(startPoint == endPoint)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    peerEnds[peerEndsOffset + vertex] = MISSING;
    return;
  }
  var peerEnd = MISSING;
  let firstOccurrence = max(index, OCCURRENCE_RADIUS) - OCCURRENCE_RADIUS;
  for (var step = 0u; step <= 2u * OCCURRENCE_RADIUS; step++) {
    let occurrence = firstOccurrence + step;
    if (occurrence >= liveLength || occurrence > index + OCCURRENCE_RADIUS) { break; }
    let other = sortedItems[sortedItemsOffset + occurrence];
    if (other == vertex || keepMask[keepMaskOffset + other] == 0u ||
        any(pointAt(other) != startPoint)) { continue; }
    if (all(pointAt(link(other, NEXT_WORD)) == endPoint)) {
      atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    }
    if (all(pointAt(link(other, PREVIOUS_WORD)) == endPoint)) {
      if (peerEnd != MISSING || link(other, RING_WORD) == link(vertex, RING_WORD)) {
        atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
      }
      peerEnd = other;
    }
  }
  peerEnds[peerEndsOffset + vertex] = peerEnd;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-coincident-span-provenance`,
      operation: OPERATION,
      variant: 'check-coincident-span-provenance',
      bindings: [
        read('live', live),
        read('points', points),
        read('implicitRings', implicitRings),
        read('spanLinks', spanLinks),
        read('peerEnds', peerEnds),
        reject
      ],
      invocationCount: vertexCapacity,
      declarations: `
${liveWords}
${SPAN_LINK_WORDS}
${POINT_AT}
fn forwardSteps(first: u32, last: u32, ringLength: u32) -> u32 {
  return select(last + ringLength - first, last - first, last >= first);
}`,
      body: `
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u ||
      index >= live[liveOffset + LIVE_VERTEX_COUNT] - live[liveOffset + LIVE_RING_COUNT]) { return; }
  let owner = link(index, OWNER_WORD);
  if (owner == MISSING) { return; }
  let peerEnd = peerEnds[peerEndsOffset + owner];
  if (peerEnd == MISSING) { return; }
  let ring = link(index, RING_WORD);
  let ringLength = implicitRings[implicitRingsOffset + ring + 1u] - implicitRings[implicitRingsOffset + ring];
  let peerRing = link(peerEnd, RING_WORD);
  let peerBegin = implicitRings[implicitRingsOffset + peerRing];
  let peerLength = implicitRings[implicitRingsOffset + peerRing + 1u] - peerBegin;
  let spanLength = forwardSteps(owner, link(owner, NEXT_WORD), ringLength);
  let peerSpanLength = forwardSteps(link(peerEnd, PREVIOUS_WORD), peerEnd, peerLength);
  if (spanLength != peerSpanLength) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let step = forwardSteps(owner, index, ringLength);
  let peer = peerBegin + (peerEnd - peerBegin + peerLength - step) % peerLength;
  if (any(pointAt(index) != pointAt(peer))) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`
    })
  ];
}
