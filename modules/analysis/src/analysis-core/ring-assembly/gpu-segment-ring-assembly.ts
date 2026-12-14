// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSegmentRingAssemblyProps} from './segment-ring-assembly-types';
import {captureRingAssemblyProps, validateRingAssemblyProps} from './ring-assembly-validation';
import {getRingAssemblyPlan} from './ring-assembly-planning';
import {getRingStatusNodes} from './ring-status-publication';
import {RING_EXACT_TURN_WGSL} from './ring-exact-turn-wgsl';

import {getRingInputCompletenessNodes} from './ring-input-completeness';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {allocateScratchResource} from '../kernels/allocate-scratch-resource';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../kernels/wgsl-kernel-nodes';

import {
  resolveGPUSpatialContext,
  type GPUSpatialContext,
  type GPUSpatialContextSupport
} from '../contracts/spatial-context';

import {getRingQuantizerWGSL} from './ring-vertex-quantizer';
import {
  getRingShellIndexNodes,
  RING_SHELL_EXACT_FLAG,
  RING_SHELL_KIND_MASK,
  RING_SHELL_RECORD_WORDS
} from './ring-shell-index';
import {EXACT_ORIENTATION_WGSL} from '../kernels/exact-orientation-wgsl';
import {EXACT_GEOMETRY_WGSL, getExactRingWindingWGSL} from '../kernels/exact-geometry-wgsl';
import {snapshotConstructionSpatialContext} from '../kernels/construction-snapshot';
import {
  RING_COUNTER_ORIGIN_ROW,
  RING_COUNTER_QUARTER_EXTENT,
  RING_COUNTER_WIDE_FRAME,
  RING_COUNTER_WORDS,
  RING_RANGE_WGSL,
  RING_WIDE_AREA_WGSL,
  RING_WIDE_ARITHMETIC_WGSL,
  RING_WIDE_ORDER_WGSL
} from './ring-wide-arithmetic-wgsl';
import {getRingWideShellAreaWGSL, RING_WIDE_SHELL_WGSL} from './ring-wide-shell-wgsl';

/** Planar coordinates, or longitude-latitude positions that only need a cos(latitude) turn scale. */
const GPU_RING_ASSEMBLY_SPATIAL_CONTEXT_SUPPORT: GPUSpatialContextSupport = {
  coordinateSpaces: ['planar', 'longitude-latitude'],
  metrics: ['none', 'native']
};

const OPERATION = 'GPUSegmentRingAssembly';
/** Lanes per workgroup; a workgroup owns this many rings and sums its larger rings cooperatively. */
const RING_LANES = 64;

/** Sentinel for "no ring", "no segment" and "no shell" in uint32 outputs (`0xffffffff`). */
export const GPU_SEGMENT_RING_ASSEMBLY_NONE = 0xffffffff;
/** `segmentFlags` bit: more than one segment starts at this segment's end vertex. */
export const GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING = 1;
/**
 * `segmentFlags` bit: no segment starts at this segment's end vertex (open chain), or the segment
 * has zero length (identical start and end), which is on no ring.
 */
export const GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING = 2;
/** `segmentFlags` bit: the chosen continuation was already taken by a lower-index segment. */
export const GPU_SEGMENT_RING_ASSEMBLY_FLAG_CONFLICT = 4;

/**
 * `segmentFlags` bit: the segment and an exactly opposite segment (same group, end and start
 * vertices matching within the tolerance) were cancelled by `cancelOpposingSegments`; neither is on
 * a ring and neither counts as open.
 */
export const GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED = 8;

export type {
  GPUSegmentRingAssemblyInteriorSide,
  GPUSegmentRingAssemblyOutput,
  GPUSegmentRingPolygonOutput,
  GPUSegmentRingAssemblyProps
} from './segment-ring-assembly-types';

/**
 * Chains directed boundary segments into closed rings on the GPU.
 *
 * Every segment's end vertex is matched to the segment starting there (coordinates within
 * `vertexTolerance`, found through a sort of quantized vertex hashes and a 3 x 3 neighborhood
 * lookup). Cells depend on the matching tolerance and the float32 spacing at each coordinate.
 * With an explicit tolerance, distant groups leave local cells unchanged. Candidate coordinate
 * differences are checked against the tolerance. Finite coordinates retain their original
 * positions even when the extent between them exceeds float32 range. Non-finite inputs set
 * `output.status.overflow`.
 * At a vertex shared by several rings (cells touching at a corner) the continuation is
 * the outgoing segment that turns tightest toward the interior side (the face-traversal rule, a
 * bijection on planar boundaries), which keeps regions that touch only at a point as separate
 * rings. A candidate that exactly reverses the incoming segment is the tightest turn for either
 * interior side, so a scene and its mirror image with the interior on the other side give the
 * same rings (until 2026-11-11 such a candidate was the first choice for `'left'` and the last
 * for `'right'`). Turns are ordered exactly. Where the candidates all start exactly at the segment's end
 * vertex (lattice input such as `GPUPolygonOverlay`'s), the order is by half-plane against the
 * incoming direction, then by the exact orientation of the two candidates about that vertex, so
 * edges whose directions differ by less than f32 resolution are still told apart. When a
 * candidate starts within the tolerance of the end vertex but not on it (a tolerance match),
 * there is no common vertex, and the same order is taken from the directions of the segments
 * themselves: the exact sign of the cross product of `end - start` of one segment with
 * `end - start` of the other, computed from the four endpoints and not from the f32 differences,
 * which round when the two ends of a segment differ in magnitude. Candidates whose directions
 * are exactly parallel go to the lowest index. The same order holds for longitude/latitude
 * input: its turns are measured with longitude differences scaled by the cosine of the latitude,
 * a positive scale of one axis that changes no orientation sign, so the exact tests run on the
 * degrees as they are. The ordinary path uses an f32 pseudo-angle when its bounded exact
 * predicates cannot certify the order. Turns with extreme or subnormal endpoints use the
 * full-range integer direction predicate. Where a choice is still taken twice the lowest segment
 * index wins, the loser is marked
 * {@link GPU_SEGMENT_RING_ASSEMBLY_FLAG_CONFLICT} and left open. That rule makes holes that touch at a
 * corner (or a hole pinched to its shell) one self-touching ring, so a second tracing pass
 * (`splitTouchingRings`, default) swaps the continuations of two segments that end at the same
 * vertex whenever both lie on one ring, which splits it into simple rings.
 *
 * The successor graph is a set of disjoint paths and cycles. Pointer jumping
 * (`ceil(log2(rows))` rounds per phase) finds each cycle's lowest segment index, which becomes its
 * leader and gives the ring ID (rank among leaders, so rings are ordered by lowest segment index),
 * then ranks every segment from the leader. Scans of ring and vertex counts place each ring; a
 * ring starts at its leader segment and follows the segment direction (or is reversed by
 * `normalizeWinding`). Chains that never close (dangling ends, truncated input) are reported
 * through `openSegmentCount` and `segmentFlags` and emit no ring. A zero-length segment (identical
 * start and end) has no direction: it is never a continuation, takes none, and is reported the same
 * way, so it cannot break the ring through its vertex.
 *
 * Rings are written as GeoArrow-style `ringOffsets` plus `positions`. The exact orientation at each
 * ring's lowest vertex identifies shells and holes (library rule 1); `ringShells` assigns each hole to its innermost enclosing shell by
 * ray casting a point of the hole's first edge against shells found through a full-coordinate Morton-sorted BVH
 * (only nodes whose boxes contain the hole box are visited; ring statistics give each
 * lane its own ring and sum rings above 64 vertices cooperatively, so a single huge ring does not serialize them). `polygons` regroups the rings into polygon topology for
 * `GPUPointInPolygonJoin`. Output order and results are deterministic (integer atomics only).
 *
 * Limits: matching is geometric, so shared vertices must agree within the tolerance (exact for
 * Quadbin, within f32 round-off for H3); rings that span the antimeridian keep the longitudes of
 * the input. Prepare global or antimeridian-crossing rings with `GPULonLatPolygonPreparation`
 * before polygon consumers. At extreme magnitudes the shoelace sum uses exact integer products
 * of the stored significands. The reported area retains its sign at both float32 range limits.
 */
export class GPUSegmentRingAssembly implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSegmentRingAssemblyProps;
  /**
   * Resolved input and output context: planar, or longitude/latitude for cos(latitude) turn
   * comparison. Preserves the input longitude/latitude `edgeModel`, including its omission.
   */
  readonly spatialContext: GPUSpatialContext;

  constructor(props: GPUSegmentRingAssemblyProps) {
    props = captureRingAssemblyProps(props);
    this.id = props.id ?? 'segment-ring-assembly';
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(
        this.id,
        props.spatialContext,
        GPU_RING_ASSEMBLY_SPATIAL_CONTEXT_SUPPORT
      )
    );
    this.props = props;
    validateRingAssemblyProps(this.id, props);
  }

  /** Returns the hash, sort, match, pointer jumping, ranking, placement and ring-stat nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    const {segments, ringCapacity, vertexCapacity, shellScratch} = getRingAssemblyPlan(
      graph,
      id,
      props
    );
    // Without an explicit tolerance, vertices match within 4 ulps of the frame extent (derived on
    // the GPU from the measured extent, rule 4), so separately rounded copies of one vertex meet.
    const tolerance = props.vertexTolerance ?? 0;
    const interiorSide = props.interiorSide ?? 'left';
    const flip = Boolean(props.normalizeWinding) && interiorSide === 'right';
    // Orientation sign of a shell in the written rings: +1 counter-clockwise.
    const shellSign = props.normalizeWinding || interiorSide === 'left' ? 1 : -1;
    const geographic = this.spatialContext.coordinateSpace === 'longitude-latitude';
    const hasGroups = Boolean(props.groups);
    const none = `${GPU_SEGMENT_RING_ASSEMBLY_NONE}u`;
    const transient = <Format extends 'uint32' | 'float32' | 'float32x2'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, `${id}-${name}`, format, length);
    const u32 = (name: string, length: number = segments) => transient(name, 'uint32', length);
    const shellIndexId = `${id}-shell-index`;
    // The wide area pass writes only the partition suffixes. The offset and index kernels
    // write the prefixes. Keep the shell index's archived IDs for the combined views.
    const areaPartitions = shellScratch?.partitions ?? [];
    const areaViews = areaPartitions.map(({binding, wordCount}) => {
      const fallbackId = `${id}-internal-shell-area-${binding}`;
      const requestedIds = {
        records: `${shellIndexId}-records`,
        ringOffsets: fallbackId,
        leafIds: `${shellIndexId}-leaf-ids`
      };
      return {
        binding,
        view: allocateScratchResource(
          requestedIds[binding],
          resourceId => createTransientView(graph, resourceId, 'uint32', wordCount),
          fallbackId
        )
      };
    });
    const areaRecords = areaViews.find(({binding}) => binding === 'records')?.view;
    const areaOffsets = areaViews.find(({binding}) => binding === 'ringOffsets')?.view;
    const areaLeaves = areaViews.find(({binding}) => binding === 'leafIds')?.view;
    const areaKeyWGSL = getRingWideShellAreaWGSL(
      areaPartitions,
      shellScratch?.indexByRing ?? false
    );

    const keys = u32('keys');
    const ids = u32('ids');
    const sortedKeys = u32('sorted-keys');
    const sortedIds = u32('sorted-ids');
    const duplicateOwner = props.pairedOpposites ? u32('duplicate-owner') : undefined;
    const claim = u32('claim');
    const cancelOpposing = Boolean(props.cancelOpposingSegments);
    const counters = u32('counters', RING_COUNTER_WORDS);
    const next = u32('next');
    const alternatives = u32('alternatives');
    const swapped = u32('swapped');
    const segmentFlags = output.segmentFlags ?? u32('flags');
    const leader = u32('leader');
    const leaderFlags = u32('leader-flags');
    const leaderVertices = u32('leader-vertices');
    const ringScan = u32('ring-scan');
    const vertexScan = u32('vertex-scan');
    const ringStarts = u32('ring-starts');
    const ringLeaders = u32('ring-leaders');
    const ringCount = u32('ring-count', 1);
    const segmentRings = output.segmentRings ?? u32('segment-rings');
    const segmentVertices = output.segmentVertices ?? u32('segment-vertices');
    const closeVertices = u32('close-vertices');
    const pointerSets = [u32('pointer-a'), u32('pointer-b')];
    const valueSets = [u32('value-a'), u32('value-b')];

    const toleranceLiteral = getWGSLFloatLiteral(tolerance);
    const toleranceWGSL =
      props.vertexTolerance === undefined
        ? 'fn ringTolerance() -> f32 { return ringDefaultTolerance(); }'
        : `fn ringTolerance() -> f32 { return ${toleranceLiteral}; }`;
    // counters[4] holds the frame extent (f32 bits); counters[5] holds the valid row count so that
    // the match kernel can read both from one binding and stay within 8 storage buffers.
    const hashFunctions = getRingQuantizerWGSL(
      toleranceLiteral,
      false,
      4,
      RING_COUNTER_QUARTER_EXTENT,
      true
    );
    const atomicHashFunctions = getRingQuantizerWGSL(
      toleranceLiteral,
      true,
      4,
      RING_COUNTER_QUARTER_EXTENT,
      true
    );
    const storedEndpointsWGSL = /* wgsl */ `
fn ringEndpointWords(relative: u32) -> vec2u {
  return vec2u(endpoints[endpointsOffset + relative], endpoints[endpointsOffset + relative + 1u]);
}
fn ringEndpointValue(words: vec2u) -> vec2f {
  return vec2f(bitcast<f32>(words.x), bitcast<f32>(words.y));
}
fn ringStart(row: u32) -> vec2f { return ringEndpointValue(ringEndpointWords(4u * row)); }
fn ringEnd(row: u32) -> vec2f { return ringEndpointValue(ringEndpointWords(4u * row + 2u)); }
fn ringEndpointFinite(words: vec2u) -> bool {
  return (words.x & 0x7f800000u) != 0x7f800000u && (words.y & 0x7f800000u) != 0x7f800000u;
}
fn ringSegmentFinite(row: u32) -> bool {
  return ringEndpointFinite(ringEndpointWords(4u * row)) && ringEndpointFinite(ringEndpointWords(4u * row + 2u));
}`;
    const wideMatchingWGSL = /* wgsl */ `
fn ringPointsEqual(first: vec2f, second: vec2f) -> bool {
  return ringWidePointsEqual(first, second);
}
fn ringMatchWithin(first: vec2f, second: vec2f) -> bool {
  let toleranceBits = ringCellToleranceBits();
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second) ||
      (toleranceBits != 0u && toleranceBits < 0x00800000u)) {
    return ringWideDistanceWithin(first.x, second.x, toleranceBits) &&
      ringWideDistanceWithin(first.y, second.y, toleranceBits);
  }
  return abs(first.x - second.x) <= ringTolerance() && abs(first.y - second.y) <= ringTolerance();
}`;
    const validRows = (name: string) => `min(${name}[${name}Offset], ${segments}u)`;
    const countBinding: WGSLKernelBinding[] = props.count
      ? [{name: 'rowCount', view: props.count, type: 'u32', access: 'read'}]
      : [];
    const groupBinding: WGSLKernelBinding[] = props.groups
      ? [{name: 'groups', view: props.groups, type: 'u32', access: 'read'}]
      : [];
    const validRowsExpression = props.count ? validRows('rowCount') : `${segments}u`;
    const groupOf = (row: string) => (hasGroups ? `groups[groupsOffset + ${row}]` : '0u');
    const kernel = (
      name: string,
      bindings: WGSLKernelBinding[],
      invocationCount: number,
      body: string,
      declarations: string = ''
    ) =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        variant: name,
        bindings,
        invocationCount,
        declarations,
        body
      });
    const read = (name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32') =>
      ({name, view, type, access: 'read'}) as WGSLKernelBinding;
    const write = (name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32') =>
      ({name, view, type, access: 'read_write'}) as WGSLKernelBinding;

    const nodes: GPUCommandNode<Parameters>[] = [];

    // 0. Measure the frame extent from the first finite live segment's start. Store potentially
    // overflowing differences in quarter units and convert their contribution at read time.
    nodes.push(
      kernel(
        'quantize-init',
        [...countBinding, write('counters', counters)],
        1,
        `counters[countersOffset] = 0u;
  counters[countersOffset + 1u] = 0u;
  counters[countersOffset + 2u] = 0u;
  counters[countersOffset + 3u] = 0u;
  counters[countersOffset + 4u] = 0u;
  counters[countersOffset + 5u] = ${validRowsExpression};
  counters[countersOffset + ${RING_COUNTER_QUARTER_EXTENT}u] = 0u;
  counters[countersOffset + ${RING_COUNTER_WIDE_FRAME}u] = 0u;
  counters[countersOffset + ${RING_COUNTER_ORIGIN_ROW}u] = ${none};`
      ),
      ...(props.vertexTolerance === undefined
        ? [
            kernel(
              'quantize-origin',
              [
                read('endpoints', props.endpoints),
                ...countBinding,
                {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
              ],
              segments,
              `if (index >= ${validRowsExpression}) { return; }
  // A finite row zero wins outright. Only invalid prefixes need the parallel minimum.
  if (index != 0u && ringSegmentFinite(0u)) { return; }
  if (ringSegmentFinite(index)) { atomicMin(&counters[countersOffset + ${RING_COUNTER_ORIGIN_ROW}u], index); }`,
              storedEndpointsWGSL
            )
          ]
        : []),
      kernel(
        'quantize-extent',
        [
          read('endpoints', props.endpoints),
          ...countBinding,
          {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
        ],
        segments,
        `if (index >= ${validRowsExpression}) { return; }
  let startWords = ringEndpointWords(4u * index);
  let endWords = ringEndpointWords(4u * index + 2u);
  if (!ringEndpointFinite(startWords) || !ringEndpointFinite(endWords)) {
    atomicAdd(&counters[countersOffset + 3u], 1u);
    return;
  }
  if (ringNeedsExactWord(startWords.x) || ringNeedsExactWord(startWords.y) ||
      ringNeedsExactWord(endWords.x) || ringNeedsExactWord(endWords.y)) {
    atomicOr(&counters[countersOffset + ${RING_COUNTER_WIDE_FRAME}u], 1u);
  }
  ${
    props.vertexTolerance === undefined
      ? `let originRow = atomicLoad(&counters[countersOffset + ${RING_COUNTER_ORIGIN_ROW}u]);
  if (originRow == ${none}) { return; }`
      : 'let originRow = 0u;'
  }
  let originWords = ringEndpointWords(4u * originRow);
  if (!ringEndpointFinite(originWords)) { return; }
  let origin = ringEndpointValue(originWords);
  let start = ringEndpointValue(startWords);
  let end = ringEndpointValue(endWords);
  if (ringExtentNeedsScaling(origin, start) || ringExtentNeedsScaling(origin, end)) {
    let scaledOrigin = ringQuarterPoint(origin);
    let scaled = max(abs(ringQuarterPoint(start) - scaledOrigin), abs(ringQuarterPoint(end) - scaledOrigin));
    atomicMax(&counters[countersOffset + ${RING_COUNTER_QUARTER_EXTENT}u], bitcast<u32>(max(scaled.x, scaled.y)));
    return;
  }
  let relativeStart = start - origin;
  let relativeEnd = end - origin;
  let extent = max(max(abs(relativeStart.x), abs(relativeStart.y)), max(abs(relativeEnd.x), abs(relativeEnd.y)));
  atomicMax(&counters[countersOffset + 4u], bitcast<u32>(extent));`,
        `${RING_RANGE_WGSL}\n${storedEndpointsWGSL}`
      )
    );

    // 1. Hash start vertices (invalid rows get the maximum key so they sort last).
    nodes.push(
      kernel(
        'hash',
        [
          read('endpoints', props.endpoints),
          ...countBinding,
          ...groupBinding,
          write('keys', keys),
          write('ids', ids),
          write('claim', claim),
          // Read only: the quantizer reads the frame extent in counters[4].
          read('counters', counters)
        ],
        segments,
        `ids[idsOffset + index] = index;
  claim[claimOffset + index] = 0xffffffffu;
  var key = 0xffffffffu;
  if (index < ${validRowsExpression}) {
    let start = ringStart(index);
    let origin = ringOrigin();
    key = ringHash(ringQuantize(start.x, origin.x), ringQuantize(start.y, origin.y), ${groupOf('index')});
  }
  keys[keysOffset + index] = key;`,
        `${hashFunctions}
${storedEndpointsWGSL}`
      )
    );
    nodes.push(
      ...new GPUSort({
        id: `${id}-sort`,
        keys,
        values: ids,
        outputKeys: sortedKeys,
        outputValues: sortedIds
      }).getCommandNodes(graph)
    );

    // In polygonization, overlapping input boundaries can produce multiple rows for the same
    // directed atomic edge. Give each such row one deterministic traversal owner. The sorted start
    // vertex index bounds the search to the 3 x 3 neighboring hash cells already used by matching;
    // original rows and their source provenance are never removed or reordered.
    if (duplicateOwner) {
      // The high flag bit is an internal marker and is replaced by the owner's public flags later.
      nodes.push(
        kernel(
          'duplicate-owners',
          [
            read('endpoints', props.endpoints),
            read('counters', counters),
            ...groupBinding,
            read('sortedKeys', sortedKeys),
            read('sortedIds', sortedIds),
            write('duplicateOwner', duplicateOwner)
          ],
          segments,
          `duplicateOwner[duplicateOwnerOffset + index] = index;
  let valid = min(counters[countersOffset + 5u], ${segments}u);
  if (index >= valid) { return; }
  if (!ringSegmentFinite(index)) { return; }
  let start = ringStart(index);
  let end = ringEnd(index);
  let group = ${groupOf('index')};
  let cellOrigin = ringOrigin();
  let cellX = ringQuantize(start.x, cellOrigin.x);
  let cellY = ringQuantize(start.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var owner = index;
  for (var deltaY = -1; deltaY <= 1; deltaY++) {
    for (var deltaX = -1; deltaX <= 1; deltaX++) {
      let hash = ringHash(cellX + bitcast<u32>(deltaX), cellY + bitcast<u32>(deltaY), group);
      var duplicateHash = false;
      for (var seenIndex = 0u; seenIndex < seenCount; seenIndex++) {
        duplicateHash = duplicateHash || seen[seenIndex] == hash;
      }
      if (duplicateHash) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${segments}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${segments}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate >= owner) { continue; }
        if (${hasGroups ? `groups[groupsOffset + candidate] != group` : 'false'}) { continue; }
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let candidateEnd = ringEnd(candidate);
        // Exact stored-coordinate equality makes owner identity transitive, so propagation never
        // depends on another duplicate being written in the same dispatch.
        if (!ringWidePointsEqual(candidateStart, start) || !ringWidePointsEqual(candidateEnd, end)) { continue; }
        owner = candidate;
      }
    }
  }
  duplicateOwner[duplicateOwnerOffset + index] = owner;`,
          `${hashFunctions}
${RING_WIDE_ORDER_WGSL}
${storedEndpointsWGSL}`
        )
      );
    }

    // 1b. Cancel exactly opposite segment pairs.
    if (cancelOpposing) {
      nodes.push(
        kernel(
          'cancel',
          [
            read('endpoints', props.endpoints),
            ...countBinding,
            ...groupBinding,
            read('sortedKeys', sortedKeys),
            read('sortedIds', sortedIds),
            write('flags', segmentFlags),
            {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
          ],
          segments,
          `flags[flagsOffset + index] = 0u;
  if (index >= ${validRowsExpression}) { return; }
  let partner = findReverse(index);
  if (partner != ${none} && findReverse(partner) == index) {
    flags[flagsOffset + index] = ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u;
    atomicAdd(&counters[countersOffset + 2u], 1u);
  }`,
          `${atomicHashFunctions}
${RING_RANGE_WGSL}
${RING_WIDE_ARITHMETIC_WGSL}
${toleranceWGSL}
${wideMatchingWGSL}
${storedEndpointsWGSL}
// Lowest segment that starts where 'index' ends and ends where it starts.
fn findReverse(index: u32) -> u32 {
  let valid = ${validRowsExpression};
  if (!ringSegmentFinite(index)) { return ${none}; }
  let origin = ringStart(index);
  let vertex = ringEnd(index);
  let group = ${groupOf('index')};
  let cellOrigin = ringOrigin();
  let qx = ringQuantize(vertex.x, cellOrigin.x);
  let qy = ringQuantize(vertex.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var best = ${none};
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let hash = ringHash(qx + bitcast<u32>(dx), qy + bitcast<u32>(dy), group);
      var duplicate = false;
      for (var j = 0u; j < seenCount; j++) { duplicate = duplicate || seen[j] == hash; }
      if (duplicate) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${segments}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${segments}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate == index) { continue; }
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let candidateEnd = ringEnd(candidate);
        if (!ringMatchWithin(candidateStart, vertex) || !ringMatchWithin(candidateEnd, origin)) { continue; }
        if (${hasGroups ? `groups[groupsOffset + candidate] != group` : 'false'}) { continue; }
        best = min(best, candidate);
      }
    }
  }
  return best;
}`
        )
      );
    }

    if (duplicateOwner) {
      // Without cancellation there was no earlier flags initialization. A duplicate must start
      // with only its marker, or caller bytes can masquerade as the public cancelled flag.
      nodes.push(
        kernel(
          'mark-duplicate-owners',
          [read('duplicateOwner', duplicateOwner), write('flags', segmentFlags)],
          segments,
          `if (duplicateOwner[duplicateOwnerOffset + index] != index ${cancelOpposing ? `&& (flags[flagsOffset + index] & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u) == 0u` : ''}) {
    flags[flagsOffset + index] = ${cancelOpposing ? 'flags[flagsOffset + index] | ' : ''}0x80000000u;
  } ${cancelOpposing ? '' : `else { flags[flagsOffset + index] = 0u; }`}`
        )
      );
    }

    // 2. Choose each segment's continuation.
    const sideSign = interiorSide === 'left' ? '1.0' : '-1.0';
    nodes.push(
      kernel(
        'match',
        [
          read('endpoints', props.endpoints),
          read('counters', counters),
          ...groupBinding,
          read('sortedKeys', sortedKeys),
          read('sortedIds', sortedIds),
          write('next', next),
          {name: 'flags', view: segmentFlags, type: 'atomic<u32>', access: 'read_write'},
          write('alt', alternatives)
        ],
        segments,
        `next[nextOffset + index] = ${none};
  alt[altOffset + index] = ${none};
  ${
    cancelOpposing
      ? `let carried = atomicLoad(&flags[flagsOffset + index]) & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u;
  let duplicateMarker = atomicLoad(&flags[flagsOffset + index]) & ${duplicateOwner ? '0x80000000u' : '0u'};
  atomicStore(&flags[flagsOffset + index], carried | duplicateMarker);
  if (carried != 0u || duplicateMarker != 0u) { return; }`
      : `if ((atomicLoad(&flags[flagsOffset + index]) & ${duplicateOwner ? '0x80000000u' : '0u'}) != 0u) { return; }
  atomicStore(&flags[flagsOffset + index], 0u);`
  }
  let valid = min(counters[countersOffset + 5u], ${segments}u);
  if (index >= valid) { return; }
  if (!ringSegmentFinite(index)) {
    atomicStore(&flags[flagsOffset + index], ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING}u);
    return;
  }
  let origin = ringStart(index);
  let vertex = ringEnd(index);
  let wideIncoming = ringNeedsExactPoint(origin) || ringNeedsExactPoint(vertex);
  // A zero-length segment has no direction, so no turn can be ordered against it: it takes no
  // continuation here and is no candidate below. Left in, it reads as straight on, and with a
  // lower index than the real segment into its vertex it takes that segment's continuation.
  if (ringPointsEqual(origin, vertex)) {
    atomicStore(&flags[flagsOffset + index], ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING}u);
    return;
  }
  let group = ${groupOf('index')};
  var incoming = vec2f(0.0);
  if (!wideIncoming) { incoming = ringScaled(vertex - origin, vertex.y); }
  let cellOrigin = ringOrigin();
  let qx = ringQuantize(vertex.x, cellOrigin.x);
  let qy = ringQuantize(vertex.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var best = ${none};
  var bestTurn = 0.0;
  var matches = 0u;
  var first = ${none};
  var second = ${none};
  // Exact choice, used when every candidate starts exactly at this segment's end vertex.
  // The wide direction predicate covers both shared and tolerance-matched endpoints.
  var exactUsable = !wideIncoming;
  var exactBest = ${none};
  var exactBestClass = 0;
  var exactBestEnd = vec2f(0.0);
  // The same choice on the exact directions of the segments, used when a candidate starts
  // within the tolerance of this segment's end vertex but not on it.
  var directionCertified = true;
  var directionBest = ${none};
  var directionBestClass = 0;
  var directionBestStart = vec2f(0.0);
  var directionBestEnd = vec2f(0.0);
  var wideBest = false;
  var wideTurn = wideIncoming;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let hash = ringHash(qx + bitcast<u32>(dx), qy + bitcast<u32>(dy), group);
      var duplicate = false;
      for (var j = 0u; j < seenCount; j++) { duplicate = duplicate || seen[j] == hash; }
      if (duplicate) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${segments}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${segments}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate == index) { continue; }
        ${duplicateOwner ? 'if ((atomicLoad(&flags[flagsOffset + candidate]) & 0x80000000u) != 0u) { continue; }' : ''}
        ${cancelOpposing ? `if ((atomicLoad(&flags[flagsOffset + candidate]) & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u) != 0u) { continue; }` : ''}
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let turnEnd = ringEnd(candidate);
        if (!ringMatchWithin(candidateStart, vertex) || ringPointsEqual(turnEnd, candidateStart)) { continue; }
        ${props.pairedOpposites ? 'if (ringMatchWithin(turnEnd, origin)) { continue; }' : ''}
        if (${hasGroups ? `groups[groupsOffset + candidate] != group` : 'false'}) { continue; }
        matches++;
        if (first == ${none}) { first = candidate; } else if (second == ${none}) { second = candidate; }
        let wideCandidate = ringNeedsExactPoint(candidateStart) || ringNeedsExactPoint(turnEnd);
        wideTurn = wideTurn || wideCandidate;
        if (wideCandidate) { exactUsable = false; }
        if (!wideIncoming && !wideCandidate) {
          let outgoing = ringScaled(turnEnd - candidateStart, vertex.y);
          let turn = ringTurnKey(SIDE * (incoming.x * outgoing.y - incoming.y * outgoing.x), dot(incoming, outgoing));
          if (best == ${none} || turn > bestTurn || (turn == bestTurn && candidate < best)) {
            best = candidate;
            bestTurn = turn;
          }
        }
        if (exactUsable) {
          // Both exact decisions share one call chain. The second sign is evaluated only when
          // the classes tie, preserving the original uncertainty and fallback choices.
          var turnClass = -1;
          var candidateSide = 0;
          var orientationStep = 0u;
          loop {
            var signStart = origin;
            var signEnd = vertex;
            var signPoint = turnEnd;
            if (orientationStep == 1u) {
              signStart = vertex;
              signEnd = turnEnd;
              signPoint = exactBestEnd;
            }
            let exact = exactOrientSigns(
              1u,
              array<vec2f, 4>(signStart, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
              array<vec2f, 4>(signEnd, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
              array<vec2f, 4>(signPoint, vec2f(0.0), vec2f(0.0), vec2f(0.0))
            );
            if (exact.uncertain) { exactUsable = false; break; }
            if (orientationStep == 1u) { candidateSide = exact.signs.x; break; }
            turnClass = ringExactTurnClass(origin, vertex, turnEnd, exact.signs.x);
            if (!ringPointsEqual(candidateStart, vertex) || exactBest == ${none} || turnClass != exactBestClass || turnClass == 1) { break; }
            orientationStep = 1u;
          }
          if (!ringPointsEqual(candidateStart, vertex) || !exactUsable) {
            exactUsable = false;
          } else if (exactBest == ${none}) {
            exactBest = candidate;
            exactBestClass = turnClass;
            exactBestEnd = turnEnd;
          } else {
            var order = turnClass - exactBestClass;
            if (order == 0 && turnClass != 1) {
              // Same half-plane: the direction further round toward the interior side turns
              // further (counter-clockwise for the interior on the left).
              order = -candidateSide * SIDE_ORDER;
            }
            if (order > 0 || (order == 0 && candidate < exactBest)) {
              exactBest = candidate;
              exactBestClass = turnClass;
              exactBestEnd = turnEnd;
            }
          }
        }
        let wideDirection = wideIncoming || wideCandidate;
        var turnSide = ringCrossSign(origin, vertex, candidateStart, turnEnd, wideDirection);
        if (turnSide == 2) {
          directionCertified = false;
          turnSide = ringWideCross(origin, vertex, candidateStart, turnEnd);
        }
        let turnClass = ringSegmentTurnClass(origin, vertex, candidateStart, turnEnd, turnSide, wideDirection);
        var order = turnClass - directionBestClass;
        if (directionBest != ${none} && order == 0 && turnClass != 1) {
          // Same half-plane: the direction further round toward the interior side turns further.
          var side = ringCrossSign(candidateStart, turnEnd, directionBestStart, directionBestEnd, wideDirection || wideBest);
          if (side == 2) {
            directionCertified = false;
            side = ringWideCross(candidateStart, turnEnd, directionBestStart, directionBestEnd);
          }
          order = -side * SIDE_ORDER;
        }
        if (directionBest == ${none} || order > 0 || (order == 0 && candidate < directionBest)) {
          directionBest = candidate;
          directionBestClass = turnClass;
          directionBestStart = candidateStart;
          directionBestEnd = turnEnd;
          wideBest = wideCandidate;
        }
      }
    }
  }
  // Keep the ordinary f32 fallback when the bounded predicate cannot certify the sign.
  // The exact orders hold for longitude/latitude input too: the cos(latitude)
  // scale of the longitude differences is positive and changes no orientation sign.
  if (exactUsable && exactBest != ${none}) {
    best = exactBest;
  } else if ((directionCertified || wideTurn) && directionBest != ${none}) {
    best = directionBest;
  }
  next[nextOffset + index] = best;
  if (matches == 2u) { alt[altOffset + index] = select(first, second, best == first); }
  var flagBits = 0u;
  if (matches > 1u) { flagBits = ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING}u; }
  if (matches == 0u) { flagBits = ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_DANGLING}u; }
  atomicStore(&flags[flagsOffset + index], flagBits);`,
        `${hashFunctions}
${RING_RANGE_WGSL}
${RING_WIDE_ARITHMETIC_WGSL}
${toleranceWGSL}
${wideMatchingWGSL}
const SIDE: f32 = ${sideSign};
const SIDE_ORDER: i32 = ${interiorSide === 'left' ? 1 : -1};
// Monotone in the turn angle from the incoming to the outgoing direction, positive toward the
// interior side: 'cross' is the cross product times SIDE, so the key of a scene with the interior
// on the right is the key of its mirror image with the interior on the left, and the u-turn is
// at +2 for both. atan2 is avoided: it misbehaves on signed zeros under fast math.
fn ringTurnKey(cross: f32, dot: f32) -> f32 {
  let denominator = abs(cross) + abs(dot);
  if (denominator == 0.0) { return 0.0; }
  let ratio = cross / denominator;
  if (dot >= 0.0) { return ratio; }
  return select(-2.0, 2.0, cross >= 0.0) - ratio;
}
${storedEndpointsWGSL}
fn ringScaled(delta: vec2f, latitude: f32) -> vec2f {
  ${geographic ? 'return vec2f(delta.x * max(cos(radians(latitude)), 0.01), delta.y);' : 'return delta;'}
}
${RING_EXACT_TURN_WGSL}`
      )
    );

    // 3. Make the successor map injective: the lowest-index claimant keeps a continuation.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-claim`,
        operation: OPERATION,
        variant: 'claim',
        bindings: [
          read('next', next),
          {name: 'claim', view: claim, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: segments,
        body: `let claimed = next[nextOffset + index];
  if (claimed != ${none}) { atomicMin(&claim[claimOffset + claimed], index); }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-resolve`,
        operation: OPERATION,
        variant: 'resolve',
        bindings: [
          write('next', next),
          read('claim', claim),
          write('flags', segmentFlags),
          {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: segments,
        body: `let claimed = next[nextOffset + index];
  if (claimed != ${none} && claim[claimOffset + claimed] != index) {
    next[nextOffset + index] = ${none};
    flags[flagsOffset + index] = flags[flagsOffset + index] | ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CONFLICT}u;
  }
  if ((flags[flagsOffset + index] & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING}u) != 0u) {
    atomicAdd(&counters[countersOffset + 1u], 1u);
  }`
      })
    );

    // 4. Trace: pointer jumping finds each cycle's lowest segment index (leader) and the hops of
    // every segment to the segment before its leader. Closed segments sit on cycles.
    const rounds = Math.max(1, Math.ceil(Math.log2(segments)));
    const trace = (pass: number, successor: GraphDataView<'uint32'>, countOpen: boolean) => {
      nodes.push(
        kernel(
          `jump-init-${pass}`,
          [read('next', successor), write('pointer', pointerSets[0]), write('value', valueSets[0])],
          segments,
          `pointer[pointerOffset + index] = next[nextOffset + index];
  value[valueOffset + index] = index;`
        )
      );
      let current = 0;
      for (let round = 0; round < rounds; round++) {
        nodes.push(createJumpNode('min', `${pass}-${round}`, current));
        current = 1 - current;
      }
      const cutTarget = 1 - current;
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-cut-${pass}`,
          operation: OPERATION,
          variant: 'cut',
          bindings: [
            read('next', successor),
            read('pointerIn', pointerSets[current]),
            read('valueIn', valueSets[current]),
            ...countBinding,
            write('leader', leader),
            write('pointerOut', pointerSets[cutTarget]),
            write('valueOut', valueSets[cutTarget]),
            {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
          ],
          invocationCount: segments,
          body: `let valid = ${validRowsExpression};
  var leaderIndex = ${none};
  var tail = ${none};
  var hopCount = 0u;
  if (index < valid) {
    if (pointerIn[pointerInOffset + index] != ${none}) {
      leaderIndex = valueIn[valueInOffset + index];
      tail = next[nextOffset + index];
      if (tail == leaderIndex) { tail = ${none}; }
      if (tail != ${none}) { hopCount = 1u; }
    } else {
      ${countOpen ? 'atomicAdd(&counters[countersOffset], 1u);' : ''}
    }
  }
  leader[leaderOffset + index] = leaderIndex;
  pointerOut[pointerOutOffset + index] = tail;
  valueOut[valueOutOffset + index] = hopCount;`
        })
      );
      current = cutTarget;
      for (let round = 0; round < rounds; round++) {
        nodes.push(createJumpNode('sum', `${pass}-${round}`, current));
        current = 1 - current;
      }
      return valueSets[current];
    };
    let hops = trace(1, next, props.splitTouchingRings === false);
    if (props.splitTouchingRings !== false) {
      // Two segments ending at one vertex continue into the same two outgoing segments. When both
      // lie on one ring, swapping their continuations splits the ring in two (a figure eight of
      // holes, or a shell pinched to its hole); when they lie on different rings the swap would
      // merge them, so those stay. Touch points of planar boundaries do not interleave, so all
      // swaps can be applied at once.
      nodes.push(
        kernel(
          'split-touching',
          [
            read('next', next),
            read('alt', alternatives),
            read('claim', claim),
            read('leader', leader),
            write('swapped', swapped)
          ],
          segments,
          `let chosen = next[nextOffset + index];
  var result = chosen;
  let other = alt[altOffset + index];
  if (chosen != ${none} && other != ${none}) {
    let partner = claim[claimOffset + other];
    if (partner != ${none} && partner != index &&
        alt[altOffset + partner] == chosen && next[nextOffset + partner] == other &&
        leader[leaderOffset + index] != ${none} &&
        leader[leaderOffset + index] == leader[leaderOffset + partner]) {
      result = other;
    }
  }
  swapped[swappedOffset + index] = result;`
        )
      );
      hops = trace(2, swapped, true);
    }

    // 6. Ring and vertex counts per leader, scanned.
    nodes.push(
      kernel(
        'leaders',
        [
          read('leader', leader),
          read('hops', hops),
          write('leaderFlags', leaderFlags),
          write('leaderVertices', leaderVertices)
        ],
        segments,
        `let isLeader = leader[leaderOffset + index] == index;
  leaderFlags[leaderFlagsOffset + index] = select(0u, 1u, isLeader);
  leaderVertices[leaderVerticesOffset + index] = select(0u, hops[hopsOffset + index] + 2u, isLeader);`
      ),
      ...new GPUScan({
        id: `${id}-ring-scan`,
        input: leaderFlags,
        output: ringScan,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-vertex-scan`,
        input: leaderVertices,
        output: vertexScan,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      kernel(
        'ring-starts',
        [
          read('leader', leader),
          read('hops', hops),
          read('ringScan', ringScan),
          read('vertexScan', vertexScan),
          write('ringStarts', ringStarts),
          write('ringLeaders', ringLeaders)
        ],
        segments,
        `if (leader[leaderOffset + index] != index) { return; }
  let ring = ringScan[ringScanOffset + index] - 1u;
  ringStarts[ringStartsOffset + ring] = vertexScan[vertexScanOffset + index] - (hops[hopsOffset + index] + 2u);
  ringLeaders[ringLeadersOffset + ring] = index;`
      ),
      // contract-allow: single-invocation — capacity binary search, at most 32 uint32 bisections.
      kernel(
        'ring-count',
        [
          read('ringScan', ringScan),
          read('vertexScan', vertexScan),
          read('ringStarts', ringStarts),
          write('ringCount', ringCount)
        ],
        1,
        `let total = ringScan[ringScanOffset + ${segments - 1}u];
  let vertices = vertexScan[vertexScanOffset + ${segments - 1}u];
  var low = 0u;
  var high = min(total, ${ringCapacity}u);
  while (low < high) {
    let middle = low + (high - low + 1u) / 2u;
    var end = vertices;
    if (middle < total) { end = ringStarts[ringStartsOffset + middle]; }
    if (end <= ${vertexCapacity}u) { low = middle; } else { high = middle - 1u; }
  }
  ringCount[ringCountOffset] = low;`
      )
    );

    // 7. Place and write vertices.
    nodes.push(
      kernel(
        'place',
        [
          read('leader', leader),
          read('hops', hops),
          read('ringScan', ringScan),
          read('vertexScan', vertexScan),
          read('ringCount', ringCount),
          write('segmentRings', segmentRings),
          write('segmentVertices', segmentVertices),
          write('closeVertices', closeVertices)
        ],
        segments,
        `segmentRings[segmentRingsOffset + index] = ${none};
  segmentVertices[segmentVerticesOffset + index] = ${none};
  closeVertices[closeVerticesOffset + index] = ${none};
  let head = leader[leaderOffset + index];
  if (head == ${none}) { return; }
  let ring = ringScan[ringScanOffset + head] - 1u;
  if (ring >= ringCount[ringCountOffset]) { return; }
  let ringLength = hops[hopsOffset + head] + 1u;
  let start = vertexScan[vertexScanOffset + head] - (ringLength + 1u);
  let position = hops[hopsOffset + head] - hops[hopsOffset + index];
  ${flip ? 'let slot = (ringLength - position) % ringLength;' : 'let slot = position;'}
  segmentRings[segmentRingsOffset + index] = ring;
  segmentVertices[segmentVerticesOffset + index] = start + slot;
  if (position == 0u) { closeVertices[closeVerticesOffset + index] = start + ringLength; }`
      ),
      ...(duplicateOwner
        ? [
            kernel(
              'propagate-duplicate-owners',
              [
                read('duplicateOwner', duplicateOwner),
                read('leader', leader),
                write('segmentRings', segmentRings),
                write('segmentVertices', segmentVertices),
                write('flags', segmentFlags),
                {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'}
              ],
              segments,
              `let owner = duplicateOwner[duplicateOwnerOffset + index];
  let originalFlags = flags[flagsOffset + index];
  // Cancelled rows already contribute to the cancellation counter; leave their flags and open
  // summary untouched so the final counter subtraction accounts for them exactly once.
  if ((originalFlags & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u) != 0u) { return; }
  if (owner != index) {
    segmentRings[segmentRingsOffset + index] = segmentRings[segmentRingsOffset + owner];
    segmentVertices[segmentVerticesOffset + index] = segmentVertices[segmentVerticesOffset + owner];
    flags[flagsOffset + index] = flags[flagsOffset + owner];
    let ownerFlags = flags[flagsOffset + owner];
    // Trace counted each duplicate with no successor as open; the owner leader still identifies a
    // closed cycle even when ring or vertex capacity prevented writing its output slots.
    if (leader[leaderOffset + owner] != ${none} ||
        (ownerFlags & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED}u) != 0u) {
      atomicSub(&counters[countersOffset], 1u);
    }
    if ((flags[flagsOffset + owner] & ${GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING}u) != 0u) {
      atomicAdd(&counters[countersOffset + 1u], 1u);
    }
  }`
            )
          ]
        : []),
      kernel(
        'write',
        [
          read('endpoints', props.endpoints),
          ...(duplicateOwner ? [read('duplicateOwner', duplicateOwner)] : []),
          read('segmentVertices', segmentVertices),
          read('closeVertices', closeVertices),
          write('positions', output.positions)
        ],
        segments,
        `let slot = segmentVertices[segmentVerticesOffset + index];
  ${duplicateOwner ? `if (duplicateOwner[duplicateOwnerOffset + index] != index) { return; }` : ''}
  if (slot == ${none}) { return; }
  let x = endpoints[endpointsOffset + 4u * index];
  let y = endpoints[endpointsOffset + 4u * index + 1u];
  positions[positionsOffset + 2u * slot] = x;
  positions[positionsOffset + 2u * slot + 1u] = y;
  let close = closeVertices[closeVerticesOffset + index];
  if (close != ${none}) {
    positions[positionsOffset + 2u * close] = x;
    positions[positionsOffset + 2u * close + 1u] = y;
  }`
      ),
      kernel(
        'offsets',
        [
          read('ringStarts', ringStarts),
          read('ringScan', ringScan),
          read('vertexScan', vertexScan),
          read('ringCount', ringCount),
          write('ringOffsets', output.ringOffsets),
          ...(areaOffsets ? [write('shellOffsets', areaOffsets)] : [])
        ],
        ringCapacity + 1,
        `let total = ringScan[ringScanOffset + ${segments - 1}u];
  let written = min(index, ringCount[ringCountOffset]);
  var offset = vertexScan[vertexScanOffset + ${segments - 1}u];
  if (written < total) { offset = ringStarts[ringStartsOffset + written]; }
  ringOffsets[ringOffsetsOffset + index] = offset;
  ${areaOffsets ? 'shellOffsets[shellOffsetsOffset + index] = offset;' : ''}`
      )
    );

    // 8. Ring statistics: signed shoelace measure (orientation only for longitude/latitude),
    // hole flag, bounds, group, shell assignment.
    const ringAreas = output.ringAreas ?? transient('ring-areas', 'float32', ringCapacity);
    const ringIsHole = output.ringIsHole ?? u32('ring-is-hole', ringCapacity);
    const needsShells = Boolean(output.ringShells ?? output.polygons);
    // Lowest vertex row of every ring (smallest y, then x, then row), for the exact orientation.
    const ringLowestVertices = u32('ring-lowest-vertices', ringCapacity);
    const wideRings = allocateScratchResource(`${id}-internal-wide-rings`, resourceId =>
      createTransientView(graph, resourceId, 'uint32', ringCapacity)
    );
    // Ring bounds let the shell search reject a shell with four comparisons instead of walking it.
    const ringBounds = needsShells
      ? createTransientView(graph, `${id}-ring-bounds`, 'float32', ringCapacity * 4)
      : undefined;
    nodes.push(
      // Block hybrid: workgroup w owns rings [RING_LANES * w, RING_LANES * w + RING_LANES). Phase 1:
      // every lane sums its own ring serially when it has at most RING_LANES vertices (bit-identical
      // to the former one-thread-per-ring kernel). Phase 2: the workgroup visits the larger rings of
      // its block in ascending order and splits each across the lanes with a fixed-order tree. Thread
      // count stays the ring count rounded up to RING_LANES, and one huge ring no longer serializes
      // the stage.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-ring-stats`,
        operation: OPERATION,
        variant: 'ring-stats',
        bindings: [
          read('ringOffsets', output.ringOffsets),
          read('positions', output.positions),
          read('ringCount', ringCount),
          write('areas', ringAreas, 'f32'),
          write('lowestVertices', ringLowestVertices),
          write('wideRings', wideRings),
          ...(ringBounds ? [write('bounds', ringBounds, 'f32')] : [])
        ],
        invocationCount: Math.ceil(ringCapacity / RING_LANES) * RING_LANES,
        workgroupSize: RING_LANES,
        guardIndex: false,
        declarations: `const RING_CAPACITY: u32 = ${ringCapacity}u;
const RING_LANES: u32 = ${RING_LANES}u;
const BOUNDS_LARGE: f32 = 3.402823466e38;
${RING_RANGE_WGSL}
${RING_WIDE_ORDER_WGSL}
var<workgroup> largeBits: array<atomic<u32>, 2>;
var<workgroup> largeBitsCopy: array<u32, 2>;
var<workgroup> largeFirst: array<u32, ${RING_LANES}>;
var<workgroup> largeLast: array<u32, ${RING_LANES}>;
var<workgroup> partialSum: array<f32, ${RING_LANES}>;
var<workgroup> partialMinimum: array<vec2f, ${RING_LANES}>;
var<workgroup> partialMaximum: array<vec2f, ${RING_LANES}>;
var<workgroup> partialLowest: array<u32, ${RING_LANES}>;
var<workgroup> partialWide: array<u32, ${RING_LANES}>;
fn getVertex(vertex: u32) -> vec2f {
  return vec2f(bitcast<f32>(positions[positionsOffset + 2u * vertex]), bitcast<f32>(positions[positionsOffset + 2u * vertex + 1u]));
}
fn ringVertexNeedsExact(vertex: u32) -> bool {
  return ringNeedsExactWord(positions[positionsOffset + 2u * vertex]) ||
    ringNeedsExactWord(positions[positionsOffset + 2u * vertex + 1u]);
}
// Lexicographic (y, x, row) order of vertex rows: the lowest vertex is an extreme point of the ring.
fn isLowerVertex(vertex: u32, other: u32) -> bool {
  let p = getVertex(vertex);
  let q = getVertex(other);
  return p.y < q.y || (p.y == q.y && (p.x < q.x || (p.x == q.x && vertex < other)));
}
fn ringBoundsMinimum(first: vec2f, second: vec2f) -> vec2f {
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second)) { return ringWideMinimumPoint(first, second); }
  return min(first, second);
}
fn ringBoundsMaximum(first: vec2f, second: vec2f) -> vec2f {
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second)) { return ringWideMaximumPoint(first, second); }
  return max(first, second);
}
fn publishRing(ring: u32, sum: f32, minimum: vec2f, maximum: vec2f, lowest: u32, wide: u32) {
  let area = 0.5 * sum;
  areas[areasOffset + ring] = area;
  lowestVertices[lowestVerticesOffset + ring] = lowest;
  wideRings[wideRingsOffset + ring] = wide;
  ${ringBounds ? 'bounds[boundsOffset + 4u * ring] = minimum.x; bounds[boundsOffset + 4u * ring + 1u] = minimum.y; bounds[boundsOffset + 4u * ring + 2u] = maximum.x; bounds[boundsOffset + 4u * ring + 3u] = maximum.y;' : ''}
}`,
        body: `let lane = localInvocationIndex;
  let ringBase = workgroupIndex * RING_LANES;
  let ownRing = ringBase + lane;
  // Phase 1: this lane's own ring, serially when small; larger rings are queued for phase 2.
  if (ownRing < RING_CAPACITY) {
    if (ownRing >= ringCount[ringCountOffset]) {
      publishRing(ownRing, 0.0, vec2f(0.0), vec2f(0.0), 0u, 0u);
    } else {
      let first = ringOffsets[ringOffsetsOffset + ownRing];
      let last = ringOffsets[ringOffsetsOffset + ownRing + 1u];
      if (last - first <= RING_LANES) {
        let origin = getVertex(first);
        var wide = ringVertexNeedsExact(first);
        var sum = 0.0;
        var minimum = origin;
        var maximum = origin;
        var lowest = first;
        for (var vertex = first; vertex + 1u < last; vertex++) {
          let p = getVertex(vertex);
          let q = getVertex(vertex + 1u);
          minimum = ringBoundsMinimum(minimum, q);
          maximum = ringBoundsMaximum(maximum, q);
          if (isLowerVertex(vertex + 1u, lowest)) { lowest = vertex + 1u; }
          wide = wide || ringVertexNeedsExact(vertex) || ringVertexNeedsExact(vertex + 1u);
          if (!wide) {
            let a = p - origin;
            let b = q - origin;
            sum += a.x * b.y - b.x * a.y;
          }
        }
        publishRing(ownRing, sum, minimum, maximum, lowest, select(0u, 1u, wide));
      } else {
        largeFirst[lane] = first;
        largeLast[lane] = last;
        atomicOr(&largeBits[lane / 32u], 1u << (lane % 32u));
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    largeBitsCopy[0] = atomicLoad(&largeBits[0]);
    largeBitsCopy[1] = atomicLoad(&largeBits[1]);
  }
  // Phase 2: every barrier below is in workgroup-uniform control flow (the queue is read through
  // workgroupUniformLoad), and the queued rings are visited in ascending order.
  for (var word = 0u; word < 2u; word++) {
    var pending = workgroupUniformLoad(&largeBitsCopy[word]);
    while (pending != 0u) {
      let slot = word * 32u + firstTrailingBit(pending);
      pending = pending & (pending - 1u);
      let first = workgroupUniformLoad(&largeFirst[slot]);
      let last = workgroupUniformLoad(&largeLast[slot]);
      let origin = getVertex(first);
      var wide = ringVertexNeedsExact(first);
      var sum = 0.0;
      var minimum = vec2f(BOUNDS_LARGE);
      var maximum = vec2f(-BOUNDS_LARGE);
      var lowest = first;
      for (var vertex = first + lane; vertex + 1u < last; vertex += RING_LANES) {
        let p = getVertex(vertex);
        let q = getVertex(vertex + 1u);
        minimum = ringBoundsMinimum(minimum, q);
        maximum = ringBoundsMaximum(maximum, q);
        if (isLowerVertex(vertex + 1u, lowest)) { lowest = vertex + 1u; }
        wide = wide || ringVertexNeedsExact(vertex) || ringVertexNeedsExact(vertex + 1u);
        if (!wide) {
          let a = p - origin;
          let b = q - origin;
          sum += a.x * b.y - b.x * a.y;
        }
      }
      partialSum[lane] = sum;
      partialMinimum[lane] = minimum;
      partialMaximum[lane] = maximum;
      partialLowest[lane] = lowest;
      partialWide[lane] = select(0u, 1u, wide);
      workgroupBarrier();
      for (var stride = RING_LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
          partialSum[lane] += partialSum[lane + stride];
          partialMinimum[lane] = ringBoundsMinimum(partialMinimum[lane], partialMinimum[lane + stride]);
          partialMaximum[lane] = ringBoundsMaximum(partialMaximum[lane], partialMaximum[lane + stride]);
          partialWide[lane] |= partialWide[lane + stride];
          if (isLowerVertex(partialLowest[lane + stride], partialLowest[lane])) {
            partialLowest[lane] = partialLowest[lane + stride];
          }
        }
        workgroupBarrier();
      }
      if (lane == 0u) {
        publishRing(ringBase + slot, partialSum[0], ringBoundsMinimum(partialMinimum[0], origin), ringBoundsMaximum(partialMaximum[0], origin), partialLowest[0], partialWide[0]);
      }
    }
  }`
      })
    );
    // Area needs the same full exponent range as wide turns. Keep the normal frame's existing
    // reduction unchanged and launch the integer reduction only when a wide coordinate was read.
    // Cap workgroups before multiplying by the group width to keep linear invocation IDs in u32.
    const wideAreaWorkgroups = Math.min(ringCapacity, Math.floor(0xffffffff / RING_LANES));
    const wideAreaInvocationCount = wideAreaWorkgroups * RING_LANES;
    const wideAreaGate = createWGSLDispatchGate(graph, {
      id: `${id}-internal-wide-area-dispatch`,
      operation: OPERATION,
      shapes: [[wideAreaInvocationCount, RING_LANES]]
    });
    nodes.push(
      kernel(
        'arm-wide-area',
        [read('counters', counters), wideAreaGate.binding],
        1,
        `${wideAreaGate.armWGSL}
  if (counters[countersOffset + ${RING_COUNTER_WIDE_FRAME}u] == 0u) { ${wideAreaGate.disarmWGSL} }`
      ),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-ring-wide-area`,
        operation: OPERATION,
        variant: 'ring-wide-area',
        bindings: [
          read('ringOffsets', output.ringOffsets),
          read('positions', output.positions),
          read('wideRings', wideRings),
          write('areas', ringAreas, 'f32'),
          {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'},
          ...areaViews.map(({view}, index) => write(`areaKeys${index}`, view))
        ],
        invocationCount: wideAreaInvocationCount,
        workgroupSize: RING_LANES,
        guardIndex: false,
        ...wideAreaGate.getGate(0),
        declarations: `${RING_WIDE_ARITHMETIC_WGSL}
${RING_WIDE_AREA_WGSL}
${areaKeyWGSL.store}
const RING_LANES: u32 = ${RING_LANES}u;
const RING_CAPACITY: u32 = ${ringCapacity}u;
const AREA_WORKGROUPS: u32 = ${wideAreaWorkgroups}u;
var<workgroup> areaRange: vec2u;
var<workgroup> areaSums: array<RingWideSum, ${RING_LANES}>;
fn getVertex(vertex: u32) -> vec2f {
  return bitcast<vec2f>(vec2u(positions[positionsOffset + 2u * vertex], positions[positionsOffset + 2u * vertex + 1u]));
}`,
        body: `let lane = localInvocationIndex;
  if (workgroupIndex >= AREA_WORKGROUPS) { return; }
  for (var ring = workgroupIndex; ring < RING_CAPACITY; ring += AREA_WORKGROUPS) {
    if (lane == 0u) {
      areaRange = vec2u(0u);
      if (wideRings[wideRingsOffset + ring] != 0u) {
        areaRange = vec2u(ringOffsets[ringOffsetsOffset + ring], ringOffsets[ringOffsetsOffset + ring + 1u]);
      }
    }
    let vertexRange = workgroupUniformLoad(&areaRange);
    if (vertexRange.x == vertexRange.y) {
      if (RING_CAPACITY - ring <= AREA_WORKGROUPS) { break; }
      continue;
    }
    var sum: RingWideSum;
    for (var relative = lane; relative + 1u < vertexRange.y - vertexRange.x; relative += RING_LANES) {
      let vertex = vertexRange.x + relative;
      ringWideAddEdge(&sum, getVertex(vertex), getVertex(vertex + 1u), false);
    }
    areaSums[lane] = sum;
    workgroupBarrier();
    for (var stride = RING_LANES / 2u; stride > 0u; stride /= 2u) {
      if (lane < stride) {
        var other = areaSums[lane + stride];
        ringWideMerge(&sum, &other);
        areaSums[lane] = sum;
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let area = ringWideArea(&sum);
      ${
        areaKeyWGSL.store
          ? `// Zero sums have no ordering ambiguity and need no key.
      if (area.x != 0u) { ringWideStoreShellArea(ring, vertexRange.x, &sum); }`
          : ''
      }
      areas[areasOffset + ring] = bitcast<f32>(area.x);
      if (area.y != 0u) { atomicOr(&counters[countersOffset + 3u], 1u); }
    }
    if (RING_CAPACITY - ring <= AREA_WORKGROUPS) { break; }
  }`
      })
    );
    // Rule 1 on the ordinary path: a ring's orientation is the exact turn at its lowest vertex (an extreme point, so the
    // turn there is the ring's winding for any ring that does not pass it twice), not the sign of
    // the f32 shoelace sum, which a thin or near-degenerate ring can get wrong. Neighbors equal to
    // the lowest vertex are skipped; a zero turn (a spike, or a ring with fewer than three distinct
    // vertices) falls back to the area sign.
    nodes.push(
      kernel(
        'ring-orientation',
        [
          read('ringOffsets', output.ringOffsets),
          read('positions', output.positions, 'f32'),
          read('ringCount', ringCount),
          write('areas', ringAreas, 'f32'),
          read('lowestVertices', ringLowestVertices),
          write('wideRings', wideRings),
          write('isHole', ringIsHole)
        ],
        ringCapacity,
        `isHole[isHoleOffset + index] = 0u;
  if (index >= ringCount[ringCountOffset]) { return; }
  let first = ringOffsets[ringOffsetsOffset + index];
  let last = ringOffsets[ringOffsetsOffset + index + 1u];
  let area = areas[areasOffset + index];
  var orientation = i32(sign(area));
  if (wideRings[wideRingsOffset + index] != 0u) {
    let hole = select(0u, 1u, orientation * ${shellSign} < 0);
    isHole[isHoleOffset + index] = hole;
    // The area pass has consumed the flag. Reuse its word to carry the shell-record kind.
    wideRings[wideRingsOffset + index] = hole | ${RING_SHELL_EXACT_FLAG}u;
    return;
  }
  // Closed ring: rows [first, last - 1) are its distinct vertex slots, row last - 1 repeats first.
  if (last >= first + 4u) {
    let slots = last - first - 1u;
    var lowest = lowestVertices[lowestVerticesOffset + index];
    if (lowest == last - 1u) { lowest = first; }
    let vertex = getRingVertex(lowest);
    var previous = lowest;
    var next = lowest;
    for (var step = 1u; step < slots; step++) {
      previous = select(previous - 1u, last - 2u, previous == first);
      if (any(getRingVertex(previous) != vertex)) { break; }
    }
    for (var step = 1u; step < slots; step++) {
      next = select(next + 1u, first, next == last - 2u);
      if (any(getRingVertex(next) != vertex)) { break; }
    }
    let turn = exactOrientSigns(
      1u,
      array<vec2f, 4>(getRingVertex(previous), vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(vertex, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(getRingVertex(next), vec2f(0.0), vec2f(0.0), vec2f(0.0))
    ).signs.x;
    if (turn != 0) { orientation = turn; }
    // A ring that turns at a lowest vertex it passes once encloses area, whatever the f32 sum
    // says: a face thinner than one f32 step can sum to exactly 0, and a ring of area 0 is
    // read downstream as an empty walk and left out of the polygons. Such a ring gets the smallest
    // normal float with the sign of its exact turn. (A walk out and back along one path has no
    // turn at a tip, and passes any other lowest vertex twice: it stays 0.)
    if (area == 0.0 && turn != 0) {
      var passes = 0u;
      var before = getRingVertex(last - 2u);
      for (var row = first; row + 1u < last; row++) {
        let current = getRingVertex(row);
        if (all(current == vertex) && any(before != vertex)) { passes++; }
        before = current;
      }
      if (passes == 1u) { areas[areasOffset + index] = f32(turn) * 1.17549435e-38; }
    }
  }
  let hole = select(0u, 1u, orientation * ${shellSign} < 0);
  isHole[isHoleOffset + index] = hole;
  wideRings[wideRingsOffset + index] = hole;`,
        `${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
fn getRingVertex(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`
      )
    );
    const ringGroups =
      output.ringGroups ?? (hasGroups ? u32('ring-groups', ringCapacity) : undefined);
    if (ringGroups && props.groups) {
      nodes.push(
        kernel(
          'ring-groups',
          [
            read('ringLeaders', ringLeaders),
            read('ringCount', ringCount),
            ...groupBinding,
            write('ringGroups', ringGroups)
          ],
          ringCapacity,
          `ringGroups[ringGroupsOffset + index] = 0u;
  if (index < ringCount[ringCountOffset]) {
    ringGroups[ringGroupsOffset + index] = groups[groupsOffset + ringLeaders[ringLeadersOffset + index]];
  }`
        )
      );
    }
    const ringShells =
      output.ringShells ?? (output.polygons ? u32('ring-shells', ringCapacity) : undefined);
    if (ringShells) {
      const leafIds =
        areaLeaves && shellScratch
          ? graph.createDataView(areaLeaves.buffer, {
              format: 'uint32',
              length: shellScratch.leafCapacity
            })
          : undefined;
      const shellIndex = getRingShellIndexNodes<Parameters>(graph, {
        id: shellIndexId,
        operation: OPERATION,
        bounds: ringBounds as GraphDataView<'float32'>,
        areas: ringAreas,
        isHole: wideRings,
        count: ringCount,
        groups: ringGroups,
        records: areaRecords,
        leafIds
      });
      const {bvh} = shellIndex;
      nodes.push(
        ...shellIndex.nodes,
        kernel(
          'ring-shells',
          [
            read('ringOffsets', areaOffsets ?? output.ringOffsets),
            read('positions', output.positions),
            read('ringBounds', ringBounds as GraphDataView<'float32'>, 'f32'),
            read('records', shellIndex.records),
            read('nodeMinima', bvh.nodeMinima, 'f32'),
            read('nodeMaxima', bvh.nodeMaxima, 'f32'),
            read('leafIds', areaLeaves ?? bvh.leafIds),
            write('shells', ringShells)
          ],
          ringCapacity,
          `shells[shellsOffset + index] = ${none};
  // The records pass marks rows beyond the live count, freeing the count binding for bounds.
  let packedKind = records[recordsOffset + RECORD_WORDS * index + 1u];
  let kind = packedKind & ${RING_SHELL_KIND_MASK}u;
  if (kind == 2u) { return; }
  if (kind == 0u) {
    shells[shellsOffset + index] = index;
    return;
  }
  let first = ringOffsets[ringOffsetsOffset + index];
  let a = getRingVertex(first);
  let b = getRingVertex(first + 1u);
  // The probe is the symbolic point infinitesimally beside the midpoint of the hole's first edge,
  // on the side away from the hole's interior (left of a clockwise hole), so it lies in the face
  // the hole bounds even when that edge runs along another ring.
  // Holes wind against the shells (exact orientation), so a hole is clockwise exactly when shells
  // are counter-clockwise.
  let holeBounds = getRingBounds(index);
  let wideHole = (packedKind & ${RING_SHELL_EXACT_FLAG}u) != 0u;
  var probe = ExactProbe(vec2f(0.0), a, b, ${shellSign > 0 ? 1 : -1});
  if (!wideHole) { probe.point = 0.5 * (a + b); }
  var best = ${none};
  var bestArea = 0.0;
  var bestBounds = vec4f(0.0);
  var bestWide = false;
  var node = 0u;
  loop {
    let hit = findShell(node, holeBounds);
    let shell = hit.x;
    if (shell == ${none}) { break; }
    node = hit.y;
    if (shell >= RING_CAPACITY) { continue; }
    let shellKind = records[recordsOffset + RECORD_WORDS * shell + 1u];
    if ((shellKind & ${RING_SHELL_KIND_MASK}u) != 0u) { continue; }
    if (records[recordsOffset + RECORD_WORDS * shell + 2u] != records[recordsOffset + RECORD_WORDS * index + 2u]) { continue; }
    // A shell around the hole is around the hole's bounding box. The boxes are exact (minima and
    // maxima of stored vertices), where the f32 areas of a thin shell and its hole can come out
    // equal or in the wrong order. A bidirected boundary produces a reverse walk of the same box
    // for the unbounded side: the probe, which lies outside that walk, keeps it from owning itself.
    let shellBounds = getRingBounds(shell);
    let wideShell = (shellKind & ${RING_SHELL_EXACT_FLAG}u) != 0u;
    let wideProbe = wideHole || wideShell;
    if (wideProbe) {
      if (!ringWideBoundsContain(shellBounds, holeBounds)) { continue; }
    } else if (!boundsContain(shellBounds, holeBounds)) { continue; }
    let area = abs(bitcast<f32>(records[recordsOffset + RECORD_WORDS * shell]));
    if (best != ${none}) {
      // Two shells around one point of a planar boundary are nested, and the inner one has its box
      // inside the other's. Only shells whose boxes are equal or do not nest are ordered by their
      // published area (smaller first). Two wide shells with equal published magnitudes use
      // their exact area magnitudes before falling back to ring index.
      var insideBest = boundsContain(bestBounds, shellBounds);
      var aroundBest = boundsContain(shellBounds, bestBounds);
      if (wideShell || bestWide) {
        insideBest = ringWideBoundsContain(bestBounds, shellBounds);
        aroundBest = ringWideBoundsContain(shellBounds, bestBounds);
      }
      if (aroundBest && !insideBest) { continue; }
      if (insideBest == aroundBest) {
        if (area > bestArea) { continue; }
        ${
          areaKeyWGSL.compare
            ? `if (area == bestArea && area != 0.0 && wideShell && bestWide) {
          let areaOrder = ringWideCompareShellAreas(shell, best);
          if (areaOrder > 0 || (areaOrder == 0 && shell > best)) { continue; }
        } else `
            : ''
        }if (area == bestArea && shell > best) { continue; }
      }
    }
    // A probe outside the shell's bounding box (or left of it, where a closed ring crosses the ray
    // an even number of times) cannot be inside: skip the vertex walk.
    let point = probe.point;
    if (!wideProbe && (point.y < shellBounds.y || point.y > shellBounds.w || point.x < shellBounds.x || point.x > shellBounds.z)) { continue; }
    let shellFirst = ringOffsets[ringOffsetsOffset + shell];
    let shellLast = ringOffsets[ringOffsetsOffset + shell + 1u];
    var inside = false;
    if (wideProbe) {
      inside = ringWideContainsProbe(probe, shellFirst, shellLast);
    } else {
      inside = (getShellWinding(probe, shellFirst, shellLast).x & 1) != 0;
    }
    if (inside) {
      best = shell;
      bestArea = area;
      bestBounds = shellBounds;
      bestWide = wideShell;
    }
  }
  shells[shellsOffset + index] = best;`,
          `const RECORD_WORDS: u32 = ${RING_SHELL_RECORD_WORDS}u;
const RING_CAPACITY: u32 = ${ringCapacity}u;
${shellIndex.candidateTraversalWGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_GEOMETRY_WGSL}
${RING_WIDE_ARITHMETIC_WGSL}
${RING_WIDE_SHELL_WGSL}
${areaKeyWGSL.compare}
fn getRingVertex(row: u32) -> vec2f {
  return vec2f(bitcast<f32>(positions[positionsOffset + 2u * row]), bitcast<f32>(positions[positionsOffset + 2u * row + 1u]));
}
// (minimum x, minimum y, maximum x, maximum y) of a ring's vertices.
fn getRingBounds(ring: u32) -> vec4f {
  return vec4f(
    ringBounds[ringBoundsOffset + 4u * ring], ringBounds[ringBoundsOffset + 4u * ring + 1u],
    ringBounds[ringBoundsOffset + 4u * ring + 2u], ringBounds[ringBoundsOffset + 4u * ring + 3u]);
}
${getExactRingWindingWGSL('getShellWinding', 'getRingVertex')}`
        )
      );
    }

    if (output.polygons && ringShells) {
      const {polygons} = output;
      const polygonKeys = u32('polygon-keys', ringCapacity);
      const polygonIds = u32('polygon-ids', ringCapacity);
      const sortedPolygonKeys = u32('sorted-polygon-keys', ringCapacity);
      const sortedPolygonIds = u32('sorted-polygon-ids', ringCapacity);
      const lengths = u32('polygon-lengths', ringCapacity);
      const shellFlags = u32('polygon-shell-flags', ringCapacity);
      const lengthScan = u32('polygon-length-scan', ringCapacity);
      const shellScan = u32('polygon-shell-scan', ringCapacity);
      const polygonStarts = u32('polygon-starts', ringCapacity);
      const validRings = u32('polygon-valid-rings', 1);
      nodes.push(
        kernel(
          'polygon-keys',
          [
            read('ringCount', ringCount),
            read('areas', ringAreas, 'f32'),
            read('isHole', ringIsHole),
            read('shells', ringShells),
            write('keys', polygonKeys),
            write('ids', polygonIds)
          ],
          ringCapacity,
          `ids[idsOffset + index] = index;
  var key = ${none};
  if (index < ringCount[ringCountOffset] && abs(areas[areasOffset + index]) > 0.0 && shells[shellsOffset + index] != ${none}) {
    key = shells[shellsOffset + index] * 2u + isHole[isHoleOffset + index];
  }
  keys[keysOffset + index] = key;`
        ),
        ...new GPUSort({
          id: `${id}-polygon-sort`,
          keys: polygonKeys,
          values: polygonIds,
          outputKeys: sortedPolygonKeys,
          outputValues: sortedPolygonIds
        }).getCommandNodes(graph),
        kernel(
          'polygon-lengths',
          [
            read('ringOffsets', output.ringOffsets),
            read('sortedKeys', sortedPolygonKeys),
            read('sortedIds', sortedPolygonIds),
            write('lengths', lengths),
            write('shellFlags', shellFlags)
          ],
          ringCapacity,
          `let key = sortedKeys[sortedKeysOffset + index];
  let ring = sortedIds[sortedIdsOffset + index];
  let isValid = key != ${none};
  lengths[lengthsOffset + index] = select(0u, ringOffsets[ringOffsetsOffset + ring + 1u] - ringOffsets[ringOffsetsOffset + ring] - 1u, isValid);
  shellFlags[shellFlagsOffset + index] = select(0u, 1u, isValid && (key & 1u) == 0u);`
        ),
        ...new GPUScan({
          id: `${id}-polygon-length-scan`,
          input: lengths,
          output: lengthScan,
          mode: 'inclusive'
        }).getCommandNodes(graph),
        ...new GPUScan({
          id: `${id}-polygon-shell-scan`,
          input: shellFlags,
          output: shellScan,
          mode: 'inclusive'
        }).getCommandNodes(graph),
        kernel(
          'polygon-starts',
          [
            read('shellFlags', shellFlags),
            read('shellScan', shellScan),
            write('polygonStarts', polygonStarts)
          ],
          ringCapacity,
          `if (shellFlags[shellFlagsOffset + index] != 0u) {
    polygonStarts[polygonStartsOffset + shellScan[shellScanOffset + index] - 1u] = index;
  }`
        ),
        ...(polygons.shellGroups && ringGroups
          ? [
              kernel(
                'polygon-groups',
                [
                  read('shellScan', shellScan),
                  read('polygonStarts', polygonStarts),
                  read('sortedIds', sortedPolygonIds),
                  read('ringGroups', ringGroups),
                  write('sourceIds', polygons.shellGroups)
                ],
                ringCapacity,
                `var group = ${none};
  if (index < shellScan[shellScanOffset + ${ringCapacity - 1}u]) {
    group = ringGroups[ringGroupsOffset + sortedIds[sortedIdsOffset + polygonStarts[polygonStartsOffset + index]]];
  }
  sourceIds[sourceIdsOffset + index] = group;`
              )
            ]
          : []),
        // contract-allow: single-invocation — capacity binary search, at most 32 uint32 bisections.
        kernel(
          'polygon-counts',
          [read('sortedKeys', sortedPolygonKeys), write('validRings', validRings)],
          1,
          `var low = 0u;
  var high = ${ringCapacity}u;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] == ${none}) { high = middle; } else { low = middle + 1u; }
  }
  validRings[validRingsOffset] = low;`
        ),
        kernel(
          'polygon-offsets',
          [
            read('lengthScan', lengthScan),
            read('shellScan', shellScan),
            read('polygonStarts', polygonStarts),
            read('validRings', validRings),
            write('ringOffsetsOut', polygons.ringOffsets),
            write('polygonOffsetsOut', polygons.polygonOffsets),
            write('featureOffsets', polygons.featureOffsets)
          ],
          ringCapacity + 1,
          `let polygonCount = shellScan[shellScanOffset + ${ringCapacity - 1}u];
  // Identity feature table: one feature per polygon, padded flat with the polygon count.
  featureOffsets[featureOffsetsOffset + index] = min(index, polygonCount);
  var ringOffset = 0u;
  if (index > 0u) { ringOffset = lengthScan[lengthScanOffset + index - 1u]; }
  ringOffsetsOut[ringOffsetsOutOffset + index] = ringOffset;
  var polygonOffset = validRings[validRingsOffset];
  if (index < polygonCount) { polygonOffset = polygonStarts[polygonStartsOffset + index]; }
  polygonOffsetsOut[polygonOffsetsOutOffset + index] = polygonOffset;`
        ),
        kernel(
          'polygon-gather',
          [
            read('sortedIds', sortedPolygonIds),
            read('ringOffsets', output.ringOffsets),
            read('positions', output.positions),
            read('ringOffsetsOut', polygons.ringOffsets),
            write('positionsOut', polygons.positions)
          ],
          vertexCapacity,
          `if (index >= ringOffsetsOut[ringOffsetsOutOffset + ${ringCapacity}u]) { return; }
  var low = 0u;
  var high = ${ringCapacity}u;
  while (low + 1u < high) {
    let middle = low + (high - low) / 2u;
    if (ringOffsetsOut[ringOffsetsOutOffset + middle] <= index) { low = middle; } else { high = middle; }
  }
  let ring = sortedIds[sortedIdsOffset + low];
  let source = ringOffsets[ringOffsetsOffset + ring] + (index - ringOffsetsOut[ringOffsetsOutOffset + low]);
  positionsOut[positionsOutOffset + 2u * index] = positions[positionsOffset + 2u * source];
  positionsOut[positionsOutOffset + 2u * index + 1u] = positions[positionsOffset + 2u * source + 1u];`
        )
      );
    }

    nodes.push(...getRingStatusNodes(graph, {id, output, ringScan, ringCount, counters, segments}));
    nodes.push(
      ...getRingInputCompletenessNodes(graph, {
        id,
        input: props.segmentStatus,
        output,
        counters,
        segmentFlags
      })
    );
    return nodes;

    function createJumpNode(mode: 'min' | 'sum', round: string, source: number) {
      const target = 1 - source;
      return createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${mode}-jump-${round}`,
        operation: OPERATION,
        variant: `${mode}-jump`,
        bindings: [
          read('pointerIn', pointerSets[source]),
          read('valueIn', valueSets[source]),
          write('pointerOut', pointerSets[target]),
          write('valueOut', valueSets[target])
        ],
        invocationCount: segments,
        body: `let successor = pointerIn[pointerInOffset + index];
  var value = valueIn[valueInOffset + index];
  var pointer = successor;
  if (successor != ${none}) {
    value = ${
      mode === 'min'
        ? 'min(value, valueIn[valueInOffset + successor])'
        : 'value + valueIn[valueInOffset + successor]'
    };
    pointer = pointerIn[pointerInOffset + successor];
  }
  pointerOut[pointerOutOffset + index] = pointer;
  valueOut[valueOutOffset + index] = value;`
      });
    }
  }
}
