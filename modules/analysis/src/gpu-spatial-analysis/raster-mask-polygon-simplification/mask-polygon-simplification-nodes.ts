// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {getKeyPairSortNodes} from '../../analysis-core/kernels/key-pair-grouping';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH,
  GPUCoverageSimplification
} from '../polygon-coverage-simplification/index';
import type {GPURasterMaskPolygonSimplificationProps} from './gpu-raster-mask-polygon-simplification';
import {MASK_POLYGON_STATUS_FIELDS} from '../../raster-analysis/mask-polygons/mask-polygons-kernels';
import {
  createMaskPolygonShortcutProvenanceNodes,
  MASK_POINT_OCCURRENCE_RADIUS
} from './mask-polygon-shortcut-provenance';

const OPERATION = 'GPURasterMaskPolygonSimplification';
// Word positions of the existing coverage topology statistics port.
const COVERAGE_REMAINING_CONFLICTS_WORD = 1;
const COVERAGE_PAIR_OVERFLOW_WORD = 3;
// Leave exponent headroom for the line metric's coordinate differences, products and quotient.
const MINIMUM_NONZERO_METRIC_COORDINATE = 2 ** -16;
const MAXIMUM_METRIC_COORDINATE = 2 ** 22;

export const MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS = [
  ...MASK_POLYGON_STATUS_FIELDS,
  'inputIncomplete',
  'candidateOverflow',
  'approximation',
  'converged',
  'iterationLimitReached'
] as const;

// All indices are words relative to the respective binding offset.
const LIVE_WORDS = /* wgsl */ `
const LIVE_POLYGON_COUNT: u32 = 0u;
const LIVE_RING_COUNT: u32 = 1u;
const LIVE_VERTEX_COUNT: u32 = 2u;
const INPUT_INCOMPLETE: u32 = 3u;
const RUN_SIMPLIFICATION: u32 = 4u;
`;
const CHOICE_WORDS = /* wgsl */ `
const USE_SIMPLIFICATION: u32 = 0u;
const CANDIDATE_OVERFLOW: u32 = 1u;
const CONVERGED: u32 = 2u;
`;
const OUTPUT_WORDS = /* wgsl */ `
const OUTPUT_COUNT: u32 = 0u;
const OUTPUT_RING_COUNT: u32 = 2u;
const OUTPUT_VERTEX_COUNT: u32 = 4u;
`;

const read = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'u32') =>
  ({name, view, type, access: 'read'}) as const;
const write = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'u32') =>
  ({name, view, type, access: 'read_write'}) as const;

type NodeProps = Required<Omit<GPURasterMaskPolygonSimplificationProps, 'id' | 'spatialContext'>> &
  Pick<GPURasterMaskPolygonSimplificationProps, 'spatialContext'> & {
    id: string;
    topologyIterationCount: number;
  };

/** Convert just the live prefixes, run the coverage simplifier and publish complete polygons. @internal */
export function createMaskPolygonSimplificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NodeProps
): GPUCommandNode<Parameters>[] {
  const {id, input, output, parameters} = props;
  const vertexCapacity = Math.max(1, input.positions.length);
  const ringOffsetLength = Math.max(2, input.ringOffsets.length);
  const polygonOffsetLength = Math.max(2, input.polygonOffsets.length);
  const polygonCapacity = output.polygonOffsets.length - 1;
  const ringCapacity = output.ringOffsets.length - 1;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const positions = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'float32x2', vertexCapacity);
  function kernel(
    variant: string,
    descriptor: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: OPERATION,
        variant,
        ...descriptor
      })
    );
  }

  const live = words('live', 5);
  const implicitPositions = positions('implicit-positions');
  const implicitRings = words('implicit-rings', ringOffsetLength);
  const packedPolygons = words('packed-polygons', polygonOffsetLength);
  const featureOffsets = words('feature-offsets', polygonOffsetLength);
  const pointFirstWord = words('point-first-word', vertexCapacity);
  const pointSecondWord = words('point-second-word', vertexCapacity);
  const hasPositions = input.positions.length > 0;
  const metricUnsafe = words('metric-unsafe', 1);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-metric-unsafe-clear`,
      operation: OPERATION,
      view: metricUnsafe,
      type: 'u32',
      value: '0u'
    })
  );
  if (hasPositions) {
    kernel('check-metric-range', {
      bindings: [
        read('vertexCount', input.status.vertexCount),
        read('sourcePositions', input.positions),
        write('metricUnsafe', metricUnsafe, 'atomic<u32>')
      ],
      invocationCount: input.positions.length,
      declarations: `
const MINIMUM_NONZERO_WORD: u32 = bitcast<u32>(f32(${MINIMUM_NONZERO_METRIC_COORDINATE}));
const MAXIMUM_WORD: u32 = bitcast<u32>(f32(${MAXIMUM_METRIC_COORDINATE}));
fn outsideMetricRange(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude != 0u && (magnitude < MINIMUM_NONZERO_WORD || magnitude > MAXIMUM_WORD);
}`,
      body: `
  if (index >= vertexCount[vertexCountOffset]) { return; }
  let word = sourcePositionsOffset + 2u * index;
  if (outsideMetricRange(sourcePositions[word]) || outsideMetricRange(sourcePositions[word + 1u])) {
    atomicOr(&metricUnsafe[metricUnsafeOffset], 1u);
  }`
    });
  }
  kernel('read-live-counts', {
    bindings: [
      read('count', input.status.count),
      read('ringCount', input.status.ringCount),
      read('vertexCount', input.status.vertexCount),
      read('complete', input.status.complete),
      read('overflow', input.status.overflow),
      read('tolerance', parameters, 'f32'),
      read('metricUnsafe', metricUnsafe),
      write('live', live)
    ],
    invocationCount: 1,
    declarations: LIVE_WORDS + IS_FINITE_FLOAT_WGSL,
    body: `
  let polygonCount = count[countOffset];
  let inputIncomplete = complete[completeOffset] == 0u || overflow[overflowOffset] != 0u;
  let distanceTolerance = tolerance[toleranceOffset];
  live[liveOffset + LIVE_POLYGON_COUNT] = polygonCount;
  live[liveOffset + LIVE_RING_COUNT] = ringCount[ringCountOffset];
  live[liveOffset + LIVE_VERTEX_COUNT] = vertexCount[vertexCountOffset];
  live[liveOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  live[liveOffset + RUN_SIMPLIFICATION] =
    u32(polygonCount != 0u && !inputIncomplete && metricUnsafe[metricUnsafeOffset] == 0u &&
        isFiniteFloat(distanceTolerance) && distanceTolerance > 0.0);`
  });
  kernel('implicit-ring-offsets', {
    bindings: [
      read('live', live),
      read('closedRings', input.ringOffsets),
      write('implicitRings', implicitRings)
    ],
    invocationCount: ringOffsetLength,
    declarations: LIVE_WORDS,
    // Terminal padding gives every spare ring an empty interval, without reading its stale offset.
    body: `
  var implicitBegin = 0u;
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u) {
    let ring = min(index, live[liveOffset + LIVE_RING_COUNT]);
    implicitBegin = closedRings[closedRingsOffset + ring] - ring;
  }
  implicitRings[implicitRingsOffset + index] = implicitBegin;`
  });
  kernel('coverage-feature-offsets', {
    bindings: [
      read('live', live),
      read('sourcePolygons', input.polygonOffsets),
      write('packedPolygons', packedPolygons),
      write('featureOffsets', featureOffsets)
    ],
    invocationCount: polygonOffsetLength,
    declarations: LIVE_WORDS,
    body: `
  var polygon = 0u;
  var firstRing = 0u;
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u) {
    polygon = min(index, live[liveOffset + LIVE_POLYGON_COUNT]);
    firstRing = sourcePolygons[sourcePolygonsOffset + polygon];
  }
  packedPolygons[packedPolygonsOffset + index] = firstRing;
  featureOffsets[featureOffsetsOffset + index] = polygon;`
  });
  kernel('implicit-positions', {
    bindings: [
      ...(hasPositions
        ? [
            read('live', live),
            read('implicitRings', implicitRings),
            read('closedPositions', input.positions)
          ]
        : []),
      write('implicitPositions', implicitPositions),
      write('pointFirstWord', pointFirstWord),
      write('pointSecondWord', pointSecondWord)
    ],
    invocationCount: vertexCapacity,
    declarations: hasPositions ? LIVE_WORDS + getBinarySearchWGSL('implicitRings') : '',
    body: `
  var point = vec2u(0xffffffffu);
  ${
    hasPositions
      ? `
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  let liveVertexCount = live[liveOffset + LIVE_VERTEX_COUNT];
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u && index < liveVertexCount - ringCount) {
    let ring = upperBoundImplicitRings(0u, ringCount + 1u, index) - 1u;
    let sourceWord = closedPositionsOffset + 2u * (index + ring);
    point = vec2u(closedPositions[sourceWord], closedPositions[sourceWord + 1u]);
  }`
      : ''
  }
  implicitPositions[implicitPositionsOffset + index * 2u] = point.x;
  implicitPositions[implicitPositionsOffset + index * 2u + 1u] = point.y;
  pointFirstWord[pointFirstWordOffset + index] = point.x;
  pointSecondWord[pointSecondWordOffset + index] = point.y;`
  });

  const simplifiedRings = words('simplified-rings', ringOffsetLength);
  const simplifiedPositions = positions('simplified-positions');
  const keepMask = words('keep-mask', vertexCapacity);
  const topologyStatistics = words(
    'topology-statistics',
    GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH
  );
  const coverageConverged = words('coverage-converged', 1);
  const coverageOverflow = words('coverage-overflow', 1);
  nodes.push(
    ...new GPUCoverageSimplification({
      id: `${id}-coverage`,
      positions: implicitPositions,
      ringOffsets: implicitRings,
      polygonOffsets: packedPolygons,
      featureOffsets,
      spatialContext: props.spatialContext,
      parameters,
      simplifyBoundary: props.simplifyBoundary,
      maximumIterations: props.maximumIterations,
      topologyIterationCount: props.topologyIterationCount,
      topologyPairCapacity: props.topologyPairCapacity,
      output: {
        positions: simplifiedPositions,
        ringOffsets: simplifiedRings,
        outputMask: keepMask,
        topologyStatistics,
        status: {converged: coverageConverged, overflow: coverageOverflow}
      }
    }).getCommandNodes(graph)
  );

  const shortcutGuard = words('shortcut-guard', 1);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-shortcut-guard-clear`,
      operation: OPERATION,
      view: shortcutGuard,
      type: 'u32',
      value: '0u'
    })
  );
  if (hasPositions) {
    const pointSort = getKeyPairSortNodes(
      graph,
      `${id}-contact`,
      OPERATION,
      vertexCapacity,
      pointFirstWord,
      pointSecondWord
    );
    nodes.push(...pointSort.nodes);
    nodes.push(
      ...createMaskPolygonShortcutProvenanceNodes(graph, {
        id,
        live,
        liveWords: LIVE_WORDS,
        points: implicitPositions,
        implicitRings,
        simplifiedRings,
        sortedItems: pointSort.sortedItems,
        keepMask,
        shortcutGuard
      })
    );
    kernel('check-point-contacts', {
      bindings: [
        read('live', live),
        read('implicitRings', implicitRings),
        read('points', implicitPositions),
        read('sortedItems', pointSort.sortedItems),
        read('keepMask', keepMask),
        read('simplifiedRings', simplifiedRings),
        write('shortcutGuard', shortcutGuard, 'atomic<u32>')
      ],
      invocationCount: vertexCapacity,
      declarations: `
${LIVE_WORDS}
${getBinarySearchWGSL('implicitRings')}
const OCCURRENCE_RADIUS: u32 = ${MASK_POINT_OCCURRENCE_RADIUS}u;
fn pointAt(vertex: u32) -> vec2u {
  let word = pointsOffset + vertex * 2u;
  return vec2u(points[word], points[word + 1u]);
}
fn matches(sortedIndex: u32, point: vec2u) -> bool {
  return all(pointAt(sortedItems[sortedItemsOffset + sortedIndex]) == point);
}
fn neighbours(vertex: u32, ringCount: u32) -> vec4u {
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, vertex) - 1u;
  let begin = implicitRings[implicitRingsOffset + ring];
  let end = implicitRings[implicitRingsOffset + ring + 1u];
  let previous = select(vertex - 1u, end - 1u, vertex == begin);
  let following = select(vertex + 1u, begin, vertex + 1u == end);
  return vec4u(pointAt(previous), pointAt(following));
}`,
      // A ring that revisits a point contains contact-delimited loops. Retaining the visits
      // alone cannot certify those loops' area or winding, so freeze that ring in its entirety.
      // For different rings, an ordinary two-sided arc has opposite incident edge words.
      body: `
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  let liveLength = implicitRings[implicitRingsOffset + ringCount];
  if (index >= liveLength) { return; }
  let vertex = sortedItems[sortedItemsOffset + index];
  let point = pointAt(vertex);
  let previous = index > 0u && matches(index - 1u, point);
  let following = index + 1u < liveLength && matches(index + 1u, point);
  if (!previous && !following) { return; }
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, vertex) - 1u;
  let ringBegin = implicitRings[implicitRingsOffset + ring];
  let ringEnd = implicitRings[implicitRingsOffset + ring + 1u];
  let simplifiedLength = simplifiedRings[simplifiedRingsOffset + ring + 1u] -
    simplifiedRings[simplifiedRingsOffset + ring];
  if (simplifiedLength < ringEnd - ringBegin) {
    let firstOccurrence = max(index, OCCURRENCE_RADIUS) - OCCURRENCE_RADIUS;
    for (var step = 0u; step <= 2u * OCCURRENCE_RADIUS; step++) {
      let occurrence = firstOccurrence + step;
      if (occurrence >= liveLength || occurrence > index + OCCURRENCE_RADIUS) { break; }
      let sibling = sortedItems[sortedItemsOffset + occurrence];
      if (sibling != vertex && sibling >= ringBegin && sibling < ringEnd &&
          all(pointAt(sibling) == point)) {
        atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
        return;
      }
    }
  }
  if (keepMask[keepMaskOffset + vertex] != 0u) { return; }
  if ((previous && following) ||
      (index > 1u && matches(index - 2u, point)) ||
      (index + 2u < liveLength && matches(index + 2u, point))) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let other = sortedItems[sortedItemsOffset + select(index + 1u, index - 1u, previous)];
  let forward = neighbours(vertex, ringCount);
  let backward = neighbours(other, ringCount);
  if (keepMask[keepMaskOffset + other] != 0u || any(forward != backward.zwxy)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`
    });
    kernel('check-ring-winding', {
      bindings: [
        read('live', live),
        read('packedPolygons', packedPolygons),
        read('implicitRings', implicitRings),
        read('original', implicitPositions),
        read('simplifiedRings', simplifiedRings),
        read('simplified', simplifiedPositions),
        write('shortcutGuard', shortcutGuard, 'atomic<u32>')
      ],
      invocationCount: ringOffsetLength - 1,
      declarations: `
${LIVE_WORDS}
${getBinarySearchWGSL('packedPolygons')}
${EXACT_ORIENTATION_WGSL}
fn simplifiedPoint(vertex: u32) -> vec2f {
  let word = simplifiedOffset + 2u * vertex;
  return bitcast<vec2f>(vec2u(simplified[word], simplified[word + 1u]));
}`,
      // The source starts at its lexicographic minimum. If it survives, it is also the
      // simplified ring's minimum. The turn there certifies winding for a simple ring.
      body: `
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u || index >= live[liveOffset + LIVE_RING_COUNT]) { return; }
  let polygon = upperBoundPackedPolygons(0u, live[liveOffset + LIVE_POLYGON_COUNT] + 1u, index) - 1u;
  let shell = packedPolygons[packedPolygonsOffset + polygon] == index;
  let begin = simplifiedRings[simplifiedRingsOffset + index];
  let end = simplifiedRings[simplifiedRingsOffset + index + 1u];
  if (end - begin < 3u) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let originalWord = originalOffset + 2u * implicitRings[implicitRingsOffset + index];
  let originalFirst = vec2u(original[originalWord], original[originalWord + 1u]);
  let first = simplifiedPoint(begin);
  if (any(bitcast<vec2u>(first) != originalFirst) ||
      orientSign(simplifiedPoint(end - 1u), first, simplifiedPoint(begin + 1u)) != select(-1, 1, shell)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`
    });
  }

  const choice = words('choice', 3);
  kernel('choose-geometry', {
    bindings: [
      read('live', live),
      read('coverageConverged', coverageConverged),
      read('coverageOverflow', coverageOverflow),
      read('topologyStatistics', topologyStatistics),
      read('shortcutGuard', shortcutGuard),
      write('choice', choice)
    ],
    invocationCount: 1,
    declarations: LIVE_WORDS + CHOICE_WORDS,
    body: `
  let ran = live[liveOffset + RUN_SIMPLIFICATION] != 0u;
  let lostCandidates = ran &&
    topologyStatistics[topologyStatisticsOffset + ${COVERAGE_PAIR_OVERFLOW_WORD}u] != 0u;
  let certified = topologyStatistics[topologyStatisticsOffset + ${COVERAGE_REMAINING_CONFLICTS_WORD}u] == 0u &&
    coverageOverflow[coverageOverflowOffset] == 0u && shortcutGuard[shortcutGuardOffset] == 0u;
  choice[choiceOffset + USE_SIMPLIFICATION] = u32(ran && certified && !lostCandidates);
  choice[choiceOffset + CANDIDATE_OVERFLOW] = u32(lostCandidates);
  choice[choiceOffset + CONVERGED] = u32(!ran || coverageConverged[coverageConvergedOffset] != 0u);`
  });

  const counts = words('output-counts', MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS.length);
  kernel('apply-output-capacities', {
    bindings: [
      read('live', live),
      read('choice', choice),
      read('polygonOffsets', input.polygonOffsets),
      read('closedRings', input.ringOffsets),
      read('simplifiedRings', simplifiedRings),
      write('counts', counts)
    ],
    invocationCount: 1,
    declarations: `
${LIVE_WORDS}
${CHOICE_WORDS}
${getBinarySearchWGSL('polygonOffsets')}
const POLYGON_CAPACITY: u32 = ${polygonCapacity}u;
const RING_CAPACITY: u32 = ${ringCapacity}u;
const VERTEX_CAPACITY: u32 = ${output.positions.length}u;
fn closedVertexOffset(ring: u32, useSimplification: bool) -> u32 {
  if (useSimplification) { return simplifiedRings[simplifiedRingsOffset + ring] + ring; }
  return closedRings[closedRingsOffset + ring];
}`,
    body: `
  let useSimplification = choice[choiceOffset + USE_SIMPLIFICATION] != 0u;
  let liveCount = live[liveOffset + LIVE_POLYGON_COUNT];
  let liveRings = live[liveOffset + LIVE_RING_COUNT];
  let requiredVertices = closedVertexOffset(liveRings, useSimplification);
  var lower = 0u;
  var upper = upperBoundPolygonOffsets(0u, min(liveCount, POLYGON_CAPACITY) + 1u, RING_CAPACITY);
  // Find the last whole polygon whose terminal ring fits the remaining vertex constraint.
  while (lower + 1u < upper) {
    let middle = lower + (upper - lower) / 2u;
    let endRing = polygonOffsets[polygonOffsetsOffset + middle];
    if (closedVertexOffset(endRing, useSimplification) <= VERTEX_CAPACITY) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  let retainedRings = polygonOffsets[polygonOffsetsOffset + lower];
  let retainedVertices = closedVertexOffset(retainedRings, useSimplification);
  let inputIncomplete = live[liveOffset + INPUT_INCOMPLETE];
  let overflow = u32(lower != liveCount);
  let converged = choice[choiceOffset + CONVERGED];
  counts[countsOffset] = lower;
  counts[countsOffset + 1u] = liveCount;
  counts[countsOffset + 2u] = retainedRings;
  counts[countsOffset + 3u] = liveRings;
  counts[countsOffset + 4u] = retainedVertices;
  counts[countsOffset + 5u] = requiredVertices;
  counts[countsOffset + 6u] = overflow;
  counts[countsOffset + 7u] = u32(inputIncomplete == 0u && overflow == 0u);
  counts[countsOffset + 8u] = inputIncomplete;
  counts[countsOffset + 9u] = choice[choiceOffset + CANDIDATE_OVERFLOW];
  counts[countsOffset + 10u] =
    u32(useSimplification && retainedVertices < closedRings[closedRingsOffset + retainedRings]);
  counts[countsOffset + 11u] = converged;
  counts[countsOffset + 12u] = 1u - converged;`
  });

  kernel('publish-ring-offsets', {
    bindings: [
      read('counts', counts),
      read('choice', choice),
      read('closedRings', input.ringOffsets),
      read('simplifiedRings', simplifiedRings),
      write('destination', output.ringOffsets)
    ],
    invocationCount: Math.min(output.ringOffsets.length, input.ringOffsets.length),
    declarations: CHOICE_WORDS + OUTPUT_WORDS,
    body: `
  if (index <= counts[countsOffset + OUTPUT_RING_COUNT]) {
    destination[destinationOffset + index] = select(
      closedRings[closedRingsOffset + index], simplifiedRings[simplifiedRingsOffset + index] + index,
      choice[choiceOffset + USE_SIMPLIFICATION] != 0u);
  }`
  });
  const copiedVertexCapacity = Math.min(input.positions.length, output.positions.length);
  if (copiedVertexCapacity > 0) {
    kernel('publish-closed-positions', {
      bindings: [
        read('counts', counts),
        read('choice', choice),
        read('original', input.positions),
        read('simplified', simplifiedPositions),
        read('simplifiedRings', simplifiedRings),
        write('destination', output.positions)
      ],
      invocationCount: copiedVertexCapacity,
      declarations: CHOICE_WORDS + OUTPUT_WORDS,
      body: `
  if (index >= counts[countsOffset + OUTPUT_VERTEX_COUNT]) { return; }
  var point: vec2u;
  if (choice[choiceOffset + USE_SIMPLIFICATION] != 0u) {
    var ring = 0u;
    var upper = counts[countsOffset + OUTPUT_RING_COUNT];
    while (ring + 1u < upper) {
      let middle = ring + (upper - ring) / 2u;
      let closedBegin = simplifiedRings[simplifiedRingsOffset + middle] + middle;
      if (closedBegin <= index) { ring = middle; } else { upper = middle; }
    }
    let openBegin = simplifiedRings[simplifiedRingsOffset + ring];
    let openEnd = simplifiedRings[simplifiedRingsOffset + ring + 1u];
    let vertex = index - ring;
    let sourceWord = simplifiedOffset + 2u * select(vertex, openBegin, vertex == openEnd);
    point = vec2u(simplified[sourceWord], simplified[sourceWord + 1u]);
  } else {
    let sourceWord = originalOffset + 2u * index;
    point = vec2u(original[sourceWord], original[sourceWord + 1u]);
  }
  destination[destinationOffset + 2u * index] = point.x;
  destination[destinationOffset + 2u * index + 1u] = point.y;`
    });
  }

  // Separate writes allow caller-owned columns or status scalars to share an aligned allocation.
  for (const [name, source, destination, includesTerminal] of [
    ['polygon-offsets', input.polygonOffsets, output.polygonOffsets, true],
    ['polygon-class-value', input.polygonClassValue, output.polygonClassValue, false],
    ['source-feature-rows', input.sourceFeatureRows, output.sourceFeatureRows, false],
    ['source-polygon-area', input.polygonArea, output.sourcePolygonArea, false]
  ] as const) {
    const invocationCount = Math.min(
      source.length,
      destination.length,
      polygonCapacity + Number(includesTerminal)
    );
    if (invocationCount === 0) continue;
    kernel(`publish-${name}`, {
      bindings: [read('counts', counts), read('source', source), write('destination', destination)],
      invocationCount,
      declarations: OUTPUT_WORDS,
      body: `
  if (index < counts[countsOffset + OUTPUT_COUNT] + ${Number(includesTerminal)}u) {
    destination[destinationOffset + index] = source[sourceOffset + index];
  }`
    });
  }
  for (const [word, name] of MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS.entries()) {
    kernel(`publish-status-${name}`, {
      bindings: [read('counts', counts), write('destination', output.status[name])],
      invocationCount: 1,
      body: `destination[destinationOffset] = counts[countsOffset + ${word}u];`
    });
  }
  return nodes;
}
