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
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH} from '../line-simplification/index';
import {
  GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH,
  GPUCoverageSimplification
} from '../polygon-coverage-simplification/index';
import {
  COVERAGE_COMPONENT_LINKS_WGSL,
  COVERAGE_CONTAINMENT_AUDIT_WGSL,
  COVERAGE_ERROR_AUDIT_WGSL,
  COVERAGE_JUNCTION_AUDIT_WGSL,
  COVERAGE_KEEP_WGSL,
  COVERAGE_ORIENTATION_AUDIT_WGSL,
  COVERAGE_SEGMENT_AUDIT_WGSL,
  getCombinedCoverageAuditWGSL
} from './geometry-quantization-coverage-wgsl';
import {
  GEOMETRY_QUANTIZATION_EXTENT_WORDS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES
} from './geometry-quantization-parameters';
import type {GPUGeometryQuantizationProps} from './gpu-geometry-quantization';

const OPERATION = 'GPUGeometryQuantization';
// An owned arc is bounded by its source ring (32 rows including closure), so the existing
// 32-row local Douglas–Peucker finisher can resolve it in one round.
const LINE_MAXIMUM_ITERATIONS = 1;
const TOPOLOGY_MAXIMUM_ITERATIONS = 2;
export const GEOMETRY_COVERAGE_SETUP_NODE_COUNT = 6;
// Coverage uses bounded sorts, scans, BVH construction and three segment-pair passes at 96
// vertices. This allowance covers their expansions plus the codec's fixed certification passes.
export const GEOMETRY_COVERAGE_LEVEL_NODE_ALLOWANCE = 512;

const read = getWGSLKernelBinding;
const write = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'read_write');

export function getGeometryCoverageSetup<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUGeometryQuantizationProps>,
  codecState: GraphDataView<'uint32'>,
  nodes: GPUCommandNode<Parameters>[]
) {
  const {positions, partOffsets, featureOffsets} = props;
  const vertexCount = positions.length;
  const partCount = partOffsets.length - 1;
  const featureCount = featureOffsets.length - 1;
  const coveragePositions = createTransientView(
    graph,
    `${id}-coverage-positions`,
    'float32x2',
    vertexCount - partCount
  );
  const ringOffsets = createTransientView(graph, `${id}-ring-offsets`, 'uint32', partCount + 1);
  const polygonFeatures = createTransientView(
    graph,
    `${id}-polygon-features`,
    'uint32',
    featureCount + 1
  );
  const polygonRings = createTransientView(
    graph,
    `${id}-polygon-rings`,
    'uint32',
    featureCount + 1
  );
  const adjacency = createTransientView(graph, `${id}-coverage-adjacency`, 'uint32', featureCount);
  const components = createTransientView(
    graph,
    `${id}-coverage-components`,
    'uint32',
    featureCount
  );
  const sourceLinks = createTransientView(graph, `${id}-source-links`, 'uint32x4', vertexCount);
  // Across levels: bit 0 withheld geometry, bit 1 error over tolerance, bit 2 repair budget.
  const summary = createTransientView(graph, `${id}-coverage-summary`, 'uint32', 1);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-coverage-reset`,
      operation: OPERATION,
      view: summary,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-polygons`,
      operation: OPERATION,
      variant: 'coverage-polygons',
      invocationCount: featureCount + 1,
      bindings: [
        read('codecState', codecState),
        read('featureOffsets', featureOffsets),
        write('polygonFeatures', polygonFeatures),
        write('polygonRings', polygonRings)
      ],
      declarations: 'override FEATURE_COUNT: u32;\noverride PART_COUNT: u32;',
      constants: {FEATURE_COUNT: featureCount, PART_COUNT: partCount},
      body: /* wgsl */ `
  let dummy = select(index, PART_COUNT, index == FEATURE_COUNT);
  polygonFeatures[polygonFeaturesOffset + index] = index;
  polygonRings[polygonRingsOffset + index] = select(dummy,
    featureOffsets[featureOffsetsOffset + index], codecState[codecStateOffset + 1u] == 0u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-input`,
      operation: OPERATION,
      variant: 'coverage-input',
      invocationCount: vertexCount,
      bindings: [
        read('positions', positions),
        read('partOffsets', partOffsets),
        read('featureOffsets', featureOffsets),
        read('codecState', codecState),
        write('coveragePositions', coveragePositions),
        write('ringOffsets', ringOffsets),
        write('sourceLinks', sourceLinks)
      ],
      declarations: `
override VERTEX_COUNT: u32;
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${getBinarySearchWGSL('partOffsets')}
${getBinarySearchWGSL('featureOffsets')}`,
      constants: {VERTEX_COUNT: vertexCount, PART_COUNT: partCount, FEATURE_COUNT: featureCount},
      // The input already passed the codec's CSR check, ring closure and feature checks.
      // For unusable input supply disjoint dummy triangles to keep every nested operator's
      // input well-defined. The audit and publication never use their geometry.
      body: /* wgsl */ `
  let usable = codecState[codecStateOffset + 1u] == 0u;
  if (index <= PART_COUNT) {
    ringOffsets[ringOffsetsOffset + index] = select(3u * index,
      partOffsets[partOffsetsOffset + index] - index, usable);
  }
  let link = sourceLinksOffset + 4u * index;
  if (!usable) {
    sourceLinks[link + 2u] = 0xffffffffu;
    if (index < VERTEX_COUNT - PART_COUNT) {
      let corner = index % 3u;
      let word = coveragePositionsOffset + 2u * index;
      coveragePositions[word] = f32(2u * (index / 3u) + u32(corner == 1u));
      coveragePositions[word + 1u] = f32(u32(corner == 2u));
    }
    return;
  }
  let ring = upperBoundPartOffsets(0u, PART_COUNT + 1u, index) - 1u;
  let first = partOffsets[partOffsetsOffset + ring];
  let closing = partOffsets[partOffsetsOffset + ring + 1u] - 1u;
  sourceLinks[link] = ring;
  sourceLinks[link + 1u] = select(index - 1u, closing - 1u, index == first);
  sourceLinks[link + 2u] = select(index + 1u, first, index + 1u == closing);
  sourceLinks[link + 3u] = upperBoundFeatureOffsets(0u, FEATURE_COUNT + 1u, ring) - 1u;
  if (index == closing) {
    sourceLinks[link + 2u] = 0xffffffffu;
    return;
  }
  let word = coveragePositionsOffset + 2u * (index - ring);
  coveragePositions[word] = positions[positionsOffset + 2u * index];
  coveragePositions[word + 1u] = positions[positionsOffset + 2u * index + 1u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-adjacency`,
      operation: OPERATION,
      variant: 'coverage-adjacency',
      invocationCount: featureCount,
      bindings: [
        read('positions', positions),
        read('sourceLinks', sourceLinks),
        read('partOffsets', partOffsets),
        read('featureOffsets', featureOffsets),
        read('codecState', codecState),
        write('adjacency', adjacency)
      ],
      declarations: `override VERTEX_COUNT: u32;\n${COVERAGE_COMPONENT_LINKS_WGSL}`,
      constants: {VERTEX_COUNT: vertexCount},
      body: /* wgsl */ `
  var neighbours = 1u << index;
  if (codecState[codecStateOffset + 1u] == 0u) {
    let first = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + index]];
    let end = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + index + 1u]];
    for (var row = first; row < end; row++) {
      if (sourceNext(row) == NO_EDGE) { continue; }
      let point = sourcePoint(row);
      for (var other = 0u; other < VERTEX_COUNT; other++) {
        if (sourceNext(other) != NO_EDGE && all(point == sourcePoint(other))) {
          neighbours |= 1u << sourceComponent(other);
        }
      }
    }
  }
  adjacency[adjacencyOffset + index] = neighbours;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-components`,
      operation: OPERATION,
      variant: 'coverage-components',
      invocationCount: featureCount,
      bindings: [read('adjacency', adjacency), write('components', components)],
      // Four rows per ring and at most 96 rows give at most 24 features. A u32 stores
      // the frontier and visited sets; each step visits a distinct feature.
      declarations: 'override FEATURE_COUNT: u32;',
      constants: {FEATURE_COUNT: featureCount},
      body: /* wgsl */ `
  var visited = 0u;
  var frontier = 1u << index;
  for (var step = 0u; step < FEATURE_COUNT && frontier != 0u; step++) {
    let feature = firstTrailingBit(frontier);
    visited |= 1u << feature;
    frontier = (frontier | adjacency[adjacencyOffset + feature]) & ~visited;
  }
  components[componentsOffset + index] = firstTrailingBit(visited);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-relabel-vertices`,
      operation: OPERATION,
      variant: 'coverage-relabel-vertices',
      invocationCount: vertexCount,
      bindings: [read('components', components), write('sourceLinks', sourceLinks)],
      body: /* wgsl */ `
  let link = sourceLinksOffset + 4u * index;
  if (sourceLinks[link + 2u] != 0xffffffffu) {
    sourceLinks[link + 3u] = components[componentsOffset + sourceLinks[link + 3u]];
  }`
    })
  );
  return {
    coveragePositions,
    ringOffsets,
    polygonFeatures,
    polygonRings,
    sourceLinks,
    components,
    summary
  };
}

export function getGeometryCoverageLevelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUGeometryQuantizationProps>,
  setup: ReturnType<typeof getGeometryCoverageSetup>,
  levelIndex: number,
  codecState: GraphDataView<'uint32'>,
  featureState: GraphDataView<'uint32'>,
  quantized: GraphDataView<'uint32x2'>,
  snappedPositions: GraphDataView<'float32x2'>,
  nodes: GPUCommandNode<Parameters>[]
): GraphDataView<'uint32'> {
  const {positions, partOffsets, featureOffsets, parameters, spatialContext} = props;
  const {
    coveragePositions,
    ringOffsets,
    polygonFeatures,
    polygonRings,
    sourceLinks,
    components,
    summary
  } = setup;
  const vertexCount = positions.length;
  const partCount = partOffsets.length - 1;
  const featureCount = featureOffsets.length - 1;
  const toleranceWord = GEOMETRY_QUANTIZATION_EXTENT_WORDS + levelIndex;
  const view = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const tolerance = createTransientView(
    graph,
    `${id}-tolerance`,
    'float32',
    GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH
  );
  const coverageKeep = view('coverage-keep', coveragePositions.length);
  const topology = view(
    'coverage-topology',
    GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH
  );
  const converged = view('coverage-converged', 1);
  const overflow = view('coverage-overflow', 1);
  const selected = view('coverage-selected', vertexCount);
  const candidateNext = view('coverage-next', vertexCount);
  const routeFlags = view('coverage-route-flags', 2 * featureCount + 1);
  const componentChoices = view('coverage-component-choices', featureCount);
  const mixedNext = view('coverage-mixed-next', vertexCount);
  const tileFlags = view('coverage-tile-flags', 3);
  const levelState = view('coverage-feature-state', featureCount);
  const choice = view('coverage-choice', 1);
  const add = (
    variant: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernel,
        id: `${id}-${variant}`,
        operation: OPERATION,
        variant
      })
    );
  };

  add('coverage-tolerance', {
    invocationCount: GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH,
    bindings: [
      read('parameters', parameters),
      read('codecState', codecState),
      write('tolerance', tolerance)
    ],
    declarations: 'override TOLERANCE_WORD: u32;',
    constants: {TOLERANCE_WORD: toleranceWord},
    body: `tolerance[toleranceOffset + index] = select(0.0,
      parameters[parametersOffset + TOLERANCE_WORD], index == 0u && codecState[codecStateOffset + 1u] == 0u);`
  });
  nodes.push(
    ...new GPUCoverageSimplification({
      id: `${id}-coverage`,
      spatialContext,
      positions: coveragePositions,
      ringOffsets,
      // The codec's feature-to-ring CSR is this polygon-to-ring CSR on valid input.
      polygonOffsets: polygonRings,
      featureOffsets: polygonFeatures,
      parameters: tolerance,
      maximumIterations: LINE_MAXIMUM_ITERATIONS,
      topologyIterationCount: TOPOLOGY_MAXIMUM_ITERATIONS,
      // Each polygon edge can contribute at most one pair with each other edge.
      topologyPairCapacity: coveragePositions.length * coveragePositions.length,
      output: {
        positions: createTransientView(
          graph,
          `${id}-coverage-output`,
          'float32x2',
          coveragePositions.length
        ),
        ringOffsets: view('coverage-output-offsets', partCount + 1),
        outputMask: coverageKeep,
        topologyStatistics: topology,
        status: {converged, overflow}
      }
    }).getCommandNodes(graph)
  );
  add('coverage-augment-mask', {
    invocationCount: vertexCount,
    bindings: [
      read('positions', positions),
      read('sourceLinks', sourceLinks),
      read('coverageKeep', coverageKeep),
      read('tolerance', tolerance),
      write('selected', selected)
    ],
    declarations: COVERAGE_KEEP_WGSL,
    constants: {VERTEX_COUNT: vertexCount},
    body: /* wgsl */ `
  var keep = false;
  if (sourceNext(index) != NO_EDGE) {
    let part = sourceRing(index);
    keep = sourcePrevious(index) > index ||
      tolerance[toleranceOffset] == 0.0 ||
      coverageKeep[coverageKeepOffset + index - part] != 0u || isCoverageJunction(index);
  }
  selected[selectedOffset + index] = u32(keep);`
  });
  add('coverage-link-mask', {
    invocationCount: vertexCount,
    bindings: [
      read('sourceLinks', sourceLinks),
      read('selected', selected),
      write('candidateNext', candidateNext)
    ],
    declarations: `
const NO_EDGE: u32 = 0xffffffffu;
const ROW_LIMIT: u32 = ${GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES}u;`,
    body: /* wgsl */ `
  var following = NO_EDGE;
  if (selected[selectedOffset + index] != 0u) {
    following = sourceLinks[sourceLinksOffset + 4u * index + 2u];
    for (var step = 0u; step < ROW_LIMIT; step++) {
      if (selected[selectedOffset + following] != 0u) { break; }
      following = sourceLinks[sourceLinksOffset + 4u * following + 2u];
    }
  }
  candidateNext[candidateNextOffset + index] = following;`
  });
  add('coverage-reset-routes', {
    invocationCount: 2 * featureCount + 1,
    bindings: [read('codecState', codecState), write('routeFlags', routeFlags)],
    body: /* wgsl */ `
  routeFlags[routeFlagsOffset + index] = u32(codecState[codecStateOffset + 1u] != 0u);`
  });
  const geometry = [
    read('positions', positions),
    read('snappedPositions', snappedPositions),
    read('sourceLinks', sourceLinks),
    read('candidateNext', candidateNext)
  ];
  const localAudit = [...geometry, getWGSLKernelBinding('routeFlags', routeFlags, 'atomic')];
  const tileAudit = [
    ...geometry,
    read('mixedNext', mixedNext),
    getWGSLKernelBinding('routeFlags', tileFlags, 'atomic')
  ];
  const addSegmentAudit = (variant: string, junction: boolean, combined: boolean) => {
    const kernel = junction ? COVERAGE_JUNCTION_AUDIT_WGSL : COVERAGE_SEGMENT_AUDIT_WGSL;
    add(variant, {
      invocationCount: (combined ? 3 : 2) * vertexCount * vertexCount,
      bindings: combined ? tileAudit : localAudit,
      declarations: `
override VERTEX_COUNT: u32;
override FEATURE_COUNT: u32;
${combined ? getCombinedCoverageAuditWGSL(kernel) : kernel}`,
      constants: {VERTEX_COUNT: vertexCount, FEATURE_COUNT: featureCount},
      body: /* wgsl */ `
  let route = index / (VERTEX_COUNT * VERTEX_COUNT);
  let first = index / VERTEX_COUNT % VERTEX_COUNT;
  let second = index % VERTEX_COUNT;
  if (first > second || sourceNext(first) == NO_EDGE || sourceNext(second) == NO_EDGE) { return; }
  let component = sourceComponent(first);
  ${
    combined
      ? /* wgsl */ `
  _ = FEATURE_COUNT;
  if (component == sourceComponent(second)) { return; }
  let flag = routeFlagsOffset + route;`
      : /* wgsl */ `
  if (component != sourceComponent(second)) { return; }
  let flag = routeFlagsOffset + route * FEATURE_COUNT + component;`
  }
  if ((atomicLoad(&routeFlags[flag]) & TOPOLOGY_UNCERTIFIED) != 0u) { return; }
  let firstEnd = routeNext(first, route);
  let secondEnd = routeNext(second, route);
  if (firstEnd == NO_EDGE || secondEnd == NO_EDGE) { return; }
  if (!${
    junction
      ? 'junctionPairIsSafe(first, firstEnd, second, secondEnd, route)'
      : 'segmentPairIsSafe(first, firstEnd, second, secondEnd)'
  }) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`
    });
  };
  const addContainmentAudit = (combined: boolean) => {
    add(combined ? 'coverage-check-combined-containment' : 'coverage-check-containment', {
      invocationCount: (combined ? 3 : 2) * partCount * partCount,
      bindings: [...(combined ? tileAudit : localAudit), read('partOffsets', partOffsets)],
      declarations: `
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${
  combined
    ? getCombinedCoverageAuditWGSL(COVERAGE_CONTAINMENT_AUDIT_WGSL)
    : COVERAGE_CONTAINMENT_AUDIT_WGSL
}`,
      constants: {PART_COUNT: partCount, FEATURE_COUNT: featureCount},
      body: /* wgsl */ `
  let route = index / (PART_COUNT * PART_COUNT);
  ${
    combined
      ? /* wgsl */ `
  _ = FEATURE_COUNT;
  if ((atomicLoad(&routeFlags[routeFlagsOffset + route]) & TOPOLOGY_UNCERTIFIED) != 0u) {
    return;
  }`
      : /* wgsl */ `
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }`
  }
  let first = index / PART_COUNT % PART_COUNT;
  let second = index % PART_COUNT;
  if (first == second) { return; }
  let firstRow = partOffsets[partOffsetsOffset + first];
  let secondRow = partOffsets[partOffsetsOffset + second];
  let component = sourceComponent(firstRow);
  ${
    combined
      ? /* wgsl */ `
  if (component == sourceComponent(secondRow)) { return; }
  let flag = routeFlagsOffset + route;`
      : /* wgsl */ `
  if (component != sourceComponent(secondRow)) { return; }
  let flag = routeFlagsOffset + route * FEATURE_COUNT + component;
  if ((atomicLoad(&routeFlags[flag]) & TOPOLOGY_UNCERTIFIED) != 0u) { return; }`
  }
  var relations = vec2i(0);
  for (var check = 0u; check < 2u; check++) {
    relations[check] = ringRelation(firstRow, secondRow, route, check == 0u);
  }
  if (relations.x == 3 || relations.x != relations.y) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`
    });
  };

  addSegmentAudit('coverage-check-segments', false, false);
  addSegmentAudit('coverage-check-junctions', true, false);
  add('coverage-check-orientation', {
    invocationCount: 2 * partCount,
    bindings: [...localAudit, read('partOffsets', partOffsets)],
    declarations: `
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${COVERAGE_ORIENTATION_AUDIT_WGSL}`,
    constants: {PART_COUNT: partCount, FEATURE_COUNT: featureCount},
    body: /* wgsl */ `
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }
  let route = index / PART_COUNT;
  let firstRow = partOffsets[partOffsetsOffset + index % PART_COUNT];
  let flag = routeFlagsOffset + route * FEATURE_COUNT + sourceComponent(firstRow);
  if (atomicLoad(&routeFlags[flag]) != 0u) { return; }
  var directions = vec2i(0);
  for (var check = 0u; check < 2u; check++) {
    directions[check] = ringOrientation(firstRow, route, check == 0u);
  }
  if (abs(directions.x) != 1 || directions.x != directions.y) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`
  });
  addContainmentAudit(false);
  add('coverage-check-error', {
    invocationCount: 2 * featureCount,
    bindings: [
      ...localAudit,
      read('partOffsets', partOffsets),
      read('featureOffsets', featureOffsets),
      read('tolerance', tolerance)
    ],
    declarations: `override FEATURE_COUNT: u32;\n${COVERAGE_ERROR_AUDIT_WGSL}`,
    constants: {FEATURE_COUNT: featureCount},
    body: /* wgsl */ `
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }
  let route = index / FEATURE_COUNT;
  let feature = index % FEATURE_COUNT;
  let firstRow = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + feature]];
  let flag = routeFlagsOffset + route * FEATURE_COUNT + sourceComponent(firstRow);
  if (atomicLoad(&routeFlags[flag]) != 0u) { return; }
  var originalBoundary: BoundarySegments;
  var rebuiltBoundary: BoundarySegments;
  readCoverageBoundary(feature, route, true, &originalBoundary);
  readCoverageBoundary(feature, route, false, &rebuiltBoundary);
  let forward = measureDirectedError(&originalBoundary, &rebuiltBoundary);
  let reverse = measureDirectedError(&rebuiltBoundary, &originalBoundary);
  let limit = tolerance[toleranceOffset];
  if (!isFiniteValue(forward) || !isFiniteValue(reverse) || max(forward, reverse) > limit) {
    atomicOr(&routeFlags[flag], 2u);
  }`
  });

  nodes.push(
    createFillNode(graph, {
      id: `${id}-coverage-tile-reset`,
      operation: OPERATION,
      view: tileFlags,
      type: 'u32',
      value: '0u'
    })
  );
  add('coverage-choose-component-routes', {
    invocationCount: featureCount,
    bindings: [
      read('routeFlags', routeFlags),
      read('components', components),
      write('componentChoices', componentChoices),
      getWGSLKernelBinding('tileFlags', tileFlags, 'atomic')
    ],
    declarations: 'override FEATURE_COUNT: u32;',
    constants: {FEATURE_COUNT: featureCount},
    body: /* wgsl */ `
  let component = components[componentsOffset + index];
  let proposal = routeFlags[routeFlagsOffset + component];
  let fallback = routeFlags[routeFlagsOffset + FEATURE_COUNT + component];
  var route = 2u;
  var result = 1u;
  if (proposal == 0u || ((proposal & 1u) == 0u && fallback != 0u)) {
    route = 0u;
    result = proposal;
  } else if ((fallback & 1u) == 0u) {
    route = 1u;
    result = fallback;
  }
  componentChoices[componentChoicesOffset + index] = route;
  atomicOr(&tileFlags[tileFlagsOffset], proposal);
  atomicOr(&tileFlags[tileFlagsOffset + 1u], fallback);
  atomicOr(&tileFlags[tileFlagsOffset + 2u], result);`
  });
  add('coverage-mix-component-routes', {
    invocationCount: vertexCount,
    bindings: [
      read('positions', positions),
      read('sourceLinks', sourceLinks),
      read('candidateNext', candidateNext),
      read('componentChoices', componentChoices),
      write('mixedNext', mixedNext)
    ],
    declarations: COVERAGE_COMPONENT_LINKS_WGSL,
    body: /* wgsl */ `
  var following = sourceNext(index);
  if (following != NO_EDGE) {
    let route = componentChoices[componentChoicesOffset + sourceComponent(index)];
    if (route == 0u) { following = candidateNext[candidateNextOffset + index]; }
  }
  mixedNext[mixedNextOffset + index] = following;`
  });
  // Internal checks already covered all rings of each component. Check interactions among
  // components for the mixed route and both uniform routes before choosing a payload.
  addSegmentAudit('coverage-check-combined-segments', false, true);
  addContainmentAudit(true);

  add('coverage-choose-tile-route', {
    invocationCount: 1,
    bindings: [
      read('tileFlags', tileFlags),
      read('codecState', codecState),
      read('converged', converged),
      read('topology', topology),
      read('tolerance', tolerance),
      write('choice', choice),
      getWGSLKernelBinding('summary', summary, 'atomic')
    ],
    body: /* wgsl */ `
  let proposal = tileFlags[tileFlagsOffset];
  let fallback = tileFlags[tileFlagsOffset + 1u];
  let mixed = tileFlags[tileFlagsOffset + 2u];
  var route = 3u;
  var result = 1u;
  if (mixed == 0u) {
    route = 2u;
    result = mixed;
  } else if (proposal == 0u) {
    route = 0u;
    result = proposal;
  } else if (fallback == 0u) {
    route = 1u;
    result = fallback;
  } else if ((mixed & 1u) == 0u) {
    route = 2u;
    result = mixed;
  } else if ((proposal & 1u) == 0u) {
    route = 0u;
    result = proposal;
  } else if ((fallback & 1u) == 0u) {
    route = 1u;
    result = fallback;
  }
  if (codecState[codecStateOffset + 1u] == 0u && tolerance[toleranceOffset] > 0.0 &&
      (converged[convergedOffset] == 0u || topology[topologyOffset + 1u] != 0u)) {
    result |= 4u;
  }
  choice[choiceOffset] = route;
  atomicOr(&summary[summaryOffset], result);`
  });
  add('coverage-publish-route', {
    invocationCount: vertexCount,
    bindings: [
      read('choice', choice),
      read('selected', selected),
      read('mixedNext', mixedNext),
      read('featureState', featureState),
      write('quantized', quantized),
      write('levelState', levelState)
    ],
    declarations: 'override FEATURE_COUNT: u32;',
    constants: {FEATURE_COUNT: featureCount},
    body: /* wgsl */ `
  let route = choice[choiceOffset];
  let keep = route == 1u || (route == 0u && selected[selectedOffset + index] != 0u) ||
    (route == 2u && mixedNext[mixedNextOffset + index] != 0xffffffffu);
  quantized[quantizedOffset + 2u * index + 1u] = u32(keep) << 31u;
  if (index < FEATURE_COUNT) {
    let original = featureState[featureStateOffset + index];
    levelState[levelStateOffset + index] = select(original, min(1u, original), route == 3u);
  }`
  });
  return levelState;
}
