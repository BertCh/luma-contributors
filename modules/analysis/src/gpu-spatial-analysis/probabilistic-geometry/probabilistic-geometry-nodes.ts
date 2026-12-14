// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_POINT_IN_POLYGON_CLASSIFICATION,
  GPUPairwisePointDistance,
  GPUPairwisePointInPolygon
} from '@luma.gl/graph/gpu-geospatial';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUProbabilisticGeometryOutput,
  GPUProbabilisticGeometryPolygon,
  GPUProbabilisticGeometryProps
} from './gpu-probabilistic-geometry';
import {
  addPolygonAreaVarianceNodes,
  getAreaVarianceStatusBindings
} from './probabilistic-geometry-area-variance-nodes';
import {
  DISTANCE_METRICS_WGSL,
  DISTANCE_PROBABILITY_WGSL,
  HALF_PLANE_PROBABILITY_WGSL,
  PROBABILISTIC_GEOMETRY_ROW_WGSL,
  SEGMENT_BUFFER_PROBABILITY_WGSL
} from './probabilistic-geometry-kernels';
import {
  DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT,
  MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR
} from './probabilistic-geometry-parameters';
import {
  addPolygonVertexDrawNodes,
  addVertexUncertaintySummaryNodes
} from './probabilistic-geometry-vertex-uncertainty-nodes';

const OPERATION = 'GPUProbabilisticGeometry';
const WORKGROUP_SIZE = 64;

const ROW_OUTPUT_WGSL = /* wgsl */ `
fn publishProbability(row: u32, interval: vec2f, valid: bool) {
  let estimate = interval.x + 0.5 * (interval.y - interval.x);
  probability[probabilityOffset + row] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * row] = select(getNaN(), interval.x, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * row + 1u] = select(getNaN(), interval.y, valid);
  validity[validityOffset + row] = select(0u, 1u, valid);
}
`;

export function createProbabilisticGeometryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUProbabilisticGeometryProps>
): GPUCommandNode<Parameters>[] {
  const {points, predicate, output} = props;
  const pairCount = points.length;
  const approximation = predicate.kind === 'segment-buffer' || predicate.kind === 'polygon';
  const statusBindings: WGSLKernelBinding[] = [
    {name: 'approximation', view: output.status.approximation, type: 'u32', access: 'read_write'},
    {
      name: 'unresolvedCount',
      view: output.status.unresolvedCount,
      type: 'u32',
      access: 'read_write'
    }
  ];
  if (pairCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-empty`,
        operation: OPERATION,
        variant: 'empty',
        invocationCount: 1,
        workgroupSize: WORKGROUP_SIZE,
        bindings: output.areaVariance
          ? [...statusBindings, ...getAreaVarianceStatusBindings(output.areaVariance)]
          : statusBindings,
        body: `approximation[approximationOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;${
    output.areaVariance
      ? `\n  areaApproximation[areaApproximationOffset] = 0u;\n  areaUnresolvedCount[areaUnresolvedCountOffset] = 0u;`
      : ''
  }`
      })
    ];
  }

  const nodes =
    predicate.kind === 'polygon'
      ? createPolygonNodes(graph, id, props, predicate)
      : createAnalyticNodes(graph, id, props, predicate);

  const validCount = createTransientView(graph, `${id}-valid-count`, 'uint32', 1);
  const validity = graph.createDataView(output.validity.buffer, {
    format: 'uint32',
    length: pairCount,
    byteOffset: output.validity.byteOffset
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-count-valid`,
      input: validity,
      output: validCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'batch-status',
      invocationCount: 1,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        ...statusBindings,
        {name: 'validCount', view: validCount, type: 'u32', access: 'read'}
      ],
      body: `approximation[approximationOffset] = ${Number(approximation)}u;
  unresolvedCount[unresolvedCountOffset] = ${pairCount}u - validCount[validCountOffset];`
    })
  );
  return nodes;
}

function getRowOutputBindings(output: GPUProbabilisticGeometryOutput): WGSLKernelBinding[] {
  return [
    {name: 'probability', view: output.probability, type: 'f32', access: 'read_write'},
    {
      name: 'probabilityInterval',
      view: output.probabilityInterval,
      type: 'f32',
      access: 'read_write'
    },
    {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
  ];
}

type GeometryPredicate = GPUProbabilisticGeometryProps['predicate'];
type PolygonPredicate = Extract<GeometryPredicate, {kind: 'polygon'}>;

function createAnalyticNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {points, standardDeviation, output}: Readonly<GPUProbabilisticGeometryProps>,
  predicate: Exclude<GeometryPredicate, PolygonPredicate>
): GPUCommandNode<Parameters>[] {
  const pairCount = points.length;
  const deviationBinding = {
    name: 'deviations',
    view: standardDeviation,
    type: 'f32',
    access: 'read'
  } as const;
  const pointBinding = {name: 'points', view: points, type: 'f32', access: 'read'} as const;
  const rowOutputs = getRowOutputBindings(output);
  if (predicate.kind === 'distance') {
    const separations = createTransientView(graph, `${id}-mean-separations`, 'float32', pairCount);
    const distanceMetrics = createTransientView(
      graph,
      `${id}-distance-metrics`,
      'float32x2',
      pairCount
    );
    const nodes = captureGraphCommandNodes(graph, () =>
      new GPUPairwisePointDistance({
        id: `${id}-mean-distance`,
        left: points,
        right: predicate.otherPoints,
        output: separations
      }).addToGraph(graph)
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-separations`,
        operation: OPERATION,
        variant: 'distance-coordinate-check',
        invocationCount: pairCount,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [
          pointBinding,
          {name: 'otherPoints', view: predicate.otherPoints, type: 'f32', access: 'read'},
          {name: 'separations', view: separations, type: 'f32', access: 'read'},
          {name: 'radii', view: predicate.radii, type: 'f32', access: 'read'},
          {name: 'distanceMetrics', view: distanceMetrics, type: 'f32', access: 'read_write'}
        ],
        declarations: DISTANCE_METRICS_WGSL,
        body: /* wgsl */ `let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
  let other = vec2f(otherPoints[otherPointsOffset + 2u * index], otherPoints[otherPointsOffset + 2u * index + 1u]);
  let radius = radii[radiiOffset + index];
  var separation = getNaN();
  var signedGap = getNaN();
  if (validProbabilityPoint(point) && validProbabilityPoint(other) && validProbabilityScale(radius)) {
    separation = separations[separationsOffset + index];
    if (separation < MINIMUM_POSITIVE_SCALE) {
      // The upstream f32 length squares its inputs. Recover separations near that underflow.
      separation = getPlanarPointSegmentDistance(point, other, other);
    }
    signedGap = probabilityRadiusGap(point, other, separation, radius);
  }
  distanceMetrics[distanceMetricsOffset + 2u * index] = separation;
  distanceMetrics[distanceMetricsOffset + 2u * index + 1u] = signedGap;`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-distance-probability`,
        operation: OPERATION,
        variant: 'rice-distance',
        invocationCount: pairCount,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [
          deviationBinding,
          {
            name: 'otherDeviations',
            view: predicate.otherStandardDeviation,
            type: 'f32',
            access: 'read'
          },
          {name: 'radii', view: predicate.radii, type: 'f32', access: 'read'},
          {name: 'distanceMetrics', view: distanceMetrics, type: 'f32', access: 'read'},
          ...rowOutputs
        ],
        declarations: `${DISTANCE_PROBABILITY_WGSL}\n${ROW_OUTPUT_WGSL}`,
        body: /* wgsl */ `let separation = distanceMetrics[distanceMetricsOffset + 2u * index];
  let signedGap = distanceMetrics[distanceMetricsOffset + 2u * index + 1u];
  let radius = radii[radiiOffset + index];
  let deviation = deviations[deviationsOffset + index];
  let otherDeviation = otherDeviations[otherDeviationsOffset + index];
  if (!isFiniteBits(separation) || !isFiniteBits(signedGap) ||
      !validProbabilityScale(deviation) || !validProbabilityScale(otherDeviation)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let estimate = riceCDF(separation, radius, signedGap, length(vec2f(deviation, otherDeviation)));
  publishProbability(index, vec2f(estimate), isFiniteBits(estimate));`
      })
    );
    return nodes;
  }

  const segment = predicate.kind === 'segment-buffer';
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-${predicate.kind}`,
      operation: OPERATION,
      variant: predicate.kind,
      invocationCount: pairCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        pointBinding,
        deviationBinding,
        {name: 'lineStarts', view: predicate.lineStarts, type: 'f32', access: 'read'},
        {name: 'lineEnds', view: predicate.lineEnds, type: 'f32', access: 'read'},
        ...(segment
          ? [{name: 'radii', view: predicate.radii, type: 'f32', access: 'read'} as const]
          : []),
        ...rowOutputs
      ],
      declarations: `${segment ? SEGMENT_BUFFER_PROBABILITY_WGSL : HALF_PLANE_PROBABILITY_WGSL}\n${ROW_OUTPUT_WGSL}`,
      body: /* wgsl */ `let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
  let lineStart = vec2f(lineStarts[lineStartsOffset + 2u * index], lineStarts[lineStartsOffset + 2u * index + 1u]);
  let lineEnd = vec2f(lineEnds[lineEndsOffset + 2u * index], lineEnds[lineEndsOffset + 2u * index + 1u]);
  let deviation = deviations[deviationsOffset + index];
  if (!validProbabilityPoint(point) || !validProbabilityPoint(lineStart) ||
      !validProbabilityPoint(lineEnd) || !validProbabilityScale(deviation)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  ${
    segment
      ? /* wgsl */ `let radius = radii[radiiOffset + index];
  if (!validProbabilityScale(radius)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let bounds = segmentBufferProbabilityBounds(point, lineStart, lineEnd, radius, deviation);
  publishProbability(index, bounds, isFiniteBits(bounds.x) && isFiniteBits(bounds.y));`
      : /* wgsl */ `if (probabilityPointsCoincide(lineStart, lineEnd)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  let direction = lineEnd - lineStart;
  let axis = loadProbabilityAxis(direction);
  let normalProjection = leftNormalProjection(point, lineStart, lineEnd, dot(direction, axis));
  if (!isFiniteBits(normalProjection)) {
    publishProbability(index, vec2f(0.0), false);
    return;
  }
  var estimate = select(0.0, 1.0, normalProjection >= 0.0);
  if (deviation > 0.0) { estimate = normalCDF(normalProjection / deviation); }
  publishProbability(index, vec2f(estimate), isFiniteBits(estimate));`
  }`
    })
  ];
}

function createPolygonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {points, standardDeviation, output}: Readonly<GPUProbabilisticGeometryProps>,
  predicate: PolygonPredicate
): GPUCommandNode<Parameters>[] {
  const pairCount = points.length;
  const sampleCount = predicate.sampleCount ?? DEFAULT_PROBABILISTIC_GEOMETRY_SAMPLE_COUNT;
  const drawCount = pairCount * sampleCount;
  // Each draw batch repeats the same pair order as the input hierarchy.
  const samples = createTransientView(graph, `${id}-sampled-points`, 'float32x2', drawCount);
  const deviations = {
    name: 'deviations',
    view: standardDeviation,
    type: 'f32',
    access: 'read'
  } as const;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-sample-points`,
      operation: OPERATION,
      variant: 'point-draws',
      invocationCount: drawCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'points', view: points, type: 'f32', access: 'read'},
        deviations,
        {name: 'parameters', view: predicate.parameters, type: 'u32', access: 'read'},
        {name: 'drawPoints', view: samples, type: 'f32', access: 'read_write'}
      ],
      declarations: `${PROBABILISTIC_GEOMETRY_ROW_WGSL}\n${COUNTER_RANDOM_STREAM_WGSL}`,
      body: /* wgsl */ `let pair = index % ${pairCount}u;
  let drawInPair = index / ${pairCount}u;
  let point = vec2f(points[pointsOffset + 2u * pair], points[pointsOffset + 2u * pair + 1u]);
  let deviation = deviations[deviationsOffset + pair];
  var drawPoint = vec2f(getNaN());
  if (validProbabilityPoint(point) && validProbabilityScale(deviation)) {
    if (deviation == 0.0) {
      drawPoint = point;
    } else if (max(abs(point.x), abs(point.y)) * 1.1920928955078125e-7 <= deviation / 64.0) {
      // If mean-coordinate spacing is too coarse, do not collapse draws onto a boundary.
      let seed = parameters[parametersOffset];
      let scenario = parameters[parametersOffset + 1u];
      let normalX = counterRandomNormal(CounterRandomKey(seed, scenario, pair, drawInPair, 0u));
      let normalY = counterRandomNormal(CounterRandomKey(seed, scenario, pair, drawInPair, 1u));
      drawPoint = point + deviation * vec2f(normalX, normalY);
    }
  }
  drawPoints[drawPointsOffset + 2u * index] = drawPoint.x;
  drawPoints[drawPointsOffset + 2u * index + 1u] = drawPoint.y;`
    })
  ];
  if (predicate.vertexUncertainty && output.drawCounts) {
    const {polygon, parameters, vertexUncertainty} = predicate;
    const vertexStates = createTransientView(
      graph,
      `${id}-vertex-draw-states`,
      'uint32',
      polygon.positions.length * sampleCount
    );
    const vertexErrorBounds =
      vertexStates.length > 0
        ? createTransientView(
            graph,
            `${id}-vertex-draw-error-bounds`,
            'float32x2',
            vertexStates.length
          )
        : undefined;
    const {classification, hierarchyValid, sampledPositions} = addPolygonClassification(
      graph,
      nodes,
      `${id}-polygon`,
      polygon,
      samples,
      pairCount,
      sampleCount,
      vertexErrorBounds
        ? vertices =>
            addPolygonVertexDrawNodes(
              graph,
              nodes,
              id,
              polygon.positions,
              vertices,
              vertexStates,
              vertexErrorBounds,
              parameters,
              sampleCount,
              vertexUncertainty
            )
        : undefined
    );
    addVertexUncertaintySummaryNodes(graph, nodes, id, {
      polygon,
      points,
      standardDeviation,
      sampleCount,
      vertexStates,
      vertexErrorBounds,
      sampledPositions,
      classification,
      hierarchyValid,
      output: {...output, drawCounts: output.drawCounts}
    });
    if (output.areaVariance) {
      addPolygonAreaVarianceNodes(
        graph,
        nodes,
        id,
        pairCount,
        polygon,
        vertexUncertainty,
        hierarchyValid,
        output.areaVariance
      );
    }
    return nodes;
  }
  const classify = (name: string, geometry: GPUProbabilisticGeometryPolygon) =>
    addPolygonClassification(
      graph,
      nodes,
      `${id}-${name}`,
      geometry,
      samples,
      pairCount,
      sampleCount
    );
  const first = classify('polygon', predicate.polygon);
  const second = predicate.intersection
    ? classify('intersection', predicate.intersection)
    : undefined;
  const votes = createTransientView(graph, `${id}-votes`, 'uint32', drawCount);
  const totals = createTransientView(graph, `${id}-vote-totals`, 'uint32', pairCount);
  const segments = createTransientView(graph, `${id}-segments`, 'uint32', pairCount + 1);
  const {inside, boundary, uncertain} = GPU_POINT_IN_POLYGON_CLASSIFICATION;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-encode-votes`,
      operation: OPERATION,
      variant: second ? 'intersection-votes' : 'containment-votes',
      invocationCount: drawCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'firstClassification', view: first.classification, type: 'u32', access: 'read'},
        {name: 'firstHierarchy', view: first.hierarchyValid, type: 'u32', access: 'read'},
        ...(second
          ? ([
              {
                name: 'secondClassification',
                view: second.classification,
                type: 'u32',
                access: 'read'
              },
              {name: 'secondHierarchy', view: second.hierarchyValid, type: 'u32', access: 'read'}
            ] as const)
          : []),
        {name: 'votes', view: votes, type: 'u32', access: 'read_write'},
        {name: 'segments', view: segments, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `let row = (index % ${sampleCount}u) * ${pairCount}u + index / ${sampleCount}u;
  let first = firstClassification[firstClassificationOffset + row];
  ${second ? 'let second = secondClassification[secondClassificationOffset + row];' : `let second = ${inside}u;`}
  let hit = (first == ${inside}u || first == ${boundary}u) &&
    (second == ${inside}u || second == ${boundary}u);
  let unresolved = first == ${uncertain}u || second == ${uncertain}u ||
    firstHierarchy[firstHierarchyOffset] == 0u${second ? ' || secondHierarchy[secondHierarchyOffset] == 0u' : ''};
  votes[votesOffset + index] = select(select(0u, 1u, hit), ${sampleCount + 1}u, unresolved);
  if (index % ${sampleCount}u == 0u) {
    segments[segmentsOffset + index / ${sampleCount}u] = index;
  }
  if (index == 0u) { segments[segmentsOffset + ${pairCount}u] = ${drawCount}u; }`
    })
  );
  nodes.push(
    ...new GPUSegmentedReduction({
      id: `${id}-sum-votes`,
      input: votes,
      segmentOffsets: segments,
      output: totals,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-polygon-probability`,
      operation: OPERATION,
      variant: 'sampled-probability',
      invocationCount: pairCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        deviations,
        ...getRowOutputBindings(output)
      ],
      declarations: PROBABILISTIC_GEOMETRY_ROW_WGSL,
      body: /* wgsl */ `let total = totals[totalsOffset + index];
  let valid = total <= ${sampleCount}u;
  let estimate = f32(total) / f32(${sampleCount}u);
  let halfWidth = select(0.0, sqrt(log(40.0) / (2.0 * f32(${sampleCount}u))),
    deviations[deviationsOffset + index] > 0.0);
  probability[probabilityOffset + index] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index] =
    select(getNaN(), max(0.0, estimate - halfWidth), valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index + 1u] =
    select(getNaN(), min(1.0, estimate + halfWidth), valid);
  validity[validityOffset + index] = select(0u, 1u, valid);`
    })
  );
  return nodes;
}

function addPolygonClassification<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  geometry: GPUProbabilisticGeometryPolygon,
  points: GraphDataView<'float32x2'>,
  pairCount: number,
  sampleCount: number,
  sampleVertices?: (vertices: GraphDataView<'float32x2'>) => void
): {
  classification: GraphDataView<'uint32'>;
  hierarchyValid: GraphDataView<'uint32'>;
  sampledPositions: GraphDataView<'float32x2'>;
} {
  const polygonCount = geometry.polygonOffsets.length - 1;
  const ringCount = geometry.ringOffsets.length - 1;
  const vertexCount = geometry.positions.length;
  const resident = geometry.storage === 'resident-capacity';
  const paddingRows = Number(resident);
  const pointStride = pairCount + paddingRows;
  const classificationCount = pointStride * sampleCount;
  const inputComplete = geometry.status?.complete;
  const hierarchy = [
    {
      name: 'geometryOffsets',
      view: geometry.geometryOffsets,
      count: pairCount,
      childCount: polygonCount,
      liveCount: `${pairCount}u`,
      liveChildCount: 'liveCounts.x',
      copyName: 'geometryCopy'
    },
    {
      name: 'polygonOffsets',
      view: geometry.polygonOffsets,
      count: polygonCount,
      childCount: ringCount,
      liveCount: 'liveCounts.x',
      liveChildCount: 'liveCounts.y',
      copyName: 'polygonCopy'
    },
    {
      name: 'ringOffsets',
      view: geometry.ringOffsets,
      count: ringCount,
      childCount: vertexCount,
      liveCount: 'liveCounts.y',
      liveChildCount: 'liveCounts.z',
      copyName: 'ringCopy'
    }
  ] as const;
  const residentCountsWGSL = /* wgsl */ `
fn getResidentCounts() -> vec4u {
  let polygonCount = geometryOffsets[geometryOffsetsOffset + ${pairCount}u];
  if (polygonCount > ${polygonCount}u) { return vec4u(0u); }
  let ringCount = polygonOffsets[polygonOffsetsOffset + polygonCount];
  if (ringCount > ${ringCount}u) { return vec4u(0u); }
  let vertexCount = ringOffsets[ringOffsetsOffset + ringCount];
  if (vertexCount > ${vertexCount}u) { return vec4u(0u); }
  return vec4u(polygonCount, ringCount, vertexCount, 1u);
}`;
  const checks = hierarchy.map(({name, count, childCount, liveCount, liveChildCount}) => {
    const parentEnd = resident ? liveCount : `${count}u`;
    const childEnd = resident ? liveChildCount : `${childCount}u`;
    return /* wgsl */ `if (index <= ${parentEnd}) {
    let offset = ${name}[${name}Offset + index];
    if (index == 0u && offset != 0u) { valid = false; }
    ${
      resident
        ? `if (offset > ${childEnd}) { valid = false; }`
        : `if (index == ${parentEnd} && offset != ${childEnd}) { valid = false; }`
    }
    if (index < ${parentEnd} && offset > ${name}[${name}Offset + index + 1u]) { valid = false; }
  }`;
  });
  const offsetBindings = hierarchy.map(
    ({name, view}) => ({name, view, type: 'u32', access: 'read'}) as const
  );
  const checkCount = 1 + Math.max(pairCount, polygonCount, ringCount);
  const offsetChecks = createTransientView(graph, `${id}-offset-checks`, 'uint32', checkCount);
  const hierarchyValid = createTransientView(graph, `${id}-hierarchy-valid`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-check-offsets`,
      operation: OPERATION,
      variant: resident ? 'resident-polygon-hierarchy-check' : 'polygon-hierarchy-check',
      invocationCount: checkCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        ...offsetBindings,
        ...(inputComplete
          ? [{name: 'inputComplete', view: inputComplete, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'offsetChecks', view: offsetChecks, type: 'u32', access: 'read_write'}
      ],
      declarations: resident ? residentCountsWGSL : undefined,
      body: /* wgsl */ `${resident ? 'let liveCounts = getResidentCounts();' : ''}
  var valid = ${resident ? 'liveCounts.w != 0u' : 'true'};
  ${inputComplete ? 'valid = valid && inputComplete[inputCompleteOffset] == 1u;' : ''}
  ${checks.join('\n  ')}
  offsetChecks[offsetChecksOffset + index] = select(0u, 1u, valid);`
    })
  );
  nodes.push(
    ...new GPUReduction({
      id: `${id}-reduce-offset-checks`,
      input: offsetChecks,
      output: hierarchyValid,
      operation: 'min'
    }).getCommandNodes(graph)
  );

  const hierarchyBinding = {
    name: 'hierarchyValid',
    view: hierarchyValid,
    type: 'u32',
    access: 'read'
  } as const;
  const maskedPoints = createTransientView(
    graph,
    `${id}-masked-points`,
    'float32x2',
    classificationCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-bounded-ranges`,
      operation: OPERATION,
      variant: 'bounded-polygon-ranges',
      invocationCount: classificationCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        ...offsetBindings,
        hierarchyBinding,
        {name: 'drawPoints', view: points, type: 'f32', access: 'read'},
        {name: 'maskedPoints', view: maskedPoints, type: 'f32', access: 'read_write'}
      ],
      declarations: PROBABILISTIC_GEOMETRY_ROW_WGSL,
      body: /* wgsl */ `var point = vec2f(getNaN());
  let pair = index % ${pointStride}u;
  if (hierarchyValid[hierarchyValidOffset] != 0u${resident ? ` && pair < ${pairCount}u` : ''}) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + pair];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + pair + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let vertexStart = ringOffsets[ringOffsetsOffset + ringStart];
    let vertexEnd = ringOffsets[ringOffsetsOffset + ringEnd];
    if (polygonEnd - polygonStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR}u &&
        ringEnd - ringStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR}u &&
        vertexEnd - vertexStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR}u) {
      ${resident ? `let drawRow = (index / ${pointStride}u) * ${pairCount}u + pair;` : ''}
      point = vec2f(drawPoints[drawPointsOffset + 2u * ${resident ? 'drawRow' : 'index'}],
        drawPoints[drawPointsOffset + 2u * ${resident ? 'drawRow' : 'index'} + 1u]);
    }
  }
  maskedPoints[maskedPointsOffset + 2u * index] = point.x;
  maskedPoints[maskedPointsOffset + 2u * index + 1u] = point.y;`
    })
  );

  // The upstream classifier requires exact allocation terminals. Each resident draw
  // reserves one skipped point, polygon and ring to absorb padding without extending
  // a live geometry, polygon or ring into the next draw. Vertex strides stay fixed.
  const copiedHierarchy = hierarchy.map((level, index) => ({
    ...level,
    parentStride: level.count + paddingRows,
    childStride: level.childCount + (index < hierarchy.length - 1 ? paddingRows : 0)
  }));
  const [geometryCopy, polygonCopy, ringCopy] = copiedHierarchy.map(({name, parentStride}) =>
    createTransientView(graph, `${id}-draw-${name}`, 'uint32', parentStride * sampleCount + 1)
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-replicate-offsets`,
      operation: OPERATION,
      variant: 'monotone-sample-hierarchy',
      invocationCount: (checkCount - 1 + paddingRows) * sampleCount + 1,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        ...offsetBindings,
        hierarchyBinding,
        {name: 'geometryCopy', view: geometryCopy, type: 'u32', access: 'read_write'},
        {name: 'polygonCopy', view: polygonCopy, type: 'u32', access: 'read_write'},
        {name: 'ringCopy', view: ringCopy, type: 'u32', access: 'read_write'}
      ],
      declarations: resident ? residentCountsWGSL : undefined,
      body: /* wgsl */ `let valid = hierarchyValid[hierarchyValidOffset] != 0u;
  ${resident ? 'let liveCounts = getResidentCounts();' : ''}
  ${copiedHierarchy
    .map(({name, copyName, parentStride, childStride, liveCount}) => {
      return `if (index == ${parentStride * sampleCount}u) {
    ${copyName}[${copyName}Offset + index] = ${childStride * sampleCount}u;
  } else if (index < ${parentStride * sampleCount}u) {
    var offset = 0u;
    if (valid) {
      let copy = index / ${Math.max(1, parentStride)}u;
      let sourceRow = index % ${Math.max(1, parentStride)}u;
      ${
        resident
          ? `var localOffset = ${childStride}u;
      if (sourceRow <= ${liveCount}) {
        localOffset = ${name}[${name}Offset + sourceRow];
      }
      offset = copy * ${childStride}u + localOffset;`
          : `offset = copy * ${childStride}u + ${name}[${name}Offset + sourceRow];`
      }
    }
    ${copyName}[${copyName}Offset + index] = offset;
  }`;
    })
    .join('\n  ')}`
    })
  );

  const vertices = createTransientView(
    graph,
    `${id}-draw-vertices`,
    'float32x2',
    vertexCount * sampleCount
  );
  if (vertexCount > 0 && sampleVertices) {
    sampleVertices(vertices);
  } else if (vertexCount > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-replicate-vertices`,
        operation: OPERATION,
        variant: 'polygon-vertex-copies',
        invocationCount: vertices.length,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [
          {name: 'positions', view: geometry.positions, type: 'f32', access: 'read'},
          {name: 'copies', view: vertices, type: 'f32', access: 'read_write'}
        ],
        body: /* wgsl */ `let sourceRow = 2u * (index % ${vertexCount}u);
  copies[copiesOffset + 2u * index] = positions[positionsOffset + sourceRow];
  copies[copiesOffset + 2u * index + 1u] = positions[positionsOffset + sourceRow + 1u];`
      })
    );
  }
  const classifierOutput = createTransientView(
    graph,
    `${id}-classifications`,
    'uint32',
    classificationCount
  );
  nodes.push(
    ...captureGraphCommandNodes(graph, () =>
      new GPUPairwisePointInPolygon({
        id: `${id}-classify`,
        points: maskedPoints,
        polygonPositions: vertices,
        geometryOffsets: geometryCopy,
        polygonOffsets: polygonCopy,
        ringOffsets: ringCopy,
        output: classifierOutput
      }).addToGraph(graph)
    )
  );
  if (!resident) {
    return {classification: classifierOutput, hierarchyValid, sampledPositions: vertices};
  }

  const classification = createTransientView(
    graph,
    `${id}-internal-live-classifications`,
    'uint32',
    points.length
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-restore-classification-order`,
      operation: OPERATION,
      variant: 'resident-polygon-classification-order',
      invocationCount: points.length,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'classifierOutput', view: classifierOutput, type: 'u32', access: 'read'},
        {name: 'classification', view: classification, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `let sourceRow = (index / ${pairCount}u) * ${pointStride}u + index % ${pairCount}u;
  classification[classificationOffset + index] = classifierOutput[classifierOutputOffset + sourceRow];`
    })
  );
  return {classification, hierarchyValid, sampledPositions: vertices};
}
