// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_POINT_IN_POLYGON_CLASSIFICATION} from '@luma.gl/graph/gpu-geospatial';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUProbabilisticGeometryOutput,
  GPUProbabilisticGeometryPolygon,
  GPUProbabilisticGeometryVertexUncertainty
} from './gpu-probabilistic-geometry';
import {
  MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR,
  MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR
} from './probabilistic-geometry-parameters';
import {
  POLYGON_BOUNDARY_CERTIFICATION_WGSL,
  POLYGON_DRAW_STATE_WGSL,
  POLYGON_DRAW_VALIDATION_WGSL
} from './probabilistic-geometry-vertex-uncertainty-kernels';

const OPERATION = 'GPUProbabilisticGeometry';
const WORKGROUP_SIZE = 64;
// CounterRandomStream reserves slots 0 and 1 here for the original isotropic point draws.
const VERTEX_NORMAL_X_SLOT = 2;
const VERTEX_NORMAL_Y_SLOT = 3;
const COVARIANCE_NORMAL_FIRST_SLOT = 4;
// Each outcome sum is at most 4096. Two 13-bit fields and one flag fit in a u32.
const COUNT_BITS = 13;
const COUNT_MASK = (1 << COUNT_BITS) - 1;
const RANDOM_DRAW_FLAG = 1 << (2 * COUNT_BITS);

export function addPolygonVertexDrawNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  positions: GraphDataView<'float32x2'>,
  sampledPositions: GraphDataView<'float32x2'>,
  vertexStates: GraphDataView<'uint32'>,
  vertexErrorBounds: GraphDataView<'float32x2'>,
  parameters: GraphDataView<'uint32'>,
  sampleCount: number,
  uncertainty: GPUProbabilisticGeometryVertexUncertainty
): void {
  const vertexCount = positions.length;
  const factorCount = uncertainty.kind === 'covariance-factor' ? uncertainty.factorCount : 0;
  const parametersBinding = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  } as const;
  const modeNormals = factorCount
    ? createTransientView(graph, `${id}-covariance-normals`, 'float32', sampleCount * factorCount)
    : undefined;
  if (modeNormals) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-sample-covariance-normals`,
        operation: OPERATION,
        variant: 'vertex-covariance-normals',
        invocationCount: modeNormals.length,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [
          parametersBinding,
          {name: 'modeNormals', view: modeNormals, type: 'f32', access: 'read_write'}
        ],
        declarations: COUNTER_RANDOM_STREAM_WGSL,
        body: /* wgsl */ `let drawIndex = index / ${factorCount}u;
  let factorIndex = index % ${factorCount}u;
  let seed = parameters[parametersOffset];
  let scenario = parameters[parametersOffset + 1u];
  modeNormals[modeNormalsOffset + index] = counterRandomNormal(
    CounterRandomKey(seed, scenario, 0u, drawIndex, ${COVARIANCE_NORMAL_FIRST_SLOT}u + factorIndex));`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-sample-polygon-vertices`,
      operation: OPERATION,
      variant: uncertainty.kind,
      invocationCount: sampledPositions.length,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {
          name: 'uncertaintyValues',
          view:
            uncertainty.kind === 'independent'
              ? uncertainty.standardDeviation
              : uncertainty.covarianceFactor,
          type: 'f32',
          access: 'read'
        },
        modeNormals
          ? {name: 'modeNormals', view: modeNormals, type: 'f32', access: 'read'}
          : parametersBinding,
        {name: 'sampledPositions', view: sampledPositions, type: 'f32', access: 'read_write'},
        {name: 'vertexStates', view: vertexStates, type: 'u32', access: 'read_write'},
        {name: 'vertexErrorBounds', view: vertexErrorBounds, type: 'f32', access: 'read_write'}
      ],
      declarations: `${POLYGON_DRAW_VALIDATION_WGSL}
${modeNormals ? '' : COUNTER_RANDOM_STREAM_WGSL}`,
      body: /* wgsl */ `let vertexRow = index % ${vertexCount}u;
  let drawIndex = index / ${vertexCount}u;
  let coordinateOffset = positionsOffset + 2u * vertexRow;
  let mean = vec2f(positions[coordinateOffset], positions[coordinateOffset + 1u]);
  var state = DRAW_INVALID;
  var position = vec2f(getNaN());
  var errorBound = vec2f(0.0);
  if (validProbabilityPoint(mean)) {
    var deviation = vec2f(0.0);
    var displacement = vec2f(0.0);
    var roundingMagnitude = abs(mean);
    var validUncertainty = true;
    ${
      modeNormals
        ? /* wgsl */ `var variance = vec2f(0.0);
    for (var factorIndex = 0u; factorIndex < ${factorCount}u; factorIndex++) {
      let loadingOffset = uncertaintyValuesOffset + 2u * (vertexRow * ${factorCount}u + factorIndex);
      let loading = vec2f(uncertaintyValues[loadingOffset], uncertaintyValues[loadingOffset + 1u]);
      let magnitude = bitcast<vec2f>(bitcast<vec2u>(loading) & vec2u(0x7fffffffu));
      if (!validProbabilityScale(magnitude.x) || !validProbabilityScale(magnitude.y)) {
        validUncertainty = false;
        break;
      }
      let normal = modeNormals[modeNormalsOffset + drawIndex * ${factorCount}u + factorIndex];
      let contribution = loading * normal;
      displacement += contribution;
      roundingMagnitude += abs(contribution);
      variance += loading * loading;
    }
    deviation = sqrt(variance);`
        : /* wgsl */ `let deviationOffset = uncertaintyValuesOffset + 2u * vertexRow;
    deviation = vec2f(uncertaintyValues[deviationOffset], uncertaintyValues[deviationOffset + 1u]);
    validUncertainty = validProbabilityScale(deviation.x) && validProbabilityScale(deviation.y);
    if (validUncertainty && any(deviation > vec2f(0.0))) {
      let seed = parameters[parametersOffset];
      let scenario = parameters[parametersOffset + 1u];
      let normalX = counterRandomNormal(
        CounterRandomKey(seed, scenario, vertexRow, drawIndex, ${VERTEX_NORMAL_X_SLOT}u));
      let normalY = counterRandomNormal(
        CounterRandomKey(seed, scenario, vertexRow, drawIndex, ${VERTEX_NORMAL_Y_SLOT}u));
      displacement = deviation * vec2f(normalX, normalY);
      roundingMagnitude += abs(displacement);
    }`
    }
    if (validUncertainty) {
      state = polygonDrawState(mean, deviation);
      if (state <= DRAW_RANDOM) {
        let moving = deviation > vec2f(0.0);
        position = select(mean, mean + displacement, moving);
        // The mean and at most 16 products are combined with at most 16 additions.
        // 2^-17 times the sum of magnitudes covers their f32 rounding and rounding
        // in the magnitude sum itself. The normal floor covers underflow.
        errorBound = select(vec2f(0.0),
          max(roundingMagnitude * 0.00000762939453125, vec2f(1.17549435e-38)), moving);
        if (!isFiniteBits(position.x) || !isFiniteBits(position.y)) { state = DRAW_INVALID; }
      }
    }
  }
  sampledPositions[sampledPositionsOffset + 2u * index] = position.x;
  sampledPositions[sampledPositionsOffset + 2u * index + 1u] = position.y;
  vertexErrorBounds[vertexErrorBoundsOffset + 2u * index] = errorBound.x;
  vertexErrorBounds[vertexErrorBoundsOffset + 2u * index + 1u] = errorBound.y;
  vertexStates[vertexStatesOffset + index] = state;`
    })
  );
}

type VertexUncertaintySummary = {
  polygon: GPUProbabilisticGeometryPolygon;
  points: GraphDataView<'float32x2'>;
  standardDeviation: GraphDataView<'float32'>;
  sampleCount: number;
  vertexStates: GraphDataView<'uint32'>;
  vertexErrorBounds: GraphDataView<'float32x2'> | undefined;
  sampledPositions: GraphDataView<'float32x2'>;
  classification: GraphDataView<'uint32'>;
  hierarchyValid: GraphDataView<'uint32'>;
  output: GPUProbabilisticGeometryOutput & {drawCounts: GraphDataView<'uint32x3'>};
};

export function addVertexUncertaintySummaryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  {
    polygon,
    points,
    standardDeviation,
    sampleCount,
    vertexStates,
    vertexErrorBounds,
    sampledPositions,
    classification,
    hierarchyValid,
    output
  }: VertexUncertaintySummary
): void {
  const pairCount = points.length;
  const vertexCount = polygon.positions.length;
  const drawCount = pairCount * sampleCount;
  const pairMetadata = createTransientView(graph, `${id}-pair-metadata`, 'uint32x3', pairCount);
  const outcomes = createTransientView(graph, `${id}-draw-outcomes`, 'uint32', drawCount);
  const diagnostics = createTransientView(graph, `${id}-draw-diagnostics`, 'uint32', drawCount);
  const outcomeTotals = createTransientView(graph, `${id}-outcome-totals`, 'uint32', pairCount);
  const diagnosticTotals = createTransientView(
    graph,
    `${id}-diagnostic-totals`,
    'uint32',
    pairCount
  );
  const segments = createTransientView(graph, `${id}-draw-segments`, 'uint32', pairCount + 1);
  const {inside, boundary, uncertain} = GPU_POINT_IN_POLYGON_CLASSIFICATION;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-vertex-draw-pair-metadata`,
      operation: OPERATION,
      variant: 'vertex-draw-pair-metadata',
      invocationCount: pairCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'geometryOffsets', view: polygon.geometryOffsets, type: 'u32', access: 'read'},
        {name: 'polygonOffsets', view: polygon.polygonOffsets, type: 'u32', access: 'read'},
        {name: 'ringOffsets', view: polygon.ringOffsets, type: 'u32', access: 'read'},
        {name: 'hierarchyValid', view: hierarchyValid, type: 'u32', access: 'read'},
        {name: 'points', view: points, type: 'f32', access: 'read'},
        {name: 'deviations', view: standardDeviation, type: 'f32', access: 'read'},
        {name: 'pairMetadata', view: pairMetadata, type: 'u32', access: 'read_write'}
      ],
      declarations: POLYGON_DRAW_VALIDATION_WGSL,
      body: /* wgsl */ `var firstRing = 0u;
  var lastRing = 0u;
  var state = DRAW_INVALID;
  if (hierarchyValid[hierarchyValidOffset] != 0u) {
    let polygonStart = geometryOffsets[geometryOffsetsOffset + index];
    let polygonEnd = geometryOffsets[geometryOffsetsOffset + index + 1u];
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    let firstVertex = ringOffsets[ringOffsetsOffset + ringStart];
    let lastVertex = ringOffsets[ringOffsetsOffset + ringEnd];
    if (polygonEnd - polygonStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_POLYGONS_PER_PAIR}u &&
        ringEnd - ringStart <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_RINGS_PER_PAIR}u &&
        lastVertex - firstVertex <= ${MAXIMUM_PROBABILISTIC_GEOMETRY_VERTICES_PER_PAIR}u) {
      var validStructure = true;
      for (var polygonRow = polygonStart; polygonRow < polygonEnd; polygonRow++) {
        if (polygonOffsets[polygonOffsetsOffset + polygonRow + 1u] ==
            polygonOffsets[polygonOffsetsOffset + polygonRow]) { validStructure = false; }
      }
      for (var ringRow = ringStart; ringRow < ringEnd; ringRow++) {
        if (ringOffsets[ringOffsetsOffset + ringRow + 1u] -
            ringOffsets[ringOffsetsOffset + ringRow] < 3u) { validStructure = false; }
      }
      let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
      let deviation = deviations[deviationsOffset + index];
      if (validStructure && validProbabilityPoint(point) && validProbabilityScale(deviation)) {
        firstRing = ringStart;
        lastRing = ringEnd;
        state = polygonDrawState(point, vec2f(deviation));
      }
    }
  }
  pairMetadata[pairMetadataOffset + 3u * index] = firstRing;
  pairMetadata[pairMetadataOffset + 3u * index + 1u] = lastRing;
  pairMetadata[pairMetadataOffset + 3u * index + 2u] = state;`
    })
  );
  if (vertexErrorBounds) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-certify-component-contacts`,
        operation: OPERATION,
        variant: 'vertex-draw-contact-certification',
        invocationCount: drawCount,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [
          {name: 'classification', view: classification, type: 'u32', access: 'read_write'},
          {name: 'pairMetadata', view: pairMetadata, type: 'u32', access: 'read'},
          {name: 'ringOffsets', view: polygon.ringOffsets, type: 'u32', access: 'read'},
          {name: 'points', view: points, type: 'f32', access: 'read'},
          {name: 'sampledPositions', view: sampledPositions, type: 'f32', access: 'read'},
          {name: 'vertexErrorBounds', view: vertexErrorBounds, type: 'f32', access: 'read'}
        ],
        declarations: /* wgsl */ `
${POLYGON_DRAW_STATE_WGSL}
${POLYGON_BOUNDARY_CERTIFICATION_WGSL}
fn loadDrawVertex(drawVertex: u32) -> vec4f {
  let positionWord = sampledPositionsOffset + 2u * drawVertex;
  let errorWord = vertexErrorBoundsOffset + 2u * drawVertex;
  return vec4f(sampledPositions[positionWord], sampledPositions[positionWord + 1u],
    vertexErrorBounds[errorWord], vertexErrorBounds[errorWord + 1u]);
}`,
        body: /* wgsl */ `let classifiedWord = classificationOffset + index;
  if (classification[classifiedWord] != ${boundary}u) { return; }
  let pair = index % ${pairCount}u;
  let drawVertexBase = (index / ${pairCount}u) * ${vertexCount}u;
  let metadataWord = pairMetadataOffset + 3u * pair;
  // The original point draw has two moving axes when sigma is positive.
  // Only a fixed query can provide an exact coordinate for this contact check.
  if (pairMetadata[metadataWord + 2u] == DRAW_FIXED) {
    let query = vec2f(points[pointsOffset + 2u * pair], points[pointsOffset + 2u * pair + 1u]);
    for (var ringRow = pairMetadata[metadataWord]; ringRow < pairMetadata[metadataWord + 1u]; ringRow++) {
      let vertexStart = drawVertexBase + ringOffsets[ringOffsetsOffset + ringRow];
      let vertexEnd = drawVertexBase + ringOffsets[ringOffsetsOffset + ringRow + 1u];
      var previous = loadDrawVertex(vertexEnd - 1u);
      for (var vertexRow = vertexStart; vertexRow < vertexEnd; vertexRow++) {
        let current = loadDrawVertex(vertexRow);
        if (drawEdgeCertifiesContact(query, previous.xy, current.xy, previous.zw, current.zw)) {
          return;
        }
        previous = current;
      }
    }
  }
  classification[classifiedWord] = ${uncertain}u;`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-encode-vertex-draw-outcomes`,
      operation: OPERATION,
      variant: 'vertex-draw-outcomes',
      invocationCount: drawCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'pairMetadata', view: pairMetadata, type: 'u32', access: 'read'},
        {name: 'ringOffsets', view: polygon.ringOffsets, type: 'u32', access: 'read'},
        {name: 'classification', view: classification, type: 'u32', access: 'read'},
        {name: 'vertexStates', view: vertexStates, type: 'u32', access: 'read'},
        {name: 'outcomes', view: outcomes, type: 'u32', access: 'read_write'},
        {name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read_write'},
        {name: 'segments', view: segments, type: 'u32', access: 'read_write'}
      ],
      declarations: POLYGON_DRAW_STATE_WGSL,
      body: /* wgsl */ `let pair = index / ${sampleCount}u;
  let drawIndex = index % ${sampleCount}u;
  let classifiedRow = drawIndex * ${pairCount}u + pair;
  let firstRing = pairMetadata[pairMetadataOffset + 3u * pair];
  let lastRing = pairMetadata[pairMetadataOffset + 3u * pair + 1u];
  let vertexStart = ringOffsets[ringOffsetsOffset + firstRing];
  let vertexEnd = ringOffsets[ringOffsetsOffset + lastRing];
  var state = pairMetadata[pairMetadataOffset + 3u * pair + 2u];
  for (var vertexRow = vertexStart; vertexRow < vertexEnd; vertexRow++) {
    let drawVertex = drawIndex * ${vertexCount}u + vertexRow;
    state = max(state, vertexStates[vertexStatesOffset + drawVertex]);
  }
  let classified = classification[classificationOffset + classifiedRow];
  let usable = state <= DRAW_RANDOM && classified != ${uncertain}u;
  let hit = usable && (classified == ${inside}u || classified == ${boundary}u);
  let boundaryHit = usable && classified == ${boundary}u;
  let invalidDraw = state == DRAW_INVALID;
  let unresolvedDraw = !usable && !invalidDraw;
  outcomes[outcomesOffset + index] = u32(hit) | (u32(boundaryHit) << ${COUNT_BITS}u);
  diagnostics[diagnosticsOffset + index] = u32(invalidDraw) | (u32(unresolvedDraw) << ${COUNT_BITS}u) |
    select(0u, ${RANDOM_DRAW_FLAG}u, drawIndex == 0u && state == DRAW_RANDOM);
  if (drawIndex == 0u) { segments[segmentsOffset + pair] = index; }
  if (index == 0u) { segments[segmentsOffset + ${pairCount}u] = ${drawCount}u; }`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-sum-vertex-draw-outcomes`,
      input: outcomes,
      segmentOffsets: segments,
      output: outcomeTotals,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUSegmentedReduction({
      id: `${id}-sum-vertex-draw-diagnostics`,
      input: diagnostics,
      segmentOffsets: segments,
      output: diagnosticTotals,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-vertex-draws`,
      operation: OPERATION,
      variant: 'vertex-draw-probability',
      invocationCount: pairCount,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        {name: 'outcomeTotals', view: outcomeTotals, type: 'u32', access: 'read'},
        {name: 'diagnosticTotals', view: diagnosticTotals, type: 'u32', access: 'read'},
        {name: 'probability', view: output.probability, type: 'f32', access: 'read_write'},
        {
          name: 'probabilityInterval',
          view: output.probabilityInterval,
          type: 'f32',
          access: 'read_write'
        },
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'drawCounts', view: output.drawCounts, type: 'u32', access: 'read_write'}
      ],
      declarations: GET_NAN_WGSL,
      body: /* wgsl */ `let outcome = outcomeTotals[outcomeTotalsOffset + index];
  let diagnosticTotal = diagnosticTotals[diagnosticTotalsOffset + index];
  let invalidCount = diagnosticTotal & ${COUNT_MASK}u;
  let unresolvedCount = (diagnosticTotal >> ${COUNT_BITS}u) & ${COUNT_MASK}u;
  let boundaryCount = outcome >> ${COUNT_BITS}u;
  let valid = invalidCount == 0u && unresolvedCount == 0u;
  let estimate = f32(outcome & ${COUNT_MASK}u) / f32(${sampleCount}u);
  // For Bernoulli trials, 2 exp(-2 n r²) = 0.05 gives this Hoeffding radius r.
  let halfWidth = select(0.0, sqrt(log(40.0) / (2.0 * f32(${sampleCount}u))),
    (diagnosticTotal & ${RANDOM_DRAW_FLAG}u) != 0u);
  probability[probabilityOffset + index] = select(getNaN(), estimate, valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index] =
    select(getNaN(), max(0.0, estimate - halfWidth), valid);
  probabilityInterval[probabilityIntervalOffset + 2u * index + 1u] =
    select(getNaN(), min(1.0, estimate + halfWidth), valid);
  validity[validityOffset + index] = u32(valid);
  drawCounts[drawCountsOffset + 3u * index] = invalidCount;
  drawCounts[drawCountsOffset + 3u * index + 1u] = unresolvedCount;
  drawCounts[drawCountsOffset + 3u * index + 2u] = boundaryCount;`
    })
  );
}
