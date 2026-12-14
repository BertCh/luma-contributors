// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {
  createFlowAreaTotalNodes,
  FLOW_AREA_ERROR_WGSL,
  FLOW_AREA_TOTAL_WORD_COUNT
} from '../flow-cartogram/flow-cartogram-area-error';
import {getCartogramGeometryBindings} from './cartogram-quality-geometry-nodes';
import {CARTOGRAM_EXACT_AREA_WGSL} from './cartogram-quality-area-wgsl';
import {
  CARTOGRAM_MOMENT_WORDS,
  CARTOGRAM_QUALITY_NUMERICS_WGSL,
  CARTOGRAM_SHAPE_WGSL,
  getCartogramGeometryWGSL
} from './cartogram-quality-kernels';
import {
  MAXIMUM_CARTOGRAM_QUALITY_COORDINATE,
  MINIMUM_CARTOGRAM_QUALITY_AREA,
  MINIMUM_CARTOGRAM_QUALITY_POSITION_SCALE
} from './cartogram-quality-parameters';
import type {
  GPUCartogramQualityGeometry,
  GPUCartogramQualityReportProps
} from './gpu-cartogram-quality-report';

const MINIMUM_TARGET_WEIGHT = 1e-12;
const MAXIMUM_TARGET_WEIGHT = 1e12;
const AREA_FLOOR = getWGSLFloatLiteral(MINIMUM_CARTOGRAM_QUALITY_AREA);
const COORDINATE_LIMIT = getWGSLFloatLiteral(MAXIMUM_CARTOGRAM_QUALITY_COORDINATE);

export type CartogramRegionDiagnostics = {
  invalidRegions: GraphDataView<'uint32'>;
  selfCrossings: GraphDataView<'uint32'>;
};

export function addCartogramGeometryMoments<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  side: 'before' | 'after',
  geometry: GPUCartogramQualityGeometry,
  diagnostics: CartogramRegionDiagnostics,
  scope: 'region' | 'polygon' = 'region'
) {
  const prefix = `${id}-${side}${scope === 'polygon' ? '-paper' : ''}`;
  const count = (scope === 'region' ? geometry.featureOffsets : geometry.polygonOffsets).length - 1;
  const moments = createTransientView(
    graph,
    `${prefix}-moments`,
    'float32',
    count * CARTOGRAM_MOMENT_WORDS
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-polygon-moments`,
      operation: id,
      bindings: [
        ...getCartogramGeometryBindings(geometry),
        getWGSLKernelBinding('invalidRegions', diagnostics.invalidRegions),
        getWGSLKernelBinding('selfCrossings', diagnostics.selfCrossings),
        getWGSLKernelBinding('moments', moments, 'read_write')
      ],
      invocationCount: count,
      declarations: `${getCartogramGeometryWGSL(geometry)}
${CARTOGRAM_QUALITY_NUMERICS_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${CARTOGRAM_EXACT_AREA_WGSL}
${
  scope === 'polygon'
    ? /* wgsl */ `
fn polygonRegion(polygon: u32) -> u32 {
  // Locate the first feature whose terminal offset is greater than the polygon row.
  // Even on malformed input, only offsets and diagnostics within the view are read.
  var first = 0u;
  var last = REGION_COUNT - 1u;
  while (first < last) {
    let middle = (first + last) / 2u;
    if (polygon < featureOffset(middle + 1u)) { last = middle; }
    else { first = middle + 1u; }
  }
  return first;
}`
    : ''
}
fn canonicalRingStart(first: u32, end: u32) -> u32 {
  var canonical = first;
  var minimum = vertexAt(first);
  for (var row = first + 1u; row < end; row++) {
    let point = vertexAt(row);
    if (point.x < minimum.x || (point.x == minimum.x && point.y < minimum.y)) {
      minimum = point;
      canonical = row;
    }
  }
  return canonical;
}

fn fanDeterminant(origin: vec2f, previous: vec2f, current: vec2f) -> f32 {
  if (all(origin == previous) || all(origin == current) || all(previous == current)) { return 0.0; }
  let first = previous - origin;
  let second = current - origin;
  let positive = first.x * second.y;
  let negative = first.y * second.x;
  let determinant = positive - negative;
  if (abs(determinant) > 3.0e-7 * (abs(positive) + abs(negative))) { return determinant; }
  // Evaluate the fallback on the original vertices, retaining low coordinate bits lost in translation.
  return orientExactDeterminant(origin, previous, current);
}`,
      body: /* wgsl */ `
let base = momentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u;
var area = getNaN();
var origin = vec2f(0.0);
var center = vec2f(getNaN());
var low = vec2f(0.0);
var high = vec2f(0.0);
let region = ${scope === 'region' ? 'index' : 'polygonRegion(index)'};
if (invalidRegions[invalidRegionsOffset + region] == 0u && selfCrossings[selfCrossingsOffset + region] == 0u) {
  let firstPolygon = ${scope === 'region' ? 'featureOffset(index)' : 'index'};
  let endPolygon = ${scope === 'region' ? 'featureOffset(index + 1u)' : 'index + 1u'};
  let firstShell = polygonOffset(firstPolygon);
  origin = vertexAt(canonicalRingStart(ringOffset(firstShell), ringOffset(firstShell + 1u)));
  var netArea: AreaSum;
  var certified = true;
  var moment = vec2f(0.0);
  // Construction and the layout pass cap the total vertices of these nested walks.
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffset(polygon);
    let endRing = polygonOffset(polygon + 1u);
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffset(ring);
      let endVertex = ringOffset(ring + 1u);
      let anchor = canonicalRingStart(firstVertex, endVertex);
      let ringOrigin = vertexAt(anchor);
      var previous = ringOrigin;
      var ringArea: AreaSum;
      var fanArea = 0.0;
      var ringMoment = vec2f(0.0);
      for (var local = 0u; local < endVertex - firstVertex; local++) {
        var row = anchor + local;
        if (row >= endVertex) { row -= endVertex - firstVertex; }
        let vertex = vertexAt(row);
        addAreaProduct(&ringArea, previous.x, vertex.y, false);
        addAreaProduct(&ringArea, previous.y, vertex.x, true);
        let crossValue = fanDeterminant(ringOrigin, previous, vertex);
        if (isFiniteValue(crossValue)) {
          fanArea += crossValue;
          ringMoment += ((previous - ringOrigin) + (vertex - ringOrigin)) * crossValue;
        } else {
          certified = false;
        }
        low = min(low, vertex - origin);
        high = max(high, vertex - origin);
        previous = vertex;
      }
      addAreaProduct(&ringArea, previous.x, ringOrigin.y, false);
      addAreaProduct(&ringArea, previous.y, ringOrigin.x, true);
      let subtract = negativeArea(ringArea) == (ring == firstRing);
      addRingArea(&netArea, ringArea, subtract);
      let sign = select(1.0, -1.0, subtract);
      moment += sign * (ringMoment + 3.0 * fanArea * (ringOrigin - origin));
    }
  }
  if (!negativeArea(netArea)) { area = roundArea(netArea); }
  if (certified && isFiniteValue(area) && area >= ${AREA_FLOOR}) {
    let candidate = moment / (6.0 * area);
    let centroid = origin + candidate;
    if (isFiniteValue(centroid.x) && isFiniteValue(centroid.y) &&
        all(abs(centroid) <= vec2f(${COORDINATE_LIMIT}))) {
      center = candidate;
      low -= center;
      high -= center;
    }
  }
}
moments[base] = area;
moments[base + 1u] = origin.x;
moments[base + 2u] = origin.y;
moments[base + 3u] = center.x;
moments[base + 4u] = center.y;
moments[base + 5u] = low.x;
moments[base + 6u] = low.y;
moments[base + 7u] = high.x;
moments[base + 8u] = high.y;
`
    })
  );
  return moments;
}

export function addCartogramShapeSamples<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  geometry: Pick<GPUCartogramQualityReportProps, 'before' | 'after'>,
  before: GraphDataView<'float32'>,
  after: GraphDataView<'float32'>,
  shapeGridSize: number,
  scope: 'region' | 'polygon'
) {
  const count = before.length / CARTOGRAM_MOMENT_WORDS;
  const prefix = scope === 'region' ? id : `${id}-paper`;
  const cells = shapeGridSize ** 2;
  const samples = createTransientView(graph, `${prefix}-shape-samples`, 'uint32', count * cells);
  const offsets = createTransientView(graph, `${prefix}-shape-offsets`, 'uint32', count + 1);
  const shapeCounts = createTransientView(graph, `${prefix}-shape-counts`, 'uint32', count);
  for (const side of ['before', 'after'] as const) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-rasterize-${side}`,
        operation: id,
        bindings: [
          ...getCartogramGeometryBindings(geometry[side]),
          getWGSLKernelBinding('beforeMoments', before),
          getWGSLKernelBinding('afterMoments', after),
          getWGSLKernelBinding('samples', samples, 'read_write')
        ],
        invocationCount: count * cells,
        declarations: `${getCartogramGeometryWGSL(geometry[side])}
${CARTOGRAM_QUALITY_NUMERICS_WGSL}
${CARTOGRAM_SHAPE_WGSL}`,
        body: /* wgsl */ `
let row = index / ${cells}u;
let cell = index % ${cells}u;
let beforeBase = beforeMomentsOffset + row * ${CARTOGRAM_MOMENT_WORDS}u;
let afterBase = afterMomentsOffset + row * ${CARTOGRAM_MOMENT_WORDS}u;
let beforeArea = beforeMoments[beforeBase];
let afterArea = afterMoments[afterBase];
var inside = 0u;
if (isFiniteValue(beforeMoments[beforeBase + 3u]) && isFiniteValue(afterMoments[afterBase + 3u]) &&
    min(beforeArea, afterArea) >= ${AREA_FLOOR}) {
  let beforeScale = inverseSqrt(beforeArea);
  let afterScale = inverseSqrt(afterArea);
  let low = min(vec2f(beforeMoments[beforeBase + 5u], beforeMoments[beforeBase + 6u]) * beforeScale,
    vec2f(afterMoments[afterBase + 5u], afterMoments[afterBase + 6u]) * afterScale);
  let high = max(vec2f(beforeMoments[beforeBase + 7u], beforeMoments[beforeBase + 8u]) * beforeScale,
    vec2f(afterMoments[afterBase + 7u], afterMoments[afterBase + 8u]) * afterScale);
  let fraction = (vec2f(vec2u(cell % ${shapeGridSize}u, cell / ${shapeGridSize}u)) + 0.5) /
    ${shapeGridSize}.0;
  let point = low + (high - low) * fraction;
  let origin = vec2f(${side}Moments[${side}Base + 1u], ${side}Moments[${side}Base + 2u]);
  let center = vec2f(${side}Moments[${side}Base + 3u], ${side}Moments[${side}Base + 4u]);
  let firstPolygon = ${scope === 'region' ? 'featureOffset(row)' : 'row'};
  let endPolygon = ${scope === 'region' ? 'featureOffset(row + 1u)' : 'row + 1u'};
  inside = u32(insidePolygons(firstPolygon, endPolygon, point, origin, center, ${side}Scale));
}
${
  side === 'before'
    ? 'samples[samplesOffset + index] = inside;'
    : `
let sourceInside = samples[samplesOffset + index];
// Sum of occupancies fits the upper 16 bits, XOR occupancy fits the lower 16 bits.
samples[samplesOffset + index] = ((sourceInside + inside) << 16u) |
  (${scope === 'region' ? 'sourceInside ^ inside' : 'sourceInside | (inside << 1u)'});
`
}
`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-shape-offsets`,
      operation: id,
      bindings: [getWGSLKernelBinding('offsets', offsets, 'read_write')],
      invocationCount: count + 1,
      body: `offsets[offsetsOffset + index] = index * ${cells}u;`
    })
  );
  nodes.push(
    ...new GPUSegmentedReduction({
      id: `${prefix}-reduce-shape`,
      input: samples,
      segmentOffsets: offsets,
      output: shapeCounts,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  return {shapeCounts, samples};
}

export function createCartogramQualityMetricNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUCartogramQualityReportProps,
  regionCount: number,
  shapeGridSize: number,
  beforeDiagnostics: CartogramRegionDiagnostics,
  afterDiagnostics: CartogramRegionDiagnostics
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const before = addCartogramGeometryMoments(
    graph,
    nodes,
    id,
    'before',
    props.before,
    beforeDiagnostics
  );
  const after = addCartogramGeometryMoments(
    graph,
    nodes,
    id,
    'after',
    props.after,
    afterDiagnostics
  );
  const {output} = props;
  const {shapeCounts} = addCartogramShapeSamples(
    graph,
    nodes,
    id,
    props,
    before,
    after,
    shapeGridSize,
    'region'
  );
  const shapePositionValidity = createTransientView(
    graph,
    `${id}-shape-position-validity`,
    'uint32',
    regionCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-shape-and-position`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('beforeMoments', before),
        getWGSLKernelBinding('afterMoments', after),
        getWGSLKernelBinding('shapeCounts', shapeCounts),
        getWGSLKernelBinding('parameters', props.parameters),
        getWGSLKernelBinding('shapeError', output.shapeError, 'read_write'),
        getWGSLKernelBinding('positionError', output.positionError, 'read_write'),
        getWGSLKernelBinding('shapePositionValidity', shapePositionValidity, 'read_write')
      ],
      invocationCount: regionCount,
      declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
      body: /* wgsl */ `
let counts = shapeCounts[shapeCountsOffset + index];
let denominator = counts >> 16u;
var shape = getNaN();
if (denominator != 0u) { shape = f32(counts & 0xffffu) / f32(denominator); }
let scale = parameters[parametersOffset];
let source = beforeMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u;
let moved = afterMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u;
let beforeArea = beforeMoments[source];
let afterArea = afterMoments[moved];
var position = getNaN();
if (isFiniteValue(scale) && scale >= ${getWGSLFloatLiteral(MINIMUM_CARTOGRAM_QUALITY_POSITION_SCALE)} &&
    scale <= 2.0 * ${COORDINATE_LIMIT} && min(beforeArea, afterArea) >= ${AREA_FLOOR} &&
    isFiniteValue(beforeMoments[source + 3u]) && isFiniteValue(afterMoments[moved + 3u])) {
  let beforeOrigin = vec2f(beforeMoments[source + 1u], beforeMoments[source + 2u]);
  let afterOrigin = vec2f(afterMoments[moved + 1u], afterMoments[moved + 2u]);
  let beforeCenter = vec2f(beforeMoments[source + 3u], beforeMoments[source + 4u]);
  let afterCenter = vec2f(afterMoments[moved + 3u], afterMoments[moved + 4u]);
  position = length((afterOrigin - beforeOrigin) + (afterCenter - beforeCenter)) / scale;
}
shapeError[shapeErrorOffset + index] = shape;
positionError[positionErrorOffset + index] = position;
shapePositionValidity[shapePositionValidityOffset + index] = u32(isFiniteValue(shape) && isFiniteValue(position));
`
    })
  );

  const sourceAreas = createTransientView(graph, `${id}-source-areas`, 'float32', regionCount);
  const weights = createTransientView(graph, `${id}-usable-weights`, 'float32', regionCount);
  const totalArea = createTransientView(
    graph,
    `${id}-total-area`,
    'uint32',
    FLOW_AREA_TOTAL_WORD_COUNT
  );
  const totalWeight = createTransientView(
    graph,
    `${id}-total-weight`,
    'uint32',
    FLOW_AREA_TOTAL_WORD_COUNT
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-usable-targets`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('beforeMoments', before),
        getWGSLKernelBinding('values', props.values),
        getWGSLKernelBinding('sourceAreas', sourceAreas, 'read_write'),
        getWGSLKernelBinding('weights', weights, 'read_write')
      ],
      invocationCount: regionCount,
      declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
      body: /* wgsl */ `
let area = beforeMoments[beforeMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u];
let weight = values[valuesOffset + index];
let usable = isFiniteValue(area) && area >= ${AREA_FLOOR} &&
  isFiniteValue(weight) && weight >= ${getWGSLFloatLiteral(MINIMUM_TARGET_WEIGHT)} &&
  weight <= ${getWGSLFloatLiteral(MAXIMUM_TARGET_WEIGHT)};
sourceAreas[sourceAreasOffset + index] = select(0.0, area, usable);
weights[weightsOffset + index] = select(0.0, weight, usable);
`
    })
  );
  nodes.push(
    ...createFlowAreaTotalNodes(graph, `${id}-sum-area`, sourceAreas, totalArea),
    ...createFlowAreaTotalNodes(graph, `${id}-sum-weight`, weights, totalWeight)
  );
  const areaValidity = createTransientView(graph, `${id}-area-validity`, 'uint32', regionCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-area-errors`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('afterMoments', after),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('originalAreaTotal', totalArea),
        getWGSLKernelBinding('targetWeightTotal', totalWeight),
        getWGSLKernelBinding('relativeAreaError', output.relativeAreaError, 'read_write'),
        getWGSLKernelBinding('areaValidity', areaValidity, 'read_write'),
        getWGSLKernelBinding('shapePositionValidity', shapePositionValidity),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      invocationCount: regionCount,
      declarations: `${CARTOGRAM_QUALITY_NUMERICS_WGSL}\n${FLOW_AREA_ERROR_WGSL}`,
      body: /* wgsl */ `
let area = afterMoments[afterMomentsOffset + index * ${CARTOGRAM_MOMENT_WORDS}u];
let weight = weights[weightsOffset + index];
var areaError = getNaN();
var valid = 0u;
if (weight > 0.0 && isFiniteValue(area)) {
  let ratioError = flowRelativeAreaError(area, weight);
  if (isFiniteValue(ratioError)) { areaError = ratioError; valid = 1u; }
}
relativeAreaError[relativeAreaErrorOffset + index] = areaError;
areaValidity[areaValidityOffset + index] = valid;
validity[validityOffset + index] = valid * shapePositionValidity[shapePositionValidityOffset + index];
`
    })
  );
  const areaErrorSum = createTransientView(graph, `${id}-area-error-sum`, 'float32', 1);
  const areaErrorMax = createTransientView(graph, `${id}-area-error-max`, 'float32', 1);
  const areaValidCount = createTransientView(graph, `${id}-area-valid-count`, 'uint32', 1);
  const validCount = createTransientView(graph, `${id}-valid-count`, 'uint32', 1);
  const normalizedErrors = createTransientView(
    graph,
    `${id}-normalized-area-errors`,
    'float32',
    regionCount
  );
  nodes.push(
    ...new GPUReduction({
      id: `${id}-area-error-max`,
      input: output.relativeAreaError,
      mask: areaValidity,
      output: areaErrorMax,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-normalize-area-errors`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('relativeAreaError', output.relativeAreaError),
        getWGSLKernelBinding('areaValidity', areaValidity),
        getWGSLKernelBinding('areaErrorMax', areaErrorMax),
        getWGSLKernelBinding('normalizedErrors', normalizedErrors, 'read_write')
      ],
      invocationCount: regionCount,
      body: /* wgsl */ `
let maximum = areaErrorMax[areaErrorMaxOffset];
var scaled = 0.0;
// Scale the summands before reduction so a finite mean cannot be lost to a float32 sum overflow.
if (maximum > 0.0 && areaValidity[areaValidityOffset + index] != 0u) {
  let error = relativeAreaError[relativeAreaErrorOffset + index];
  if (error > 0.0) {
    let errorParts = frexp(error);
    let maximumParts = frexp(maximum);
    scaled = ldexp(errorParts.fract / maximumParts.fract, errorParts.exp - maximumParts.exp);
  }
}
normalizedErrors[normalizedErrorsOffset + index] = scaled;
`
    }),
    ...new GPUReduction({
      id: `${id}-area-error-sum`,
      input: normalizedErrors,
      output: areaErrorSum,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  for (const [name, input, scalar] of [
    ['area-valid', areaValidity, areaValidCount],
    ['valid', output.validity, validCount]
  ] as const) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-count-${name}`,
        input,
        output: scalar,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-aggregate-metrics`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('areaErrorSum', areaErrorSum),
        getWGSLKernelBinding('areaErrorMax', areaErrorMax),
        getWGSLKernelBinding('areaValidCount', areaValidCount),
        getWGSLKernelBinding('validCount', validCount),
        getWGSLKernelBinding('meanAreaError', output.meanAreaError, 'read_write'),
        getWGSLKernelBinding('maximumAreaError', output.maximumAreaError, 'read_write'),
        getWGSLKernelBinding('invalidCount', output.status.invalidCount, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      invocationCount: 1,
      declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
      body: /* wgsl */ `
let areaCount = areaValidCount[areaValidCountOffset];
var meanError = getNaN();
var maximumError = getNaN();
if (areaCount != 0u) {
  maximumError = areaErrorMax[areaErrorMaxOffset];
  meanError = min(1.0, areaErrorSum[areaErrorSumOffset] / f32(areaCount)) * maximumError;
}
meanAreaError[meanAreaErrorOffset] = meanError;
maximumAreaError[maximumAreaErrorOffset] = maximumError;
invalidCount[invalidCountOffset] = ${regionCount}u - validCount[validCountOffset];
approximation[approximationOffset] = 1u;
`
    })
  );
  return nodes;
}
