// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SEGMENT_INTERSECTION_KIND} from '../segment-intersection/index';
import {
  SECONDS_PER_JULIAN_YEAR,
  SHORELINE_CHANGE_CRITICAL_OFFSET
} from './shoreline-change-parameters';
import type {GPUShorelineChangeRecipeProps} from './shoreline-change-recipe';

const OPERATION = 'GPUShorelineChangeRecipe';

const DIRECTION_WGSL = /* wgsl */ `
fn finitePosition(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
fn shoreUnitDirection(direction: vec2f) -> vec2f {
  let scale = max(abs(direction.x), abs(direction.y));
  if (!finitePosition(direction) || scale <= 0.0) { return vec2f(0.0); }
  return normalize(direction / scale);
}
`;

const TRANSECT_PARAMETERS_WGSL = /* wgsl */ `
fn validTransectParameters() -> bool {
  let landward = parameters[parametersOffset];
  let seaward = parameters[parametersOffset + 1u];
  let side = parameters[parametersOffset + 2u];
  return isFiniteValue(landward) && isFiniteValue(seaward) &&
    landward >= 0.0 && seaward >= 0.0 && (landward > 0.0 || seaward > 0.0) &&
    (side == 1.0 || side == -1.0);
}
`;

export function createBaselineSegmentFlagsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  flags: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-baseline-segment-flags`,
    operation: OPERATION,
    bindings: [
      {name: 'positions', view: positions, type: 'f32', access: 'read'},
      {name: 'flags', view: flags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: positions.length,
    declarations: IS_FINITE_VALUE_WGSL + DIRECTION_WGSL,
    body: /* wgsl */ `
var flag = 0u;
if (index + 1u < INVOCATION_COUNT) {
  let word = positionsOffset + 2u * index;
  let first = vec2f(positions[word], positions[word + 1u]);
  let second = vec2f(positions[word + 2u], positions[word + 3u]);
  // Nonfinite edges break a repeated-vertex run as well.
  flag = select(0u, 1u, !finitePosition(first) || !finitePosition(second) || any(first != second));
}
// Cast searches stay within their linestring, so cross-line rank increments cancel.
flags[flagsOffset + index] = flag;
`
  });
}

export function createCastTransectsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps,
  lineIndices: GraphDataView<'uint32'>,
  segmentIndices: GraphDataView<'uint32'>,
  footPoints: GraphDataView<'float32x2'>,
  segmentRanks: GraphDataView<'uint32'>
) {
  const {baseline, output, parameters} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-cast-transects`,
    operation: OPERATION,
    bindings: [
      {name: 'baselinePositions', view: baseline.positions, type: 'f32', access: 'read'},
      {name: 'baselineOffsets', view: baseline.lineOffsets, type: 'u32', access: 'read'},
      {name: 'lineIndices', view: lineIndices, type: 'u32', access: 'read'},
      {name: 'segmentIndices', view: segmentIndices, type: 'u32', access: 'read'},
      {name: 'footPoints', view: footPoints, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'segmentRanks', view: segmentRanks, type: 'u32', access: 'read'},
      {
        name: 'transectPositions',
        view: output.transects.positions,
        type: 'f32',
        access: 'read_write'
      }
    ],
    invocationCount: lineIndices.length,
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${DIRECTION_WGSL}
${TRANSECT_PARAMETERS_WGSL}
${getBinarySearchWGSL('segmentRanks')}
const BASELINE_VERTEX_COUNT: u32 = ${baseline.positions.length}u;
const BASELINE_LINE_COUNT: u32 = ${baseline.lineOffsets.length - 1}u;

fn baselineVertex(vertex: u32) -> vec2f {
  let word = baselinePositionsOffset + 2u * vertex;
  return vec2f(baselinePositions[word], baselinePositions[word + 1u]);
}

fn baselineTangent(vertex: u32, first: u32, end: u32) -> vec2f {
  let anchor = baselineVertex(vertex);
  let following = baselineVertex(vertex + 1u);
  if (!finitePosition(anchor) || !finitePosition(following)) { return vec2f(0.0); }
  if (any(anchor != following)) { return shoreUnitDirection(following - anchor); }

  // Prefer the outgoing segment of the repeated vertex run, then its incoming segment.
  let rank = segmentRanks[segmentRanksOffset + vertex];
  let next = upperBoundSegmentRanks(vertex + 1u, end - 1u, rank);
  if (next < end - 1u && all(baselineVertex(next) == anchor)) {
    return shoreUnitDirection(baselineVertex(next + 1u) - anchor);
  }
  let previous = lowerBoundSegmentRanks(first, vertex, rank);
  if (previous < vertex && any(baselineVertex(previous) != anchor) &&
      all(baselineVertex(previous + 1u) == anchor)) {
    return shoreUnitDirection(anchor - baselineVertex(previous));
  }
  return vec2f(0.0);
}

fn castTransect(row: u32, missing: f32) -> vec4f {
  let line = lineIndices[lineIndicesOffset + row];
  if (line >= BASELINE_LINE_COUNT || !validTransectParameters()) { return vec4f(missing); }
  let first = baselineOffsets[baselineOffsetsOffset + line];
  let end = baselineOffsets[baselineOffsetsOffset + line + 1u];
  let segment = segmentIndices[segmentIndicesOffset + row];
  if (end > BASELINE_VERTEX_COUNT || end <= first || segment >= end - first - 1u) {
    return vec4f(missing);
  }
  let startVertex = first + segment;
  let tangent = baselineTangent(startVertex, first, end);
  if (all(tangent == vec2f(0.0))) { return vec4f(missing); }

  let word = footPointsOffset + 2u * row;
  let origin = vec2f(footPoints[word], footPoints[word + 1u]);
  let normal = vec2f(-tangent.y, tangent.x) * parameters[parametersOffset + 2u];
  let land = origin - normal * parameters[parametersOffset];
  let sea = origin + normal * parameters[parametersOffset + 1u];
  if (!finitePosition(land) || !finitePosition(sea) ||
      !finitePosition(sea - land) || all(land == sea)) { return vec4f(missing); }
  return vec4f(land, sea);
}
`,
    body: /* wgsl */ `
let transect = castTransect(index, getNaN());
let word = transectPositionsOffset + 4u * index;
transectPositions[word] = transect.x;
transectPositions[word + 1u] = transect.y;
transectPositions[word + 2u] = transect.z;
transectPositions[word + 3u] = transect.w;
`
  });
}

export function createInitializeCrossingsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  transects: GPUShorelineChangeRecipeProps['output']['transects'],
  keys: GraphDataView<'uint32'>,
  unresolvedCoordinates: GraphDataView<'uint32'>
) {
  const {positions, lineOffsets, validity} = transects;
  return createWGSLKernelNode(graph, {
    id: `${id}-initialize-crossings`,
    operation: OPERATION,
    bindings: [
      {name: 'lineOffsets', view: lineOffsets, type: 'u32', access: 'read_write'},
      {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
      {name: 'positions', view: positions, type: 'f32', access: 'read'},
      {name: 'transectValidity', view: validity, type: 'u32', access: 'read_write'},
      {
        name: 'unresolvedCoordinates',
        view: unresolvedCoordinates,
        type: 'u32',
        access: 'read_write'
      }
    ],
    invocationCount: Math.max(lineOffsets.length, keys.length),
    declarations:
      IS_FINITE_VALUE_WGSL +
      /* wgsl */ `
const OFFSET_COUNT: u32 = ${lineOffsets.length}u;
const CROSSING_COUNT: u32 = ${keys.length}u;
`,
    body: /* wgsl */ `
if (index < OFFSET_COUNT) { lineOffsets[lineOffsetsOffset + index] = 2u * index; }
if (index + 1u < OFFSET_COUNT) {
  let valid = isFiniteValue(positions[positionsOffset + 4u * index]);
  transectValidity[transectValidityOffset + index] = select(0u, 1u, valid);
}
if (index == 0u) { unresolvedCoordinates[unresolvedCoordinatesOffset] = 0u; }
// Zero sorts below the ordered key of every finite float32.
if (index < CROSSING_COUNT) { keys[keysOffset + index] = 0u; }
`
  });
}

export function createCheckCrossingCoordinatesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps,
  hit: {
    count: GraphDataView<'uint32'>;
    leftFeatures: GraphDataView<'uint32'>;
    rightRows: GraphDataView<'uint32'>;
    kinds: GraphDataView<'uint32'>;
    points: GraphDataView<'float32x2'>;
  },
  unresolvedCoordinates: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-check-crossing-coordinates`,
    operation: OPERATION,
    bindings: [
      {name: 'pairCount', view: hit.count, type: 'u32', access: 'read'},
      {name: 'leftFeatures', view: hit.leftFeatures, type: 'u32', access: 'read'},
      {name: 'rightRows', view: hit.rightRows, type: 'u32', access: 'read'},
      {name: 'kinds', view: hit.kinds, type: 'u32', access: 'read'},
      {name: 'hitPoints', view: hit.points, type: 'f32', access: 'read'},
      {
        name: 'transectPositions',
        view: props.output.transects.positions,
        type: 'f32',
        access: 'read'
      },
      {name: 'shorelinePositions', view: props.shorelines.positions, type: 'f32', access: 'read'},
      {
        name: 'unresolvedCoordinates',
        view: unresolvedCoordinates,
        type: 'atomic<u32>',
        access: 'read_write'
      }
    ],
    invocationCount: props.pairCapacity,
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${DIRECTION_WGSL}
const PROPER: u32 = ${GPU_SEGMENT_INTERSECTION_KIND.proper}u;
const MINIMUM_CROSSING_SINE: f32 = 0.000244140625; // 2^-12 conditioning cutoff
const MINIMUM_NORMAL_FLOAT: f32 = 1.1754943508222875e-38;

fn crossingDeterminant(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}
`,
    body: /* wgsl */ `
if (index >= pairCount[pairCountOffset] || kinds[kindsOffset + index] != PROPER) { return; }
let transectWord = transectPositionsOffset + 4u * leftFeatures[leftFeaturesOffset + index];
let shoreWord = shorelinePositionsOffset + 2u * rightRows[rightRowsOffset + index];
let transectDirection =
  vec2f(transectPositions[transectWord + 2u], transectPositions[transectWord + 3u]) -
  vec2f(transectPositions[transectWord], transectPositions[transectWord + 1u]);
let shoreDirection =
  vec2f(shorelinePositions[shoreWord + 2u], shorelinePositions[shoreWord + 3u]) -
  vec2f(shorelinePositions[shoreWord], shorelinePositions[shoreWord + 1u]);
let sine = crossingDeterminant(shoreUnitDirection(transectDirection), shoreUnitDirection(shoreDirection));
let denominator = crossingDeterminant(transectDirection, shoreDirection);
let hitWord = hitPointsOffset + 2u * index;
let hitPosition = vec2f(hitPoints[hitWord], hitPoints[hitWord + 1u]);
// The exact orientation signs certify the hit, but do not certify its rounded coordinate.
if (abs(sine) <= MINIMUM_CROSSING_SINE || !isFiniteValue(denominator) ||
    abs(denominator) < MINIMUM_NORMAL_FLOAT || !finitePosition(hitPosition)) {
  atomicAdd(&unresolvedCoordinates[unresolvedCoordinatesOffset], 1u);
}
`
  });
}

export function createSelectCrossingsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps,
  hit: {
    count: GraphDataView<'uint32'>;
    leftFeatures: GraphDataView<'uint32'>;
    rightFeatures: GraphDataView<'uint32'>;
    points: GraphDataView<'float32x2'>;
    endPoints: GraphDataView<'float32x2'>;
  },
  footPoints: GraphDataView<'float32x2'>,
  keys: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-select-crossings`,
    operation: OPERATION,
    bindings: [
      {name: 'pairCount', view: hit.count, type: 'u32', access: 'read'},
      {name: 'leftFeatures', view: hit.leftFeatures, type: 'u32', access: 'read'},
      {name: 'rightFeatures', view: hit.rightFeatures, type: 'u32', access: 'read'},
      {name: 'hitPoints', view: hit.points, type: 'f32', access: 'read'},
      {name: 'otherPoints', view: hit.endPoints, type: 'f32', access: 'read'},
      {name: 'footPoints', view: footPoints, type: 'f32', access: 'read'},
      {
        name: 'transectPositions',
        view: props.output.transects.positions,
        type: 'f32',
        access: 'read'
      },
      {name: 'keys', view: keys, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount: props.pairCapacity,
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${DIRECTION_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
const DATE_COUNT: u32 = ${props.dates.length}u;
const TRANSECT_COUNT: u32 = ${footPoints.length}u;

fn crossingKey(distance: f32) -> u32 {
  if (!isFiniteValue(distance)) { return 0u; }
  return getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(distance));
}
`,
    body: /* wgsl */ `
if (index >= pairCount[pairCountOffset]) { return; }
let transect = leftFeatures[leftFeaturesOffset + index];
let dateRow = rightFeatures[rightFeaturesOffset + index];
if (transect >= TRANSECT_COUNT || dateRow >= DATE_COUNT) { return; }

let footWord = footPointsOffset + 2u * transect;
let origin = vec2f(footPoints[footWord], footPoints[footWord + 1u]);
let word = transectPositionsOffset + 4u * transect;
let land = vec2f(transectPositions[word], transectPositions[word + 1u]);
let sea = vec2f(transectPositions[word + 2u], transectPositions[word + 3u]);
let normal = shoreUnitDirection(sea - land);
let firstWord = hitPointsOffset + 2u * index;
let otherWord = otherPointsOffset + 2u * index;
let first = vec2f(hitPoints[firstWord], hitPoints[firstWord + 1u]);
let other = vec2f(otherPoints[otherWord], otherPoints[otherWord + 1u]);
// The second point equals the first for point intersections. For overlaps, take the seaward end.
let key = max(crossingKey(dot(first - origin, normal)), crossingKey(dot(other - origin, normal)));
atomicMax(&keys[keysOffset + transect * DATE_COUNT + dateRow], key);
`
  });
}

export function createCrossingStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps,
  referenceOverflow: GraphDataView<'uint32'>,
  intersectionOverflow: GraphDataView<'uint32'>,
  unresolvedCount: GraphDataView<'uint32'>,
  unresolvedCoordinates: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-crossing-status`,
    operation: OPERATION,
    bindings: [
      {name: 'referenceOverflow', view: referenceOverflow, type: 'u32', access: 'read'},
      {name: 'intersectionOverflow', view: intersectionOverflow, type: 'u32', access: 'read'},
      {name: 'unresolvedCount', view: unresolvedCount, type: 'u32', access: 'read'},
      {name: 'unresolvedCoordinates', view: unresolvedCoordinates, type: 'u32', access: 'read'},
      {name: 'searchRadius', view: props.radius, type: 'f32', access: 'read'},
      {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'complete', view: props.output.status.complete, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 1,
    declarations: IS_FINITE_VALUE_WGSL + TRANSECT_PARAMETERS_WGSL,
    body: /* wgsl */ `
let radius = searchRadius[searchRadiusOffset];
let usable = isFiniteValue(radius) && radius >= 0.0 && validTransectParameters();
complete[completeOffset] = select(0u, 1u, usable &&
  referenceOverflow[referenceOverflowOffset] == 0u &&
  intersectionOverflow[intersectionOverflowOffset] == 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u && unresolvedCoordinates[unresolvedCoordinatesOffset] == 0u);
`
  });
}

export function createPublishCrossingsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps,
  keys: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-crossings`,
    operation: OPERATION,
    bindings: [
      {name: 'complete', view: props.output.status.complete, type: 'u32', access: 'read'},
      {name: 'keys', view: keys, type: 'u32', access: 'read'},
      {name: 'distances', view: props.output.distances, type: 'f32', access: 'read_write'},
      {name: 'validity', view: props.output.validity, type: 'u32', access: 'read_write'}
    ],
    invocationCount: keys.length,
    declarations: GET_NAN_WGSL + DECODE_ORDERED_KEY_WGSL,
    body: /* wgsl */ `
let key = keys[keysOffset + index];
let found = complete[completeOffset] != 0u && key != 0u;
var distance = getNaN();
if (found) { distance = decodeOrderedKey(key); }
distances[distancesOffset + index] = distance;
validity[validityOffset + index] = select(0u, 1u, found);
`
  });
}

export function createShorelineRatesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUShorelineChangeRecipeProps
) {
  const {output, dates, positionalUncertainty, parameters} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-rates`,
    operation: OPERATION,
    bindings: [
      {name: 'distances', view: output.distances, type: 'f32', access: 'read'},
      {name: 'dates', view: dates, type: 'f32', access: 'read'},
      {name: 'uncertainties', view: positionalUncertainty, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'endpointRate', view: output.endpointRate, type: 'f32', access: 'read_write'},
      {name: 'regressionRate', view: output.regressionRate, type: 'f32', access: 'read_write'},
      {name: 'validCount', view: output.validCount, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.transectIds.length,
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const DATE_COUNT: u32 = ${dates.length}u;
const SECONDS_PER_YEAR: f32 = ${SECONDS_PER_JULIAN_YEAR}.0;
const CRITICAL_OFFSET: u32 = ${SHORELINE_CHANGE_CRITICAL_OFFSET}u;

fn usableObservation(date: f32, distance: f32) -> bool {
  return isFiniteValue(date) && isFiniteValue(distance);
}

fn elapsedYears(date: f32, origin: f32) -> f32 {
  return (date - origin) / SECONDS_PER_YEAR;
}

fn rateRecord(rate: f32, halfWidth: f32, missing: f32) -> vec4f {
  if (!isFiniteValue(rate)) { return vec4f(missing); }
  let lower = rate - halfWidth;
  let upper = rate + halfWidth;
  if (!isFiniteValue(halfWidth) || !isFiniteValue(lower) || !isFiniteValue(upper)) {
    return vec4f(rate, missing, missing, missing);
  }
  return vec4f(rate, halfWidth, lower, upper);
}

fn endpointHalfWidth(first: u32, last: u32, span: f32, missing: f32) -> f32 {
  let uncertainty = vec2f(
    uncertainties[uncertaintiesOffset + first], uncertainties[uncertaintiesOffset + last]
  );
  if (!isFiniteValue(uncertainty.x) || !isFiniteValue(uncertainty.y) ||
      any(uncertainty < vec2f(0.0))) { return missing; }
  let scale = max(uncertainty.x, uncertainty.y);
  if (scale == 0.0) { return 0.0; }
  return (scale / span) * length(uncertainty / scale);
}

struct ShorelineRates {
  endpoint: vec4f,
  regression: vec4f,
  count: u32,
}

fn computeShorelineRates(base: u32, missing: f32) -> ShorelineRates {
  var result = ShorelineRates(vec4f(missing), vec4f(missing), 0u);
  var earliest = 0u;
  var latest = 0u;
  var firstDate = 0.0;
  var firstDistance = 0.0;
  var earliestDate = 0.0;
  var latestDate = 0.0;
  var timeSum = 0.0;
  var distanceSum = 0.0;

  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    if (result.count == 0u) {
      earliest = dateRow;
      latest = dateRow;
      earliestDate = date;
      latestDate = date;
      firstDate = date;
      firstDistance = distance;
    }
    // Strict comparisons keep the lowest date row on a duplicate timestamp.
    if (date < earliestDate) { earliestDate = date; earliest = dateRow; }
    if (date > latestDate) { latestDate = date; latest = dateRow; }
    result.count += 1u;
    timeSum += elapsedYears(date, firstDate);
    distanceSum += distance - firstDistance;
  }

  let span = elapsedYears(latestDate, earliestDate);
  if (result.count < 2u || !isFiniteValue(span) || span <= 0.0) { return result; }
  let movement = distances[base + latest] - distances[base + earliest];
  result.endpoint = rateRecord(movement / span, endpointHalfWidth(earliest, latest, span, missing), missing);
  if (result.count < 3u) { return result; }

  let meanTime = timeSum / f32(result.count);
  let meanDistance = distanceSum / f32(result.count);
  var timeSquares = 0.0;
  var crossProducts = 0.0;
  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    let timeDelta = elapsedYears(date, firstDate) - meanTime;
    let distanceDelta = (distance - firstDistance) - meanDistance;
    timeSquares += timeDelta * timeDelta;
    crossProducts += timeDelta * distanceDelta;
  }
  if (!isFiniteValue(timeSquares) || timeSquares <= 0.0) { return result; }
  let slope = crossProducts / timeSquares;
  if (!isFiniteValue(slope)) { return result; }

  // Form residuals explicitly to avoid subtracting nearly equal sums on translating shores.
  var residualSquares = 0.0;
  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    let timeDelta = elapsedYears(date, firstDate) - meanTime;
    let distanceDelta = (distance - firstDistance) - meanDistance;
    let residual = distanceDelta - slope * timeDelta;
    residualSquares += residual * residual;
  }
  let degreesOfFreedom = result.count - 2u;
  let critical = parameters[parametersOffset + CRITICAL_OFFSET + degreesOfFreedom - 1u];
  var halfWidth = missing;
  if (isFiniteValue(residualSquares) && isFiniteValue(critical) && critical > 0.0) {
    halfWidth = critical * (sqrt(residualSquares / f32(degreesOfFreedom)) / sqrt(timeSquares));
  }
  result.regression = rateRecord(slope, halfWidth, missing);
  return result;
}
`,
    body: /* wgsl */ `
let result = computeShorelineRates(distancesOffset + index * DATE_COUNT, getNaN());
let endpointWord = endpointRateOffset + 4u * index;
endpointRate[endpointWord] = result.endpoint.x;
endpointRate[endpointWord + 1u] = result.endpoint.y;
endpointRate[endpointWord + 2u] = result.endpoint.z;
endpointRate[endpointWord + 3u] = result.endpoint.w;
let regressionWord = regressionRateOffset + 4u * index;
regressionRate[regressionWord] = result.regression.x;
regressionRate[regressionWord + 1u] = result.regression.y;
regressionRate[regressionWord + 2u] = result.regression.z;
regressionRate[regressionWord + 3u] = result.regression.w;
validCount[validCountOffset + index] = result.count;
`
  });
}
