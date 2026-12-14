// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUSplatElevationProfileOutput,
  GPUSplatElevationProfileProps,
  GPUSplatProfileStationStatus
} from './gpu-splat-elevation-profile';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_FRAME_DYADIC_WGSL} from './splat-frame-dyadic-wgsl';
import {GPU_SPLAT_FRAME_RECORD_MEAN_X, GPU_SPLAT_FRAME_RECORD_MEAN_Y} from './splat-frame-port';
import type {GPUSplatScene} from './splat-scene';
import {SPLAT_NADIR_SCALED_SLOPE_WGSL} from './splat-to-dsm-nodes';

const OPERATION = 'GPUSplatElevationProfile';

const CAMERA_ACCESSOR = /* wgsl */ `
fn readCamera(word: u32) -> f32 { return camera[cameraOffset + word]; }
`;

const STATION_ACCESSOR = /* wgsl */ `
fn readStation(index: u32) -> vec2f {
  let base = stationsOffset + 2u * index;
  return vec2f(stations[base], stations[base + 1u]);
}
fn isFiniteStation(station: vec2f) -> bool {
  return isSplatFinite(station.x) && isSplatFinite(station.y);
}
`;

/** Recovers nominal, directionally rounded scene bounds from the live camera. @internal */
export function getSplatProfileNominalBoundsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  camera: GraphDataView<'float32'>,
  gridBounds: GraphDataView<'float32'>,
  width: number,
  height: number
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-nominal-bounds`,
    operation: OPERATION,
    // One invocation per camera axis. The core reciprocal division has a fixed 64-bit loop.
    invocationCount: 2,
    bindings: [
      getWGSLKernelBinding('camera', camera),
      getWGSLKernelBinding('gridBounds', gridBounds, 'read_write')
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_FRAME_DYADIC_WGSL}
${CAMERA_ACCESSOR}

fn getProfileCellSize(scale: f32) -> f32 {
  let bits = bitcast<u32>(scale);
  let biasedExponent = i32(bits >> 23u);
  let mantissa = (bits & 0x7fffffu) | 0x800000u;
  let powerOfTwo = mantissa == 0x800000u;
  let exponent = select(126, 127, powerOfTwo) - biasedExponent;
  let normalExponent = max(exponent, -126);
  // scale = mantissa * 2^(biasedExponent - 150). Divide the power of two
  // that gives a 24-bit reciprocal significand (or a subnormal significand).
  let power = 173 - biasedExponent - normalExponent;
  let division = divideUint64ByUint32(vec2u(1u << u32(power - 32), 0u), mantissa);
  let quotient = division.quotient.y;
  let twiceRemainder = division.remainder << 1u;
  let increment = twiceRemainder > mantissa
    || (twiceRemainder == mantissa && (quotient & 1u) != 0u);
  let significand = quotient + select(0u, 1u, increment);
  let exponentBits = select(0u, (u32(exponent + 127) << 23u) - 0x800000u, exponent >= -126);
  return bitcast<f32>(exponentBits + significand);
}

fn roundProfileEdge(edge: FrameDyadic, towardPositive: bool) -> f32 {
  if (edge.words.x == 0u) { return 0.0; }
  let negative = edge.negative != 0u;
  let increaseMagnitude = towardPositive != negative;
  let sign = edge.negative << 31u;
  let exponent = edge.exponent + 120;
  if (exponent > 127) {
    return bitcast<f32>(sign | select(0x7f7fffffu, 0x7f800000u, increaseMagnitude));
  }
  let shift = u32(max(1, -125 - exponent));
  if (shift >= 25u) {
    return bitcast<f32>(sign | select(0u, 1u, increaseMagnitude));
  }
  let significand = edge.words.x >> shift;
  let discarded = (edge.words.x & ((1u << shift) - 1u)) != 0u
    || any(edge.words.yzw != vec3u(0u));
  let exponentBits = select(0u, (u32(exponent + 127) << 23u) - 0x800000u, exponent >= -126);
  return bitcast<f32>(sign | (exponentBits + significand + select(0u, 1u, discarded && increaseMagnitude)));
}
`,
    body: /* wgsl */ `
let scale = readCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u + index);
let translation = readCamera(12u + index);
let principal = readCamera(${SPLAT_CAMERA_LAYOUT.principalPointX}u + index);
var nearEdge = 0.0;
var farEdge = 0.0;
if (isSplatFinite(scale) && scale >= 0x1p-126f
    && isSplatFinite(translation) && isSplatFinite(principal)) {
  let east = index == 0u;
  let direction = select(-1.0, 1.0, east);
  let cellSize = bitcast<u32>(getProfileCellSize(scale));
  let orientedSize = cellSize ^ select(0x80000000u, 0u, east);
  let origin = sumFrameTerms(getFrameProduct(translation, -direction),
    getFrameProduct(principal, bitcast<f32>(orientedSize ^ 0x80000000u)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  let span = getFrameProduct(select(${height}.0, ${width}.0, east), bitcast<f32>(orientedSize));
  let end = sumFrameTerms(origin, span, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  nearEdge = roundProfileEdge(origin, east);
  farEdge = roundProfileEdge(end, east);
}
gridBounds[gridBoundsOffset + index] = nearEdge;
gridBounds[gridBoundsOffset + index + 2u] = farEdge;
`
  });
}

/** Scene-space membership and pixel clamp for authored or nominal nadir bounds. @internal */
export const SPLAT_NADIR_BOUNDS_WGSL = /* wgsl */ `
fn getSplatNadirOrderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits << 1u) == 0u) { return 0x80000000u; }
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn isSplatInsideNadirBounds(station: vec2f, bounds: vec4f) -> bool {
  let east = getSplatNadirOrderedFloat(station.x);
  let north = getSplatNadirOrderedFloat(station.y);
  return east >= getSplatNadirOrderedFloat(bounds.x)
    && north <= getSplatNadirOrderedFloat(bounds.y)
    && east < getSplatNadirOrderedFloat(bounds.z)
    && north > getSplatNadirOrderedFloat(bounds.w);
}
fn getSplatNadirPixelCoordinate(coordinate: f32, translation: f32, pixelsPerUnit: f32,
    principalPoint: f32, extent: f32) -> f32 {
  if (!isSplatFinite(translation) || !isSplatFinite(principalPoint)) { return -1.0; }
  let offset = coordinate + translation;
  if (!isSplatFinite(offset)) { return -1.0; }
  let projected = offset * pixelsPerUnit + principalPoint;
  if (!isSplatFinite(projected)) { return -1.0; }
  // The station is inside. Keep rounding at the exclusive pixel edge inside the final tile.
  return clamp(projected, 0.0, bitcast<f32>(bitcast<u32>(extent) - 1u));
}
`;

/** Maps scene XY stations to exact pixel positions using the live packed nadir camera. @internal */
export function getSplatProfileProjectionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  stations: GraphDataView<'float32x2'>,
  camera: GraphDataView<'float32'>,
  pixelStations: GraphDataView<'float32x2'>,
  width: number,
  height: number,
  gridBounds: GraphDataView<'float32'>,
  stationCount?: GPUStatusScalar
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-project-stations`,
    operation: OPERATION,
    invocationCount: stations.length,
    bindings: [
      getWGSLKernelBinding('stations', stations),
      ...(stationCount ? [getWGSLKernelBinding('stationCount', stationCount)] : []),
      getWGSLKernelBinding('camera', camera),
      getWGSLKernelBinding('gridBounds', gridBounds),
      getWGSLKernelBinding('pixelStations', pixelStations, 'read_write')
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${CAMERA_ACCESSOR}
${STATION_ACCESSOR}
${SPLAT_NADIR_BOUNDS_WGSL}
fn isNadirCamera() -> bool {
  return all(vec4f(readCamera(0u), readCamera(1u), readCamera(2u), readCamera(3u)) == vec4f(1.0, 0.0, 0.0, 0.0))
    && all(vec4f(readCamera(4u), readCamera(5u), readCamera(6u), readCamera(7u)) == vec4f(0.0, -1.0, 0.0, 0.0))
    && all(vec4f(readCamera(8u), readCamera(9u), readCamera(10u), readCamera(11u)) == vec4f(0.0, 0.0, -1.0, 0.0))
    && readCamera(15u) == 1.0 && isSplatFinite(readCamera(14u));
}

`,
    body: /* wgsl */ `
// Negative pixel x encodes outside (-1), nonfinite (-2) or an inactive suffix (-3).
var pixel = vec2f(-1.0);
${
  stationCount
    ? `if (index >= stationCount[stationCountOffset]) {
  pixel = vec2f(-3.0);
} else {`
    : ''
}
  let station = readStation(index);
  let pixelsPerUnit = vec2f(readCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u), readCamera(${SPLAT_CAMERA_LAYOUT.scaleY}u));
  if (!isFiniteStation(station)) {
    pixel = vec2f(-2.0);
  } else if (isNadirCamera()
      && isFiniteStation(pixelsPerUnit) && all(pixelsPerUnit >= vec2f(0x1p-126f))) {
    let bounds = vec4f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u],
      gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u]);
    if (isSplatInsideNadirBounds(station, bounds)) {
      pixel = vec2f(
        getSplatNadirPixelCoordinate(station.x, readCamera(12u), pixelsPerUnit.x, readCamera(${SPLAT_CAMERA_LAYOUT.principalPointX}u), ${width}.0),
        getSplatNadirPixelCoordinate(-station.y, readCamera(13u), pixelsPerUnit.y, readCamera(${SPLAT_CAMERA_LAYOUT.principalPointY}u), ${height}.0));
    }
  }
${stationCount ? '}' : ''}
let base = pixelStationsOffset + 2u * index;
pixelStations[base] = pixel.x;
pixelStations[base + 1u] = pixel.y;
`
  });
}

/**
 * Packs two conditional-depth slopes per row in pixel units, keeping the shared walk within
 * eight storage bindings even with live settings and a candidate-overflow flag. @internal
 */
export function getSplatProfileSlopesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: GPUSplatScene,
  camera: GraphDataView<'float32'>,
  slopes: GraphDataView<'float32x2'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-ray-slopes`,
    operation: OPERATION,
    invocationCount: slopes.length,
    bindings: [
      getWGSLKernelBinding('scales', scene.scales),
      getWGSLKernelBinding('rotations', scene.rotations),
      getWGSLKernelBinding('camera', camera),
      getWGSLKernelBinding('slopes', slopes, 'read_write')
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_NADIR_SCALED_SLOPE_WGSL}
${CAMERA_ACCESSOR}

fn isProfileAxisPermutation(rotation: vec4f) -> bool {
  let magnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  let present = select(vec4u(0u), vec4u(1u), magnitudes != vec4u(0u));
  let count = present.x + present.y + present.z + present.w;
  // One, two or four equal-magnitude nonzero quaternion words give a
  // signed Cartesian axis permutation and thus diagonal precision.
  return largest > 0u && largest < 0x7f800000u && count != 3u
    && all(select(magnitudes, vec4u(largest), magnitudes == vec4u(0u)) == vec4u(largest));
}

`,
    body: /* wgsl */ `
let scaleIndex = scalesOffset + 3u * index;
let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
let rotationIndex = rotationsOffset + 4u * index;
let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
  rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
let pixelsPerUnit = vec2f(readCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u), readCamera(${SPLAT_CAMERA_LAYOUT.scaleY}u));
var unresolvedWord = 0x7fc00000u;
var slope = vec2f(bitcast<f32>(unresolvedWord));
if (isSplatFinite(scale.x) && isSplatFinite(scale.y) && isSplatFinite(scale.z)
    && all(pixelsPerUnit >= vec2f(0x1p-126f))
    && isSplatFinite(pixelsPerUnit.x) && isSplatFinite(pixelsPerUnit.y)) {
  let normalScales: bool = all(scale >= vec3f(0x1p-126f));
  let axisPermutation = isProfileAxisPermutation(rotation);
  if (normalScales && axisPermutation) {
    slope = vec2f(0.0);
  } else {
    let axes = getSplatRotationMatrix(rotation);
    var participatingScale = scale;
    if (!normalScales) {
      participatingScale = getNadirParticipatingScales(scale, rotation);
    }
    if (all(participatingScale >= vec3f(0x1p-126f))) {
      if (axisPermutation) {
        slope = vec2f(0.0);
      } else {
        slope = getNadirScaledSlope(axes, participatingScale, pixelsPerUnit);
      }
    }
  }
}

let base = slopesOffset + 2u * index;
slopes[base] = slope.x;
slopes[base + 1u] = slope.y;
`
  });
}

/** Adds station-side loss to the compositor's scalar and optionally publishes its source. @internal */
export function getSplatProfileStationLossNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  stationCapacity: number,
  stationCount: GPUStatusScalar | undefined,
  stationStatus: GPUSplatProfileStationStatus | undefined,
  output: GPUSplatElevationProfileOutput['status']
): GPUCommandNode<Parameters>[] {
  const evidence = {
    stationCount,
    stationProducerOverflow: stationStatus?.overflow,
    stationProducerCandidateOverflow: stationStatus?.candidateOverflow,
    stationProducerComplete: stationStatus?.complete
  };
  const checks = [
    stationCount && `stationCount[stationCountOffset] > ${stationCapacity}u`,
    stationStatus?.overflow && 'stationProducerOverflow[stationProducerOverflowOffset] != 0u',
    stationStatus?.candidateOverflow &&
      'stationProducerCandidateOverflow[stationProducerCandidateOverflowOffset] != 0u',
    stationStatus?.complete && 'stationProducerComplete[stationProducerCompleteOffset] == 0u'
  ].filter(Boolean);
  const {candidateOverflow, stationOverflow} = output;
  if (checks.length === 0 && !stationOverflow) return [];
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-station-loss`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...Object.entries(evidence).flatMap(([name, view]) =>
          view ? [getWGSLKernelBinding(name, view)] : []
        ),
        getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write'),
        ...(stationOverflow
          ? [getWGSLKernelBinding('stationOverflow', stationOverflow, 'read_write')]
          : [])
      ],
      body: /* wgsl */ `
let lost = ${checks.join(' || ') || 'false'};
if (lost) { candidateOverflow[candidateOverflowOffset] = 1u; }
${stationOverflow ? 'stationOverflow[stationOverflowOffset] = select(0u, 1u, lost);' : ''}
`
    })
  ];
}

/** Product state and formulas for the shared exact-position front-to-back walk. @internal */
export function getSplatProfileCompositeHooks(options: {
  surface: NonNullable<GPUSplatElevationProfileProps['surface']>;
  rayMaximum: boolean;
}): {initialize: string; visit: string; finish: string} {
  const {surface, rayMaximum} = options;
  const expected = surface === 'expected';
  const threshold = surface === 'median' ? '0.5' : 'readParameters(2u)';
  return {
    initialize: /* wgsl */ `
var weightSum = 0.0;
var anchorDepth = 0.0;
var meanOffset = 0.0;
var secondMoment = 0.0;
var numericalFailure = false;
${expected ? '' : 'var selectedDepth = 0.0; var hasSelection = false;'}
`,
    visit: /* wgsl */ `
let nextWeight = weightSum + weight;
if (isSplatWeightGreater(visitWeight, vec2f(0.0))) {
  var sampleDepth = depth;
  ${
    rayMaximum
      ? `
  let center = vec2f(readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_X}u),
    readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_Y}u));
  let slope = readRaySlopes(row);
  if (!isSplatFinite(slope.x) || !isSplatFinite(slope.y)) {
    numericalFailure = true;
  } else {
    let correctedDepth = depth + dot(slope, position - center);
    if (isSplatFinite(correctedDepth)) {
      sampleDepth = correctedDepth;
    } else {
      numericalFailure = true;
    }
  }
  `
      : ''
  }
  if (weightSum == 0.0) { anchorDepth = sampleDepth; }
  let delta = (sampleDepth - anchorDepth) - meanOffset;
  // Weighted online variance in a frame centred at the first contributing depth.
  if (nextWeight >= 0x1p-126f) {
    meanOffset += (weight / nextWeight) * delta;
    secondMoment += ((weight * (weightSum / nextWeight)) * delta) * delta;
  } else {
    numericalFailure = true;
  }
  ${
    expected
      ? ''
      : `
  if (!hasSelection && splatReachesOpacity(transparencyAfterVisit, ${threshold}, roundingMask)) {
    selectedDepth = sampleDepth;
    hasSelection = true;
  }
  `
  }
  weightSum = nextWeight;
}
`,
    finish: /* wgsl */ `
var code = 1u;
var dispersion = 0.0;
${expected ? 'let selectedDepth = anchorDepth + meanOffset;' : ''}
if (outside) {
  code = 2u;
  if (position.x == -2.0) { code = 3u; }
  if (position.x == -3.0) { code = 5u; }
} else if (truncated && walkWouldContinue) {
  code = 4u;
} else if (hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)
    ${expected ? '' : '&& hasSelection'}) {
  if (numericalFailure || weightSum < 0x1p-126f) {
    code = 6u;
  } else {
    dispersion = sqrt(secondMoment / weightSum);
    code = select(6u, 0u, isSplatFinite(selectedDepth) && isSplatFinite(dispersion));
  }
}
writeSamples(index, vec4f(selectedDepth, opacity, dispersion, f32(code)));
`
  };
}

/** Publishes all rows and reduces a uint32 code-zero indicator into the valid count. @internal */
export function getSplatProfilePublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  stationCapacity: number,
  camera: GraphDataView<'float32'>,
  samples: GraphDataView<'float32x4'>,
  output: GPUSplatElevationProfileOutput
): GPUCommandNode<Parameters>[] {
  const validStations = createTransientView(
    graph,
    `${id}-valid-stations`,
    'uint32',
    stationCapacity
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: stationCapacity,
      bindings: [
        getWGSLKernelBinding('camera', camera),
        getWGSLKernelBinding('samples', samples),
        getWGSLKernelBinding('elevations', output.elevations, 'read_write'),
        getWGSLKernelBinding('opacity', output.opacity, 'read_write'),
        getWGSLKernelBinding('dispersion', output.dispersion, 'read_write'),
        getWGSLKernelBinding('rowStatus', output.rowStatus, 'read_write'),
        getWGSLKernelBinding('validStations', validStations, 'read_write')
      ],
      declarations: `${SPLAT_COVARIANCE_WGSL}\n${CAMERA_ACCESSOR}`,
      body: /* wgsl */ `
let base = samplesOffset + 4u * index;
var code = u32(samples[base + 3u]);
var elevation = 0.0;
if (code == 0u) {
  // The nadir view is diag(1,-1,-1) plus translation, so view[14] is topElevation.
  elevation = readCamera(14u) - samples[base];
  if (!isSplatFinite(elevation)) { code = 6u; }
}
let valid = code == 0u;
elevations[elevationsOffset + index] = select(0.0, elevation, valid);
opacity[opacityOffset + index] = samples[base + 1u];
dispersion[dispersionOffset + index] = select(0.0, samples[base + 2u], valid);
rowStatus[rowStatusOffset + index] = code;
validStations[validStationsOffset + index] = select(0u, 1u, valid);
`
    }),
    ...new GPUReduction({
      id: `${id}-valid-count`,
      operation: 'sum',
      input: validStations,
      output: output.status.validCount
    }).getCommandNodes(graph)
  ];
}
