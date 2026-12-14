// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getTerrainHorizonReadWGSL,
  TERRAIN_ILLUMINATION_WGSL_CONSTANTS
} from '../terrain-illumination/terrain-illumination-utils';
import type {GPUSkyVisibilityDilutionProps} from './gpu-sky-visibility-dilution';
import {getSkyVisibilitySectorBoundaries} from './sky-visibility-dilution-parameters';

/** Caps the per-cell satellite loop. Skip unused fixed-capacity rows with negative elevation. */
export const GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES = 128;

/** Mutually exclusive flags for a cell whose dilution values are unavailable. */
export const GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS = {
  INSUFFICIENT_SATELLITES: 1,
  SINGULAR_GEOMETRY: 2,
  INPUT_INCOMPLETE: 4
} as const;

// A shared header records mask validity; each record stores [east, north, up - 1, cutoff, sector].
// The cutoff is the elevation for float32 horizons, or the highest unobstructing unorm16 code.
// A negative sector distinguishes masked and malformed rows.
const SATELLITE_RECORD_WORDS = 5;
const SATELLITE_HEADER_WORDS = 1;
const MASKED_SECTOR = '-1.0';
const INVALID_SECTOR = '-2.0';

// The trace-product upper bound limits amplification of float32 Gram/determinant error.
const MAXIMUM_NORMAL_CONDITION_BOUND = 10_000;
// Near the limit, float32 covariance accumulation and cofactor cancellation can move the
// estimate to either side of the cutoff. Reject the top 1% as well as estimates above the limit.
const NORMAL_CONDITION_UNCERTAINTY_FRACTION = 0.01;
const GUARDED_NORMAL_CONDITION_BOUND = getWGSLFloatLiteral(
  MAXIMUM_NORMAL_CONDITION_BOUND * (1 - NORMAL_CONDITION_UNCERTAINTY_FRACTION)
);
// With the Gram matrix divided by count, the clock diagonal is 1. An accepted matrix
// must have every leading Schur pivot above 1 / MAXIMUM_NORMAL_CONDITION_BOUND.
const MINIMUM_NORMAL_PIVOT = getWGSLFloatLiteral(1 / MAXIMUM_NORMAL_CONDITION_BOUND);

const GEOMETRY_LAYOUT_WGSL = /* wgsl */ `
fn satelliteStart(satellite: u32) -> u32 {
  return preparedOffset + ${SATELLITE_HEADER_WORDS}u + satellite * ${SATELLITE_RECORD_WORDS}u;
}
`;

/** Size of the shared per-frame satellite geometry binding in float32 words. @internal */
export function getSkyVisibilityGeometryLength(satelliteCount: number): number {
  return SATELLITE_HEADER_WORDS + SATELLITE_RECORD_WORDS * satelliteCount;
}

// Invert the 4x4 normal matrix by its clock Schur complement, the centered 3x3 spatial covariance.
// For the original unit spatial directions and a unit clock term the normalized trace is 2.
// The trace product is therefore twice the geometric variance before inverse count scaling.
const DILUTION_WGSL = /* wgsl */ `
fn computeDilution(covariance: mat3x3f, mean: vec3f, visibleCount: f32) -> vec4f {
  let eastCofactors = cross(covariance[1], covariance[2]);
  let northCofactors = cross(covariance[2], covariance[0]);
  let upCofactors = cross(covariance[0], covariance[1]);
  let principalCofactors = vec3f(eastCofactors.x, northCofactors.y, upCofactors.z);
  let covarianceDeterminant = dot(covariance[0], eastCofactors);
  let firstMinor = covariance[0].x;
  let secondMinor = upCofactors.z;
  let pivotsReliable =
    firstMinor >= ${MINIMUM_NORMAL_PIVOT} &&
    secondMinor >= ${MINIMUM_NORMAL_PIVOT} * firstMinor &&
    covarianceDeterminant >= ${MINIMUM_NORMAL_PIVOT} * secondMinor;
  if (!pivotsReliable || !all(principalCofactors > vec3f(0.0))) {
    return vec4f(0.0);
  }
  let adjugate = transpose(mat3x3f(eastCofactors, northCofactors, upCofactors));
  let horizontal = principalCofactors.x + principalCofactors.y;
  let position = horizontal + principalCofactors.z;
  let geometric = position + covarianceDeterminant + dot(mean, adjugate * mean);
  if (2.0 * geometric >= ${GUARDED_NORMAL_CONDITION_BOUND} * covarianceDeterminant) {
    return vec4f(0.0);
  }
  return sqrt(vec4f(geometric, position, horizontal, principalCofactors.z) /
    (covarianceDeterminant * visibleCount));
}
`;

// Visible elevations are nonnegative. Code 32768 is zero degrees and each code above it
// represents 90/32767 degrees. Compute floor(elevation * 32767 / 90) exactly from the
// uploaded f32 mantissa. This compares against the encoded rational, including exact ties,
// without the cancellation of a float decode or an arbitrary visibility epsilon.
const PACKED_CUTOFF_WGSL = /* wgsl */ `
fn packedVisibilityCutoff(elevation: f32) -> f32 {
  if (elevation < 0.001953125) { return 32768.0; } // Below 2^-9 and the first positive code.
  let bits = bitcast<u32>(elevation);
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let shift = 150u - (bits >> 23u);
  // Split significand * (2^15 - 1) into two 32-bit words, accounting for subtraction borrow.
  let shiftedLow = significand << 15u;
  let productHigh = (significand >> 17u) - u32(shiftedLow < significand);
  let productLow = shiftedLow - significand;
  var whole = productHigh;
  if (shift < 32u) {
    whole = (productHigh << (32u - shift)) | (productLow >> shift);
  }
  return f32(32768u + whole / 90u);
}
`;

const PACKED_HORIZON_CODE_WGSL = /* wgsl */ `
fn readHorizonCode(element: u32) -> u32 {
  let word = horizon[horizonOffset + (element >> 1u)];
  return (word >> ((element & 1u) * 16u)) & 0xffffu;
}
`;

function getSectorSelectionWGSL(directionCount: number): string {
  const boundaries = Array.from(
    getSkyVisibilitySectorBoundaries(directionCount),
    getWGSLFloatLiteral
  );
  return /* wgsl */ `
const SECTOR_BOUNDARIES = array<f32, ${directionCount}>(${boundaries.join(', ')});

fn getCompassSector(azimuth: f32) -> u32 {
  // Float32 error here is less than one sector. Test either adjacent boundary in the
  // uploaded angle's domain to correct the estimate before wrapping.
  let estimate = min(u32(azimuth * f32(DIRECTION_COUNT) / 360.0 + 0.5), DIRECTION_COUNT);
  if (estimate > 0u && azimuth < SECTOR_BOUNDARIES[estimate - 1u]) {
    return estimate - 1u;
  }
  if (estimate < DIRECTION_COUNT && azimuth >= SECTOR_BOUNDARIES[estimate]) {
    return (estimate + 1u) % DIRECTION_COUNT;
  }
  return estimate % DIRECTION_COUNT;
}
`;
}

/** Converts satellite angles once, then computes independent raster rows. @internal */
export function createSkyVisibilityDilutionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pixelCount: number,
  props: GPUSkyVisibilityDilutionProps
): readonly GPUCommandNode<Parameters>[] {
  const {satelliteDirections, parameters, terrain, output} = props;
  const {directionCount, horizonFormat = 'float32'} = terrain;
  const packedHorizon = horizonFormat === 'unorm16';
  const satelliteCount = satelliteDirections.length;
  const terrainValidity = terrain.kind === 'horizon' ? terrain.validity : undefined;
  const prepared = createTransientView(
    graph,
    `${id}-satellite-geometry`,
    'float32',
    getSkyVisibilityGeometryLength(satelliteCount)
  );
  const operation = 'GPUSkyVisibilityDilution';
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare-satellites`,
    operation,
    variant: 'prepare-satellites',
    invocationCount: Math.max(1, satelliteCount),
    bindings: [
      getWGSLKernelBinding('settings', parameters),
      getWGSLKernelBinding('prepared', prepared, 'read_write'),
      ...(satelliteCount ? [getWGSLKernelBinding('directions', satelliteDirections)] : [])
    ],
    constants: satelliteCount ? {DIRECTION_COUNT: directionCount} : undefined,
    declarations: `
${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${
  satelliteCount
    ? `override DIRECTION_COUNT: u32;\n${GEOMETRY_LAYOUT_WGSL}
${getSectorSelectionWGSL(directionCount)}
${packedHorizon ? PACKED_CUTOFF_WGSL : ''}`
    : ''
}
`,
    body: /* wgsl */ `
  let mask = settings[settingsOffset];
  let validMask = isFiniteValue(mask) && mask >= 0.0 && mask <= 90.0;
  if (index == 0u) {
    prepared[preparedOffset] = select(0.0, 1.0, validMask);
  }
  ${
    satelliteCount
      ? `let directionStart = directionsOffset + 2u * index;
  let azimuth = directions[directionStart];
  let elevation = directions[directionStart + 1u];
  let record = satelliteStart(index);
  if (!isFiniteValue(azimuth) || azimuth < 0.0 || azimuth > 360.0 ||
      !isFiniteValue(elevation) || elevation < -90.0 || elevation > 90.0) {
    prepared[record + 4u] = ${INVALID_SECTOR};
    return;
  }
  if (!validMask || elevation < mask) {
    prepared[record + 4u] = ${MASKED_SECTOR};
    return;
  }
  let azimuthRadians = select(azimuth, 0.0, azimuth == 360.0) * DEGREES_TO_RADIANS;
  let elevationRadians = elevation * DEGREES_TO_RADIANS;
  let horizontal = select(cos(elevationRadians), 0.0, elevation == 90.0);
  // cos(zenith angle) - 1, evaluated without cancellation near zenith.
  let halfZenithSine = sin((90.0 - elevation) * (0.5 * DEGREES_TO_RADIANS));
  prepared[record] = sin(azimuthRadians) * horizontal;
  prepared[record + 1u] = cos(azimuthRadians) * horizontal;
  prepared[record + 2u] = -2.0 * halfZenithSine * halfZenithSine;
  prepared[record + 3u] = ${packedHorizon ? 'packedVisibilityCutoff(elevation)' : 'elevation'};
  prepared[record + 4u] = f32(getCompassSector(azimuth));`
      : ''
  }`
  });

  const {INSUFFICIENT_SATELLITES, SINGULAR_GEOMETRY, INPUT_INCOMPLETE} =
    GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS;
  const horizonAvailable = terrainValidity
    ? 'horizonValidity[horizonValidityOffset + pixel] != 0u'
    : terrain.kind === 'dem'
      ? packedHorizon
        ? 'readHorizonCode(pixel * DIRECTION_COUNT) != 0u'
        : 'isFiniteValue(readHorizonAngle(pixel * DIRECTION_COUNT))'
      : 'true';
  const measure = createWGSLKernelNode(graph, {
    id: `${id}-measure-dilution`,
    operation,
    variant: `measure-dilution-${horizonFormat}`,
    invocationCount: pixelCount,
    bindings: [
      getWGSLKernelBinding('horizon', terrain.horizon),
      ...(terrainValidity ? [getWGSLKernelBinding('horizonValidity', terrainValidity)] : []),
      getWGSLKernelBinding('prepared', prepared),
      getWGSLKernelBinding('visibleCounts', output.visibleSatelliteCount, 'read_write'),
      getWGSLKernelBinding('dilution', output.dilution, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('cellFlags', output.cellFlags, 'read_write'),
      getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
    ],
    constants: {DIRECTION_COUNT: directionCount, SATELLITE_COUNT: satelliteCount},
    declarations: /* wgsl */ `
override DIRECTION_COUNT: u32;
override SATELLITE_COUNT: u32;
${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${GEOMETRY_LAYOUT_WGSL}
${packedHorizon ? PACKED_HORIZON_CODE_WGSL : getTerrainHorizonReadWGSL('float32', 'horizon')}
${DILUTION_WGSL}

struct VisibilityResult {
  count: u32,
  flags: u32,
  dilution: vec4f,
}

fn measureDilution(pixel: u32) -> VisibilityResult {
  let unavailable = vec4f(getQuietNaN(pixel));
  if (prepared[preparedOffset] == 0.0 || !(${horizonAvailable})) {
    return VisibilityResult(0u, ${INPUT_INCOMPLETE}u, unavailable);
  }
  var visibleCount = 0u;
  var mean = vec3f(0.0);
  var scatterDiagonal = vec3f(0.0);
  var scatterCross = vec3f(0.0);
  // Bounded by GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES at construction.
  for (var satellite = 0u; satellite < ${GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES}u; satellite++) {
    if (satellite >= SATELLITE_COUNT) { break; }
    let record = satelliteStart(satellite);
    let sector = prepared[record + 4u];
    if (sector == ${INVALID_SECTOR}) {
      return VisibilityResult(0u, ${INPUT_INCOMPLETE}u, unavailable);
    }
    if (sector == ${MASKED_SECTOR}) { continue; }
    let element = pixel * DIRECTION_COUNT + u32(sector);
    ${
      packedHorizon
        ? `let code = readHorizonCode(element);
    if (code == 0u) { return VisibilityResult(0u, ${INPUT_INCOMPLETE}u, unavailable); }
    if (f32(code) > prepared[record + 3u]) { continue; }`
        : `let obstruction = readHorizonAngle(element);
    if (!isFiniteValue(obstruction) || obstruction < -90.0 || obstruction > 90.0) {
      return VisibilityResult(0u, ${INPUT_INCOMPLETE}u, unavailable);
    }
    if (prepared[record + 3u] < obstruction) { continue; }`
    }
    let direction = vec3f(prepared[record], prepared[record + 1u], prepared[record + 2u]);
    let delta = direction - mean;
    visibleCount++;
    let inverseCount = 1.0 / f32(visibleCount);
    mean = mean + delta * inverseCount;
    // Welford update accumulates the covariance without subtracting two large moments.
    let weight = 1.0 - inverseCount;
    scatterDiagonal = scatterDiagonal + (delta * delta) * weight;
    scatterCross = scatterCross + (delta * delta.yzx) * weight;
  }
  if (visibleCount < 4u) {
    return VisibilityResult(visibleCount, ${INSUFFICIENT_SATELLITES}u, unavailable);
  }
  let count = f32(visibleCount);
  let diagonal = scatterDiagonal / count;
  let offDiagonal = scatterCross / count;
  let covariance = mat3x3f(
    vec3f(diagonal.x, offDiagonal.x, offDiagonal.z),
    vec3f(offDiagonal.x, diagonal.y, offDiagonal.y),
    vec3f(offDiagonal.z, offDiagonal.y, diagonal.z)
  );
  let result = computeDilution(covariance, mean + vec3f(0.0, 0.0, 1.0), count);
  if (!all(result > vec4f(0.0)) ||
      !isFiniteValue(result.x) || !isFiniteValue(result.y) ||
      !isFiniteValue(result.z) || !isFiniteValue(result.w)) {
    return VisibilityResult(visibleCount, ${SINGULAR_GEOMETRY}u, unavailable);
  }
  return VisibilityResult(visibleCount, 0u, result);
}
`,
    body: /* wgsl */ `
  let result = measureDilution(index);
  visibleCounts[visibleCountsOffset + index] = result.count;
  cellFlags[cellFlagsOffset + index] = result.flags;
  validity[validityOffset + index] = select(0u, 1u, result.flags == 0u);
  let dilutionStart = dilutionOffset + 4u * index;
  dilution[dilutionStart] = result.dilution.x;
  dilution[dilutionStart + 1u] = result.dilution.y;
  dilution[dilutionStart + 2u] = result.dilution.z;
  dilution[dilutionStart + 3u] = result.dilution.w;
  if (index == 0u) { approximation[approximationOffset] = 1u; }
`
  });
  return [prepare, measure];
}
