// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  validateGPUStorageBindingByteLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {WAVE_DISPERSION_WGSL} from './wave-dispersion';
import type {GPUWaveRefractionBoundary, GPUWaveRefractionOutput} from './gpu-wave-refraction';
import {WAVE_BOUNDARY_MINIMUM_INWARD_COSINE} from './wave-refraction-boundary';
import {
  getWaveRefractionRaysPerBin,
  WAVE_REFRACTION_BIN_STRIDE,
  WAVE_REFRACTION_ENERGY_LIMIT_ROUNDOFF,
  WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY,
  WAVE_REFRACTION_PERIOD_BIN_STRIDE,
  WAVE_REFRACTION_SLOTS
} from './wave-refraction-parameters';
import {SPECTRAL_ENTRY_WGSL} from './wave-refraction-entry';
import {FOOTPRINT_DRY_FRACTION_WGSL} from './wave-refraction-step';

const OPERATION = 'GPUWaveRefraction';

/** Each cell holds energy or flux, its two moments, density and the shallow numerator. */
const DEPOSIT_CHANNELS = 5;

/** The legacy single-period path uses two words per channel with 30 fractional bits. */
export const WAVE_REFRACTION_FLUX_SCALE = 2 ** 30;

/**
 * The extended three-word Q48 sum has signed range ±2^47. A grid side is at most 2^17 cells,
 * so at most 2^19 edge cell spacings are traced per bin. Even if all rays use all 2^16 steps
 * in one cell, normalised bin weights and projected spacing bound density by 2^35. The
 * energy-to-density cap of 2^10 bounds energy and the absolute moments by 2^45. The two bits
 * of headroom cover float32 rounding and quantisation, including repeated density adds.
 * Q48 retains a 10^-4 sea at 1/16384-cell steps with eight periods, sixteen coincident
 * directions and eight rays per cell. Individual shares below half a Q48 unit round to zero.
 */
const EXTENDED_DEPOSIT_SCALE = 2 ** 48;

/** Words per cell of the medium scratch: phase speed, group speed and the phase-speed gradient. */
const MEDIUM_STRIDE = 4;

/** Depth written for cells without elevation, so interpolation near them reads as dry. */
const NO_DATA_DEPTH = -1.0e4;

/** Bits of positive infinity: the unreached arrival, above every finite non-negative time. */
const UNREACHED_ARRIVAL = '0x7f800000u';

/** Views and compile-time shape the node builder needs. @internal */
export type WaveRefractionNodeProps = {
  id: string;
  width: number;
  height: number;
  raysPerCell: number;
  directionBinCount: number;
  periodBinCount: number;
  maximumSteps: number;
  elevation: GraphDataView<'float32'>;
  elevationValidity?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  boundary?: GPUWaveRefractionBoundary;
  output: GPUWaveRefractionOutput;
};

function getGridWGSL(props: WaveRefractionNodeProps): string {
  const extended = props.periodBinCount > 1 || Boolean(props.boundary);
  const depositWords = extended ? 3 : 2;
  return /* wgsl */ `
const WIDTH: u32 = ${props.width}u;
const HEIGHT: u32 = ${props.height}u;
const DEPOSIT_STRIDE: u32 = ${depositWords * DEPOSIT_CHANNELS}u;
const MEDIUM_STRIDE: u32 = ${MEDIUM_STRIDE}u;
const FLUX_SCALE: f32 = ${extended ? EXTENDED_DEPOSIT_SCALE : WAVE_REFRACTION_FLUX_SCALE}.0;
fn getParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}
${extended ? getParameterShapeWGSL(props) : ''}`;
}

function getParameterShapeWGSL(props: WaveRefractionNodeProps): string {
  return /* wgsl */ `
fn matchesParameterShape() -> bool {
  return getParameter(${WAVE_REFRACTION_SLOTS.directionBinCount}u) == ${props.directionBinCount}.0 &&
    getParameter(${WAVE_REFRACTION_SLOTS.periodBinCount}u) == ${props.periodBinCount}.0;
}
`;
}

const UNIFORM_FRONT_WGSL = /* wgsl */ `
  // Ray starts are spaced evenly across the direction of travel, over the span of the grid.
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  let across = vec2<f32>(-launchDirection.y, launchDirection.x);
  let acrossCorners = extent * across;
  let minimumAcross = min(0.0, acrossCorners.x) + min(0.0, acrossCorners.y);
  let maximumAcross = max(0.0, acrossCorners.x) + max(0.0, acrossCorners.y);
  let spacing = 1.0 / f32(RAYS_PER_CELL);
  let acrossOffset = minimumAcross + (f32(ray) + 0.5) * spacing;
  if (acrossOffset >= maximumAcross) { return; }
  let origin = acrossOffset * across;`;

const LEGACY_UNIFORM_ENTRY_WGSL = /* wgsl */ `
  // Where the straight line through the origin enters the grid rectangle.
  var enter = -1.0e30;
  var leave = 1.0e30;
  if (abs(launchDirection.x) > 1.0e-6) {
    let first = -origin.x / launchDirection.x;
    let second = (extent.x - origin.x) / launchDirection.x;
    enter = max(enter, min(first, second));
    leave = min(leave, max(first, second));
  } else if (origin.x <= 0.0 || origin.x >= extent.x) {
    return;
  }
  if (abs(launchDirection.y) > 1.0e-6) {
    let first = -origin.y / launchDirection.y;
    let second = (extent.y - origin.y) / launchDirection.y;
    enter = max(enter, min(first, second));
    leave = min(leave, max(first, second));
  } else if (origin.y <= 0.0 || origin.y >= extent.y) {
    return;
  }
  if (!(leave > enter)) { return; }

  var position = origin + (enter + 1.0e-3) * launchDirection;
  var direction = launchDirection;`;
const UNIFORM_ARRIVAL_WGSL = /* wgsl */ `// A plane wave from deep water reaches the entry point after travelling this far along its
  // direction, measured from the first grid corner it meets.
  let alongCorners = extent * launchDirection;
  let minimumAlong = min(0.0, alongCorners.x) + min(0.0, alongCorners.y);
  var travelTime = (enter - minimumAlong) * cellSize * angularFrequency / WAVE_GRAVITY;`;

const SPECTRAL_LAUNCH_WGSL = /* wgsl */ `
fn getSpectralRayStart(
  entry: vec4<f32>, direction: vec2<f32>, extent: vec2<f32>, minimumDepth: f32
) -> vec3<f32> {
  if (entry.w == 0.0 || !(sampleDepth(entry.xy) > minimumDepth)) { return vec3<f32>(0.0); }
  let candidate = entry.xy + min(0.001, 0.5 * entry.w) * direction;
  if (all(candidate > vec2<f32>(0.0)) && all(candidate < extent) && sampleDepth(candidate) > minimumDepth) {
    // Depth is linear along the outside half-cell except at a tangential centre line.
    let crossing = min(
      getCentreLineCrossing(entry.x, candidate.x), getCentreLineCrossing(entry.y, candidate.y)
    );
    if (crossing >= 1.0 || sampleDepth(entry.xy + crossing * (candidate - entry.xy)) > minimumDepth) {
      return vec3<f32>(candidate, 1.0);
    }
  }
  return vec3<f32>(entry.xy, 1.0);
}

struct SpectralFaceStep {
  position: vec2<f32>,
  inwardDistance: vec2<f32>,
  fraction: f32,
}

// Use local displacement at the entry face for steps too small to move a float32
// grid coordinate. Clipping here also handles a bent ray turning back out of that face.
fn advanceSpectralFaceStep(
  position: vec2<f32>, stepDelta: vec2<f32>, facePosition: vec2<f32>,
  faceSign: vec2<f32>, inwardDistance: vec2<f32>
) -> SpectralFaceStep {
  let inwardStep = stepDelta * faceSign;
  var fraction = 1.0;
  if (inwardStep.x < 0.0) {
    fraction = min(fraction, inwardDistance.x / -inwardStep.x);
  }
  if (inwardStep.y < 0.0) {
    fraction = min(fraction, inwardDistance.y / -inwardStep.y);
  }
  let nextDistance = max(vec2<f32>(0.0), inwardDistance + inwardStep * fraction);
  let fromFace = facePosition + nextDistance * faceSign;
  let ordinary = position + stepDelta * fraction;
  let nextPosition = vec2<f32>(
    select(ordinary.x, fromFace.x, faceSign.x != 0.0),
    select(ordinary.y, fromFace.y, faceSign.y != 0.0)
  );
  return SpectralFaceStep(nextPosition, nextDistance, fraction);
}
`;

const SPECTRAL_UNIFORM_ENTRY_WGSL = /* wgsl */ `
  let entry = getSpectralRayEntry(origin, launchDirection, extent);
  let start = getSpectralRayStart(entry, launchDirection, extent, minimumDepth);
  if (start.z == 0.0) { return; }
  let enter = entry.z;
  var position = start.xy;
  var direction = launchDirection;
  let entryFace = vec2<bool>(
    position.x == entry.x && (entry.x == 0.0 || entry.x == extent.x),
    position.y == entry.y && (entry.y == 0.0 || entry.y == extent.y)
  );
  let faceSign = vec2<f32>(
    select(0.0, select(1.0, -1.0, entry.x == extent.x), entryFace.x),
    select(0.0, select(1.0, -1.0, entry.y == extent.y), entryFace.y)
  );
  var inwardDistance = vec2<f32>(0.0);
`;

const BOUNDARY_EDGE_WGSL = /* wgsl */ `
struct BoundaryEdge {
  slot: u32,
  cell: u32,
  position: vec2<f32>,
  inwardNormal: vec2<f32>,
}

// Edge cells follow perimeter order. Corner slots are reused on both adjoining sides.
fn getBoundaryEdge(edgeCell: u32, along: f32) -> BoundaryEdge {
  if (edgeCell < WIDTH) {
    return BoundaryEdge(edgeCell, edgeCell, vec2<f32>(f32(edgeCell) + along, 0.0), vec2<f32>(0.0, 1.0));
  }
  let right = edgeCell - WIDTH;
  if (right < HEIGHT) {
    return BoundaryEdge(WIDTH - 1u + right, right * WIDTH + WIDTH - 1u,
      vec2<f32>(f32(WIDTH), f32(right) + along), vec2<f32>(-1.0, 0.0));
  }
  let bottom = right - HEIGHT;
  if (bottom < WIDTH) {
    return BoundaryEdge(WIDTH + HEIGHT - 2u + bottom, HEIGHT * WIDTH - 1u - bottom,
      vec2<f32>(f32(WIDTH) - f32(bottom) - along, f32(HEIGHT)), vec2<f32>(0.0, -1.0));
  }
  let left = bottom - WIDTH;
  return BoundaryEdge((2u * WIDTH + HEIGHT - 3u + left) % (2u * (WIDTH + HEIGHT) - 4u),
    (HEIGHT - 1u - left) * WIDTH,
    vec2<f32>(0.0, f32(HEIGHT) - f32(left) - along), vec2<f32>(1.0, 0.0));
}
`;

const BOUNDARY_LAUNCH_WGSL = /* wgsl */ `let edge = getBoundaryEdge(
    ray / RAYS_PER_CELL, (f32(ray % RAYS_PER_CELL) + 0.5) / f32(RAYS_PER_CELL)
  );
  let boundaryEnergy = boundaryEnergyRatio[boundaryEnergyRatioOffset + edge.slot];
  let bearing = boundaryDirection[boundaryDirectionOffset + edge.slot];
  if (!(boundaryEnergy > 0.0 && isFiniteValue(boundaryEnergy) && isFiniteValue(bearing))) { return; }
  let fromBearing = radians(bearing % 360.0) + getParameter(${WAVE_REFRACTION_SLOTS.directionOffsets}u + bin);
  let northSign = getParameter(${WAVE_REFRACTION_SLOTS.rowNorthSign}u);
  var direction = vec2<f32>(-sin(fromBearing), -cos(fromBearing) * northSign);
  let inwardCosine = dot(direction, edge.inwardNormal);
  if (inwardCosine <= ${getWGSLFloatLiteral(WAVE_BOUNDARY_MINIMUM_INWARD_COSINE)}) { return; }
  let spacing = inwardCosine / f32(RAYS_PER_CELL);
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  // Move inside by at least one float32 coordinate increment even on the far edge.
  var position = edge.position + edge.inwardNormal * max(vec2<f32>(1.0e-3), edge.position * 0x1p-23);
`;

const WIDE_DEPOSIT_WGSL = /* wgsl */ `let units = round(abs(value) * FLUX_SCALE);
  if (units == 0.0) { return; }
  // One add fits in 59 magnitude bits (including the endpoint 2^58). Sign-extend it to three words.
  var middle: u32 = u32(floor(units / 4294967296.0));
  var low: u32 = u32(units - f32(middle) * 4294967296.0);
  var high = 0u;
  if (value < 0.0) {
    low = 0u - low;
    middle = 0xffffffffu - middle + select(0u, 1u, low == 0u);
    high = 0xffffffffu;
  }
  let previousLow = atomicAdd(&deposits[word], low);
  let lowCarry = select(0u, 1u, low > 0xffffffffu - previousLow);
  let middleAdd = middle + lowCarry;
  let previousMiddle = atomicAdd(&deposits[word + 1u], middleAdd);
  high += select(0u, 1u, lowCarry > 0xffffffffu - middle || middleAdd > 0xffffffffu - previousMiddle);
  if (high != 0u) { atomicAdd(&deposits[word + 2u], high); }`;

const LEGACY_DEPOSIT_WGSL = /* wgsl */ `let units = i32(round(value * FLUX_SCALE));
  if (units == 0) { return; }
  let low = bitcast<u32>(units);
  let previous = atomicAdd(&deposits[word], low);
  // The sign extension of a negative value, plus the carry.
  var high = select(0u, 0xffffffffu, units < 0);`;

function getPeriodFrequencyWGSL(hasPeriods: boolean, periodBin: string): string {
  return hasPeriods
    ? `getParameter(${WAVE_REFRACTION_SLOTS.periodBins}u + ${WAVE_REFRACTION_PERIOD_BIN_STRIDE}u * ${periodBin})`
    : `getParameter(${WAVE_REFRACTION_SLOTS.angularFrequency}u)`;
}

function getRayWGSL(props: WaveRefractionNodeProps, arrivalDeposit: string): string {
  const hasPeriods = props.periodBinCount > 1;
  const hasBoundary = Boolean(props.boundary);
  const hasSpectralFront = hasPeriods && !hasBoundary;
  const depositsEnergy = hasPeriods || hasBoundary;
  const periodParameter = hasPeriods ? ', periodCellOffset: u32' : '';
  const periodArgument = hasPeriods ? ', periodCellOffset' : '';
  const periodCell = hasPeriods ? 'periodCellOffset + cell' : 'cell';
  const depositWords = depositsEnergy ? 3 : 2;
  const ratioLimit = getWGSLFloatLiteral(WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY);
  const overflowLimit = getWGSLFloatLiteral(
    WAVE_REFRACTION_MAXIMUM_ENERGY_TO_DENSITY * (1 + WAVE_REFRACTION_ENERGY_LIMIT_ROUNDOFF)
  );
  return /* wgsl */ `
${hasBoundary ? IS_FINITE_VALUE_WGSL + BOUNDARY_EDGE_WGSL : ''}
${depositsEnergy ? FOOTPRINT_DRY_FRACTION_WGSL : ''}
${hasSpectralFront ? SPECTRAL_ENTRY_WGSL : ''}

struct BilinearFootprint {
  base: vec2<i32>,
  fraction: vec2<f32>,
}

// Cell (column, row) has its centre at (column + 0.5, row + 0.5).
fn getClampedFootprint(position: vec2<f32>) -> BilinearFootprint {
  let limit = vec2<f32>(f32(WIDTH) - 1.0, f32(HEIGHT) - 1.0);
  let shifted = clamp(position - vec2<f32>(0.5), vec2<f32>(0.0), limit);
  let base = min(vec2<i32>(floor(shifted)), vec2<i32>(i32(WIDTH) - 2, i32(HEIGHT) - 2));
  return BilinearFootprint(base, shifted - vec2<f32>(base));
}

fn sampleDepth(position: vec2<f32>) -> f32 {
  let footprint = getClampedFootprint(position);
  let cell = u32(footprint.base.y) * WIDTH + u32(footprint.base.x);
  let top = mix(depths[depthsOffset + cell], depths[depthsOffset + cell + 1u], footprint.fraction.x);
  let bottom = mix(
    depths[depthsOffset + cell + WIDTH],
    depths[depthsOffset + cell + WIDTH + 1u],
    footprint.fraction.x
  );
  return mix(top, bottom, footprint.fraction.y);
}

${hasSpectralFront ? SPECTRAL_LAUNCH_WGSL : ''}fn loadMedium(cell: u32${periodParameter}) -> vec4<f32> {
  let word = mediumOffset + MEDIUM_STRIDE * ${hasPeriods ? `(${periodCell})` : periodCell};
  return vec4<f32>(medium[word], medium[word + 1u], medium[word + 2u], medium[word + 3u]);
}

// Phase speed, group speed and the phase-speed gradient per cell, bilinearly interpolated.
fn sampleMedium(position: vec2<f32>${periodParameter}) -> vec4<f32> {
  let footprint = getClampedFootprint(position);
  let cell = u32(footprint.base.y) * WIDTH + u32(footprint.base.x);
  let top = mix(loadMedium(cell${periodArgument}), loadMedium(cell + 1u${periodArgument}), footprint.fraction.x);
  let bottom = mix(loadMedium(cell + WIDTH${periodArgument}), loadMedium(cell + WIDTH + 1u${periodArgument}), footprint.fraction.x);
  return mix(top, bottom, footprint.fraction.y);
}

// Change of direction over one step: rays turn toward lower phase speed.
fn getBend(sample: vec4<f32>, direction: vec2<f32>, stepSize: f32) -> f32 {
  let normal = vec2<f32>(-direction.y, direction.x);
  return -dot(sample.zw, normal) / sample.x * stepSize;
}

// Adds a signed value to a 64-bit fixed-point sum held in two words, low first. Each add sees the
// value it replaced, so it reports its own carry out of the low word and the pair is exact in any
// thread order.
fn addDeposit(word: u32, value: f32) {
  ${
    depositsEnergy
      ? WIDE_DEPOSIT_WGSL
      : `${LEGACY_DEPOSIT_WGSL}
  if (previous + low < previous) { high += 1u; }
  if (high != 0u) { atomicAdd(&deposits[word + 1u], high); }`
  }
}

// Where a step crosses a line between cell centres, as a share of the step; 2 when it crosses
// none. A step is at most one cell long, so it crosses at most one such line on each axis.
fn getCentreLineCrossing(start: f32, end: f32) -> f32 {
  let shiftedStart = start - 0.5;
  let shiftedEnd = end - 0.5;
  if (floor(shiftedStart) == floor(shiftedEnd)) { return 2.0; }
  return (max(floor(shiftedStart), floor(shiftedEnd)) - shiftedStart) /
    (shiftedEnd - shiftedStart);
}

// How far a ray gets along one step. x: the share of the step it travels, up to the grid edge or
// the first point where the water is too shallow. y: 1 when the ray goes on from the end.
fn getStepExtent(position: vec2<f32>, nextPosition: vec2<f32>, minimumDepth: f32) -> vec2<f32> {
  let delta = nextPosition - position;
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  var inside = 1.0;
  if (nextPosition.x <= 0.0${hasSpectralFront ? ' && delta.x < 0.0' : ''}) { inside = min(inside, position.x / -delta.x); }
  if (nextPosition.x >= extent.x${hasSpectralFront ? ' && delta.x > 0.0' : ''}) { inside = min(inside, (extent.x - position.x) / delta.x); }
  if (nextPosition.y <= 0.0${hasSpectralFront ? ' && delta.y < 0.0' : ''}) { inside = min(inside, position.y / -delta.y); }
  if (nextPosition.y >= extent.y${hasSpectralFront ? ' && delta.y > 0.0' : ''}) { inside = min(inside, (extent.y - position.y) / delta.y); }
  inside = clamp(inside, 0.0, 1.0);
  ${
    depositsEnergy
      ? `// Split at cell-centre lines so each piece belongs to one bilinear footprint.`
      : `// Interpolated depth is lowest at an end of the step or where the step crosses a line between
  // cell centres, so those points are tested, nearest first. Testing the end alone would let a
  // step jump a dry cell.`
  }
  let crossingColumn = getCentreLineCrossing(position.x, nextPosition.x);
  let crossingRow = getCentreLineCrossing(position.y, nextPosition.y);
  let nearer = min(crossingColumn, crossingRow);
  let farther = max(crossingColumn, crossingRow);
  ${
    depositsEnergy
      ? /* wgsl */ `let shifted = position - vec2<f32>(0.5);
  let anchor = floor(shifted);
  let limit = vec2<f32>(extent.x - 2.0, extent.y - 2.0);
  var start = 0.0;
  let ends = vec3<f32>(min(nearer, inside), min(farther, inside), inside);
  for (var piece = 0u; piece < 3u; piece++) {
    let end = ends[piece];
    if (end <= start) { continue; }
    let middle = 0.5 * (start + end);
    let base = clamp(anchor + floor(shifted - anchor + middle * delta), vec2<f32>(0.0), limit);
    let local = shifted - base;
    let cell = depthsOffset + u32(base.y) * WIDTH + u32(base.x);
    let corners = vec4<f32>(depths[cell], depths[cell + 1u], depths[cell + WIDTH],
      depths[cell + WIDTH + 1u]);
    let dry = getFootprintDryFraction(corners,
      clamp(local + start * delta, vec2<f32>(0.0), vec2<f32>(1.0)),
      clamp(local + end * delta, vec2<f32>(0.0), vec2<f32>(1.0)), minimumDepth);
    if (dry <= 1.0) { return vec2<f32>(start + (end - start) * dry, 0.0); }
    start = end;
  }
  return vec2<f32>(inside, select(0.0, 1.0, inside == 1.0));`
      : /* wgsl */ `if (nearer < inside && !(sampleDepth(position + nearer * delta) > minimumDepth)) {
    return vec2<f32>(nearer, 0.0);
  }
  if (farther < inside && !(sampleDepth(position + farther * delta) > minimumDepth)) {
    return vec2<f32>(farther, 0.0);
  }
  if (inside < 1.0) { return vec2<f32>(inside, 0.0); }
  if (!(sampleDepth(nextPosition) > minimumDepth)) { return vec2<f32>(1.0, 0.0); }
  return vec2<f32>(1.0, 1.0);`
  }
}

fn depositStep(
  position: vec2<f32>,
  direction: vec2<f32>,
  flux: f32,
  density: f32,
  isBoundaryShallow: bool,
  tracksArrival: bool,
  travelTime: f32,
  slowness: f32${
    depositsEnergy
      ? `,
  launchGroupSpeed: f32,
  boundaryEnergy: f32${periodParameter}`
      : ''
  }
) {
  let shifted = position - vec2<f32>(0.5);
  let base = vec2<i32>(floor(shifted));
  let fraction = shifted - vec2<f32>(base);
  // Four corners of the bilinear footprint: a bounded neighbourhood. A corner outside the grid
  // gives its weight to the nearest cell inside, so the weights of a deposit always sum to one.
  for (var corner = 0; corner < 4; corner++) {
    let column = clamp(base.x + (corner & 1), 0, i32(WIDTH) - 1);
    let row = clamp(base.y + (corner >> 1), 0, i32(HEIGHT) - 1);
    let weight = select(1.0 - fraction.x, fraction.x, (corner & 1) == 1) *
      select(1.0 - fraction.y, fraction.y, (corner >> 1) == 1);
    let cell = u32(row) * WIDTH + u32(column);
    let word = depositsOffset + DEPOSIT_STRIDE * cell;
    ${
      depositsEnergy
        ? /* wgsl */ `let weightedDensity = density * weight;
    if (!(weightedDensity > 0.0)) { continue; }
    let groupSpeed = medium[mediumOffset + MEDIUM_STRIDE * (${periodCell}) + 1u];
    let ratio = boundaryEnergy * (launchGroupSpeed / groupSpeed);
    if (ratio > ${overflowLimit}) { atomicOr(&limit[limitOffset], 2u); }
    let weightedFlux = weightedDensity * min(ratio, ${ratioLimit});`
        : 'let weightedFlux = flux * weight;'
    }
    addDeposit(word, weightedFlux);
    addDeposit(word + ${depositWords}u, weightedFlux * direction.x);
    addDeposit(word + ${2 * depositWords}u, weightedFlux * direction.y);
    addDeposit(word + ${3 * depositWords}u, density * weight);
    if (isBoundaryShallow) { addDeposit(word + ${4 * depositWords}u, weightedFlux); }
    ${arrivalDeposit}
  }
}

fn traceRay(index: u32) {
  ${depositsEnergy ? 'if (!matchesParameterShape()) { return; }' : ''}
  ${
    hasPeriods
      ? /* wgsl */ `let periodBin = (index / RAYS_PER_BIN) / ${props.directionBinCount}u;
  let periodCellOffset = periodBin * WIDTH * HEIGHT;
  let bin = (index / RAYS_PER_BIN) % ${props.directionBinCount}u;`
      : 'let bin = index / RAYS_PER_BIN;'
  }
  let ray = index % RAYS_PER_BIN;
  let binSlot = ${WAVE_REFRACTION_SLOTS.bins}u + ${WAVE_REFRACTION_BIN_STRIDE}u * bin;
  ${hasBoundary ? '' : 'let launchDirection = vec2<f32>(getParameter(binSlot), getParameter(binSlot + 1u));'}
  let binWeight = getParameter(binSlot + 2u)${
    hasPeriods
      ? ` * getParameter(${WAVE_REFRACTION_SLOTS.periodBins + 1}u + ${WAVE_REFRACTION_PERIOD_BIN_STRIDE}u * periodBin)`
      : ''
  };
  if (!(binWeight > 0.0)) { return; }
  let cellSize = getParameter(${WAVE_REFRACTION_SLOTS.cellSize}u);
  let angularFrequency = ${getPeriodFrequencyWGSL(hasPeriods, 'periodBin')};
  let minimumDepth = getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let stepSize = getParameter(${WAVE_REFRACTION_SLOTS.stepSize}u);
  let deepWaterDepth = getParameter(${WAVE_REFRACTION_SLOTS.deepWaterDepth}u);
  let tracksArrival = f32(bin) == getParameter(${WAVE_REFRACTION_SLOTS.arrivalBin}u)${
    hasPeriods
      ? ` && f32(periodBin) == getParameter(${WAVE_REFRACTION_SLOTS.arrivalPeriodBin}u)`
      : ''
  };

  ${
    hasBoundary
      ? BOUNDARY_LAUNCH_WGSL.trimEnd()
      : `${UNIFORM_FRONT_WGSL.trim()}
${hasPeriods ? SPECTRAL_UNIFORM_ENTRY_WGSL : LEGACY_UNIFORM_ENTRY_WGSL}`
  }
  ${
    hasSpectralFront
      ? ''
      : `if (position.x <= 0.0 || position.y <= 0.0 || position.x >= extent.x || position.y >= extent.y) {
    return;
  }`
  }
  let launchDepth = sampleDepth(position);
  if (!(launchDepth > minimumDepth)) { return; }

  // Flux scales with the group speed at launch. Normalise it by the deep-water group speed.
  let deepGroupSpeed = WAVE_GRAVITY / (2.0 * angularFrequency);
  let density = binWeight * spacing * stepSize;
  ${
    depositsEnergy
      ? `let launchGroupSpeed = sampleMedium(position${periodArgument}).y;`
      : 'let flux = density * sampleMedium(position).y / deepGroupSpeed;'
  }
  // The boundary cell the ray enters through decides whether it counts as shallow.
  ${
    hasBoundary
      ? 'let isBoundaryShallow = depths[depthsOffset + edge.cell] < deepWaterDepth;'
      : /* wgsl */ `let launchCell = min(vec2<u32>(${hasPeriods ? 'entry.xy' : 'position'}), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let isBoundaryShallow = depths[depthsOffset + launchCell.y * WIDTH + launchCell.x] < deepWaterDepth;`
  }

  ${hasBoundary ? 'var travelTime = 0.0;' : UNIFORM_ARRIVAL_WGSL}

  // The step capacity bounds this loop; a ray that exhausts it sets the limit flag.
  for (var step = 0u; step < MAXIMUM_STEPS; step++) {
    // Midpoint (second-order Runge-Kutta) step of the ray equations.
    let startSample = sampleMedium(position${periodArgument});
    let startNormal = vec2<f32>(-direction.y, direction.x);
    let middleDirection =
      normalize(direction + 0.5 * getBend(startSample, direction, stepSize) * startNormal);
    let middleSample = sampleMedium(position + 0.5 * stepSize * direction${periodArgument});
    let middleNormal = vec2<f32>(-middleDirection.y, middleDirection.x);
    let nextDirection =
      normalize(direction + getBend(middleSample, middleDirection, stepSize) * middleNormal);
    ${
      hasSpectralFront
        ? /* wgsl */ `let stepDelta = stepSize * middleDirection;
    var nextPosition = position + stepDelta;
    var faceExtent = 1.0;
    if (faceSign.x != 0.0 || faceSign.y != 0.0) {
      let faceStep = advanceSpectralFaceStep(position, stepDelta, entry.xy, faceSign, inwardDistance);
      faceExtent = faceStep.fraction;
      if (!(faceExtent > 0.0)) { return; }
      nextPosition = faceStep.position;
      inwardDistance = faceStep.inwardDistance;
    }`
        : 'let nextPosition = position + stepSize * middleDirection;'
    }
    let slowness = cellSize / middleSample.x;
    // Only the part of the step the ray travels is deposited: a step that leaves the grid or
    // runs aground is cut there.
    let stepExtent = getStepExtent(position, nextPosition, minimumDepth);
    ${hasSpectralFront ? 'let travelled = faceExtent * stepExtent.x;' : ''}
    depositStep(
      position + 0.5 * stepExtent.x * (nextPosition - position),
      middleDirection,
      ${depositsEnergy ? '0.0' : 'flux * stepExtent.x'},
      density * ${hasSpectralFront ? 'travelled' : 'stepExtent.x'},
      isBoundaryShallow,
      tracksArrival,
      travelTime + 0.5 * ${hasSpectralFront ? 'travelled' : 'stepExtent.x'} * stepSize * slowness,
      slowness${depositsEnergy ? `, launchGroupSpeed, ${hasBoundary ? 'boundaryEnergy' : '1.0'}${periodArgument}` : ''}
    );
    if (stepExtent.y == 0.0${hasSpectralFront ? ' || faceExtent < 1.0' : ''}) { return; }
    travelTime += stepSize * slowness;
    position = nextPosition;
    direction = nextDirection;
  }
  ${depositsEnergy ? 'atomicOr(&limit[limitOffset], 1u);' : 'atomicStore(&limit[limitOffset], 1u);'}
}
`;
}

/** Reads a 64-bit fixed-point sum as float32, keeping the precision of small negative sums. */
const LOAD_DEPOSIT_WGSL = /* wgsl */ `
fn loadDeposit(word: u32) -> f32 {
  var low = deposits[word];
  var high = deposits[word + 1u];
  let isNegative = (high & 0x80000000u) != 0u;
  if (isNegative) {
    low = ~low + 1u;
    high = ~high + select(0u, 1u, low == 0u);
  }
  // Converting limbs separately can double-round near float32 ties.
  let magnitude = (f32(high) * 4294967296.0 + f32(low)) / FLUX_SCALE;
  return select(magnitude, -magnitude, isNegative);
}
`;

/** Reads the magnitude before applying the sign, avoiding cancellation for small moments. */
// The bounded dispersion refinement already uses the deep limit at relative depth 20.
// Test the equivalent depth threshold before multiplying by depth so no product can overflow.
const EXTENDED_DISPERSION_WGSL = /* wgsl */ `
fn getExtendedWaveSpeeds(angularFrequency: f32, depth: f32) -> vec2<f32> {
  let deepWaveNumber = angularFrequency * angularFrequency / WAVE_GRAVITY;
  if (depth >= 20.0 / deepWaveNumber) {
    let phase = WAVE_GRAVITY / angularFrequency;
    return vec2<f32>(phase, 0.5 * phase);
  }
  return getWaveSpeeds(angularFrequency, depth);
}
`;

const LOAD_WIDE_DEPOSIT_WGSL = /* wgsl */ `
fn loadDeposit(word: u32) -> f32 {
  var low = deposits[word];
  var middle = deposits[word + 1u];
  var high = deposits[word + 2u];
  let isNegative = (high & 0x80000000u) != 0u;
  if (isNegative) {
    low = 0u - low;
    middle = 0xffffffffu - middle + select(0u, 1u, low == 0u);
    high = 0xffffffffu - high + select(0u, 1u, low == 0u && middle == 0u);
  }
  // Converting limbs separately can double-round near float32 ties.
  let magnitude = (f32(high) * 18446744073709551616.0 +
    f32(middle) * 4294967296.0 + f32(low)) / FLUX_SCALE;
  return select(magnitude, -magnitude, isNegative);
}
`;

/**
 * Declares the scratch and the command nodes of one wave-refraction contributor: medium speeds,
 * medium gradient, the resets, the ray deposit and the publication.
 *
 * @internal
 */
export function createWaveRefractionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WaveRefractionNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, width, height, output} = props;
  const cellCount = width * height;
  const hasPeriods = props.periodBinCount > 1;
  const depositsEnergy = hasPeriods || Boolean(props.boundary);
  const depositWords = depositsEnergy ? 3 : 2;
  const depositStride = depositWords * DEPOSIT_CHANNELS;
  const loadDepositWGSL = depositsEnergy ? LOAD_WIDE_DEPOSIT_WGSL : LOAD_DEPOSIT_WGSL;
  const mediumInvocationCount = cellCount * props.periodBinCount;
  const periodVariant = hasPeriods ? '-periods' : '';
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'deposit scratch',
    cellCount * depositStride * 4,
    'reduce the grid size'
  );
  if (hasPeriods) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'period medium scratch',
      mediumInvocationCount * MEDIUM_STRIDE * 4,
      'reduce periodBinCount or the grid size'
    );
  }
  const depths = createContributorTransientView(
    graph,
    `${id}-internal-depths`,
    'float32',
    cellCount
  );
  const medium = createContributorTransientView(
    graph,
    `${id}-internal-medium`,
    'float32',
    mediumInvocationCount * MEDIUM_STRIDE
  );
  const deposits = createContributorTransientView(
    graph,
    `${id}-internal-deposits`,
    'uint32',
    cellCount * depositStride
  );
  const arrivals = output.arrivalTime
    ? createContributorTransientView(graph, `${id}-internal-arrivals`, 'uint32', cellCount)
    : undefined;
  const limit = createContributorTransientView(graph, `${id}-internal-limit`, 'uint32', 1);

  const gridWGSL = getGridWGSL(props);
  const parametersBinding: WGSLKernelBinding = {
    name: 'parameters',
    view: props.parameters,
    type: 'f32',
    access: 'read'
  };
  const nodes: GPUCommandNode<Parameters>[] = [];

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-medium-speeds`,
      operation: OPERATION,
      variant: `medium-speeds${periodVariant}`,
      bindings: [
        parametersBinding,
        {name: 'elevation', view: props.elevation, type: 'f32', access: 'read'},
        ...(props.elevationValidity
          ? [
              {
                name: 'elevationValidity',
                view: props.elevationValidity,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'depths', view: depths, type: 'f32', access: 'read_write'},
        {name: 'medium', view: medium, type: 'f32', access: 'read_write'}
      ],
      invocationCount: mediumInvocationCount,
      declarations: `${gridWGSL}${WAVE_DISPERSION_WGSL}${depositsEnergy ? EXTENDED_DISPERSION_WGSL : ''}`,
      body: /* wgsl */ `
  ${
    hasPeriods
      ? `let periodBin = index / ${cellCount}u;
  let cell = index % ${cellCount}u;
  `
      : ''
  }let height = elevation[elevationOffset + ${hasPeriods ? 'cell' : 'index'}];
  // A NaN elevation fails both comparisons and is treated as no data.
  var hasElevation = height > -1.0e30 && height < 1.0e30;
  ${props.elevationValidity ? `hasElevation = hasElevation && elevationValidity[elevationValidityOffset + ${hasPeriods ? 'cell' : 'index'}] != 0u;` : ''}
  var depth: f32 = ${getWGSLFloatLiteral(NO_DATA_DEPTH)};
  if (hasElevation) { depth = getParameter(${WAVE_REFRACTION_SLOTS.waterLevel}u) - height; }
  ${hasPeriods ? 'if (periodBin == 0u) { depths[depthsOffset + cell] = depth; }' : 'depths[depthsOffset + index] = depth;'}
  ${
    depositsEnergy
      ? `if (!matchesParameterShape()) {
    medium[mediumOffset + MEDIUM_STRIDE * index] = 0.0;
    medium[mediumOffset + MEDIUM_STRIDE * index + 1u] = 0.0;
    return;
  }`
      : ''
  }
  let speeds = ${depositsEnergy ? 'getExtendedWaveSpeeds' : 'getWaveSpeeds'}(
    ${getPeriodFrequencyWGSL(hasPeriods, 'periodBin')},
    max(depth, getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u))
  );
  medium[mediumOffset + MEDIUM_STRIDE * index] = speeds.x;
  medium[mediumOffset + MEDIUM_STRIDE * index + 1u] = speeds.y;`
    })
  );

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-medium-gradient`,
      operation: OPERATION,
      variant: `medium-gradient${periodVariant}`,
      bindings: [{name: 'medium', view: medium, type: 'f32', access: 'read_write'}],
      invocationCount: mediumInvocationCount,
      declarations: /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const MEDIUM_STRIDE: u32 = ${MEDIUM_STRIDE}u;
fn loadPhaseSpeed(column: u32, row: u32${hasPeriods ? ', periodCellOffset: u32' : ''}) -> f32 {
  return medium[mediumOffset + MEDIUM_STRIDE * (${hasPeriods ? 'periodCellOffset + ' : ''}row * WIDTH + column)];
}`,
      // Central differences in speed per cell, one-sided on the grid edge. This kernel reads word
      // 0 and writes words 2 and 3 of each cell, so no invocation reads another's output.
      body: /* wgsl */ `
  ${
    hasPeriods
      ? `let periodCellOffset = (index / ${cellCount}u) * ${cellCount}u;
  `
      : ''
  }let column = index % WIDTH;
  let row = ${hasPeriods ? '(index / WIDTH) % HEIGHT' : 'index / WIDTH'};
  let west = max(column, 1u) - 1u;
  let east = min(column + 1u, WIDTH - 1u);
  let north = max(row, 1u) - 1u;
  let south = min(row + 1u, HEIGHT - 1u);
  medium[mediumOffset + MEDIUM_STRIDE * index + 2u] =
    (loadPhaseSpeed(east, row${hasPeriods ? ', periodCellOffset' : ''}) - loadPhaseSpeed(west, row${hasPeriods ? ', periodCellOffset' : ''})) / f32(east - west);
  medium[mediumOffset + MEDIUM_STRIDE * index + 3u] =
    (loadPhaseSpeed(column, south${hasPeriods ? ', periodCellOffset' : ''}) - loadPhaseSpeed(column, north${hasPeriods ? ', periodCellOffset' : ''})) / f32(south - north);`
    })
  );

  nodes.push(
    createFillNode<Parameters>(graph, {
      id: `${id}-reset-deposits`,
      operation: OPERATION,
      view: deposits,
      type: 'u32',
      value: '0u'
    }),
    createFillNode<Parameters>(graph, {
      id: `${id}-reset-limit`,
      operation: OPERATION,
      view: limit,
      type: 'u32',
      value: '0u'
    })
  );
  if (arrivals) {
    nodes.push(
      createFillNode<Parameters>(graph, {
        id: `${id}-reset-arrivals`,
        operation: OPERATION,
        view: arrivals,
        type: 'u32',
        value: UNREACHED_ARRIVAL
      })
    );
  }

  const raysPerBin = getWaveRefractionRaysPerBin(
    width,
    height,
    props.raysPerCell,
    Boolean(props.boundary)
  );
  // The arrival is extrapolated along the ray to each cell centre it is written to, so every ray
  // through a cell proposes nearly the same time and the minimum is the first arrival. Times are
  // non-negative, so their float32 bits order as unsigned integers.
  const arrivalDeposit = arrivals
    ? /* wgsl */ `if (tracksArrival && weight > 0.2) {
      let centre = vec2<f32>(f32(column) + 0.5, f32(row) + 0.5);
      let arrival = abs(max(travelTime + dot(centre - position, direction) * slowness, 0.0));
      atomicMin(&arrivals[arrivalsOffset + cell], bitcast<u32>(arrival));
    }`
    : '';
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-rays`,
      operation: OPERATION,
      variant: `rays${arrivals ? '-arrival' : ''}${periodVariant}${props.boundary ? '-edge-launch' : ''}`,
      bindings: [
        parametersBinding,
        {name: 'depths', view: depths, type: 'f32', access: 'read'},
        {name: 'medium', view: medium, type: 'f32', access: 'read'},
        {name: 'deposits', view: deposits, type: 'atomic<u32>', access: 'read_write'},
        {name: 'limit', view: limit, type: 'atomic<u32>', access: 'read_write'},
        ...(props.boundary
          ? [
              {
                name: 'boundaryEnergyRatio',
                view: props.boundary.energyRatio,
                type: 'f32' as const,
                access: 'read' as const
              },
              {
                name: 'boundaryDirection',
                view: props.boundary.directionFromDegrees,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(arrivals
          ? [
              {
                name: 'arrivals',
                view: arrivals,
                type: 'atomic<u32>' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      invocationCount: raysPerBin * props.directionBinCount * props.periodBinCount,
      declarations: `${gridWGSL}
const WAVE_GRAVITY: f32 = 9.80665;
const RAYS_PER_BIN: u32 = ${raysPerBin}u;
const RAYS_PER_CELL: u32 = ${props.raysPerCell}u;
const MAXIMUM_STEPS: u32 = ${props.maximumSteps}u;
${getRayWGSL(props, arrivalDeposit)}`,
      body: 'traceRay(index);'
    })
  );

  const publishBindings: WGSLKernelBinding[] = [
    parametersBinding,
    {name: 'depths', view: depths, type: 'f32', access: 'read'},
    ...(!depositsEnergy
      ? [{name: 'medium', view: medium, type: 'f32' as const, access: 'read' as const}]
      : []),
    {name: 'deposits', view: deposits, type: 'u32', access: 'read'},
    {name: 'energyRatio', view: output.energyRatio, type: 'f32', access: 'read_write'},
    {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
  ];
  if (output.direction) {
    publishBindings.push({
      name: 'direction',
      view: output.direction,
      type: 'f32',
      access: 'read_write'
    });
  }
  if (output.rayDensity) {
    publishBindings.push({
      name: 'rayDensity',
      view: output.rayDensity,
      type: 'f32',
      access: 'read_write'
    });
  }
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: `publish${depositsEnergy ? '-energy' : ''}${output.direction ? '-direction' : ''}${output.rayDensity ? '-density' : ''}`,
      bindings: publishBindings,
      invocationCount: cellCount,
      declarations: `${gridWGSL}${loadDepositWGSL}`,
      body: /* wgsl */ `
  let isWet = ${depositsEnergy ? 'matchesParameterShape() && ' : ''}depths[depthsOffset + index] > getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let word = depositsOffset + DEPOSIT_STRIDE * index;
  let flux = loadDeposit(word);
  ${
    depositsEnergy
      ? ''
      : /* wgsl */ `let deepGroupSpeed = 9.80665 / (2.0 * getParameter(${WAVE_REFRACTION_SLOTS.angularFrequency}u));
  let groupSpeed = medium[mediumOffset + MEDIUM_STRIDE * index + 1u];
  `
  }validity[validityOffset + index] = select(0u, 1u, isWet);
  energyRatio[energyRatioOffset + index] = select(0.0, ${depositsEnergy ? 'flux' : 'flux * deepGroupSpeed / groupSpeed'}, isWet);
  ${
    output.direction
      ? /* wgsl */ `let moment = vec2<f32>(loadDeposit(word + ${depositWords}u), loadDeposit(word + ${2 * depositWords}u));
  // The mean of the unit directions of the rays, shorter than one where they differ.
  var meanDirection = vec2<f32>(0.0);
  if (isWet && flux > 0.0) { meanDirection = moment / flux; }
  direction[directionOffset + 2u * index] = meanDirection.x;
  direction[directionOffset + 2u * index + 1u] = meanDirection.y;`
      : ''
  }
  ${
    output.rayDensity
      ? `rayDensity[rayDensityOffset + index] = select(0.0, loadDeposit(word + ${3 * depositWords}u), isWet);`
      : ''
  }`
    })
  );

  if (output.boundaryShare || output.arrivalTime) {
    const bindings: WGSLKernelBinding[] = [
      parametersBinding,
      {name: 'depths', view: depths, type: 'f32', access: 'read'},
      {name: 'deposits', view: deposits, type: 'u32', access: 'read'}
    ];
    if (output.boundaryShare) {
      bindings.push({
        name: 'boundaryShare',
        view: output.boundaryShare,
        type: 'f32',
        access: 'read_write'
      });
    }
    if (arrivals && output.arrivalTime) {
      bindings.push(
        {name: 'arrivals', view: arrivals, type: 'u32', access: 'read'},
        {name: 'arrivalTime', view: output.arrivalTime, type: 'f32', access: 'read_write'}
      );
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-diagnostics`,
        operation: OPERATION,
        variant: `diagnostics${output.boundaryShare ? '-boundary' : ''}${output.arrivalTime ? '-arrival' : ''}`,
        bindings,
        invocationCount: cellCount,
        declarations: `${gridWGSL}${loadDepositWGSL}${GET_QUIET_NAN_SEEDED_WGSL}`,
        body: /* wgsl */ `
  let isWet = ${depositsEnergy ? 'matchesParameterShape() && ' : ''}depths[depthsOffset + index] > getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let word = depositsOffset + DEPOSIT_STRIDE * index;
  ${
    output.boundaryShare
      ? /* wgsl */ `var share = 0.0;
  let flux = loadDeposit(word);
  if (isWet && flux > 0.0) { share = loadDeposit(word + ${4 * depositWords}u) / flux; }
  boundaryShare[boundaryShareOffset + index] = share;`
      : ''
  }
  ${
    output.arrivalTime
      ? /* wgsl */ `let arrivalBits = arrivals[arrivalsOffset + index];
  var arrival = getQuietNaN(index);
  if (isWet && arrivalBits < ${UNREACHED_ARRIVAL}) { arrival = bitcast<f32>(arrivalBits); }
  arrivalTime[arrivalTimeOffset + index] = arrival;`
      : ''
  }`
      })
    );
  }

  const convergedView = output.status?.converged;
  const limitView = output.status?.iterationLimitReached;
  const overflowView = output.status?.overflow;
  const incompleteView = output.status?.inputIncomplete;
  if (convergedView || limitView || overflowView || incompleteView) {
    const bindings: WGSLKernelBinding[] = [
      {name: 'limit', view: limit, type: 'u32', access: 'read'}
    ];
    if (depositsEnergy) bindings.push(parametersBinding);
    if (convergedView) {
      bindings.push({name: 'converged', view: convergedView, type: 'u32', access: 'read_write'});
    }
    if (limitView) {
      bindings.push({
        name: 'iterationLimitReached',
        view: limitView,
        type: 'u32',
        access: 'read_write'
      });
    }
    if (overflowView) {
      bindings.push({name: 'overflow', view: overflowView, type: 'u32', access: 'read_write'});
    }
    if (incompleteView) {
      bindings.push({
        name: 'inputIncomplete',
        view: incompleteView,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: `status${convergedView ? '-converged' : ''}${limitView ? '-limit' : ''}${overflowView ? '-overflow' : ''}${depositsEnergy ? '-energy' : ''}${incompleteView ? '-input' : ''}`,
        bindings,
        invocationCount: 1,
        declarations: depositsEnergy ? gridWGSL : undefined,
        // Every ray ended inside its step capacity, or at least one did not.
        body: /* wgsl */ `
  let reached = ${depositsEnergy ? 'limit[limitOffset] & 1u' : 'min(limit[limitOffset], 1u)'};
  ${
    convergedView
      ? depositsEnergy
        ? 'converged[convergedOffset] = select(0u, 1u - reached, matchesParameterShape());'
        : 'converged[convergedOffset] = 1u - reached;'
      : ''
  }
  ${limitView ? 'iterationLimitReached[iterationLimitReachedOffset] = reached;' : ''}${overflowView ? '\n  overflow[overflowOffset] = (limit[limitOffset] >> 1u) & 1u;' : ''}${
    incompleteView
      ? depositsEnergy
        ? '\n  inputIncomplete[inputIncompleteOffset] = select(1u, 0u, matchesParameterShape());'
        : '\n  inputIncomplete[inputIncompleteOffset] = 0u;'
      : ''
  }`
      })
    );
  }
  return nodes;
}
