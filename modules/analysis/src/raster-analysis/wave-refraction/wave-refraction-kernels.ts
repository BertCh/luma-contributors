// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  createFillNode,
  createWGSLKernelNode,
  validateGPUStorageBindingByteLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_QUIET_NAN_SEEDED_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {WAVE_DISPERSION_WGSL} from './wave-dispersion';
import {WAVE_REFRACTION_BIN_STRIDE, WAVE_REFRACTION_SLOTS} from './wave-refraction-parameters';

const OPERATION = 'GPUWaveRefraction';

/**
 * Words per cell of the deposit scratch: flux, flux x column, flux x row, density and boundary
 * flux, each a 64-bit fixed-point sum held as a low and a high word.
 */
const DEPOSIT_STRIDE = 10;

/**
 * Fixed-point scale of the deposit sums: 30 fractional bits.
 *
 * One deposit is at most one step of one ray with a launch flux factor below 1.25, so its scaled
 * value stays inside a signed 32-bit word. The smallest deposit a supported setting produces, a
 * step of 1/1024 cell shared by 8 rays per cell and 16 direction bins, still has over a thousand
 * units. The 64-bit sum holds 2^33 whole deposits per cell, above the most the ray and step
 * capacities can deliver, so a cell that rays visit repeatedly cannot wrap.
 */
export const WAVE_REFRACTION_FLUX_SCALE = 2 ** 30;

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
  maximumSteps: number;
  elevation: GraphDataView<'float32'>;
  elevationValidity?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  output: {
    energyRatio: GraphDataView<'float32'>;
    direction?: GraphDataView<'float32x2'>;
    rayDensity?: GraphDataView<'float32'>;
    boundaryShare?: GraphDataView<'float32'>;
    arrivalTime?: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    status?: {
      converged?: GraphDataView<'uint32'>;
      iterationLimitReached?: GraphDataView<'uint32'>;
    };
  };
};

/** Rays in one direction bin: the widest front the grid can present at the compiled spacing. */
export function getWaveRefractionRaysPerBin(
  width: number,
  height: number,
  raysPerCell: number
): number {
  return Math.ceil(Math.hypot(width, height) * raysPerCell);
}

function getGridWGSL(props: WaveRefractionNodeProps): string {
  return /* wgsl */ `
const WIDTH: u32 = ${props.width}u;
const HEIGHT: u32 = ${props.height}u;
const DEPOSIT_STRIDE: u32 = ${DEPOSIT_STRIDE}u;
const MEDIUM_STRIDE: u32 = ${MEDIUM_STRIDE}u;
const FLUX_SCALE: f32 = ${WAVE_REFRACTION_FLUX_SCALE}.0;
fn getParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}
`;
}

const RAY_WGSL = /* wgsl */ `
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

fn loadMedium(cell: u32) -> vec4<f32> {
  let word = mediumOffset + MEDIUM_STRIDE * cell;
  return vec4<f32>(medium[word], medium[word + 1u], medium[word + 2u], medium[word + 3u]);
}

// Phase speed, group speed and the phase-speed gradient per cell, bilinearly interpolated.
fn sampleMedium(position: vec2<f32>) -> vec4<f32> {
  let footprint = getClampedFootprint(position);
  let cell = u32(footprint.base.y) * WIDTH + u32(footprint.base.x);
  let top = mix(loadMedium(cell), loadMedium(cell + 1u), footprint.fraction.x);
  let bottom = mix(loadMedium(cell + WIDTH), loadMedium(cell + WIDTH + 1u), footprint.fraction.x);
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
  let units = i32(round(value * FLUX_SCALE));
  if (units == 0) { return; }
  let low = bitcast<u32>(units);
  let previous = atomicAdd(&deposits[word], low);
  // The sign extension of a negative value, plus the carry.
  var high = select(0u, 0xffffffffu, units < 0);
  if (previous + low < previous) { high += 1u; }
  if (high != 0u) { atomicAdd(&deposits[word + 1u], high); }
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
  if (nextPosition.x <= 0.0) { inside = min(inside, position.x / -delta.x); }
  if (nextPosition.x >= extent.x) { inside = min(inside, (extent.x - position.x) / delta.x); }
  if (nextPosition.y <= 0.0) { inside = min(inside, position.y / -delta.y); }
  if (nextPosition.y >= extent.y) { inside = min(inside, (extent.y - position.y) / delta.y); }
  inside = clamp(inside, 0.0, 1.0);
  // Interpolated depth is lowest at an end of the step or where the step crosses a line between
  // cell centres, so those points are tested, nearest first. Testing the end alone would let a
  // step jump a dry cell.
  let crossingColumn = getCentreLineCrossing(position.x, nextPosition.x);
  let crossingRow = getCentreLineCrossing(position.y, nextPosition.y);
  let nearer = min(crossingColumn, crossingRow);
  let farther = max(crossingColumn, crossingRow);
  if (nearer < inside && !(sampleDepth(position + nearer * delta) > minimumDepth)) {
    return vec2<f32>(nearer, 0.0);
  }
  if (farther < inside && !(sampleDepth(position + farther * delta) > minimumDepth)) {
    return vec2<f32>(farther, 0.0);
  }
  if (inside < 1.0) { return vec2<f32>(inside, 0.0); }
  if (!(sampleDepth(nextPosition) > minimumDepth)) { return vec2<f32>(1.0, 0.0); }
  return vec2<f32>(1.0, 1.0);
}

fn depositStep(
  position: vec2<f32>,
  direction: vec2<f32>,
  flux: f32,
  density: f32,
  isBoundaryShallow: bool,
  tracksArrival: bool,
  travelTime: f32,
  slowness: f32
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
    let weightedFlux = flux * weight;
    addDeposit(word, weightedFlux);
    addDeposit(word + 2u, weightedFlux * direction.x);
    addDeposit(word + 4u, weightedFlux * direction.y);
    addDeposit(word + 6u, density * weight);
    if (isBoundaryShallow) { addDeposit(word + 8u, weightedFlux); }
    ARRIVAL_DEPOSIT
  }
}

fn traceRay(index: u32) {
  let bin = index / RAYS_PER_BIN;
  let ray = index % RAYS_PER_BIN;
  let binSlot = ${WAVE_REFRACTION_SLOTS.bins}u + ${WAVE_REFRACTION_BIN_STRIDE}u * bin;
  let launchDirection = vec2<f32>(getParameter(binSlot), getParameter(binSlot + 1u));
  let binWeight = getParameter(binSlot + 2u);
  if (!(binWeight > 0.0)) { return; }
  let cellSize = getParameter(${WAVE_REFRACTION_SLOTS.cellSize}u);
  let angularFrequency = getParameter(${WAVE_REFRACTION_SLOTS.angularFrequency}u);
  let minimumDepth = getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let stepSize = getParameter(${WAVE_REFRACTION_SLOTS.stepSize}u);
  let deepWaterDepth = getParameter(${WAVE_REFRACTION_SLOTS.deepWaterDepth}u);
  let tracksArrival = f32(bin) == getParameter(${WAVE_REFRACTION_SLOTS.arrivalBin}u);

  // Ray starts are spaced evenly across the direction of travel, over the span of the grid.
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  let across = vec2<f32>(-launchDirection.y, launchDirection.x);
  let acrossCorners = extent * across;
  let minimumAcross = min(0.0, acrossCorners.x) + min(0.0, acrossCorners.y);
  let maximumAcross = max(0.0, acrossCorners.x) + max(0.0, acrossCorners.y);
  let spacing = 1.0 / f32(RAYS_PER_CELL);
  let acrossOffset = minimumAcross + (f32(ray) + 0.5) * spacing;
  if (acrossOffset >= maximumAcross) { return; }
  let origin = acrossOffset * across;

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
  var direction = launchDirection;
  if (position.x <= 0.0 || position.y <= 0.0 || position.x >= extent.x || position.y >= extent.y) {
    return;
  }
  let launchDepth = sampleDepth(position);
  if (!(launchDepth > minimumDepth)) { return; }

  // The open boundary carries a uniform height, so a ray's flux scales with the group speed where
  // it starts. Dividing by the deep-water group speed keeps the fixed-point deposit near one.
  let deepGroupSpeed = WAVE_GRAVITY / (2.0 * angularFrequency);
  let density = binWeight * spacing * stepSize;
  let flux = density * sampleMedium(position).y / deepGroupSpeed;
  // The boundary cell the ray enters through decides whether it counts as shallow.
  let launchCell = min(vec2<u32>(position), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let isBoundaryShallow = depths[depthsOffset + launchCell.y * WIDTH + launchCell.x] < deepWaterDepth;

  // A plane wave from deep water reaches the entry point after travelling this far along its
  // direction, measured from the first grid corner it meets.
  let alongCorners = extent * launchDirection;
  let minimumAlong = min(0.0, alongCorners.x) + min(0.0, alongCorners.y);
  var travelTime = (enter - minimumAlong) * cellSize * angularFrequency / WAVE_GRAVITY;

  // The step capacity bounds this loop; a ray that exhausts it sets the limit flag.
  for (var step = 0u; step < MAXIMUM_STEPS; step++) {
    // Midpoint (second-order Runge-Kutta) step of the ray equations.
    let startSample = sampleMedium(position);
    let startNormal = vec2<f32>(-direction.y, direction.x);
    let middleDirection =
      normalize(direction + 0.5 * getBend(startSample, direction, stepSize) * startNormal);
    let middleSample = sampleMedium(position + 0.5 * stepSize * direction);
    let middleNormal = vec2<f32>(-middleDirection.y, middleDirection.x);
    let nextDirection =
      normalize(direction + getBend(middleSample, middleDirection, stepSize) * middleNormal);
    let nextPosition = position + stepSize * middleDirection;
    let slowness = cellSize / middleSample.x;
    // Only the part of the step the ray travels is deposited: a step that leaves the grid or
    // runs aground is cut there.
    let stepExtent = getStepExtent(position, nextPosition, minimumDepth);
    depositStep(
      position + 0.5 * stepExtent.x * (nextPosition - position),
      middleDirection,
      flux * stepExtent.x,
      density * stepExtent.x,
      isBoundaryShallow,
      tracksArrival,
      travelTime + 0.5 * stepExtent.x * stepSize * slowness,
      slowness
    );
    if (stepExtent.y == 0.0) { return; }
    travelTime += stepSize * slowness;
    position = nextPosition;
    direction = nextDirection;
  }
  LIMIT_STORE
}
`;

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
  let magnitude = (f32(high) * 4294967296.0 + f32(low)) / FLUX_SCALE;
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
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'deposit scratch',
    cellCount * DEPOSIT_STRIDE * 4,
    'reduce the grid size'
  );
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
    cellCount * MEDIUM_STRIDE
  );
  const deposits = createContributorTransientView(
    graph,
    `${id}-internal-deposits`,
    'uint32',
    cellCount * DEPOSIT_STRIDE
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
      variant: 'medium-speeds',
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
      invocationCount: cellCount,
      declarations: `${gridWGSL}${WAVE_DISPERSION_WGSL}`,
      body: /* wgsl */ `
  let height = elevation[elevationOffset + index];
  // A NaN elevation fails both comparisons and is treated as no data.
  var hasElevation = height > -1.0e30 && height < 1.0e30;
  ${props.elevationValidity ? 'hasElevation = hasElevation && elevationValidity[elevationValidityOffset + index] != 0u;' : ''}
  var depth: f32 = ${getWGSLFloatLiteral(NO_DATA_DEPTH)};
  if (hasElevation) { depth = getParameter(${WAVE_REFRACTION_SLOTS.waterLevel}u) - height; }
  depths[depthsOffset + index] = depth;
  let speeds = getWaveSpeeds(
    getParameter(${WAVE_REFRACTION_SLOTS.angularFrequency}u),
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
      variant: 'medium-gradient',
      bindings: [{name: 'medium', view: medium, type: 'f32', access: 'read_write'}],
      invocationCount: cellCount,
      declarations: /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const MEDIUM_STRIDE: u32 = ${MEDIUM_STRIDE}u;
fn loadPhaseSpeed(column: u32, row: u32) -> f32 {
  return medium[mediumOffset + MEDIUM_STRIDE * (row * WIDTH + column)];
}`,
      // Central differences in speed per cell, one-sided on the grid edge. This kernel reads word
      // 0 and writes words 2 and 3 of each cell, so no invocation reads another's output.
      body: /* wgsl */ `
  let column = index % WIDTH;
  let row = index / WIDTH;
  let west = max(column, 1u) - 1u;
  let east = min(column + 1u, WIDTH - 1u);
  let north = max(row, 1u) - 1u;
  let south = min(row + 1u, HEIGHT - 1u);
  medium[mediumOffset + MEDIUM_STRIDE * index + 2u] =
    (loadPhaseSpeed(east, row) - loadPhaseSpeed(west, row)) / f32(east - west);
  medium[mediumOffset + MEDIUM_STRIDE * index + 3u] =
    (loadPhaseSpeed(column, south) - loadPhaseSpeed(column, north)) / f32(south - north);`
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

  const raysPerBin = getWaveRefractionRaysPerBin(width, height, props.raysPerCell);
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
      variant: arrivals ? 'rays-arrival' : 'rays',
      bindings: [
        parametersBinding,
        {name: 'depths', view: depths, type: 'f32', access: 'read'},
        {name: 'medium', view: medium, type: 'f32', access: 'read'},
        {name: 'deposits', view: deposits, type: 'atomic<u32>', access: 'read_write'},
        {name: 'limit', view: limit, type: 'atomic<u32>', access: 'read_write'},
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
      invocationCount: raysPerBin * props.directionBinCount,
      declarations: `${gridWGSL}
const WAVE_GRAVITY: f32 = 9.80665;
const RAYS_PER_BIN: u32 = ${raysPerBin}u;
const RAYS_PER_CELL: u32 = ${props.raysPerCell}u;
const MAXIMUM_STEPS: u32 = ${props.maximumSteps}u;
${RAY_WGSL.replace('ARRIVAL_DEPOSIT', arrivalDeposit).replace(
  'LIMIT_STORE',
  'atomicStore(&limit[limitOffset], 1u);'
)}`,
      body: 'traceRay(index);'
    })
  );

  const publishBindings: WGSLKernelBinding[] = [
    parametersBinding,
    {name: 'depths', view: depths, type: 'f32', access: 'read'},
    {name: 'medium', view: medium, type: 'f32', access: 'read'},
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
      variant: `publish${output.direction ? '-direction' : ''}${output.rayDensity ? '-density' : ''}`,
      bindings: publishBindings,
      invocationCount: cellCount,
      declarations: `${gridWGSL}${LOAD_DEPOSIT_WGSL}`,
      // Flux over the local group speed is the local energy over the boundary energy.
      body: /* wgsl */ `
  let isWet = depths[depthsOffset + index] > getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let word = depositsOffset + DEPOSIT_STRIDE * index;
  let flux = loadDeposit(word);
  let deepGroupSpeed = 9.80665 / (2.0 * getParameter(${WAVE_REFRACTION_SLOTS.angularFrequency}u));
  let groupSpeed = medium[mediumOffset + MEDIUM_STRIDE * index + 1u];
  validity[validityOffset + index] = select(0u, 1u, isWet);
  energyRatio[energyRatioOffset + index] = select(0.0, flux * deepGroupSpeed / groupSpeed, isWet);
  ${
    output.direction
      ? /* wgsl */ `let moment = vec2<f32>(loadDeposit(word + 2u), loadDeposit(word + 4u));
  // The flux-weighted mean of the unit directions of the rays: shorter than one where they differ.
  var meanDirection = vec2<f32>(0.0);
  if (isWet && flux > 0.0) { meanDirection = moment / flux; }
  direction[directionOffset + 2u * index] = meanDirection.x;
  direction[directionOffset + 2u * index + 1u] = meanDirection.y;`
      : ''
  }
  ${
    output.rayDensity
      ? 'rayDensity[rayDensityOffset + index] = select(0.0, loadDeposit(word + 6u), isWet);'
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
        declarations: `${gridWGSL}${LOAD_DEPOSIT_WGSL}${GET_QUIET_NAN_SEEDED_WGSL}`,
        body: /* wgsl */ `
  let isWet = depths[depthsOffset + index] > getParameter(${WAVE_REFRACTION_SLOTS.minimumDepth}u);
  let word = depositsOffset + DEPOSIT_STRIDE * index;
  ${
    output.boundaryShare
      ? /* wgsl */ `var share = 0.0;
  let flux = loadDeposit(word);
  if (isWet && flux > 0.0) { share = loadDeposit(word + 8u) / flux; }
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
  if (convergedView || limitView) {
    const bindings: WGSLKernelBinding[] = [
      {name: 'limit', view: limit, type: 'u32', access: 'read'}
    ];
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
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: `status${convergedView ? '-converged' : ''}${limitView ? '-limit' : ''}`,
        bindings,
        invocationCount: 1,
        // Every ray ended inside its step capacity, or at least one did not.
        body: /* wgsl */ `
  let reached = min(limit[limitOffset], 1u);
  ${convergedView ? 'converged[convergedOffset] = 1u - reached;' : ''}
  ${limitView ? 'iterationLimitReached[iterationLimitReachedOffset] = reached;' : ''}`
      })
    );
  }
  return nodes;
}
