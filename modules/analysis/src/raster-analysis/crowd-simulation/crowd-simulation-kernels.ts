// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CROWD_MAXIMUM_CELL_DISPLACEMENT,
  CROWD_MAXIMUM_JAM_DENSITY,
  CROWD_MAXIMUM_SCALE,
  CROWD_MINIMUM_JAM_DENSITY,
  CROWD_MINIMUM_SCALE,
  CROWD_PARAMETER_SLOTS,
  GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL
} from './crowd-simulation-parameters';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Scalars per packed agent: world position.xy, world velocity.xy, lattice goal.xy, and mode. */
const CROWD_AGENT_STATE_STRIDE = 7;
export const CROWD_DIAGNOSTIC_LENGTH = 7;

export function getCrowdAgentStateStride(destinationCount: number): number {
  return destinationCount > 1 ? CROWD_AGENT_STATE_STRIDE + 1 : CROWD_AGENT_STATE_STRIDE;
}

export function getCrowdGridWGSL(width: number, height: number): string {
  return /* wgsl */ `
const GRID_WIDTH: u32 = ${width}u;
const GRID_HEIGHT: u32 = ${height}u;

fn inBounds(position: vec2f) -> bool {
  return all(position >= vec2f(0.0)) &&
    all(position < vec2f(f32(GRID_WIDTH), f32(GRID_HEIGHT)));
}

fn cellInBounds(cell: vec2i) -> bool {
  return all(cell >= vec2i(0)) && all(cell < vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)));
}

fn rasterIndex(cell: vec2i) -> u32 {
  return u32(cell.y) * GRID_WIDTH + u32(cell.x);
}`;
}

export function getCrowdStateWGSL(destinationCount: number): string {
  const destinationSlot =
    destinationCount > 1
      ? `const AGENT_DESTINATION_SLOT: u32 = ${CROWD_AGENT_STATE_STRIDE}u;\n`
      : '';
  return /* wgsl */ `
const AGENT_STATE_STRIDE: u32 = ${getCrowdAgentStateStride(destinationCount)}u;
${destinationSlot}const INVALID_AGENT: f32 = 0.0;
const MOVING_AGENT: f32 = 1.0;
const ARRIVED_AGENT: f32 = 2.0;
`;
}

export const CROWD_DIAGNOSTICS_WGSL = /* wgsl */ `
const PARAMETERS_VALID: u32 = 0u;
const INVALID_COUNT: u32 = 1u;
const ARRIVAL_COUNT: u32 = 2u;
const UNRESOLVED_COUNT: u32 = 3u;
const CANDIDATE_OVERFLOW: u32 = 4u;
const LIVE_COUNT: u32 = 5u;
const STEP_COUNT: u32 = 6u;
`;

export const CROWD_AFFINE_WGSL = /* wgsl */ `
fn rasterOrigin() -> vec2f {
  return vec2f(controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.originX}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.originY}u]);
}

fn signedCellSize() -> vec2f {
  return vec2f(controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.columnStep}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.rowStep}u]);
}

fn toLattice(position: vec2f) -> vec2f {
  return (position - rasterOrigin()) / signedCellSize();
}

fn toWorld(position: vec2f) -> vec2f {
  return fma(position, signedCellSize(), rasterOrigin());
}
`;

export const CROWD_CONTROLS_WGSL = /* wgsl */ `
${CROWD_AFFINE_WGSL}

struct CrowdControls {
  timeStep: f32,
  freeSpeed: f32,
  relaxationTime: f32,
  interactionRadius: f32,
  avoidanceStrength: f32,
  jamDensity: f32,
  arrivalTolerance: f32,
}

fn readControls() -> CrowdControls {
  return CrowdControls(
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.timeStep}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.freeSpeed}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.relaxationTime}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.interactionRadius}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.avoidanceStrength}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.jamDensity}u],
    controls[controlsOffset + ${CROWD_PARAMETER_SLOTS.arrivalTolerance}u]);
}
`;

export const CROWD_VALIDATE_CONTROLS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${CROWD_CONTROLS_WGSL}

fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

override EXPECTED_ORIGIN_X: f32;
override EXPECTED_ORIGIN_Y: f32;
override EXPECTED_COLUMN_STEP: f32;
override EXPECTED_ROW_STEP: f32;

fn validControls() -> bool {
  let minimumScale = ${getWGSLFloatLiteral(CROWD_MINIMUM_SCALE)};
  let maximumScale = ${getWGSLFloatLiteral(CROWD_MAXIMUM_SCALE)};
  let axes = signedCellSize();
  let spacing = abs(axes.x);
  let origin = rasterOrigin();
  if (!isFiniteValue(origin.x) || !isFiniteValue(origin.y) ||
      !isFiniteValue(axes.x) || !isFiniteValue(axes.y) ||
      any(origin != vec2f(EXPECTED_ORIGIN_X, EXPECTED_ORIGIN_Y)) ||
      any(axes != vec2f(EXPECTED_COLUMN_STEP, EXPECTED_ROW_STEP))) {
    return false;
  }
  let settings = readControls();
  return inRange(settings.timeStep, minimumScale, maximumScale) &&
    inRange(settings.freeSpeed, 0.0, maximumScale) &&
    inRange(settings.relaxationTime, minimumScale, maximumScale) &&
    inRange(settings.interactionRadius, 0.0, spacing) &&
    inRange(settings.avoidanceStrength, 0.0, maximumScale) &&
    inRange(settings.jamDensity, ${getWGSLFloatLiteral(CROWD_MINIMUM_JAM_DENSITY)},
      ${getWGSLFloatLiteral(CROWD_MAXIMUM_JAM_DENSITY)}) &&
    inRange(settings.arrivalTolerance, 0.0, spacing) &&
    (settings.freeSpeed / spacing) * settings.timeStep <=
      ${getWGSLFloatLiteral(CROWD_MAXIMUM_CELL_DISPLACEMENT)};
}
`;

export function getCrowdFieldWGSL(destinationCount: number, cellCount: number): string {
  const multipleDestinations = destinationCount > 1;
  const fieldAddressing = multipleDestinations
    ? /* wgsl */ `
const DESTINATION_FIELD_CELL_COUNT: u32 = ${cellCount}u;
// Each invocation selects its field before any lookup by steering or swept wall checks.
var<private> destinationFieldOffset: u32;
`
    : '';
  return /* wgsl */ `
${fieldAddressing}fn cellCost(cell: vec2i) -> f32 {
  if (!cellInBounds(cell)) {
    return -1.0;
  }
  return field[fieldOffset + ${multipleDestinations ? 'destinationFieldOffset + ' : ''}rasterIndex(cell)];
}
`;
}

export const CROWD_VECTOR_WGSL = /* wgsl */ `
fn getDirection(displacement: vec2f) -> vec2f {
  let greatest = max(abs(displacement.x), abs(displacement.y));
  if (greatest == 0.0) {
    return vec2f(0.0);
  }
  return normalize(displacement / greatest);
}

fn capSpeed(velocity: vec2f, maximumSpeed: f32) -> vec2f {
  let greatest = max(abs(velocity.x), abs(velocity.y));
  if (greatest == 0.0) {
    return vec2f(0.0);
  }
  let scaled = velocity / greatest;
  // Leave a few float32 ulps for norm and component rounding at the cap.
  let maximumComponent = (maximumSpeed / length(scaled)) * 0.99999976;
  if (greatest > maximumComponent) {
    return scaled * maximumComponent;
  }
  return velocity;
}
`;

export const CROWD_STEP_WGSL = /* wgsl */ `
const MAXIMUM_NEIGHBORS_PER_CELL: u32 = ${GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL}u;

fn downhillComponent(cost: f32, minusCost: f32, plusCost: f32) -> f32 {
  let minusFall = select(0.0, max(0.0, cost - minusCost), minusCost >= 0.0);
  let plusFall = select(0.0, max(0.0, cost - plusCost), plusCost >= 0.0);
  return select(-minusFall, plusFall, plusFall > minusFall);
}

fn getSteering(position: vec2f, goal: vec2f, cell: vec2i) -> vec2f {
  if (all(cell == vec2i(floor(goal)))) {
    return getDirection(goal - position);
  }
  let center = cellCost(cell);
  return getDirection(vec2f(
    downhillComponent(center, cellCost(cell - vec2i(1, 0)), cellCost(cell + vec2i(1, 0))),
    downhillComponent(center, cellCost(cell - vec2i(0, 1)), cellCost(cell + vec2i(0, 1)))));
}

fn getRepulsion(agent: u32, position: vec2f, cell: vec2i, radius: f32) -> vec2f {
  if (radius <= 0.0) {
    return vec2f(0.0);
  }
  var correction = vec2f(0.0);
  for (var rowDelta = -1; rowDelta <= 1; rowDelta += 1) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta += 1) {
      let neighborCell = cell + vec2i(columnDelta, rowDelta);
      if (!cellInBounds(neighborCell)) {
        continue;
      }
      let bucket = rasterIndex(neighborCell);
      let start = offsets[offsetsOffset + bucket];
      let available = offsets[offsetsOffset + bucket + 1u] - start;
      if (available > MAXIMUM_NEIGHBORS_PER_CELL) {
        atomicOr(&diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW], 1u);
      }
      let inspected = min(available, MAXIMUM_NEIGHBORS_PER_CELL);
      for (var slot = 0u; slot < MAXIMUM_NEIGHBORS_PER_CELL; slot += 1u) {
        if (slot >= inspected) {
          break;
        }
        let neighbor = sortedRows[sortedRowsOffset + start + slot];
        if (neighbor == agent) {
          continue;
        }
        let base = agentsInOffset + neighbor * AGENT_STATE_STRIDE;
        let separation = position - toLattice(vec2f(agentsIn[base], agentsIn[base + 1u]));
        let distance = length(separation);
        if (distance < radius) {
          // Give coincident pairs opposite deterministic directions, without dividing by zero.
          var direction = vec2f(select(1.0, -1.0, agent < neighbor), 0.0);
          if (distance > 0.0) {
            direction = separation / distance;
          }
          correction += direction * (1.0 - distance / radius);
        }
      }
    }
  }
  return correction;
}

struct WallContact {
  fraction: f32,
  blocked: vec2<bool>,
}

// A half-cell move crosses at most one face on each axis. Visit crossings in time order.
// A simultaneous crossing also requires both incident side cells to be open.
fn firstWallContact(start: vec2f, end: vec2f) -> WallContact {
  let startCell = vec2i(floor(start));
  let endCell = vec2i(floor(end));
  let difference = endCell - startCell;
  if (any(abs(difference) > vec2i(1))) {
    // A world float32 round trip can coarsen the proposed displacement near the precision limit.
    return WallContact(0.0, vec2<bool>(true));
  }
  let displacement = end - start;
  var columnTime = 2.0;
  var rowTime = 2.0;
  if (difference.x != 0) {
    let edge = f32(max(startCell.x, endCell.x));
    columnTime = clamp((edge - start.x) / displacement.x, 0.0, 1.0);
  }
  if (difference.y != 0) {
    let edge = f32(max(startCell.y, endCell.y));
    rowTime = clamp((edge - start.y) / displacement.y, 0.0, 1.0);
  }
  if (columnTime < rowTime) {
    if (cellCost(vec2i(endCell.x, startCell.y)) < 0.0) {
      return WallContact(columnTime, vec2<bool>(true, false));
    }
    if (rowTime <= 1.0 && cellCost(endCell) < 0.0) {
      return WallContact(rowTime, vec2<bool>(false, true));
    }
  } else if (rowTime < columnTime) {
    if (cellCost(vec2i(startCell.x, endCell.y)) < 0.0) {
      return WallContact(rowTime, vec2<bool>(false, true));
    }
    if (columnTime <= 1.0 && cellCost(endCell) < 0.0) {
      return WallContact(columnTime, vec2<bool>(true, false));
    }
  } else if (columnTime <= 1.0) {
    let blocked = vec2<bool>(
      cellCost(vec2i(endCell.x, startCell.y)) < 0.0,
      cellCost(vec2i(startCell.x, endCell.y)) < 0.0);
    if (any(blocked)) {
      return WallContact(columnTime, blocked);
    }
    if (cellCost(endCell) < 0.0) {
      let preferColumn = abs(displacement.x) >= abs(displacement.y);
      return WallContact(columnTime, vec2<bool>(!preferColumn, preferColumn));
    }
  }
  return WallContact(1.0, vec2<bool>(false));
}

fn reachableWorldPosition(worldStart: vec2f, start: vec2f, end: vec2f) -> vec2f {
  if (all(start == end)) {
    return worldStart;
  }
  let candidate = toWorld(end);
  if (!any(firstWallContact(start, toLattice(candidate)).blocked)) {
    return candidate;
  }
  // A rounded endpoint on a closed face is outside the open prefix. Search that prefix
  // at a fixed subcell resolution, retaining only a representable, reachable point.
  var lower = 0.0;
  var upper = 1.0;
  var best = worldStart;
  for (var refinement = 0u; refinement < 20u; refinement += 1u) {
    let middle = (lower + upper) * 0.5;
    let midpoint = toWorld(mix(start, end, middle));
    if (any(firstWallContact(start, toLattice(midpoint)).blocked)) {
      upper = middle;
    } else {
      lower = middle;
      best = midpoint;
    }
  }
  return best;
}

fn closestPointOnMove(position: vec2f, next: vec2f, goal: vec2f) -> vec2f {
  let displacement = next - position;
  let lengthSquared = dot(displacement, displacement);
  if (lengthSquared == 0.0) {
    return position;
  }
  let fraction = clamp(dot(goal - position, displacement) / lengthSquared, 0.0, 1.0);
  return position + fraction * displacement;
}

struct MotionLeg {
  position: vec2f,
  blocked: vec2<bool>,
  arrived: bool,
}

fn moveLeg(worldStart: vec2f, proposed: vec2f, goal: vec2f, tolerance: f32) -> MotionLeg {
  let start = toLattice(worldStart);
  let contact = firstWallContact(start, proposed);
  let prefix = start + contact.fraction * (proposed - start);
  let closest = closestPointOnMove(start, prefix, goal);
  if (length(closest - goal) <= tolerance) {
    let arrival = reachableWorldPosition(worldStart, start, closest);
    if (length(toLattice(arrival) - goal) <= tolerance) {
      return MotionLeg(arrival, contact.blocked, true);
    }
  }
  let position = reachableWorldPosition(worldStart, start, prefix);
  return MotionLeg(position, contact.blocked, length(toLattice(position) - goal) <= tolerance);
}

fn advanceAgent(agent: u32, inputBase: u32, outputBase: u32) {
  let worldPosition = vec2f(agentsIn[inputBase], agentsIn[inputBase + 1u]);
  let velocity = vec2f(agentsIn[inputBase + 2u], agentsIn[inputBase + 3u]);
  let goal = vec2f(agentsIn[inputBase + 4u], agentsIn[inputBase + 5u]);
  let mode = agentsIn[inputBase + 6u];
  var next = worldPosition;
  var nextVelocity = velocity;
  var nextMode = mode;
  if (mode == MOVING_AGENT) {
    let settings = readControls();
    let axes = signedCellSize();
    let cellSize = abs(axes.x);
    let position = toLattice(worldPosition);
    let cell = vec2i(floor(position));
    let bucket = rasterIndex(cell);
    // Counts are integer occupancy (unit fixed point), using all live rows, including this agent.
    let occupancy = offsets[offsetsOffset + bucket + 1u] - offsets[offsetsOffset + bucket];
    let density = f32(occupancy) / (cellSize * cellSize);
    let walkingSpeed = settings.freeSpeed * max(0.0, 1.0 - density / settings.jamDensity);
    var correction = vec2f(0.0);
    if (settings.avoidanceStrength > 0.0) {
      correction = getRepulsion(agent, position, cell, settings.interactionRadius / cellSize);
    }
    let desired = (getSteering(position, goal, cell) * walkingSpeed +
      correction * settings.avoidanceStrength) * sign(axes);
    let blend = min(1.0, settings.timeStep / settings.relaxationTime);
    let adapted = capSpeed(mix(velocity, desired, blend), settings.freeSpeed);
    let displacement = (adapted / axes) * settings.timeStep;
    let proposed = position + displacement;
    let tolerance = settings.arrivalTolerance / cellSize;
    var leg = moveLeg(worldPosition, proposed, goal, tolerance);
    var blocked = leg.blocked;
    if (any(blocked) && !all(blocked) && !leg.arrived) {
      let slideStart = toLattice(leg.position);
      let direction = sign(displacement);
      let forward = direction * max(vec2f(0.0), direction * (proposed - slideStart));
      let slideEnd = slideStart + select(forward, vec2f(0.0), blocked);
      leg = moveLeg(leg.position, slideEnd, goal, tolerance);
      blocked = vec2<bool>(blocked.x || leg.blocked.x, blocked.y || leg.blocked.y);
    }
    next = leg.position;
    if (leg.arrived) {
      nextVelocity = vec2f(0.0);
      nextMode = ARRIVED_AGENT;
      atomicSub(&diagnostics[diagnosticsOffset + LIVE_COUNT], 1u);
    } else {
      nextVelocity = select(adapted, vec2f(0.0), blocked);
    }
  }
  agentsOut[outputBase] = next.x;
  agentsOut[outputBase + 1u] = next.y;
  agentsOut[outputBase + 2u] = nextVelocity.x;
  agentsOut[outputBase + 3u] = nextVelocity.y;
  agentsOut[outputBase + 4u] = goal.x;
  agentsOut[outputBase + 5u] = goal.y;
  agentsOut[outputBase + 6u] = nextMode;
}
`;
