// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Test-only GPU baseline from 98487ab5c8fd503a2815652c380a119a09c6d390, before GN-SIM-04.
// The contributor's original node builder and shader bodies run on the same device as the
// current contributor. Imports, the fixture's input type, and the exported name are adapted.
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUGridIndex} from '@luma.gl/graph/gpu-geospatial';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {validateRequirement} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import type {GPUCrowdSimulationProps} from '../../../src/raster-analysis/crowd-simulation/gpu-crowd-simulation';

type PreDestinationCrowdSimulationProps = Omit<GPUCrowdSimulationProps, 'navigation'> & {
  navigation: GPURasterBufferBand<'float32'>;
};
type CrowdGridAffine = readonly [number, number, number, number];

// Historical values embedded in the WGSL for this baseline.
const CROWD_MAXIMUM_CELL_DISPLACEMENT = 0.5;
const CROWD_MAXIMUM_JAM_DENSITY = 2 ** 45;
const CROWD_MAXIMUM_SCALE = 2 ** 20;
const CROWD_MINIMUM_JAM_DENSITY = 2 ** -60;
const CROWD_MINIMUM_SCALE = 2 ** -12;
const GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL = 32;
const CROWD_PARAMETER_SLOTS = {
  originX: 0,
  originY: 1,
  columnStep: 2,
  rowStep: 3,
  timeStep: 4,
  freeSpeed: 5,
  relaxationTime: 6,
  interactionRadius: 7,
  avoidanceStrength: 8,
  jamDensity: 9,
  arrivalTolerance: 10
} as const;

/** Scalars per packed agent: world position.xy, world velocity.xy, lattice goal.xy, and mode. */
const CROWD_AGENT_STATE_STRIDE = 7;
const CROWD_DIAGNOSTIC_LENGTH = 7;

function getCrowdGridWGSL(width: number, height: number): string {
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

const CROWD_STATE_WGSL = /* wgsl */ `
const AGENT_STATE_STRIDE: u32 = ${CROWD_AGENT_STATE_STRIDE}u;
const INVALID_AGENT: f32 = 0.0;
const MOVING_AGENT: f32 = 1.0;
const ARRIVED_AGENT: f32 = 2.0;
`;

const CROWD_DIAGNOSTICS_WGSL = /* wgsl */ `
const PARAMETERS_VALID: u32 = 0u;
const INVALID_COUNT: u32 = 1u;
const ARRIVAL_COUNT: u32 = 2u;
const UNRESOLVED_COUNT: u32 = 3u;
const CANDIDATE_OVERFLOW: u32 = 4u;
const LIVE_COUNT: u32 = 5u;
const STEP_COUNT: u32 = 6u;
`;

const CROWD_AFFINE_WGSL = /* wgsl */ `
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

const CROWD_CONTROLS_WGSL = /* wgsl */ `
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

const CROWD_VALIDATE_CONTROLS_WGSL = /* wgsl */ `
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

const CROWD_FIELD_WGSL = /* wgsl */ `
fn cellCost(cell: vec2i) -> f32 {
  if (!cellInBounds(cell)) {
    return -1.0;
  }
  return field[fieldOffset + rasterIndex(cell)];
}
`;

const CROWD_VECTOR_WGSL = /* wgsl */ `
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

const CROWD_STEP_WGSL = /* wgsl */ `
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

const OPERATION = 'GPUCrowdSimulation';

export function getPreDestinationCrowdSimulationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PreDestinationCrowdSimulationProps,
  affine: CrowdGridAffine
): readonly GPUCommandNode<Parameters>[] {
  const {grid, positions, velocities, goals, navigation, passability, parameters, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const agentCount = positions.length;
  const hasSteps = agentCount > 0 && props.maximumSteps > 0;
  const field = createTransientView(graph, `${id}-field`, 'float32', cellCount);
  const occupancy = createTransientView(graph, `${id}-occupancy`, 'uint32', cellCount);
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    CROWD_DIAGNOSTIC_LENGTH
  );
  const controlsBinding: WGSLKernelBinding = {
    name: 'controls',
    view: parameters,
    type: 'f32',
    access: 'read'
  };
  const fieldBinding: WGSLKernelBinding = {name: 'field', view: field, type: 'f32', access: 'read'};
  const diagnosticsBinding: WGSLKernelBinding = {
    name: 'diagnostics',
    view: diagnostics,
    type: 'u32',
    access: 'read'
  };
  const atomicDiagnosticsBinding: WGSLKernelBinding = {
    ...diagnosticsBinding,
    type: 'atomic<u32>',
    access: 'read_write'
  };
  const gridWGSL = getCrowdGridWGSL(width, height);
  const rasterBindings: WGSLKernelBinding[] = [
    {name: 'costs', view: navigation.storage.values, type: 'f32', access: 'read'},
    {name: 'openCells', view: passability.storage.values, type: 'u32', access: 'read'},
    {...fieldBinding, access: 'read_write'}
  ];
  if (navigation.validity) {
    rasterBindings.push({
      name: 'costValidity',
      view: navigation.validity,
      type: 'u32',
      access: 'read'
    });
  }
  if (passability.validity) {
    rasterBindings.push({
      name: 'wallValidity',
      view: passability.validity,
      type: 'u32',
      access: 'read'
    });
  }
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-begin`,
      operation: OPERATION,
      variant: 'begin',
      bindings: [controlsBinding, {...diagnosticsBinding, access: 'read_write'}],
      invocationCount: 1,
      declarations: `${CROWD_DIAGNOSTICS_WGSL}${CROWD_VALIDATE_CONTROLS_WGSL}`,
      constants: {
        EXPECTED_ORIGIN_X: affine[0],
        EXPECTED_ORIGIN_Y: affine[1],
        EXPECTED_COLUMN_STEP: affine[2],
        EXPECTED_ROW_STEP: affine[3]
      },
      body: /* wgsl */ `
  let valid = validControls();
  diagnostics[diagnosticsOffset + PARAMETERS_VALID] = select(0u, 1u, valid);
  diagnostics[diagnosticsOffset + INVALID_COUNT] = 0u;
  diagnostics[diagnosticsOffset + ARRIVAL_COUNT] = 0u;
  diagnostics[diagnosticsOffset + UNRESOLVED_COUNT] = 0u;
  diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW] = 0u;
  diagnostics[diagnosticsOffset + LIVE_COUNT] = 0u;
  diagnostics[diagnosticsOffset + STEP_COUNT] = 0u;
  `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-field`,
      operation: OPERATION,
      variant: 'field',
      bindings: rasterBindings,
      invocationCount: cellCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  let cost = costs[costsOffset + index];
  let isOpen = openCells[openCellsOffset + index] != 0u &&
    ${navigation.validity ? 'costValidity[costValidityOffset + index] != 0u &&' : ''}
    ${passability.validity ? 'wallValidity[wallValidityOffset + index] != 0u &&' : ''}
    isFiniteValue(cost) && cost >= 0.0;
  field[fieldOffset + index] = select(-1.0, cost, isOpen);
  `
    }),
    createFillNode(graph, {
      id: `${id}-clear-occupancy`,
      operation: OPERATION,
      view: occupancy,
      type: 'u32',
      value: '0u'
    })
  ];

  if (agentCount > 0) {
    const first = createTransientView(
      graph,
      `${id}-agent-a`,
      'float32',
      agentCount * CROWD_AGENT_STATE_STRIDE
    );
    const alternate = hasSteps
      ? createTransientView(
          graph,
          `${id}-agent-b`,
          'float32',
          agentCount * CROWD_AGENT_STATE_STRIDE
        )
      : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-initial-agents`,
        operation: OPERATION,
        variant: 'initial-agents',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'velocities', view: velocities, type: 'f32', access: 'read'},
          {name: 'goals', view: goals, type: 'f32', access: 'read'},
          {name: 'agents', view: first, type: 'f32', access: 'read_write'},
          controlsBinding,
          fieldBinding,
          atomicDiagnosticsBinding
        ],
        invocationCount: agentCount,
        declarations: `
${gridWGSL}${CROWD_STATE_WGSL}${CROWD_DIAGNOSTICS_WGSL}${CROWD_FIELD_WGSL}
${CROWD_CONTROLS_WGSL}${CROWD_VECTOR_WGSL}${IS_FINITE_VALUE_WGSL}
`,
        body: /* wgsl */ `
  var position = vec2f(0.0);
  var velocity = vec2f(0.0);
  var goal = vec2f(0.0);
  var mode = INVALID_AGENT;
  if (atomicLoad(&diagnostics[diagnosticsOffset + PARAMETERS_VALID]) != 0u) {
    let row = index * 2u;
    let worldPosition = vec2f(positions[positionsOffset + row], positions[positionsOffset + row + 1u]);
    let worldGoal = vec2f(goals[goalsOffset + row], goals[goalsOffset + row + 1u]);
    let worldVelocity = vec2f(velocities[velocitiesOffset + row], velocities[velocitiesOffset + row + 1u]);
    if (isFiniteValue(worldPosition.x) && isFiniteValue(worldPosition.y) &&
        isFiniteValue(worldGoal.x) && isFiniteValue(worldGoal.y) &&
        isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y)) {
      let initial = toLattice(worldPosition);
      let destination = toLattice(worldGoal);
      if (inBounds(initial) && inBounds(destination) &&
          cellCost(vec2i(floor(initial))) >= 0.0 && cellCost(vec2i(floor(destination))) >= 0.0) {
        let settings = readControls();
        position = worldPosition;
        goal = destination;
        mode = ARRIVED_AGENT;
        if (length(initial - destination) > settings.arrivalTolerance / abs(signedCellSize().x)) {
          mode = MOVING_AGENT;
          velocity = capSpeed(worldVelocity, settings.freeSpeed);
          atomicAdd(&diagnostics[diagnosticsOffset + LIVE_COUNT], 1u);
        }
      }
    }
  }
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  agents[base] = position.x;
  agents[base + 1u] = position.y;
  agents[base + 2u] = velocity.x;
  agents[base + 3u] = velocity.y;
  agents[base + 4u] = goal.x;
  agents[base + 5u] = goal.y;
  agents[base + 6u] = mode;
  `
      })
    );

    if (alternate) {
      const gridPositions = createTransientView(
        graph,
        `${id}-grid-positions`,
        'float32x2',
        agentCount
      );
      const offsets = createTransientView(graph, `${id}-grid-offsets`, 'uint32', cellCount + 1);
      const objectIds = createTransientView(graph, `${id}-grid-ids`, 'uint32', agentCount);
      const indexCount = createTransientView(graph, `${id}-grid-count`, 'uint32', 1);
      const indexOverflow = createTransientView(graph, `${id}-grid-overflow`, 'uint32', 1);
      const sortedRows = createTransientView(
        graph,
        `${id}-ordered-neighbors`,
        'uint32',
        agentCount
      );
      for (let step = 0; step < props.maximumSteps; ++step) {
        const stepId = `${id}-step-${step}`;
        // The index has one slot per input row. It cannot drop an accepted row.
        const indexNodes = new GPUGridIndex({
          id: `${stepId}-grid`,
          positions: gridPositions,
          gridSize: [width, height],
          bounds: [0, 0, width, height],
          cellOffsets: offsets,
          objectIds,
          count: indexCount,
          overflow: indexOverflow
        }).getCommandNodes(graph);
        // The published packed index and scan report the exact workgroup total for each
        // single-dispatch node. These bounded inputs use only the X axis on core WebGPU.
        const indexDispatches = indexNodes.map(node => {
          const workgroups = node.workload?.maximumWorkgroupCount;
          validateRequirement(
            id,
            node.type === 'compute' &&
              node.condition === undefined &&
              node.workload?.commandCount === 1 &&
              workgroups != null &&
              Number.isInteger(workgroups) &&
              workgroups >= 1 &&
              workgroups <= graph.device.limits.maxComputeWorkgroupsPerDimension,
            `grid step requires a one-dimensional dispatch count for ${node.id}`
          );
          // The shared layout helper requires a power-of-two workgroup size of at least two.
          return {node, shape: [workgroups * 2, 2] as const};
        });
        const gate = createWGSLDispatchGate(graph, {
          id: `${stepId}-gate`,
          operation: OPERATION,
          shapes: [[agentCount], ...indexDispatches.map(({shape}) => shape)]
        });
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-gate-update`,
            operation: OPERATION,
            variant: 'step-gate',
            bindings: [{...diagnosticsBinding, access: 'read_write'}, gate.binding],
            invocationCount: 1,
            declarations: CROWD_DIAGNOSTICS_WGSL,
            body: /* wgsl */ `
  let runStep = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u &&
    diagnostics[diagnosticsOffset + LIVE_COUNT] != 0u;
  ${gate.armWGSL}
  if (runStep) {
    diagnostics[diagnosticsOffset + STEP_COUNT] += 1u;
  } else {
    ${gate.disarmWGSL}
  }
  `
          })
        );
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-index-positions`,
            operation: OPERATION,
            variant: 'index-positions',
            bindings: [
              {name: 'agents', view: first, type: 'f32', access: 'read'},
              {name: 'gridPositions', view: gridPositions, type: 'f32', access: 'read_write'},
              {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read_write'},
              controlsBinding
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `${CROWD_STATE_WGSL}${CROWD_AFFINE_WGSL}`,
            body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  var position = vec2f(-1.0);
  if (agents[base + 6u] == MOVING_AGENT) {
    // Bin exact raster membership through the cell center, away from grid-index roundoff at edges.
    position = floor(toLattice(vec2f(agents[base], agents[base + 1u]))) + vec2f(0.5);
  }
  gridPositions[gridPositionsOffset + index * 2u] = position.x;
  gridPositions[gridPositionsOffset + index * 2u + 1u] = position.y;
  sortedRows[sortedRowsOffset + index] = 0xffffffffu;
  `
          })
        );
        for (const [nodeIndex, {node}] of indexDispatches.entries()) {
          const indirect = gate.getGate(nodeIndex + 1);
          nodes.push({
            ...node,
            condition: indirect.condition,
            resources: [...(node.resources ?? []), ...indirect.extraResources]
          });
        }
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-order-neighbors`,
            operation: OPERATION,
            variant: 'order-neighbors',
            bindings: [
              {name: 'objectIds', view: objectIds, type: 'u32', access: 'read'},
              {name: 'indexCount', view: indexCount, type: 'u32', access: 'read'},
              {name: 'gridPositions', view: gridPositions, type: 'f32', access: 'read'},
              {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
              {name: 'sortedRows', view: sortedRows, type: 'atomic<u32>', access: 'read_write'}
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `${gridWGSL}
const CAPACITY: u32 = ${GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL}u;`,
            body: /* wgsl */ `
  if (index >= indexCount[indexCountOffset]) {
    return;
  }
  var row = objectIds[objectIdsOffset + index];
  let positionRow = gridPositionsOffset + row * 2u;
  // Indexed positions sit at nonnegative cell centers. Truncation recovers the cell.
  let cellCenter = vec2f(gridPositions[positionRow], gridPositions[positionRow + 1u]);
  let bucket = rasterIndex(vec2i(cellCenter));
  let firstSlot = offsets[offsetsOffset + bucket];
  let available = offsets[offsetsOffset + bucket + 1u] - firstSlot;
  // Each slot retains the minimum row it received. Only the larger row proceeds to the
  // next slot, so the first min(available, CAPACITY) rows are stable under any interleaving.
  for (var slot = 0u; slot < CAPACITY; slot += 1u) {
    if (slot >= available || row == 0xffffffffu) {
      break;
    }
    let previous = atomicMin(&sortedRows[sortedRowsOffset + firstSlot + slot], row);
    row = max(row, previous);
  }
  `
          }),
          createWGSLKernelNode(graph, {
            id: `${stepId}-advance`,
            operation: OPERATION,
            variant: 'advance',
            bindings: [
              {name: 'agentsIn', view: first, type: 'f32', access: 'read'},
              {name: 'agentsOut', view: alternate, type: 'f32', access: 'read_write'},
              {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
              {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read'},
              fieldBinding,
              controlsBinding,
              atomicDiagnosticsBinding
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `
${gridWGSL}${CROWD_STATE_WGSL}${CROWD_DIAGNOSTICS_WGSL}${CROWD_FIELD_WGSL}
${CROWD_CONTROLS_WGSL}${CROWD_VECTOR_WGSL}${CROWD_STEP_WGSL}
`,
            body: /* wgsl */ `
  let row = index * AGENT_STATE_STRIDE;
  advanceAgent(index, agentsInOffset + row, agentsOutOffset + row);
  `
          }),
          createWGSLKernelNode(graph, {
            id: `${stepId}-commit`,
            operation: OPERATION,
            variant: 'commit-agents',
            bindings: [
              {name: 'nextAgents', view: alternate, type: 'f32', access: 'read'},
              {name: 'agents', view: first, type: 'f32', access: 'read_write'}
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: CROWD_STATE_WGSL,
            body: /* wgsl */ `
  let row = index * AGENT_STATE_STRIDE;
  for (var component = 0u; component < AGENT_STATE_STRIDE; component += 1u) {
    agents[agentsOffset + row + component] = nextAgents[nextAgentsOffset + row + component];
  }
  `
          })
        );
      }
    }

    const finalAgents: WGSLKernelBinding = {
      name: 'agents',
      view: first,
      type: 'f32',
      access: 'read'
    };
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-count`,
        operation: OPERATION,
        variant: 'count',
        bindings: [
          finalAgents,
          atomicDiagnosticsBinding,
          controlsBinding,
          {name: 'occupancy', view: occupancy, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: agentCount,
        declarations: `${gridWGSL}${CROWD_STATE_WGSL}${CROWD_DIAGNOSTICS_WGSL}${CROWD_AFFINE_WGSL}`,
        body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  if (mode == MOVING_AGENT) {
    let cell = vec2i(floor(toLattice(vec2f(agents[base], agents[base + 1u]))));
    atomicAdd(&occupancy[occupancyOffset + rasterIndex(cell)], 1u);
    atomicAdd(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT], 1u);
  } else if (mode == ARRIVED_AGENT) {
    atomicAdd(&diagnostics[diagnosticsOffset + ARRIVAL_COUNT], 1u);
  } else {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  }
  `
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-agents`,
        operation: OPERATION,
        variant: 'publish-agents',
        bindings: [
          finalAgents,
          {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'},
          {name: 'velocities', view: output.velocities, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'arrived', view: output.arrived, type: 'u32', access: 'read_write'}
        ],
        invocationCount: agentCount,
        declarations: `${CROWD_STATE_WGSL}${GET_NAN_WGSL}`,
        body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  var position = vec2f(getNaN());
  var velocity = vec2f(getNaN());
  if (mode != INVALID_AGENT) {
    position = vec2f(agents[base], agents[base + 1u]);
    velocity = vec2f(agents[base + 2u], agents[base + 3u]);
  }
  let row = index * 2u;
  positions[positionsOffset + row] = position.x;
  positions[positionsOffset + row + 1u] = position.y;
  velocities[velocitiesOffset + row] = velocity.x;
  velocities[velocitiesOffset + row + 1u] = velocity.y;
  validity[validityOffset + index] = select(0u, 1u, mode != INVALID_AGENT);
  arrived[arrivedOffset + index] = select(0u, 1u, mode == ARRIVED_AGENT);
  `
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-density`,
      operation: OPERATION,
      variant: 'publish-density',
      bindings: [
        controlsBinding,
        fieldBinding,
        diagnosticsBinding,
        {name: 'occupancy', view: occupancy, type: 'u32', access: 'read'},
        {name: 'density', view: output.density.values, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.density.validity, type: 'u32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: `${CROWD_AFFINE_WGSL}${CROWD_DIAGNOSTICS_WGSL}${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  var value = getNaN();
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u && field[fieldOffset + index] >= 0.0;
  if (valid) {
    let spacing = abs(signedCellSize().x);
    value = f32(occupancy[occupancyOffset + index]) / (spacing * spacing);
  }
  density[densityOffset + index] = value;
  validity[validityOffset + index] = select(0u, 1u, valid);
  `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'publish-status',
      bindings: [
        diagnosticsBinding,
        {name: 'arrivalCount', view: output.arrivalCount, type: 'u32', access: 'read_write'},
        {name: 'stepCount', view: output.status.stepCount, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'},
        {
          name: 'unresolvedCount',
          view: output.status.unresolvedCount,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'candidateOverflow',
          view: output.status.candidateOverflow,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      declarations: CROWD_DIAGNOSTICS_WGSL,
      body: /* wgsl */ `
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u;
  let invalid = diagnostics[diagnosticsOffset + INVALID_COUNT];
  let overflow = diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW];
  arrivalCount[arrivalCountOffset] = diagnostics[diagnosticsOffset + ARRIVAL_COUNT];
  stepCount[stepCountOffset] = diagnostics[diagnosticsOffset + STEP_COUNT];
  invalidCount[invalidCountOffset] = invalid;
  unresolvedCount[unresolvedCountOffset] = diagnostics[diagnosticsOffset + UNRESOLVED_COUNT];
  candidateOverflow[candidateOverflowOffset] = overflow;
  complete[completeOffset] = select(0u, 1u, valid && invalid == 0u && overflow == 0u);
  approximation[approximationOffset] = select(0u, 1u, valid);
  `
    })
  );
  return nodes;
}
