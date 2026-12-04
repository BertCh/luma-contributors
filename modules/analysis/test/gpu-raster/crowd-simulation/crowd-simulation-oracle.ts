// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCrowdSimulationParameterOptions} from '../../../src/raster-analysis/crowd-simulation/crowd-simulation-parameters';

type Point = readonly [number, number];
type Agent = {
  position: Point;
  velocity: Point;
  goal: Point;
  arrived: boolean;
  destinationRow: number;
};

export type CrowdFixture = {
  grid: GPURasterMetadata;
  navigation: readonly number[];
  destinations?: {count: number; agentDestinationRows: readonly number[]};
  passability: readonly number[];
  navigationValidity?: readonly number[];
  passabilityValidity?: readonly number[];
  positions: readonly Point[];
  velocities: readonly Point[];
  goals: readonly Point[];
  options: GPUCrowdSimulationParameterOptions;
  maximumSteps: number;
};

/** World-coordinate reference with float64 arithmetic and float32 position storage. */
export function simulateCrowdOnCPU(fixture: CrowdFixture) {
  const {grid, options, navigation, passability} = fixture;
  const {width, height} = grid;
  const cellCount = width * height;
  const [columnStep, , originX, , rowStep, originY] = grid.affine;
  const cellSize = Math.abs(columnStep);
  const area = cellSize ** 2;
  const pixelShift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
  const {timeStep, freeSpeed} = options;
  const interactionRadius = options.interactionRadius ?? cellSize;
  const avoidanceStrength = options.avoidanceStrength ?? freeSpeed;
  const arrivalTolerance = options.arrivalTolerance ?? cellSize / 4;
  const jamDensity = options.jamDensity ?? 4 / area;
  const adaptation = Math.min(1, timeStep / (options.relaxationTime ?? timeStep));
  // Split the packed inputs into ordinary per-destination rasters before stepping.
  const fields = Array.from({length: fixture.destinations?.count ?? 1}, (_, destinationRow) => {
    const start = destinationRow * cellCount;
    return navigation
      .slice(start, start + cellCount)
      .map((value, cell) =>
        Number.isFinite(value) &&
        value >= 0 &&
        passability[cell] !== 0 &&
        (fixture.navigationValidity?.[start + cell] ?? 1) !== 0 &&
        (fixture.passabilityValidity?.[cell] ?? 1) !== 0
          ? value
          : undefined
      );
  });
  const getCell = (position: Point): Point => [
    Math.floor((position[0] - originX) / columnStep + pixelShift),
    Math.floor((position[1] - originY) / rowStep + pixelShift)
  ];
  const getCost = (destinationRow: number, [column, row]: Point) => {
    return column >= 0 && column < width && row >= 0 && row < height
      ? fields[destinationRow]?.[row * width + column]
      : undefined;
  };
  const speedLimit = (velocity: Point): Point => {
    const largestComponent = Math.max(Math.abs(velocity[0]), Math.abs(velocity[1]));
    if (largestComponent === 0) return [0, 0];
    const direction = scale(velocity, 1 / largestComponent);
    // Include the GPU's four-unit float32 margin below 1 in the cap. Without it a
    // capped half-cell step can round onto a different side of a cell boundary.
    const cap = Math.fround((freeSpeed / Math.hypot(...direction)) * (1 - 2 ** -22));
    return largestComponent > cap ? scale(direction, cap) : velocity;
  };
  let agents = fixture.positions.map((position, index): Agent | undefined => {
    const goal = fixture.goals[index];
    const velocity = fixture.velocities[index];
    const destinationRow = fixture.destinations
      ? fixture.destinations.agentDestinationRows[index]
      : 0;
    if (
      ![...position, ...goal, ...velocity].every(Number.isFinite) ||
      getCost(destinationRow, getCell(position)) === undefined ||
      getCost(destinationRow, getCell(goal)) === undefined
    ) {
      return undefined;
    }
    const arrived = Math.hypot(...difference(goal, position)) <= arrivalTolerance;
    return {
      position,
      goal,
      arrived,
      velocity: arrived ? [0, 0] : speedLimit(velocity),
      destinationRow
    };
  });
  let candidateOverflow = 0;
  let stepCount = 0;

  function downhill(
    destinationRow: number,
    position: Point,
    goal: Point,
    [column, row]: Point
  ): Point {
    if (samePoint([column, row], getCell(goal))) return unit(difference(goal, position));
    const centerCost = getCost(destinationRow, [column, row])!;
    const bestFall = (minus: Point, plus: Point) => {
      const downhillNeighbors = [minus, plus]
        .map((cell, index) => ({
          sign: index === 0 ? -1 : 1,
          fall: centerCost - (getCost(destinationRow, cell) ?? centerCost)
        }))
        .filter(neighbor => neighbor.fall > 0);
      downhillNeighbors.sort(
        (first, second) => second.fall - first.fall || first.sign - second.sign
      );
      const best = downhillNeighbors[0];
      return best ? best.sign * best.fall : 0;
    };
    return unit([
      Math.sign(columnStep) * bestFall([column - 1, row], [column + 1, row]),
      Math.sign(rowStep) * bestFall([column, row - 1], [column, row + 1])
    ]);
  }

  type Axes = [boolean, boolean];
  function walkSegment(
    destinationRow: number,
    start: Point,
    end: Point
  ): {fraction: number; blocked: Axes} {
    const firstCell = getCell(start);
    const lastCell = getCell(end);
    const movement = difference(end, start);
    const origin = [originX, originY];
    const spacing = [columnStep, rowStep];
    const current: [number, number] = [...firstCell];
    const events = ([0, 1] as const)
      .flatMap(axis => {
        const delta = lastCell[axis] - firstCell[axis];
        if (!delta) return [];
        const edge =
          origin[axis] + (Math.max(firstCell[axis], lastCell[axis]) - pixelShift) * spacing[axis];
        return [{axis, delta, time: (edge - start[axis]) / movement[axis]}];
      })
      .sort((first, second) => first.time - second.time);
    if (events.length === 2 && events[0].time === events[1].time) {
      const blocked: Axes = [
        getCost(destinationRow, [lastCell[0], firstCell[1]]) === undefined,
        getCost(destinationRow, [firstCell[0], lastCell[1]]) === undefined
      ];
      if (blocked.some(Boolean)) return {fraction: events[0].time, blocked};
      if (getCost(destinationRow, lastCell) === undefined) {
        const preferColumn = Math.abs(movement[0]) >= Math.abs(movement[1]);
        return {fraction: events[0].time, blocked: [!preferColumn, preferColumn]};
      }
    }
    for (const event of events) {
      current[event.axis] += event.delta;
      if (getCost(destinationRow, current) === undefined) {
        return {fraction: event.time, blocked: [event.axis === 0, event.axis === 1]};
      }
    }
    return {fraction: 1, blocked: [false, false]};
  }

  function roundWithinPath(destinationRow: number, start: Point, end: Point): Point {
    const round = (point: Point): Point => [Math.fround(point[0]), Math.fround(point[1])];
    const candidate = round(end);
    if (!walkSegment(destinationRow, start, candidate).blocked.some(Boolean)) return candidate;
    // Restrict the returned float32 sample to the open segment. Search in world coordinates.
    let reachable = start;
    let closed = end;
    for (let refinement = 0; refinement < 24; refinement++) {
      const midpoint = scale(plus(reachable, closed), 0.5);
      if (walkSegment(destinationRow, start, round(midpoint)).blocked.some(Boolean)) {
        closed = midpoint;
      } else {
        reachable = midpoint;
      }
    }
    return round(reachable);
  }

  function moveLeg(destinationRow: number, position: Point, proposed: Point, goal: Point) {
    const {fraction, blocked} = walkSegment(destinationRow, position, proposed);
    const segment = scale(difference(proposed, position), fraction);
    const length = Math.hypot(...segment);
    const direction = unit(segment);
    const goalOffset = difference(goal, position);
    const projection = goalOffset[0] * direction[0] + goalOffset[1] * direction[1];
    const closest = plus(position, scale(direction, Math.min(length, Math.max(0, projection))));
    if (Math.hypot(...difference(goal, closest)) <= arrivalTolerance) {
      const arrival = roundWithinPath(destinationRow, position, closest);
      if (Math.hypot(...difference(goal, arrival)) <= arrivalTolerance) {
        return {position: arrival, arrived: true, blocked};
      }
    }
    const next = roundWithinPath(destinationRow, position, plus(position, segment));
    return {
      position: next,
      arrived: Math.hypot(...difference(goal, next)) <= arrivalTolerance,
      blocked
    };
  }

  for (let step = 0; step < fixture.maximumSteps; step++) {
    if (!agents.some(agent => agent && !agent.arrived)) break;
    stepCount++;
    const cells = agents.map(agent =>
      agent && !agent.arrived ? getCell(agent.position) : undefined
    );
    agents = agents.map((agent, index) => {
      if (!agent || agent.arrived) return agent;
      const {position, goal, velocity, destinationRow} = agent;
      const cell = cells[index]!;
      const occupancy = cells.filter(other => other && samePoint(other, cell)).length;
      const preferredSpeed = freeSpeed * Math.max(0, 1 - occupancy / (area * jamDensity));
      let desired = scale(downhill(destinationRow, position, goal, cell), preferredSpeed);

      if (interactionRadius > 0 && avoidanceStrength > 0) {
        // No hash, prefix offsets or sort in the spatial lookup. A stable row filter represents
        // the contract's first 32 IDs in each occupied neighbor cell.
        const candidates = cells.flatMap((other, row) =>
          other && Math.max(Math.abs(other[0] - cell[0]), Math.abs(other[1] - cell[1])) <= 1
            ? [{row, bucket: other[1] * width + other[0]}]
            : []
        );
        const byCell = new Map<number, number[]>();
        for (const candidate of candidates) {
          const rows = byCell.get(candidate.bucket) ?? [];
          rows.push(candidate.row);
          byCell.set(candidate.bucket, rows);
        }
        for (const rows of byCell.values()) {
          if (rows.length > 32) candidateOverflow = 1;
          for (const row of rows.slice(0, 32)) {
            if (row === index) continue;
            const separation = difference(position, agents[row]!.position);
            const distance = Math.hypot(...separation);
            if (distance >= interactionRadius) continue;
            const separationDirection: Point =
              distance > 0 ? unit(separation) : [(index < row ? -1 : 1) * Math.sign(columnStep), 0];
            desired = plus(
              desired,
              scale(separationDirection, avoidanceStrength * (1 - distance / interactionRadius))
            );
          }
        }
      }
      const adapted = speedLimit(plus(scale(velocity, 1 - adaptation), scale(desired, adaptation)));
      const proposed = plus(position, scale(adapted, timeStep));
      let leg = moveLeg(destinationRow, position, proposed, goal);
      let {blocked} = leg;
      if (!leg.arrived && blocked[0] !== blocked[1]) {
        const slide = ([0, 1] as const).map(axis => {
          const canContinue = (proposed[axis] - leg.position[axis]) * adapted[axis] > 0;
          return !blocked[axis] && canContinue ? proposed[axis] : leg.position[axis];
        });
        leg = moveLeg(destinationRow, leg.position, [slide[0], slide[1]], goal);
        blocked = [blocked[0] || leg.blocked[0], blocked[1] || leg.blocked[1]];
      }
      return {
        position: leg.position,
        velocity: leg.arrived ? [0, 0] : [blocked[0] ? 0 : adapted[0], blocked[1] ? 0 : adapted[1]],
        goal,
        destinationRow,
        arrived: leg.arrived
      } satisfies Agent;
    });
  }

  const open = passability.map((_, cell) => fields.some(field => field[cell] !== undefined));
  const density = open.map(value => (value ? 0 : NaN));
  for (const agent of agents) {
    if (!agent || agent.arrived) continue;
    const [column, row] = getCell(agent.position);
    density[row * width + column] += 1;
  }
  const invalidCount = agents.filter(agent => !agent).length;
  const arrivalCount = agents.filter(agent => agent?.arrived).length;
  return {
    positions: agents.flatMap(agent => agent?.position ?? [NaN, NaN]),
    velocities: agents.flatMap(agent => agent?.velocity ?? [NaN, NaN]),
    validity: agents.map(agent => Number(Boolean(agent))),
    arrived: agents.map(agent => Number(agent?.arrived === true)),
    density: density.map(count => count / area),
    densityValidity: open.map(Number),
    arrivalCount,
    stepCount,
    invalidCount,
    unresolvedCount: agents.length - invalidCount - arrivalCount,
    candidateOverflow,
    complete: Number(invalidCount === 0 && candidateOverflow === 0),
    approximation: 1
  };
}

function plus(first: Point, second: Point): Point {
  return [first[0] + second[0], first[1] + second[1]];
}

function difference(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1]];
}

function scale(point: Point, multiplier: number): Point {
  return [point[0] * multiplier, point[1] * multiplier];
}

function unit(point: Point): Point {
  const length = Math.hypot(...point);
  return length === 0 ? [0, 0] : scale(point, 1 / length);
}

function samePoint(first: Point, second: Point): boolean {
  return first[0] === second[0] && first[1] === second[1];
}
