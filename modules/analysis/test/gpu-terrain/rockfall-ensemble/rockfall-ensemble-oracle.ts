// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

type Vector = readonly [number, number, number];

export type RockfallReferenceSample = {
  position: Vector;
  velocity: Vector;
  spin?: Vector;
  supportedRest?: boolean;
};

export function getRockfallReferenceWorldPosition(
  grid: GPURasterMetadata,
  column: number,
  row: number,
  height = 0
): Vector {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const registration = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  return [
    originX + columnX * (column + registration) + rowX * (row + registration),
    originY + columnY * (column + registration) + rowY * (row + registration),
    height
  ];
}

/** The analytic solution for constant velocity over a no-gravity, drag-free airborne interval. */
export function getBallisticRockfallSamples(
  start: Vector,
  velocity: Vector,
  timeStep: number,
  maximumIterations: number
): RockfallReferenceSample[] {
  return Array.from({length: maximumIterations + 1}, (_, step) => ({
    position: [
      start[0] + step * timeStep * velocity[0],
      start[1] + step * timeStep * velocity[1],
      start[2] + step * timeStep * velocity[2]
    ],
    velocity
  }));
}

function getTriangularFaces(
  grid: GPURasterMetadata,
  validity: readonly number[],
  heights: readonly number[]
) {
  // Each face closes over the barycentric coordinates of three valid vertices.
  const faces: ((column: number, row: number) => number)[] = [];
  for (let row = 0; row + 1 < grid.height; row++) {
    for (let column = 0; column + 1 < grid.width; column++) {
      const first = row * grid.width + column;
      const last = first + grid.width + 1;
      for (const [middle, columnSide] of [
        [first + 1, true],
        [first + grid.width, false]
      ] as const) {
        if (!(validity[first] && validity[middle] && validity[last])) continue;
        faces.push((atColumn, atRow) => {
          const horizontal = atColumn - column;
          const vertical = atRow - row;
          const weights = columnSide
            ? [1 - horizontal, horizontal - vertical, vertical]
            : [1 - vertical, vertical - horizontal, horizontal];
          if (weights.some(weight => weight < -1e-9)) return NaN;
          return (
            heights[first] * weights[0] + heights[middle] * weights[1] + heights[last] * weights[2]
          );
        });
      }
    }
  }
  return faces;
}

function getCrossings(start: Vector, finish: Vector, grid: GPURasterMetadata): number[] {
  // Enumerate intersections with all 3 families of supporting lines, then sort in Float64.
  // This deliberately does not share the production DDA or use a visitation bitmap.
  const crossings = new Set([0, 1]);
  const intersect = (first: number, last: number, line: number) => {
    const time = (line - first) / (last - first);
    if (time > 0 && time < 1) crossings.add(time);
  };
  for (let line = 0; line < grid.width; line += 0.5) intersect(start[0], finish[0], line);
  for (let line = 0; line < grid.height; line += 0.5) intersect(start[1], finish[1], line);
  for (let line = -grid.width; line < grid.height; line++) {
    intersect(start[1] - start[0], finish[1] - finish[0], line);
  }
  return [...crossings].sort((first, second) => first - second);
}

/** Small Float64 oracle over independently prescribed paths and optional physical rest events. */
export function computeRockfallRasterReference(
  grid: GPURasterMetadata,
  validity: readonly number[],
  trajectories: readonly (readonly RockfallReferenceSample[])[],
  maximumIterations: number,
  mass: number,
  radius: number,
  heights = validity.map(() => 0)
) {
  const cellCount = grid.width * grid.height;
  const reachCount = Array<number>(cellCount).fill(0);
  const passageCounts = Array<number>(cellCount).fill(0);
  const stoppingCounts = Array<number>(cellCount).fill(0);
  const maximumKineticEnergy = validity.map(value => (value ? 0 : NaN));
  const faces = getTriangularFaces(grid, validity, heights);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const [anchorX, anchorY] = getRockfallReferenceWorldPosition(grid, 0, 0);
  const cross = columnX * rowY - columnY * rowX;
  const toGrid = ([positionX, positionY, height]: Vector): Vector => {
    const relativeX = positionX - anchorX;
    const relativeY = positionY - anchorY;
    return [
      (relativeX * rowY - relativeY * rowX) / cross,
      (columnX * relativeY - columnY * relativeX) / cross,
      height
    ];
  };
  let iterationCount = 0;
  let activeCount = 0;
  let terminalUnresolved = 0;
  let invalidCount = 0;
  for (const trajectory of trajectories) {
    let outcome = 'running';
    let previousCell = -1;
    let previousPosition: Vector | undefined;
    let previousEnergy = 0;
    const entered = new Set<number>();
    for (const [step, frame] of trajectory.slice(0, maximumIterations + 1).entries()) {
      iterationCount = Math.max(iterationCount, step);
      const position = toGrid(frame.position);
      const energy =
        mass *
        (Math.hypot(...frame.velocity) ** 2 / 2 +
          (Math.hypot(...(frame.spin ?? [0, 0, 0])) * radius) ** 2 / 5);
      if (![...position, energy].every(Number.isFinite)) {
        invalidCount++;
        outcome = 'unresolved';
        break;
      }

      const first = previousPosition ?? position;
      const firstEnergy = previousPosition ? previousEnergy : energy;
      const at = (time: number): Vector => [
        (1 - time) * first[0] + time * position[0],
        (1 - time) * first[1] + time * position[1],
        (1 - time) * first[2] + time * position[2]
      ];
      const crossings = getCrossings(first, position, grid);
      const pieces: {cell: number; energy: number}[] = [];
      for (let interval = 1; interval < crossings.length; interval++) {
        const start = crossings[interval - 1];
        const end = crossings[interval];
        const [column, row] = at((start + end) / 2);
        if (
          column < -1e-9 ||
          column > grid.width - 1 + 1e-9 ||
          row < -1e-9 ||
          row > grid.height - 1 + 1e-9
        ) {
          outcome = step === 0 ? 'unresolved' : 'exited';
          break;
        }
        const cell = Math.round(row) * grid.width + Math.round(column);
        const face = faces.find(candidate => Number.isFinite(candidate(column, row)));
        if (!face || !validity[cell]) {
          outcome = 'unresolved';
          break;
        }
        for (const time of [start, end]) {
          const [columnAtTime, rowAtTime, heightAtTime] = at(time);
          if (heightAtTime < face(columnAtTime, rowAtTime) - 0.0025) {
            pieces.length = 0;
            outcome = 'unresolved';
            break;
          }
        }
        if (outcome !== 'running') break;
        pieces.push({
          cell,
          energy: firstEnergy + (energy - firstEnergy) * (energy >= firstEnergy ? end : start)
        });
      }
      for (const piece of pieces) {
        if (piece.cell !== previousCell) {
          passageCounts[piece.cell]++;
          entered.add(piece.cell);
          previousCell = piece.cell;
        }
        maximumKineticEnergy[piece.cell] = Math.max(maximumKineticEnergy[piece.cell], piece.energy);
      }
      if (outcome !== 'running') break;
      previousPosition = position;
      previousEnergy = energy;
      if (step > 0 && frame.supportedRest) {
        stoppingCounts[previousCell]++;
        outcome = 'stopped';
        break;
      }
    }
    for (const cell of entered) reachCount[cell]++;
    if (outcome === 'running') activeCount++;
    if (outcome === 'unresolved') terminalUnresolved++;
  }
  const complete = Number(activeCount === 0 && terminalUnresolved === 0);
  return {
    reachProbability: reachCount.map((count, cell) =>
      validity[cell] ? count / trajectories.length : NaN
    ),
    maximumKineticEnergy,
    passageCounts,
    stoppingCounts,
    validity: [...validity],
    status: {
      complete,
      converged: complete,
      iterationCount,
      iterationLimitReached: Number(activeCount > 0),
      unresolvedCount: activeCount + terminalUnresolved,
      invalidCount,
      approximation: 1
    }
  };
}
