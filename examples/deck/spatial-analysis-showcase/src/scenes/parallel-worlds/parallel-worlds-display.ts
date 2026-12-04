// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {sampleRamp} from '../../engine/ramps';
import type {ParallelWorldsResult} from './parallel-worlds-compute';
import {
  ARRIVAL_RAMP_RANGE,
  BARRIER_COLOR,
  FREQUENCY_RAMP_RANGE,
  OMITTED_COLOR,
  PARALLEL_WORLDS,
  PARALLEL_WORLDS_BARRIER_CELL,
  PARALLEL_WORLDS_CELL_COUNT,
  PARALLEL_WORLDS_MAXIMUM_DEADLINE,
  UNREACHED_COLOR
} from './parallel-worlds-data';

type Color = readonly [number, number, number];
type Position = [number, number];

function formatSeconds(value: number): string {
  return String(Number(value.toFixed(2)));
}

function formatDeadline(value: number): string {
  // Pick a compact decimal that rounds back to the float32 used by the fold.
  // Nine significant digits suffice for every float32.
  for (let precision = 1; precision <= 9; precision++) {
    const decimal = Number(value.toPrecision(precision));
    if (Math.fround(decimal) === value) return String(decimal);
  }
  return String(value);
}

function getWorldStatus(status: ParallelWorldsResult['worlds'][number]['status']): string | null {
  if (status.converged === 1) return null;
  if (status.candidateOverflow !== 0) return 'Frontier overflow';
  if (status.iterationLimitReached !== 0) return 'Iteration budget reached';
  return 'Convergence missing';
}

/** Project a tiny synthetic diagram onto the showcase map. Cell indices stay in solver order. */
export function getParallelWorldsDisplay(result: ParallelWorldsResult) {
  const omitted: string[] = [];
  const panels = result.worlds.map(world => {
    const {label} = PARALLEL_WORLDS[world.id];
    const omission = getWorldStatus(world.status);
    if (omission) omitted.push(`${label} (${omission.toLowerCase()})`);
    const words = world.arrivalTimeWords;
    const arrivals = new Float32Array(words.buffer, words.byteOffset, words.length);
    return {
      heading: omission ? `${label} · omitted` : label,
      cells: Array.from(arrivals, (arrival, cellIndex) => {
        const barrier = cellIndex === PARALLEL_WORLDS_BARRIER_CELL;
        const reached = Number.isFinite(arrival);
        const time = reached ? formatSeconds(arrival) : null;
        const color = barrier
          ? BARRIER_COLOR
          : omission
            ? OMITTED_COLOR
            : reached
              ? sampleRamp(
                  'inferno',
                  arrival / PARALLEL_WORLDS_MAXIMUM_DEADLINE,
                  true,
                  ARRIVAL_RAMP_RANGE
                )
              : UNREACHED_COLOR;
        return {
          label: barrier ? '×' : (time ?? '–'),
          color,
          detail: barrier ? 'Barrier' : time ? `${time} s` : omission ? 'Unresolved' : 'Unreached',
          note: omission ? `${omission}. Partial result omitted from the deadline fold.` : undefined
        };
      })
    };
  });
  const {arrivalDeadline, summary} = result;
  const deadlineHeading = `Arrival by ${formatDeadline(arrivalDeadline)} s`;
  panels.push({
    heading: deadlineHeading,
    cells: Array.from(summary.probability, (probability, cellIndex) => {
      const count = summary.validCount[cellIndex];
      const complete = summary.status.complete === 1;
      const available =
        complete && summary.validity[cellIndex] === 1 && Number.isFinite(probability);
      const percentage = `${Math.round(probability * 100)}%`;
      return {
        label: available ? percentage : '–',
        color: available
          ? sampleRamp('viridis', probability, false, FREQUENCY_RAMP_RANGE)
          : UNREACHED_COLOR,
        detail: !complete
          ? 'Fold incomplete'
          : available
            ? `${percentage} across ${count} eligible ${count === 1 ? 'world' : 'worlds'}`
            : 'No eligible worlds',
        note: cellIndex === PARALLEL_WORLDS_BARRIER_CELL ? 'Shared barrier cell.' : undefined
      };
    })
  });

  const headings: {label: string; position: Position}[] = [];
  const cells = panels.flatMap(({heading, cells: panelCells}, panelIndex) => {
    const latitude = 2.04 - panelIndex * 1.35;
    headings.push({label: heading, position: [0, latitude + 0.51]});
    return panelCells.map((cell, cellIndex) => {
      const longitude = cellIndex - (PARALLEL_WORLDS_CELL_COUNT - 1) / 2;
      const west = longitude - 0.46;
      const east = longitude + 0.46;
      const south = latitude - 0.34;
      const north = latitude + 0.34;
      const polygon: Position[] = [
        [west, south],
        [east, south],
        [east, north],
        [west, north]
      ];
      const position: Position = [longitude, latitude];
      const color: Color = cell.color;
      const [red, green, blue] = color;
      const textColor: Color =
        0.2126 * red + 0.7152 * green + 0.0722 * blue > 145 ? [12, 17, 25] : [255, 255, 255];
      return {
        ...cell,
        color,
        textColor,
        heading,
        panelIndex,
        column: cellIndex + 1,
        polygon,
        position
      };
    });
  });

  return {
    cells,
    headings,
    eligibleWorldCount: result.worlds.length - omitted.length,
    omitted,
    foldComplete: summary.status.complete === 1
  };
}

export type ParallelWorldsDisplay = ReturnType<typeof getParallelWorldsDisplay>;
