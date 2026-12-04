// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateOption, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const WILDLIFE_JOURNEY_ID = 'wildlife-journey';
export const WILDLIFE_GRID = Object.freeze({
  width: 5,
  height: 3,
  // The bridge samples from minY upward. Use the same south-first order throughout.
  affine: Object.freeze([1, 0, 0, 0, 1, 0] as const),
  pixelInterpretation: 'area'
} satisfies GPURasterMetadata);
export const WILDLIFE_CELL_COUNT = WILDLIFE_GRID.width * WILDLIFE_GRID.height;
export const WILDLIFE_EXTENT = Object.freeze([0, 0, 5, 3] as const);
export const WILDLIFE_BRIDGE_SUB_STEP_COUNT = 16;
/** A fixed display threshold in amps for a circuit with one amp of total injection. */
export const WILDLIFE_CORRIDOR_THRESHOLD = 0.55;

const BARRIER_STATES = ['opening', 'closed'] as const;
export type WildlifeBarrier = (typeof BARRIER_STATES)[number];

/** Two synthetic tracks with distinct movement, elapsed times and observation errors. */
export function createWildlifeJourneyTracks() {
  return {
    positions: Float32Array.of(0.5, 2.5, 0.75, 2.375, 0.5, 2.5, 4.5, 1.5, 4.25, 1.625, 4.5, 1.5),
    timestamps: Float32Array.of(0, 2, 6, 10, 13, 18),
    trackOffsets: Uint32Array.of(0, 3, 6),
    motionVariances: Float32Array.of(0.0625, 0.125, 0, 0.0625, 0.125, 0),
    locationErrors: Float32Array.of(0.5, 0.625, 0.5, 0.5, 0.5, 0.625)
  };
}

/**
 * Convert bridge density to the illustrative positive resistance R = 1 + 8(1 - density / peak).
 * The peak is over traversable cells. The barrier occupies column 2 with an optional opening at
 * its southern end. Its absent cells use both NaN and zero validity. Focal cells are the density
 * peaks in the western and eastern boundary columns, resolving ties in row-major order.
 */
export function prepareWildlifeResistance(density: Float32Array, barrier: WildlifeBarrier) {
  validateOption(WILDLIFE_JOURNEY_ID, 'barrier', barrier, BARRIER_STATES);
  validateRequirement(
    WILDLIFE_JOURNEY_ID,
    density.length === WILDLIFE_CELL_COUNT &&
      density.every(value => Number.isFinite(value) && value >= 0),
    `density must contain ${WILDLIFE_CELL_COUNT} finite nonnegative cell values`
  );

  const resistance = new Float32Array(WILDLIFE_CELL_COUNT).fill(NaN);
  const validity = new Uint32Array(WILDLIFE_CELL_COUNT);
  const {width} = WILDLIFE_GRID;
  let peak = 0;
  let source = 0;
  let sink = width - 1;
  for (let cell = 0; cell < density.length; cell++) {
    const column = cell % width;
    if (column === 2 && (cell >= width || barrier === 'closed')) continue;
    validity[cell] = 1;
    peak = Math.max(peak, density[cell]);
    if (column === 0 && density[cell] > density[source]) source = cell;
    if (column === width - 1 && density[cell] > density[sink]) sink = cell;
  }
  validateRequirement(
    WILDLIFE_JOURNEY_ID,
    peak > 0,
    'density peak must be positive on traversable cells'
  );
  for (let cell = 0; cell < density.length; cell++) {
    if (validity[cell]) resistance[cell] = 1 + 8 * (1 - density[cell] / peak);
  }
  return {resistance, validity, source, sink, peak};
}

/** Grid-space geometry with the original row-major cell as its identity. */
export type WildlifeCell = {cell: number; polygon: [number, number][]; center: [number, number]};

export function getWildlifeGridCells(): WildlifeCell[] {
  const {width, affine} = WILDLIFE_GRID;
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const project = (column: number, row: number): [number, number] => [
    columnX * column + rowX * row + originX,
    columnY * column + rowY * row + originY
  ];
  return Array.from({length: WILDLIFE_CELL_COUNT}, (_, cell) => {
    const column = cell % width;
    const row = Math.floor(cell / width);
    return {
      cell,
      polygon: [
        project(column, row),
        project(column + 1, row),
        project(column + 1, row + 1),
        project(column, row + 1)
      ],
      center: project(column + 0.5, row + 0.5)
    };
  });
}
