// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_RASTER_WINDOW_BAND_COUNT,
  MAXIMUM_RASTER_WINDOW_CELL_COUNT,
  MAXIMUM_RASTER_WINDOW_UPLOAD_BYTES,
  RASTER_WINDOW_UPLOAD_WORDS_PER_BAND_CELL,
  RASTER_WINDOW_WORD_BYTES
} from '../raster-window/raster-window-parameters';
import {
  planRasterWindows,
  type RasterWindowPlan,
  type RasterWindowPlanProps
} from '../raster-window-planning/index';

function getMaximumWindowUploadCellCount(id: string, selectedBandCount: number): number {
  validateCapacity(id, 'selectedBandCount', selectedBandCount, 1, MAXIMUM_RASTER_WINDOW_BAND_COUNT);
  // A value and a validity word per selected band, plus one completion word per upload.
  const bytesPerCell =
    RASTER_WINDOW_UPLOAD_WORDS_PER_BAND_CELL * selectedBandCount * RASTER_WINDOW_WORD_BYTES;
  return Math.min(
    MAXIMUM_RASTER_WINDOW_CELL_COUNT,
    Math.floor((MAXIMUM_RASTER_WINDOW_UPLOAD_BYTES - RASTER_WINDOW_WORD_BYTES) / bytesPerCell)
  );
}

/**
 * Size a budgeted plan for the decoded-window adapter. selectedBandCount is the number of
 * bands uploaded per window, after optional payload band selection.
 */
export function planRasterWindowExecution(
  input: RasterWindowPlanProps,
  selectedBandCount: number
): RasterWindowPlan {
  const props = captureConstructionFields(input, [
    'id',
    'grid',
    'halo',
    'maximumByteLength',
    'concurrentSlots',
    'sharedByteLength',
    'maximumCoreWidth',
    'maximumCoreHeight',
    'inputLayout',
    'input',
    'output',
    'scratch',
    'readback'
  ]);
  const id = props.id ?? 'raster-window-execution-plan';
  const maximumCellCount = getMaximumWindowUploadCellCount(id, selectedBandCount);
  const initial = planRasterWindows(props);
  if (getLargestClippedInputCellCount(initial) <= maximumCellCount) return initial;

  const {grid, coreWidth, coreHeight} = initial;
  const {paddedPixelBounds} = initial.getWindow(0);
  const [left, top] = paddedPixelBounds;
  // The first core starts at (0, 0), so the negated padded origin gives the halo radii.
  // The envelope bounds any lattice the byte planner selects under these smaller axis caps.
  const fits = (side: number) =>
    Math.min(grid.width, Math.min(coreWidth, side) - 2 * left) *
      Math.min(grid.height, Math.min(coreHeight, side) - 2 * top) <=
    maximumCellCount;
  validateRequirement(
    id,
    fits(1),
    `halo must fit a one-cell core within ${maximumCellCount} clipped upload cells`
  );
  let minimum = 1;
  let maximum = Math.max(coreWidth, coreHeight);
  while (minimum < maximum) {
    const candidate = Math.ceil((minimum + maximum) / 2);
    if (fits(candidate)) minimum = candidate;
    else maximum = candidate - 1;
  }
  return planRasterWindows({
    ...props,
    maximumCoreWidth: Math.min(coreWidth, minimum),
    maximumCoreHeight: Math.min(coreHeight, minimum)
  });
}

/** Largest actual clipped footprint on a planner lattice, including interior halo cells. */
function getLargestClippedInputCellCount(plan: RasterWindowPlan): number {
  const {grid, coreWidth, coreHeight, windowColumns} = plan;
  // On each axis, the clipped length of a halo-expanded core grows toward the
  // center and shrinks past it. Check the two lattice starts nearest the optimum.
  // The Cartesian product includes the independent maxima of both axes.
  const centerColumn = (grid.width - coreWidth) / (2 * coreWidth);
  const centerRow = (grid.height - coreHeight) / (2 * coreHeight);
  let largest = 0;
  for (const column of [Math.floor(centerColumn), Math.ceil(centerColumn)]) {
    for (const row of [Math.floor(centerRow), Math.ceil(centerRow)]) {
      const {inputGrid} = plan.getWindow(row * windowColumns + column);
      largest = Math.max(largest, inputGrid.width * inputGrid.height);
    }
  }
  return largest;
}

export function validateRasterWindowExecutionPlan(
  id: string,
  plan: RasterWindowPlan,
  selectedBandCount: number
): void {
  const maximumCellCount = getMaximumWindowUploadCellCount(id, selectedBandCount);
  validateRequirement(
    id,
    getLargestClippedInputCellCount(plan) <= maximumCellCount,
    `plan clipped input must fit ${maximumCellCount} upload cells for ${selectedBandCount} selected bands; use planRasterWindowExecution`
  );
}
