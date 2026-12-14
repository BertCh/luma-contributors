// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

export const EMERGING_CAPTURE_ID = 'emerging-hot-spots-synthetic-v1';
export const EMERGING_CAPTURE_TEMPLATE = 'emerging-hot-spots';
export const EMERGING_CAPTURE_COLUMNS = 5;
export const EMERGING_CAPTURE_ROWS = 5;
export const EMERGING_CAPTURE_PARAMETERS = {
  utcOffsetMinutes: 0,
  slices: {step: 'month', origin: {year: 2023, month: 1}, count: 6},
  occupiedCellsOnly: false,
  maximumRadius: 0,
  multipleTesting: 'benjamini-hochberg',
  settings: {radius: 0, temporalWindow: 0, minimumTrendSliceCount: 3}
} as const;

/** Calendar, intermediate adapters and output stages in workflow card order. */
export const EMERGING_CAPTURE_STAGES = [
  {id: 'space-time-calendar', entryId: 'calendar-buckets'},
  {id: 'space-time-period-index', entryId: undefined},
  {id: 'space-time-cube', entryId: undefined},
  {id: 'emerging-hot-spots', entryId: 'emerging-hot-spots'},
  {id: 'emerging-hot-spots-color', entryId: 'color-scale'}
] as const;

/** Fixed synthetic observations with asymmetric month/cell counts and a time and spatial edge. */
export function createEmergingCaptureObservations() {
  const positions: number[] = [];
  const timestamps: number[] = [];
  const addEvent = (column: number, row: number, year: number, month: number) => {
    const epochMilliseconds = Date.UTC(year, month - 1, 1, 12);
    positions.push(column, row);
    timestamps.push(epochMilliseconds >>> 0, Math.floor(epochMilliseconds / 2 ** 32));
  };
  for (let month = 1; month <= 6; month++) {
    for (let event = 0; event < 8; event++) addEvent(1.5, 1.5, 2023, month);
  }
  addEvent(4.5, 3.5, 2023, 2);
  for (let event = 0; event < 3; event++) addEvent(4.5, 3.5, 2023, 5);
  addEvent(3.5, 0.5, 2023, 6);
  addEvent(0.5, 0.5, 2022, 12);
  addEvent(5, 0.5, 2023, 3);
  return {positions: Float32Array.from(positions), timestamps: Uint32Array.from(timestamps)};
}

/** Palette in category-code order. All colors are opaque for exact PNG replay. */
export const EMERGING_CAPTURE_PALETTE = [
  [128, 139, 153],
  [247, 181, 122],
  [238, 152, 96],
  [230, 122, 75],
  [222, 93, 57],
  [207, 72, 50],
  [187, 59, 48],
  [165, 46, 48],
  [142, 36, 46],
  [169, 214, 247],
  [143, 194, 241],
  [119, 172, 229],
  [95, 149, 216],
  [77, 124, 193],
  [65, 100, 168],
  [56, 75, 143],
  [49, 53, 117],
  [189, 156, 209]
] as const;

type EmergingCaptureViews = {
  positions: GraphDataView<'float32x2'>;
  timestamps: GraphDataView<'uint32x2'>;
  calendarParameters: GraphDataView<'sint32'>;
  parameters: GPUParameterBuffer<'float32'>;
  palette: GraphDataView<'uint32'>;
  colorParameters: GraphDataView<'float32'>;
};

/** Declare the existing recipe and select its actual handoff views for capture. */
export async function buildEmergingCaptureChain(
  graph: GPUCommandGraph<void>,
  {
    positions,
    timestamps,
    calendarParameters,
    parameters,
    palette,
    colorParameters
  }: EmergingCaptureViews
) {
  const [{addSpaceTimeHotSpotsRecipe}, {GPUComputationRecorder}] = await Promise.all([
    import('@luma-contributors/analysis/gpu-spatial-analysis'),
    import('@luma-contributors/analysis/computation-record')
  ]);
  const recorder = new GPUComputationRecorder();
  recorder.recordKernels(graph);
  const recipe = addSpaceTimeHotSpotsRecipe(graph, {
    id: EMERGING_CAPTURE_ID,
    timestamps,
    calendarParameters,
    slices: EMERGING_CAPTURE_PARAMETERS.slices,
    occupiedCellsOnly: EMERGING_CAPTURE_PARAMETERS.occupiedCellsOnly,
    multipleTesting: EMERGING_CAPTURE_PARAMETERS.multipleTesting,
    settings: EMERGING_CAPTURE_PARAMETERS.settings,
    cells: {
      kind: 'lattice',
      positions,
      width: EMERGING_CAPTURE_COLUMNS,
      height: EMERGING_CAPTURE_ROWS,
      bounds: [0, 0, EMERGING_CAPTURE_COLUMNS, EMERGING_CAPTURE_ROWS],
      maximumRadius: EMERGING_CAPTURE_PARAMETERS.maximumRadius
    },
    parameters,
    color: {palette, parameters: colorParameters}
  });
  const {intermediates, outputs} = recipe;
  // The monthly recipe always declares month, and the supplied palette enables colors.
  if (!intermediates.calendarMonth || !outputs.colors) {
    throw new Error(`${EMERGING_CAPTURE_ID} requires the monthly calendar and color outputs`);
  }
  const viewsByStage: ReadonlyArray<readonly GraphDataView[]> = [
    [intermediates.calendarYear, intermediates.calendarMonth],
    [intermediates.periods],
    [outputs.cube],
    [
      outputs.category,
      outputs.giZScores,
      outputs.trendZ,
      outputs.trendP,
      outputs.trendS,
      outputs.hotSliceCount,
      outputs.coldSliceCount
    ],
    [outputs.colors]
  ];
  const stages = EMERGING_CAPTURE_STAGES.map((stage, index) => ({
    ...stage,
    views: viewsByStage[index]
  }));
  return {recorder, recipe, stages};
}
