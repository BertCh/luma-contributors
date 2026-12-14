// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {SENSOR_EXPOSURE_ID} from './sensor-exposure-data';

type ObservationViews = {
  rowSlots: GraphDataView<'uint32'>;
  stationPositions: GraphDataView<'float32x2'>;
  values: GraphDataView<'float32'>;
  positions: GraphDataView<'float32x2'>;
  observations: GraphDataView<'float32x4'>;
};

/** Recover the station ordinal from each accepted row's slot. Preserve original row order. */
export function addSensorObservationPacking(
  graph: GPUCommandGraph<undefined>,
  periodCount: number,
  views: ObservationViews
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${SENSOR_EXPOSURE_ID}-pack-observations`,
      operation: 'SensorExposureObservationPacking',
      invocationCount: views.rowSlots.length,
      bindings: [
        {name: 'rowSlots', view: views.rowSlots, type: 'u32', access: 'read'},
        {name: 'stationPositions', view: views.stationPositions, type: 'f32', access: 'read'},
        {name: 'values', view: views.values, type: 'f32', access: 'read'},
        {name: 'positions', view: views.positions, type: 'f32', access: 'read_write'},
        {name: 'observations', view: views.observations, type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let slot = rowSlots[rowSlotsOffset + index];
let station = slot / ${periodCount}u;
let usable = slot != 0xffffffffu && station < ${views.stationPositions.length}u;
let positionBase = positionsOffset + 2u * index;
var position = vec2<f32>(0.0);
if (usable) {
  let stationBase = stationPositionsOffset + 2u * station;
  position = vec2<f32>(stationPositions[stationBase], stationPositions[stationBase + 1u]);
}
positions[positionBase] = position.x;
positions[positionBase + 1u] = position.y;

let observationBase = observationsOffset + 4u * index;
observations[observationBase] = values[valuesOffset + index];
observations[observationBase + 1u] = 0.0;
observations[observationBase + 2u] = 0.0;
observations[observationBase + 3u] = select(0.0, 1.0, usable);`
    })
  );
}

/** Translate kriging's status code to validity and the zonal statistic's NaN convention. */
export function addSensorPredictionExtraction(
  graph: GPUCommandGraph<undefined>,
  results: GraphDataView<'float32x4'>,
  status: GraphDataView<'uint32'>,
  values: GraphDataView<'float32'>,
  validity: GraphDataView<'uint32'>
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${SENSOR_EXPOSURE_ID}-extract-predictions`,
      operation: 'SensorExposurePredictionExtraction',
      invocationCount: results.length,
      bindings: [
        {name: 'results', view: results, type: 'u32', access: 'read'},
        {name: 'solveStatus', view: status, type: 'u32', access: 'read'},
        {name: 'values', view: values, type: 'u32', access: 'read_write'},
        {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let predictionBits = results[resultsOffset + 4u * index];
let finite = (predictionBits & 0x7f800000u) != 0x7f800000u;
let usable = solveStatus[solveStatusOffset + index] == 0u && finite;
values[valuesOffset + index] = select(0x7fc00000u, predictionBits, usable);
validity[validityOffset + index] = u32(usable);`
    })
  );
}
