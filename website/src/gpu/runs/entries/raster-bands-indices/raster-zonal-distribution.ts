// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterZonalDistributionParameterValues,
  GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH,
  GPURasterZonalDistribution,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes, clamp} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './raster-zonal-distribution.parameters';

const ZONE_COUNT = 3;
const BIN_COUNT = 4;
const PLOT = [0.08, 0.26, 0.95, 0.85] as const;
const COUNT_RANGE = [0, 24] as const;
const NO_DATA = -9999;
const BINS = bindAxes(parameters, {
  kind: 'level',
  hint: 'inspect histogram bins',
  y: 'histogramEdges'
});

export default defineOperationRun({
  parameters,
  caption: 'Whole-cell counts for three synthetic zones. Move vertically to change bin width.',
  createInputs() {
    const grid = makeGPURasterMetadata({width: 12, height: 6, cellSize: [2, 1], origin: [0, 6]});
    const zones = Uint32Array.from({length: 72}, (_, index) => Math.floor((index % 12) / 4));
    const values = Float32Array.from(zones, (zone, index) =>
      index % 17 === 0 ? NO_DATA : zone * 2 - 4 + (((index % 4) + (Math.floor(index / 12) % 3)) % 4)
    );
    const validity = Uint32Array.from(zones, (_, index) => Number(index % 13 !== 0));
    return {grid, zones, values, validity};
  },
  build(builder, inputs) {
    const zones = builder.upload('zones', 'uint32', inputs.zones);
    const values = builder.upload('values', 'float32', inputs.values);
    const mask = builder.upload('band-validity', 'uint32', inputs.validity);
    const band = makeGPURasterBand(values.view, inputs.grid, {id: 'values'});
    const ignoredZone = builder.allocate(
      'ignored-zone',
      'uint32',
      GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH
    );
    const edges = builder.allocate('edges', 'float32', BIN_COUNT + 1);
    const histogram = builder.allocate('histogram', 'uint32', ZONE_COUNT * BIN_COUNT);
    const median = builder.allocate('median', 'float32', ZONE_COUNT);
    const majority = builder.allocate('majority', 'float32', ZONE_COUNT);
    const invalidInput = builder.allocate('invalid-input', 'uint32', 1);
    builder.graph.add(
      new GPURasterZonalDistribution({
        grid: inputs.grid,
        zones: zones.view,
        zoneCapacity: ZONE_COUNT,
        values: {...band, validity: mask.view, noDataValue: NO_DATA},
        parameters: ignoredZone.view,
        histogramEdges: edges.view,
        output: {
          histogram: histogram.view,
          median: median.view,
          majority: majority.view,
          status: {invalidInput: invalidInput.view}
        }
      })
    );
    return {
      outputs: {histogram, median, majority},
      update: current => {
        ignoredZone.write(
          getGPURasterZonalDistributionParameterValues(
            current.parameters === ZONE_COUNT ? undefined : current.parameters
          )
        );
        edges.write(
          Float32Array.from(
            {length: BIN_COUNT + 1},
            (_, index) => (index - BIN_COUNT / 2) * current.histogramEdges
          )
        );
      }
    };
  },
  interaction: {
    ...BINS,
    resolve(pointer, state) {
      const {outputs, world, peek} = state;
      const gesture = BINS.resolve(pointer, state);
      const width = gesture.values?.histogramEdges ?? state.values.histogramEdges;
      const [left, bottom, right, top] = getChartRectangle(world, PLOT);
      const barWidth = (right - left) / outputs.histogram.length;
      const bar = clamp(Math.floor((pointer.x - left) / barWidth), 0, outputs.histogram.length - 1);
      const zone = Math.floor(bar / BIN_COUNT);
      const bin = bar % BIN_COUNT;
      const lower = (bin - BIN_COUNT / 2) * width;
      const count = peek(outputs.histogram)?.[bar];
      const median = peek(outputs.median)?.[zone];
      const majority = peek(outputs.majority)?.[zone];
      const x = left + (bar + 0.5) * barWidth;
      const y = bottom + ((top - bottom) * (count ?? 0)) / COUNT_RANGE[1];
      return {
        ...gesture,
        glyphs: [{shape: 'dot', at: [x, y]}],
        readout: `Zone ${zone} [${lower}, ${lower + width}${bin === BIN_COUNT - 1 ? ']' : ')'}: ${count ?? '…'} cells | median ${Number.isFinite(median) ? median : '–'}, majority ${Number.isFinite(majority) ? majority : '–'}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: ['Zone 0', 'Zone 1', 'Zone 2'], title: 'Four bins per zone'},
      y: {range: COUNT_RANGE, ticks: [0, 8, 16, 24], title: 'Cells'}
    });
    return [
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.histogram,
        range: COUNT_RANGE,
        ramp: 'sequential',
        rectangle: PLOT
      },
      {layer: 'text', ...axes}
    ];
  }
});
