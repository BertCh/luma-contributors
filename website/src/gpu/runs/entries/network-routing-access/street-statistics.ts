// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUStreetStatistics} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './street-statistics.parameters';

// Grouped physical segments from the replay fixture, with finite illustrative lengths in metres.
const OFFSETS = Uint32Array.of(0, 3, 3, 4, 8, 10);
const LENGTHS = Float32Array.of(80, 40, 60, 30, 20, 40, 50, 20, 30, 70);
const DISTANCES = Float32Array.of(65, 40, 45, 30, 13, 36, 45, 16, 20, 48);
const STREET_COUNT = OFFSETS.length - 1;
const STREET_LABELS = ['A', 'B', 'C', 'D', 'E'];
const PLOT = [0.14, 0.24, 0.94, 0.8] as const;
const RANGE = [0, 4] as const;

export default defineOperationRun({
  parameters,
  caption: 'Circuity is total path length divided by total endpoint distance. Street B is empty.',
  createInputs: () => null,
  build(builder) {
    const lengths = builder.upload('segment-lengths', 'float32', LENGTHS);
    const distances = builder.upload('segment-endpoint-distances', 'float32', DISTANCES);
    const segmentCount = builder.allocate('segment-count', 'uint32', STREET_COUNT);
    const sum = builder.allocate('sum', 'float32', STREET_COUNT);
    const mean = builder.allocate('mean', 'float32', STREET_COUNT);
    const circuity = builder.allocate('circuity', 'float32', STREET_COUNT);
    builder.graph.add(
      new GPUStreetStatistics({
        streetOffsets: builder.upload('street-offsets', 'uint32', OFFSETS).view,
        segmentLengths: lengths.view,
        segmentEndpointDistances: distances.view,
        output: {
          segmentCount: segmentCount.view,
          validCount: builder.allocate('valid-count', 'uint32', STREET_COUNT).view,
          sum: sum.view,
          mean: mean.view,
          circuity: circuity.view,
          validity: builder.allocate('validity', 'uint32', STREET_COUNT).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {segmentCount, sum, mean, circuity},
      update: values => {
        lengths.write(LENGTHS.map(length => length * values.segmentLengths));
        distances.write(DISTANCES.map(distance => distance * values.segmentEndpointDistances));
      }
    };
  },
  rebuildOn: [],
  interaction: {
    kind: 'probe',
    hint: 'inspect a street',
    rest: [PLOT[0] + (PLOT[2] - PLOT[0]) / (2 * STREET_COUNT), 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {u} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const street = Math.min(STREET_COUNT - 1, Math.floor(u * STREET_COUNT));
      const left = getChartWorldX(PLOT, world, (street + 0.1) / STREET_COUNT);
      const right = getChartWorldX(PLOT, world, (street + 0.9) / STREET_COUNT);
      const count = peek(outputs.segmentCount)?.[street];
      const sum = peek(outputs.sum)?.[street];
      const mean = peek(outputs.mean)?.[street];
      const circuity = peek(outputs.circuity)?.[street];
      const barHeight =
        circuity !== undefined && Number.isFinite(circuity)
          ? (Math.min(circuity, RANGE[1]) / RANGE[1]) * (PLOT[3] - PLOT[1])
          : 0;
      const readout =
        count === 0
          ? 'empty street'
          : `circuity ${circuity?.toFixed(2) ?? '…'} · ${count ?? '…'} segments · ${sum?.toFixed(0) ?? '…'} m total · ${mean?.toFixed(1) ?? '…'} m mean`;
      return {
        spotlight: {
          at: [(left + right) / 2, PLOT[1] + barHeight / 2],
          radius: Math.hypot(right - left, barHeight) / 2 + 0.02
        },
        glyphs: [{shape: 'line', from: [left, PLOT[1]], to: [right, PLOT[1]]}],
        readout: `Street ${STREET_LABELS[street]} · ${readout}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: STREET_LABELS},
      y: {range: RANGE, ticks: [0, 1, 2, 3, 4], title: 'Circuity'}
    });
    return [
      {layer: 'text', ...grid},
      {layer: 'chart', kind: 'bars', values: outputs.circuity, range: RANGE, rectangle: PLOT},
      {layer: 'text', ...labels}
    ];
  }
});
