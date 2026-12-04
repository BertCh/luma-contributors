// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPartitionWindowParameterValues,
  GPUPartitionWindows
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun, type ChartRunLayer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './partition-windows.parameters';

// Adapted from the scalar GPU fixture: interleaved partitions, signed-zero peers and nulls.
const PARTITIONS = Uint32Array.of(7, 2, 7, 3, 7, 7, 2, 7, 7, 0xffffffff, 0xffffffff, 7);
const TIMES = Float32Array.of(2, -1000, -0, 4, 0, 2, 1, NaN, Infinity, 5, 2, -Infinity);
const TIME_VALIDITY = Uint32Array.of(1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
const OBSERVATIONS = Float32Array.of(5, 8, NaN, NaN, 2, -1, 3, 4, NaN, 11, -3, 6);
const ROW_COUNT = PARTITIONS.length;
const OBSERVATION_RANGE = [-4, 12] as const;
const LAG_PANEL = [0.05, 0.55, 0.47, 0.87] as const;
const LEAD_PANEL = [0.53, 0.55, 0.95, 0.87] as const;
const RANK_PANEL = [0.05, 0.2, 0.47, 0.43] as const;
const SUM_PANEL = [0.53, 0.2, 0.95, 0.43] as const;

export default defineOperationRun({
  parameters,
  createInputs: () => undefined,
  build(builder) {
    const observations = builder.upload('observations', 'float32', OBSERVATIONS);
    const offsets = builder.allocate('offsets', 'uint32', 2);
    const rank = builder.allocate('rank', 'uint32', ROW_COUNT);
    const lag = builder.allocate('lag', 'float32', ROW_COUNT);
    const lead = builder.allocate('lead', 'float32', ROW_COUNT);
    const sum = builder.allocate('sum', 'float32', ROW_COUNT);
    builder.graph.add(
      new GPUPartitionWindows({
        partitionIds: builder.upload('partition-ids', 'uint32', PARTITIONS).view,
        timestamps: builder.upload('timestamps', 'float32', TIMES).view,
        timestampValidity: builder.upload('timestamp-validity', 'uint32', TIME_VALIDITY).view,
        values: observations.view,
        parameters: offsets.view,
        output: {
          rank: rank.view,
          lag: lag.view,
          lead: lead.view,
          sum: sum.view,
          validity: builder.allocate('validity', 'uint32x3', ROW_COUNT).view,
          status: {count: builder.allocate('count', 'uint32', 1).view}
        }
      })
    );
    const rowPositions = builder.upload(
      'row-positions',
      'float32',
      Float32Array.from(PARTITIONS, (_, row) => (row + 0.5) / ROW_COUNT)
    );
    return {
      outputs: {observations, rank, lag, lead, sum, rowPositions},
      update({lagOffset, leadOffset}) {
        offsets.write(getGPUPartitionWindowParameterValues(lagOffset, leadOffset));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust row offsets',
    x: 'lagOffset',
    y: 'leadOffset',
    decorate: ({lagOffset, leadOffset}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Lag ${lagOffset} · Lead ${leadOffset} rows`
    })
  }),
  draw: ({outputs, world, theme}) => {
    const context = [LAG_PANEL, LEAD_PANEL].map(
      (panel): ChartRunLayer => ({
        layer: 'chart',
        kind: 'bars',
        context: true,
        values: outputs.observations,
        range: OBSERVATION_RANGE,
        panel
      })
    );
    return [
      ...context,
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.lag,
        xValues: outputs.rowPositions,
        range: OBSERVATION_RANGE,
        panel: LAG_PANEL,
        radius: 7,
        color: [...theme.categories[0], 1]
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.lead,
        xValues: outputs.rowPositions,
        range: OBSERVATION_RANGE,
        panel: LEAD_PANEL,
        radius: 7,
        color: [...theme.categories[0], 1]
      },
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.rank,
        range: [0, 8],
        ramp: 'sequential',
        panel: RANK_PANEL
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.sum,
        xValues: outputs.rowPositions,
        range: [-4, 18],
        panel: SUM_PANEL
      },
      {
        layer: 'text',
        labels: [
          {text: 'Lag', at: [0.05 * world.width, 0.93 * world.height], anchor: 'left'},
          {text: 'Lead', at: [0.53 * world.width, 0.93 * world.height], anchor: 'left'},
          {text: 'Rank', at: [0.05 * world.width, 0.49 * world.height], anchor: 'left'},
          {text: 'Running sum', at: [0.53 * world.width, 0.49 * world.height], anchor: 'left'}
        ]
      }
    ];
  }
});
