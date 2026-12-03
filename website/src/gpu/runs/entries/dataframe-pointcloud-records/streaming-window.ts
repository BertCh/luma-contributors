// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUStreamingWindowAggregationParameterValues,
  getInt64TimeWords,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT,
  GPUStreamingWindowAggregation
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './streaming-window.parameters';

const GROUP_COUNT = 8;
const BATCH_ROW_CAPACITY = 12;
const HOUR_COUNT = 2 * BATCH_ROW_CAPACITY;
const RESIDENT_ROW_CAPACITY = HOUR_COUNT;
const GROUP_CHART = [0.08, 0.42, 0.94, 0.92] as const;
const TIME_CHART = [0.08, 0.23, 0.94, 0.35] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic sensor readings in two batches. Blue bars count rows inside the marked window for each sensor group. The lower strip shows arrivals by hour.',
  createInputs() {
    const groupTotals = new Uint32Array(GROUP_COUNT);
    const hourlyTotals = new Uint32Array(HOUR_COUNT);
    const batches = [0, BATCH_ROW_CAPACITY].map(firstHour => {
      const length = GROUP_COUNT * BATCH_ROW_CAPACITY;
      const times = new BigInt64Array(length);
      const values = new Int32Array(length);
      const counts = new Uint32Array(GROUP_COUNT);
      for (let group = 0; group < GROUP_COUNT; group++) {
        for (let hour = firstHour; hour < firstHour + BATCH_ROW_CAPACITY; hour++) {
          if ((hour * (group + 1) + group) % 7 < 1 + Math.abs(hour - 3 * group) / 6) continue;
          const row = group * BATCH_ROW_CAPACITY + counts[group]++;
          times[row] = BigInt(hour) * 3600n;
          values[row] = ((hour * 19 + group * 11) % 41) - 20;
          groupTotals[group]++;
          hourlyTotals[hour]++;
        }
      }
      return {times, values, counts};
    });
    return {batches, groupTotals, hourlyTotals};
  },
  build(builder, {batches, groupTotals, hourlyTotals}) {
    const count = builder.allocate('count', 'uint32', GROUP_COUNT);
    const state = {
      rows: builder.allocate('state-rows', 'uint32x3', GROUP_COUNT * RESIDENT_ROW_CAPACITY).view,
      summary: builder.allocate(
        'state-summary',
        'uint32',
        GROUP_COUNT * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT
      ).view,
      window: builder.allocate('state-window', 'uint32', 5).view
    };
    const output = {
      count: count.view,
      sum: builder.allocate('sum', 'uint32x3', GROUP_COUNT).view,
      sumOfSquares: builder.allocate('sum-of-squares', 'uint32x3', GROUP_COUNT).view,
      minimum: builder.allocate('minimum', 'sint32', GROUP_COUNT).view,
      maximum: builder.allocate('maximum', 'sint32', GROUP_COUNT).view,
      validity: builder.allocate('validity', 'uint32', GROUP_COUNT).view,
      status: {
        complete: builder.allocate('complete', 'uint32', 1).view,
        candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view,
        validity: builder.allocate('status-validity', 'uint32', 1).view
      }
    };
    // Replay the first batch on each interaction, then advance both edges on the same state.
    const frames = batches.map((batch, index) => {
      const id = `streaming-window-${index}`;
      const batchRowCounts = builder.upload(`${id}-counts`, 'uint32', batch.counts);
      const window = builder.allocate(
        `${id}-parameters`,
        'uint32',
        GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
      );
      builder.graph.add(
        new GPUStreamingWindowAggregation({
          id,
          groupCount: GROUP_COUNT,
          batchRowCapacity: BATCH_ROW_CAPACITY,
          residentRowCapacity: RESIDENT_ROW_CAPACITY,
          temporalContext: {
            encoding: 'int64-words',
            unit: 'second',
            epoch: 'unix',
            axis: {kind: 'irregular'}
          },
          timestamps: builder.upload(`${id}-timestamps`, 'uint32x2', getInt64TimeWords(batch.times))
            .view,
          values: builder.upload(`${id}-values`, 'sint32', batch.values).view,
          batchRowCounts: batchRowCounts.view,
          parameters: window.view,
          state,
          output
        })
      );
      return {batchRowCounts, window};
    });
    return {
      outputs: {
        count,
        groupTotals: builder.upload('group-totals', 'uint32', groupTotals),
        hourlyTotals: builder.upload('hourly-totals', 'uint32', hourlyTotals)
      },
      update({start, end}) {
        const endTime = BigInt(end) * 3600n;
        const late = batches[1];
        // Expose only the prefix that has arrived. The contributor rejects future rows.
        frames[1].batchRowCounts.write(
          Uint32Array.from(late.counts, (count, group) => {
            const offset = group * BATCH_ROW_CAPACITY;
            const future = late.times
              .subarray(offset, offset + count)
              .findIndex(time => time > endTime);
            return future < 0 ? count : future;
          })
        );
        frames[0].window.write(
          getGPUStreamingWindowAggregationParameterValues({
            start: 0n,
            end: BigInt(BATCH_ROW_CAPACITY - 1) * 3600n,
            reset: true
          })
        );
        frames[1].window.write(
          getGPUStreamingWindowAggregationParameterValues({
            start: BigInt(start) * 3600n,
            end: endTime
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'window',
    hint: 'move window edges',
    x: 'end',
    y: 'start',
    decorate: ({start, end}, _pointer, {world}) => {
      const getTimeX = (hour: number) =>
        (TIME_CHART[0] + ((TIME_CHART[2] - TIME_CHART[0]) * hour) / HOUR_COUNT) * world.width;
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [getTimeX(start), TIME_CHART[1]],
            maximum: [getTimeX(end + 1), TIME_CHART[3]]
          }
        ],
        readout: `start ${start} h · end ${end} h`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'chart',
      kind: 'bars',
      context: true,
      values: outputs.hourlyTotals,
      ramp: 'sequential',
      range: [0, GROUP_COUNT],
      rectangle: TIME_CHART
    },
    {
      layer: 'chart',
      kind: 'bars',
      context: true,
      values: outputs.groupTotals,
      ramp: 'sequential',
      range: [0, HOUR_COUNT],
      rectangle: GROUP_CHART
    },
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.count,
      range: [0, HOUR_COUNT],
      rectangle: GROUP_CHART,
      color: [0.2, 0.55, 0.9, 1]
    }
  ]
});
