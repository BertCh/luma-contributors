// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSparseRankMarkov} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {createMatrixTicks, getChartRectangle} from '../../text';
import {parameters} from './sparse-rank-markov.parameters';

const ROW_COUNT = 5;
const STATE_COUNT = 2 * ROW_COUNT - 1;
const PANEL = [0.13, 0.12, 0.94, 0.8] as const;
const STATE_LABELS = Array.from({length: STATE_COUNT}, (_, state) => String(state));

export default defineOperationRun({
  parameters,
  caption: 'Observed transitions between doubled ranks in a synthetic panel.',
  createInputs: () => ({
    // Interior gap in row 1, missing endpoint in row 3, and masked row 4.
    values: Float32Array.of(
      10,
      4,
      4,
      NaN,
      100,
      10,
      NaN,
      2,
      5,
      100,
      10,
      0,
      4,
      5,
      100,
      10,
      2,
      2,
      5,
      100
    ),
    mask: Uint32Array.of(1, 7, 1, 1, 0)
  }),
  rebuildOn: ['periodCount', 'missingPanel'],
  build(builder, inputs, {periodCount, missingPanel}) {
    const values = inputs.values.subarray(0, ROW_COUNT * periodCount);
    const entryCapacity = ROW_COUNT * (periodCount - 1);
    const rowOffsets = builder.allocate('row-offsets', 'uint32', STATE_COUNT + 1);
    const columnIndices = builder.allocate('column-indices', 'uint32', entryCapacity);
    const counts = builder.allocate('counts', 'uint32', entryCapacity);
    builder.graph.add(
      new GPUSparseRankMarkov({
        values: builder.upload('values', 'float32', values).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        periodCount,
        tieOrder: 'average',
        missingPanel: missingPanel === 1 ? 'interpolate' : 'complete-case',
        output: {
          ranks: builder.allocate('ranks', 'uint32', values.length).view,
          rowOffsets: rowOffsets.view,
          columnIndices: columnIndices.view,
          counts: counts.view,
          status: {
            count: builder.allocate('entry-count', 'uint32', 1).view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {rowOffsets, columnIndices, counts}};
  },
  async afterRun({outputs, read, upload}) {
    const records = await Promise.all([
      read(outputs.rowOffsets),
      read(outputs.columnIndices),
      read(outputs.counts)
    ]);
    const [rowOffsets, columnIndices, counts] = records.map(
      bytes => new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
    );
    // Expand only the small display grid. Each count comes from the GPU-produced CSR prefix.
    const cells = new Float32Array(STATE_COUNT * STATE_COUNT).fill(NaN);
    for (let source = 0; source < STATE_COUNT; source++) {
      for (let entry = rowOffsets[source]; entry < rowOffsets[source + 1]; entry++) {
        cells[source * STATE_COUNT + columnIndices[entry]] = counts[entry];
      }
    }
    return {cells, display: upload('transition-grid', 'float32', cells)};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a transition',
    rest: [0.175, 0.24],
    resolveAfterRun: true,
    resolve(pointer, {world, extra}) {
      const bounds = getChartRectangle(world, PANEL);
      const {column, row, index} = getRasterCell(
        STATE_COUNT,
        STATE_COUNT,
        bounds,
        pointer.x,
        pointer.y
      );
      const at = getRasterCellCenter(STATE_COUNT, STATE_COUNT, bounds, column, row);
      const count = extra?.cells[index];
      const pair = `${row} → ${column}`;
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout: count === undefined ? pair : `${pair} · count ${Number.isNaN(count) ? 0 : count}`
      };
    }
  },
  draw: ({extra, world}) =>
    extra
      ? [
          {
            layer: 'raster',
            values: extra.display,
            columns: STATE_COUNT,
            rows: STATE_COUNT,
            panel: PANEL,
            ramp: 'sequential',
            range: [0, 3]
          },
          {
            layer: 'text',
            ...createMatrixTicks({
              rectangle: getChartRectangle(world, PANEL),
              rows: STATE_LABELS,
              columns: STATE_LABELS,
              rowTitle: 'From',
              columnTitle: 'To'
            })
          }
        ]
      : []
});
