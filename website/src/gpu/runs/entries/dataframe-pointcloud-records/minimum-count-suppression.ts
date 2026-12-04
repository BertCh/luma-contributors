// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_MINIMUM_COUNT_SUPPRESSION_ROW_STATUS,
  GPUMinimumCountSuppression,
  getGPUMinimumCountSuppressionParameters
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './minimum-count-suppression.parameters';

const PUBLICATION_PANEL = [0.05, 0.33, 0.47, 0.79] as const;
const VALUE_PANEL = [0.53, 0.33, 0.95, 0.79] as const;
const ROW_STATUS = GPU_MINIMUM_COUNT_SUPPRESSION_ROW_STATUS;
const GRID = {columns: 4, rows: 2};

export default defineOperationRun({
  parameters,
  caption: 'Synthetic groups. Repeated contributions count once per person in each group.',
  createInputs: () => ({
    // From the grouped Arrow fixture: repeats, a genuine zero, a masked value and a compact tail.
    groupRows: Uint32Array.of(1, 0, 2, 1, 0, 3, 1, 4, 2, 0, 5, 3, 4, 5, 0, 1, 0xffffffff, 1),
    personIds: Uint32Array.of(
      7,
      42,
      3,
      42,
      42,
      9,
      7,
      11,
      4,
      42,
      20,
      12,
      12,
      21,
      91,
      42,
      0xffffffff,
      55
    ),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 0, 1),
    aggregates: Float32Array.of(6, 3, 0, Number.NaN, 9, 10, 12, 99),
    geometry: Uint32Array.of(1, 2, 1, 1, 0, 1, 1, 1),
    sourceCount: Uint32Array.of(7)
  }),
  build(builder, inputs) {
    const groupCount = inputs.aggregates.length;
    const threshold = builder.allocate('threshold', 'uint32', 1);
    const aggregateValidity = builder.allocate('aggregate-validity', 'uint32', groupCount);
    const geometry = builder.upload('geometry', 'uint32', inputs.geometry);
    const published = builder.allocate('published', 'float32', groupCount);
    const rowStatus = builder.allocate('row-status', 'uint32', groupCount);
    builder.graph.add(
      new GPUMinimumCountSuppression({
        values: builder.upload('aggregates', 'float32', inputs.aggregates).view,
        groupRows: builder.upload('group-rows', 'uint32', inputs.groupRows).view,
        personIds: builder.upload('people', 'uint32', inputs.personIds).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        aggregateValidity: aggregateValidity.view,
        geometryMask: geometry.view,
        sourceStatus: {count: builder.upload('source-count', 'uint32', inputs.sourceCount).view},
        parameters: threshold.view,
        output: {
          values: published.view,
          rowStatus: rowStatus.view,
          validity: builder.allocate('validity', 'uint32', groupCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {geometry, published, rowStatus},
      update(values) {
        threshold.write(getGPUMinimumCountSuppressionParameters(values.minimumPersonCount).values);
        aggregateValidity.write(Uint32Array.of(1, 9, 1, 1, 1, values.aggregateValidity, 1, 1));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'adjust person threshold',
    x: 'minimumPersonCount'
  }),
  draw: ({outputs}) => [
    {layer: 'raster', ...GRID, panel: PUBLICATION_PANEL, values: outputs.geometry, context: true},
    {layer: 'raster', ...GRID, panel: PUBLICATION_PANEL, values: outputs.rowStatus},
    {layer: 'raster', ...GRID, panel: VALUE_PANEL, values: outputs.published, range: [0, 10]},
    {
      layer: 'text',
      labels: [
        {text: 'Publication state', space: 'canvas', at: [0.26, 0.14], role: 'title'},
        {text: 'Released value', space: 'canvas', at: [0.74, 0.14], role: 'title'},
        {text: 'Absent', space: 'canvas', at: [0.13, 0.75], swatch: ROW_STATUS.absent},
        {text: 'Invalid', space: 'canvas', at: [0.33, 0.75], swatch: ROW_STATUS.invalid},
        {text: 'Suppressed', space: 'canvas', at: [0.58, 0.75], swatch: ROW_STATUS.suppressed},
        {text: 'Published', space: 'canvas', at: [0.85, 0.75], swatch: ROW_STATUS.published}
      ]
    }
  ]
});
