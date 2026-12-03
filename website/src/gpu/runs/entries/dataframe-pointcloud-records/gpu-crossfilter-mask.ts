// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCrossfilterMaskBackend,
  LadderCoordinator
} from '@luma-contributors/lenses/computation-views';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importBufferView} from '../../../demos/kit';
import {defineOperationRun} from '../../define-run';
import {findParameter, snapToParameter} from '../../interaction';
import {parameters} from './gpu-crossfilter-mask.parameters';

const KEY_SPACE = 'rows';
const VIEW_ID = 'scatterplot';
const SELECTION_ID = 'filter';
const COLUMN_COUNT = 16;
const ROW_COUNT = 10;
const POINT_COUNT = COLUMN_COUNT * ROW_COUNT;
const PLOT_MINIMUM = 0.04;
const PLOT_MAXIMUM = 0.96;
const horizontalMinimum = findParameter(parameters, 'range[0]');
const verticalMaximum = findParameter(parameters, 'range[1]');

export default defineOperationRun({
  parameters,
  caption: 'Bright points meet both range clauses in the GPU selection.',
  createInputs({random, world}) {
    const xValues = new Float32Array(POINT_COUNT);
    const yValues = new Float32Array(POINT_COUNT);
    const positions = new Float32Array(POINT_COUNT * 2);
    for (let point = 0; point < POINT_COUNT; point++) {
      xValues[point] =
        0.08 + ((point % COLUMN_COUNT) + 0.2 + 0.6 * random()) * (0.84 / COLUMN_COUNT);
      yValues[point] =
        0.08 + (Math.floor(point / COLUMN_COUNT) + 0.2 + 0.6 * random()) * (0.84 / ROW_COUNT);
      positions[2 * point] = xValues[point] * world.width;
      positions[2 * point + 1] = yValues[point];
    }
    return {xValues, yValues, positions};
  },
  build(builder, {xValues, yValues, positions}) {
    // The backend owns compilation and submission of its dedicated view graph.
    const graph = new GPUCommandGraph(builder.device, {id: 'selection-view'});
    const mask = builder.allocate('selected', 'uint32', POINT_COUNT);
    const output = importBufferView(graph, mask.id, mask.buffer, mask.format, mask.length);
    const clauses = [
      {source: 'horizontal-brush', field: 'x', values: xValues},
      {source: 'vertical-brush', field: 'y', values: yValues}
    ].map(({source, field, values}) => {
      const column = builder.upload(field, 'float32', values);
      const input = importBufferView(graph, column.id, column.buffer, column.format, column.length);
      return {source, keySpace: KEY_SPACE, field, input};
    });
    const maskBackend = builder.own(
      new GPUCrossfilterMaskBackend({
        keySpaces: {[KEY_SPACE]: POINT_COUNT},
        views: [
          {selectionId: SELECTION_ID, viewId: VIEW_ID, keySpace: KEY_SPACE, graph, output, clauses}
        ]
      })
    );
    const coordinator = builder.own(new LadderCoordinator({maskBackend}));
    coordinator.registerKeySpace(KEY_SPACE, POINT_COUNT);
    return {
      outputs: {positions: builder.upload('positions', 'float32x2', positions), mask},
      update(values) {
        const ranges = [
          [values['range[0]'], PLOT_MAXIMUM],
          [PLOT_MINIMUM, values['range[1]']]
        ] as const;
        for (const [index, {source, keySpace, field}] of clauses.entries()) {
          coordinator.addClause(SELECTION_ID, {
            source,
            keySpace,
            label: `${field} brush`,
            predicate: {kind: 'range', field, range: ranges[index]}
          });
        }
        const result = coordinator.resolveMask(SELECTION_ID, KEY_SPACE, {
          viewId: VIEW_ID,
          keyCount: POINT_COUNT
        });
        if (result.status !== 'ok') {
          throw new Error(
            result.status === 'unknown' ? result.reason : 'No applicable range clauses'
          );
        }
      }
    };
  },
  interaction: {
    kind: 'window',
    hint: 'brush the points',
    rest: [horizontalMinimum.default, 1 - verticalMaximum.default],
    resolve(pointer, {world}) {
      const lower = snapToParameter(horizontalMinimum, pointer.unitX);
      const upper = snapToParameter(verticalMaximum, 1 - pointer.unitY);
      return {
        values: {'range[0]': lower, 'range[1]': upper},
        glyphs: [
          {
            shape: 'box',
            minimum: [lower * world.width, PLOT_MINIMUM],
            maximum: [PLOT_MAXIMUM * world.width, upper]
          }
        ],
        readout: `x ≥ ${lower.toFixed(2)} · y ≤ ${upper.toFixed(2)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 2.5},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.mask,
      range: [0, 1],
      ramp: 'sequential',
      fade: true,
      radius: 4
    }
  ]
});
