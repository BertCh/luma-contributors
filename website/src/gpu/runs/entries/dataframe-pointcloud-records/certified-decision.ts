// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCertifiedDecisionParameterValues,
  GPUCertifiedDecision
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createLegend} from '../../text';
import {addIntegerToFloat} from './_lib/convert';
import {parameters} from './certified-decision.parameters';

const COLUMNS = 64;
const ROWS = 40;
const ROW_COUNT = COLUMNS * ROWS;
const THRESHOLD_ERROR = 1 / 64;

type Outputs = {source: RunBuffer<'float32'>; count: RunBuffer<'uint32'>; classes: RunBuffer};

export default defineOperationRun<Float32Array, Outputs>({
  parameters,
  caption: 'Synthetic estimates. Rows with overlapping bounds are queued for CPU recheck.',
  createInputs: () =>
    Float32Array.from({length: ROW_COUNT}, (_, index) => {
      const column = ((index % COLUMNS) + 0.5) / COLUMNS;
      const row = (Math.floor(index / COLUMNS) + 0.5) / ROWS;
      return 0.14 + 0.72 * column + 0.13 * Math.sin(2 * Math.PI * (row + 0.5 * column));
    }),
  build(builder, estimates) {
    const packedRows = new Float32Array(4 * ROW_COUNT);
    for (let row = 0; row < ROW_COUNT; row++) {
      packedRows[4 * row] = estimates[row];
      packedRows[4 * row + 3] = THRESHOLD_ERROR;
    }
    const packedWords = getGPUCertifiedDecisionParameterValues('threshold', packedRows);
    const parameterBuffer = builder.allocate('parameters', 'uint32', packedWords.length);
    const source = builder.upload('estimates', 'float32', estimates);
    const decisions = builder.allocate('decisions', 'sint32', ROW_COUNT);
    const ids = builder.allocate('uncertain-ids', 'uint32', ROW_COUNT);
    const count = builder.allocate('uncertain-count', 'uint32', 1);
    const scalarView = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUCertifiedDecision({
        kind: 'threshold',
        parameters: parameterBuffer.view,
        output: {
          decisions: decisions.view,
          uncertain: {
            ids: ids.view,
            status: {
              count: count.view,
              requiredCount: scalarView('required-count'),
              overflow: scalarView('overflow')
            }
          },
          status: {
            unresolvedCount: scalarView('unresolved-count'),
            complete: scalarView('complete')
          }
        }
      })
    );
    return {
      outputs: {source, count, classes: addIntegerToFloat(builder, 'draw-decisions', decisions)},
      update: ({threshold, estimateError}) => {
        for (let row = 0; row < ROW_COUNT; row++) {
          packedRows[4 * row + 1] = threshold;
          packedRows[4 * row + 2] = estimateError;
        }
        parameterBuffer.write(packedWords);
      }
    };
  },
  interaction: bindAxes<Float32Array, Outputs>(parameters, {
    kind: 'pad',
    hint: 'threshold and error',
    x: 'threshold',
    y: 'estimateError',
    decorate: ({threshold, estimateError}, pointer, {outputs, peek}) => {
      const count = peek(outputs.count)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          count === undefined
            ? `threshold ${threshold.toFixed(2)} · error ${estimateError.toFixed(2)}`
            : `CPU recheck ${count} / ${ROW_COUNT} · threshold ${threshold.toFixed(2)}`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.source,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.classes,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 2],
      ramp: 'categorical',
      alpha: 0.94
    },
    {
      layer: 'text',
      ...createLegend({
        entries: [
          // The categorical ramp clamps the negative sign to its first swatch.
          {label: 'Below', swatch: 0},
          {label: 'Above', swatch: 1},
          {label: 'CPU recheck', swatch: 2}
        ]
      })
    }
  ]
});
