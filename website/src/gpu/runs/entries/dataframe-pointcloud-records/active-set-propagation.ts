// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  GPUActiveSetPropagation
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './active-set-propagation.parameters';

const GRID = {width: 39, height: 25};
const CELL_COUNT = GRID.width * GRID.height;
const DISPATCH_MODES = ['active-set', 'adaptive', 'whole-grid'] as const;
const WORK_CHART = [0.74, 0.43, 0.94, 0.91] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'dispatchMode'],
  caption:
    'Move the seed edges. The bar shows logical cell visits as a share of whole-grid visits.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = Array.from({length: CELL_COUNT}, (_, index) =>
      getRasterCellCenter(
        GRID.width,
        GRID.height,
        bounds,
        index % GRID.width,
        Math.floor(index / GRID.width)
      )
    );
    const mask = Uint32Array.from({length: CELL_COUNT}, (_, index) => {
      const column = index % GRID.width;
      const row = Math.floor(index / GRID.width);
      return Number(!(column >= 25 && column <= 29 && row >= 15 && row <= 18));
    });
    return {
      centers,
      cellIndex: createPointIndex(centers.flat()),
      mask,
      seeds: new Uint32Array(CELL_COUNT),
      selectedCell: 14 * GRID.width + 12
    };
  },
  build(builder, inputs, values) {
    const mask = builder.upload('mask', 'uint32', inputs.mask);
    const seeds = builder.allocate('seed-mask', 'uint32', CELL_COUNT);
    const arrivals = builder.allocate('arrivals', 'uint32', CELL_COUNT);
    const iterationCount = builder.allocate('iteration-count', 'uint32', 1);
    const processedCellCount = builder.allocate('processed-cell-count', 'uint32', 1);
    const workShare = builder.allocate('work-share', 'float32', 1);
    builder.graph.add(
      new GPUActiveSetPropagation({
        grid: GRID,
        mask: mask.view,
        seedMask: seeds.view,
        maximumIterations: values.maximumIterations,
        dispatchMode: DISPATCH_MODES[values.dispatchMode],
        output: {
          arrivalIterations: arrivals.view,
          status: {
            iterationCount: iterationCount.view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            activeCellCount: builder.allocate('active-cell-count', 'uint32', 1).view,
            processedCellCount: processedCellCount.view,
            wholeGridIterationCount: builder.allocate('whole-grid-iteration-count', 'uint32', 1)
              .view
          }
        }
      })
    );
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'normalize-work-share',
        operation: 'active-set-propagation-display',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('processed', processedCellCount.view),
          getWGSLKernelBinding('rounds', iterationCount.view),
          getWGSLKernelBinding('share', workShare.view, 'read_write')
        ],
        body: `
let denseVisitCount = f32(rounds[roundsOffset]) * ${CELL_COUNT}.0;
share[shareOffset] = f32(processed[processedOffset]) / max(1.0, denseVisitCount);`
      })
    );
    return {
      outputs: {mask, arrivals, workShare},
      update() {
        const selectedColumn = inputs.selectedCell % GRID.width;
        const selectedRow = Math.floor(inputs.selectedCell / GRID.width);
        // Fill behind the orthogonal seed edges so adaptive starts dense at rest.
        for (let index = 0; index < CELL_COUNT; index++) {
          const column = index % GRID.width;
          const row = Math.floor(index / GRID.width);
          inputs.seeds[index] = Number(column <= selectedColumn || row <= selectedRow);
        }
        seeds.write(inputs.seeds);
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move seed edges',
    rest: [12.5 / GRID.width, 14.5 / GRID.height],
    resolve(pointer, {inputs, outputs, peek}) {
      const selectedCell = chooseSticky(
        inputs.cellIndex,
        pointer.x,
        pointer.y,
        inputs.selectedCell
      );
      const rerun = selectedCell !== inputs.selectedCell;
      inputs.selectedCell = selectedCell;
      const column = selectedCell % GRID.width;
      const row = Math.floor(selectedCell / GRID.width);
      const share = peek(outputs.workShare)?.[0];
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: inputs.centers[selectedCell]
          }
        ],
        readout:
          share === undefined
            ? `Seed edges ${column}, ${row}`
            : `${Math.round(share * 100)}% of whole-grid visits`
      };
    }
  },
  draw: ({outputs, values}) => [
    {
      layer: 'raster',
      values: outputs.mask,
      columns: GRID.width,
      rows: GRID.height,
      ramp: 'grey',
      range: [0, 1],
      context: true
    },
    {
      layer: 'raster',
      values: outputs.arrivals,
      columns: GRID.width,
      rows: GRID.height,
      ramp: 'sequential',
      range: [0, Math.max(1, values.maximumIterations)]
    },
    {layer: 'chart', kind: 'bars', values: outputs.workShare, rectangle: WORK_CHART, range: [0, 1]}
  ]
});
