// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  GPUActiveSet
} from '@luma-contributors/analysis/analysis-core';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './active-set.parameters';

const COLUMNS = 36;
const ROWS = 24;
const ROW_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  rebuildOn: ['output.ids.length', 'workgroupSize'],
  caption: 'Move the ring to select rows. Colors show workgroups consuming the retained prefix.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = Array.from({length: ROW_COUNT}, (_, index) =>
      getRasterCellCenter(COLUMNS, ROWS, bounds, index % COLUMNS, Math.floor(index / COLUMNS))
    );
    return {
      centers,
      cellIndex: createPointIndex(centers.flat()),
      selection: new Uint32Array(ROW_COUNT),
      selectedCell: (ROWS / 2) * COLUMNS + COLUMNS / 2
    };
  },
  build(builder, inputs, values) {
    const capacity = values['output.ids.length'];
    const workgroupSize = 2 ** (3 + values.workgroupSize);
    const mask = builder.allocate('mask', 'uint32', ROW_COUNT);
    const ids = builder.allocate('ids', 'uint32', capacity);
    const count = builder.allocate('count', 'uint32', 1);
    const requiredCount = builder.allocate('required-count', 'uint32', 1);
    const overflow = builder.allocate('overflow', 'uint32', 1);
    const groups = builder.allocate('groups', 'uint32', ROW_COUNT);
    const {graph} = builder;
    const activeSet = new GPUActiveSet({
      mask: mask.view,
      workgroupSize,
      output: {
        ids: ids.view,
        status: {count: count.view, overflow: overflow.view, requiredCount: requiredCount.view}
      }
    });
    graph.add(activeSet);
    const dispatch = activeSet.getDispatch(graph);
    graph.add(dispatch.updateNode);
    graph.add(
      createFillNode(graph, {
        id: 'clear-groups',
        operation: 'active-set-display',
        view: groups.view,
        type: 'u32',
        value: '0xffffffffu'
      })
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'color-dispatched-rows',
        operation: 'active-set-display',
        invocationCount: capacity,
        workgroupSize,
        condition: dispatch.condition,
        extraResources: [{buffer: dispatch.condition.buffer, usage: 'indirect'}],
        bindings: [
          getWGSLKernelBinding('ids', ids.view),
          getWGSLKernelBinding('count', count.view),
          getWGSLKernelBinding('groups', groups.view, 'read_write')
        ],
        body: `
if (index >= count[countOffset]) { return; }
let sourceRow = ids[idsOffset + index];
groups[groupsOffset + sourceRow] = index / ${workgroupSize}u;`
      })
    );
    return {
      outputs: {mask, groups, count, requiredCount},
      update() {
        const selectedColumn = inputs.selectedCell % COLUMNS;
        const selectedRow = Math.floor(inputs.selectedCell / COLUMNS);
        for (let index = 0; index < ROW_COUNT; index++) {
          const distance = Math.hypot(
            (index % COLUMNS) - selectedColumn,
            Math.floor(index / COLUMNS) - selectedRow
          );
          inputs.selection[index] = Number(distance >= 4 && distance <= 8);
        }
        mask.write(inputs.selection);
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move selection ring',
    rest: [(COLUMNS / 2 + 0.5) / COLUMNS, (ROWS / 2 + 0.5) / ROWS],
    resolve(pointer, {inputs, outputs, peek}) {
      const selectedCell = chooseSticky(
        inputs.cellIndex,
        pointer.x,
        pointer.y,
        inputs.selectedCell
      );
      const rerun = selectedCell !== inputs.selectedCell;
      inputs.selectedCell = selectedCell;
      const column = selectedCell % COLUMNS;
      const row = Math.floor(selectedCell / COLUMNS);
      const count = peek(outputs.count)?.[0];
      const requiredCount = peek(outputs.requiredCount)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: inputs.centers[selectedCell]}],
        readout:
          count === undefined || requiredCount === undefined
            ? `Cell ${column}, ${row}`
            : `${count}/${requiredCount} rows retained`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.mask,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'grey',
      range: [0, 1],
      context: true
    },
    {layer: 'raster', values: outputs.groups, columns: COLUMNS, rows: ROWS}
  ]
});
