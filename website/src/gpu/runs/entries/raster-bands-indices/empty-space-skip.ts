// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUEmptySpaceSkipTraversalWGSL,
  GPU_EMPTY_SPACE_SKIP_MISSING,
  GPU_EMPTY_SPACE_SKIP_TICKS_PER_CELL,
  GPUEmptySpaceSkipField
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex, getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './empty-space-skip.parameters';
import {drawRaster} from './support/bands';

const ROWS = 28;
const REST = [55.5 / 64, 14.5 / ROWS] as const;
const TICKS = GPU_EMPTY_SPACE_SKIP_TICKS_PER_CELL;

export default defineOperationRun({
  parameters,
  rebuildOn: ['input.grid.width', 'output.chebyshevDistance'],
  caption: 'Synthetic occupancy. Colors show +x distance or Chebyshev clearance in cells.',
  createInputs: ({world}) => ({
    bounds: [0, 0, world.width, world.height] as const,
    aim: [REST[0] * world.width, (1 - REST[1]) * world.height] as [number, number]
  }),
  build(builder, inputs, values) {
    const columns = values['input.grid.width'];
    const cellCount = columns * ROWS;
    const {bounds} = inputs;
    // The GPU spec uses isolated blockers beyond a scan boundary. Widen them into visible walls.
    const occupancy = new Uint32Array(cellCount);
    const centers = new Float32Array(2 * cellCount);
    for (let cell = 0; cell < cellCount; cell++) {
      const column = cell % columns;
      const row = Math.floor(cell / columns);
      const horizontal = (column + 0.5) / columns;
      occupancy[cell] = Number(
        (horizontal > 0.67 && horizontal < 0.73 && row >= 10 && row <= 20) ||
          (horizontal > 0.34 && horizontal < 0.41 && row >= 3 && row <= 8) ||
          (horizontal > 0.44 && horizontal < 0.6 && row >= 23 && row <= 25) ||
          (horizontal > 0.84 && horizontal < 0.94 && row >= 4 && row <= 6)
      );
      centers.set(getRasterCellCenter(columns, ROWS, bounds, column, row), 2 * cell);
    }
    const occupied = builder.upload('occupancy', 'uint32', occupancy);
    const directions = builder.allocate('directions', 'uint32', 4 * cellCount);
    const box = values['output.chebyshevDistance']
      ? builder.allocate('chebyshev-distance', 'uint32', cellCount)
      : undefined;
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUEmptySpaceSkipField({
        input: {
          kind: 'raster',
          grid: {width: columns, height: ROWS},
          band: {
            id: 'occupancy',
            format: 'uint32',
            storage: {kind: 'buffer', values: occupied.view}
          }
        },
        output: {
          directionalDistances: directions.view,
          chebyshevDistance: box?.view,
          status: {complete: complete.view}
        }
      })
    );

    const startColumn = Math.floor(0.1 * columns);
    const startRow = Math.floor(REST[1] * ROWS);
    const pointIndex = createPointIndex(centers);
    const end = {cell: getRasterCell(columns, ROWS, bounds, ...inputs.aim).index};
    const endCell = builder.allocate('ray-end-cell', 'uint32', 1);
    const result = builder.allocate('ray-result', 'uint32', 4);
    const distance = builder.allocate('display-distance', 'uint32', cellCount);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-empty-space-skip',
          operation: 'EmptySpaceSkipDisplay',
          invocationCount: cellCount,
          bindings: [
            {name: 'directions', view: directions.view, type: 'u32', access: 'read'},
            ...(box
              ? [{name: 'boxDistances', view: box.view, type: 'u32', access: 'read'} as const]
              : []),
            {name: 'fieldComplete', view: complete.view, type: 'u32', access: 'read'},
            {name: 'rayEnd', view: endCell.view, type: 'u32', access: 'read'},
            {name: 'result', view: result.view, type: 'u32', access: 'read_write'},
            {name: 'distance', view: distance.view, type: 'u32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `
fn emptySpaceSkipReadDirection(word: u32) -> u32 {
  return directions[directionsOffset + word];
}
${box ? 'fn emptySpaceSkipReadChebyshev(cell: u32) -> u32 { return boxDistances[boxDistancesOffset + cell]; }' : ''}
${getGPUEmptySpaceSkipTraversalWGSL(Boolean(box))}`,
          body: /* wgsl */ `
distance[distanceOffset + index] = ${box ? 'emptySpaceSkipReadChebyshev(index)' : 'emptySpaceSkipReadDirection(4u * index + 1u)'};
if (index == 0u) {
  let endIndex = rayEnd[rayEndOffset];
  let dimensions = vec3u(${columns}u, ${ROWS}u, 1u);
  let start = vec3i(${(startColumn + 0.5) * TICKS}, ${(startRow + 0.5) * TICKS}, 0);
  let end = vec3i(i32(endIndex % dimensions.x) * ${TICKS} + ${TICKS / 2}, i32(endIndex / dimensions.x) * ${TICKS} + ${TICKS / 2}, 0);
  let certified = fieldComplete[fieldCompleteOffset];
  let plain = traceEmptySpaceSkipField(start, end, dimensions, 4u, certified, false);
  let skipped = traceEmptySpaceSkipField(start, end, dimensions, 4u, certified, true);
  result[resultOffset] = endIndex;
  result[resultOffset + 1u] = skipped.cellIndex;
  result[resultOffset + 2u] = skipped.iterationCount;
  result[resultOffset + 3u] = plain.iterationCount;
}`
        })
      ]
    });
    return {
      outputs: {
        columns,
        rows: ROWS,
        occupied,
        distance,
        result,
        startColumn,
        startRow,
        pointIndex,
        end
      },
      update: () => endCell.write(Uint32Array.of(end.cell))
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the ray',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const {columns, rows, result, startColumn, startRow, pointIndex, end} = outputs;
      const cell = chooseSticky(pointIndex, pointer.x, pointer.y, end.cell);
      const rerun = cell !== end.cell;
      inputs.aim = [pointer.x, pointer.y];
      end.cell = cell;
      const center = (index: number) =>
        getRasterCellCenter(
          columns,
          rows,
          inputs.bounds,
          index % columns,
          Math.floor(index / columns)
        );
      const start = getRasterCellCenter(columns, rows, inputs.bounds, startColumn, startRow);
      const endpoint = center(cell);
      const trace = peek(result);
      const current = trace?.[0] === cell && trace[3] > 0 ? trace : null;
      const hit =
        current && current[1] !== GPU_EMPTY_SPACE_SKIP_MISSING ? center(current[1]) : null;
      const glyphs: RunGlyph[] = [
        {shape: 'line', from: start, to: endpoint},
        {shape: 'crosshair', at: endpoint}
      ];
      if (hit) {
        const halfWidth = inputs.bounds[2] / (2 * columns);
        const halfHeight = inputs.bounds[3] / (2 * rows);
        glyphs.push({
          shape: 'box',
          minimum: [hit[0] - halfWidth, hit[1] - halfHeight],
          maximum: [hit[0] + halfWidth, hit[1] + halfHeight]
        });
      }
      return {
        rerun,
        glyphs,
        readout: current
          ? `${hit ? 'Hit' : 'Miss'} · ${current[2]} vs ${current[3]} cells (skip/plain)`
          : 'Tracing ray'
      };
    }
  },
  draw: ({outputs}) => [
    drawRaster(outputs, outputs.occupied, {context: true, range: [0, 1]}),
    drawRaster(outputs, outputs.distance, {range: [0, 20], ramp: 'sequential'})
  ]
});
