// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUS2CoveringMinimization} from '@luma-contributors/analysis/geospatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './s2-covering-minimization.parameters';
import {addKernel} from './support/kernels';

const COLUMNS = 16;
const ROWS = 8;
const FACES = [0, 2, 5];
const RETAINED_RED = 0.08;
const ADDED_RED = 0.8;

// Level 0–2 fixture keys have zero low words. The path is the base-four Hilbert index.
function getHighWord(face: number, level: number, path: number): number {
  return face * 2 ** 29 + (2 * path + 1) * 2 ** (28 - 2 * level);
}

// The headless cross-face priority fixture, in the same unsorted order.
const INPUT_CELLS = Uint32Array.of(
  0,
  getHighWord(5, 2, 14),
  0,
  getHighWord(0, 1, 2),
  0,
  getHighWord(2, 2, 2),
  0,
  getHighWord(0, 1, 0),
  0,
  getHighWord(5, 2, 12),
  0,
  getHighWord(2, 2, 0)
);

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumCellCount', 'mode'],
  caption:
    'Three S2 faces in Hilbert index order. Blue retains input coverage, gold adds coverage, and muted blue marks omitted input.',
  createInputs: ({world}) => {
    const grid = new Uint32Array(COLUMNS * ROWS * 2);
    const context = new Float32Array(COLUMNS * ROWS * 4);
    for (const [panel, face] of FACES.entries()) {
      for (let path = 0; path < 16; path++) {
        const row = 2 + Math.floor(path / 4);
        const column = 1 + panel * 5 + (path % 4);
        const index = row * COLUMNS + column;
        const inInput =
          (face === 0 && (path < 4 || (path >= 8 && path < 12))) ||
          (face === 2 && (path === 0 || path === 2)) ||
          (face === 5 && (path === 12 || path === 14));
        grid.set([getHighWord(face, 2, path), Number(inInput)], index * 2);
        context.set(inInput ? [0.12, 0.19, 0.25, 0.7] : [0.03, 0.05, 0.08, 0.2], index * 4);
      }
    }
    return {grid, context, bounds: [0, 0, world.width, world.height] as const};
  },
  build(builder, inputs, values) {
    const inputCapacity = INPUT_CELLS.length / 2;
    const maximumCellCount = values.maximumCellCount;
    const cells = builder.allocate('minimized-cells', 'uint32x2', maximumCellCount);
    const count = builder.allocate('count', 'uint32', 1);
    const overflow = builder.allocate('overflow', 'uint32', 1);
    const inputCounts = Uint32Array.of(inputCapacity, inputCapacity);
    builder.graph.add(
      new GPUS2CoveringMinimization({
        mode: values.mode === 0 ? 'exterior' : 'interior',
        inputCapacity,
        maximumCellCount,
        input: {
          cells: builder.upload('input-cells', 'uint32x2', INPUT_CELLS).view,
          counts: builder.upload('input-counts', 'uint32x2', inputCounts).view,
          status: builder.upload('producer-status', 'uint32', Uint32Array.of(0)).view
        },
        output: {
          cells: cells.view,
          status: {
            count: count.view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: overflow.view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    const colors = builder.allocate('coverage-colors', 'float32x4', COLUMNS * ROWS);
    const displayCells = builder.upload('display-cells', 'uint32x2', inputs.grid);
    addKernel(builder, {
      id: 'display-s2-coverage',
      invocationCount: COLUMNS * ROWS,
      bindings: [
        {name: 'displayCells', buffer: displayCells, access: 'read'},
        {name: 'minimizedCells', buffer: cells, access: 'read'},
        {name: 'publishedCount', buffer: count, access: 'read'},
        {name: 'colors', buffer: colors, access: 'read_write'}
      ],
      // Shade display cells from the published prefix. This fixture uses only level 0–2 keys.
      body: /* wgsl */ `
  let displayBase = displayCellsOffset + index * 2u;
  let leafWord = displayCells[displayBase];
  let wasCovered = displayCells[displayBase + 1u] == 1u;
  var color = vec4<f32>(0.0);
  if (leafWord != 0u) {
    for (var cellIndex = 0u; cellIndex < publishedCount[publishedCountOffset]; cellIndex++) {
      let highWord = minimizedCells[minimizedCellsOffset + cellIndex * 2u + 1u];
      let marker = 1u << countTrailingZeros(highWord);
      if (leafWord > highWord - marker && leafWord < highWord + marker) {
        color = select(vec4<f32>(${ADDED_RED}, 0.42, 0.04, 1.0),
                       vec4<f32>(${RETAINED_RED}, 0.32, 0.71, 1.0), wasCovered);
        break;
      }
    }
  }
  let colorBase = colorsOffset + index * 4u;
  colors[colorBase] = color.r;
  colors[colorBase + 1u] = color.g;
  colors[colorBase + 2u] = color.b;
  colors[colorBase + 3u] = color.a;`
    });
    const context = builder.upload('input-coverage', 'float32x4', inputs.context);
    return {outputs: {colors, count, overflow, context}};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a cell',
    rest: [0.41, 0.3125],
    resolve(pointer, {inputs, outputs, peek}) {
      const {column, row, index} = getRasterCell(
        COLUMNS,
        ROWS,
        inputs.bounds,
        pointer.x,
        pointer.y
      );
      const colors = peek(outputs.colors);
      const count = peek(outputs.count)?.[0];
      const overflow = peek(outputs.overflow)?.[0];
      if (!inputs.grid[index * 2]) {
        return {
          readout:
            count === undefined
              ? 'Reading cover…'
              : `${count} cells${overflow ? ' · overflow' : ''}`
        };
      }
      const face = FACES[Math.floor((column - 1) / 5)];
      const wasCovered = inputs.grid[index * 2 + 1] === 1;
      const coverageLabels = wasCovered ? ['omitted', 'retained'] : ['empty', 'added'];
      const coverage = colors
        ? coverageLabels[Number(colors[index * 4 + 3] > 0)]
        : 'reading cover…';
      return {
        glyphs: [
          {shape: 'crosshair', at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, column, row)}
        ],
        readout: `Face ${face} · ${coverage}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.context, columns: COLUMNS, rows: ROWS},
    {layer: 'image', colors: outputs.colors, columns: COLUMNS, rows: ROWS}
  ]
});
