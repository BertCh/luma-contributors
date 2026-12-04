// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCellWeights} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunLayer} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './cell-weights.parameters';

// Shuffled resolution-three pentagon disk and distant island from the headless fixture.
// The coordinates are schematic centers, in the same order as the packed cell IDs.
const CELLS = [
  ['837e06fffffffff', 0.24, 0.65],
  ['832834fffffffff', 0.87, 0.78],
  ['837e00fffffffff', 0.5, 0.5],
  ['837e02fffffffff', 0.49, 0.8],
  ['837e05fffffffff', 0.59, 0.21],
  ['837e04fffffffff', 0.31, 0.31],
  ['837e03fffffffff', 0.75, 0.57]
] as const;
const ROW_COUNT = CELLS.length;
const CAPACITY = ROW_COUNT ** 2;
const CELL_WORDS = Uint32Array.from(
  CELLS.flatMap(([id]) => {
    const cell = BigInt(`0x${id}`);
    return [Number(cell & 0xffffffffn), Number(cell >> 32n)];
  })
);

function getCenter(centers: Float32Array, row: number): [number, number] {
  return [centers[2 * row], centers[2 * row + 1]];
}

export default defineOperationRun({
  parameters,
  caption:
    'Schematic of a shuffled H3 pentagon disk and a distant island. Color shows CSR row degree.',
  createInputs: ({world}) => {
    const centers = Float32Array.from(CELLS.flatMap(([, x, y]) => [x * world.width, y]));
    return {centers, index: createPointIndex(centers), focus: {row: -1}};
  },
  build(builder, {centers}, values) {
    const positions = builder.upload('positions', 'float32x2', centers);
    const cells = builder.upload('cells', 'uint32x2', CELL_WORDS);
    const offsets = builder.allocate('offsets', 'uint32', ROW_COUNT + 1);
    const neighbors = builder.allocate('neighbors', 'uint32', CAPACITY);
    builder.graph.add(
      new GPUCellWeights({
        cells: cells.view,
        radius: values.radius,
        includeSelf: values.includeSelf === 1,
        output: {
          offsets: offsets.view,
          neighbors: neighbors.view,
          weights: builder.allocate('weights', 'float32', CAPACITY).view,
          costs: builder.allocate('costs', 'float32', CAPACITY).view,
          status: {
            count: builder.allocate('count', 'uint32', 1).view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {positions, offsets, neighbors}};
  },
  rebuildOn: ['radius', 'includeSelf'],
  async afterRun({outputs, read, upload}) {
    const [offsetBytes, neighborBytes] = await Promise.all([
      read(outputs.offsets),
      read(outputs.neighbors)
    ]);
    const offsets = new Uint32Array(offsetBytes.buffer, offsetBytes.byteOffset, ROW_COUNT + 1);
    const neighbors = new Uint32Array(neighborBytes.buffer, neighborBytes.byteOffset, CAPACITY);
    const degrees = new Float32Array(ROW_COUNT);
    const edges: number[] = [];
    for (let row = 0; row < ROW_COUNT; row++) {
      degrees[row] = offsets[row + 1] - offsets[row];
      for (let slot = offsets[row]; slot < offsets[row + 1]; slot++) {
        // This fixture has capacity for both directions. Draw each unordered link once.
        if (neighbors[slot] > row) edges.push(row, neighbors[slot]);
      }
    }
    return {
      offsets,
      neighbors,
      degrees: upload('row-degrees', 'float32', degrees),
      edges: edges.length ? upload('links', 'uint32x2', Uint32Array.from(edges)) : undefined
    };
  },
  draw({outputs, extra, extraIsCurrent}) {
    const layers: RunLayer[] = [
      {layer: 'dots', context: true, positions: outputs.positions, radius: 6}
    ];
    if (!extraIsCurrent) return layers;
    if (extra.edges) {
      layers.push({layer: 'segments', nodes: outputs.positions, edges: extra.edges, alpha: 0.55});
    }
    layers.push({
      layer: 'dots',
      positions: outputs.positions,
      values: extra.degrees,
      range: [0, ROW_COUNT],
      ramp: 'sequential',
      radius: 7
    });
    return layers;
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a cell',
    rest: [0.5, 0.5],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra, world}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.focus.row);
      inputs.focus.row = row;
      if (row < 0) return {};
      const center = getCenter(inputs.centers, row);
      const glyphs: RunGlyph[] = [{shape: 'dot', at: center}];
      if (!extra) return {focus: row, glyphs};
      const {offsets, neighbors} = extra;
      const degree = offsets[row + 1] - offsets[row];
      let hasSelf = false;
      for (let slot = offsets[row]; slot < offsets[row + 1]; slot++) {
        const neighbor = neighbors[slot];
        if (neighbor === row) {
          hasSelf = true;
          glyphs.push({shape: 'ring', at: center, radius: 0.035 * Math.min(world.width, 1)});
        } else {
          const to = getCenter(inputs.centers, neighbor);
          glyphs.push({shape: 'line', from: center, to}, {shape: 'dot', at: to});
        }
      }
      return {
        focus: row,
        glyphs,
        readout: `row ${row} · ${degree} links${hasSelf ? ' (self incl.)' : ''} · ${CELLS[row][0]}`
      };
    }
  }
});
