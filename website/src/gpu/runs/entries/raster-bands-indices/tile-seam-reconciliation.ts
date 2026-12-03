// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTileSeamReconciliation,
  GPU_TILE_SEAM_NO_LABEL,
  makeGPURasterMetadata,
  type GPUTileSeamReconciliationTile
} from '@luma-contributors/analysis/raster-analysis';
import {createGPUCopyCommandNode} from '@luma.gl/graph/gpu-core';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './tile-seam-reconciliation.parameters';
import {drawRaster} from './support/bands';
import {getCellBox, getCellCenter} from './support/gestures';
import {HIGHLIGHT_CATEGORIES} from './support/labels';

const COLUMNS = 21;
const ROWS = 15;
const SEAM_COLUMN = 13;
const SEAM_ROW = 7;
const BACKGROUND = GPU_TILE_SEAM_NO_LABEL;

// The bottom-right tile precedes the bottom-left tile so their join can take a second round.
const TILE_BOUNDS = [
  [0, 0, SEAM_COLUMN, SEAM_ROW],
  [SEAM_COLUMN, SEAM_ROW, COLUMNS, ROWS],
  [0, SEAM_ROW, SEAM_COLUMN, ROWS],
  [SEAM_COLUMN, 0, COLUMNS, SEAM_ROW]
] as const satisfies readonly GPUTileSeamReconciliationTile['pixelBounds'][];

// Enlarged corner and one-round exhaustion fixtures. Each rectangle is one local region.
const REGIONS = [
  {bounds: [1, 1, 10, SEAM_ROW], category: 6, label: 0},
  {bounds: [10, 3, SEAM_COLUMN, SEAM_ROW], category: 9, label: 1},
  {bounds: [SEAM_COLUMN, SEAM_ROW, 18, 10], category: 9, label: 0},
  {bounds: [SEAM_COLUMN, 10, 20, 14], category: 6, label: 1},
  {bounds: [1, SEAM_ROW, SEAM_COLUMN, 14], category: 6, label: 0},
  {bounds: [15, 1, 20, 5], category: 7, label: 0}
];

export default defineOperationRun({
  parameters,
  rebuildOn: ['connectivity', 'maximumIterations'],
  buildCache: 5,
  caption: 'Compare corner joins and probe the global labels written across tile seams.',
  createInputs({world}) {
    const shape = {columns: COLUMNS, rows: ROWS};
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: [world.width / COLUMNS, world.height / ROWS],
      origin: [0, world.height]
    });
    const classes = new Uint32Array(COLUMNS * ROWS).fill(BACKGROUND);
    const centers = new Float32Array(classes.length * 2);
    for (let cell = 0; cell < classes.length; cell++) {
      centers.set(
        getCellCenter(shape, world, cell % COLUMNS, Math.floor(cell / COLUMNS)),
        cell * 2
      );
    }
    const tiles = TILE_BOUNDS.map(pixelBounds => {
      const [minimumColumn, minimumRow, maximumColumn, maximumRow] = pixelBounds;
      const width = maximumColumn - minimumColumn;
      const height = maximumRow - minimumRow;
      const tileClasses = new Uint32Array(width * height).fill(BACKGROUND);
      const labels = tileClasses.slice();
      for (const {bounds, category, label} of REGIONS) {
        const [left, top, right, bottom] = bounds;
        for (let row = Math.max(top, minimumRow); row < Math.min(bottom, maximumRow); row++) {
          for (
            let column = Math.max(left, minimumColumn);
            column < Math.min(right, maximumColumn);
            column++
          ) {
            const index = (row - minimumRow) * width + column - minimumColumn;
            labels[index] = label;
            tileClasses[index] = category;
            classes[row * COLUMNS + column] = category;
          }
        }
      }
      return {pixelBounds, width, height, labels, classes: tileClasses};
    });
    const seamX = (SEAM_COLUMN / COLUMNS) * world.width;
    const seamY = (1 - SEAM_ROW / ROWS) * world.height;
    const seams = Float32Array.of(seamX, 0, seamX, world.height, 0, seamY, world.width, seamY);
    return {...shape, grid, classes, tiles, seams, centers: createPointIndex(centers), probe: -1};
  },
  build(builder, inputs, values) {
    const {graph} = builder;
    const tiles = inputs.tiles.map(
      ({pixelBounds, labels, classes}, index): GPUTileSeamReconciliationTile => ({
        pixelBounds,
        labels: {
          id: 'labels',
          format: 'uint32',
          storage: {
            kind: 'buffer',
            values: builder.upload(`labels-${index}`, 'uint32', labels).view
          }
        },
        classes: {
          id: 'classes',
          format: 'uint32',
          storage: {
            kind: 'buffer',
            values: builder.upload(`classes-${index}`, 'uint32', classes).view
          }
        }
      })
    );
    const tileOutputs = inputs.tiles.map(({labels}, index) => ({
      labels: builder.allocate(`reconciled-${index}`, 'uint32', labels.length).view,
      validity: builder.allocate(`validity-${index}`, 'uint32', labels.length).view
    }));
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1);
    const iterations = scalar('iteration-count');
    const limitReached = scalar('iteration-limit-reached');
    graph.add(
      new GPUTileSeamReconciliation({
        grid: inputs.grid,
        tiles,
        connectivity: values.connectivity === 0 ? 4 : 8,
        maximumIterations: values.maximumIterations,
        output: {
          tiles: tileOutputs,
          status: {
            iterationCount: iterations.view,
            iterationLimitReached: limitReached.view,
            converged: scalar('converged').view,
            complete: scalar('complete').view,
            inputIncomplete: scalar('input-incomplete').view
          }
        }
      })
    );
    const labels = builder.allocate('label-mosaic', 'uint32', inputs.classes.length);
    // Copy the GPU-written tile rows into a display plane in the input affine's row order.
    for (const [index, {pixelBounds, width, height}] of inputs.tiles.entries()) {
      const [minimumColumn, minimumRow] = pixelBounds;
      const source = tileOutputs[index].labels;
      const destination = labels.view;
      graph.add(
        createGPUCopyCommandNode({
          id: `draw-tile-${index}`,
          resources: [
            {buffer: source, usage: 'copy-source'},
            {buffer: destination, usage: 'copy-destination'}
          ],
          compile: () => ({
            encode: ({commandEncoder, getBuffer}) => {
              const sourceBuffer = getBuffer(source);
              const destinationBuffer = getBuffer(destination);
              const rowBytes = width * source.rowByteLength;
              for (let row = 0; row < height; row++) {
                commandEncoder.copyBufferToBuffer({
                  sourceBuffer,
                  sourceOffset: source.byteOffset + row * rowBytes,
                  destinationBuffer,
                  destinationOffset:
                    destination.byteOffset +
                    ((minimumRow + row) * COLUMNS + minimumColumn) * destination.rowByteLength,
                  size: rowBytes
                });
              }
            }
          })
        })
      );
    }
    return {
      outputs: {
        classes: builder.upload('class-mosaic', 'uint32', inputs.classes),
        seams: builder.upload('seams', 'float32x4', inputs.seams),
        labels,
        highlight: builder.allocate('highlight', 'uint32', inputs.classes.length),
        iterations,
        limitReached
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a region',
    rest: [0.75, 0.55],
    resolve(pointer, {inputs, outputs, peek, world}) {
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probe);
      inputs.probe = cell;
      const glyphs = [getCellBox(inputs, world, cell % COLUMNS, Math.floor(cell / COLUMNS))];
      const labels = peek(outputs.labels);
      const iterations = peek(outputs.iterations)?.[0];
      const limited = peek(outputs.limitReached)?.[0] === 1;
      const label = labels?.[cell];
      outputs.highlight.write(
        Uint32Array.from(labels ?? inputs.classes, value =>
          Number(label !== undefined && label !== BACKGROUND && value === label)
        )
      );
      if (label === undefined) return {glyphs, readout: 'Reconciling labels', spotlight: null};
      const region = label === BACKGROUND ? 'No data' : `Global ID ${label}`;
      const progress =
        iterations === undefined ? '' : ` · ${iterations} ${iterations === 1 ? 'round' : 'rounds'}`;
      return {
        glyphs,
        readout: `${region}${limited ? ' · partial' : ''}${progress}`,
        spotlight: null
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.classes, {context: true}),
    drawRaster(inputs, outputs.labels),
    drawRaster(inputs, outputs.highlight, {categories: HIGHLIGHT_CATEGORIES}),
    {layer: 'lines', segments: outputs.seams, context: true, alpha: 0.65}
  ]
});
