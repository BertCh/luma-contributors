// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterDenseDisplacement,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-dense-displacement.parameters';
import {drawRaster} from './support/bands';

const COLUMNS = 79;
const ROWS = 67;
const CELL_COUNT = COLUMNS * ROWS;

function sampleTexture(row: number, column: number): number {
  // The GPU fixtures' sinusoidal texture, fading into a flat patch on the left.
  const contrast = Math.min(1, Math.max(0, (column - 18) / 8));
  return (
    0.5 +
    contrast *
      (0.14 * Math.sin(0.24 * column + 0.14 * row) +
        0.11 * Math.cos(0.31 * row - 0.19 * column) +
        0.1 * Math.sin(0.33 * column + 0.08 * row + 0.35) +
        0.08 * Math.cos(0.36 * row + 0.28 * column - 0.6))
  );
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius', 'maximumIterations'],
  caption: 'Arrows show estimated motion in a synthetic pair. Color shows confidence.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      origin: [0, world.height],
      cellSize: [world.width / COLUMNS, world.height / ROWS]
    });
    const bounds = [0, 0, world.width, world.height] as const;
    const reference = new Float32Array(CELL_COUNT);
    const moving = new Float32Array(CELL_COUNT);
    const centers = new Float32Array(2 * CELL_COUNT);
    const cosine = Math.cos(0.055);
    const sine = Math.sin(0.055);
    const centerRow = (ROWS - 1) / 2;
    const centerColumn = (COLUMNS - 1) / 2;
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const row = Math.floor(cell / COLUMNS);
      const column = cell % COLUMNS;
      reference[cell] = sampleTexture(row, column);
      // Inverse-map the rotation and the multi-pixel translation used in the GPU fixtures.
      const relativeRow = row - centerRow - 4.25;
      const relativeColumn = column - centerColumn + 6.5;
      moving[cell] = sampleTexture(
        centerRow + cosine * relativeRow - sine * relativeColumn,
        centerColumn + cosine * relativeColumn + sine * relativeRow
      );
      centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * cell);
    }
    return {grid, reference, moving, centers, index: createPointIndex(centers), probeCell: -1};
  },
  build(builder, inputs, values) {
    const reference = builder.upload('reference', 'float32', inputs.reference);
    const moving = builder.upload('moving', 'float32', inputs.moving);
    const pixelDisplacement = builder.allocate('pixel-displacement', 'float32x2', CELL_COUNT);
    const worldDisplacement = builder.allocate('world-displacement', 'float32x2', CELL_COUNT);
    const confidence = builder.allocate('confidence', 'float32', CELL_COUNT);
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPURasterDenseDisplacement({
        grid: inputs.grid,
        reference: makeGPURasterBand(reference.view, inputs.grid, {id: 'reference'}),
        moving: makeGPURasterBand(moving.view, inputs.grid, {id: 'moving'}),
        radius: values.radius,
        maximumIterations: values.maximumIterations,
        output: {
          pixelDisplacement: pixelDisplacement.view,
          worldDisplacement: worldDisplacement.view,
          confidence: confidence.view,
          validity: validity.view,
          status: {
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached')
          }
        }
      })
    );
    return {outputs: {reference, pixelDisplacement, worldDisplacement, confidence}};
  },
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.worldDisplacement.buffer.readAsync();
    const displacement = new Float32Array(bytes.buffer, bytes.byteOffset, 2 * CELL_COUNT);
    const segments: number[] = [];
    // Subsample the published field for legibility. The probe can still inspect every cell.
    for (let row = 6; row < ROWS - 5; row += 11) {
      for (let column = 8; column < COLUMNS - 7; column += 10) {
        const offset = 2 * (row * COLUMNS + column);
        const [x, y] = inputs.centers.subarray(offset, offset + 2);
        const [deltaX, deltaY] = displacement.subarray(offset, offset + 2);
        const length = Math.hypot(deltaX, deltaY);
        if (!Number.isFinite(length) || length < 0.005) continue;
        const endX = x + deltaX;
        const endY = y + deltaY;
        const headScale = Math.min(0.3, 0.02 / length);
        const headX = endX - headScale * deltaX;
        const headY = endY - headScale * deltaY;
        const wingX = 0.6 * headScale * deltaY;
        const wingY = 0.6 * headScale * deltaX;
        segments.push(
          x,
          y,
          endX,
          endY,
          endX,
          endY,
          headX - wingX,
          headY + wingY,
          endX,
          endY,
          headX + wingX,
          headY - wingY
        );
      }
    }
    return segments.length
      ? upload('displacement-arrows', 'float32x4', Float32Array.from(segments))
      : null;
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a vector',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const cell = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const offset = 2 * cell;
      const at: [number, number] = [inputs.centers[offset], inputs.centers[offset + 1]];
      const pixelDisplacement = peek(outputs.pixelDisplacement);
      const worldDisplacement = peek(outputs.worldDisplacement);
      const confidence = peek(outputs.confidence)?.[cell];
      const glyphs: RunGlyph[] = [{shape: 'crosshair', at}];
      if (!pixelDisplacement || !worldDisplacement || confidence === undefined) {
        return {glyphs, readout: 'Estimating displacement'};
      }
      const deltaRow = pixelDisplacement[offset];
      const deltaColumn = pixelDisplacement[offset + 1];
      if (!Number.isFinite(deltaRow)) return {glyphs, readout: 'No valid displacement'};
      const deltaX = worldDisplacement[offset];
      const deltaY = worldDisplacement[offset + 1];
      if (Math.hypot(deltaX, deltaY) >= 0.005) {
        glyphs.push({shape: 'arrow', from: at, to: [at[0] + deltaX, at[1] + deltaY]});
      }
      return {
        glyphs,
        readout: `row ${deltaRow.toFixed(1)}, col ${deltaColumn.toFixed(1)} px · confidence ${confidence.toExponential(1)}`
      };
    }
  },
  draw({outputs, extra}) {
    const raster = {columns: COLUMNS, rows: ROWS};
    return [
      drawRaster(raster, outputs.reference, {context: true, ramp: 'grey', range: [0.1, 0.9]}),
      drawRaster(raster, outputs.confidence, {alpha: 0.8, range: [0, 0.0005], smoothing: true}),
      ...(extra
        ? [{layer: 'lines' as const, segments: extra, color: [1, 0.9, 0.58, 1] as const}]
        : [])
    ];
  }
});
