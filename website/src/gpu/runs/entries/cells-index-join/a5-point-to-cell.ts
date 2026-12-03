// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUA5PointToCell} from '@luma-contributors/analysis/geospatial-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './a5-point-to-cell.parameters';
import {addKernel} from './support/kernels';

const WINDOW = [-127, 48, -59, 69] as const;
const SEAM_CENTER = [-93, 58.397146] as const;
const SELECTION_RADIUS = 8;
const LONGITUDE_SCALE = Math.cos(((WINDOW[1] + WINDOW[3]) * Math.PI) / 360);

export default defineOperationRun({
  parameters,
  geographicWindow: WINDOW,
  caption: 'Synthetic samples across an A5 face seam. Orange marks unresolved rows.',
  createInputs: ({random}) => {
    const [west, south, east, north] = WINDOW;
    const columns = 30;
    const rows = 18;
    const positions = new Float32Array(2 * (columns * rows + 1));
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const offset = 2 * (row * columns + column);
        positions[offset] = west + ((column + 0.25 + 0.5 * random()) / columns) * (east - west);
        positions[offset + 1] = south + ((row + 0.25 + 0.5 * random()) / rows) * (north - south);
      }
    }
    // The headless fixture samples both sides of this north-face edge and its midpoint.
    positions.set(SEAM_CENTER, positions.length - 2);
    return {positions, center: [...SEAM_CENTER] as [number, number]};
  },
  build(builder, inputs, values) {
    const rowCount = inputs.positions.length / 2;
    const selection = new Uint32Array(rowCount);
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const mask = builder.allocate('mask', 'uint32', rowCount);
    const cells = builder.allocate('cells', 'uint32x2', rowCount);
    const validity = builder.allocate('validity', 'uint32', rowCount);
    const flags = builder.allocate('flags', 'uint32', rowCount);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    const unresolvedCount = builder.allocate('unresolved-count', 'uint32', 1);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUA5PointToCell({
        positions: positions.view,
        mask: mask.view,
        resolution: values['resolution'],
        output: {
          cells: cells.view,
          validity: validity.view,
          flags: flags.view,
          status: {
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view,
            complete: complete.view
          }
        }
      })
    );
    const colors = builder.allocate('cell-colors', 'uint32', rowCount);
    const resolved = builder.allocate('resolved-positions', 'float32x2', rowCount);
    const unresolved = builder.allocate('unresolved-positions', 'float32x2', rowCount);
    addKernel(builder, {
      id: 'draw-a5-lookup',
      invocationCount: rowCount,
      bindings: [
        {name: 'positions', buffer: positions, access: 'read'},
        {name: 'cells', buffer: cells, access: 'read'},
        {name: 'flags', buffer: flags, access: 'read'},
        {name: 'colors', buffer: colors, access: 'read_write'},
        {name: 'resolved', buffer: resolved, access: 'read_write'},
        {name: 'unresolved', buffer: unresolved, access: 'read_write'}
      ],
      body: `let packedOffset = index * 2u;
  let longitude = positions[positionsOffset + packedOffset];
  let latitude = positions[positionsOffset + packedOffset + 1u];
  let rowFlag = flags[flagsOffset + index];
  let highWord = cells[cellsOffset + packedOffset + 1u];
  let lowWord = cells[cellsOffset + packedOffset];
  // Mix the encoded digits into palette indices. The original key stays in cells.
  let mixedWord = (highWord ^ lowWord) * 0x9e3779b9u;
  colors[colorsOffset + index] = (mixedWord ^ (mixedWord >> 16u)) >> 28u;
  resolved[resolvedOffset + packedOffset] = select(1.0e6, longitude, rowFlag == 0u);
  resolved[resolvedOffset + packedOffset + 1u] = select(1.0e6, latitude, rowFlag == 0u);
  unresolved[unresolvedOffset + packedOffset] = select(1.0e6, longitude, rowFlag == 4u);
  unresolved[unresolvedOffset + packedOffset + 1u] = select(1.0e6, latitude, rowFlag == 4u);`
    });
    return {
      outputs: {positions, colors, resolved, unresolved, unresolvedCount},
      update(current) {
        const [longitude, latitude] = inputs.center;
        for (let row = 0; row < rowCount; row++) {
          const east = (inputs.positions[2 * row] - longitude) * LONGITUDE_SCALE;
          const north = inputs.positions[2 * row + 1] - latitude;
          selection[row] = Number(
            current['mask'] === 0 || east * east + north * north <= SELECTION_RADIUS ** 2
          );
        }
        mask.write(selection);
      }
    };
  },
  rebuildOn: ['resolution'],
  interaction: {
    kind: 'window',
    hint: 'move selection',
    rest: ({toUnit}) => toUnit(SEAM_CENTER),
    resolve(pointer, {inputs, outputs, values, peek}) {
      const changed = inputs.center[0] !== pointer.x || inputs.center[1] !== pointer.y;
      inputs.center = [pointer.x, pointer.y];
      const windowed = values['mask'] === 1;
      const unresolved = peek(outputs.unresolvedCount)?.[0];
      return {
        rerun: windowed && changed,
        glyphs: windowed ? [{shape: 'ring', at: inputs.center, radius: SELECTION_RADIUS}] : [],
        readout: unresolved === undefined ? 'Looking up cells…' : `${unresolved} unresolved`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 1.25},
    {layer: 'dots', positions: outputs.resolved, values: outputs.colors, radius: 2.75},
    {layer: 'dots', positions: outputs.unresolved, color: [1, 0.45, 0.13, 1], radius: 4}
  ]
});
