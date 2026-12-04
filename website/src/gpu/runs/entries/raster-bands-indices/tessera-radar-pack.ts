// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTesseraRadarPack,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './tessera-radar-pack.parameters';
import {drawRaster} from './support/bands';

const GRID = {columns: 4, rows: 4};
const PIXEL_COUNT = GRID.columns * GRID.rows;
const POWER_PANEL = [0, 0, 0.5, 1] as const;
const DAY_PANEL = [0.5, 0, 1, 1] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['acquisitions'],
  caption:
    'Synthetic orbit. Columns are acquisitions, rows are pixels. Packed VV at left and day at right.',
  createInputs: () => makeGPURasterMetadata({width: GRID.columns, height: GRID.rows}),
  build(builder, grid, values) {
    const count = values.acquisitions;
    const makeBand = (polarization: 'VV' | 'VH', acquisition: number) => {
      const id = `${polarization}-${acquisition}`;
      const data = Float32Array.from({length: PIXEL_COUNT}, (_, pixel) => {
        if (pixel === 0 && acquisition === 0) return 0;
        const base = polarization === 'VV' ? 0.12 : 0.025;
        return base * 10 ** (0.9 * Math.sin(pixel * 0.49 - acquisition * 0.7));
      });
      const values = builder.upload(id, 'float32', data);
      const validity = builder.upload(
        `${id}-validity`,
        'uint32',
        Uint32Array.from(data, (_, pixel) =>
          Number(polarization !== 'VH' || (pixel + 3 * acquisition) % 13 !== 5)
        )
      );
      return {
        id,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: values.view},
        validity: validity.view
      };
    };
    const acquisitions = Array.from({length: count}, (_, acquisition) => ({
      verticalCopolarized: makeBand('VV', acquisition),
      verticalCrossPolarized: makeBand('VH', acquisition)
    }));
    const calendar = builder.allocate('calendar', 'uint32', count);
    const observations = builder.allocate('observations', 'float32', PIXEL_COUNT * count * 3);
    const mask = builder.allocate('mask', 'uint32', PIXEL_COUNT * count);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUTesseraRadarPack({
        grid,
        encoding: 'linear-rtc',
        acquisitions,
        dayOfYear: calendar.view,
        output: {
          observations: observations.view,
          mask: mask.view,
          status: {complete: complete.view}
        }
      })
    );
    return {
      outputs: {observations, mask},
      update: values =>
        calendar.write(
          Uint32Array.from({length: count}, (_, acquisition) =>
            acquisition === 0 ? values.dayOfYear : 20 + acquisition * 42
          )
        )
    };
  },
  async afterRun({outputs, read, upload}) {
    // Unpack GPU-written triplets for presentation, preserving the operation's slot order.
    const [observationBytes, maskBytes] = await Promise.all([
      read(outputs.observations),
      read(outputs.mask)
    ]);
    const packed = new Float32Array(
      observationBytes.buffer,
      observationBytes.byteOffset,
      outputs.observations.length
    );
    const mask = new Uint32Array(maskBytes.buffer, maskBytes.byteOffset, outputs.mask.length);
    const channel = (index: number) =>
      Float32Array.from(mask, (valid, slot) =>
        valid === 1 ? packed[3 * slot + index] : Number.NaN
      );
    return {
      packed,
      mask,
      power: upload('display-vv', 'float32', channel(0)),
      day: upload('display-day', 'float32', channel(2))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe packed slot',
    rest: [0.2, 0.45],
    resolveAfterRun: true,
    resolve(pointer, {world, extra, values}) {
      const half = world.width / 2;
      const bounds =
        pointer.x < half
          ? ([0, 0, half, world.height] as const)
          : ([half, 0, world.width, world.height] as const);
      const {column, row, index} = getRasterCell(
        values.acquisitions,
        PIXEL_COUNT,
        bounds,
        pointer.x,
        pointer.y
      );
      const center = getRasterCellCenter(values.acquisitions, PIXEL_COUNT, bounds, column, row);
      const readout =
        !extra || extra.mask.length !== PIXEL_COUNT * values.acquisitions
          ? 'Reading slot…'
          : extra.mask[index] === 0
            ? 'Masked slot'
            : `Day ${extra.packed[3 * index + 2]} · VV ${Math.round(extra.packed[3 * index])} · VH ${Math.round(extra.packed[3 * index + 1])}`;
      return {glyphs: [{shape: 'crosshair', at: center}], readout};
    }
  },
  draw: ({extra, values}) => {
    if (!extra || extra.mask.length !== PIXEL_COUNT * values.acquisitions) return [];
    const slots = {columns: values.acquisitions, rows: PIXEL_COUNT};
    return [
      drawRaster(slots, extra.power, {panel: POWER_PANEL, range: [0, 12000]}),
      drawRaster(slots, extra.day, {panel: DAY_PANEL, range: [1, 365]})
    ];
  }
});
