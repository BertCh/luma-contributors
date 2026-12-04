// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterExportTiles,
  makeGPURasterBand,
  makeGPURasterMetadata,
  type GPURasterExportLevel,
  type GPURasterExportTile
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {parameters} from './raster-export-tiles.parameters';

const GRID = makeGPURasterMetadata({width: 13, height: 9});
const INPUT_PANEL = [0.03, 0.08, 0.47, 0.92] as const;
const EXPORT_PANEL = [0.5, 0.08, 0.97, 0.92] as const;
const NODATA = -99;

type PixelBounds = GPURasterExportTile['corePixelBounds'];
type Rectangle = readonly [number, number, number, number];

function getTileRectangle(
  [left, top, right, bottom]: PixelBounds,
  {width, height}: GPURasterExportLevel,
  [minimumX, minimumY, maximumX, maximumY]: Rectangle
): Rectangle {
  const cellWidth = (maximumX - minimumX) / width;
  const cellHeight = (maximumY - minimumY) / height;
  return [
    minimumX + left * cellWidth,
    maximumY - bottom * cellHeight,
    minimumX + right * cellWidth,
    maximumY - top * cellHeight
  ];
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic input on the left. The exported level and its tile edges are on the right.',
  createInputs({world}) {
    // The odd-grid headless fixture uses calibration, raw nodata and nonbinary validity words.
    const source = Float32Array.from({length: GRID.width * GRID.height}, (_, index) => {
      const column = index % GRID.width;
      const row = Math.floor(index / GRID.width);
      if (column >= 8 && column < 12 && row < 4) return NODATA;
      return 2 + 10 * Math.exp(-((column - 4) ** 2 + (row - 5) ** 2) / 12) + (index % 3);
    });
    const validity = Uint32Array.from(source, (_, index) => (index % 19 === 0 ? 0 : 2));
    const context = Float32Array.from(source, (value, index) =>
      validity[index] && value !== NODATA ? value : NaN
    );
    return {world, source, validity, context};
  },
  build(builder, inputs) {
    const source = builder.upload('source', 'float32', inputs.source);
    const mask = builder.upload('source-mask', 'uint32', inputs.validity);
    return {
      outputs: {source, mask, context: builder.upload('context', 'float32', inputs.context)},
      // Slider changes construct a new iterator in afterRun over the same borrowed buffers.
      update() {}
    };
  },
  async afterRun({inputs: {world}, outputs, values, upload}) {
    const exporter = new GPURasterExportTiles({
      grid: GRID,
      input: makeGPURasterBand(outputs.source.view, GRID, {
        validity: outputs.mask.view,
        noDataValue: NODATA,
        scale: 2,
        offset: -2
      }),
      valuesBuffer: outputs.source.buffer,
      validityBuffer: outputs.mask.buffer,
      maximumByteLength: 16 * 1024,
      maximumCoreWidth: values.maximumCoreWidth,
      maximumCoreHeight: 4,
      maximumLevels: values.maximumLevels
    });
    const layout = exporter.levels[exporter.levels.length - 1];
    const bounds: Rectangle = [
      EXPORT_PANEL[0] * world.width,
      EXPORT_PANEL[1] * world.height,
      EXPORT_PANEL[2] * world.width,
      EXPORT_PANEL[3] * world.height
    ];
    const tiles: PixelBounds[] = [];
    const pixels = new Float32Array(layout.width * layout.height).fill(NaN);
    const tileIds = new Uint32Array(pixels.length);
    const outlines: number[] = [];
    for await (const tile of exporter) {
      if (tile.level !== layout.level) continue;
      const [left, top, right, bottom] = tile.corePixelBounds;
      tiles.push(tile.corePixelBounds);
      for (let row = top; row < bottom; row++) {
        for (let column = left; column < right; column++) {
          const sourceIndex = (row - top) * (right - left) + column - left;
          const destinationIndex = row * layout.width + column;
          tileIds[destinationIndex] = tiles.length;
          if (tile.validity[sourceIndex]) pixels[destinationIndex] = tile.values[sourceIndex];
        }
      }
      const [minimumX, minimumY, maximumX, maximumY] = getTileRectangle(
        tile.corePixelBounds,
        layout,
        bounds
      );
      outlines.push(
        minimumX,
        minimumY,
        maximumX,
        minimumY,
        maximumX,
        minimumY,
        maximumX,
        maximumY,
        maximumX,
        maximumY,
        minimumX,
        maximumY,
        minimumX,
        maximumY,
        minimumX,
        minimumY
      );
    }
    return {
      layout,
      bounds,
      tiles,
      pixels,
      tileIds,
      overview: upload('overview', 'float32', pixels),
      tileIdsBuffer: upload('tile-ids', 'uint32', tileIds),
      outlines: upload('tile-edges', 'float32x4', Float32Array.from(outlines))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect export tile',
    rest: [0.74, 0.46],
    resolveAfterRun: true,
    resolve(pointer, {extra}) {
      if (!extra) return {readout: 'Reading export tiles…'};
      const {layout, bounds, tiles, pixels, tileIds} = extra;
      const {index} = getRasterCell(layout.width, layout.height, bounds, pointer.x, pointer.y);
      const tileId = tileIds[index];
      const tile = tiles[tileId - 1];
      if (!tile) return {};
      const [minimumX, minimumY, maximumX, maximumY] = getTileRectangle(tile, layout, bounds);
      const value = Number.isFinite(pixels[index]) ? pixels[index].toFixed(1) : 'nodata';
      return {
        focus: tileId,
        glyphs: [{shape: 'box', minimum: [minimumX, minimumY], maximum: [maximumX, maximumY]}],
        readout: `L${layout.level} tile ${tile[0]},${tile[1]} · ${value}`,
        spotlight: null
      };
    }
  },
  draw: ({outputs, extra, interaction, theme}) => {
    const inputLayer = {
      layer: 'raster',
      context: true,
      values: outputs.context,
      columns: GRID.width,
      rows: GRID.height,
      panel: INPUT_PANEL,
      range: [1, 15]
    } as const;
    if (!extra) return [inputLayer];
    const overviewLayer = {
      layer: 'raster',
      values: extra.overview,
      columns: extra.layout.width,
      rows: extra.layout.height,
      panel: EXPORT_PANEL,
      range: [0, 28]
    } as const;
    return [
      inputLayer,
      overviewLayer,
      {
        ...overviewLayer,
        highlight: {
          id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
          ids: extra.tileIdsBuffer,
          color: [...theme.ink, 0.25]
        }
      },
      {layer: 'lines', segments: extra.outlines, color: [...theme.ink, 0.65], radius: 1}
    ];
  }
});
