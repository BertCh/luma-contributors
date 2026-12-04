// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterWatershedSeamEvidence,
  GPURasterWatershedSegmentation,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {drawRaster} from './support/bands';
import {parameters} from './watershed-seam-evidence.parameters';

const SHAPE = {columns: 12, rows: 17};
const CELL_COUNT = SHAPE.columns * SHAPE.rows;
const MISSING_KEY = 0xffffffff;
const LOCAL_LABELS = [
  [7, 42],
  [7, 0xfffffffd]
] as const;
const TILE_PANELS = [
  [0, 0, 0.5, 1],
  [0.5, 0, 1, 1]
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Change the right tile’s marker IDs and probe the keys at the seam.',
  createInputs: () =>
    LOCAL_LABELS.map(([upperLabel, lowerLabel], tileIndex) => {
      // Enlarge the headless fixture's two marked strips and its masked middle row.
      const elevation = new Float32Array(CELL_COUNT);
      const mask = new Uint32Array(CELL_COUNT);
      const markers = new Uint32Array(CELL_COUNT);
      const markerColumn = tileIndex === 0 ? 2 : SHAPE.columns - 3;
      markers[3 * SHAPE.columns + markerColumn] = upperLabel;
      markers[13 * SHAPE.columns + markerColumn] = lowerLabel;
      for (let column = 0; column < SHAPE.columns; column++) {
        const mosaicColumn = tileIndex * SHAPE.columns + column;
        const gap = 8 + Math.round(Math.sin((mosaicColumn * Math.PI) / 12));
        for (let row = 0; row < SHAPE.rows; row++) {
          const cell = row * SHAPE.columns + column;
          const markerRow = row < gap ? 3 : 13;
          elevation[cell] = Math.hypot(row - markerRow, column - markerColumn);
          mask[cell] = Number(row !== gap);
        }
      }
      return {elevation, mask, markers, markerLabels: Uint32Array.of(upperLabel, lowerLabel)};
    }),
  build(builder, inputs) {
    const tiles = inputs.map(({elevation, mask, markers, markerLabels}, tileIndex) => {
      const id = `tile-${tileIndex}`;
      const allocate = (name: string, length: number) =>
        builder.allocate(`${id}-${name}`, 'uint32', length);
      const surface = builder.upload(`${id}-elevation`, 'float32', elevation);
      const labels = allocate('labels', CELL_COUNT);
      const converged = allocate('converged', 1);
      const globalMarkerIds = builder.upload(`${id}-global-ids`, 'uint32', Uint32Array.of(101, 0));
      const keys = allocate('keys', CELL_COUNT);
      const validity = allocate('validity', CELL_COUNT);
      builder.graph.add(
        new GPURasterWatershedSegmentation({
          id: `${id}-watershed`,
          grid: makeGPURasterMetadata({
            width: SHAPE.columns,
            height: SHAPE.rows,
            origin: [tileIndex * SHAPE.columns, SHAPE.rows]
          }),
          input: {
            id: 'elevation',
            format: 'float32',
            storage: {kind: 'buffer', values: surface.view},
            validity: builder.upload(`${id}-mask`, 'uint32', mask).view
          },
          markers: builder.upload(`${id}-markers`, 'uint32', markers).view,
          output: {labels: labels.view, status: {converged: converged.view}}
        })
      );
      builder.graph.add(
        new GPURasterWatershedSeamEvidence({
          id: `${id}-evidence`,
          labels: labels.view,
          inputComplete: converged.view,
          markerLabels: builder.upload(`${id}-marker-labels`, 'uint32', markerLabels).view,
          globalMarkerIds: globalMarkerIds.view,
          output: {
            keys: keys.view,
            validity: validity.view,
            status: {complete: allocate('complete', 1).view}
          }
        })
      );
      return {surface, labels, keys, globalMarkerIds};
    });
    return {
      outputs: {tiles},
      update: values =>
        tiles[1].globalMarkerIds.write(
          Uint32Array.of(
            values['globalMarkerIds[0]'] === 0 ? 202 : 101,
            values['globalMarkerIds[1]'] === 0 ? 0 : MISSING_KEY
          )
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a key',
    rest: [0.74, 0.27],
    resolve(pointer, {outputs, peek, world}) {
      const middle = world.width / 2;
      const tileIndex = pointer.x < middle ? 0 : 1;
      const bounds = [tileIndex * middle, 0, (tileIndex + 1) * middle, world.height] as const;
      const {columns, rows} = SHAPE;
      const cell = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(columns, rows, bounds, cell.column, cell.row);
      const tile = outputs.tiles[tileIndex];
      const label = peek(tile.labels)?.[cell.index];
      const key = peek(tile.keys)?.[cell.index];
      const readout =
        label === undefined || key === undefined
          ? 'Reading marker keys'
          : label === 0
            ? 'Outside a basin'
            : `Label ${label} · ${key === MISSING_KEY ? 'no key' : `key ${key}`}`;
      return {glyphs: [{shape: 'crosshair', at: center}], readout};
    }
  },
  draw: ({outputs}) =>
    outputs.tiles.flatMap(({surface, keys}, tileIndex) => {
      const panel = TILE_PANELS[tileIndex];
      return [
        drawRaster(SHAPE, surface, {panel, context: true, ramp: 'grey', range: [0, 13]}),
        drawRaster(SHAPE, keys, {panel, ramp: 'categorical'})
      ];
    })
});
