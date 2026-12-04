// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addUrbanSurfaceRecipe} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPUPolygonRasterizationParameterValues,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './urban-surface.parameters';

const COLUMNS = 48;
const ROWS = 32;
const CELL_COUNT = COLUMNS * ROWS;
const HEIGHT_RANGE = [6, 47] as const;

// As in the GPU fixture, the first feature has a courtyard and the second overlaps its shell.
const FOOTPRINTS = [
  [
    [4, 8, 29, 27],
    [10, 12, 22, 23]
  ],
  [[19, 20, 37, 29]],
  [[32, 4, 44, 15]],
  [[3, 3, 17, 6]]
] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['footprints.heightReference', 'canopyHeight.scale'],
  caption: 'Surface elevation in metres over a synthetic courtyard, overlapping roofs and trees.',
  createInputs() {
    const positions: number[] = [];
    const polygonOffsets = [0];
    const ringOffsets = [0];
    for (const rings of FOOTPRINTS) {
      for (const [ring, [left, bottom, right, top]] of rings.entries()) {
        if (ring === 0) {
          positions.push(left, bottom, right, bottom, right, top, left, top, left, bottom);
        } else {
          positions.push(left, bottom, left, top, right, top, right, bottom, left, bottom);
        }
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    const elevation = new Float32Array(CELL_COUNT);
    const canopyCentimetres = new Uint32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = (cell % COLUMNS) + 0.5;
      const northing = ROWS - Math.floor(cell / COLUMNS) - 0.5;
      elevation[cell] = 6 + column / 8 + northing / 4;
      const courtyardTree = 1 - Math.hypot((column - 15.5) / 5, (northing - 17.5) / 5);
      const streetTree = 1 - Math.hypot((column - 40.5) / 6, (northing - 22.5) / 7);
      canopyCentimetres[cell] = Math.round(1600 * Math.max(0, courtyardTree, streetTree));
    }
    return {
      elevation,
      canopyCentimetres,
      positions: new Float32Array(positions),
      featureOffsets: Uint32Array.from(polygonOffsets, (_, feature) => feature),
      polygonOffsets: new Uint32Array(polygonOffsets),
      ringOffsets: new Uint32Array(ringOffsets)
    };
  },
  build(builder, inputs, values) {
    const grid = {
      width: COLUMNS,
      height: ROWS,
      affine: [1, 0, 0, 0, -1, ROWS] as const,
      pixelInterpretation: 'area' as const
    };
    const elevation = builder.upload('terrain', 'float32', inputs.elevation);
    const canopy = builder.upload('canopy-centimetres', 'uint32', inputs.canopyCentimetres);
    const heights = builder.upload('roof-heights', 'float32', Float32Array.of(12, 24, 18, 9));
    const surface = builder.allocate('surface', 'float32', CELL_COUNT);
    addUrbanSurfaceRecipe(builder.graph, {
      grid,
      elevation: makeGPURasterBand(elevation.view, grid),
      canopyHeight: makeGPURasterBand(canopy.view, grid, {
        scale: values['canopyHeight.scale'],
        noDataValue: 0
      }),
      footprints: {
        polygons: {
          positions: builder.upload('positions', 'float32x2', inputs.positions).view,
          featureOffsets: builder.upload('feature-offsets', 'uint32', inputs.featureOffsets).view,
          polygonOffsets: builder.upload('polygon-offsets', 'uint32', inputs.polygonOffsets).view,
          ringOffsets: builder.upload('ring-offsets', 'uint32', inputs.ringOffsets).view
        },
        heights: heights.view,
        heightReference: values['footprints.heightReference'] === 0 ? 'ground' : 'absolute',
        parameters: builder.upload(
          'placement',
          'float32',
          getGPUPolygonRasterizationParameterValues(grid)
        ).view,
        crossingCapacity: 512
      },
      output: {
        values: surface.view,
        validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
        status: {
          complete: builder.allocate('complete', 'uint32', 1).view,
          candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view
        }
      }
    });
    return {outputs: {elevation, surface}};
  },
  interaction: {
    kind: 'probe',
    hint: 'hover a surface cell',
    rest: [15.5 / COLUMNS, 14.5 / ROWS],
    resolve(pointer, {outputs, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row, index} = getRasterCell(COLUMNS, ROWS, bounds, pointer.x, pointer.y);
      const at = getRasterCellCenter(COLUMNS, ROWS, bounds, column, row);
      const height = peek(outputs.surface)?.[index];
      let readout = 'Reading DSM…';
      if (height !== undefined) {
        readout = Number.isFinite(height) ? `DSM ${height.toFixed(1)} m` : 'DSM cell missing';
      }
      return {glyphs: [{shape: 'crosshair', at}], readout};
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: COLUMNS,
      rows: ROWS,
      range: HEIGHT_RANGE
    },
    {
      layer: 'raster',
      values: outputs.surface,
      columns: COLUMNS,
      rows: ROWS,
      range: HEIGHT_RANGE
    }
  ]
});
