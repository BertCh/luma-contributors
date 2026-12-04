// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {GPU_DIRTY_REGION_TILE_SIZE} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainCastShadowParameterValues,
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH,
  GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH,
  GPUIncrementalTerrainCastShadow
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './incremental-terrain-cast-shadow.parameters';

const WIDTH = 48;
const HEIGHT = 32;
const WALL_COLUMNS = 2;
const WALL_ROWS = 6;
const DEFAULT_SITE = 12;
const SITES = [5, 12, 19, 26].flatMap(row =>
  [5, 11, 17, 23, 29, 35, 41].map(column => ({column, row}))
);
const DEFAULT_WALL = SITES[DEFAULT_SITE];

export default defineOperationRun({
  parameters,
  caption: 'Move the wall on a synthetic DEM and watch its hard shadow update across tiles.',
  createInputs: ({world}) => ({
    site: DEFAULT_SITE,
    sites: createPointIndex(
      SITES.flatMap(({column, row}) => [
        ((column + WALL_COLUMNS / 2) * world.width) / WIDTH,
        (1 - (row + WALL_ROWS / 2) / HEIGHT) * world.height
      ])
    )
  }),
  build(builder, inputs) {
    // Adapt the headless east-ray fixture: move a taller wall over the same flat baseline.
    const grid = makeGPURasterMetadata({width: WIDTH, height: HEIGHT, cellSize: 4});
    const cellCount = WIDTH * HEIGHT;
    const elevationValues = new Float32Array(cellCount);
    const elevation = builder.allocate('elevation', 'float32', cellCount);
    const editBounds = builder.allocate(
      'edit-bounds',
      'uint32',
      GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH
    );
    const solar = builder.allocate('solar', 'float32', GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH);
    const sunVisibility = builder.allocate('sun-visibility', 'float32', cellCount);
    const tileCount =
      Math.ceil(WIDTH / GPU_DIRTY_REGION_TILE_SIZE) *
      Math.ceil(HEIGHT / GPU_DIRTY_REGION_TILE_SIZE);
    const pixelBounds = builder.allocate(
      'affected-bounds',
      'uint32',
      GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH
    );
    builder.graph.add(
      new GPUIncrementalTerrainCastShadow({
        grid,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view}
        },
        editBounds: editBounds.view,
        parameters: solar.view,
        maximumRadius: 24,
        output: {
          sunVisibility: sunVisibility.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          pixelBounds: pixelBounds.view,
          tileMask: builder.allocate('tile-mask', 'uint32', tileCount).view,
          status: {
            count: builder.allocate('tile-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view
          }
        }
      })
    );

    let previousWall: (typeof SITES)[number] | undefined;
    let previousAltitude: number | undefined;
    let previousDistance: number | undefined;
    return {
      outputs: {elevation, sunVisibility},
      update: ({altitudeDegrees, maximumDistance}) => {
        const wall = SITES[inputs.site];
        const {column, row} = wall;
        if (wall !== previousWall) {
          elevationValues.fill(0);
          for (let wallRow = 0; wallRow < WALL_ROWS; wallRow++) {
            const start = (row + wallRow) * WIDTH + column;
            elevationValues.fill(wallRow < WALL_ROWS / 2 ? 16 : 28, start, start + WALL_COLUMNS);
          }
          elevation.write(elevationValues);
        }
        const solarChanged =
          altitudeDegrees !== previousAltitude || maximumDistance !== previousDistance;
        if (solarChanged) {
          solar.write(
            getGPUTerrainCastShadowParameterValues(
              {azimuthDegrees: 90, altitudeDegrees, angularRadiusDegrees: 0, maximumDistance},
              grid
            )
          );
        }
        // Both the lowered old wall and the raised new wall belong to this edit.
        const bounds =
          !previousWall || solarChanged
            ? [0, 0, WIDTH, HEIGHT]
            : [
                Math.min(column, previousWall.column),
                Math.min(row, previousWall.row),
                Math.max(column, previousWall.column) + WALL_COLUMNS,
                Math.max(row, previousWall.row) + WALL_ROWS
              ];
        editBounds.write(Uint32Array.from(bounds));
        previousWall = wall;
        previousAltitude = altitudeDegrees;
        previousDistance = maximumDistance;
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the wall',
    rest: [
      (DEFAULT_WALL.column + WALL_COLUMNS / 2) / WIDTH,
      (DEFAULT_WALL.row + WALL_ROWS / 2) / HEIGHT
    ],
    resolve(pointer, {inputs, world}) {
      const site = chooseSticky(inputs.sites, pointer.x, pointer.y, inputs.site);
      const rerun = site !== inputs.site;
      inputs.site = site;
      const {column, row} = SITES[site];
      return {
        rerun,
        glyphs: [
          {
            shape: 'box',
            minimum: [
              (column / WIDTH) * world.width,
              (1 - (row + WALL_ROWS) / HEIGHT) * world.height
            ],
            maximum: [
              ((column + WALL_COLUMNS) / WIDTH) * world.width,
              (1 - row / HEIGHT) * world.height
            ]
          }
        ],
        readout: `wall at cell ${column}, ${row}`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: WIDTH,
      rows: HEIGHT,
      range: [0, 28]
    },
    {
      layer: 'raster',
      values: outputs.sunVisibility,
      columns: WIDTH,
      rows: HEIGHT,
      ramp: 'grey',
      range: [0, 1],
      alpha: 0.88
    }
  ]
});
