// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudGeoidParameterValues,
  GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS,
  GPUPointCloudGroundHeight
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {addPointCloudDisplayCopy} from './_lib/pointcloud-display-run';
import {parameters} from './pointcloud-ground-height.parameters';

const COLUMNS = 64;
const ROWS = 48;
const QUERY_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  caption: 'Height in metres over scattered ground sites, with an illustrative geoid grid.',
  createInputs: ({world, random}) => {
    const bounds = [0, 0, world.width, world.height] as const;
    const positions = new Float32Array(QUERY_COUNT * 3);
    for (let index = 0; index < QUERY_COUNT; index++) {
      const [x, y] = getRasterCellCenter(
        COLUMNS,
        ROWS,
        bounds,
        index % COLUMNS,
        Math.floor(index / COLUMNS)
      );
      positions.set([x, y, 30], index * 3);
    }

    const sites = [
      [0.06, 0.08],
      [0.94, 0.08],
      [0.94, 0.92],
      [0.06, 0.92]
    ];
    for (let index = 0; index < 18; index++) {
      sites.push([0.1 + 0.8 * random(), 0.12 + 0.76 * random()]);
    }
    const groundXY = Float32Array.from(
      sites.flatMap(([x, y]) => [x * world.width, y * world.height])
    );
    const groundXYZ = Float32Array.from(
      sites.flatMap(([x, y], index) => [
        groundXY[index * 2],
        groundXY[index * 2 + 1],
        19 + 19 * Math.exp(-18 * ((x - 0.64) ** 2 + (y - 0.58) ** 2)) + 5 * x - 5 * y
      ])
    );
    const geoidGrid = {
      width: 2,
      height: 2,
      affine: [world.width, 0, 0, 0, -world.height, world.height],
      pixelInterpretation: 'point'
    } as const;
    return {bounds, positions, groundXY, groundXYZ, geoidGrid};
  },
  build(builder, inputs, values) {
    const sites = builder.upload('ground-sites', 'float32x2', inputs.groundXY);
    const heights = builder.allocate('heights', 'float32', QUERY_COUNT);
    const pointStatus = builder.allocate('point-status', 'uint32', QUERY_COUNT);
    const direction = values['geoid.direction'];
    builder.graph.add(
      new GPUPointCloudGroundHeight({
        positions: builder.upload('query-positions', 'float32x3', inputs.positions).view,
        groundPositions: builder.upload('ground-positions', 'float32x3', inputs.groundXYZ).view,
        method: values.method === 0 ? 'nearest' : 'delaunay',
        geoid:
          direction === 0
            ? undefined
            : {
                direction:
                  direction === 1 ? 'ellipsoidal-to-orthometric' : 'orthometric-to-ellipsoidal',
                grid: inputs.geoidGrid,
                parameters: builder.upload(
                  'geoid-parameters',
                  'float32',
                  getGPUPointCloudGeoidParameterValues(inputs.geoidGrid)
                ).view,
                band: {
                  id: 'undulation',
                  format: 'float32',
                  storage: {
                    kind: 'buffer',
                    values: builder.upload('undulation', 'float32', Float32Array.of(2, 7, 4, 5))
                      .view
                  }
                }
              },
        output: {
          heights: heights.view,
          validity: builder.allocate('validity', 'uint32', QUERY_COUNT).view,
          pointStatus: pointStatus.view
        }
      })
    );
    const display = addPointCloudDisplayCopy(
      builder,
      'supported-heights',
      heights,
      pointStatus,
      QUERY_COUNT
    );
    return {outputs: {sites, heights, pointStatus, display}};
  },
  rebuildOn: ['method', 'geoid.direction'],
  interaction: {
    kind: 'probe',
    hint: 'probe signed height',
    rest: [0.52, 0.45],
    resolve(pointer, {inputs, outputs, peek}) {
      const cell = getRasterCell(COLUMNS, ROWS, inputs.bounds, pointer.x, pointer.y);
      const height = peek(outputs.heights)?.[cell.index];
      const status = peek(outputs.pointStatus)?.[cell.index];
      let readout = 'Height pending';
      if (status === GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS.valid && height !== undefined) {
        readout = `Height ${height.toFixed(2)} m`;
      } else if (status === GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS.unsupportedTerrain) {
        readout = 'Outside the ground hull';
      } else if (status !== undefined) {
        readout = `Height unavailable · status ${status}`;
      }
      return {
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(COLUMNS, ROWS, inputs.bounds, cell.column, cell.row)
          }
        ],
        readout
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.sites, radius: 2.8},
    {
      layer: 'raster',
      values: outputs.display,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'diverging',
      range: [-16, 16],
      alpha: 0.83
    }
  ]
});
