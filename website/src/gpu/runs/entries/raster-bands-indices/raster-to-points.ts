// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterToPointsParameterValues,
  GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
  GPURasterToPoints,
  type GPURasterToPointsProps
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell} from '../../pick';
import {parameters} from './raster-to-points.parameters';

const PANEL = [0.1, 0.1, 0.9, 0.9] as const;
const NO_DATA = -9999;
const VALUE_RANGE: [number, number] = [0, 100];

export default defineOperationRun({
  parameters,
  rebuildOn: ['output.ids.length'],
  caption: 'The GPU emits points in row order, skipping holes in a synthetic raster.',
  createInputs({world}) {
    const width = 23;
    const height = 17;
    const origin: [number, number] = [6_200_000, 4_540_000];
    const bounds = [
      PANEL[0] * world.width,
      PANEL[1] * world.height,
      PANEL[2] * world.width,
      PANEL[3] * world.height
    ] as const;
    const columnStep = (bounds[2] - bounds[0]) / width;
    const rowStep = (bounds[3] - bounds[1]) / height;
    const grid: GPURasterToPointsProps['grid'] = {
      width,
      height,
      affine: [columnStep, 0, origin[0] + bounds[0], 0, -rowStep, origin[1] + bounds[3]],
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {authority: 'EPSG:32632'}
    };
    const spatialContext: NonNullable<GPURasterToPointsProps['spatialContext']> = {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {id: 'synthetic-tile', kind: 'crs', anchor: 'relative-origin', origin}
    };
    // Expand the headless fixtures' translated grid and raw nodata cells into a small surface.
    const raw = Float32Array.from({length: width * height}, (_, index) => {
      const column = index % width;
      const row = Math.floor(index / width);
      const hole =
        Math.hypot((column - 7) / 1.4, row - 6) < 3 || Math.hypot(column - 17, row - 9) < 2.5;
      return hole
        ? NO_DATA
        : 50 + 28 * Math.sin(column * 0.32 + row * 0.25) + 18 * Math.cos(row * 0.5);
    });
    return {grid, spatialContext, bounds, columnStep, rowStep, raw};
  },
  build(builder, {grid, spatialContext, raw}, values) {
    const capacity = values['output.ids.length'];
    const band = builder.upload('band', 'float32', raw);
    const background = builder.upload(
      'background',
      'float32',
      raw.map(value => (value === NO_DATA ? NaN : value))
    );
    const placement = builder.allocate(
      'placement',
      'float32',
      GPU_RASTER_TO_POINTS_PARAMETER_LENGTH
    );
    const ids = builder.allocate('ids', 'uint32', capacity);
    const positions = builder.allocate('positions', 'float32x2', capacity);
    const attributes = builder.allocate('attributes', 'float32', capacity);
    const count = builder.allocate('count', 'uint32', 1);
    const requiredCount = builder.allocate('required-count', 'uint32', 1);
    const overflow = builder.allocate('overflow', 'uint32', 1);
    builder.graph.add(
      new GPURasterToPoints({
        grid,
        spatialContext,
        values: {
          id: 'band',
          format: 'float32',
          noDataValue: NO_DATA,
          storage: {kind: 'buffer', values: band.view}
        },
        parameters: placement.view,
        output: {
          ids: ids.view,
          positions: positions.view,
          values: attributes.view,
          status: {count: count.view, requiredCount: requiredCount.view, overflow: overflow.view}
        }
      })
    );
    const packed = new Float32Array(GPU_RASTER_TO_POINTS_PARAMETER_LENGTH);
    return {
      outputs: {background, positions, attributes, ids, count, requiredCount},
      update(current) {
        const pixelInterpretation = current.pixelInterpretation === 0 ? 'area' : 'point';
        placement.write(
          getGPURasterToPointsParameterValues(
            {...grid, pixelInterpretation},
            spatialContext,
            packed
          )
        );
      }
    };
  },
  async afterRun({outputs, read}) {
    const [count, requiredCount, ids, attributes] = await Promise.all([
      read(outputs.count),
      read(outputs.requiredCount),
      read(outputs.ids),
      read(outputs.attributes)
    ]);
    const liveCount = new Uint32Array(count.buffer, count.byteOffset, 1)[0];
    return {
      count: liveCount,
      requiredCount: new Uint32Array(requiredCount.buffer, requiredCount.byteOffset, 1)[0],
      ids: new Uint32Array(ids.buffer, ids.byteOffset, liveCount),
      attributes: new Float32Array(attributes.buffer, attributes.byteOffset, liveCount)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe source cells',
    rest: [0.5, 0.5],
    resolveAfterRun: true,
    resolve(pointer, {inputs, values, extra}) {
      const {grid, bounds, columnStep, rowStep, raw} = inputs;
      const cell = getRasterCell(grid.width, grid.height, bounds, pointer.x, pointer.y);
      const shift = values.pixelInterpretation === 0 ? 0.5 : 0;
      const at: [number, number] = [
        bounds[0] + (cell.column + shift) * columnStep,
        bounds[3] - (cell.row + shift) * rowStep
      ];
      const outputRow = extra?.ids.indexOf(cell.index) ?? -1;
      const status = extra ? ` · ${extra.count}/${extra.requiredCount}` : '';
      let cellValue = 'pending';
      if (raw[cell.index] === NO_DATA) {
        cellValue = 'nodata';
      } else if (extra) {
        cellValue = outputRow < 0 ? 'omitted' : extra.attributes[outputRow].toFixed(1);
      }
      return {
        glyphs: [{shape: 'crosshair', at}],
        readout: `ID ${cell.index}: ${cellValue}${status}`
      };
    }
  },
  draw: ({inputs, outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      panel: PANEL,
      values: outputs.background,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: VALUE_RANGE,
      alpha: 0.42
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.attributes,
      count: extra?.count ?? 0,
      range: VALUE_RANGE,
      radius: 2.8
    }
  ]
});
