// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterGCPWarp,
  GPU_RASTER_GCP_WARP_PARAMETER_LENGTH,
  makeGPURasterBand,
  makeGPURasterMetadata,
  type RasterGroundControlPoint
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-gcp-warp.parameters';

const SOURCE_SIZE = 48;
const DESTINATION_SIZE = 64;
const GROUND_ORIGIN_X = 400_000_000;
const GROUND_ORIGIN_Y = 500_000_000;
const CELL_SIZE = (3 * SOURCE_SIZE) / DESTINATION_SIZE;

type WarpRunOutputs = {
  source: RunBuffer<'float32'>;
  result: RunBuffer<'float32'>;
};

// The headless fixture's area-pixel shear, using controls on the enlarged image's corners.
const CONTROL_POINTS: readonly RasterGroundControlPoint[] = (
  [
    [0, 0],
    [SOURCE_SIZE, 0],
    [0, SOURCE_SIZE],
    [SOURCE_SIZE, SOURCE_SIZE]
  ] as const
).map(
  ([column, row]): RasterGroundControlPoint => ({
    image: [column, row],
    ground: [GROUND_ORIGIN_X + 2 * column + row, GROUND_ORIGIN_Y - column - 2 * row]
  })
);

export default defineOperationRun<Float32Array, WarpRunOutputs>({
  parameters,
  caption: 'Synthetic source at left. At right, pan the destination grid across the fitted shear.',
  createInputs: () =>
    Float32Array.from({length: SOURCE_SIZE ** 2}, (_, index) => {
      const column = index % SOURCE_SIZE;
      const row = Math.floor(index / SOURCE_SIZE);
      const gridLine = column % 12 === 0 || row % 12 === 0;
      return gridLine ? 0.08 : 0.55 + 0.28 * Math.sin((column + 2 * row) / 8);
    }),
  build(builder, sourceValues) {
    const sourceGrid = makeGPURasterMetadata({width: SOURCE_SIZE, height: SOURCE_SIZE});
    const destinationGrid = makeGPURasterMetadata({
      width: DESTINATION_SIZE,
      height: DESTINATION_SIZE,
      cellSize: CELL_SIZE,
      origin: [GROUND_ORIGIN_X, GROUND_ORIGIN_Y]
    });
    const source = builder.upload('source', 'float32', sourceValues);
    const packed = builder.allocate('affine', 'float32', GPU_RASTER_GCP_WARP_PARAMETER_LENGTH);
    const result = builder.allocate('values', 'float32', DESTINATION_SIZE ** 2);
    const validity = builder.allocate('validity', 'uint32', DESTINATION_SIZE ** 2);
    const warp = builder.own(
      new GPURasterGCPWarp({
        sourceGrid,
        destinationGrid,
        controlPoints: CONTROL_POINTS,
        input: makeGPURasterBand(source.view, sourceGrid, {id: 'source'}),
        parameters: packed.view,
        output: {values: result.view, validity: validity.view}
      })
    );
    builder.graph.add(warp);
    const [columnX, rowX, originX, columnY, rowY, originY] = destinationGrid.affine;
    return {
      outputs: {source, result},
      update: ({east, north}) => {
        packed.write(
          warp.getParameterValues([columnX, rowX, originX + east, columnY, rowY, originY + north])
        );
      }
    };
  },
  interaction: bindAxes<Float32Array, WarpRunOutputs, undefined>(parameters, {
    kind: 'pad',
    hint: 'pan the grid',
    x: 'east',
    y: 'north',
    decorate: ({east, north}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Grid offset ${east} E, ${north} N`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.source,
      columns: SOURCE_SIZE,
      rows: SOURCE_SIZE,
      panel: [0, 0.08, 0.48, 0.92],
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.result,
      columns: DESTINATION_SIZE,
      rows: DESTINATION_SIZE,
      panel: [0.52, 0.08, 1, 0.92],
      range: [0, 1]
    }
  ]
});
