// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUImageHeightSurfaceBandParameterValues,
  GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH,
  GPUImageHeightSurface,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './image-height-surface.parameters';

const COLUMNS = 96;
const ROWS = 56;
const NO_DATA = -9999;

export default defineOperationRun({
  parameters,
  caption: 'Nadir heights from a synthetic scene and illustrative regression weights.',
  createInputs({random}) {
    const crowns = Array.from({length: 35}, () => ({
      x: 0.23 + 0.13 * Math.sin(random() * Math.PI * 2),
      y: 0.08 + 0.84 * random(),
      radius: 0.022 + 0.028 * random()
    }));
    const roofWeights = Array.from({length: 20}, () => 6 + 15 * random());
    const canopyWeight = 16;
    const prediction = Float32Array.from({length: COLUMNS * ROWS}, (_, index) => {
      const x = ((index % COLUMNS) + 0.5) / COLUMNS;
      const y = (Math.floor(index / COLUMNS) + 0.5) / ROWS;
      const canopy = Math.max(
        0,
        ...crowns.map(
          ({x: centerX, y: centerY, radius}) =>
            1 - Math.hypot((x - centerX) * 1.45, y - centerY) / radius
        )
      );
      const blockX = (x - 0.45) * 8;
      const blockY = (y - 0.07) * 5.5;
      const column = Math.floor(blockX);
      const row = Math.floor(blockY);
      const roof =
        column >= 0 &&
        column < 4 &&
        row >= 0 &&
        row < 5 &&
        Math.abs(blockX - column - 0.5) < 0.32 &&
        Math.abs(blockY - row - 0.5) < 0.32;
      if (x + 0.26 * y > 1.16) return NO_DATA;
      // Evaluate a synthetic linear height head on canopy and roof features.
      return canopyWeight * canopy + (roof ? roofWeights[row * 4 + column] : 0) - 0.6;
    });
    return {prediction};
  },
  build(builder, {prediction}) {
    const grid = makeGPURasterMetadata({width: COLUMNS, height: ROWS});
    const source = builder.upload('regression-head', 'float32', prediction);
    const calibration = builder.allocate(
      'head-calibration',
      'float32',
      GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH
    );
    const heights = builder.allocate('heights', 'float32', prediction.length);
    const validity = builder.allocate('validity', 'uint32', prediction.length);
    const complete = builder.allocate('complete', 'uint32', 1);
    const approximation = builder.allocate('approximation', 'uint32', 1);
    builder.graph.add(
      new GPUImageHeightSurface({
        mode: 'nadir',
        grid,
        prediction: {
          id: 'regression-head',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view},
          calibration: calibration.view
        },
        output: {
          heights: heights.view,
          validity: validity.view,
          status: {complete: complete.view, approximation: approximation.view}
        }
      })
    );
    return {
      outputs: {source, heights},
      update: values =>
        calibration.write(
          getGPUImageHeightSurfaceBandParameterValues({
            scale: values['calibration.scale'],
            offset: values['calibration.offset'],
            noDataValue: NO_DATA
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'calibrate heights',
    x: 'calibration.scale',
    y: 'calibration.offset',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Scale ${values['calibration.scale']} · offset ${values['calibration.offset']} m`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.source,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 28],
      context: true
    },
    {layer: 'raster', values: outputs.heights, columns: COLUMNS, rows: ROWS, range: [0, 28]}
  ]
});
