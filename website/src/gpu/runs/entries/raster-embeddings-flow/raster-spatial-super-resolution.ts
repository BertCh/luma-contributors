// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterSpatialSuperResolutionGrid,
  getGPURasterSpatialSuperResolutionParameterValues,
  GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH,
  GPURasterSpatialSuperResolution,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-spatial-super-resolution.parameters';

const COLUMNS = 21;
const ROWS = 13;
const PHASE_GAINS = [-0.5, -1, -0.5, -1, -1, -0.5, -1, -0.5];

export default defineOperationRun({
  parameters,
  caption: 'Refines a synthetic ramp with impulses. Inserted samples are synthesized.',
  createInputs() {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      origin: [0, ROWS]
    });
    // Repeat the center-impulse fixture over a ramp so residuals are visible at card size.
    const samples = Float32Array.from({length: COLUMNS * ROWS}, (_, index) => {
      const column = index % COLUMNS;
      const row = Math.floor(index / COLUMNS);
      const impulse = column % 4 === 2 && row % 4 === 2 ? 3 + 0.06 * column : 0;
      return 0.6 + 0.018 * column + 0.022 * row + impulse;
    });
    return {grid, samples, refinedGrid: getGPURasterSpatialSuperResolutionGrid(grid)};
  },
  build(builder, {grid, samples, refinedGrid}) {
    const source = builder.upload('source', 'float32', samples);
    const packed = builder.allocate(
      'parameters',
      'float32',
      GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH
    );
    const count = refinedGrid.width * refinedGrid.height;
    const refined = builder.allocate('refined', 'float32', count);
    builder.graph.add(
      new GPURasterSpatialSuperResolution({
        grid,
        source: makeGPURasterBand(source.view, grid),
        parameters: packed.view,
        output: {
          values: refined.view,
          validity: builder.allocate('validity', 'uint32', count).view,
          synthesized: builder.allocate('synthesized', 'uint32', count).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {source, refined},
      update: values =>
        packed.write(
          getGPURasterSpatialSuperResolutionParameterValues({
            coefficients: PHASE_GAINS.map(gain => gain * values.coefficients),
            maximumAbsoluteResidual: values.maximumAbsoluteResidual
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust the residual',
    x: 'coefficients',
    y: 'maximumAbsoluteResidual',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Gain ×${values.coefficients.toFixed(2)} · cap ${values.maximumAbsoluteResidual.toFixed(2)}`
    })
  }),
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      values: outputs.source,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 5.2],
      context: true
    },
    {
      layer: 'raster',
      values: outputs.refined,
      columns: inputs.refinedGrid.width,
      rows: inputs.refinedGrid.height,
      range: [0, 5.2]
    }
  ]
});
