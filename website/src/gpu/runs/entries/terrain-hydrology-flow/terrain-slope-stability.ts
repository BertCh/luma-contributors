// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTerrainSlopeStabilityParameterValues,
  GPUTerrainSlopeStability
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-slope-stability.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Factor of safety on a synthetic slope grid. The ramp midpoint marks 1.',
  createInputs() {
    const grid = makeGPURasterMetadata({width: 64, height: 40});
    const slopes = new Float32Array(grid.width * grid.height);
    const validity = new Uint32Array(slopes.length).fill(1);
    for (let cell = 0; cell < slopes.length; cell++) {
      const column = cell % grid.width;
      const row = Math.floor(cell / grid.width);
      const ridgeDistance = (column - 29 - 8 * Math.sin(row / 9)) / 14;
      const degrees = 23 + 34 * Math.exp(-(ridgeDistance ** 2)) + 5 * Math.cos(row / 5);
      slopes[cell] = (degrees - 10) / 2;
      if (Math.hypot((column - 49) / 6, (row - 14) / 5) < 1) validity[cell] = 0;
      if (Math.hypot((column - 14) / 5, (row - 28) / 4) < 1) slopes[cell] = 0.1;
    }
    return {grid, slopes, validity};
  },
  build(builder, {grid, slopes, validity}, values) {
    const slopeValues = builder.upload('slope', 'float32', slopes);
    const slopeValidity = builder.upload('slope-validity', 'uint32', validity);
    const factorOfSafety = builder.allocate('factor-of-safety', 'float32', slopes.length);
    const factorValidity = builder.allocate('factor-validity', 'uint32', slopes.length);
    const pack = (current: typeof values) =>
      getGPUTerrainSlopeStabilityParameterValues({
        soilDepth: current['soilDepth'],
        unsaturatedUnitWeight: 16,
        saturatedUnitWeight: 20,
        waterUnitWeight: 10,
        cohesion: 4,
        frictionAngleDegrees: 45,
        waterTableFraction: current['waterTableFraction']
      });
    const soil = builder.upload('soil', 'float32', pack(values));
    builder.graph.add(
      new GPUTerrainSlopeStability({
        grid,
        slope: makeGPURasterBand(slopeValues.view, grid, {
          id: 'slope',
          validity: slopeValidity.view,
          scale: 2,
          offset: 10,
          noDataValue: 0.1
        }),
        parameters: soil.view,
        output: {factorOfSafety: factorOfSafety.view, validity: factorValidity.view}
      })
    );
    return {outputs: {slopeValues, factorOfSafety}, update: current => soil.write(pack(current))};
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust soil settings',
    x: 'waterTableFraction',
    y: 'soilDepth',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Water ${Math.round(100 * values['waterTableFraction'])}% · depth ${values['soilDepth']} m`
    })
  }),
  draw: ({inputs: {grid}, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.slopeValues,
      columns: grid.width,
      rows: grid.height,
      ramp: 'grey',
      range: [0, 30]
    },
    {
      layer: 'raster',
      values: outputs.factorOfSafety,
      columns: grid.width,
      rows: grid.height,
      ramp: 'diverging',
      range: [0.2, 1.8]
    }
  ]
});
