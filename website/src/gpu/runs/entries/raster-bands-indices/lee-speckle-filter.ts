// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterLeeSpeckleFilterParameterValues,
  GPURasterLeeSpeckleFilter,
  GPURasterBackscatter
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './lee-speckle-filter.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

export default defineOperationRun({
  parameters,
  rebuildOn: ['radius', 'borderMode'],
  caption: 'Swipe between converted linear power and Lee-filtered power on a synthetic radar tile.',
  createInputs({random, world}) {
    const raster = makeWorldGrid(world, 64);
    const mask = new Uint32Array(raster.cellCount).fill(1);
    const decibels = Float32Array.from(mask, (_, cell) => {
      const column = cell % raster.columns;
      const row = Math.floor(cell / raster.columns);
      const x = column / raster.columns;
      const y = row / raster.rows;
      if ((x - 0.65) ** 2 + (y - 0.64) ** 2 < 0.008) mask[cell] = 0;
      if (x < 0.25 && y < 0.28) return -7;
      const baseline = y < 0.37 + 0.13 * Math.sin(9 * x) ? 0.22 : 0.65;
      const impulse = column % 17 === 0 && row % 11 === 0 ? 1.3 : 0;
      return 10 * Math.log10(baseline * (0.35 + 1.3 * random()) + impulse);
    });
    return {...raster, decibels, mask};
  },
  build(builder, inputs, values) {
    const source = builder.upload('source-db', 'float32', inputs.decibels);
    const mask = builder.upload('source-validity', 'uint32', inputs.mask);
    const noise = builder.allocate('noise-variance', 'float32', 1);
    const rasterOutput = (id: string) => {
      const result = builder.allocate(`${id}-values`, 'float32', inputs.cellCount);
      const validity = builder.allocate(`${id}-validity`, 'uint32', inputs.cellCount);
      const complete = builder.allocate(`${id}-complete`, 'uint32', 1);
      return {
        result,
        ports: {values: result.view, validity: validity.view, status: {complete: complete.view}}
      };
    };
    const linear = rasterOutput('linear');
    const filtered = rasterOutput('filtered');
    const converter = new GPURasterBackscatter({
      grid: inputs.grid,
      input: {
        id: 'samples',
        format: 'float32',
        storage: {kind: 'buffer', values: source.view},
        validity: mask.view
      },
      encoding: 'decibels',
      output: linear.ports
    });
    builder.graph.add(converter);
    builder.graph.add(
      new GPURasterLeeSpeckleFilter({
        grid: converter.grid,
        input: converter.band,
        inputComplete: linear.ports.status.complete,
        radius: values.radius,
        borderMode: values.borderMode === 1 ? 'clamp' : 'nodata',
        parameters: noise.view,
        output: filtered.ports
      })
    );
    return {
      outputs: {linear: linear.result, filtered: filtered.result},
      update: values =>
        noise.write(getGPURasterLeeSpeckleFilterParameterValues(values.noiseVariance))
    };
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe to compare',
    rest: [0.5, 0.5],
    resolve: (pointer, {values}) => ({
      curtain: pointer.x,
      glyphs: [{shape: 'curtain', x: pointer.x}],
      readout: `Power | Lee · ${2 * values.radius + 1} px window`
    })
  },
  draw: ({inputs, outputs, interaction, world}) => {
    const x = interaction.curtain ?? world.width / 2;
    return [
      drawRaster(inputs, outputs.linear, {context: true, range: [0, 1.2], clip: {side: 'left', x}}),
      drawRaster(inputs, outputs.filtered, {range: [0, 1.2], clip: {side: 'right', x}})
    ];
  }
});
