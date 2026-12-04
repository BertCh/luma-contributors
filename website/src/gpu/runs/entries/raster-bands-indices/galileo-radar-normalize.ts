// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGalileoRadarNormalize} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './galileo-radar-normalize.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

export default defineOperationRun({
  parameters,
  rebuildOn: ['polarization'],
  caption:
    'Probe Galileo S1 normalization on a synthetic linear-power band with zero and masked cells.',
  createInputs({world}) {
    const raster = makeWorldGrid(world, 48);
    const validity = new Uint32Array(raster.cellCount).fill(1);
    const samples = Float32Array.from(validity, (_, cell) => {
      const x = (cell % raster.columns) / raster.columns;
      const y = Math.floor(cell / raster.columns) / raster.rows;
      if ((x - 0.68) ** 2 + (y - 0.32) ** 2 < 0.01) validity[cell] = 0;
      if (x < 0.15 && y < 0.2) return 0;
      const decibels = -24 + 23 * x + 4.5 * Math.sin(13 * y + 4 * x);
      return 10 ** (decibels / 10);
    });
    return {...raster, samples, validity};
  },
  build(builder, inputs, values) {
    const samples = builder.upload('source', 'float32', inputs.samples);
    const mask = builder.upload('source-validity', 'uint32', inputs.validity);
    const inputComplete = builder.allocate('input-complete', 'uint32', 1);
    const normalized = builder.allocate('normalized', 'float32', inputs.cellCount);
    const validity = builder.allocate('validity', 'uint32', inputs.cellCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUGalileoRadarNormalize({
        grid: inputs.grid,
        input: {
          id: 'power',
          format: 'float32',
          storage: {kind: 'buffer', values: samples.view},
          validity: mask.view
        },
        inputComplete: inputComplete.view,
        polarization: values.polarization === 0 ? 'VV' : 'VH',
        output: {
          values: normalized.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    return {
      outputs: {samples, normalized},
      update: values => inputComplete.write(Uint32Array.of(values.inputComplete))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe S1 value',
    rest: [0.47, 0.52],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {columns, rows} = inputs;
      const {column, row, index} = getRasterCell(columns, rows, bounds, pointer.x, pointer.y);
      const center = getRasterCellCenter(columns, rows, bounds, column, row);
      const sample = peek(outputs.normalized)?.[index];
      const polarization = values.polarization === 0 ? 'VV' : 'VH';
      return {
        glyphs: [{shape: 'crosshair', at: center}],
        readout:
          sample === undefined
            ? 'Reading S1…'
            : Number.isFinite(sample)
              ? `${polarization} ${sample.toFixed(3)} · power ${inputs.samples[index].toFixed(3)}`
              : 'Nodata'
      };
    }
  },
  draw: ({inputs, outputs}) => [
    drawRaster(inputs, outputs.samples, {context: true, range: [0, 1]}),
    drawRaster(inputs, outputs.normalized, {range: [-0.25, 1.4]})
  ]
});
