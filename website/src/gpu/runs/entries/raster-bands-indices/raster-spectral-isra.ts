// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpectralUnmixingParameterValues,
  GPURasterSpectralISRA
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {parameters} from './raster-spectral-isra.parameters';
import {getCellAt, getCellBox} from './support/gestures';
import {readFloat32} from './support/labels';

const COLUMNS = 24;
const ROWS = 16;
const CELL_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption:
    'Orange and blue show coefficients of two supplied signatures in a synthetic three-band raster.',
  createInputs() {
    const spectra = new Float32Array(CELL_COUNT * 3);
    const mask = new Uint32Array(spectra.length).fill(1);
    const firstBand = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const x = (cell % COLUMNS) / (COLUMNS - 1);
      const y = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const warm = Math.exp(-10 * ((x - 0.27) ** 2 + (y - 0.36) ** 2));
      const cool = Math.exp(-9 * ((x - 0.71) ** 2 + (y - 0.62) ** 2));
      firstBand[cell] = warm + cool;
      // Extend the fixture's [sum, first, second] design across a raster, including a masked band.
      spectra.set([warm + cool, warm, cool], 3 * cell);
      if (x > 0.36 && x < 0.55 && y > 0.46) mask[3 * cell + 1] = 0;
    }
    return {columns: COLUMNS, rows: ROWS, spectra, mask, firstBand};
  },
  build(builder, inputs, {maximumIterations, tolerance}) {
    const abundances = builder.allocate('abundances', 'float32', CELL_COUNT * 2);
    const residual = builder.allocate('residual', 'float32', CELL_COUNT);
    const iterationCount = builder.allocate('iteration-count', 'uint32', CELL_COUNT);
    const words = builder.upload(
      'parameters',
      'uint32',
      getGPUSpectralUnmixingParameterValues({tolerance})
    );
    builder.graph.add(
      new GPURasterSpectralISRA({
        cellCount: CELL_COUNT,
        bandCount: 3,
        endmemberCount: 2,
        maximumIterations,
        values: builder.upload('spectra', 'float32', inputs.spectra).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        endmembers: builder.upload('endmembers', 'float32', Float32Array.of(1, 1, 0, 1, 0, 1)).view,
        parameters: words.view,
        output: {
          abundances: abundances.view,
          residual: residual.view,
          iterationCount: iterationCount.view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          converged: builder.allocate('converged', 'uint32', CELL_COUNT).view,
          iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', CELL_COUNT)
            .view
        }
      })
    );
    return {
      outputs: {
        abundances,
        residual,
        iterationCount,
        firstBand: builder.upload('first-band', 'float32', inputs.firstBand)
      },
      update: values =>
        words.write(getGPUSpectralUnmixingParameterValues({tolerance: values.tolerance}))
    };
  },
  async afterRun({outputs, upload}) {
    const abundances = await readFloat32(outputs.abundances);
    const colors = new Float32Array(CELL_COUNT * 4);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const warm = abundances[2 * cell];
      const cool = abundances[2 * cell + 1];
      if (Number.isFinite(warm + cool)) {
        colors.set(
          [Math.min(1, warm), Math.min(1, 0.34 * warm + 0.56 * cool), Math.min(1, cool), 1],
          4 * cell
        );
      }
    }
    return upload('abundance-colors', 'float32x4', colors);
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a fit',
    rest: [0.47, 0.52],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {index, column, row} = getCellAt(inputs, world, pointer);
      const abundances = peek(outputs.abundances);
      const count = peek(outputs.iterationCount)?.[index];
      return {
        glyphs: [getCellBox(inputs, world, column, row)],
        readout:
          abundances && Number.isFinite(abundances[index * 2])
            ? `orange ${formatNumber(abundances[index * 2])} · blue ${formatNumber(abundances[index * 2 + 1])}${count === undefined ? '' : ` · ${count} iter`}`
            : 'Waiting for a usable fit'
      };
    }
  },
  draw: ({outputs, extra}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.firstBand,
      columns: COLUMNS,
      rows: ROWS,
      range: [0, 1.2]
    },
    ...(extra ? [{layer: 'image' as const, colors: extra, columns: COLUMNS, rows: ROWS}] : [])
  ]
});
