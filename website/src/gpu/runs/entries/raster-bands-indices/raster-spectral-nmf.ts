// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpectralUnmixingParameterValues,
  GPURasterSpectralNMF
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber} from '../../interaction';
import {parameters} from './raster-spectral-nmf.parameters';
import {getCellAt, getCellBox} from './support/gestures';
import {readFloat32} from './support/labels';

const COLUMNS = 12;
const ROWS = 10;
const CELL_COUNT = COLUMNS * ROWS;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption:
    'Orange and blue show two learned factors in a synthetic tile. The seed can change their order and scale.',
  createInputs() {
    const spectra = new Float32Array(CELL_COUNT * 3);
    const mask = new Uint32Array(spectra.length).fill(1);
    const firstBand = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const x = (cell % COLUMNS) / (COLUMNS - 1);
      const y = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const first = Math.max(0, 1 - 1.9 * Math.hypot(x - 0.22, y - 0.29));
      const second = Math.max(0, 1 - 1.8 * Math.hypot(x - 0.76, y - 0.7));
      // The rank-two fixture's spectra [3, 1, 0] and [0, 1, 3], mixed across the tile.
      firstBand[cell] = 3 * first;
      spectra.set([firstBand[cell], first + second, 3 * second], 3 * cell);
      if (x > 0.42 && x < 0.58 && y > 0.44 && y < 0.66) mask[3 * cell + 1] = 0;
    }
    return {columns: COLUMNS, rows: ROWS, spectra, mask, firstBand};
  },
  build(builder, inputs, {maximumIterations, seed}) {
    const abundances = builder.allocate('abundances', 'float32', CELL_COUNT * 2);
    const residual = builder.allocate('residual', 'float32', 1);
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const words = builder.upload(
      'parameters',
      'uint32',
      getGPUSpectralUnmixingParameterValues({seed})
    );
    builder.graph.add(
      new GPURasterSpectralNMF({
        cellCount: CELL_COUNT,
        bandCount: 3,
        endmemberCount: 2,
        maximumIterations,
        values: builder.upload('spectra', 'float32', inputs.spectra).view,
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        parameters: words.view,
        output: {
          abundances: abundances.view,
          residual: residual.view,
          endmembers: builder.allocate('endmembers', 'float32', 6).view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          status: {
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            invalidCount: scalar('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {
        abundances,
        residual,
        firstBand: builder.upload('first-band', 'float32', inputs.firstBand)
      },
      update: values => words.write(getGPUSpectralUnmixingParameterValues({seed: values.seed}))
    };
  },
  async afterRun({outputs, upload}) {
    const abundances = await readFloat32(outputs.abundances);
    const colors = new Float32Array(CELL_COUNT * 4);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const first = abundances[2 * cell];
      const second = abundances[2 * cell + 1];
      if (Number.isFinite(first + second)) {
        const warm = first / (first + 0.7);
        const cool = second / (second + 0.7);
        colors.set([warm, 0.34 * warm + 0.56 * cool, cool, 1], 4 * cell);
      }
    }
    return upload('factor-colors', 'float32x4', colors);
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a mixture',
    rest: [0.3, 0.38],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {index, column, row} = getCellAt(inputs, world, pointer);
      const abundances = peek(outputs.abundances);
      const residual = peek(outputs.residual)?.[0];
      let readout = 'Waiting for factors';
      if (abundances) {
        const first = abundances[index * 2];
        const second = abundances[index * 2 + 1];
        readout = Number.isFinite(first + second)
          ? `orange ${formatNumber(first)} · blue ${formatNumber(second)}`
          : 'Cell excluded';
      }
      return {
        glyphs: [getCellBox(inputs, world, column, row)],
        readout:
          residual !== undefined && Number.isFinite(residual)
            ? `${readout} · tile error ${formatNumber(residual)}`
            : readout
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
      range: [0, 3]
    },
    ...(extra ? [{layer: 'image' as const, colors: extra, columns: COLUMNS, rows: ROWS}] : [])
  ]
});
