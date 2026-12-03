// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterQualityMask,
  GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH,
  getGPURasterQualityMaskParameterValues,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-quality-mask.parameters';

const NO_DATA_WORD = 0xffffffff;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic four-bit QA words. Color marks kept cells, grey marks rejects, and gaps mark missing cells.',
  createInputs() {
    const cellsPerPatch = 3;
    const columns = 4 * cellsPerPatch;
    const rows = 4 * cellsPerPatch;
    const words = new Uint32Array(columns * rows);
    const sourceValidity = new Uint32Array(words.length).fill(17);
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const index = row * columns + column;
        words[index] = Math.floor(column / cellsPerPatch) + 4 * Math.floor(row / cellsPerPatch);
        if (row === column) sourceValidity[index] = 0;
        if (row + column === columns - 1) words[index] = NO_DATA_WORD;
      }
    }
    return {columns, rows, words, sourceValidity};
  },
  build(builder, {columns, rows, words, sourceValidity}) {
    const qualityWords = builder.upload('quality-words', 'uint32', words);
    const sourceMask = builder.upload('source-validity', 'uint32', sourceValidity);
    const parameterBuffer = builder.allocate(
      'quality-policy',
      'uint32',
      GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH
    );
    const outputMask = builder.allocate('keep-mask', 'uint32', words.length);
    const validity = builder.allocate('validity', 'uint32', words.length);
    builder.graph.add(
      new GPURasterQualityMask({
        grid: makeGPURasterMetadata({width: columns, height: rows}),
        input: {
          id: 'flags',
          format: 'uint32',
          storage: {kind: 'buffer', values: qualityWords.view},
          validity: sourceMask.view,
          noDataValue: NO_DATA_WORD
        },
        parameters: parameterBuffer.view,
        output: {outputMask: outputMask.view, validity: validity.view}
      })
    );
    return {
      outputs: {qualityWords, outputMask, validity},
      update: ({requiredBits, rejectedBits}) =>
        parameterBuffer.write(getGPURasterQualityMaskParameterValues({requiredBits, rejectedBits}))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'choose flag masks',
    x: 'requiredBits',
    y: 'rejectedBits',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs: {columns, rows}, outputs}) => {
    const raster = {layer: 'raster' as const, columns, rows};
    return [
      {
        ...raster,
        context: true,
        values: outputs.qualityWords,
        ramp: 'sequential',
        range: [0, 15],
        alpha: 0.15
      },
      {...raster, values: outputs.validity, ramp: 'grey', range: [0, 1], fade: true, alpha: 0.45},
      {...raster, values: outputs.outputMask, ramp: 'sequential', range: [0, 1], fade: true}
    ];
  }
});
