// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterArithmetic,
  getGPURasterArithmeticParameterValues,
  type GPURasterArithmeticSettings
} from '@luma-contributors/analysis/raster-analysis';
import {FIELD_OPERATIONS, getFieldNameProblem} from '../../attributes';
import {asNumber} from '../statistics-input';
import type {ToolImplementation, ToolInput} from '../types';
import {
  bindRowBuffer,
  checkResultCells,
  checkRowCapacity,
  countSelectedFields,
  describeGPU,
  getFeature,
  requireRowDevice,
  runRowGraph
} from './gv-7-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {packNumericColumn, readFloat32Buffer} from './pack';

const contributors = ['GPURasterArithmetic'] as const;

function packOperand(input: ToolInput, field: string) {
  try {
    return packNumericColumn(input, field);
  } catch (error) {
    if (error instanceof Error && error.message.includes('exceeds the float32 range'))
      throw new Error(error.message + ' Choose the CPU engine.', {cause: error});
    throw error;
  }
}

export function normalizeRatioOperands(
  left: Float32Array,
  right: Float32Array,
  operator: keyof typeof FIELD_OPERATIONS
) {
  if (operator !== 'divide' && operator !== 'normalizedDifference' && operator !== 'percentChange')
    return;
  for (let index = 0; index < left.length; index++) {
    const magnitude =
      operator === 'divide'
        ? Math.abs(right[index])
        : Math.max(Math.abs(left[index]), Math.abs(right[index]));
    if (magnitude === 0) continue;
    // A shared binary scale cancels in a ratio. It avoids overflow in the
    // sum or difference and subnormal reciprocals for large GPU divisors.
    const scale = 2 ** (-1 - Math.floor(Math.log2(magnitude)));
    left[index] *= scale;
    right[index] *= scale;
  }
}

const calculate: ToolImplementation = {
  contributors,
  difference:
    'WebGPU rounds inputs and intermediate results to float32. Values outside the input range require CPU, and a calculation that overflows or rounds its denominator to zero can produce a blank.',
  async run(input) {
    const {layer, rows, values, signal} = input;
    const device = requireRowDevice(input);
    if (!rows.length || !layer.count) throw new Error('Select at least one feature.');
    const field = String(values['field']).trim();
    const problem = getFieldNameProblem(layer, field);
    if (problem) throw new Error(problem);
    const operator = String(values['operator']) as keyof typeof FIELD_OPERATIONS;
    if (!Object.hasOwn(FIELD_OPERATIONS, operator)) throw new Error('Unknown field operation.');
    const cellCount = rows.length;
    checkRowCapacity(
      device,
      'Calculate a field',
      cellCount,
      Math.max(8, cellCount) * 4,
      cellCount * 24 + 96,
      'cells'
    );
    checkResultCells('Calculate a field', cellCount, layer.keys.length + 1, {
      outputLimits: input.outputLimits,
      countEmittedColumns: () => countSelectedFields(layer, rows) + 1
    });

    const left = packOperand(input, String(values['left']));
    const right = packOperand(input, String(values['right']));
    const valid = left.missing.map((missing, index) => Number(!missing && !right.missing[index]));
    normalizeRatioOperands(left.values, right.values, operator);

    return runRowGraph(
      input,
      device,
      'calculate',
      context => {
        const first = bindRowBuffer(context, 'first-field', 'float32', left.values);
        const second = bindRowBuffer(context, 'second-field', 'float32', right.values);
        const mask = bindRowBuffer(context, 'defined-inputs', 'uint32', valid).view;
        function addPass(
          id: string,
          settings: GPURasterArithmeticSettings,
          firstOperand = first.view,
          secondOperand?: typeof second.view
        ) {
          signal.throwIfAborted();
          const parameters = bindRowBuffer(
            context,
            id + '-parameters',
            'float32',
            getGPURasterArithmeticParameterValues(settings)
          );
          const output = bindRowBuffer(context, id + '-values', 'float32', cellCount);
          context.graph.add(
            new GPURasterArithmetic({
              id,
              cellCount,
              mask,
              a: firstOperand,
              b: secondOperand,
              parameters: parameters.view,
              output: {values: output.view}
            })
          );
          return output;
        }
        if (operator === 'percentChange') {
          const difference = addPass(
            'difference',
            {operation: 'subtract'},
            first.view,
            second.view
          );
          const ratio = addPass('ratio', {operation: 'divide'}, difference.view, second.view);
          return {output: addPass('percent', {operation: 'multiply', constantB: 100}, ratio.view)};
        }
        return {output: addPass('field', {operation: operator}, first.view, second.view)};
      },
      async ({output}) => {
        const column = await readFloat32Buffer(output.buffer, signal, cellCount);
        if (!column.some(Number.isFinite))
          throw new Error('No finite results. Check the inputs and denominators.');
        return {
          name: field,
          source: describeGPU(layer.name, contributors),
          summary: getPreservedFieldSummary(layer, [field]),
          style: {...layer.style, field},
          features: rows.map((row, position) => {
            const feature = getFeature(layer, row);
            return {
              ...feature,
              properties: {...feature.properties, [field]: asNumber(column[position])}
            };
          })
        };
      }
    );
  }
};

export default calculate;
