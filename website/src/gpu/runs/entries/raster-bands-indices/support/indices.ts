// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Companion rasters for the index runs, so one picture can swipe an index against its relative.

import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic,
  type GPURasterBinaryOperation
} from '@luma-contributors/analysis/raster-analysis';
import type {RunBuilder, RunBuffer} from '../../../define-run';

/** (first - second) / (first + second) per cell, computed by GPURasterArithmetic. */
export function addNormalizedDifference(
  builder: RunBuilder,
  id: string,
  first: RunBuffer<'float32'>,
  second: RunBuffer<'float32'>
): RunBuffer<'float32'> {
  return addArithmetic(builder, id, 'normalizedDifference', first, second);
}

/** One GPURasterArithmetic pass over two float rasters. */
export function addArithmetic(
  builder: RunBuilder,
  id: string,
  operation: GPURasterBinaryOperation,
  first: RunBuffer<'float32'>,
  second: RunBuffer<'float32'>
): RunBuffer<'float32'> {
  const parameters = builder.upload(
    `${id}-parameters`,
    'float32',
    getGPURasterArithmeticParameterValues({
      operation,
      scaleB: 1,
      clampMaximum: 1
    })
  );
  const output = builder.allocate(id, 'float32', first.length);
  builder.graph.add(
    new GPURasterArithmetic({
      cellCount: first.length,
      a: first.view,
      b: second.view,
      parameters: parameters.view,
      output: {values: output.view}
    })
  );
  return output;
}
