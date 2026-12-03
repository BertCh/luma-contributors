// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUFittingGradientSums} from '../../../src/analysis-core/kernels/gpu-fitting-gradient-sums';
import {makeSpatialFixture, readFloats} from '../../spatial-test-utils';

/** Runs a reusable graph and releases its fixture even if setup is interrupted. */
export async function withGradientSumsAdapter(
  device: Device,
  rowCount: number,
  parameterCount: number,
  use: (sumTerms: (terms: number[]) => Promise<number[]>) => Promise<void>
): Promise<void> {
  const fixture = makeSpatialFixture(device);
  try {
    const gradients = fixture.view('float32', new Float32Array(rowCount * parameterCount));
    const sums = fixture.view('float32', new Float32Array(parameterCount).fill(-123));
    fixture.graph.add(
      new GPUFittingGradientSums({
        gradients: gradients.view,
        rowCount,
        parameterCount,
        output: {sums: sums.view}
      })
    );
    await use(async terms => {
      gradients.buffer.write(Float32Array.from(terms));
      await fixture.run();
      return readFloats(sums.buffer);
    });
  } finally {
    fixture.destroy();
  }
}
