// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expectTypeOf, it} from 'vitest';
import type {
  GPUCellPyramidLevelColumns,
  GPUCellTable
} from '../../../src/gpu-spatial-analysis/cell-aggregation';

it('exposes singular cell statistic columns and distinguishes both sum encodings', () => {
  expectTypeOf<
    Pick<GPUCellTable, 'rowCount' | 'fixedPointSum' | 'sum' | 'minimum' | 'maximum'>
  >().not.toBeNever();
  expectTypeOf<keyof GPUCellPyramidLevelColumns>().toEqualTypeOf<
    'fixedPointSum' | 'sum' | 'minimum' | 'maximum' | 'requiredCount'
  >();
  expectTypeOf<
    Extract<keyof GPUCellTable, 'counts' | 'sums' | 'sumValues' | 'minimums' | 'maximums'>
  >().toBeNever();
});
