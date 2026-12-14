// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

const CONTRIBUTORS = ['GPUGroupStatistics', 'GPURasterArithmetic'] as const;

export default {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU computes sums, means and changes in float32, so small differences between large values can round to zero. Use CPU for values or changes outside the float32 range.',
  async run(input) {
    const {runPeriodComparison} = await import('./gp-2-period-comparison');
    return runPeriodComparison(input, CONTRIBUTORS);
  }
} satisfies ToolImplementation;
