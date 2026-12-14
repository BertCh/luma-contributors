// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

export default {
  contributors: ['GPUEmpiricalBayesRates', 'gpuExpression'],
  difference:
    'WebGPU rounds counts, expected events and ratios to float32. For ratios very close to one, use CPU to distinguish smaller differences.',
  run: async input => (await import('./gs-1-rates')).runRates(input, true)
} satisfies ToolImplementation;
