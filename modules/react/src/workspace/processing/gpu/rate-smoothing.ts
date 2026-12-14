// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

export default {
  contributors: ['GPUEmpiricalBayesRates', 'gpuExpression'],
  difference:
    'WebGPU rounds counts and rates to float32. Choose CPU for values outside that range or when small differences in rates matter.',
  run: async input => (await import('./gs-1-rates')).runRates(input, false)
} satisfies ToolImplementation;
