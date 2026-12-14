// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

const globalSpatial: ToolImplementation = {
  run: async input => (await import('./cp-3-global')).runGlobalSpatial(input),
  difference:
    'CPU moments and analytic tails use float64 arithmetic. WebGPU rounding can produce a finite randomization probability when the CPU resolves the variance to exactly zero.'
};

export default globalSpatial;
