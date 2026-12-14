// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

const CONTRIBUTORS = ['GPUGroupStatistics', 'GPUHotSpotAnalysis'] as const;

export default {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU rounds weights and totals to float32, which can change significance near a confidence cutoff. Very small p-values stop at the smallest positive normal float32 value.',
  async run(input) {
    const {runHotSpotMap} = await import('./gp-2-hot-spot-map');
    return runHotSpotMap(input, CONTRIBUTORS);
  }
} satisfies ToolImplementation;
