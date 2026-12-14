// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

export {createTimeBoundaries} from '../points-grid';

const CONTRIBUTORS = ['GPUGroupStatistics', 'GPUEmergingHotSpots'] as const;

export default {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU standardizes Gi* and adjusts significance across the whole cube and can score uniform periods or isolated occupied cells. The CPU uses a separate reference for each period and requires another occupied neighbor.',
  async run(input) {
    const {runEmergingHotSpots} = await import('./gp-2-emerging-hot-spots');
    return runEmergingHotSpots(input, CONTRIBUTORS);
  }
} satisfies ToolImplementation;
