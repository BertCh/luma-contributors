// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

export default {
  contributors: ['GPUFocalStatistics', 'GPURasterRankFilter', 'GPURasterArithmetic'],
  difference:
    'WebGPU rounds measurements and window calculations to float32, which can affect small differences between similar elevations. Both engines clip the window at edges and average the two middle values for even medians.',
  async run(input) {
    const {runFocal} = await import('./raster-neighborhood');
    return runFocal(input);
  }
} satisfies ToolImplementation;
