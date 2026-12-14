// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

export default {
  contributors: ['GPUFocalStatistics', 'GPURasterConditional'],
  difference:
    'WebGPU uses float32 for the means that fill gaps. Original observations retain their input precision.',
  async run(input) {
    const {runFill} = await import('./raster-neighborhood');
    return runFill(input);
  }
} satisfies ToolImplementation;
